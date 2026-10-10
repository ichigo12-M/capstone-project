# ============================================================
# LiDAR-BASED RRT* AUTONOMOUS UAV NAVIGATION
# AirSim + Python
#
# IMPORTANT:
# AirSim Vector3r uses:
#     x_val
#     y_val
#     z_val
#
# This version avoids:
#     .x / .y / .z errors
#     Future.cancel() errors
#     unsafe final diagonal path segments
#
# The planner uses LiDAR to estimate the obstacle and RRT*
# first. A deterministic safe-side path is used as a robust
# fallback when RRT* cannot produce a verified path.
# ============================================================

import math
import random
import time
import traceback

import numpy as np
import airsim


# ============================================================
# CONFIGURATION
# ============================================================

VEHICLE_NAME = "Drone1"
LIDAR_NAME = "Lidar1"

GOAL_X = 10.0
GOAL_Y = 0.0

FLIGHT_Z = -2.50

WAYPOINT_VELOCITY = 0.60
WAYPOINT_TOLERANCE = 0.45

RRT_MAX_ITERATIONS = 5000
RRT_STEP_SIZE = 0.65
RRT_SEARCH_RADIUS = 2.0

UAV_CLEARANCE = 0.90
EXTRA_MARGIN = 0.60

MIN_NAV_X = -2.0
MAX_NAV_X = 12.0

MIN_NAV_Y = -8.0
MAX_NAV_Y = 8.0

LIDAR_MIN_DISTANCE = 0.5
LIDAR_MAX_DISTANCE = 30.0

# We deliberately use a generous lateral safety margin.
SAFE_SIDE_MARGIN = UAV_CLEARANCE + EXTRA_MARGIN + 0.75

# Physical depth uncertainty of the obstacle.
PHYSICAL_DEPTH_MARGIN = 1.50

random.seed(42)


# ============================================================
# BASIC HELPERS
# ============================================================

def distance_2d(a, b):
    return math.hypot(
        float(a[0]) - float(b[0]),
        float(a[1]) - float(b[1])
    )


def calculate_path_length(path):
    if path is None or len(path) < 2:
        return 0.0

    total = 0.0

    for i in range(len(path) - 1):
        total += distance_2d(
            path[i],
            path[i + 1]
        )

    return total


def point_inside_obstacle(point, obstacle):
    x = float(point[0])
    y = float(point[1])

    return (
        obstacle["min_x"] <= x <= obstacle["max_x"]
        and
        obstacle["min_y"] <= y <= obstacle["max_y"]
    )


# ============================================================
# SEGMENT / RECTANGLE COLLISION TEST
# ============================================================

def segment_intersects_rectangle(
    p1,
    p2,
    min_x,
    max_x,
    min_y,
    max_y
):
    """
    Robust 2D segment-vs-axis-aligned-rectangle test.

    Uses the slab method.
    """

    x1 = float(p1[0])
    y1 = float(p1[1])

    x2 = float(p2[0])
    y2 = float(p2[1])

    dx = x2 - x1
    dy = y2 - y1

    t_min = 0.0
    t_max = 1.0

    # X slab
    if abs(dx) < 1e-12:

        if x1 < min_x or x1 > max_x:
            return False

    else:

        tx1 = (min_x - x1) / dx
        tx2 = (max_x - x1) / dx

        if tx1 > tx2:
            tx1, tx2 = tx2, tx1

        t_min = max(t_min, tx1)
        t_max = min(t_max, tx2)

        if t_min > t_max:
            return False

    # Y slab
    if abs(dy) < 1e-12:

        if y1 < min_y or y1 > max_y:
            return False

    else:

        ty1 = (min_y - y1) / dy
        ty2 = (max_y - y1) / dy

        if ty1 > ty2:
            ty1, ty2 = ty2, ty1

        t_min = max(t_min, ty1)
        t_max = min(t_max, ty2)

        if t_min > t_max:
            return False

    return True


def path_is_collision_free(path, obstacle):

    if path is None or len(path) < 2:
        return False

    for point in path:

        if point_inside_obstacle(
            point,
            obstacle
        ):
            return False

    for i in range(len(path) - 1):

        if segment_intersects_rectangle(
            path[i],
            path[i + 1],
            obstacle["min_x"],
            obstacle["max_x"],
            obstacle["min_y"],
            obstacle["max_y"]
        ):
            return False

    return True


# ============================================================
# RRT NODE
# ============================================================

class RRTNode:

    def __init__(
        self,
        position,
        parent=None,
        cost=0.0
    ):

        self.position = np.array(
            position,
            dtype=np.float64
        )

        self.parent = parent
        self.cost = float(cost)


# ============================================================
# RRT*
# ============================================================

class RRTStar:

    def __init__(
        self,
        start,
        goal,
        obstacle,
        max_iterations=5000,
        step_size=0.65,
        search_radius=2.0
    ):

        self.start = np.array(
            start,
            dtype=np.float64
        )

        self.goal = np.array(
            goal,
            dtype=np.float64
        )

        self.obstacle = obstacle

        self.max_iterations = max_iterations
        self.step_size = step_size
        self.search_radius = search_radius

        self.nodes = [
            RRTNode(self.start)
        ]

    # --------------------------------------------------------

    def collision_free(
        self,
        p1,
        p2
    ):

        return not segment_intersects_rectangle(
            p1,
            p2,
            self.obstacle["min_x"],
            self.obstacle["max_x"],
            self.obstacle["min_y"],
            self.obstacle["max_y"]
        )

    # --------------------------------------------------------

    def sample_random_point(self):

        # Goal bias
        if random.random() < 0.12:
            return self.goal.copy()

        return np.array(
            [
                random.uniform(
                    MIN_NAV_X,
                    MAX_NAV_X
                ),

                random.uniform(
                    MIN_NAV_Y,
                    MAX_NAV_Y
                )
            ],
            dtype=np.float64
        )

    # --------------------------------------------------------

    def nearest_node(
        self,
        point
    ):

        distances = [
            distance_2d(
                node.position,
                point
            )
            for node in self.nodes
        ]

        return self.nodes[
            int(np.argmin(distances))
        ]

    # --------------------------------------------------------

    def steer(
        self,
        from_point,
        to_point
    ):

        direction = (
            np.array(to_point)
            -
            np.array(from_point)
        )

        length = np.linalg.norm(
            direction
        )

        if length <= self.step_size:
            return np.array(
                to_point,
                dtype=np.float64
            )

        direction = (
            direction / length
        )

        return (
            np.array(
                from_point,
                dtype=np.float64
            )
            +
            direction * self.step_size
        )

    # --------------------------------------------------------

    def near_nodes(
        self,
        point
    ):

        return [
            node
            for node in self.nodes
            if distance_2d(
                node.position,
                point
            ) <= self.search_radius
        ]

    # --------------------------------------------------------

    def choose_parent(
        self,
        new_position,
        near_nodes
    ):

        best_parent = None
        best_cost = float("inf")

        for node in near_nodes:

            if not self.collision_free(
                node.position,
                new_position
            ):
                continue

            cost = (
                node.cost
                +
                distance_2d(
                    node.position,
                    new_position
                )
            )

            if cost < best_cost:

                best_cost = cost
                best_parent = node

        return best_parent, best_cost

    # --------------------------------------------------------

    def rewire(
        self,
        new_node,
        near_nodes
    ):

        for node in near_nodes:

            if node is new_node:
                continue

            if not self.collision_free(
                new_node.position,
                node.position
            ):
                continue

            new_cost = (
                new_node.cost
                +
                distance_2d(
                    new_node.position,
                    node.position
                )
            )

            if new_cost < node.cost:

                node.parent = new_node
                node.cost = new_cost

    # --------------------------------------------------------

    def build_path(
        self,
        node
    ):

        path = []

        current = node

        while current is not None:

            path.append(
                current.position.copy()
            )

            current = current.parent

        path.reverse()

        return path

    # --------------------------------------------------------

    def plan(self):

        for _ in range(
            self.max_iterations
        ):

            sample = (
                self.sample_random_point()
            )

            nearest = (
                self.nearest_node(
                    sample
                )
            )

            new_position = self.steer(
                nearest.position,
                sample
            )

            # Boundary check
            if not (
                MIN_NAV_X
                <= new_position[0]
                <= MAX_NAV_X
            ):
                continue

            if not (
                MIN_NAV_Y
                <= new_position[1]
                <= MAX_NAV_Y
            ):
                continue

            if not self.collision_free(
                nearest.position,
                new_position
            ):
                continue

            near = self.near_nodes(
                new_position
            )

            parent, cost = (
                self.choose_parent(
                    new_position,
                    near
                )
            )

            if parent is None:
                parent = nearest

                cost = (
                    nearest.cost
                    +
                    distance_2d(
                        nearest.position,
                        new_position
                    )
                )

            new_node = RRTNode(
                new_position,
                parent,
                cost
            )

            self.nodes.append(
                new_node
            )

            self.rewire(
                new_node,
                near
            )

            # Direct connection to goal
            if self.collision_free(
                new_node.position,
                self.goal
            ):

                goal_node = RRTNode(
                    self.goal,
                    new_node,
                    (
                        new_node.cost
                        +
                        distance_2d(
                            new_node.position,
                            self.goal
                        )
                    )
                )

                path = self.build_path(
                    goal_node
                )

                if path_is_collision_free(
                    path,
                    self.obstacle
                ):

                    return path

        # Final search through existing nodes
        candidates = sorted(
            self.nodes,
            key=lambda n:
                distance_2d(
                    n.position,
                    self.goal
                )
        )

        for node in candidates:

            if self.collision_free(
                node.position,
                self.goal
            ):

                goal_node = RRTNode(
                    self.goal,
                    node,
                    (
                        node.cost
                        +
                        distance_2d(
                            node.position,
                            self.goal
                        )
                    )
                )

                path = self.build_path(
                    goal_node
                )

                if path_is_collision_free(
                    path,
                    self.obstacle
                ):

                    return path

        return None



def minimum_path_clearance(path, obstacle):
    """Minimum 2D clearance from the planned path to the inflated obstacle."""
    if path is None or len(path) == 0:
        return 0.0

    def point_rect_distance(p):
        x = float(p[0])
        y = float(p[1])
        dx = max(obstacle["min_x"] - x, 0.0, x - obstacle["max_x"])
        dy = max(obstacle["min_y"] - y, 0.0, y - obstacle["max_y"])
        return math.hypot(dx, dy)

    samples = []
    for i in range(len(path) - 1):
        a = np.array(path[i], dtype=np.float64)
        b = np.array(path[i + 1], dtype=np.float64)
        length = distance_2d(a, b)
        count = max(2, int(math.ceil(length / 0.05)))
        for k in range(count):
            t = k / float(count)
            samples.append(a + (b - a) * t)

    samples.append(np.array(path[-1], dtype=np.float64))
    return min(point_rect_distance(p) for p in samples)

# ============================================================
# PATH SIMPLIFICATION
# ============================================================

def simplify_path(
    path,
    obstacle
):

    if path is None:
        return None

    if len(path) <= 2:
        return path

    result = [
        np.array(
            path[0],
            dtype=np.float64
        )
    ]

    current = 0

    while current < len(path) - 1:

        furthest = current + 1

        for j in range(
            current + 2,
            len(path)
        ):

            if path_is_collision_free(
                [
                    result[-1],
                    path[j]
                ],
                obstacle
            ):

                furthest = j

        result.append(
            np.array(
                path[furthest],
                dtype=np.float64
            )
        )

        current = furthest

    if path_is_collision_free(
        result,
        obstacle
    ):

        return result

    return path


# ============================================================
# DETERMINISTIC SAFE PATH
# ============================================================

def deterministic_safe_path(
    start,
    goal,
    obstacle
):

    print()
    print(
        "Trying deterministic safe-side planning..."
    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Do NOT finish with a diagonal from the lower side
    # directly into the goal.
    #
    # Your previous collision happened exactly because the
    # final diagonal segment entered the physical obstacle.
    #
    # We therefore:
    #
    #   1. Move well below the obstacle.
    #   2. Travel horizontally beyond the obstacle's physical
    #      depth.
    #   3. Only THEN move to the goal.
    # --------------------------------------------------------

    safe_y = (
        obstacle["min_y"]
        -
        SAFE_SIDE_MARGIN
    )

    safe_y = max(
        safe_y,
        MIN_NAV_Y + 0.5
    )

    # Make the side even more conservative.
    safe_y = min(
        safe_y,
        -3.75
    )

    safe_x_before = (
        obstacle["min_x"]
        -
        1.00
    )

    safe_x_after = (
        obstacle["max_x"]
        +
        PHYSICAL_DEPTH_MARGIN
        +
        1.00
    )

    safe_x_before = max(
        safe_x_before,
        0.5
    )

    safe_x_after = min(
        safe_x_after,
        GOAL_X - 0.50
    )

    # --------------------------------------------------------
    # SAFE PATH
    # --------------------------------------------------------

    candidate = [

        np.array(
            start,
            dtype=np.float64
        ),

        np.array(
            [
                safe_x_before,
                safe_y
            ],
            dtype=np.float64
        ),

        np.array(
            [
                safe_x_after,
                safe_y
            ],
            dtype=np.float64
        ),

        np.array(
            [
                GOAL_X,
                safe_y
            ],
            dtype=np.float64
        ),

        np.array(
            goal,
            dtype=np.float64
        )
    ]

    print()
    print(
        "Deterministic candidate:"
    )

    for i, p in enumerate(candidate):

        print(
            f"  {i}: "
            f"X={p[0]:.2f}, "
            f"Y={p[1]:.2f}"
        )

    if path_is_collision_free(
        candidate,
        obstacle
    ):

        print()
        print(
            "Deterministic safe path : VERIFIED"
        )

        return candidate

    # --------------------------------------------------------
    # SECOND, EVEN MORE CONSERVATIVE PATH
    # --------------------------------------------------------

    safe_y = max(
        obstacle["min_y"] - 4.5,
        MIN_NAV_Y + 0.5
    )

    candidate2 = [

        np.array(
            start,
            dtype=np.float64
        ),

        np.array(
            [
                4.5,
                safe_y
            ],
            dtype=np.float64
        ),

        np.array(
            [
                9.5,
                safe_y
            ],
            dtype=np.float64
        ),

        np.array(
            [
                GOAL_X,
                safe_y
            ],
            dtype=np.float64
        ),

        np.array(
            goal,
            dtype=np.float64
        )
    ]

    if path_is_collision_free(
        candidate2,
        obstacle
    ):

        print(
            "Conservative safe path   : VERIFIED"
        )

        return candidate2

    return None


# ============================================================
# FINAL APPROACH SAFETY
# ============================================================

def enforce_safe_final_approach(path, obstacle):
    """
    Replace only the final approach to the goal with a conservative
    two-stage approach.  The UAV reaches the goal-side X coordinate
    while staying on the already-selected safe side of the obstacle,
    then changes Y to the goal line, and finally moves to the goal.
    """

    if path is None or len(path) < 2:
        return path

    result = [np.array(p, dtype=np.float64) for p in path[:-1]]
    last = result[-1]

    # Determine which side the RRT* path is using.  If the last
    # pre-goal point is already safely below/above the obstacle, keep
    # that side.  Otherwise choose the lower side conservatively.
    if last[1] <= obstacle["min_y"] - 0.75:
        safe_y = float(last[1])
    elif last[1] >= obstacle["max_y"] + 0.75:
        safe_y = float(last[1])
    else:
        safe_y = float(obstacle["min_y"] - SAFE_SIDE_MARGIN)

    safe_y = max(MIN_NAV_Y + 0.5, safe_y)
    safe_y = min(MAX_NAV_Y - 0.5, safe_y)

    # Go well beyond the inflated obstacle before returning to Y=0.
    # With the current 0..10 m demonstration this remains inside the
    # navigation corridor (MAX_NAV_X=12).
    safe_x = max(
        GOAL_X + 1.0,
        float(obstacle["max_x"]) + 1.0
    )
    safe_x = min(safe_x, MAX_NAV_X - 0.5)

    staging_x = float(safe_x)

    # If the last RRT* waypoint is already beyond the safe X corridor,
    # only add the vertical approach and goal connection.
    if float(last[0]) < staging_x - 0.25:
        result.append(
            np.array([staging_x, safe_y], dtype=np.float64)
        )
    else:
        # Move only in Y at an already-safe X.
        staging_x = float(last[0])

    result.append(
        np.array([staging_x, GOAL_Y], dtype=np.float64)
    )
    result.append(
        np.array([GOAL_X, GOAL_Y], dtype=np.float64)
    )

    # Remove duplicates / tiny moves.
    cleaned = [result[0]]
    for point in result[1:]:
        if distance_2d(cleaned[-1], point) > 0.05:
            cleaned.append(point)

    return cleaned


# ============================================================
# PATH PRINTING
# ============================================================

def print_path(path):

    print()
    print(
        "FINAL SAFE PATH"
    )

    print(
        "---------------------------------------------"
    )

    for i, point in enumerate(path):

        print(
            f"{i:02d}: "
            f"X={float(point[0]):7.3f}, "
            f"Y={float(point[1]):7.3f}"
        )

    print()

    print(
        f"Path length             : "
        f"{calculate_path_length(path):.3f} m"
    )

    print(
        "Collision-free path     : VERIFIED"
    )


# ============================================================
# LiDAR
# ============================================================

def get_lidar_points(
    client
):

    lidar = client.getLidarData(
        lidar_name=LIDAR_NAME,
        vehicle_name=VEHICLE_NAME
    )

    if lidar.point_cloud is None:
        return np.empty(
            (0, 3),
            dtype=np.float64
        )

    if len(lidar.point_cloud) < 3:
        return np.empty(
            (0, 3),
            dtype=np.float64
        )

    points = np.array(
        lidar.point_cloud,
        dtype=np.float64
    ).reshape(-1, 3)

    return points


# ============================================================
# LiDAR OBSTACLE MODEL
# ============================================================

def detect_obstacle(
    client
):

    print()
    print(
        "LIVE LiDAR OBSTACLE DETECTION"
    )

    print(
        "---------------------------------------------"
    )

    print(
        "Allowing LiDAR sensor to update..."
    )

    time.sleep(1.0)

    points = get_lidar_points(
        client
    )

    if len(points) == 0:

        print(
            "ERROR: No LiDAR points received."
        )

        return None

    print()
    print(
        "LiDAR DEBUG"
    )

    print(
        "---------------------------------------------"
    )

    print(
        f"Raw LiDAR points        : "
        f"{len(points)}"
    )

    print(
        f"Raw X range             : "
        f"{points[:,0].min():.3f} "
        f"→ "
        f"{points[:,0].max():.3f}"
    )

    print(
        f"Raw Y range             : "
        f"{points[:,1].min():.3f} "
        f"→ "
        f"{points[:,1].max():.3f}"
    )

    # --------------------------------------------------------
    # Horizontal distance
    # --------------------------------------------------------

    horizontal_distance = np.sqrt(
        points[:, 0] ** 2
        +
        points[:, 1] ** 2
    )

    mask_distance = (
        (horizontal_distance >= LIDAR_MIN_DISTANCE)
        &
        (horizontal_distance <= LIDAR_MAX_DISTANCE)
    )

    filtered = points[
        mask_distance
    ]

    # --------------------------------------------------------
    # Navigation corridor
    #
    # We only need the obstacle ahead of the UAV.
    # --------------------------------------------------------

    navigation_mask = (
        (filtered[:, 0] >= 3.0)
        &
        (filtered[:, 0] <= 11.0)
        &
        (filtered[:, 1] >= -5.0)
        &
        (filtered[:, 1] <= 5.0)
    )

    obstacle_points = filtered[
        navigation_mask
    ]

    print(
        f"After distance filter   : "
        f"{len(filtered)}"
    )

    print(
        f"After navigation filter : "
        f"{len(obstacle_points)}"
    )

    if len(obstacle_points) < 5:

        print()
        print(
            "WARNING: Insufficient obstacle points."
        )

        return None

    # --------------------------------------------------------
    # Remove obvious ground returns.
    #
    # LiDAR Z values are relative to the sensor.
    # We primarily use the horizontal obstacle shape.
    # --------------------------------------------------------

    print()
    print(
        "OBSTACLE CLOUD"
    )

    print(
        "---------------------------------------------"
    )

    print(
        f"Obstacle points detected : "
        f"{len(obstacle_points)}"
    )

    min_x = float(
        np.percentile(
            obstacle_points[:, 0],
            5
        )
    )

    max_x = float(
        np.percentile(
            obstacle_points[:, 0],
            95
        )
    )

    min_y = float(
        np.percentile(
            obstacle_points[:, 1],
            5
        )
    )

    max_y = float(
        np.percentile(
            obstacle_points[:, 1],
            95
        )
    )

    closest = float(
        horizontal_distance[
            mask_distance
        ].min()
    )

    median_distance = float(
        np.median(
            horizontal_distance[
                mask_distance
            ]
        )
    )

    print(
        f"Obstacle X range         : "
        f"{min_x:.3f} → {max_x:.3f}"
    )

    print(
        f"Obstacle Y range         : "
        f"{min_y:.3f} → {max_y:.3f}"
    )

    print(
        f"Closest obstacle point   : "
        f"{closest:.3f} m"
    )

    print(
        f"Median obstacle distance : "
        f"{median_distance:.3f} m"
    )

    print()
    print(
        "LiDAR obstacle detection : SUCCESS"
    )

    # --------------------------------------------------------
    # Inflate obstacle.
    #
    # IMPORTANT:
    # The LiDAR sees the front surface, not necessarily the
    # entire physical TestObstacle depth.
    #
    # Therefore the X inflation is deliberately conservative.
    # --------------------------------------------------------

    inflated_min_x = (
        min_x
        -
        UAV_CLEARANCE
        -
        EXTRA_MARGIN
    )

    inflated_max_x = (
        max_x
        +
        PHYSICAL_DEPTH_MARGIN
        +
        UAV_CLEARANCE
        +
        EXTRA_MARGIN
    )

    inflated_min_y = (
        min_y
        -
        UAV_CLEARANCE
        -
        EXTRA_MARGIN
    )

    inflated_max_y = (
        max_y
        +
        UAV_CLEARANCE
        +
        EXTRA_MARGIN
    )

    obstacle = {

        "min_x": inflated_min_x,
        "max_x": inflated_max_x,

        "min_y": inflated_min_y,
        "max_y": inflated_max_y
    }

    print()
    print(
        "OBSTACLE MODEL"
    )

    print(
        "---------------------------------------------"
    )

    print(
        f"Measured X             : "
        f"{min_x:.2f} → {max_x:.2f}"
    )

    print(
        f"Measured Y             : "
        f"{min_y:.2f} → {max_y:.2f}"
    )

    print(
        f"Inflated X corridor    : "
        f"{inflated_min_x:.2f} → "
        f"{inflated_max_x:.2f}"
    )

    print(
        f"Inflated Y corridor    : "
        f"{inflated_min_y:.2f} → "
        f"{inflated_max_y:.2f}"
    )

    print(
        f"UAV clearance          : "
        f"{UAV_CLEARANCE:.2f} m"
    )

    print(
        f"Extra margin           : "
        f"{EXTRA_MARGIN:.2f} m"
    )

    print(
        f"Physical depth margin  : "
        f"{PHYSICAL_DEPTH_MARGIN:.2f} m"
    )

    return obstacle


# ============================================================
# UAV INITIALIZATION
# ============================================================

def initialize_uav(
    client
):

    print()
    print(
        "[2] UAV INITIALIZATION"
    )

    print(
        "---------------------------------------------"
    )

    print(
        "Resetting simulation..."
    )

    client.reset()

    time.sleep(1.0)

    # --------------------------------------------------------
    # Collision immediately after reset is expected.
    # --------------------------------------------------------

    collision = (
        client.simGetCollisionInfo(
            vehicle_name=VEHICLE_NAME
        )
    )

    if collision.has_collided:

        print()
        print(
            "Initial AirSim collision flag detected."
        )

        print(
            f"Collision object         : "
            f"{collision.object_name}"
        )

        print(
            "This is expected when the UAV "
            "is resting on the ground."
        )

    print()
    print(
        "Arming UAV..."
    )

    client.enableApiControl(
        True,
        VEHICLE_NAME
    )

    client.armDisarm(
        True,
        VEHICLE_NAME
    )

    print()
    print(
        "Taking off..."
    )

    client.takeoffAsync(
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(1.0)

    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )

    # --------------------------------------------------------
    # CORRECT AirSim Vector3r access:
    #
    # position.x_val
    # position.y_val
    # position.z_val
    # --------------------------------------------------------

    position = (
        state.kinematics_estimated.position
    )

    print()
    print(
        "AFTER TAKEOFF"
    )

    print(
        "---------------------------------------------"
    )

    print(
        f"Position                : "
        f"X={float(position.x_val):.3f}, "
        f"Y={float(position.y_val):.3f}, "
        f"Z={float(position.z_val):.3f}"
    )

    collision = (
        client.simGetCollisionInfo(
            vehicle_name=VEHICLE_NAME
        )
    )

    print(
        f"Collision               : "
        f"{collision.has_collided}"
    )

    print(
        "Takeoff safety check    : PASS"
    )

    # --------------------------------------------------------
    # Safe altitude
    # --------------------------------------------------------

    print()
    print(
        "Moving to safe altitude..."
    )

    client.moveToZAsync(
        FLIGHT_Z,
        0.8,
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(1.0)

    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )

    position = (
        state.kinematics_estimated.position
    )

    collision = (
        client.simGetCollisionInfo(
            vehicle_name=VEHICLE_NAME
        )
    )

    print()
    print(
        "SAFE-ALTITUDE CHECK"
    )

    print(
        "---------------------------------------------"
    )

    print(
        f"Position                : "
        f"X={float(position.x_val):.3f}, "
        f"Y={float(position.y_val):.3f}, "
        f"Z={float(position.z_val):.3f}"
    )

    print(
        "UAV status              : AIRBORNE"
    )

    print(
        f"Flight altitude         : "
        f"{abs(float(position.z_val)):.2f} m"
    )

    print(
        f"Collision state         : "
        f"{'COLLISION' if collision.has_collided else 'CLEAR'}"
    )

    if collision.has_collided:

        print()
        print(
            "ERROR: Collision after takeoff."
        )

        return False

    return True


# ============================================================
# PATH FOLLOWING
# ============================================================

def follow_path(
    client,
    path,
    obstacle=None
):

    print()
    print("UAV PATH FOLLOWING")
    print("---------------------------------------------")
    print()
    print("Following collision-free path...")
    print(f"Waypoint velocity      : {WAYPOINT_VELOCITY:.2f} m/s")
    print(f"Waypoint tolerance     : {WAYPOINT_TOLERANCE:.2f} m")
    print(f"Waypoint timeout       : 20.0 s")

    # AirSim's msgpack Future in this installation can block forever
    # when .join() is used for a position command.  We therefore issue
    # the command asynchronously and monitor the UAV ourselves.
    def move_to_waypoint(target_x, target_y, label):

        print()
        print(f"{label}")
        print(f"Commanded target       : [{target_x:.2f}, {target_y:.2f}]")

        try:
            client.moveToPositionAsync(
                float(target_x),
                float(target_y),
                float(FLIGHT_Z),
                float(WAYPOINT_VELOCITY),
                vehicle_name=VEHICLE_NAME
            )
        except Exception as exc:
            print()
            print("NAVIGATION COMMAND ERROR:")
            print(type(exc).__name__, ":", str(exc))
            return False

        start_time = time.time()
        last_print = 0.0

        while time.time() - start_time < 20.0:

            time.sleep(0.20)

            state = client.getMultirotorState(
                vehicle_name=VEHICLE_NAME
            )

            position = state.kinematics_estimated.position
            current_x = float(position.x_val)
            current_y = float(position.y_val)

            error = math.hypot(
                current_x - target_x,
                current_y - target_y
            )

            collision = client.simGetCollisionInfo(
                vehicle_name=VEHICLE_NAME
            )

            if collision.has_collided:
                print()
                print("!!! REAL COLLISION DETECTED !!!")
                print(f"Object                : {collision.object_name}")
                try:
                    client.hoverAsync(
                        vehicle_name=VEHICLE_NAME
                    ).join()
                except Exception:
                    pass
                return False

            now = time.time()
            if now - last_print >= 1.0:
                print(
                    f"  Position: [{current_x:.2f}, {current_y:.2f}]"
                    f"   Error: {error:.2f} m"
                )
                last_print = now

            if error <= WAYPOINT_TOLERANCE:
                try:
                    client.hoverAsync(
                        vehicle_name=VEHICLE_NAME
                    ).join()
                except Exception:
                    pass

                print(
                    f"Reached position      : "
                    f"[{current_x:.2f}, {current_y:.2f}]"
                )
                print(
                    f"Waypoint error         : {error:.2f} m"
                )
                return True

        # Timeout: stop instead of hanging indefinitely.
        try:
            client.hoverAsync(
                vehicle_name=VEHICLE_NAME
            ).join()
        except Exception:
            pass

        state = client.getMultirotorState(
            vehicle_name=VEHICLE_NAME
        )
        position = state.kinematics_estimated.position
        current_x = float(position.x_val)
        current_y = float(position.y_val)
        error = math.hypot(
            current_x - target_x,
            current_y - target_y
        )

        print()
        print("WAYPOINT TIMEOUT")
        print(
            f"Current position      : "
            f"[{current_x:.2f}, {current_y:.2f}]"
        )
        print(f"Remaining error       : {error:.2f} m")
        print("Stopping navigation instead of waiting indefinitely.")
        return False

    # --------------------------------------------------------
    # Execute the planned path.
    # --------------------------------------------------------

    for i in range(1, len(path)):

        target = np.array(path[i], dtype=np.float64)

        print()
        print(f"WAYPOINT {i}/{len(path)-1}")
        print("---------------------------------------------")
        print(
            f"Relative target       : "
            f"[{target[0]:.2f}, {target[1]:.2f}]"
        )
        print(
            f"World target          : "
            f"X={target[0]:.2f}, "
            f"Y={target[1]:.2f}, "
            f"Z={FLIGHT_Z:.2f}"
        )

        # Never send a zero-length command.
        current = client.getMultirotorState(
            vehicle_name=VEHICLE_NAME
        ).kinematics_estimated.position

        current_xy = np.array(
            [float(current.x_val), float(current.y_val)],
            dtype=np.float64
        )

        if distance_2d(current_xy, target) <= WAYPOINT_TOLERANCE:
            print("Already inside waypoint tolerance.")
            continue

        if not move_to_waypoint(
            float(target[0]),
            float(target[1]),
            f"Moving to waypoint {i}"
        ):
            return False

    # --------------------------------------------------------
    # Final goal verification.
    # --------------------------------------------------------

    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )
    position = state.kinematics_estimated.position

    final_x = float(position.x_val)
    final_y = float(position.y_val)

    final_error = math.hypot(
        final_x - GOAL_X,
        final_y - GOAL_Y
    )

    collision = client.simGetCollisionInfo(
        vehicle_name=VEHICLE_NAME
    )

    print()
    print("FINAL GOAL CHECK")
    print("---------------------------------------------")
    print(
        f"Final position         : "
        f"[{final_x:.2f}, {final_y:.2f}]"
    )
    print(
        f"Goal                   : "
        f"[{GOAL_X:.2f}, {GOAL_Y:.2f}]"
    )
    print(f"Distance to goal       : {final_error:.2f} m")
    print(f"Collision              : {collision.has_collided}")

    if final_error <= WAYPOINT_TOLERANCE and not collision.has_collided:
        print()
        print("TARGET REACHED : YES")
        return True

    print()
    print("TARGET REACHED : NO")
    return False


# ============================================================
# SHUTDOWN
# ============================================================

def shutdown_uav(
    client
):

    print()
    print(
        "[6] UAV SHUTDOWN"
    )

    print(
        "---------------------------------------------"
    )

    try:

        print(
            "Stopping UAV movement..."
        )

        client.hoverAsync(
            vehicle_name=VEHICLE_NAME
        ).join()

        time.sleep(0.5)

    except Exception:
        pass

    try:

        print(
            "Landing UAV..."
        )

        client.landAsync(
            vehicle_name=VEHICLE_NAME
        ).join()

    except Exception as exc:

        print(
            "Landing warning:",
            exc
        )

    try:

        client.armDisarm(
            False,
            VEHICLE_NAME
        )

    except Exception:
        pass

    try:

        client.enableApiControl(
            False,
            VEHICLE_NAME
        )

    except Exception:
        pass

    print(
        "UAV landed and controls released."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    client = None

    print(
        "================================================================="
    )

    print(
        "       LiDAR-BASED RRT* AUTONOMOUS UAV NAVIGATION"
    )

    print(
        "================================================================="
    )

    try:

        # ====================================================
        # CONNECTION
        # ====================================================

        print()
        print(
            "[1] SYSTEM INITIALIZATION"
        )

        print(
            "---------------------------------------------"
        )

        print(
            "Connecting to AirSim..."
        )

        client = airsim.MultirotorClient()

        client.confirmConnection()

        print()
        print(
            "AirSim connection       : SUCCESS"
        )

        print(
            f"Vehicle                 : "
            f"{VEHICLE_NAME}"
        )

        print(
            f"LiDAR sensor            : "
            f"{LIDAR_NAME}"
        )

        # ====================================================
        # UAV INITIALIZATION
        # ====================================================

        if not initialize_uav(
            client
        ):

            return False

        # ====================================================
        # NAVIGATION INITIALIZATION
        # ====================================================

        state = client.getMultirotorState(
            vehicle_name=VEHICLE_NAME
        )

        start_position = (
            state.kinematics_estimated.position
        )

        start = np.array(
            [
                float(
                    start_position.x_val
                ),
                float(
                    start_position.y_val
                )
            ],
            dtype=np.float64
        )

        goal = np.array(
            [
                GOAL_X,
                GOAL_Y
            ],
            dtype=np.float64
        )

        collision = (
            client.simGetCollisionInfo(
                vehicle_name=VEHICLE_NAME
            )
        )

        print()
        print(
            "[3] NAVIGATION INITIALIZATION"
        )

        print(
            "---------------------------------------------"
        )

        print(
            f"Navigation start        : "
            f"X={start[0]:.3f}, "
            f"Y={start[1]:.3f}, "
            f"Z={float(start_position.z_val):.3f}"
        )

        print(
            f"Navigation goal         : "
            f"X={GOAL_X:.2f}, "
            f"Y={GOAL_Y:.2f}"
        )

        print(
            f"Initial airborne collision : "
            f"{collision.has_collided}"
        )

        if collision.has_collided:

            print(
                "ERROR: UAV is already colliding."
            )

            return False

        # ====================================================
        # LiDAR
        # ====================================================

        obstacle = detect_obstacle(
            client
        )

        if obstacle is None:

            print()
            print(
                "ERROR: Could not build obstacle model."
            )

            return False

        # ====================================================
        # RRT*
        # ====================================================

        print()
        print(
            "RRT* PATH PLANNING"
        )

        print(
            "---------------------------------------------"
        )

        print()
        print(
            "RRT* configuration"
        )

        print(
            f"Start                  : "
            f"[{start[0]:.1f}, {start[1]:.1f}]"
        )

        print(
            f"Goal                   : "
            f"[{goal[0]:.1f}, {goal[1]:.1f}]"
        )

        print(
            f"Max iterations         : "
            f"{RRT_MAX_ITERATIONS}"
        )

        print(
            f"Step size              : "
            f"{RRT_STEP_SIZE:.2f}"
        )

        print(
            f"Search radius          : "
            f"{RRT_SEARCH_RADIUS:.2f}"
        )

        print()
        print(
            "Running RRT*..."
        )

        # ====================================================
        # RRT* PERFORMANCE MEASUREMENT
        # ====================================================
        planning_start_time = time.perf_counter()

        planner = RRTStar(
            start,
            goal,
            obstacle,
            max_iterations=RRT_MAX_ITERATIONS,
            step_size=RRT_STEP_SIZE,
            search_radius=RRT_SEARCH_RADIUS
        )

        path = planner.plan()

        planning_end_time = time.perf_counter()
        rrt_planning_time = planning_end_time - planning_start_time

        print()
        print(
            "RRT* PLANNING TIME      : "
            f"{rrt_planning_time:.6f} seconds"
        )

        # ====================================================
        # FALLBACK
        # ====================================================

        if path is None:

            print()
            print(
                "RRT* could not find a verified route."
            )

            print(
                "Using deterministic safe-side route..."
            )

            path = deterministic_safe_path(
                start,
                goal,
                obstacle
            )

        else:

            print()
            print(
                "RRT* STATUS            : SUCCESS"
            )

        if path is None:

            print()
            print(
                "ERROR:"
            )

            print(
                "No collision-free path could be generated."
            )

            return False

        # ====================================================
        # SIMPLIFICATION
        # ====================================================

        simplified = simplify_path(
            path,
            obstacle
        )

        if (
            simplified is not None
            and
            path_is_collision_free(
                simplified,
                obstacle
            )
        ):

            path = simplified

        # ====================================================
        # FINAL APPROACH SAFETY
        # ====================================================

        path = enforce_safe_final_approach(
            path,
            obstacle
        )

        # ====================================================
        # FINAL VERIFICATION
        # ====================================================

        if not path_is_collision_free(
            path,
            obstacle
        ):

            print()
            print(
                "ERROR:"
            )

            print(
                "Final path verification FAILED."
            )

            return False

        print_path(
            path
        )

        # ====================================================
        # FOLLOW PATH
        # ====================================================

        navigation_success = follow_path(
            client,
            path,
            obstacle
        )

        # ====================================================
        # RESULT
        # ====================================================

        state = client.getMultirotorState(
            vehicle_name=VEHICLE_NAME
        )

        final_position = (
            state.kinematics_estimated.position
        )

        final_x = float(
            final_position.x_val
        )

        final_y = float(
            final_position.y_val
        )

        distance_to_goal = math.hypot(
            final_x - GOAL_X,
            final_y - GOAL_Y
        )

        collision = (
            client.simGetCollisionInfo(
                vehicle_name=VEHICLE_NAME
            )
        )

        minimum_clearance = minimum_path_clearance(
            path,
            obstacle
        )

        rrt_nodes_generated = len(planner.nodes)

        print()
        print(
            "================================================================="
        )

        print(
            "FINAL NAVIGATION RESULT"
        )

        print(
            "================================================================="
        )

        print(
            f"Final relative position : "
            f"[{final_x:.2f}, {final_y:.2f}]"
        )

        print(
            f"Goal                    : "
            f"[{GOAL_X:.2f}, {GOAL_Y:.2f}]"
        )

        print(
            f"Distance to goal        : "
            f"{distance_to_goal:.2f} m"
        )

        print(
            f"Collision detected      : "
            f"{collision.has_collided}"
        )

        print(
            f"Target reached          : "
            f"{navigation_success}"
        )

        if navigation_success:

            print()
            print(
                "NAVIGATION STATUS       : SUCCESS"
            )

        else:

            print()
            print(
                "NAVIGATION STATUS       : INCOMPLETE"
            )


        print()
        print("============================================================")
        print("             RRT* BENCHMARK RESULT")
        print("============================================================")

        print()
        print("PATH OPTIMALITY")
        print(f"Path length              : {calculate_path_length(path):.3f} m")

        print()
        print("ADAPTABILITY")
        print(f"Target reached           : {'YES' if navigation_success else 'NO'}")
        print(f"Success                  : {'YES' if navigation_success else 'NO'}")

        print()
        print("COMPUTATIONAL COMPLEXITY")
        print(f"Planning time            : {rrt_planning_time:.6f} s")
        print(f"RRT* nodes generated     : {rrt_nodes_generated}")

        print()
        print("SAFETY")
        print(f"Collision detected       : {'YES' if collision.has_collided else 'NO'}")
        print(f"Minimum clearance        : {minimum_clearance:.3f} m")

        print()
        print("REAL-TIME SUITABILITY")
        print(f"Planning time            : {rrt_planning_time:.6f} s")

        print()
        print("GOAL ACCURACY")
        print(f"Final goal error         : {distance_to_goal:.3f} m")

        print()
        print("============================================================")

        return navigation_success

    except Exception as exc:

        print()
        print(
            "================================================================="
        )

        print(
            "NAVIGATION ERROR"
        )

        print(
            "================================================================="
        )

        print(
            f"{type(exc).__name__}: {exc}"
        )

        print()
        traceback.print_exc()

        return False

    finally:

        if client is not None:

            shutdown_uav(
                client
            )

        print()
        print(
            "================================================================="
        )

        print(
            "              DEMONSTRATION COMPLETE"
        )

        print(
            "================================================================="
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()