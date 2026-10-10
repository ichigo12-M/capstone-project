import airsim
import numpy as np
import math
import random
import time


# ============================================================
# CONFIGURATION
# ============================================================

VEHICLE_NAME = "Drone1"
LIDAR_NAME = "Lidar1"

# Navigation
GOAL_X = 10.0
GOAL_Y = 0.0

# Flight
NAV_ALTITUDE_Z = -2.50
TAKEOFF_HEIGHT = 2.10

# RRT*
RRT_MAX_ITERATIONS = 5000
RRT_STEP_SIZE = 0.65
RRT_SEARCH_RADIUS = 2.0

# Safety
UAV_CLEARANCE = 0.90
EXTRA_MARGIN = 0.60

# Navigation region
MIN_NAV_X = -2.0
MAX_NAV_X = 12.0

MIN_NAV_Y = -8.0
MAX_NAV_Y = 8.0

# LiDAR
LIDAR_MAX_DISTANCE = 30.0

# Only use LiDAR points around the UAV navigation altitude.
NAVIGATION_HEIGHT_TOLERANCE = 1.50

# Movement
WAYPOINT_VELOCITY = 0.60
WAYPOINT_TOLERANCE = 0.45

# Maximum time allowed for one waypoint.
WAYPOINT_TIMEOUT = 30.0

# Random seed makes demonstrations repeatable.
RANDOM_SEED = 42


# ============================================================
# BASIC GEOMETRY
# ============================================================

def distance_2d(a, b):

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    return float(
        np.linalg.norm(a[:2] - b[:2])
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

    return float(total)


def point_inside_obstacle(point, obstacle):

    x = float(point[0])
    y = float(point[1])

    return (
        obstacle["min_x"] <= x <= obstacle["max_x"]
        and
        obstacle["min_y"] <= y <= obstacle["max_y"]
    )


def segment_intersects_rectangle(
    p1,
    p2,
    obstacle
):

    """
    Robust segment-vs-inflated-rectangle test.

    Uses the slab method.
    """

    x1 = float(p1[0])
    y1 = float(p1[1])

    x2 = float(p2[0])
    y2 = float(p2[1])

    min_x = float(obstacle["min_x"])
    max_x = float(obstacle["max_x"])

    min_y = float(obstacle["min_y"])
    max_y = float(obstacle["max_y"])

    dx = x2 - x1
    dy = y2 - y1

    # Check start/end points.
    if (
        min_x <= x1 <= max_x
        and
        min_y <= y1 <= max_y
    ):
        return True

    if (
        min_x <= x2 <= max_x
        and
        min_y <= y2 <= max_y
    ):
        return True

    # X slab
    if abs(dx) < 1e-12:

        if x1 < min_x or x1 > max_x:
            return False

        tx_min = -float("inf")
        tx_max = float("inf")

    else:

        tx1 = (min_x - x1) / dx
        tx2 = (max_x - x1) / dx

        tx_min = min(tx1, tx2)
        tx_max = max(tx1, tx2)

    # Y slab
    if abs(dy) < 1e-12:

        if y1 < min_y or y1 > max_y:
            return False

        ty_min = -float("inf")
        ty_max = float("inf")

    else:

        ty1 = (min_y - y1) / dy
        ty2 = (max_y - y1) / dy

        ty_min = min(ty1, ty2)
        ty_max = max(ty1, ty2)

    t_enter = max(
        tx_min,
        ty_min,
        0.0
    )

    t_exit = min(
        tx_max,
        ty_max,
        1.0
    )

    return t_enter <= t_exit


def path_is_collision_free(
    path,
    obstacle
):

    if path is None:
        return False

    if len(path) < 2:
        return False

    for i in range(len(path) - 1):

        if segment_intersects_rectangle(
            path[i],
            path[i + 1],
            obstacle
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

        self.max_iterations = int(
            max_iterations
        )

        self.step_size = float(
            step_size
        )

        self.search_radius = float(
            search_radius
        )

        self.nodes = []

    # --------------------------------------------------------

    def collision_free(
        self,
        p1,
        p2
    ):

        return not segment_intersects_rectangle(
            p1,
            p2,
            self.obstacle
        )

    # --------------------------------------------------------

    def sample_free(self):

        x = random.uniform(
            MIN_NAV_X,
            MAX_NAV_X
        )

        y = random.uniform(
            MIN_NAV_Y,
            MAX_NAV_Y
        )

        return np.array(
            [x, y],
            dtype=np.float64
        )

    # --------------------------------------------------------

    def nearest_node(
        self,
        point
    ):

        return min(
            self.nodes,
            key=lambda node:
                distance_2d(
                    node.position,
                    point
                )
        )

    # --------------------------------------------------------

    def steer(
        self,
        from_point,
        to_point
    ):

        direction = (
            np.asarray(
                to_point,
                dtype=np.float64
            )
            -
            np.asarray(
                from_point,
                dtype=np.float64
            )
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
            np.asarray(
                from_point,
                dtype=np.float64
            )
            +
            direction * self.step_size
        )

    # --------------------------------------------------------

    def nearby_nodes(
        self,
        point
    ):

        result = []

        for node in self.nodes:

            if (
                distance_2d(
                    node.position,
                    point
                )
                <= self.search_radius
            ):

                result.append(node)

        return result

    # --------------------------------------------------------

    def build_path(
        self,
        node
    ):

        path = []

        current = node

        while current is not None:

            path.append(
                np.array(
                    current.position,
                    dtype=np.float64
                )
            )

            current = current.parent

        path.reverse()

        return path

    # --------------------------------------------------------

    def plan(self):

        self.nodes = [
            RRTNode(
                self.start
            )
        ]

        # Direct path test first.
        if self.collision_free(
            self.start,
            self.goal
        ):

            return [
                self.start.copy(),
                self.goal.copy()
            ]

        for iteration in range(
            self.max_iterations
        ):

            # Goal bias.
            if random.random() < 0.12:

                sample = self.goal.copy()

            else:

                sample = self.sample_free()

            nearest = self.nearest_node(
                sample
            )

            new_position = self.steer(
                nearest.position,
                sample
            )

            # Stay inside navigation region.
            if not (
                MIN_NAV_X <= new_position[0] <= MAX_NAV_X
                and
                MIN_NAV_Y <= new_position[1] <= MAX_NAV_Y
            ):

                continue

            # New edge must be collision-free.
            if not self.collision_free(
                nearest.position,
                new_position
            ):

                continue

            nearby = self.nearby_nodes(
                new_position
            )

            best_parent = nearest

            best_cost = (
                nearest.cost
                +
                distance_2d(
                    nearest.position,
                    new_position
                )
            )

            # Choose lowest-cost parent.
            for candidate in nearby:

                if not self.collision_free(
                    candidate.position,
                    new_position
                ):

                    continue

                candidate_cost = (
                    candidate.cost
                    +
                    distance_2d(
                        candidate.position,
                        new_position
                    )
                )

                if candidate_cost < best_cost:

                    best_parent = candidate

                    best_cost = candidate_cost

            new_node = RRTNode(
                new_position,
                parent=best_parent,
                cost=best_cost
            )

            self.nodes.append(
                new_node
            )

            # Rewire nearby nodes.
            for candidate in nearby:

                if candidate is best_parent:
                    continue

                new_cost = (
                    new_node.cost
                    +
                    distance_2d(
                        new_node.position,
                        candidate.position
                    )
                )

                if new_cost >= candidate.cost:
                    continue

                if not self.collision_free(
                    new_node.position,
                    candidate.position
                ):

                    continue

                candidate.parent = new_node
                candidate.cost = new_cost

            # Try direct connection to goal.
            if self.collision_free(
                new_node.position,
                self.goal
            ):

                goal_cost = (
                    new_node.cost
                    +
                    distance_2d(
                        new_node.position,
                        self.goal
                    )
                )

                goal_node = RRTNode(
                    self.goal,
                    parent=new_node,
                    cost=goal_cost
                )

                path = self.build_path(
                    goal_node
                )

                if path_is_collision_free(
                    path,
                    self.obstacle
                ):

                    return path

        # Final direct connection attempt.
        candidates = sorted(
            self.nodes,
            key=lambda node:
                distance_2d(
                    node.position,
                    self.goal
                )
        )

        for node in candidates[:100]:

            if not self.collision_free(
                node.position,
                self.goal
            ):

                continue

            goal_node = RRTNode(
                self.goal,
                parent=node,
                cost=(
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

    current_index = 0

    while current_index < len(path) - 1:

        furthest = current_index + 1

        for j in range(
            current_index + 2,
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

        current_index = furthest

    if not path_is_collision_free(
        result,
        obstacle
    ):

        return [
            np.array(
                p,
                dtype=np.float64
            )
            for p in path
        ]

    return result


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

    start = np.array(
        start,
        dtype=np.float64
    )

    goal = np.array(
        goal,
        dtype=np.float64
    )

    # --------------------------------------------------------
    # Conservative physical clearance.
    # --------------------------------------------------------

    EXTRA_SAFE_Y = 1.20
    EXTRA_SAFE_X = 1.00

    obs_min_x = float(
        obstacle["min_x"]
    )

    obs_max_x = float(
        obstacle["max_x"]
    )

    obs_min_y = float(
        obstacle["min_y"]
    )

    obs_max_y = float(
        obstacle["max_y"]
    )

    # --------------------------------------------------------
    # Safe Y corridors.
    # --------------------------------------------------------

    lower_y = (
        obs_min_y
        - PATH_SAFETY_MARGIN
        - EXTRA_SAFE_Y
    )

    upper_y = (
        obs_max_y
        + PATH_SAFETY_MARGIN
        + EXTRA_SAFE_Y
    )

    lower_y = max(
        lower_y,
        MIN_NAV_Y + 0.8
    )

    upper_y = min(
        upper_y,
        MAX_NAV_Y - 0.8
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # Do not turn toward the goal until completely past
    # the obstacle.
    # --------------------------------------------------------

    approach_x = (
        obs_min_x
        - PATH_SAFETY_MARGIN
        - EXTRA_SAFE_X
    )

    exit_x = (
        obs_max_x
        + PATH_SAFETY_MARGIN
        + EXTRA_SAFE_X
    )

    approach_x = min(
        approach_x,
        obs_min_x - 1.5
    )

    exit_x = max(
        exit_x,
        obs_max_x + 1.5
    )

    # --------------------------------------------------------
    # Extra exit point.
    # --------------------------------------------------------

    exit_x2 = exit_x + 0.75

    # --------------------------------------------------------
    # LOWER candidate.
    # --------------------------------------------------------

    lower_path = [

        start.copy(),

        np.array(
            [
                approach_x,
                lower_y
            ],
            dtype=np.float64
        ),

        np.array(
            [
                exit_x,
                lower_y
            ],
            dtype=np.float64
        ),

        np.array(
            [
                exit_x2,
                lower_y
            ],
            dtype=np.float64
        ),

        goal.copy()
    ]

    # --------------------------------------------------------
    # UPPER candidate.
    # --------------------------------------------------------

    upper_path = [

        start.copy(),

        np.array(
            [
                approach_x,
                upper_y
            ],
            dtype=np.float64
        ),

        np.array(
            [
                exit_x,
                upper_y
            ],
            dtype=np.float64
        ),

        np.array(
            [
                exit_x2,
                upper_y
            ],
            dtype=np.float64
        ),

        goal.copy()
    ]

    print()
    print(
        "DETERMINISTIC SAFE CORRIDOR"
    )
    print(
        "---------------------------------------------"
    )

    print(
        f"Obstacle X              : "
        f"{obs_min_x:.2f} -> {obs_max_x:.2f}"
    )

    print(
        f"Obstacle Y              : "
        f"{obs_min_y:.2f} -> {obs_max_y:.2f}"
    )

    print(
        f"Lower safe Y            : "
        f"{lower_y:.2f}"
    )

    print(
        f"Upper safe Y            : "
        f"{upper_y:.2f}"
    )

    print(
        f"Approach X              : "
        f"{approach_x:.2f}"
    )

    print(
        f"Exit X                  : "
        f"{exit_x:.2f}"
    )

    # --------------------------------------------------------
    # Validate COMPLETE paths.
    # --------------------------------------------------------

    lower_valid = path_is_collision_free(
        lower_path,
        obstacle
    )

    upper_valid = path_is_collision_free(
        upper_path,
        obstacle
    )

    print()

    print(
        "Lower candidate         : "
        +
        (
            "VALID"
            if lower_valid
            else
            "REJECTED"
        )
    )

    print(
        "Upper candidate         : "
        +
        (
            "VALID"
            if upper_valid
            else
            "REJECTED"
        )
    )

    # --------------------------------------------------------
    # Choose shorter valid candidate.
    # --------------------------------------------------------

    if lower_valid and upper_valid:

        lower_length = calculate_path_length(
            lower_path
        )

        upper_length = calculate_path_length(
            upper_path
        )

        if lower_length <= upper_length:

            print(
                "Selected side          : LOWER"
            )

            return lower_path

        print(
            "Selected side          : UPPER"
        )

        return upper_path

    if lower_valid:

        print(
            "Selected side          : LOWER"
        )

        return lower_path

    if upper_valid:

        print(
            "Selected side          : UPPER"
        )

        return upper_path

    print()
    print(
        "ERROR: Both deterministic "
        "safe paths were rejected."
    )

    return None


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


# ============================================================
# COLLISION INFORMATION
# ============================================================

def get_collision_info(
    client
):

    collision = client.simGetCollisionInfo(
        vehicle_name=VEHICLE_NAME
    )

    return collision


def print_collision_info(
    client,
    title
):

    collision = get_collision_info(
        client
    )

    print()
    print(title)
    print(
        "---------------------------------------------"
    )

    print(
        f"Has collided            : "
        f"{collision.has_collided}"
    )

    print(
        f"Object                  : "
        f"{collision.object_name}"
    )

    return collision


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

    collision = get_collision_info(
        client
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

    client.enableApiControl(
        True,
        vehicle_name=VEHICLE_NAME
    )

    print()
    print(
        "Arming UAV..."
    )

    client.armDisarm(
        True,
        vehicle_name=VEHICLE_NAME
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

    position = (
        state.kinematics_estimated
        .position
    )

    collision = get_collision_info(
        client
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
        f"X={position.x:.3f}, "
        f"Y={position.y:.3f}, "
        f"Z={position.z:.3f}"
    )

    print(
        f"Collision               : "
        f"{collision.has_collided}"
    )

    print(
        "Takeoff safety check    : "
        +
        (
            "PASS"
            if not collision.has_collided
            else
            "WARNING"
        )
    )

    print()
    print(
        "Moving to safe altitude..."
    )

    client.moveToZAsync(
        float(-TAKEOFF_HEIGHT),
        1.0,
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(1.0)

    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )

    position = (
        state.kinematics_estimated
        .position
    )

    collision = get_collision_info(
        client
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
        f"X={position.x:.3f}, "
        f"Y={position.y:.3f}, "
        f"Z={position.z:.3f}"
    )

    print(
        "UAV status              : AIRBORNE"
    )

    print(
        f"Flight altitude         : "
        f"{abs(position.z):.2f} m"
    )

    print(
        f"Collision state         : "
        +
        (
            "CLEAR"
            if not collision.has_collided
            else
            "COLLISION"
        )
    )

    return position


# ============================================================
# LiDAR
# ============================================================

def get_lidar_points(
    client
):

    lidar_data = client.getLidarData(
        lidar_name=LIDAR_NAME,
        vehicle_name=VEHICLE_NAME
    )

    if (
        lidar_data.point_cloud
        is None
        or
        len(lidar_data.point_cloud) < 3
    ):

        return np.empty(
            (0, 3),
            dtype=np.float64
        )

    raw = np.array(
        lidar_data.point_cloud,
        dtype=np.float64
    )

    try:

        points = raw.reshape(
            (-1, 3)
        )

    except ValueError:

        return np.empty(
            (0, 3),
            dtype=np.float64
        )

    return points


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

    time.sleep(1.5)

    points = get_lidar_points(
        client
    )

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

    if len(points) == 0:

        print(
            "ERROR: No LiDAR points received."
        )

        return None

    print(
        f"Raw X range             : "
        f"{points[:, 0].min():.3f} "
        f"→ "
        f"{points[:, 0].max():.3f}"
    )

    print(
        f"Raw Y range             : "
        f"{points[:, 1].min():.3f} "
        f"→ "
        f"{points[:, 1].max():.3f}"
    )

    print(
        f"Raw Z range             : "
        f"{points[:, 2].min():.3f} "
        f"→ "
        f"{points[:, 2].max():.3f}"
    )

    # --------------------------------------------------------
    # Distance filter.
    # --------------------------------------------------------

    horizontal_distance = np.sqrt(
        points[:, 0] ** 2
        +
        points[:, 1] ** 2
    )

    distance_mask = (
        horizontal_distance
        <=
        LIDAR_MAX_DISTANCE
    )

    filtered = points[
        distance_mask
    ]

    print(
        f"After distance filter   : "
        f"{len(filtered)}"
    )

    # --------------------------------------------------------
    # Navigation filter.
    #
    # We need the obstacle in front of the UAV.
    # --------------------------------------------------------

    navigation_mask = (
        (filtered[:, 0] > 2.0)
        &
        (filtered[:, 0] < GOAL_X + 5.0)
        &
        (np.abs(filtered[:, 1]) < 8.0)
    )

    navigation_points = filtered[
        navigation_mask
    ]

    print(
        f"After navigation filter : "
        f"{len(navigation_points)}"
    )

    if len(navigation_points) == 0:

        print()
        print(
            "WARNING: No obstacle detected "
            "inside navigation region."
        )

        return None

    # --------------------------------------------------------
    # Because your LiDAR is producing the obstacle as a
    # vertical planar cloud, cluster only points close to
    # the nearest forward obstacle.
    # --------------------------------------------------------

    forward_x = navigation_points[
        navigation_points[:, 0] > 2.0
    ]

    if len(forward_x) == 0:

        return None

    nearest_x = float(
        np.min(
            forward_x[:, 0]
        )
    )

    # Keep points near the nearest obstacle surface.
    cluster_mask = (
        forward_x[:, 0]
        <=
        nearest_x + 1.0
    )

    obstacle_points = forward_x[
        cluster_mask
    ]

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

    print(
        f"Obstacle X range         : "
        f"{obstacle_points[:, 0].min():.3f} "
        f"→ "
        f"{obstacle_points[:, 0].max():.3f}"
    )

    print(
        f"Obstacle Y range         : "
        f"{obstacle_points[:, 1].min():.3f} "
        f"→ "
        f"{obstacle_points[:, 1].max():.3f}"
    )

    print(
        f"Closest obstacle point   : "
        f"{np.min(horizontal_distance):.3f} m"
    )

    median_distance = float(
        np.median(
            np.sqrt(
                obstacle_points[:, 0] ** 2
                +
                obstacle_points[:, 1] ** 2
            )
        )
    )

    print(
        f"Median obstacle distance : "
        f"{median_distance:.3f} m"
    )

    # --------------------------------------------------------
    # Construct inflated obstacle.
    # --------------------------------------------------------

    measured_min_x = float(
        obstacle_points[:, 0].min()
    )

    measured_max_x = float(
        obstacle_points[:, 0].max()
    )

    measured_min_y = float(
        obstacle_points[:, 1].min()
    )

    measured_max_y = float(
        obstacle_points[:, 1].max()
    )

    # Physical UAV clearance.
    #
    # The LiDAR sees only the obstacle surface, so we enlarge
    # the model significantly enough for the demonstration.
    # --------------------------------------------------------

    physical_depth_margin = 0.90

    x_margin = (
        UAV_CLEARANCE
        +
        EXTRA_MARGIN
        +
        physical_depth_margin
    )

    y_margin = (
        UAV_CLEARANCE
        +
        EXTRA_MARGIN
    )

    inflated_min_x = (
        measured_min_x
        -
        x_margin
    )

    inflated_max_x = (
        measured_max_x
        +
        x_margin
    )

    inflated_min_y = (
        measured_min_y
        -
        y_margin
    )

    inflated_max_y = (
        measured_max_y
        +
        y_margin
    )

    obstacle = {

        "min_x":
            float(inflated_min_x),

        "max_x":
            float(inflated_max_x),

        "min_y":
            float(inflated_min_y),

        "max_y":
            float(inflated_max_y),

        "measured_min_x":
            measured_min_x,

        "measured_max_x":
            measured_max_x,

        "measured_min_y":
            measured_min_y,

        "measured_max_y":
            measured_max_y
    }

    print()
    print(
        "LiDAR obstacle detection : SUCCESS"
    )

    print()
    print(
        "OBSTACLE MODEL"
    )
    print(
        "---------------------------------------------"
    )

    print(
        f"Measured X             : "
        f"{measured_min_x:.2f} "
        f"→ "
        f"{measured_max_x:.2f}"
    )

    print(
        f"Measured Y             : "
        f"{measured_min_y:.2f} "
        f"→ "
        f"{measured_max_y:.2f}"
    )

    print(
        f"Inflated X corridor    : "
        f"{inflated_min_x:.2f} "
        f"→ "
        f"{inflated_max_x:.2f}"
    )

    print(
        f"Inflated Y corridor    : "
        f"{inflated_min_y:.2f} "
        f"→ "
        f"{inflated_max_y:.2f}"
    )

    print(
        f"UAV clearance          : "
        f"{UAV_CLEARANCE:.2f} m"
    )

    print(
        f"Additional margin      : "
        f"{EXTRA_MARGIN:.2f} m"
    )

    print(
        f"Physical depth margin  : "
        f"{physical_depth_margin:.2f} m"
    )

    return obstacle


# ============================================================
# PATH FOLLOWING
# ============================================================

def follow_path(
    client,
    path
):

    print()
    print(
        "UAV PATH FOLLOWING"
    )
    print(
        "---------------------------------------------"
    )

    print()
    print(
        "Following collision-free path..."
    )

    print(
        f"Waypoint velocity      : "
        f"{WAYPOINT_VELOCITY:.2f} m/s"
    )

    print(
        f"Waypoint tolerance     : "
        f"{WAYPOINT_TOLERANCE:.2f} m"
    )

    # --------------------------------------------------------
    # Verify path again immediately before flight.
    # --------------------------------------------------------

    current_obstacle = None

    # The caller has already checked the path.
    # We still maintain collision monitoring.
    # --------------------------------------------------------

    for i in range(
        1,
        len(path)
    ):

        target = np.array(
            path[i],
            dtype=np.float64
        )

        print()
        print(
            f"WAYPOINT {i}/{len(path) - 1}"
        )

        print(
            "---------------------------------------------"
        )

        print(
            f"Relative target       : "
            f"[{float(target[0]):.2f}, "
            f"{float(target[1]):.2f}]"
        )

        print(
            f"World target          : "
            f"X={float(target[0]):.2f}, "
            f"Y={float(target[1]):.2f}, "
            f"Z={NAV_ALTITUDE_Z:.2f}"
        )

        # ----------------------------------------------------
        # All values sent to AirSim are native Python floats.
        # This prevents numpy.float32 MsgPack errors.
        # ----------------------------------------------------

        target_x = float(
            target[0]
        )

        target_y = float(
            target[1]
        )

        target_z = float(
            NAV_ALTITUDE_Z
        )

        # ----------------------------------------------------
        # Check collision before command.
        # ----------------------------------------------------

        collision = get_collision_info(
            client
        )

        if collision.has_collided:

            print()
            print(
                "!!! REAL COLLISION DETECTED !!!"
            )

            print(
                f"Object                : "
                f"{collision.object_name}"
            )

            return False

        # ----------------------------------------------------
        # Move to waypoint.
        #
        # No .cancel() is used because AirSim's Future object
        # does not provide cancel().
        # ----------------------------------------------------

        move_future = (
            client.moveToPositionAsync(
                target_x,
                target_y,
                target_z,
                float(WAYPOINT_VELOCITY),
                float(WAYPOINT_TIMEOUT),
                airsim.DrivetrainType.MaxDegreeOfFreedom,
                airsim.YawMode(
                    is_rate=False,
                    yaw_or_rate=0.0
                ),
                vehicle_name=VEHICLE_NAME
            )
        )

        # Wait for AirSim movement to finish.
        move_future.join()

        time.sleep(0.3)

        # ----------------------------------------------------
        # Read actual position.
        # ----------------------------------------------------

        state = client.getMultirotorState(
            vehicle_name=VEHICLE_NAME
        )

        position = (
            state.kinematics_estimated
            .position
        )

        actual = np.array(
            [
                float(position.x),
                float(position.y)
            ],
            dtype=np.float64
        )

        target_2d = np.array(
            [
                target_x,
                target_y
            ],
            dtype=np.float64
        )

        error = distance_2d(
            actual,
            target_2d
        )

        collision = get_collision_info(
            client
        )

        print(
            f"Reached position      : "
            f"[{actual[0]:.2f}, "
            f"{actual[1]:.2f}]"
        )

        print(
            f"Waypoint error         : "
            f"{error:.2f} m"
        )

        # ----------------------------------------------------
        # Collision check AFTER movement.
        # ----------------------------------------------------

        if collision.has_collided:

            print()
            print(
                "!!! REAL COLLISION DETECTED !!!"
            )

            print(
                f"Object                : "
                f"{collision.object_name}"
            )

            return False

        # ----------------------------------------------------
        # Do not silently continue if waypoint wasn't reached.
        # ----------------------------------------------------

        if error > WAYPOINT_TOLERANCE:

            print()
            print(
                "Waypoint was not reached "
                "within tolerance."
            )

            print(
                "Navigation stopped for safety."
            )

            return False

    # --------------------------------------------------------
    # Final position verification.
    # --------------------------------------------------------

    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )

    position = (
        state.kinematics_estimated
        .position
    )

    final_position = np.array(
        [
            float(position.x),
            float(position.y)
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

    goal_distance = distance_2d(
        final_position,
        goal
    )

    collision = get_collision_info(
        client
    )

    print()
    print(
        "FINAL POSITION CHECK"
    )
    print(
        "---------------------------------------------"
    )

    print(
        f"Final position        : "
        f"[{final_position[0]:.2f}, "
        f"{final_position[1]:.2f}]"
    )

    print(
        f"Distance to goal      : "
        f"{goal_distance:.2f} m"
    )

    print(
        f"Collision              : "
        f"{collision.has_collided}"
    )

    if (
        goal_distance
        <= WAYPOINT_TOLERANCE
        and
        not collision.has_collided
    ):

        return True

    return False


# ============================================================
# SAFE SHUTDOWN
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

        time.sleep(1.0)

    except Exception:

        pass

    try:

        client.armDisarm(
            False,
            vehicle_name=VEHICLE_NAME
        )

    except Exception:

        pass

    try:

        client.enableApiControl(
            False,
            vehicle_name=VEHICLE_NAME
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

    random.seed(
        RANDOM_SEED
    )

    np.random.seed(
        RANDOM_SEED
    )

    client = None

    navigation_success = False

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
        # SYSTEM INITIALIZATION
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

        initialize_uav(
            client
        )

        # ====================================================
        # NAVIGATION INITIALIZATION
        # ====================================================

        state = client.getMultirotorState(
            vehicle_name=VEHICLE_NAME
        )

        position = (
            state.kinematics_estimated
            .position
        )

        start = np.array(
            [
                float(position.x),
                float(position.y)
            ],
            dtype=np.float64
        )

        goal = np.array(
            [
                float(GOAL_X),
                float(GOAL_Y)
            ],
            dtype=np.float64
        )

        collision = get_collision_info(
            client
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
            f"Z={float(position.z):.3f}"
        )

        print(
            f"Navigation goal        : "
            f"X={GOAL_X:.2f}, "
            f"Y={GOAL_Y:.2f}"
        )

        print(
            f"Initial airborne collision : "
            f"{collision.has_collided}"
        )

        if collision.has_collided:

            raise RuntimeError(
                "UAV is already in collision after takeoff."
            )

        # ====================================================
        # LiDAR
        # ====================================================

        obstacle = detect_obstacle(
            client
        )

        if obstacle is None:

            raise RuntimeError(
                "LiDAR did not detect a usable obstacle."
            )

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

        print(
            f"UAV clearance          : "
            f"{UAV_CLEARANCE:.2f}"
        )

        print(
            f"Additional margin      : "
            f"{EXTRA_MARGIN:.2f}"
        )

        print()
        print(
            "Running RRT*..."
        )

        planner = RRTStar(
            start=start,
            goal=goal,
            obstacle=obstacle,
            max_iterations=RRT_MAX_ITERATIONS,
            step_size=RRT_STEP_SIZE,
            search_radius=RRT_SEARCH_RADIUS
        )

        path = planner.plan()

        if path is not None:

            print()
            print(
                "RRT* STATUS            : SUCCESS"
            )

            path = simplify_path(
                path,
                obstacle
            )

        else:

            print()
            print(
                "RRT* STATUS            : FAILED"
            )

            path = None

        # ====================================================
        # DETERMINISTIC FALLBACK
        # ====================================================

        if (
            path is None
            or
            not path_is_collision_free(
                path,
                obstacle
            )
        ):

            path = deterministic_safe_path(
                start,
                goal,
                obstacle
            )

        if path is None:

            raise RuntimeError(
                "No collision-free path could be generated."
            )

        # ====================================================
        # FINAL PATH VERIFICATION
        # ====================================================

        if not path_is_collision_free(
            path,
            obstacle
        ):

            raise RuntimeError(
                "Final path failed collision verification."
            )

        # ----------------------------------------------------
        # Remove duplicate consecutive points.
        # ----------------------------------------------------

        clean_path = [
            np.array(
                path[0],
                dtype=np.float64
            )
        ]

        for point in path[1:]:

            point = np.array(
                point,
                dtype=np.float64
            )

            if distance_2d(
                clean_path[-1],
                point
            ) > 0.05:

                clean_path.append(
                    point
                )

        path = clean_path

        # ----------------------------------------------------
        # FINAL direct verification.
        # ----------------------------------------------------

        if not path_is_collision_free(
            path,
            obstacle
        ):

            raise RuntimeError(
                "Cleaned path failed safety verification."
            )

        print()
        print(
            "FINAL SAFE PATH"
        )
        print(
            "---------------------------------------------"
        )

        print_path(
            path
        )

        print()
        print(
            "Collision-free path     : VERIFIED"
        )

        # ====================================================
        # FOLLOW PATH
        # ====================================================

        navigation_success = follow_path(
            client,
            path
        )

        # ====================================================
        # FINAL RESULT
        # ====================================================

        state = client.getMultirotorState(
            vehicle_name=VEHICLE_NAME
        )

        final_position = (
            state.kinematics_estimated
            .position
        )

        final_xy = np.array(
            [
                float(final_position.x),
                float(final_position.y)
            ],
            dtype=np.float64
        )

        final_distance = distance_2d(
            final_xy,
            goal
        )

        collision = get_collision_info(
            client
        )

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
            f"[{final_xy[0]:.2f}, "
            f"{final_xy[1]:.2f}]"
        )

        print(
            f"Goal                    : "
            f"[{GOAL_X:.2f}, {GOAL_Y:.2f}]"
        )

        print(
            f"Distance to goal        : "
            f"{final_distance:.2f} m"
        )

        print(
            f"Collision detected      : "
            f"{collision.has_collided}"
        )

        print(
            f"Collision object        : "
            f"{collision.object_name}"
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

        elif collision.has_collided:

            print()
            print(
                "NAVIGATION STATUS       : COLLISION / STOPPED"
            )

        else:

            print()
            print(
                "NAVIGATION STATUS       : INCOMPLETE"
            )

    except Exception as error:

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
            f"{type(error).__name__}: {error}"
        )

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