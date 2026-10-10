import airsim
import numpy as np
import math
import random
import time
import sys


# ============================================================
# LiDAR-BASED RRT* AUTONOMOUS UAV NAVIGATION
# Faculty Demonstration Version
# ============================================================

VEHICLE_NAME = "Drone1"
LIDAR_NAME = "Lidar1"

# ------------------------------------------------------------
# Navigation configuration
# ------------------------------------------------------------

GOAL = np.array([10.0, 0.0], dtype=float)

FLIGHT_Z = -2.50

# LiDAR processing
LIDAR_MAX_RANGE = 30.0
NAVIGATION_X_MIN = -1.0
NAVIGATION_X_MAX = 12.0
NAVIGATION_Y_LIMIT = 8.0

# Physical safety
UAV_RADIUS = 0.55
EXTRA_SAFETY_MARGIN = 1.80

# RRT*
RRT_MAX_ITERATIONS = 2500
RRT_STEP_SIZE = 0.75
RRT_SEARCH_RADIUS = 2.5

# Path following
WAYPOINT_VELOCITY = 0.65
FINAL_APPROACH_VELOCITY = 0.45
WAYPOINT_TOLERANCE = 0.45
GOAL_TOLERANCE = 0.50

# Movement timeout
WAYPOINT_TIMEOUT = 25.0

# Important:
# The final goal is approached only after the UAV has passed
# the obstacle in X direction.
FINAL_CLEARANCE_X = 2.5

# Number of LiDAR samples
LIDAR_SETTLE_TIME = 1.0


# ============================================================
# BASIC UTILITY FUNCTIONS
# ============================================================

def distance_2d(a, b):
    return float(np.linalg.norm(
        np.asarray(a, dtype=float) -
        np.asarray(b, dtype=float)
    ))


def calculate_path_length(path):
    if path is None or len(path) < 2:
        return 0.0

    total = 0.0

    for i in range(len(path) - 1):
        total += distance_2d(path[i], path[i + 1])

    return float(total)


def as_float(value):
    return float(value)


def python_point(point):
    """
    Convert NumPy point to ordinary Python floats.
    This is important because AirSim's msgpack layer
    cannot serialize numpy.float32.
    """
    p = np.asarray(point, dtype=float)

    return (
        float(p[0]),
        float(p[1])
    )


# ============================================================
# AIRSIM STATE FUNCTIONS
# ============================================================

def get_vehicle_position(client):
    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )

    p = state.kinematics_estimated.position

    return np.array(
        [
            float(p.x_val),
            float(p.y_val),
            float(p.z_val)
        ],
        dtype=float
    )


def get_collision_info(client):
    return client.simGetCollisionInfo(
        vehicle_name=VEHICLE_NAME
    )


def collision_detected(client):
    info = get_collision_info(client)
    return bool(info.has_collided)


def print_collision_info(client, title="COLLISION INFORMATION"):
    info = get_collision_info(client)

    print()
    print(title)
    print("-" * 45)
    print(f"Has collided : {bool(info.has_collided)}")
    print(f"Object name  : {info.object_name}")
    print(f"Object ID    : {info.object_id}")

    return bool(info.has_collided)


# ============================================================
# LIDAR
# ============================================================

def get_raw_lidar_points(client):

    data = client.getLidarData(
        lidar_name=LIDAR_NAME,
        vehicle_name=VEHICLE_NAME
    )

    if data is None:
        return np.empty((0, 3), dtype=float)

    if len(data.point_cloud) < 3:
        return np.empty((0, 3), dtype=float)

    raw = np.asarray(
        data.point_cloud,
        dtype=float
    )

    raw = raw.reshape((-1, 3))

    return raw


def process_lidar_points(points):

    if points is None or len(points) == 0:
        return np.empty((0, 2), dtype=float)

    points = np.asarray(points, dtype=float)

    # Remove invalid values
    points = points[
        np.isfinite(points).all(axis=1)
    ]

    if len(points) == 0:
        return np.empty((0, 2), dtype=float)

    # Horizontal distance
    horizontal_distance = np.sqrt(
        points[:, 0] ** 2 +
        points[:, 1] ** 2
    )

    # Basic range filter
    range_mask = (
        horizontal_distance > 0.5
    ) & (
        horizontal_distance < LIDAR_MAX_RANGE
    )

    points = points[range_mask]

    if len(points) == 0:
        return np.empty((0, 2), dtype=float)

    # --------------------------------------------------------
    # Navigation region filter
    #
    # Your AirSim setup is already producing the obstacle
    # around X = 6.5 m, so retain the forward navigation
    # corridor.
    # --------------------------------------------------------

    nav_mask = (
        (points[:, 0] >= NAVIGATION_X_MIN) &
        (points[:, 0] <= NAVIGATION_X_MAX) &
        (np.abs(points[:, 1]) <= NAVIGATION_Y_LIMIT)
    )

    filtered = points[nav_mask]

    if len(filtered) == 0:
        return np.empty((0, 2), dtype=float)

    return filtered[:, :2].astype(float)


def detect_obstacles(client):

    print()
    print("LIVE LiDAR OBSTACLE DETECTION")
    print("---------------------------------------------")
    print("Allowing LiDAR sensor to update...")

    time.sleep(LIDAR_SETTLE_TIME)

    raw = get_raw_lidar_points(client)

    print()
    print("LiDAR DEBUG")
    print("---------------------------------------------")
    print(
        f"Raw LiDAR points        : {len(raw)}"
    )

    if len(raw) == 0:
        print("No LiDAR data received.")
        return None

    print(
        f"Raw X range             : "
        f"{raw[:,0].min():.3f} → {raw[:,0].max():.3f}"
    )

    print(
        f"Raw Y range             : "
        f"{raw[:,1].min():.3f} → {raw[:,1].max():.3f}"
    )

    print(
        f"Raw Z range             : "
        f"{raw[:,2].min():.3f} → {raw[:,2].max():.3f}"
    )

    horizontal = np.sqrt(
        raw[:, 0] ** 2 +
        raw[:, 1] ** 2
    )

    print(
        f"Horizontal distance    : "
        f"{horizontal.min():.3f} → "
        f"{horizontal.max():.3f}"
    )

    obstacle_points = process_lidar_points(raw)

    print(
        f"After navigation filter : "
        f"{len(obstacle_points)}"
    )

    if len(obstacle_points) < 5:

        print()
        print("WARNING: Insufficient obstacle points detected.")

        return None

    print()
    print("OBSTACLE CLOUD")
    print("---------------------------------------------")

    print(
        f"Obstacle points detected : "
        f"{len(obstacle_points)}"
    )

    print(
        f"Obstacle X range         : "
        f"{obstacle_points[:,0].min():.3f} → "
        f"{obstacle_points[:,0].max():.3f}"
    )

    print(
        f"Obstacle Y range         : "
        f"{obstacle_points[:,1].min():.3f} → "
        f"{obstacle_points[:,1].max():.3f}"
    )

    distances = np.sqrt(
        obstacle_points[:,0] ** 2 +
        obstacle_points[:,1] ** 2
    )

    print(
        f"Closest obstacle point   : "
        f"{distances.min():.3f} m"
    )

    print(
        f"Median obstacle distance : "
        f"{np.median(distances):.3f} m"
    )

    print()
    print(
        "LiDAR obstacle detection : SUCCESS"
    )

    return obstacle_points


# ============================================================
# OBSTACLE MODEL
# ============================================================

def build_obstacle_model(obstacle_points):

    x_min = float(np.min(obstacle_points[:, 0]))
    x_max = float(np.max(obstacle_points[:, 0]))

    y_min = float(np.min(obstacle_points[:, 1]))
    y_max = float(np.max(obstacle_points[:, 1]))

    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0

    width_x = x_max - x_min
    width_y = y_max - y_min

    # Radius covering the obstacle itself
    obstacle_radius = max(
        width_x,
        width_y
    ) / 2.0

    # Add UAV body radius and safety margin
    safe_radius = (
        obstacle_radius +
        UAV_RADIUS +
        EXTRA_SAFETY_MARGIN
    )

    # Minimum practical radius for the faculty demo
    safe_radius = max(
        safe_radius,
        2.5
    )

    model = {
        "center": np.array(
            [center_x, center_y],
            dtype=float
        ),
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "radius": float(safe_radius)
    }

    print()
    print("OBSTACLE MODEL")
    print("---------------------------------------------")

    print(
        f"Obstacle center          : "
        f"[{center_x:.2f}, {center_y:.2f}]"
    )

    print(
        f"Obstacle X extent        : "
        f"{x_min:.2f} → {x_max:.2f}"
    )

    print(
        f"Obstacle Y extent        : "
        f"{y_min:.2f} → {y_max:.2f}"
    )

    print(
        f"Safety radius            : "
        f"{safe_radius:.2f} m"
    )

    return model


# ============================================================
# GEOMETRY / COLLISION CHECKING
# ============================================================

def point_in_obstacle(point, obstacle):

    p = np.asarray(point, dtype=float)

    center = obstacle["center"]

    distance = np.linalg.norm(
        p - center
    )

    return bool(
        distance <= obstacle["radius"]
    )


def point_segment_distance(point, a, b):

    p = np.asarray(point, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    ab = b - a

    denominator = np.dot(ab, ab)

    if denominator < 1e-12:
        return float(
            np.linalg.norm(p - a)
        )

    t = np.dot(
        p - a,
        ab
    ) / denominator

    t = max(
        0.0,
        min(1.0, float(t))
    )

    closest = a + t * ab

    return float(
        np.linalg.norm(p - closest)
    )


def segment_collision(a, b, obstacle):

    distance = point_segment_distance(
        obstacle["center"],
        a,
        b
    )

    return bool(
        distance <= obstacle["radius"]
    )


def path_collision(path, obstacle):

    if path is None or len(path) < 2:
        return True

    for i in range(len(path) - 1):

        if segment_collision(
            path[i],
            path[i + 1],
            obstacle
        ):
            return True

    return False


# ============================================================
# RRT* NODE
# ============================================================

class RRTNode:

    def __init__(
        self,
        position,
        parent=None,
        cost=0.0
    ):

        self.position = np.asarray(
            position,
            dtype=float
        )

        self.parent = parent

        self.cost = float(cost)


# ============================================================
# RRT* FUNCTIONS
# ============================================================

def sample_random_point():

    x = random.uniform(
        0.0,
        10.5
    )

    y = random.uniform(
        -7.0,
        7.0
    )

    return np.array(
        [x, y],
        dtype=float
    )


def nearest_node(nodes, point):

    distances = [
        distance_2d(
            node.position,
            point
        )
        for node in nodes
    ]

    return nodes[
        int(np.argmin(distances))
    ]


def steer(from_point, to_point):

    direction = (
        np.asarray(to_point, dtype=float) -
        np.asarray(from_point, dtype=float)
    )

    distance = np.linalg.norm(direction)

    if distance <= RRT_STEP_SIZE:

        return np.asarray(
            to_point,
            dtype=float
        )

    direction = (
        direction / distance
    )

    result = (
        np.asarray(from_point, dtype=float) +
        direction * RRT_STEP_SIZE
    )

    return result.astype(float)


def near_nodes(nodes, point):

    radius = RRT_SEARCH_RADIUS

    result = []

    for node in nodes:

        if distance_2d(
            node.position,
            point
        ) <= radius:

            result.append(node)

    return result


def choose_parent(
    near,
    nearest,
    new_position,
    obstacle
):

    best_parent = nearest

    best_cost = (
        nearest.cost +
        distance_2d(
            nearest.position,
            new_position
        )
    )

    for node in near:

        if segment_collision(
            node.position,
            new_position,
            obstacle
        ):
            continue

        cost = (
            node.cost +
            distance_2d(
                node.position,
                new_position
            )
        )

        if cost < best_cost:

            best_cost = cost
            best_parent = node

    return best_parent, best_cost


def extract_path(node):

    path = []

    current = node

    while current is not None:

        path.append(
            current.position.copy()
        )

        current = current.parent

    path.reverse()

    return [
        np.asarray(
            p,
            dtype=float
        )
        for p in path
    ]


def rrt_star(
    start,
    goal,
    obstacle
):

    start = np.asarray(
        start,
        dtype=float
    )

    goal = np.asarray(
        goal,
        dtype=float
    )

    if point_in_obstacle(
        start,
        obstacle
    ):
        return None

    if point_in_obstacle(
        goal,
        obstacle
    ):
        return None

    nodes = [
        RRTNode(start)
    ]

    best_goal_node = None
    best_goal_cost = float("inf")

    for iteration in range(
        RRT_MAX_ITERATIONS
    ):

        # Goal bias
        if random.random() < 0.15:
            sample = goal.copy()
        else:
            sample = sample_random_point()

        nearest = nearest_node(
            nodes,
            sample
        )

        new_position = steer(
            nearest.position,
            sample
        )

        # New point itself cannot be inside obstacle
        if point_in_obstacle(
            new_position,
            obstacle
        ):
            continue

        # New edge cannot cross obstacle
        if segment_collision(
            nearest.position,
            new_position,
            obstacle
        ):
            continue

        near = near_nodes(
            nodes,
            new_position
        )

        parent, cost = choose_parent(
            near,
            nearest,
            new_position,
            obstacle
        )

        new_node = RRTNode(
            new_position,
            parent,
            cost
        )

        nodes.append(
            new_node
        )

        # Rewire
        for node in near:

            if node is parent:
                continue

            if segment_collision(
                new_node.position,
                node.position,
                obstacle
            ):
                continue

            new_cost = (
                new_node.cost +
                distance_2d(
                    new_node.position,
                    node.position
                )
            )

            if new_cost < node.cost:

                node.parent = new_node
                node.cost = new_cost

        # Check connection to goal
        goal_distance = distance_2d(
            new_position,
            goal
        )

        if goal_distance <= RRT_STEP_SIZE * 1.5:

            if not segment_collision(
                new_position,
                goal,
                obstacle
            ):

                total_cost = (
                    new_node.cost +
                    goal_distance
                )

                if total_cost < best_goal_cost:

                    best_goal_cost = total_cost

                    best_goal_node = RRTNode(
                        goal,
                        new_node,
                        total_cost
                    )

        # Directly connect when possible
        if (
            iteration > 300
            and
            not segment_collision(
                new_position,
                goal,
                obstacle
            )
        ):

            if goal_distance < 1.5:

                best_goal_node = RRTNode(
                    goal,
                    new_node,
                    new_node.cost +
                    goal_distance
                )

                break

    if best_goal_node is None:
        return None

    return extract_path(
        best_goal_node
    )


# ============================================================
# IMPORTANT FINAL-APPROACH LOGIC
# ============================================================

def create_safe_goal_approach(
    path,
    obstacle
):

    if path is None or len(path) < 2:
        return None

    center_x = float(
        obstacle["center"][0]
    )

    radius = float(
        obstacle["radius"]
    )

    # We do NOT want the UAV to make a diagonal
    # final approach across the obstacle.
    #
    # Instead:
    #
    #       obstacle
    #          |
    #          |
    #          +-------> safe X
    #                         |
    #                         |
    #                         GOAL
    #
    # This is the important fix for your previous run.

    staging_x = max(
        float(GOAL[0]),
        center_x + radius + FINAL_CLEARANCE_X
    )

    # Since the actual goal is X=10, don't generate
    # a staging point beyond the goal.
    staging_x = min(
        staging_x,
        float(GOAL[0])
    )

    # Determine which side the RRT path used.
    last_safe = path[-2]

    if last_safe[1] >= 0:
        side = 1.0
    else:
        side = -1.0

    staging_y = (
        side *
        max(
            radius + 0.8,
            3.5
        )
    )

    staging = np.array(
        [
            staging_x,
            staging_y
        ],
        dtype=float
    )

    # Remove duplicate final goal points
    cleaned = []

    for p in path:

        p = np.asarray(
            p,
            dtype=float
        )

        if len(cleaned) == 0:
            cleaned.append(p)
            continue

        if distance_2d(
            cleaned[-1],
            p
        ) > 0.15:

            cleaned.append(p)

    # Remove any original final points
    # and insert controlled staging point.
    while len(cleaned) > 0 and \
            cleaned[-1][0] >= float(GOAL[0]) - 0.1:

        cleaned.pop()

    if len(cleaned) == 0:
        cleaned = [
            np.array([0.0, 0.0])
        ]

    # Keep path points only until the UAV is
    # safely around the obstacle.
    result = []

    for p in cleaned:

        if p[0] < (
            obstacle["x_max"] + 1.0
        ):

            result.append(p)

    if len(result) == 0:
        result.append(
            np.array([0.0, 0.0])
        )

    # Add staging point
    result.append(
        staging
    )

    # Add final goal
    result.append(
        GOAL.copy()
    )

    # Validate every segment
    for i in range(
        len(result) - 1
    ):

        if segment_collision(
            result[i],
            result[i + 1],
            obstacle
        ):

            # If the staging route itself is unsafe,
            # create a stronger side offset.
            stronger_y = side * max(
                radius + 1.5,
                4.5
            )

            staging = np.array(
                [
                    float(GOAL[0]),
                    stronger_y
                ],
                dtype=float
            )

            result = []

            for p in cleaned:

                if p[0] < (
                    obstacle["x_max"] + 1.0
                ):
                    result.append(p)

            if len(result) == 0:
                result.append(
                    np.array([0.0, 0.0])
                )

            result.append(staging)
            result.append(GOAL.copy())

            break

    return result


# ============================================================
# PATH SIMPLIFICATION
# ============================================================

def simplify_path(
    path,
    obstacle
):

    if path is None or len(path) < 3:
        return path

    simplified = [
        np.asarray(
            path[0],
            dtype=float
        )
    ]

    i = 0

    while i < len(path) - 1:

        best = i + 1

        for j in range(
            len(path) - 1,
            i,
            -1
        ):

            if not segment_collision(
                path[i],
                path[j],
                obstacle
            ):

                best = j
                break

        simplified.append(
            np.asarray(
                path[best],
                dtype=float
            )
        )

        i = best

    return simplified


# ============================================================
# PRINT PATH
# ============================================================

def print_path(path):

    print()
    print("RRT* PATH")
    print("---------------------------------------------")

    for i, p in enumerate(path):

        print(
            f"{i:02d}: "
            f"X={float(p[0]):7.3f}, "
            f"Y={float(p[1]):7.3f}"
        )


# ============================================================
# FOLLOW PATH
# ============================================================

def follow_path(
    client,
    path,
    start_world
):

    print()
    print("=" * 65)
    print("                 UAV PATH FOLLOWING")
    print("=" * 65)

    print()
    print("Following RRT* safe path...")
    print(
        f"Waypoint velocity      : "
        f"{WAYPOINT_VELOCITY:.2f} m/s"
    )

    print(
        f"Waypoint tolerance     : "
        f"{WAYPOINT_TOLERANCE:.2f} m"
    )

    for i in range(
        1,
        len(path)
    ):

        target = np.asarray(
            path[i],
            dtype=float
        )

        current = get_vehicle_position(
            client
        )

        current_relative = np.array(
            [
                float(current[0]) -
                float(start_world[0]),

                float(current[1]) -
                float(start_world[1])
            ],
            dtype=float
        )

        remaining = distance_2d(
            current_relative,
            GOAL
        )

        is_final = (
            i == len(path) - 1
        )

        # Final movement is deliberately slower.
        if is_final:
            velocity = FINAL_APPROACH_VELOCITY
        else:
            velocity = WAYPOINT_VELOCITY

        print()
        print(
            f"WAYPOINT {i}/{len(path)-1}"
        )

        print("---------------------------------------------")

        print(
            f"Relative target       : "
            f"[{target[0]:.2f}, "
            f"{target[1]:.2f}]"
        )

        world_x = (
            float(start_world[0]) +
            float(target[0])
        )

        world_y = (
            float(start_world[1]) +
            float(target[1])
        )

        world_z = float(FLIGHT_Z)

        print(
            f"World target          : "
            f"X={world_x:.2f}, "
            f"Y={world_y:.2f}, "
            f"Z={world_z:.2f}"
        )

        # ----------------------------------------------------
        # IMPORTANT:
        # Every argument passed to AirSim is a Python float.
        # ----------------------------------------------------

        client.moveToPositionAsync(
            float(world_x),
            float(world_y),
            float(world_z),
            float(velocity),
            timeout_sec=float(
                WAYPOINT_TIMEOUT
            ),
            drivetrain=airsim.DrivetrainType.ForwardOnly,
            yaw_mode=airsim.YawMode(
                is_rate=False,
                yaw_or_rate=0.0
            ),
            vehicle_name=VEHICLE_NAME
        ).join()

        # ----------------------------------------------------
        # Check actual UAV position
        # ----------------------------------------------------

        actual = get_vehicle_position(
            client
        )

        actual_relative = np.array(
            [
                float(actual[0]) -
                float(start_world[0]),

                float(actual[1]) -
                float(start_world[1])
            ],
            dtype=float
        )

        error = distance_2d(
            actual_relative,
            target
        )

        print(
            f"Reached position      : "
            f"[{actual_relative[0]:.2f}, "
            f"{actual_relative[1]:.2f}]"
        )

        print(
            f"Waypoint error         : "
            f"{error:.2f} m"
        )

        # ----------------------------------------------------
        # Collision check
        # ----------------------------------------------------

        info = get_collision_info(
            client
        )

        if info.has_collided:

            print()
            print(
                "!!! COLLISION DETECTED !!!"
            )

            print(
                f"Object                : "
                f"{info.object_name}"
            )

            return False

        # ----------------------------------------------------
        # Final target check
        # ----------------------------------------------------

        if is_final:

            final_distance = distance_2d(
                actual_relative,
                GOAL
            )

            if final_distance <= GOAL_TOLERANCE:

                print()
                print(
                    "GOAL REACHED SUCCESSFULLY"
                )

                return True

            else:

                print()
                print(
                    "Final approach stopped "
                    "outside goal tolerance."
                )

                return False

    return False


# ============================================================
# MAIN
# ============================================================

def main():

    client = None

    navigation_success = False
    obstacle_points = None
    obstacle = None
    path = None

    print()
    print("=" * 65)
    print(
        "       LiDAR-BASED RRT* AUTONOMOUS UAV NAVIGATION"
    )
    print("=" * 65)

    try:

        # ====================================================
        # 1. CONNECTION
        # ====================================================

        print()
        print("[1] SYSTEM INITIALIZATION")
        print("---------------------------------------------")

        print("Connecting to AirSim...")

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
        # 2. UAV INITIALIZATION
        # ====================================================

        print()
        print("[2] UAV INITIALIZATION")
        print("---------------------------------------------")

        print(
            "Resetting simulation..."
        )

        client.reset()

        time.sleep(1.5)

        # ----------------------------------------------------
        # Initial collision on Ground_6 is ignored.
        # This is the known AirSim ground-contact state.
        # ----------------------------------------------------

        initial_collision = get_collision_info(
            client
        )

        if initial_collision.has_collided:

            print()
            print(
                "Initial AirSim collision flag detected."
            )

            print(
                f"Collision object         : "
                f"{initial_collision.object_name}"
            )

            print(
                "This is expected when the UAV "
                "is resting on the ground."
            )

        # ----------------------------------------------------
        # API control
        # ----------------------------------------------------

        client.enableApiControl(
            True,
            vehicle_name=VEHICLE_NAME
        )

        client.armDisarm(
            True,
            vehicle_name=VEHICLE_NAME
        )

        print()
        print("Taking off...")

        client.takeoffAsync(
            vehicle_name=VEHICLE_NAME
        ).join()

        time.sleep(1.0)

        position = get_vehicle_position(
            client
        )

        collision = collision_detected(
            client
        )

        print()
        print("AFTER TAKEOFF")
        print("---------------------------------------------")

        print(
            f"Position                : "
            f"X={position[0]:.3f}, "
            f"Y={position[1]:.3f}, "
            f"Z={position[2]:.3f}"
        )

        print(
            f"Collision               : "
            f"{collision}"
        )

        if collision:

            print()
            print(
                "ERROR: UAV is still colliding "
                "after takeoff."
            )

            return 1

        print(
            "Takeoff safety check    : PASS"
        )

        # ----------------------------------------------------
        # Safe altitude
        # ----------------------------------------------------

        print()
        print(
            "Moving to safe altitude..."
        )

        client.moveToZAsync(
            float(FLIGHT_Z),
            1.0,
            vehicle_name=VEHICLE_NAME
        ).join()

        time.sleep(1.0)

        position = get_vehicle_position(
            client
        )

        collision = collision_detected(
            client
        )

        print()
        print("SAFE-ALTITUDE CHECK")
        print("---------------------------------------------")

        print(
            f"Position                : "
            f"X={position[0]:.3f}, "
            f"Y={position[1]:.3f}, "
            f"Z={position[2]:.3f}"
        )

        print(
            f"UAV status              : "
            f"AIRBORNE"
        )

        print(
            f"Flight altitude         : "
            f"{abs(position[2]):.2f} m"
        )

        print(
            f"Collision state         : "
            f"{'COLLISION' if collision else 'CLEAR'}"
        )

        if collision:

            print()
            print(
                "ERROR: Collision after "
                "safe-altitude movement."
            )

            return 1

        # ====================================================
        # 3. NAVIGATION INITIALIZATION
        # ====================================================

        start_world = position.copy()

        print()
        print("[3] NAVIGATION INITIALIZATION")
        print("---------------------------------------------")

        print(
            f"Navigation start        : "
            f"X={start_world[0]:.3f}, "
            f"Y={start_world[1]:.3f}, "
            f"Z={start_world[2]:.3f}"
        )

        print(
            f"Navigation goal         : "
            f"X={GOAL[0]:.2f}, "
            f"Y={GOAL[1]:.2f}"
        )

        print(
            f"Initial airborne collision : "
            f"{collision_detected(client)}"
        )

        # ====================================================
        # 4. LiDAR
        # ====================================================

        obstacle_points = detect_obstacles(
            client
        )

        if obstacle_points is None:

            print()
            print(
                "ERROR: LiDAR did not provide "
                "a usable obstacle cloud."
            )

            return 1

        # ====================================================
        # 5. OBSTACLE MODEL
        # ====================================================

        obstacle = build_obstacle_model(
            obstacle_points
        )

        # ====================================================
        # 6. RRT*
        # ====================================================

        print()
        print("[5] RRT* PATH PLANNING")
        print("---------------------------------------------")

        print()
        print("RRT* configuration")

        print(
            f"Start                  : "
            f"[{GOAL[0]-GOAL[0]:.1f}, "
            f"{GOAL[1]:.1f}]"
        )

        print(
            f"Goal                   : "
            f"[{GOAL[0]:.1f}, "
            f"{GOAL[1]:.1f}]"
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
            f"Safety obstacle radius : "
            f"{obstacle['radius']:.2f}"
        )

        print()
        print("Running RRT*...")

        random.seed(42)

        # ----------------------------------------------------
        # Start position in navigation coordinates.
        # ----------------------------------------------------

        start_relative = np.array(
            [0.0, 0.0],
            dtype=float
        )

        path = rrt_star(
            start_relative,
            GOAL,
            obstacle
        )

        if path is None:

            print()
            print(
                "RRT* STATUS            : FAILED"
            )

            print(
                "No collision-free path found."
            )

            return 1

        # ----------------------------------------------------
        # Simplify
        # ----------------------------------------------------

        path = simplify_path(
            path,
            obstacle
        )

        # ----------------------------------------------------
        # Critical final-approach correction
        # ----------------------------------------------------

        safe_path = create_safe_goal_approach(
            path,
            obstacle
        )

        if safe_path is None:

            print()
            print(
                "ERROR: Could not construct "
                "safe final approach."
            )

            return 1

        # Validate complete path
        if path_collision(
            safe_path,
            obstacle
        ):

            print()
            print(
                "ERROR: Final path validation failed."
            )

            return 1

        path = safe_path

        path_length = calculate_path_length(
            path
        )

        print()
        print(
            "RRT* STATUS            : SUCCESS"
        )

        print(
            f"Number of waypoints    : "
            f"{len(path)}"
        )

        print(
            f"Path length            : "
            f"{path_length:.3f} m"
        )

        print_path(path)

        print()
        print(
            f"Safety margin          : "
            f"{obstacle['radius']:.2f} m"
        )

        print(
            "Collision-free path    : GENERATED"
        )

        # ====================================================
        # PATH FOLLOWING
        # ====================================================

        navigation_success = follow_path(
            client,
            path,
            start_world
        )

        # ====================================================
        # FINAL RESULT
        # ====================================================

        final_position = get_vehicle_position(
            client
        )

        final_relative = np.array(
            [
                float(final_position[0]) -
                float(start_world[0]),

                float(final_position[1]) -
                float(start_world[1])
            ],
            dtype=float
        )

        final_distance = distance_2d(
            final_relative,
            GOAL
        )

        final_collision = collision_detected(
            client
        )

        print()
        print("=" * 65)
        print("             FINAL NAVIGATION RESULT")
        print("=" * 65)

        print(
            f"Final relative position : "
            f"[{final_relative[0]:.2f}, "
            f"{final_relative[1]:.2f}]"
        )

        print(
            f"Goal                    : "
            f"[{GOAL[0]:.2f}, "
            f"{GOAL[1]:.2f}]"
        )

        print(
            f"Distance to goal        : "
            f"{final_distance:.2f} m"
        )

        print(
            f"Collision detected      : "
            f"{'YES' if final_collision else 'NO'}"
        )

        target_reached = (
            final_distance <=
            GOAL_TOLERANCE
        )

        print(
            f"Target reached          : "
            f"{'YES' if target_reached else 'NO'}"
        )

        if (
            navigation_success
            and
            target_reached
            and
            not final_collision
        ):

            print()
            print(
                "NAVIGATION STATUS       : SUCCESS"
            )

            navigation_success = True

        else:

            print()
            print(
                "NAVIGATION STATUS       : "
                "INCOMPLETE / STOPPED"
            )

            navigation_success = False

        return (
            0 if navigation_success
            else 1
        )

    except KeyboardInterrupt:

        print()
        print(
            "Demonstration interrupted "
            "by user."
        )

        return 1

    except Exception as exc:

        print()
        print("=" * 65)
        print("ERROR")
        print("=" * 65)

        print(
            f"{type(exc).__name__}: {exc}"
        )

        return 1

    finally:

        # ====================================================
        # SHUTDOWN
        # ====================================================

        if client is not None:

            print()
            print("[6] UAV SHUTDOWN")
            print("---------------------------------------------")

            try:

                print(
                    "Stopping UAV movement..."
                )

                client.moveByVelocityAsync(
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    vehicle_name=VEHICLE_NAME
                ).join()

            except Exception:
                pass

            try:

                print(
                    "Landing UAV..."
                )

                client.landAsync(
                    vehicle_name=VEHICLE_NAME
                ).join()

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

            print()
            print("=" * 65)
            print(
                "              DEMONSTRATION COMPLETE"
            )
            print("=" * 65)


# ============================================================
# PROGRAM ENTRY
# ============================================================

if __name__ == "__main__":

    result = main()

    sys.exit(result)