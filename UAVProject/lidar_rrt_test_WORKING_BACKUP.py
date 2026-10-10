import airsim
import numpy as np
import time
import math
import sys

from rrt_star import RRTStar


# ============================================================
# CONFIGURATION
# ============================================================

AIRSIM_IP = "127.0.0.1"

VEHICLE_NAME = "Drone1"
LIDAR_NAME = "Lidar1"

# Navigation
GOAL_RELATIVE = np.array(
    [10.0, 0.0],
    dtype=np.float32
)

FLIGHT_Z = -2.5

# RRT*
MAX_ITERATIONS = 3000
STEP_SIZE = 0.8
SEARCH_RADIUS = 2.0
OBSTACLE_RADIUS = 1.0

# LiDAR filtering
MIN_HORIZONTAL_DISTANCE = 0.5
MAX_HORIZONTAL_DISTANCE = 15.0

# We deliberately use a broad vertical window.
# The previous -1.0 to +1.5 filter was rejecting the
# complete LiDAR scan in the current AirSim configuration.
MIN_Z_RELATIVE = -5.0
MAX_Z_RELATIVE = 5.0

# Path following
WAYPOINT_TIMEOUT = 8.0
POSITION_TOLERANCE = 0.55

# Do not treat the initial ground contact flag as a flight collision.
IGNORE_INITIAL_GROUND_COLLISION = True


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def distance_2d(a, b):

    return float(
        np.linalg.norm(
            np.array(a[:2]) -
            np.array(b[:2])
        )
    )


def get_vehicle_position(client):

    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )

    p = state.kinematics_estimated.position

    return np.array(
        [
            p.x_val,
            p.y_val,
            p.z_val
        ],
        dtype=np.float32
    )


def get_collision_info(client):

    return client.simGetCollisionInfo(
        vehicle_name=VEHICLE_NAME
    )


def collision_detected(client):

    info = get_collision_info(client)

    return bool(info.has_collided)


def print_collision_info(client):

    info = get_collision_info(client)

    print(
        f"Collision flag          : "
        f"{info.has_collided}"
    )

    print(
        f"Collision object        : "
        f"{info.object_name}"
    )


# ============================================================
# LIDAR
# ============================================================

def get_raw_lidar_points(client):

    data = client.getLidarData(
        lidar_name=LIDAR_NAME,
        vehicle_name=VEHICLE_NAME
    )

    if len(data.point_cloud) < 3:

        return np.empty(
            (0, 3),
            dtype=np.float32
        )

    points = np.array(
        data.point_cloud,
        dtype=np.float32
    ).reshape(
        -1,
        3
    )

    return points


def remove_invalid_points(points):

    if len(points) == 0:

        return points

    mask = np.isfinite(
        points
    ).all(
        axis=1
    )

    return points[mask]


def extract_obstacles(points):

    if len(points) == 0:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    # --------------------------------------------------------
    # Horizontal distance from LiDAR origin
    # --------------------------------------------------------

    horizontal_distance = np.sqrt(
        points[:, 0] ** 2 +
        points[:, 1] ** 2
    )

    mask_distance = (
        (horizontal_distance >= MIN_HORIZONTAL_DISTANCE)
        &
        (horizontal_distance <= MAX_HORIZONTAL_DISTANCE)
    )

    filtered = points[
        mask_distance
    ]

    # --------------------------------------------------------
    # Broad Z filtering
    # --------------------------------------------------------

    if len(filtered) == 0:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    mask_height = (
        (filtered[:, 2] >= MIN_Z_RELATIVE)
        &
        (filtered[:, 2] <= MAX_Z_RELATIVE)
    )

    filtered = filtered[
        mask_height
    ]

    if len(filtered) == 0:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    # --------------------------------------------------------
    # Convert to 2-D obstacle cloud
    # --------------------------------------------------------

    obstacle_points = filtered[:, :2]

    return obstacle_points.astype(
        np.float32
    )


def remove_far_background(points):

    """
    Keep the nearest LiDAR returns.

    This prevents a large ground/background cloud from
    dominating the RRT* obstacle representation.
    """

    if len(points) == 0:

        return points

    distances = np.linalg.norm(
        points,
        axis=1
    )

    # Keep points that are within the nearest 40% distance
    threshold = np.percentile(
        distances,
        40
    )

    selected = points[
        distances <= threshold
    ]

    return selected


def debug_lidar(points):

    print()
    print("LiDAR DEBUG")
    print("---------------------------------------------")

    print(
        f"Raw LiDAR points        : {len(points)}"
    )

    if len(points) == 0:

        print(
            "No LiDAR returns received."
        )

        return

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

    print(
        f"Raw Z range             : "
        f"{points[:,2].min():.3f} "
        f"→ "
        f"{points[:,2].max():.3f}"
    )

    horizontal = np.sqrt(
        points[:,0] ** 2 +
        points[:,1] ** 2
    )

    print(
        f"Horizontal distance    : "
        f"{horizontal.min():.3f} "
        f"→ "
        f"{horizontal.max():.3f}"
    )


# ============================================================
# PATH FUNCTIONS
# ============================================================

def calculate_path_length(path):

    if path is None:
        return float("inf")

    if len(path) < 2:
        return 0.0

    total = 0.0

    for i in range(
        1,
        len(path)
    ):

        total += np.linalg.norm(
            np.array(path[i]) -
            np.array(path[i - 1])
        )

    return float(total)


def print_path(path):

    print()
    print("RRT* PATH")
    print("---------------------------------------------")

    for i, point in enumerate(path):

        print(
            f"{i:02d}: "
            f"X={point[0]:7.3f}, "
            f"Y={point[1]:7.3f}"
        )


# ============================================================
# UAV MOVEMENT
# ============================================================

def move_to_relative_waypoint(
    client,
    start_world,
    waypoint
):

    target_x = (
        float(start_world[0])
        +
        float(waypoint[0])
    )

    target_y = (
        float(start_world[1])
        +
        float(waypoint[1])
    )

    target_z = FLIGHT_Z

    print()
    print(
        f"Moving to relative waypoint "
        f"[{waypoint[0]:.2f}, {waypoint[1]:.2f}]"
    )

    print(
        f"World target: "
        f"X={target_x:.2f}, "
        f"Y={target_y:.2f}, "
        f"Z={target_z:.2f}"
    )

    client.moveToPositionAsync(
        target_x,
        target_y,
        target_z,
        1.5,
        drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
        yaw_mode=airsim.YawMode(
            is_rate=False,
            yaw_or_rate=0
        ),
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(0.3)

    current = get_vehicle_position(
        client
    )

    current_relative = np.array(
        [
            current[0] - start_world[0],
            current[1] - start_world[1]
        ],
        dtype=np.float32
    )

    error = distance_2d(
        current_relative,
        waypoint
    )

    print(
        f"Reached position: "
        f"[{current_relative[0]:.2f}, "
        f"{current_relative[1]:.2f}]"
    )

    print(
        f"Waypoint error: "
        f"{error:.2f} m"
    )

    return error


# ============================================================
# MAIN
# ============================================================

client = None

navigation_success = False
navigation_collision = False

try:

    # ========================================================
    # HEADER
    # ========================================================

    print()
    print("=" * 65)
    print(
        "       LiDAR-BASED RRT* AUTONOMOUS UAV NAVIGATION"
    )
    print("=" * 65)

    # ========================================================
    # CONNECTION
    # ========================================================

    print()
    print("[1] SYSTEM INITIALIZATION")
    print("---------------------------------------------")

    client = airsim.MultirotorClient(
        ip=AIRSIM_IP
    )

    print(
        "Connecting to AirSim..."
    )

    client.confirmConnection()

    print()
    print(
        "AirSim connection       : SUCCESS"
    )

    print(
        f"Vehicle                 : {VEHICLE_NAME}"
    )

    print(
        f"LiDAR sensor            : {LIDAR_NAME}"
    )

    # ========================================================
    # UAV INITIALIZATION
    # ========================================================

    print()
    print("[2] UAV INITIALIZATION")
    print("---------------------------------------------")

    print(
        "Resetting simulation..."
    )

    client.reset()

    time.sleep(2)

    # API control
    client.enableApiControl(
        True,
        vehicle_name=VEHICLE_NAME
    )

    client.armDisarm(
        True,
        vehicle_name=VEHICLE_NAME
    )

    # --------------------------------------------------------
    # Initial collision is normally ground contact.
    # --------------------------------------------------------

    initial_collision = collision_detected(
        client
    )

    if initial_collision:

        info = get_collision_info(
            client
        )

        print()
        print(
            "Initial AirSim collision flag detected."
        )

        print(
            f"Collision object         : "
            f"{info.object_name}"
        )

        print(
            "This is expected when the UAV "
            "is resting on the ground."
        )

    print()
    print(
        "Taking off..."
    )

    client.takeoffAsync(
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(1)

    position = get_vehicle_position(
        client
    )

    takeoff_collision = collision_detected(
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
        f"X={position[0]:.3f}, "
        f"Y={position[1]:.3f}, "
        f"Z={position[2]:.3f}"
    )

    print(
        f"Collision               : "
        f"{takeoff_collision}"
    )

    if takeoff_collision:

        print()
        print(
            "ERROR: UAV is still colliding "
            "after takeoff."
        )

        raise RuntimeError(
            "Takeoff collision detected."
        )

    print(
        "Takeoff safety check    : PASS"
    )

    # ========================================================
    # SAFE ALTITUDE
    # ========================================================

    print()
    print(
        "Moving to safe altitude..."
    )

    client.moveToZAsync(
        FLIGHT_Z,
        1.0,
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(1)

    start_position = get_vehicle_position(
        client
    )

    safe_collision = collision_detected(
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
        f"X={start_position[0]:.3f}, "
        f"Y={start_position[1]:.3f}, "
        f"Z={start_position[2]:.3f}"
    )

    print(
        f"Collision               : "
        f"{safe_collision}"
    )

    print(
        "UAV status              : AIRBORNE"
    )

    print(
        f"Flight altitude         : "
        f"{abs(start_position[2]):.2f} m"
    )

    if safe_collision:

        print()
        print(
            "ERROR: Collision after "
            "safe-altitude movement."
        )

        raise RuntimeError(
            "UAV entered collision state."
        )

    print(
        "Collision state         : CLEAR"
    )

    # ========================================================
    # NAVIGATION INITIALIZATION
    # ========================================================

    print()
    print(
        "[3] NAVIGATION INITIALIZATION"
    )

    print(
        "---------------------------------------------"
    )

    print(
        f"Navigation start        : "
        f"X={start_position[0]:.3f}, "
        f"Y={start_position[1]:.3f}, "
        f"Z={start_position[2]:.3f}"
    )

    print(
        f"Navigation goal         : "
        f"X={GOAL_RELATIVE[0]:.2f}, "
        f"Y={GOAL_RELATIVE[1]:.2f}"
    )

    print(
        "Initial airborne collision : CLEAR"
    )

    # ========================================================
    # LIDAR
    # ========================================================

    print()
    print(
        "[4] LIVE LiDAR OBSTACLE DETECTION"
    )

    print(
        "---------------------------------------------"
    )

    print(
        "Allowing LiDAR sensor to update..."
    )

    time.sleep(1.5)

    raw_points = get_raw_lidar_points(
        client
    )

    raw_points = remove_invalid_points(
        raw_points
    )

    debug_lidar(
        raw_points
    )

    # --------------------------------------------------------
    # Distance filtering
    # --------------------------------------------------------

    if len(raw_points) == 0:

        raise RuntimeError(
            "LiDAR returned no points."
        )

    horizontal = np.sqrt(
        raw_points[:,0] ** 2 +
        raw_points[:,1] ** 2
    )

    distance_mask = (
        (horizontal >= MIN_HORIZONTAL_DISTANCE)
        &
        (horizontal <= MAX_HORIZONTAL_DISTANCE)
    )

    distance_points = raw_points[
        distance_mask
    ]

    print(
        f"After distance filter   : "
        f"{len(distance_points)}"
    )

    # --------------------------------------------------------
    # Height filtering
    # --------------------------------------------------------

    height_mask = (
        (distance_points[:,2] >= MIN_Z_RELATIVE)
        &
        (distance_points[:,2] <= MAX_Z_RELATIVE)
    )

    height_points = distance_points[
        height_mask
    ]

    print(
        f"After height filter     : "
        f"{len(height_points)}"
    )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # If the scan contains points but the vertical filter
    # removes them all, do NOT crash immediately.
    #
    # This is useful because AirSim LiDAR frame conventions
    # can vary depending on the sensor configuration.
    # --------------------------------------------------------

    if len(height_points) == 0:

        print()
        print(
            "WARNING: Vertical filter removed "
            "all LiDAR points."
        )

        print(
            "Using distance-filtered points "
            "for diagnostic obstacle extraction."
        )

        candidate_points = distance_points

    else:

        candidate_points = height_points

    # --------------------------------------------------------
    # Convert to obstacle cloud
    # --------------------------------------------------------

    obstacle_points = candidate_points[:, :2]

    # Remove points extremely close to UAV
    obstacle_points = remove_far_background(
        obstacle_points
    )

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

    if len(obstacle_points) == 0:

        raise RuntimeError(
            "No usable LiDAR obstacle points."
        )

    print(
        f"Obstacle X range        : "
        f"{obstacle_points[:,0].min():.3f} "
        f"→ "
        f"{obstacle_points[:,0].max():.3f}"
    )

    print(
        f"Obstacle Y range        : "
        f"{obstacle_points[:,1].min():.3f} "
        f"→ "
        f"{obstacle_points[:,1].max():.3f}"
    )

    obstacle_distances = np.linalg.norm(
        obstacle_points,
        axis=1
    )

    print(
        f"Closest obstacle point  : "
        f"{obstacle_distances.min():.3f} m"
    )

    print(
        f"Median obstacle distance: "
        f"{np.median(obstacle_distances):.3f} m"
    )

    # ========================================================
    # RRT*
    # ========================================================

    print()
    print(
        "[5] RRT* PATH PLANNING"
    )

    print(
        "---------------------------------------------"
    )

    print(
        "RRT* configuration"
    )

    print(
        f"Start                  : "
        f"[0.0, 0.0]"
    )

    print(
        f"Goal                   : "
        f"[{GOAL_RELATIVE[0]:.1f}, "
        f"{GOAL_RELATIVE[1]:.1f}]"
    )

    print(
        f"Max iterations         : "
        f"{MAX_ITERATIONS}"
    )

    print(
        f"Step size              : "
        f"{STEP_SIZE}"
    )

    print(
        f"Search radius          : "
        f"{SEARCH_RADIUS}"
    )

    print(
        f"Obstacle radius        : "
        f"{OBSTACLE_RADIUS}"
    )

    print()
    print(
        "Running RRT*..."
    )

    planner = RRTStar(
        start=[0.0, 0.0],
        goal=GOAL_RELATIVE,
        obstacle_points=obstacle_points,
        max_iterations=MAX_ITERATIONS,
        step_size=STEP_SIZE,
        search_radius=SEARCH_RADIUS,
        obstacle_radius=OBSTACLE_RADIUS
    )

    path = planner.plan()

    if path is None or len(path) == 0:

        print()
        print(
            "RRT* STATUS            : FAILED"
        )

        raise RuntimeError(
            "RRT* could not generate "
            "a collision-free path."
        )

    path = np.asarray(
        path,
        dtype=np.float32
    )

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

    print_path(
        path
    )

    # ========================================================
    # PATH FOLLOWING
    # ========================================================

    print()
    print(
        "=" * 65
    )

    print(
        "                 UAV PATH FOLLOWING"
    )

    print(
        "=" * 65
    )

    print()
    print(
        "Following RRT* path..."
    )

    navigation_start = start_position.copy()

    # Skip first point because it is the start position.
    # Skip duplicated final points.
    executed_waypoints = []

    for i in range(
        1,
        len(path)
    ):

        waypoint = path[i]

        # Ignore duplicate points
        if len(executed_waypoints) > 0:

            if distance_2d(
                waypoint,
                executed_waypoints[-1]
            ) < 0.05:

                continue

        executed_waypoints.append(
            waypoint
        )

    for i, waypoint in enumerate(
        executed_waypoints
    ):

        print()
        print(
            f"WAYPOINT {i + 1}/"
            f"{len(executed_waypoints)}"
        )

        # ----------------------------------------------------
        # Collision check BEFORE movement
        # ----------------------------------------------------

        if collision_detected(
            client
        ):

            print()
            print(
                "!!! COLLISION DETECTED !!!"
            )

            navigation_collision = True

            break

        move_to_relative_waypoint(
            client,
            navigation_start,
            waypoint
        )

        time.sleep(0.4)

        # ----------------------------------------------------
        # Collision check AFTER movement
        # ----------------------------------------------------

        if collision_detected(
            client
        ):

            print()
            print(
                "!!! COLLISION DETECTED !!!"
            )

            navigation_collision = True

            break

    # ========================================================
    # FINAL RESULT
    # ========================================================

    final_position = get_vehicle_position(
        client
    )

    final_relative = np.array(
        [
            final_position[0] -
            navigation_start[0],

            final_position[1] -
            navigation_start[1]
        ],
        dtype=np.float32
    )

    final_distance = distance_2d(
        final_relative,
        GOAL_RELATIVE
    )

    # Consider the target reached if sufficiently close.
    navigation_success = (
        final_distance <= 0.8
        and
        not navigation_collision
    )

    print()
    print(
        "=" * 65
    )

    print(
        "             FINAL NAVIGATION RESULT"
    )

    print(
        "=" * 65
    )

    print(
        f"Final relative position : "
        f"[{final_relative[0]:.2f}, "
        f"{final_relative[1]:.2f}]"
    )

    print(
        f"Goal                    : "
        f"[{GOAL_RELATIVE[0]:.2f}, "
        f"{GOAL_RELATIVE[1]:.2f}]"
    )

    print(
        f"Distance to goal        : "
        f"{final_distance:.2f} m"
    )

    print(
        f"Collision detected      : "
        f"{'YES' if navigation_collision else 'NO'}"
    )

    print(
        f"Target reached          : "
        f"{'YES' if navigation_success else 'NO'}"
    )

    if navigation_success:

        print()
        print(
            "NAVIGATION STATUS       : SUCCESS"
        )

    elif navigation_collision:

        print()
        print(
            "NAVIGATION STATUS       : "
            "COLLISION / STOPPED"
        )

    else:

        print()
        print(
            "NAVIGATION STATUS       : "
            "GOAL NOT REACHED"
        )

finally:

    # ========================================================
    # UAV SHUTDOWN
    # ========================================================

    if client is not None:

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
    print(
        "=" * 65
    )

    print(
        "              DEMONSTRATION COMPLETE"
    )

    print(
        "=" * 65
    )