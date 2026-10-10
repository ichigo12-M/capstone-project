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

# Navigation goal relative to starting position
GOAL_RELATIVE = np.array(
    [10.0, 0.0],
    dtype=np.float32
)

# Flight altitude
FLIGHT_Z = -2.5

# ------------------------------------------------------------
# LiDAR filtering
# ------------------------------------------------------------

MIN_LIDAR_DISTANCE = 2.0
MAX_LIDAR_DISTANCE = 12.0

# Only consider obstacles reasonably close to the planned
# navigation corridor.
MAX_LATERAL_DISTANCE = 4.0

# ------------------------------------------------------------
# RRT* configuration
# ------------------------------------------------------------

MAX_ITERATIONS = 3000
STEP_SIZE = 0.8
SEARCH_RADIUS = 2.0

# IMPORTANT:
# Increased from the previous 1.0 m.
#
# This accounts for:
# - UAV physical size
# - LiDAR uncertainty
# - waypoint tracking error
# - AirSim movement approximation
#
# The RRT* path therefore stays farther away from the obstacle.
OBSTACLE_RADIUS = 2.0

# ------------------------------------------------------------
# UAV following
# ------------------------------------------------------------

WAYPOINT_SPEED = 1.2

# Do not demand exact waypoint positioning.
WAYPOINT_TOLERANCE = 0.55

# Extra time allowed for each waypoint.
WAYPOINT_TIMEOUT = 15.0

# Small delay between sensor operations.
SENSOR_DELAY = 1.0


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def distance_2d(a, b):

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    return float(
        np.linalg.norm(a - b)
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


def print_collision_details(client):

    info = get_collision_info(client)

    if info.has_collided:

        print(
            f"Collision object : {info.object_name}"
        )


# ============================================================
# LiDAR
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
    ).reshape(-1, 3)

    return points


def extract_obstacles(client):

    raw = get_raw_lidar_points(client)

    print()
    print("LiDAR DEBUG")
    print("---------------------------------------------")

    print(
        f"Raw LiDAR points        : {len(raw)}"
    )

    if len(raw) == 0:

        print(
            "No LiDAR points received."
        )

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    print(
        f"Raw X range             : "
        f"{raw[:,0].min():.3f} → "
        f"{raw[:,0].max():.3f}"
    )

    print(
        f"Raw Y range             : "
        f"{raw[:,1].min():.3f} → "
        f"{raw[:,1].max():.3f}"
    )

    print(
        f"Raw Z range             : "
        f"{raw[:,2].min():.3f} → "
        f"{raw[:,2].max():.3f}"
    )

    # --------------------------------------------------------
    # Horizontal distance
    # --------------------------------------------------------

    horizontal_distance = np.sqrt(
        raw[:, 0] ** 2 +
        raw[:, 1] ** 2
    )

    print(
        f"Horizontal distance    : "
        f"{horizontal_distance.min():.3f} → "
        f"{horizontal_distance.max():.3f}"
    )

    distance_mask = (
        (horizontal_distance >= MIN_LIDAR_DISTANCE) &
        (horizontal_distance <= MAX_LIDAR_DISTANCE)
    )

    filtered = raw[distance_mask]

    print(
        f"After distance filter   : {len(filtered)}"
    )

    if len(filtered) == 0:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    # --------------------------------------------------------
    # Navigation corridor filter
    # --------------------------------------------------------
    #
    # We are navigating from X=0 toward X=10.
    #
    # Keep points:
    #   - in front of the UAV
    #   - within a reasonable lateral corridor
    #
    # This removes large amounts of irrelevant environment
    # returns while retaining the demonstration obstacle.
    # --------------------------------------------------------

    corridor_mask = (
        (filtered[:, 0] >= 0.0) &
        (filtered[:, 0] <= GOAL_RELATIVE[0] + 2.0) &
        (np.abs(filtered[:, 1]) <= MAX_LATERAL_DISTANCE)
    )

    corridor = filtered[corridor_mask]

    print(
        f"After navigation filter : {len(corridor)}"
    )

    if len(corridor) == 0:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    # --------------------------------------------------------
    # Find nearest forward obstacle cluster
    # --------------------------------------------------------
    #
    # The demonstration cube produces a concentrated set of
    # LiDAR returns at approximately the same X coordinate.
    #
    # We locate the nearest forward X region containing returns.
    # --------------------------------------------------------

    nearest_x = np.min(
        corridor[:, 0]
    )

    cluster_width = 0.35

    cluster_mask = (
        np.abs(
            corridor[:, 0] - nearest_x
        ) <= cluster_width
    )

    obstacle_cluster = corridor[
        cluster_mask
    ]

    # If the narrow cluster is too small, expand it slightly.
    if len(obstacle_cluster) < 5:

        cluster_width = 0.60

        cluster_mask = (
            np.abs(
                corridor[:, 0] - nearest_x
            ) <= cluster_width
        )

        obstacle_cluster = corridor[
            cluster_mask
        ]

    if len(obstacle_cluster) == 0:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    obstacle_points = obstacle_cluster[:, :2]

    # --------------------------------------------------------
    # Remove duplicate / extremely close points
    # --------------------------------------------------------

    if len(obstacle_points) > 250:

        distances = np.linalg.norm(
            obstacle_points,
            axis=1
        )

        indices = np.argsort(
            distances
        )[:250]

        obstacle_points = obstacle_points[
            indices
        ]

    return obstacle_points


# ============================================================
# PATH UTILITIES
# ============================================================

def remove_duplicate_waypoints(path):

    if path is None:
        return None

    cleaned = []

    for point in path:

        p = np.asarray(
            point,
            dtype=np.float32
        )

        if len(cleaned) == 0:

            cleaned.append(p)

            continue

        if distance_2d(
            cleaned[-1],
            p
        ) > 0.05:

            cleaned.append(p)

    return np.array(
        cleaned,
        dtype=np.float32
    )


def calculate_path_length(path):

    if path is None or len(path) < 2:

        return 0.0

    total = 0.0

    for i in range(
        1,
        len(path)
    ):

        total += distance_2d(
            path[i - 1],
            path[i]
        )

    return total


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
# SAFETY CHECK
# ============================================================

def check_airborne_safety(client):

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
        f"Collision               : "
        f"{collision}"
    )

    return not collision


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

    # Ignore the first waypoint because it is the start.
    # Ignore duplicate final waypoints.
    waypoints = path[1:]

    success = True

    for index, waypoint in enumerate(
        waypoints
    ):

        # Skip duplicate waypoint.
        if index > 0:

            previous = waypoints[
                index - 1
            ]

            if distance_2d(
                previous,
                waypoint
            ) < 0.10:

                continue

        print()
        print(
            f"WAYPOINT "
            f"{index + 1}/{len(waypoints)}"
        )

        print(
            "---------------------------------------------"
        )

        print(
            f"Relative target       : "
            f"[{waypoint[0]:.2f}, "
            f"{waypoint[1]:.2f}]"
        )

        world_x = (
            start_world[0]
            + float(waypoint[0])
        )

        world_y = (
            start_world[1]
            + float(waypoint[1])
        )

        world_z = FLIGHT_Z

        print(
            f"World target           : "
            f"X={world_x:.2f}, "
            f"Y={world_y:.2f}, "
            f"Z={world_z:.2f}"
        )

        # ----------------------------------------------------
        # Move toward waypoint
        # ----------------------------------------------------

        client.moveToPositionAsync(
            world_x,
            world_y,
            world_z,
            WAYPOINT_SPEED,
            vehicle_name=VEHICLE_NAME
        )

        start_time = time.time()

        reached = False

        while (
            time.time() - start_time
            < WAYPOINT_TIMEOUT
        ):

            time.sleep(
                0.15
            )

            # ----------------------------------------------
            # Collision monitoring
            # ----------------------------------------------

            if collision_detected(
                client
            ):

                print()
                print(
                    "!!! COLLISION DETECTED !!!"
                )

                print_collision_details(
                    client
                )

                client.hoverAsync(
                    vehicle_name=VEHICLE_NAME
                ).join()

                success = False

                return success

            # ----------------------------------------------
            # Current position
            # ----------------------------------------------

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

            # ----------------------------------------------
            # Waypoint reached
            # ----------------------------------------------

            if error <= WAYPOINT_TOLERANCE:

                print(
                    f"Reached position      : "
                    f"[{current_relative[0]:.2f}, "
                    f"{current_relative[1]:.2f}]"
                )

                print(
                    f"Waypoint error         : "
                    f"{error:.2f} m"
                )

                reached = True

                # Stop velocity from carrying UAV through
                # the waypoint.
                client.hoverAsync(
                    vehicle_name=VEHICLE_NAME
                ).join()

                break

        if not reached:

            print()
            print(
                "WARNING: Waypoint timeout."
            )

            client.hoverAsync(
                vehicle_name=VEHICLE_NAME
            ).join()

            success = False

            return success

    return success


# ============================================================
# MAIN DEMONSTRATION
# ============================================================

client = None

navigation_success = False
collision = False

start_position = None

try:

    print()
    print("=" * 65)
    print("       LiDAR-BASED RRT* AUTONOMOUS UAV NAVIGATION")
    print("=" * 65)

    # ========================================================
    # 1. CONNECTION
    # ========================================================

    print()
    print("[1] SYSTEM INITIALIZATION")
    print("---------------------------------------------")

    print(
        "Connecting to AirSim..."
    )

    client = airsim.MultirotorClient(
        ip=AIRSIM_IP
    )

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

    # ========================================================
    # 2. UAV INITIALIZATION
    # ========================================================

    print()
    print("[2] UAV INITIALIZATION")
    print("---------------------------------------------")

    print(
        "Resetting simulation..."
    )

    client.reset()

    time.sleep(
        2.0
    )

    # Reset API control after reset.
    client.enableApiControl(
        True,
        vehicle_name=VEHICLE_NAME
    )

    # Read initial collision state.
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
            "This is expected when the "
            "UAV is resting on the ground."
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

    time.sleep(
        1.0
    )

    takeoff_position = get_vehicle_position(
        client
    )

    takeoff_collision = collision_detected(
        client
    )

    print()
    print("AFTER TAKEOFF")
    print("---------------------------------------------")

    print(
        f"Position                : "
        f"X={takeoff_position[0]:.3f}, "
        f"Y={takeoff_position[1]:.3f}, "
        f"Z={takeoff_position[2]:.3f}"
    )

    print(
        f"Collision               : "
        f"{takeoff_collision}"
    )

    if takeoff_collision:

        print()
        print(
            "ERROR: UAV collided during takeoff."
        )

        raise RuntimeError(
            "Takeoff collision detected."
        )

    print(
        "Takeoff safety check    : PASS"
    )

    # --------------------------------------------------------
    # Move to safe altitude
    # --------------------------------------------------------

    print()
    print(
        "Moving to safe altitude..."
    )

    client.moveToZAsync(
        FLIGHT_Z,
        1.0,
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(
        1.0
    )

    if not check_airborne_safety(
        client
    ):

        raise RuntimeError(
            "UAV is not safe at navigation altitude."
        )

    start_position = get_vehicle_position(
        client
    )

    # ========================================================
    # 3. NAVIGATION INITIALIZATION
    # ========================================================

    print()
    print("[3] NAVIGATION INITIALIZATION")
    print("---------------------------------------------")

    print(
        f"Navigation start        : "
        f"X={start_position[0]:.3f}, "
        f"Y={start_position[1]:.3f}, "
        f"Z={start_position[2]:.3f}"
    )

    print(
        f"Navigation goal        : "
        f"X={GOAL_RELATIVE[0]:.2f}, "
        f"Y={GOAL_RELATIVE[1]:.2f}"
    )

    print(
        f"Initial airborne collision : "
        f"{collision_detected(client)}"
    )

    # ========================================================
    # 4. LiDAR DETECTION
    # ========================================================

    print()
    print("[4] LIVE LiDAR OBSTACLE DETECTION")
    print("---------------------------------------------")

    print(
        "Allowing LiDAR sensor to update..."
    )

    time.sleep(
        SENSOR_DELAY
    )

    obstacle_points = extract_obstacles(
        client
    )

    print()

    print(
        f"Obstacle points detected : "
        f"{len(obstacle_points)}"
    )

    if len(obstacle_points) == 0:

        print()
        print(
            "WARNING: No obstacle points detected."
        )

        print(
            "Make sure the demonstration cube "
            "is spawned inside the LiDAR field of view."
        )

        raise RuntimeError(
            "LiDAR did not detect obstacles."
        )

    # ========================================================
    # OBSTACLE INFORMATION
    # ========================================================

    print()
    print("OBSTACLE CLOUD")
    print("---------------------------------------------")

    print(
        f"Obstacle points detected : "
        f"{len(obstacle_points)}"
    )

    print(
        f"Obstacle X range         : "
        f"{obstacle_points[:,0].min():.3f} "
        f"→ "
        f"{obstacle_points[:,0].max():.3f}"
    )

    print(
        f"Obstacle Y range         : "
        f"{obstacle_points[:,1].min():.3f} "
        f"→ "
        f"{obstacle_points[:,1].max():.3f}"
    )

    obstacle_distances = np.linalg.norm(
        obstacle_points,
        axis=1
    )

    print(
        f"Closest obstacle point   : "
        f"{obstacle_distances.min():.3f} m"
    )

    print(
        f"Median obstacle distance : "
        f"{np.median(obstacle_distances):.3f} m"
    )

    print()
    print(
        "LiDAR obstacle detection : SUCCESS"
    )

    # ========================================================
    # 5. RRT* PATH PLANNING
    # ========================================================

    print()
    print("[5] RRT* PATH PLANNING")
    print("---------------------------------------------")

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
        f"Safety obstacle radius : "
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

    if path is None:

        print()
        print(
            "RRT* STATUS            : FAILED"
        )

        raise RuntimeError(
            "RRT* could not generate a safe path."
        )

    path = remove_duplicate_waypoints(
        path
    )

    if path is None or len(path) < 2:

        raise RuntimeError(
            "Invalid RRT* path generated."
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

    print()
    print(
        "Safety margin          : "
        f"{OBSTACLE_RADIUS:.2f} m"
    )

    print(
        "Collision-free path    : GENERATED"
    )

    # ========================================================
    # 6. FOLLOW PATH
    # ========================================================

    navigation_success = follow_path(
        client,
        path,
        start_position
    )

    # ========================================================
    # FINAL POSITION
    # ========================================================

    final_position = get_vehicle_position(
        client
    )

    final_relative = np.array(
        [
            final_position[0] -
            start_position[0],

            final_position[1] -
            start_position[1]
        ],
        dtype=np.float32
    )

    final_distance = distance_2d(
        final_relative,
        GOAL_RELATIVE
    )

    collision = collision_detected(
        client
    )

    # ========================================================
    # FINAL RESULT
    # ========================================================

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
        f"[{GOAL_RELATIVE[0]:.2f}, "
        f"{GOAL_RELATIVE[1]:.2f}]"
    )

    print(
        f"Distance to goal        : "
        f"{final_distance:.2f} m"
    )

    print(
        f"Collision detected      : "
        f"{'YES' if collision else 'NO'}"
    )

    target_reached = (
        final_distance < 0.8
    )

    print(
        f"Target reached          : "
        f"{'YES' if target_reached else 'NO'}"
    )

    if (
        navigation_success
        and
        not collision
        and
        target_reached
    ):

        print()
        print(
            "LiDAR detection        : SUCCESS"
        )

        print(
            "RRT* planning          : SUCCESS"
        )

        print(
            "Obstacle avoidance     : SUCCESS"
        )

        print(
            "Goal navigation        : SUCCESS"
        )

        print()
        print(
            "NAVIGATION STATUS      : SUCCESS"
        )

    else:

        print()
        print(
            "NAVIGATION STATUS      : "
            "INCOMPLETE / STOPPED"
        )

    # ========================================================
    # SUCCESS FLAG
    # ========================================================

    if (
        navigation_success
        and
        not collision
        and
        target_reached
    ):

        print()
        print(
            "=" * 65
        )

        print(
            "     AUTONOMOUS UAV DEMONSTRATION SUCCESS"
        )

        print(
            "=" * 65
        )

        print()
        print(
            "LiDAR → RRT* → Safe Path → Goal"
        )

        print(
            "Demonstration completed successfully."
        )


finally:

    # ========================================================
    # UAV SHUTDOWN
    # ========================================================

    if client is not None:

        print()
        print("[6] UAV SHUTDOWN")
        print("---------------------------------------------")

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
        print("=" * 65)
        print(
            "              DEMONSTRATION COMPLETE"
        )
        print("=" * 65)