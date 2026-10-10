import airsim
import numpy as np
import time
import math

from rrt_star import RRTStar


# ============================================================
# CONFIGURATION
# ============================================================

AIRSIM_IP = "127.0.0.1"

VEHICLE_NAME = "Drone1"
LIDAR_NAME = "Lidar1"

# UAV flight altitude in AirSim NED coordinates.
# Negative Z means above the ground.
FLIGHT_Z = -2.50

# Navigation goal relative to the starting UAV position.
GOAL_RELATIVE = np.array(
    [10.0, 0.0],
    dtype=np.float32
)

# RRT* configuration
MAX_ITERATIONS = 3000
STEP_SIZE = 0.8
SEARCH_RADIUS = 2.0

# Safety radius around detected LiDAR obstacle points.
# Increased from 1.0 m for demonstration safety.
OBSTACLE_RADIUS = 2.0

# UAV movement speed.
NAVIGATION_SPEED = 1.0

# Maximum time allowed for each waypoint.
WAYPOINT_TIMEOUT = 20.0

# Distance at which a waypoint is considered reached.
WAYPOINT_TOLERANCE = 0.80

# LiDAR filtering
MIN_HORIZONTAL_DISTANCE = 1.5
MAX_HORIZONTAL_DISTANCE = 30.0

# Navigation region.
#
# We are demonstrating movement from X=0 toward X=10.
# Keep only points in front of the UAV and within a reasonable
# lateral navigation corridor.
MIN_X_NAVIGATION = 0.0
MAX_X_NAVIGATION = 15.0
MAX_Y_NAVIGATION = 8.0


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def python_float(value):
    """
    Convert NumPy numerical values into native Python float.

    AirSim's MessagePack RPC layer expects native Python
    numerical values and may fail when given numpy.float32.
    """
    return float(value)


def distance_2d(a, b):
    """
    Euclidean distance in the X-Y plane.
    """

    ax = python_float(a[0])
    ay = python_float(a[1])

    bx = python_float(b[0])
    by = python_float(b[1])

    return math.sqrt(
        (ax - bx) ** 2 +
        (ay - by) ** 2
    )


def get_vehicle_position(client):
    """
    Return UAV position as native Python floats.
    """

    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )

    p = state.kinematics_estimated.position

    return np.array(
        [
            python_float(p.x_val),
            python_float(p.y_val),
            python_float(p.z_val)
        ],
        dtype=np.float32
    )


def get_collision_info(client):
    """
    Return complete AirSim collision information.
    """

    return client.simGetCollisionInfo(
        vehicle_name=VEHICLE_NAME
    )


def collision_detected(client):
    """
    Check current UAV collision state.
    """

    state = get_collision_info(client)

    return bool(state.has_collided)


def print_collision_info(client):
    """
    Print collision object information.
    """

    state = get_collision_info(client)

    print(
        f"Collision               : "
        f"{bool(state.has_collided)}"
    )

    if state.has_collided:

        print(
            f"Collision object        : "
            f"{state.object_name}"
        )


# ============================================================
# LIDAR
# ============================================================

def get_raw_lidar_points(client):
    """
    Read raw LiDAR point cloud.

    AirSim returns a flattened list:
        [x1,y1,z1,x2,y2,z2,...]

    Convert it into Nx3 format.
    """

    data = client.getLidarData(
        lidar_name=LIDAR_NAME,
        vehicle_name=VEHICLE_NAME
    )

    if data is None:
        return np.empty(
            (0, 3),
            dtype=np.float32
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
    """
    Convert LiDAR data into a 2-D obstacle cloud suitable
    for RRT*.

    The current AirSim setup is producing the useful obstacle
    returns at approximately the UAV navigation height.
    Therefore the demonstration uses horizontal X/Y filtering
    instead of rejecting the cloud using a fixed Z threshold.
    """

    raw = get_raw_lidar_points(client)

    print()
    print("LiDAR DEBUG")
    print("---------------------------------------------")

    print(
        f"Raw LiDAR points        : "
        f"{len(raw)}"
    )

    if len(raw) == 0:
        print("No raw LiDAR data received.")
        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    print(
        f"Raw X range             : "
        f"{raw[:,0].min():.3f} "
        f"→ "
        f"{raw[:,0].max():.3f}"
    )

    print(
        f"Raw Y range             : "
        f"{raw[:,1].min():.3f} "
        f"→ "
        f"{raw[:,1].max():.3f}"
    )

    print(
        f"Raw Z range             : "
        f"{raw[:,2].min():.3f} "
        f"→ "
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
        f"{horizontal_distance.min():.3f} "
        f"→ "
        f"{horizontal_distance.max():.3f}"
    )

    distance_mask = (
        (horizontal_distance >=
         MIN_HORIZONTAL_DISTANCE)
        &
        (horizontal_distance <=
         MAX_HORIZONTAL_DISTANCE)
    )

    filtered = raw[distance_mask]

    print(
        f"After distance filter   : "
        f"{len(filtered)}"
    )

    if len(filtered) == 0:
        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    # --------------------------------------------------------
    # Navigation-region filter
    # --------------------------------------------------------
    #
    # Keep points in front of the UAV and within the
    # demonstration corridor.
    #
    # The known demonstration obstacle is around X=6.5 m.
    # --------------------------------------------------------

    navigation_mask = (
        (filtered[:, 0] >=
         MIN_X_NAVIGATION)
        &
        (filtered[:, 0] <=
         MAX_X_NAVIGATION)
        &
        (np.abs(filtered[:, 1]) <=
         MAX_Y_NAVIGATION)
    )

    navigation_points = filtered[
        navigation_mask
    ]

    print(
        f"After navigation filter : "
        f"{len(navigation_points)}"
    )

    if len(navigation_points) == 0:
        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    # --------------------------------------------------------
    # Convert to 2-D obstacle cloud.
    # --------------------------------------------------------

    obstacle_points = navigation_points[
        :, :2
    ].astype(
        np.float32
    )

    return obstacle_points


# ============================================================
# PATH UTILITIES
# ============================================================

def calculate_path_length(path):
    """
    Calculate total 2-D path length.
    """

    if path is None:
        return 0.0

    if len(path) < 2:
        return 0.0

    total = 0.0

    for i in range(
        len(path) - 1
    ):

        total += distance_2d(
            path[i],
            path[i + 1]
        )

    return float(total)


def remove_duplicate_waypoints(path):
    """
    Remove consecutive duplicate points.

    RRT* may return the goal more than once.
    """

    if path is None:
        return []

    if len(path) == 0:
        return []

    cleaned = []

    for point in path:

        current = (
            float(point[0]),
            float(point[1])
        )

        if len(cleaned) == 0:

            cleaned.append(
                current
            )

            continue

        previous = cleaned[-1]

        if (
            abs(
                current[0] -
                previous[0]
            ) > 0.01
            or
            abs(
                current[1] -
                previous[1]
            ) > 0.01
        ):

            cleaned.append(
                current
            )

    return cleaned


def print_path(path):
    """
    Print generated RRT* path.
    """

    print()
    print("RRT* PATH")
    print("---------------------------------------------")

    for i, point in enumerate(path):

        print(
            f"{i:02d}: "
            f"X={float(point[0]):7.3f}, "
            f"Y={float(point[1]):7.3f}"
        )


# ============================================================
# UAV INITIALIZATION
# ============================================================

def initialize_uav(client):
    """
    Reset, arm, take off and move UAV to safe altitude.

    Collision immediately after reset is expected because
    the UAV starts on/near the ground.
    """

    print()
    print("[2] UAV INITIALIZATION")
    print("---------------------------------------------")

    print("Resetting simulation...")

    client.reset()

    time.sleep(1.0)

    # --------------------------------------------------------
    # Initial collision state
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # API control
    # --------------------------------------------------------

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

    after_takeoff = get_vehicle_position(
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
        f"X={after_takeoff[0]:.3f}, "
        f"Y={after_takeoff[1]:.3f}, "
        f"Z={after_takeoff[2]:.3f}"
    )

    print(
        f"Collision               : "
        f"{takeoff_collision}"
    )

    if takeoff_collision:

        print()
        print(
            "WARNING: UAV is still reporting "
            "collision after takeoff."
        )

        collision_info = get_collision_info(
            client
        )

        print(
            f"Collision object        : "
            f"{collision_info.object_name}"
        )

    else:

        print(
            "Takeoff safety check    : PASS"
        )

    # --------------------------------------------------------
    # Move to safe altitude
    # --------------------------------------------------------

    print()
    print("Moving to safe altitude...")

    client.moveToZAsync(
        float(FLIGHT_Z),
        1.0,
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(1.0)

    safe_position = get_vehicle_position(
        client
    )

    safe_collision = collision_detected(
        client
    )

    print()
    print("SAFE-ALTITUDE CHECK")
    print("---------------------------------------------")

    print(
        f"Position                : "
        f"X={safe_position[0]:.3f}, "
        f"Y={safe_position[1]:.3f}, "
        f"Z={safe_position[2]:.3f}"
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
        f"{abs(float(safe_position[2])):.2f} m"
    )

    if safe_collision:

        collision_info = get_collision_info(
            client
        )

        print(
            f"WARNING: Collision object: "
            f"{collision_info.object_name}"
        )

        raise RuntimeError(
            "UAV remains in collision state "
            "after reaching safe altitude."
        )

    print(
        "Collision state         : CLEAR"
    )

    return safe_position


# ============================================================
# FOLLOW RRT* PATH
# ============================================================

def follow_path(
    client,
    path,
    start_world
):
    """
    Convert RRT* relative waypoints into AirSim world
    coordinates and command the UAV.

    IMPORTANT:
    Every coordinate passed to AirSim is explicitly
    converted to native Python float.
    """

    print()
    print("=" * 65)
    print(
        "                 UAV PATH FOLLOWING"
    )
    print("=" * 65)

    print()
    print("Following RRT* safe path...")

    # Remove duplicate goal points.
    cleaned_path = remove_duplicate_waypoints(
        path
    )

    if len(cleaned_path) < 2:

        print(
            "ERROR: Path contains insufficient "
            "waypoints."
        )

        return False

    # Skip path[0] because it is the start.
    navigation_waypoints = (
        cleaned_path[1:]
    )

    for index, waypoint in enumerate(
        navigation_waypoints,
        start=1
    ):

        # ----------------------------------------------------
        # Convert EVERYTHING to native Python floats.
        # ----------------------------------------------------

        relative_x = float(
            waypoint[0]
        )

        relative_y = float(
            waypoint[1]
        )

        start_x = float(
            start_world[0]
        )

        start_y = float(
            start_world[1]
        )

        world_x = (
            start_x +
            relative_x
        )

        world_y = (
            start_y +
            relative_y
        )

        world_z = float(
            FLIGHT_Z
        )

        print()
        print(
            f"WAYPOINT "
            f"{index}/"
            f"{len(navigation_waypoints)}"
        )

        print(
            "---------------------------------------------"
        )

        print(
            f"Relative target       : "
            f"[{relative_x:.2f}, "
            f"{relative_y:.2f}]"
        )

        print(
            f"World target           : "
            f"X={world_x:.2f}, "
            f"Y={world_y:.2f}, "
            f"Z={world_z:.2f}"
        )

        # ----------------------------------------------------
        # Check collision BEFORE movement.
        # ----------------------------------------------------

        if collision_detected(
            client
        ):

            print()
            print(
                "!!! COLLISION DETECTED "
                "BEFORE WAYPOINT !!!"
            )

            return False

        # ----------------------------------------------------
        # AirSim command.
        #
        # Explicit float conversion is essential here.
        # ----------------------------------------------------

        command = client.moveToPositionAsync(
            float(world_x),
            float(world_y),
            float(world_z),
            float(NAVIGATION_SPEED),
            timeout_sec=float(
                WAYPOINT_TIMEOUT
            ),
            drivetrain=(
                airsim.DrivetrainType
                .ForwardOnly
            ),
            yaw_mode=airsim.YawMode(
                is_rate=False,
                yaw_or_rate=0.0
            ),
            vehicle_name=VEHICLE_NAME
        )

        # ----------------------------------------------------
        # Wait for AirSim movement to complete.
        # ----------------------------------------------------

        command.join()

        time.sleep(0.25)

        # ----------------------------------------------------
        # Check final waypoint position.
        # ----------------------------------------------------

        current = get_vehicle_position(
            client
        )

        current_relative_x = (
            float(current[0]) -
            start_x
        )

        current_relative_y = (
            float(current[1]) -
            start_y
        )

        current_relative = np.array(
            [
                current_relative_x,
                current_relative_y
            ],
            dtype=np.float32
        )

        target_relative = np.array(
            [
                relative_x,
                relative_y
            ],
            dtype=np.float32
        )

        error = distance_2d(
            current_relative,
            target_relative
        )

        print(
            f"Reached position      : "
            f"[{float(current_relative[0]):.2f}, "
            f"{float(current_relative[1]):.2f}]"
        )

        print(
            f"Waypoint error         : "
            f"{float(error):.2f} m"
        )

        # ----------------------------------------------------
        # Collision check AFTER movement.
        # ----------------------------------------------------

        if collision_detected(
            client
        ):

            print()
            print(
                "!!! COLLISION DETECTED !!!"
            )

            print()
            print(
                "Navigation stopped."
            )

            return False

    print()
    print(
        "All RRT* waypoints completed."
    )

    return True


# ============================================================
# MAIN PROGRAM
# ============================================================

client = None

navigation_success = False
collision_at_end = False

start_position = None
final_position = None

try:

    # ========================================================
    # TITLE
    # ========================================================

    print()
    print("=" * 65)
    print(
        "       LiDAR-BASED RRT* "
        "AUTONOMOUS UAV NAVIGATION"
    )
    print("=" * 65)

    # ========================================================
    # SYSTEM INITIALIZATION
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
        f"Vehicle                 : "
        f"{VEHICLE_NAME}"
    )

    print(
        f"LiDAR sensor            : "
        f"{LIDAR_NAME}"
    )

    # ========================================================
    # UAV INITIALIZATION
    # ========================================================

    start_position = initialize_uav(
        client
    )

    # ========================================================
    # NAVIGATION INITIALIZATION
    # ========================================================

    print()
    print("[3] NAVIGATION INITIALIZATION")
    print("---------------------------------------------")

    print(
        f"Navigation start        : "
        f"X={float(start_position[0]):.3f}, "
        f"Y={float(start_position[1]):.3f}, "
        f"Z={float(start_position[2]):.3f}"
    )

    print(
        f"Navigation goal        : "
        f"X={float(GOAL_RELATIVE[0]):.2f}, "
        f"Y={float(GOAL_RELATIVE[1]):.2f}"
    )

    print(
        f"Initial airborne collision : "
        f"{collision_detected(client)}"
    )

    # ========================================================
    # LIDAR OBSTACLE DETECTION
    # ========================================================

    print()
    print("[4] LIVE LiDAR OBSTACLE DETECTION")
    print("---------------------------------------------")

    print(
        "Allowing LiDAR sensor to update..."
    )

    time.sleep(1.0)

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
            "Make sure the demonstration obstacle "
            "is spawned inside the LiDAR field of view."
        )

        raise RuntimeError(
            "LiDAR did not detect obstacles."
        )

    # ========================================================
    # OBSTACLE CLOUD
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
        f"{float(obstacle_points[:,0].min()):.3f} "
        f"→ "
        f"{float(obstacle_points[:,0].max()):.3f}"
    )

    print(
        f"Obstacle Y range         : "
        f"{float(obstacle_points[:,1].min()):.3f} "
        f"→ "
        f"{float(obstacle_points[:,1].max()):.3f}"
    )

    obstacle_distances = np.linalg.norm(
        obstacle_points,
        axis=1
    )

    print(
        f"Closest obstacle point   : "
        f"{float(obstacle_distances.min()):.3f} m"
    )

    print(
        f"Median obstacle distance : "
        f"{float(np.median(obstacle_distances)):.3f} m"
    )

    print()
    print(
        "LiDAR obstacle detection : SUCCESS"
    )

    # ========================================================
    # RRT* PATH PLANNING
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
        f"[{float(GOAL_RELATIVE[0]):.1f}, "
        f"{float(GOAL_RELATIVE[1]):.1f}]"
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

    # --------------------------------------------------------
    # Create RRT* planner.
    #
    # These argument names match the rrt_star.py file
    # you showed earlier.
    # --------------------------------------------------------

    planner = RRTStar(
        start=[
            0.0,
            0.0
        ],

        goal=[
            float(GOAL_RELATIVE[0]),
            float(GOAL_RELATIVE[1])
        ],

        obstacle_points=obstacle_points,

        max_iterations=int(
            MAX_ITERATIONS
        ),

        step_size=float(
            STEP_SIZE
        ),

        search_radius=float(
            SEARCH_RADIUS
        ),

        obstacle_radius=float(
            OBSTACLE_RADIUS
        )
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

    # --------------------------------------------------------
    # Clean path.
    # --------------------------------------------------------

    path = remove_duplicate_waypoints(
        path
    )

    path_length = calculate_path_length(
        path
    )

    print()
    print(
        "RRT* STATUS            : SUCCESS"
    )

    print(
        f"Number of waypoints     : "
        f"{len(path)}"
    )

    print(
        f"Path length             : "
        f"{path_length:.3f} m"
    )

    print()
    print_path(path)

    print()
    print(
        f"Safety margin           : "
        f"{OBSTACLE_RADIUS:.2f} m"
    )

    print(
        "Collision-free path     : GENERATED"
    )

    # ========================================================
    # PATH FOLLOWING
    # ========================================================

    navigation_success = follow_path(
        client,
        path,
        start_position
    )

    # ========================================================
    # FINAL RESULT
    # ========================================================

    final_position = get_vehicle_position(
        client
    )

    final_relative = np.array(
        [
            float(final_position[0]) -
            float(start_position[0]),

            float(final_position[1]) -
            float(start_position[1])
        ],
        dtype=np.float32
    )

    final_distance = distance_2d(
        final_relative,
        GOAL_RELATIVE
    )

    collision_at_end = collision_detected(
        client
    )

    print()
    print("=" * 65)
    print(
        "             FINAL NAVIGATION RESULT"
    )
    print("=" * 65)

    print(
        f"Final relative position : "
        f"[{float(final_relative[0]):.2f}, "
        f"{float(final_relative[1]):.2f}]"
    )

    print(
        f"Goal                    : "
        f"[{float(GOAL_RELATIVE[0]):.2f}, "
        f"{float(GOAL_RELATIVE[1]):.2f}]"
    )

    print(
        f"Distance to goal        : "
        f"{float(final_distance):.2f} m"
    )

    print(
        f"Collision detected      : "
        f"{'YES' if collision_at_end else 'NO'}"
    )

    target_reached = (
        navigation_success
        and
        not collision_at_end
        and
        final_distance < 1.0
    )

    print(
        f"Target reached          : "
        f"{'YES' if target_reached else 'NO'}"
    )

    if target_reached:

        print()
        print(
            "NAVIGATION STATUS       : "
            "SUCCESS"
        )

    elif collision_at_end:

        print()
        print(
            "NAVIGATION STATUS       : "
            "COLLISION / STOPPED"
        )

    else:

        print()
        print(
            "NAVIGATION STATUS       : "
            "INCOMPLETE"
        )


except KeyboardInterrupt:

    print()
    print(
        "Demonstration interrupted "
        "by user."
    )


except Exception as e:

    print()
    print(
        "DEMONSTRATION ERROR"
    )

    print(
        "---------------------------------------------"
    )

    print(
        f"{type(e).__name__}: {e}"
    )

    raise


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