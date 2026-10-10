import time
import numpy as np
import airsim

from rrt_star import RRTStar


# ============================================================
# CONFIGURATION
# ============================================================

VEHICLE_NAME = "Drone1"
LIDAR_NAME = "Lidar1"

# RRT* planning coordinates.
# These are UAV-relative coordinates.
START = np.array([0.0, 0.0], dtype=np.float32)
GOAL = np.array([10.0, 0.0], dtype=np.float32)

MIN_DISTANCE = 1.0
MAX_DISTANCE = 20.0

MIN_HEIGHT = -1.0
MAX_HEIGHT = 1.5


# ============================================================
# UAV POSITION
# ============================================================

def get_vehicle_position(client):

    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )

    position = state.kinematics_estimated.position

    return np.array(
        [
            position.x_val,
            position.y_val,
            position.z_val
        ],
        dtype=np.float32
    )


# ============================================================
# RAW LIDAR
# ============================================================

def get_raw_lidar(client):

    lidar_data = client.getLidarData(
        lidar_name=LIDAR_NAME,
        vehicle_name=VEHICLE_NAME
    )

    if len(lidar_data.point_cloud) < 3:

        return np.empty(
            (0, 3),
            dtype=np.float32
        )

    return np.array(
        lidar_data.point_cloud,
        dtype=np.float32
    ).reshape(-1, 3)


# ============================================================
# WORLD → UAV RELATIVE
# ============================================================

def get_relative_lidar(client):

    world_points = get_raw_lidar(
        client
    )

    if len(world_points) == 0:

        return np.empty(
            (0, 3),
            dtype=np.float32
        )

    vehicle_position = get_vehicle_position(
        client
    )

    relative_points = (
        world_points - vehicle_position
    )

    return relative_points


# ============================================================
# OBSTACLE EXTRACTION
# ============================================================

def extract_obstacles(client):

    points = get_relative_lidar(
        client
    )

    if len(points) == 0:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    horizontal_distance = np.linalg.norm(
        points[:, :2],
        axis=1
    )

    height = points[:, 2]

    mask = (
        (horizontal_distance > MIN_DISTANCE)
        &
        (horizontal_distance < MAX_DISTANCE)
        &
        (height > MIN_HEIGHT)
        &
        (height < MAX_HEIGHT)
    )

    obstacle_points = points[mask]

    if len(obstacle_points) == 0:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    return obstacle_points[:, :2].astype(
        np.float32
    )


# ============================================================
# PATH LENGTH
# ============================================================

def calculate_path_length(path):

    if path is None or len(path) < 2:

        return 0.0

    total = 0.0

    for i in range(
        len(path) - 1
    ):

        p1 = np.array(
            path[i],
            dtype=np.float32
        )

        p2 = np.array(
            path[i + 1],
            dtype=np.float32
        )

        total += np.linalg.norm(
            p2 - p1
        )

    return float(total)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("DYNAMIC LiDAR → RRT* TEST")
    print("=" * 65)

    # --------------------------------------------------------
    # CONNECT
    # --------------------------------------------------------

    print("\nConnecting to AirSim...")

    client = airsim.MultirotorClient()

    client.confirmConnection()

    print("\nConnected!")

    # --------------------------------------------------------
    # API CONTROL
    # --------------------------------------------------------

    client.enableApiControl(
        True,
        vehicle_name=VEHICLE_NAME
    )

    # --------------------------------------------------------
    # PREPARE UAV
    # --------------------------------------------------------

    print("\nPreparing UAV...")

    try:

        client.hoverAsync(
            vehicle_name=VEHICLE_NAME
        ).join()

    except Exception:

        pass

    time.sleep(1)

    # --------------------------------------------------------
    # LAND
    # --------------------------------------------------------

    print("Landing current UAV...")

    try:

        client.landAsync(
            vehicle_name=VEHICLE_NAME
        ).join()

    except Exception as e:

        print(
            "Landing warning:",
            e
        )

    time.sleep(2)

    # --------------------------------------------------------
    # ARM
    # --------------------------------------------------------

    client.enableApiControl(
        True,
        vehicle_name=VEHICLE_NAME
    )

    client.armDisarm(
        True,
        vehicle_name=VEHICLE_NAME
    )

    # --------------------------------------------------------
    # TAKEOFF
    # --------------------------------------------------------

    print("Taking off...")

    client.takeoffAsync(
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(1)

    # --------------------------------------------------------
    # MOVE TO TEST POSITION
    # --------------------------------------------------------

    print("\nMoving UAV to test position...")

    print(
        "Target position: "
        "X=3, Y=0, Z=-2"
    )

    client.moveToPositionAsync(
        3.0,
        0.0,
        -2.0,
        2.0,
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(3)

    # --------------------------------------------------------
    # CURRENT UAV POSITION
    # --------------------------------------------------------

    vehicle_position = get_vehicle_position(
        client
    )

    print("\nUAV world position:")

    print(
        f"X = {vehicle_position[0]:.3f}"
    )

    print(
        f"Y = {vehicle_position[1]:.3f}"
    )

    print(
        f"Z = {vehicle_position[2]:.3f}"
    )

    # --------------------------------------------------------
    # READ LIDAR
    # --------------------------------------------------------

    print("\nReading LiDAR...")

    obstacles = extract_obstacles(
        client
    )

    print(
        f"Detected obstacle points: "
        f"{len(obstacles)}"
    )

    # --------------------------------------------------------
    # NO OBSTACLES
    # --------------------------------------------------------

    if len(obstacles) == 0:

        print(
            "\nERROR: No obstacles detected."
        )

        try:

            client.landAsync(
                vehicle_name=VEHICLE_NAME
            ).join()

        except Exception:

            pass

        client.armDisarm(
            False,
            vehicle_name=VEHICLE_NAME
        )

        client.enableApiControl(
            False,
            vehicle_name=VEHICLE_NAME
        )

        raise SystemExit

    # --------------------------------------------------------
    # OBSTACLE STATISTICS
    # --------------------------------------------------------

    print("\nObstacle point cloud:")

    print(
        f"X range: "
        f"{obstacles[:, 0].min():.3f}"
        f" → "
        f"{obstacles[:, 0].max():.3f}"
    )

    print(
        f"Y range: "
        f"{obstacles[:, 1].min():.3f}"
        f" → "
        f"{obstacles[:, 1].max():.3f}"
    )

    distances = np.linalg.norm(
        obstacles,
        axis=1
    )

    print(
        f"Closest point: "
        f"{distances.min():.3f} m"
    )

    print(
        f"Median distance: "
        f"{np.median(distances):.3f} m"
    )

    # --------------------------------------------------------
    # RRT* CONFIGURATION
    # --------------------------------------------------------

    print("\nRRT* configuration:")

    print(
        f"Start: {START}"
    )

    print(
        f"Goal:  {GOAL}"
    )

    print(
        "Max iterations: 3000"
    )

    print(
        "Step size: 0.8 m"
    )

    print(
        "Search radius: 2.0 m"
    )

    print(
        "Obstacle radius: 1.0 m"
    )

    # --------------------------------------------------------
    # CREATE RRT*
    # --------------------------------------------------------

    planner = RRTStar(
        start=START,
        goal=GOAL,
        obstacle_points=obstacles,

        x_bounds=(-2.0, 15.0),
        y_bounds=(-10.0, 10.0),

        max_iterations=3000,

        step_size=0.8,

        search_radius=2.0,

        obstacle_radius=1.0
    )

    # --------------------------------------------------------
    # RUN RRT*
    # --------------------------------------------------------

    print("\nRunning RRT*...")

    path = planner.plan()

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    if path is None:

        print(
            "\nRRT* FAILED!"
        )

        print(
            "No collision-free path was found."
        )

    else:

        print(
            "\nRRT* SUCCESS!"
        )

        print(
            f"Number of waypoints: "
            f"{len(path)}"
        )

        path_length = (
            calculate_path_length(
                path
            )
        )

        print(
            f"Path length: "
            f"{path_length:.3f} m"
        )

        print("\nGenerated path:")

        for i, point in enumerate(path):

            print(
                f"{i:02d}: "
                f"X={point[0]:.3f}, "
                f"Y={point[1]:.3f}"
            )

    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    print("\nLanding...")

    try:

        client.landAsync(
            vehicle_name=VEHICLE_NAME
        ).join()

    except Exception as e:

        print(
            "Landing warning:",
            e
        )

    client.armDisarm(
        False,
        vehicle_name=VEHICLE_NAME
    )

    client.enableApiControl(
        False,
        vehicle_name=VEHICLE_NAME
    )

    print("\nTest complete!")

    print("=" * 65)