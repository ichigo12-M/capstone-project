import time
import numpy as np
import airsim


class LidarObstacleExtractor:

    def __init__(
        self,
        vehicle_name="Drone1",
        lidar_name="Lidar1",
        min_distance=1.0,
        max_distance=20.0,
        min_height=-1.0,
        max_height=1.5
    ):
        self.vehicle_name = vehicle_name
        self.lidar_name = lidar_name

        self.min_distance = min_distance
        self.max_distance = max_distance

        self.min_height = min_height
        self.max_height = max_height

    # =========================================================
    # UAV POSITION
    # =========================================================

    def get_vehicle_position(self, client):

        state = client.getMultirotorState(
            vehicle_name=self.vehicle_name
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

    # =========================================================
    # RAW LIDAR
    # =========================================================

    def get_raw_points(self, client):

        lidar_data = client.getLidarData(
            lidar_name=self.lidar_name,
            vehicle_name=self.vehicle_name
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

    # =========================================================
    # WORLD → UAV RELATIVE
    # =========================================================

    def get_relative_points(self, client):

        points = self.get_raw_points(client)

        if len(points) == 0:
            return np.empty(
                (0, 3),
                dtype=np.float32
            )

        vehicle_position = self.get_vehicle_position(
            client
        )

        return points - vehicle_position

    # =========================================================
    # FILTER OBSTACLE POINTS
    # =========================================================

    def get_obstacle_points(self, client):

        points = self.get_relative_points(client)

        if len(points) == 0:
            return np.empty(
                (0, 2),
                dtype=np.float32
            )

        distance = np.linalg.norm(
            points[:, :2],
            axis=1
        )

        height = points[:, 2]

        mask = (
            (distance > self.min_distance)
            &
            (distance < self.max_distance)
            &
            (height > self.min_height)
            &
            (height < self.max_height)
        )

        filtered = points[mask]

        return filtered[:, :2].astype(
            np.float32
        )


# =============================================================
# MAIN TEST
# =============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("TARGETED CUBE DETECTION TEST")
    print("=" * 60)

    vehicle = "Drone1"

    # ---------------------------------------------------------
    # CONNECT
    # ---------------------------------------------------------

    print("\nConnecting to AirSim...")

    client = airsim.MultirotorClient()

    client.confirmConnection()

    print("\nConnected!")

    # ---------------------------------------------------------
    # CREATE EXTRACTOR
    # ---------------------------------------------------------

    extractor = LidarObstacleExtractor(
        vehicle_name=vehicle,
        lidar_name="Lidar1",

        min_distance=1.0,
        max_distance=20.0,

        min_height=-1.0,
        max_height=1.5
    )

    # ---------------------------------------------------------
    # API CONTROL
    # ---------------------------------------------------------

    client.enableApiControl(
        True,
        vehicle_name=vehicle
    )

    # ---------------------------------------------------------
    # LAND
    # ---------------------------------------------------------

    print("\nPreparing UAV...")

    try:
        client.hoverAsync(
            vehicle_name=vehicle
        ).join()
    except Exception:
        pass

    time.sleep(1)

    print("Landing...")

    try:
        client.landAsync(
            vehicle_name=vehicle
        ).join()
    except Exception as e:
        print("Landing warning:", e)

    time.sleep(2)

    # ---------------------------------------------------------
    # ARM
    # ---------------------------------------------------------

    client.enableApiControl(
        True,
        vehicle_name=vehicle
    )

    client.armDisarm(
        True,
        vehicle_name=vehicle
    )

    # ---------------------------------------------------------
    # TAKEOFF
    # ---------------------------------------------------------

    print("Taking off...")

    client.takeoffAsync(
        vehicle_name=vehicle
    ).join()

    time.sleep(1)

    # ---------------------------------------------------------
    # MOVE TO KNOWN TEST POSITION
    # ---------------------------------------------------------

    print("\nMoving UAV to test position...")

    print("Target UAV position:")
    print("X = 3.0")
    print("Y = 0.0")
    print("Z = -2.0")

    client.moveToPositionAsync(
        3.0,
        0.0,
        -2.0,
        2.0,
        vehicle_name=vehicle
    ).join()

    time.sleep(3)

    # ---------------------------------------------------------
    # GET ACTUAL UAV POSITION
    # ---------------------------------------------------------

    position = extractor.get_vehicle_position(
        client
    )

    print("\nActual UAV position:")

    print(
        f"X = {position[0]:.3f}"
    )

    print(
        f"Y = {position[1]:.3f}"
    )

    print(
        f"Z = {position[2]:.3f}"
    )

    # ---------------------------------------------------------
    # RAW LIDAR
    # ---------------------------------------------------------

    raw_points = extractor.get_raw_points(
        client
    )

    print("\nRAW LiDAR")
    print("-" * 45)

    print(
        f"Points: {len(raw_points)}"
    )

    if len(raw_points) > 0:

        print(
            f"World X: "
            f"{raw_points[:, 0].min():.3f}"
            f" → "
            f"{raw_points[:, 0].max():.3f}"
        )

        print(
            f"World Y: "
            f"{raw_points[:, 1].min():.3f}"
            f" → "
            f"{raw_points[:, 1].max():.3f}"
        )

        print(
            f"World Z: "
            f"{raw_points[:, 2].min():.3f}"
            f" → "
            f"{raw_points[:, 2].max():.3f}"
        )

    # ---------------------------------------------------------
    # RELATIVE LIDAR
    # ---------------------------------------------------------

    relative = extractor.get_relative_points(
        client
    )

    print("\nUAV-RELATIVE LiDAR")
    print("-" * 45)

    print(
        f"Points: {len(relative)}"
    )

    if len(relative) > 0:

        print(
            f"Relative X: "
            f"{relative[:, 0].min():.3f}"
            f" → "
            f"{relative[:, 0].max():.3f}"
        )

        print(
            f"Relative Y: "
            f"{relative[:, 1].min():.3f}"
            f" → "
            f"{relative[:, 1].max():.3f}"
        )

        print(
            f"Relative Z: "
            f"{relative[:, 2].min():.3f}"
            f" → "
            f"{relative[:, 2].max():.3f}"
        )

    # ---------------------------------------------------------
    # EXPECTED CUBE REGION
    # ---------------------------------------------------------

    print("\nKNOWN CUBE SEARCH")
    print("-" * 45)

    # Cube is expected around world:
    # X = 8
    # Y = 0
    # Z = -2
    #
    # UAV is around:
    # X = 3
    # Y = 0
    # Z = -2
    #
    # Therefore expected relative cube:
    # X ≈ +5
    # Y ≈ 0

    if len(relative) > 0:

        cube_mask = (
            (relative[:, 0] > 3.0)
            &
            (relative[:, 0] < 8.0)
            &
            (relative[:, 1] > -3.0)
            &
            (relative[:, 1] < 3.0)
            &
            (relative[:, 2] > -1.0)
            &
            (relative[:, 2] < 1.5)
        )

        cube_points = relative[cube_mask]

        print(
            f"Candidate cube points: "
            f"{len(cube_points)}"
        )

        if len(cube_points) > 0:

            print(
                f"Cube-relative X: "
                f"{cube_points[:, 0].min():.3f}"
                f" → "
                f"{cube_points[:, 0].max():.3f}"
            )

            print(
                f"Cube-relative Y: "
                f"{cube_points[:, 1].min():.3f}"
                f" → "
                f"{cube_points[:, 1].max():.3f}"
            )

            print(
                f"Cube-relative Z: "
                f"{cube_points[:, 2].min():.3f}"
                f" → "
                f"{cube_points[:, 2].max():.3f}"
            )

            distances = np.linalg.norm(
                cube_points[:, :2],
                axis=1
            )

            print(
                f"Closest cube point: "
                f"{distances.min():.3f} m"
            )

            print(
                "\nSUCCESS: Cube detected!"
            )

        else:

            print(
                "\nCube was NOT detected."
            )

    # ---------------------------------------------------------
    # GENERAL FILTER
    # ---------------------------------------------------------

    obstacles = extractor.get_obstacle_points(
        client
    )

    print("\nGENERAL OBSTACLE FILTER")
    print("-" * 45)

    print(
        f"Obstacle points: "
        f"{len(obstacles)}"
    )

    if len(obstacles) > 0:

        distances = np.linalg.norm(
            obstacles,
            axis=1
        )

        print(
            f"Minimum distance: "
            f"{distances.min():.3f} m"
        )

        print(
            f"P10 distance: "
            f"{np.percentile(distances, 10):.3f} m"
        )

        print(
            f"Median distance: "
            f"{np.median(distances):.3f} m"
        )

    # ---------------------------------------------------------
    # CLEANUP
    # ---------------------------------------------------------

    print("\nLanding...")

    try:
        client.landAsync(
            vehicle_name=vehicle
        ).join()
    except Exception as e:
        print(
            "Landing warning:",
            e
        )

    client.armDisarm(
        False,
        vehicle_name=vehicle
    )

    client.enableApiControl(
        False,
        vehicle_name=vehicle
    )

    print("\nTest complete!")

    print("=" * 60)