import airsim
import numpy as np
import time


print("Connecting to AirSim...")

client = airsim.MultirotorClient()
client.confirmConnection()

print("\n================================")
print("     OBSTACLE DETECTOR")
print("================================")


while True:

    # Get LiDAR data
    lidar = client.getLidarData(
        lidar_name="Lidar1",
        vehicle_name="Drone1"
    )

    if len(lidar.point_cloud) == 0:
        print("\rNo LiDAR points received.", end="")
        time.sleep(0.2)
        continue

    # Convert LiDAR data to Nx3 points
    points = np.array(
        lidar.point_cloud,
        dtype=np.float32
    ).reshape(-1, 3)

    # ------------------------------------------------
    # Filter out points far below/above UAV
    # ------------------------------------------------

    # Keep points within approximately 2 m vertically
    # around the LiDAR/UAV flight level.
    height_mask = (
        (points[:, 2] > -2.0) &
        (points[:, 2] < 2.0)
    )

    points = points[height_mask]

    if len(points) == 0:
        print("\nNo usable obstacle points.")
        time.sleep(1)
        continue

    # ------------------------------------------------
    # Calculate horizontal distances
    # ------------------------------------------------

    horizontal_distance = np.sqrt(
        points[:, 0] ** 2 +
        points[:, 1] ** 2
    )

    # Horizontal angle
    angles = np.degrees(
        np.arctan2(points[:, 1], points[:, 0])
    )

    angles = (angles + 180) % 360 - 180

    # ------------------------------------------------
    # 8 directional sectors
    # ------------------------------------------------

    sector_ranges = {
        "FRONT": (-22.5, 22.5),
        "FRONT-RIGHT": (-67.5, -22.5),
        "RIGHT": (-112.5, -67.5),
        "BACK-RIGHT": (-157.5, -112.5),
        "BACK": None,
        "BACK-LEFT": (112.5, 157.5),
        "LEFT": (67.5, 112.5),
        "FRONT-LEFT": (22.5, 67.5)
    }

    nearest = {}

    for sector, angle_range in sector_ranges.items():

        if sector == "BACK":

            mask = (
                (angles >= 157.5) |
                (angles < -157.5)
            )

        else:

            low, high = angle_range

            mask = (
                (angles >= low) &
                (angles < high)
            )

        if np.any(mask):
            nearest[sector] = float(
                np.min(horizontal_distance[mask])
            )
        else:
            nearest[sector] = 30.0

    # ------------------------------------------------
    # Display results
    # ------------------------------------------------

    print("\n\n--------------------------------")
    print("Nearest horizontal obstacle")
    print("--------------------------------")

    for sector, distance in nearest.items():

        print(
            f"{sector:12s}: {distance:6.2f} m"
        )

    print("--------------------------------")
    print(
        f"Closest: {min(nearest.values()):.2f} m"
    )
    print("--------------------------------")

    time.sleep(1)