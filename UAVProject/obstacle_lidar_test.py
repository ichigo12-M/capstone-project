import airsim
import numpy as np
import time


print("\n========================================")
print("OBSTACLE + LiDAR TEST")
print("========================================\n")


client = airsim.MultirotorClient()

client.confirmConnection()

vehicle = "Drone1"
lidar_name = "Lidar1"


# =========================================================
# GET LIDAR
# =========================================================

print("\nReading LiDAR...")

lidar = client.getLidarData(
    lidar_name=lidar_name,
    vehicle_name=vehicle
)


if len(lidar.point_cloud) < 3:

    print("\nERROR: No LiDAR points received.")

    raise SystemExit


points = np.array(
    lidar.point_cloud,
    dtype=np.float32
).reshape(-1, 3)


print(
    f"\nTotal LiDAR points: {len(points)}"
)


# =========================================================
# POINT COORDINATES
# =========================================================

x = points[:, 0]
y = points[:, 1]
z = points[:, 2]


distance = np.sqrt(
    x ** 2 + y ** 2
)


angles = np.degrees(
    np.arctan2(y, x)
)


angles = (
    (angles + 180.0) % 360.0
) - 180.0


# =========================================================
# 8 SECTORS
# =========================================================

sectors = [
    ("Front", -22.5, 22.5),
    ("Front-Right", 22.5, 67.5),
    ("Right", 67.5, 112.5),
    ("Back-Right", 112.5, 157.5),
    ("Back", 157.5, 180.0),
    ("Back-Left", -180.0, -157.5),
    ("Left", -157.5, -112.5),
    ("Front-Left", -112.5, -67.5),
]


print("\n========================================")
print("LiDAR SECTOR RESULTS")
print("========================================")


for name, start, end in sectors:

    mask = (
        (angles >= start)
        & (angles < end)
    )

    sector_distances = distance[mask]

    if len(sector_distances) == 0:

        print(
            f"{name:15s} "
            f"POINTS=0"
        )

        continue

    minimum = np.min(
        sector_distances
    )

    p10 = np.percentile(
        sector_distances,
        10
    )

    median = np.median(
        sector_distances
    )

    print(
        f"{name:15s} "
        f"POINTS={len(sector_distances):4d} "
        f"MIN={minimum:6.3f} "
        f"P10={p10:6.3f} "
        f"MEDIAN={median:6.3f}"
    )


# =========================================================
# CLOSEST POINTS
# =========================================================

print("\n========================================")
print("10 CLOSEST LiDAR POINTS")
print("========================================")


closest_indices = np.argsort(
    distance
)[:10]


for i in closest_indices:

    print(
        f"X={x[i]:7.3f} "
        f"Y={y[i]:7.3f} "
        f"Z={z[i]:7.3f} "
        f"Distance={distance[i]:7.3f}"
    )


print("\n========================================")
print("LiDAR obstacle test complete")
print("========================================")