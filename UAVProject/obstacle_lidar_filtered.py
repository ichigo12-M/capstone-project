import airsim
import numpy as np


print("\n========================================")
print("FILTERED OBSTACLE LiDAR TEST")
print("========================================\n")


client = airsim.MultirotorClient()
client.confirmConnection()

vehicle = "Drone1"
lidar_name = "Lidar1"


# =========================================================
# GET LIDAR
# =========================================================

lidar = client.getLidarData(
    lidar_name=lidar_name,
    vehicle_name=vehicle
)

if len(lidar.point_cloud) < 3:

    print("ERROR: No LiDAR points received.")
    raise SystemExit


points = np.array(
    lidar.point_cloud,
    dtype=np.float32
).reshape(-1, 3)


print(
    f"Total raw LiDAR points: {len(points)}"
)


# =========================================================
# COORDINATES
# =========================================================

x = points[:, 0]
y = points[:, 1]
z = points[:, 2]

distance = np.sqrt(
    x ** 2 + y ** 2
)


# =========================================================
# REMOVE VERY CLOSE SELF-POINTS
# =========================================================

# Points within 1.5 m of the sensor are ignored.
#
# This removes the UAV/body-related LiDAR returns.

valid = distance > 1.5


filtered_points = points[valid]

filtered_distance = distance[valid]


print(
    f"Points after self-filter: "
    f"{len(filtered_points)}"
)


if len(filtered_points) == 0:

    print(
        "\nNo points remain after filtering."
    )

    raise SystemExit


# =========================================================
# FILTERED CLOSEST POINTS
# =========================================================

print("\n========================================")
print("CLOSEST FILTERED LiDAR POINTS")
print("========================================")


sorted_indices = np.argsort(
    filtered_distance
)


for i in sorted_indices[:20]:

    p = filtered_points[i]

    d = filtered_distance[i]

    print(
        f"X={p[0]:7.3f} "
        f"Y={p[1]:7.3f} "
        f"Z={p[2]:7.3f} "
        f"Distance={d:7.3f}"
    )


# =========================================================
# FRONT SECTOR
# =========================================================

fx = filtered_points[:, 0]
fy = filtered_points[:, 1]

front_mask = (
    (fx > 0)
    &
    (np.abs(fy) < fx * np.tan(np.radians(22.5)))
)


front_points = filtered_points[front_mask]

front_distances = filtered_distance[front_mask]


print("\n========================================")
print("FILTERED FRONT SECTOR")
print("========================================")


print(
    f"Front points: {len(front_points)}"
)


if len(front_distances) > 0:

    print(
        f"Minimum distance: "
        f"{np.min(front_distances):.3f} m"
    )

    print(
        f"P10 distance: "
        f"{np.percentile(front_distances, 10):.3f} m"
    )

    print(
        f"Median distance: "
        f"{np.median(front_distances):.3f} m"
    )

    print(
        f"Maximum distance: "
        f"{np.max(front_distances):.3f} m"
    )


# =========================================================
# FORWARD POINTS
# =========================================================

print("\n========================================")
print("POINTS FARTHER THAN 4 METERS")
print("========================================")


far_mask = (
    filtered_distance > 4.0
)

far_points = filtered_points[far_mask]

far_distances = filtered_distance[far_mask]


print(
    f"Points > 4 m: {len(far_points)}"
)


if len(far_points) > 0:

    sorted_far = np.argsort(
        far_distances
    )

    for i in sorted_far[:20]:

        p = far_points[i]

        d = far_distances[i]

        print(
            f"X={p[0]:7.3f} "
            f"Y={p[1]:7.3f} "
            f"Z={p[2]:7.3f} "
            f"Distance={d:7.3f}"
        )


print("\n========================================")
print("Filtered LiDAR test complete")
print("========================================")