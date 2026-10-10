import airsim
import numpy as np


print("\n========================================")
print("CUBE-SPECIFIC LiDAR DETECTION")
print("========================================\n")


client = airsim.MultirotorClient()
client.confirmConnection()

vehicle = "Drone1"
lidar_name = "Lidar1"


# =========================================================
# GET LiDAR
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
    f"Total LiDAR points: {len(points)}"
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
# CUBE REGION
#
# Cube was spawned approximately at:
#
# X = 8
# Y = 0
# Z = -2
#
# We look for points:
#
# X > 5
# |Y| < 2.5
#
# =========================================================

cube_region = (
    (x > 5.0)
    &
    (x < 10.0)
    &
    (np.abs(y) < 2.5)
)


cube_points = points[cube_region]

cube_distances = distance[cube_region]


print("\n========================================")
print("CANDIDATE CUBE POINTS")
print("========================================")


print(
    f"Candidate points: "
    f"{len(cube_points)}"
)


if len(cube_points) == 0:

    print(
        "\nNo points found in expected cube region."
    )

else:

    print(
        f"Minimum X: "
        f"{np.min(cube_points[:, 0]):.3f}"
    )

    print(
        f"Maximum X: "
        f"{np.max(cube_points[:, 0]):.3f}"
    )

    print(
        f"Minimum Y: "
        f"{np.min(cube_points[:, 1]):.3f}"
    )

    print(
        f"Maximum Y: "
        f"{np.max(cube_points[:, 1]):.3f}"
    )

    print(
        f"Minimum Z: "
        f"{np.min(cube_points[:, 2]):.3f}"
    )

    print(
        f"Maximum Z: "
        f"{np.max(cube_points[:, 2]):.3f}"
    )

    print(
        f"Closest candidate: "
        f"{np.min(cube_distances):.3f} m"
    )

    print(
        f"Median candidate distance: "
        f"{np.median(cube_distances):.3f} m"
    )


# =========================================================
# PRINT SAMPLE POINTS
# =========================================================

print("\n========================================")
print("SAMPLE CUBE-REGION POINTS")
print("========================================")


if len(cube_points) > 0:

    sorted_indices = np.argsort(
        cube_distances
    )

    for i in sorted_indices[:30]:

        p = cube_points[i]

        d = cube_distances[i]

        print(
            f"X={p[0]:7.3f} "
            f"Y={p[1]:7.3f} "
            f"Z={p[2]:7.3f} "
            f"Distance={d:7.3f}"
        )


# =========================================================
# FORWARD OBSTACLE DISTANCE
# =========================================================

forward_region = (
    (x > 4.0)
    &
    (np.abs(y) < 1.5)
)


forward_points = points[forward_region]

forward_distances = distance[forward_region]


print("\n========================================")
print("FORWARD OBSTACLE REGION")
print("========================================")


print(
    f"Forward points: "
    f"{len(forward_points)}"
)


if len(forward_distances) > 0:

    print(
        f"Closest forward point: "
        f"{np.min(forward_distances):.3f} m"
    )

    print(
        f"P10 forward distance: "
        f"{np.percentile(forward_distances, 10):.3f} m"
    )

    print(
        f"Median forward distance: "
        f"{np.median(forward_distances):.3f} m"
    )


print("\n========================================")
print("Cube detection test complete")
print("========================================")