import airsim
import numpy as np
import matplotlib.pyplot as plt

from rrt_star import RRTStar


print("\n========================================")
print("RRT* OBSTACLE AVOIDANCE TEST")
print("========================================\n")


# =========================================================
# CONNECT TO AIRSIM
# =========================================================

client = airsim.MultirotorClient()

client.confirmConnection()


# =========================================================
# GET LiDAR
# =========================================================

lidar = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name="Drone1"
)


if len(lidar.point_cloud) < 3:

    print("ERROR: No LiDAR points.")

    raise SystemExit


points = np.array(
    lidar.point_cloud,
    dtype=np.float32
).reshape(-1, 3)


print(
    f"Raw LiDAR points: {len(points)}"
)


# =========================================================
# REMOVE SELF POINTS
# =========================================================

x = points[:, 0]
y = points[:, 1]

distance = np.sqrt(
    x ** 2 + y ** 2
)


valid = distance > 1.5

points = points[valid]


# =========================================================
# EXTRACT OBSTACLE REGION
#
# For this first controlled experiment,
# use the cube region we just verified.
# =========================================================

obstacle_mask = (
    (points[:, 0] > 4.5)
    &
    (points[:, 0] < 7.5)
    &
    (np.abs(points[:, 1]) < 2.8)
)


obstacle_points = points[
    obstacle_mask
][:, :2]


print(
    f"Obstacle LiDAR points: "
    f"{len(obstacle_points)}"
)


if len(obstacle_points) == 0:

    print(
        "ERROR: No obstacle points detected."
    )

    raise SystemExit


# =========================================================
# START / GOAL
# =========================================================

start = np.array(
    [0.0, 0.0],
    dtype=np.float32
)


goal = np.array(
    [15.0, 0.0],
    dtype=np.float32
)


print("\nStart:")
print(start)


print("\nGoal:")
print(goal)


# =========================================================
# RRT*
# =========================================================

planner = RRTStar(
    start=start,
    goal=goal,
    obstacle_points=obstacle_points,

    x_bounds=(-2.0, 18.0),

    y_bounds=(-8.0, 8.0),

    max_iterations=2000,

    step_size=0.8,

    search_radius=2.0,

    obstacle_radius=1.2
)


print(
    "\nRunning RRT*..."
)


path = planner.plan()


# =========================================================
# RESULT
# =========================================================

if path is None:

    print(
        "\nRRT* FAILED to find a path."
    )

    raise SystemExit


print(
    "\nRRT* SUCCESS!"
)


print(
    f"Path points: {len(path)}"
)


# =========================================================
# PATH LENGTH
# =========================================================

path_length = 0.0

for i in range(
    len(path) - 1
):

    path_length += np.linalg.norm(
        path[i + 1]
        - path[i]
    )


print(
    f"Path length: "
    f"{path_length:.3f} m"
)


# =========================================================
# PRINT PATH
# =========================================================

print(
    "\nRRT* PATH:"
)


for i, point in enumerate(path):

    print(
        f"{i:03d}: "
        f"X={point[0]:7.3f} "
        f"Y={point[1]:7.3f}"
    )


# =========================================================
# VISUALIZATION
# =========================================================

plt.figure(
    figsize=(10, 7)
)


# All obstacle points

plt.scatter(
    obstacle_points[:, 0],
    obstacle_points[:, 1],
    s=8,
    label="LiDAR obstacle"
)


# RRT* path

plt.plot(
    path[:, 0],
    path[:, 1],
    linewidth=3,
    label="RRT* path"
)


# Start

plt.scatter(
    start[0],
    start[1],
    s=100,
    marker="o",
    label="Start"
)


# Goal

plt.scatter(
    goal[0],
    goal[1],
    s=100,
    marker="*",
    label="Goal"
)


plt.xlabel("X (m)")

plt.ylabel("Y (m)")

plt.title(
    "RRT* Local Path Planning from LiDAR"
)

plt.legend()

plt.grid(True)

plt.axis("equal")

plt.show()


print(
    "\n========================================"
)

print(
    "RRT* test complete"
)

print(
    "========================================"
)