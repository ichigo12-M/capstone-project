import time
import numpy as np
import airsim


client = airsim.MultirotorClient()

client.confirmConnection()

vehicle = "Drone1"

client.enableApiControl(
    True,
    vehicle_name=vehicle
)

client.armDisarm(
    True,
    vehicle_name=vehicle
)

print("\nTaking off...")

client.takeoffAsync(
    vehicle_name=vehicle
).join()

client.moveToZAsync(
    -2.0,
    1.0,
    vehicle_name=vehicle
).join()

time.sleep(2)

# ---------------------------------------------------------
# UAV POSITION
# ---------------------------------------------------------

state = client.getMultirotorState(
    vehicle_name=vehicle
)

position = state.kinematics_estimated.position

print("\n========================================")
print("FRAME DEBUG")
print("========================================")

print(
    f"\nUAV position:"
    f" X={position.x_val:.3f}"
    f" Y={position.y_val:.3f}"
    f" Z={position.z_val:.3f}"
)

# ---------------------------------------------------------
# LIDAR DATA
# ---------------------------------------------------------

lidar = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name=vehicle
)

points = np.array(
    lidar.point_cloud,
    dtype=np.float32
).reshape(-1, 3)

print(
    f"\nLiDAR points: {len(points)}"
)

if len(points) > 0:

    print("\nLiDAR ranges:")

    print(
        f"X: {points[:,0].min():.3f}"
        f" -> {points[:,0].max():.3f}"
    )

    print(
        f"Y: {points[:,1].min():.3f}"
        f" -> {points[:,1].max():.3f}"
    )

    print(
        f"Z: {points[:,2].min():.3f}"
        f" -> {points[:,2].max():.3f}"
    )

    # Horizontal distance
    horizontal_distance = np.linalg.norm(
        points[:, :2],
        axis=1
    )

    closest = np.argsort(
        horizontal_distance
    )[:20]

    print("\n20 closest LiDAR points:")

    for i in closest:

        print(
            f"X={points[i,0]:7.3f} "
            f"Y={points[i,1]:7.3f} "
            f"Z={points[i,2]:7.3f} "
            f"D={horizontal_distance[i]:7.3f}"
        )

# ---------------------------------------------------------
# LIDAR SENSOR POSE
# ---------------------------------------------------------

pose = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name=vehicle
).pose

print("\nLiDAR pose relative to vehicle:")

print(
    f"Position:"
    f" X={pose.position.x_val:.3f}"
    f" Y={pose.position.y_val:.3f}"
    f" Z={pose.position.z_val:.3f}"
)

print(
    f"Orientation:"
    f" W={pose.orientation.w_val:.3f}"
    f" X={pose.orientation.x_val:.3f}"
    f" Y={pose.orientation.y_val:.3f}"
    f" Z={pose.orientation.z_val:.3f}"
)

# ---------------------------------------------------------
# LAND
# ---------------------------------------------------------

print("\nLanding...")

client.landAsync(
    vehicle_name=vehicle
).join()

client.armDisarm(
    False,
    vehicle_name=vehicle
)

client.enableApiControl(
    False,
    vehicle_name=vehicle
)

print("\nDebug complete.")