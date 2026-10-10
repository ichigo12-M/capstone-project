import airsim
import numpy as np
import time

client = airsim.MultirotorClient()
client.confirmConnection()

vehicle = "Drone1"

def scan(label):
    lidar = client.getLidarData(
        lidar_name="Lidar1",
        vehicle_name=vehicle
    )

    points = np.array(
        lidar.point_cloud,
        dtype=np.float32
    ).reshape(-1, 3)

    distances = np.linalg.norm(points, axis=1)

    print(f"\n===== {label} =====")
    print("Points:", len(points))
    print("Minimum distance:", np.min(distances))

    indices = np.argsort(distances)

    print("\nClosest 5 points:")

    for i in indices[:5]:
        print(
            f"Distance={distances[i]:.3f}  "
            f"X={points[i,0]:.3f}  "
            f"Y={points[i,1]:.3f}  "
            f"Z={points[i,2]:.3f}"
        )


print("\nTaking off...")

client.enableApiControl(True)
client.armDisarm(True)

client.takeoffAsync().join()

time.sleep(2)

scan("BEFORE MOVEMENT")

print("\nMoving drone forward 5 meters...")

client.moveByVelocityAsync(
    2,
    0,
    0,
    2.5,
    vehicle_name=vehicle
).join()

time.sleep(1)

scan("AFTER MOVEMENT")

print("\nReturning...")

client.moveByVelocityAsync(
    -2,
    0,
    0,
    2.5,
    vehicle_name=vehicle
).join()

time.sleep(1)

print("\nLanding...")

client.landAsync().join()

client.armDisarm(False)
client.enableApiControl(False)

print("\nTest complete.")