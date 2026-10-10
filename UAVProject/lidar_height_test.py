import airsim
import numpy as np

client = airsim.MultirotorClient()
client.confirmConnection()

lidar = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name="Drone1"
)

points = np.array(
    lidar.point_cloud,
    dtype=np.float32
).reshape(-1, 3)

distances = np.linalg.norm(points, axis=1)

# Sort points by distance
indices = np.argsort(distances)

print("\nClosest 30 LiDAR points:")
print("--------------------------------")

for i in indices[:30]:
    x, y, z = points[i]
    d = distances[i]

    print(
        f"Distance: {d:6.3f} m   "
        f"X: {x:7.3f}   "
        f"Y: {y:7.3f}   "
        f"Z: {z:7.3f}"
    )

print("--------------------------------")
print("Total points:", len(points))