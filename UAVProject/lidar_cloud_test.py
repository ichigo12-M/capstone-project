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

print("\n================================")
print("       LIDAR CLOUD TEST")
print("================================")

print("\nTotal points:", len(points))

print("\nX range:")
print(f"{points[:,0].min():.2f} to {points[:,0].max():.2f}")

print("\nY range:")
print(f"{points[:,1].min():.2f} to {points[:,1].max():.2f}")

print("\nZ range:")
print(f"{points[:,2].min():.2f} to {points[:,2].max():.2f}")

print("\nFirst 50 points:")
print("--------------------------------")

for i, point in enumerate(points[:50]):
    x, y, z = point

    distance = np.sqrt(x*x + y*y + z*z)

    print(
        f"{i:02d}: "
        f"X={x:7.3f}  "
        f"Y={y:7.3f}  "
        f"Z={z:7.3f}  "
        f"D={distance:7.3f}"
    )

print("\n================================")
print("       TEST COMPLETE")
print("================================")