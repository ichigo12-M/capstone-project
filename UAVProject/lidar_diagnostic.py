import airsim
import numpy as np

print("Connecting to AirSim...")

client = airsim.MultirotorClient()
client.confirmConnection()

print("\n================================")
print("       LIDAR DIAGNOSTIC")
print("================================")

lidar = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name="Drone1"
)

points = np.array(
    lidar.point_cloud,
    dtype=np.float32
).reshape(-1, 3)

print("\nTotal points:", len(points))

print("\nFirst 20 points:")
print(points[:20])

# Calculate horizontal angle
angles = np.degrees(
    np.arctan2(points[:, 1], points[:, 0])
)

angles = (angles + 180) % 360 - 180

print("\nFirst 20 horizontal angles:")
print(angles[:20])

print("\nDistance statistics:")
print("Minimum:", np.min(np.linalg.norm(points, axis=1)))
print("Maximum:", np.max(np.linalg.norm(points, axis=1)))
print("Mean:", np.mean(np.linalg.norm(points, axis=1)))

print("\nX range:")
print(np.min(points[:, 0]), "to", np.max(points[:, 0]))

print("\nY range:")
print(np.min(points[:, 1]), "to", np.max(points[:, 1]))

print("\nZ range:")
print(np.min(points[:, 2]), "to", np.max(points[:, 2]))

print("\nDiagnostic complete.")