import airsim
import numpy as np
import math
import time

# Connect to AirSim
client = airsim.MultirotorClient()
client.confirmConnection()

print("\nConnected to AirSim!")
print("Reading LiDAR sectors...\n")

# Give simulator a moment
time.sleep(1)

# Get LiDAR data
lidar = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name="Drone1"
)

if len(lidar.point_cloud) < 3:
    print("No LiDAR points received!")
    exit()

# Convert flat list into XYZ points
points = np.array(lidar.point_cloud, dtype=np.float32).reshape(-1, 3)

print(f"Total LiDAR points: {len(points)}")

# ---------------------------------------------------------
# Calculate distance and angle for every point
# ---------------------------------------------------------

x = points[:, 0]
y = points[:, 1]

distance = np.sqrt(x**2 + y**2)

# Angle in degrees
# AirSim NED:
# +X = forward
# +Y = right
angles = np.degrees(np.arctan2(y, x))

# Convert angles to [-180, 180]
angles = (angles + 180) % 360 - 180

# ---------------------------------------------------------
# Define 8 sectors
# ---------------------------------------------------------

sectors = {
    "Front":       (-22.5, 22.5),
    "Front-Right": (22.5, 67.5),
    "Right":       (67.5, 112.5),
    "Back-Right":  (112.5, 157.5),
    "Back":        (157.5, 180.0),
    "Back-Left":   (-180.0, -157.5),
    "Left":        (-157.5, -112.5),
    "Front-Left":  (-112.5, -67.5),
}

print("\n" + "=" * 75)
print(f"{'SECTOR':<15} {'POINTS':<10} {'MIN (m)':<12} {'MEDIAN (m)':<12}")
print("=" * 75)

sector_values = {}

for name, (start_angle, end_angle) in sectors.items():

    if name == "Back":
        mask = (angles >= start_angle) & (angles <= end_angle)
    elif name == "Back-Left":
        mask = (angles >= start_angle) & (angles <= end_angle)
    else:
        mask = (angles >= start_angle) & (angles < end_angle)

    sector_distances = distance[mask]

    if len(sector_distances) == 0:
        print(f"{name:<15} {'0':<10} {'N/A':<12} {'N/A':<12}")
        sector_values[name] = None
        continue

    min_distance = np.min(sector_distances)
    median_distance = np.median(sector_distances)

    sector_values[name] = {
        "min": min_distance,
        "median": median_distance
    }

    print(
        f"{name:<15} "
        f"{len(sector_distances):<10} "
        f"{min_distance:<12.3f} "
        f"{median_distance:<12.3f}"
    )

print("=" * 75)

# ---------------------------------------------------------
# Print closest point overall
# ---------------------------------------------------------

closest_index = np.argmin(distance)

print("\nClosest LiDAR point:")
print(f"X       : {x[closest_index]:.3f} m")
print(f"Y       : {y[closest_index]:.3f} m")
print(f"Z       : {points[closest_index, 2]:.3f} m")
print(f"Distance: {distance[closest_index]:.3f} m")
print(f"Angle   : {angles[closest_index]:.2f} degrees")

print("\nAngle convention:")
print("  0°    = Front")
print(" +90°   = Right")
print(" +180°  = Back")
print(" -90°   = Left")

print("\nLiDAR sector test complete!")