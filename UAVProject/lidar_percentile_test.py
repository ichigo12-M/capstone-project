import airsim
import numpy as np
import time

# ---------------------------------------------------------
# Connect to AirSim
# ---------------------------------------------------------

client = airsim.MultirotorClient()
client.confirmConnection()

print("\nConnected to AirSim!")
print("Reading LiDAR percentile data...\n")

time.sleep(1)

# ---------------------------------------------------------
# Get LiDAR data
# ---------------------------------------------------------

lidar = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name="Drone1"
)

if len(lidar.point_cloud) < 3:
    print("No LiDAR points received!")
    exit()

# Convert flat point cloud into XYZ
points = np.array(
    lidar.point_cloud,
    dtype=np.float32
).reshape(-1, 3)

print(f"Total LiDAR points: {len(points)}")

# ---------------------------------------------------------
# Calculate distance and angle
# ---------------------------------------------------------

x = points[:, 0]
y = points[:, 1]

distance = np.sqrt(x**2 + y**2)

angles = np.degrees(np.arctan2(y, x))

# Keep angles between -180 and +180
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

# ---------------------------------------------------------
# Print percentile table
# ---------------------------------------------------------

print("\n" + "=" * 85)

print(
    f"{'SECTOR':<15}"
    f"{'POINTS':<10}"
    f"{'MIN':<10}"
    f"{'P10':<10}"
    f"{'P25':<10}"
    f"{'MEDIAN':<10}"
)

print("=" * 85)

for name, (start_angle, end_angle) in sectors.items():

    # Select points belonging to this sector
    mask = (
        (angles >= start_angle)
        & (angles < end_angle)
    )

    sector_distances = distance[mask]

    if len(sector_distances) == 0:
        print(
            f"{name:<15}"
            f"{0:<10}"
            f"{'N/A':<10}"
            f"{'N/A':<10}"
            f"{'N/A':<10}"
            f"{'N/A':<10}"
        )
        continue

    minimum = np.min(sector_distances)
    p10 = np.percentile(sector_distances, 10)
    p25 = np.percentile(sector_distances, 25)
    median = np.median(sector_distances)

    print(
        f"{name:<15}"
        f"{len(sector_distances):<10}"
        f"{minimum:<10.3f}"
        f"{p10:<10.3f}"
        f"{p25:<10.3f}"
        f"{median:<10.3f}"
    )

print("=" * 85)

print("\nWhat the values mean:")
print("MIN    = closest detected point")
print("P10    = distance below which 10% of points fall")
print("P25    = distance below which 25% of points fall")
print("MEDIAN = middle distance of the sector")

print("\nLiDAR percentile test complete!")