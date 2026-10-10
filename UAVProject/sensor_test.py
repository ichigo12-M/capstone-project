import airsim
import numpy as np
import time

print("Connecting to AirSim...")

client = airsim.MultirotorClient()
client.confirmConnection()

print("\n================================")
print("     AIRSIM SENSOR TEST")
print("================================")

# -------------------------------------------------
# 1. LiDAR
# -------------------------------------------------

print("\n[1] Testing LiDAR...")

lidar = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name="Drone1"
)

print("LiDAR timestamp:", lidar.time_stamp)
print("LiDAR points:", len(lidar.point_cloud) // 3)

if len(lidar.point_cloud) > 0:
    points = np.array(lidar.point_cloud, dtype=np.float32).reshape(-1, 3)

    print("First 5 LiDAR points:")
    print(points[:5])

    print("Minimum distance:",
          np.min(np.linalg.norm(points, axis=1)))

else:
    print("WARNING: No LiDAR points received.")


# -------------------------------------------------
# 2. RGB Camera
# -------------------------------------------------

print("\n[2] Testing RGB Camera...")

responses = client.simGetImages([
    airsim.ImageRequest(
        "0",
        airsim.ImageType.Scene,
        False,
        False
    )
], vehicle_name="Drone1")

response = responses[0]

print("Camera width:", response.width)
print("Camera height:", response.height)
print("Image bytes:", len(response.image_data_uint8))

if response.image_data_uint8:
    print("RGB camera: OK")
else:
    print("WARNING: No image received.")


# -------------------------------------------------
# 3. IMU
# -------------------------------------------------

print("\n[3] Testing IMU...")

imu = client.getImuData(
    imu_name="",
    vehicle_name="Drone1"
)

print("IMU orientation:")
print(imu.orientation)

print("Linear acceleration:")
print(imu.linear_acceleration)

print("Angular velocity:")
print(imu.angular_velocity)


# -------------------------------------------------
# 4. GPS
# -------------------------------------------------

print("\n[4] Testing GPS...")

gps = client.getGpsData(
    gps_name="",
    vehicle_name="Drone1"
)

print("GPS latitude:",
      gps.gnss.geo_point.latitude)

print("GPS longitude:",
      gps.gnss.geo_point.longitude)

print("GPS altitude:",
      gps.gnss.geo_point.altitude)


# -------------------------------------------------
# Finished
# -------------------------------------------------

print("\n================================")
print("     SENSOR TEST COMPLETE")
print("================================")

print("\nAll four sensor interfaces were queried successfully.")