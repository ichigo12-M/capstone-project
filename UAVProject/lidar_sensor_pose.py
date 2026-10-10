import airsim

client = airsim.MultirotorClient()
client.confirmConnection()

print("\nLiDAR sensor pose:")
print("--------------------------------")

pose = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name="Drone1"
).pose

print(pose)

print("\nVehicle pose:")
print("--------------------------------")

state = client.getMultirotorState(
    vehicle_name="Drone1"
)

print(state.kinematics_estimated.position)

print("\nDone.")