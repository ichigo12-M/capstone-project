import airsim
import time

print("Connecting to AirSim...")

client = airsim.MultirotorClient()

client.confirmConnection()

print("Connected to AirSim!")
print("Arming drone...")

client.enableApiControl(True)
client.armDisarm(True)

print("Taking off...")

client.takeoffAsync().join()

print("Drone is flying!")

time.sleep(3)

print("Landing...")

client.landAsync().join()

client.armDisarm(False)
client.enableApiControl(False)

print("Test complete!")