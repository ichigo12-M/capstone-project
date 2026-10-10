import airsim
import time

print("=" * 65)
print("AIRSIM UAV TAKEOFF SAFETY TEST")
print("=" * 65)

client = airsim.MultirotorClient()

print("\nConnecting to AirSim...")
client.confirmConnection()
print("Connected!")

print("\nResetting simulation...")
client.reset()
time.sleep(2)

print("\nInitial state:")
state = client.getMultirotorState()
collision = client.simGetCollisionInfo()

print(
    f"Position: "
    f"X={state.kinematics_estimated.position.x_val:.3f}, "
    f"Y={state.kinematics_estimated.position.y_val:.3f}, "
    f"Z={state.kinematics_estimated.position.z_val:.3f}"
)

print(f"Initial collision: {collision.has_collided}")
print(f"Collision object: {collision.object_name}")

print("\nEnabling API control...")
client.enableApiControl(True)

print("Arming...")
client.armDisarm(True)

print("\nTaking off...")

takeoff = client.takeoffAsync()
takeoff.join()

time.sleep(2)

state = client.getMultirotorState()
collision = client.simGetCollisionInfo()

pos = state.kinematics_estimated.position

print("\nAFTER TAKEOFF")
print("-" * 45)

print(
    f"Position: "
    f"X={pos.x_val:.3f}, "
    f"Y={pos.y_val:.3f}, "
    f"Z={pos.z_val:.3f}"
)

print(f"Collision: {collision.has_collided}")
print(f"Collision object: {collision.object_name}")

if collision.has_collided:
    print("\nWARNING: UAV is still colliding.")
else:
    print("\nTAKEOFF SAFETY CHECK: PASS")

print("\nMoving to safe altitude...")

client.moveToZAsync(
    -3.0,
    1.0
).join()

time.sleep(2)

state = client.getMultirotorState()
collision = client.simGetCollisionInfo()

pos = state.kinematics_estimated.position

print("\nAFTER SAFE-ALTITUDE MOVE")
print("-" * 45)

print(
    f"Position: "
    f"X={pos.x_val:.3f}, "
    f"Y={pos.y_val:.3f}, "
    f"Z={pos.z_val:.3f}"
)

print(f"Collision: {collision.has_collided}")
print(f"Collision object: {collision.object_name}")

if not collision.has_collided:
    print("\n========================================")
    print("UAV IS SAFE AND AIRBORNE")
    print("========================================")
else:
    print("\n========================================")
    print("UAV STILL REPORTS COLLISION")
    print("========================================")

print("\nLanding...")

client.landAsync().join()

client.armDisarm(False)
client.enableApiControl(False)

print("\nTest complete.")