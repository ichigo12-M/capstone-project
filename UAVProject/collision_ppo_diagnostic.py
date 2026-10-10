import airsim
import time


print("\n========================================")
print("PPO Collision Diagnostic")
print("========================================\n")


client = airsim.MultirotorClient()
client.confirmConnection()

vehicle = "Drone1"


def print_collision(label):

    collision = client.simGetCollisionInfo(
        vehicle_name=vehicle
    )

    print(
        f"{label}: "
        f"has_collided={collision.has_collided}, "
        f"object={collision.object_name}, "
        f"penetration={collision.penetration_depth}"
    )


# ---------------------------------------------------------
# Before reset
# ---------------------------------------------------------

print_collision("1. BEFORE RESET")


# ---------------------------------------------------------
# Reset
# ---------------------------------------------------------

client.reset()

time.sleep(1)

print_collision("2. AFTER RESET")


# ---------------------------------------------------------
# API control
# ---------------------------------------------------------

client.enableApiControl(
    True,
    vehicle_name=vehicle
)

client.armDisarm(
    True,
    vehicle_name=vehicle
)

time.sleep(0.5)

print_collision("3. AFTER ARMING")


# ---------------------------------------------------------
# Takeoff
# ---------------------------------------------------------

print("\nTaking off...")

client.takeoffAsync(
    vehicle_name=vehicle
).join()

time.sleep(1)

print_collision("4. AFTER TAKEOFF")


# ---------------------------------------------------------
# Move to safe altitude
# ---------------------------------------------------------

print("\nMoving to safe altitude...")

client.moveToZAsync(
    -2.0,
    1.0,
    vehicle_name=vehicle
).join()

time.sleep(1)

print_collision("5. AFTER SAFE ALTITUDE")


# ---------------------------------------------------------
# Wait
# ---------------------------------------------------------

print("\nWaiting 2 seconds...")

time.sleep(2)

print_collision("6. AFTER WAIT")


# ---------------------------------------------------------
# Move forward
# ---------------------------------------------------------

print("\nMoving forward...")

client.moveByVelocityAsync(
    1.5,
    0,
    0,
    0.3,
    drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
    yaw_mode=airsim.YawMode(
        is_rate=False,
        yaw_or_rate=0
    ),
    vehicle_name=vehicle
)

time.sleep(0.5)

print_collision("7. AFTER FORWARD")


# ---------------------------------------------------------
# Position
# ---------------------------------------------------------

state = client.getMultirotorState(
    vehicle_name=vehicle
)

position = state.kinematics_estimated.position

print("\nDrone position:")

print(
    f"X = {position.x_val:.3f}"
)

print(
    f"Y = {position.y_val:.3f}"
)

print(
    f"Z = {position.z_val:.3f}"
)


# ---------------------------------------------------------
# Cleanup
# ---------------------------------------------------------

print("\nLanding...")

client.landAsync(
    vehicle_name=vehicle
).join()

time.sleep(1)

client.armDisarm(
    False,
    vehicle_name=vehicle
)

client.enableApiControl(
    False,
    vehicle_name=vehicle
)

print("\n========================================")
print("Diagnostic complete")
print("========================================")