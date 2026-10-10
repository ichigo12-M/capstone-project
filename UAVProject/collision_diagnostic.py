import airsim
import time

VEHICLE_NAME = "Drone1"

print("=" * 65)
print("        AIRSIM UAV COLLISION DIAGNOSTIC")
print("=" * 65)

client = airsim.MultirotorClient()

print("\nConnecting to AirSim...")
client.confirmConnection()
print("Connected!")

print("\nResetting simulation...")
client.reset()
time.sleep(2)

client.enableApiControl(True, vehicle_name=VEHICLE_NAME)
client.armDisarm(True, vehicle_name=VEHICLE_NAME)

print("\nTaking off...")
client.takeoffAsync(vehicle_name=VEHICLE_NAME).join()

print("\nMoving to safe altitude...")
client.moveToZAsync(
    -2.5,
    1.0,
    vehicle_name=VEHICLE_NAME
).join()

time.sleep(1)

state = client.getMultirotorState(
    vehicle_name=VEHICLE_NAME
)

p = state.kinematics_estimated.position

print("\nUAV POSITION")
print("-" * 40)
print(f"X = {p.x_val:.3f}")
print(f"Y = {p.y_val:.3f}")
print(f"Z = {p.z_val:.3f}")

collision = client.simGetCollisionInfo(
    vehicle_name=VEHICLE_NAME
)

print("\nINITIAL COLLISION STATE")
print("-" * 40)
print(f"Has collided : {collision.has_collided}")
print(f"Object name  : {collision.object_name}")
print(f"Object ID    : {collision.object_id}")

# ------------------------------------------------------------
# Move slowly toward the known obstacle region
# ------------------------------------------------------------

print("\nMoving toward obstacle region...")
print("Velocity: 1 m/s")
print("This is a diagnostic run.")

try:

    client.moveToPositionAsync(
        4.0,
        0.0,
        -2.5,
        1.0,
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(0.5)

    collision = client.simGetCollisionInfo(
        vehicle_name=VEHICLE_NAME
    )

    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )

    p = state.kinematics_estimated.position

    print("\nPOSITION 1")
    print("-" * 40)
    print(f"X = {p.x_val:.3f}")
    print(f"Y = {p.y_val:.3f}")
    print(f"Z = {p.z_val:.3f}")

    print("\nCOLLISION 1")
    print("-" * 40)
    print(f"Has collided : {collision.has_collided}")
    print(f"Object name  : {collision.object_name}")
    print(f"Object ID    : {collision.object_id}")

    # --------------------------------------------------------

    print("\nMoving closer...")
    
    client.moveToPositionAsync(
        5.5,
        0.0,
        -2.5,
        0.7,
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(0.5)

    collision = client.simGetCollisionInfo(
        vehicle_name=VEHICLE_NAME
    )

    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )

    p = state.kinematics_estimated.position

    print("\nPOSITION 2")
    print("-" * 40)
    print(f"X = {p.x_val:.3f}")
    print(f"Y = {p.y_val:.3f}")
    print(f"Z = {p.z_val:.3f}")

    print("\nCOLLISION 2")
    print("-" * 40)
    print(f"Has collided : {collision.has_collided}")
    print(f"Object name  : {collision.object_name}")
    print(f"Object ID    : {collision.object_id}")

    if collision.has_collided:

        print("\n!!! COLLISION OCCURRED !!!")
        print(f"Object       : {collision.object_name}")
        print(f"Impact point :")
        print(
            f"  X = {collision.impact_point.x_val:.3f}"
        )
        print(
            f"  Y = {collision.impact_point.y_val:.3f}"
        )
        print(
            f"  Z = {collision.impact_point.z_val:.3f}"
        )

        print("\nNormal:")
        print(
            f"  X = {collision.normal.x_val:.3f}"
        )
        print(
            f"  Y = {collision.normal.y_val:.3f}"
        )
        print(
            f"  Z = {collision.normal.z_val:.3f}"
        )

    else:

        print("\nNO COLLISION AT X=5.5")

    # --------------------------------------------------------

    print("\nMoving toward obstacle...")
    
    client.moveToPositionAsync(
        6.2,
        0.0,
        -2.5,
        0.5,
        vehicle_name=VEHICLE_NAME
    ).join()

    time.sleep(0.5)

    collision = client.simGetCollisionInfo(
        vehicle_name=VEHICLE_NAME
    )

    state = client.getMultirotorState(
        vehicle_name=VEHICLE_NAME
    )

    p = state.kinematics_estimated.position

    print("\nPOSITION 3")
    print("-" * 40)
    print(f"X = {p.x_val:.3f}")
    print(f"Y = {p.y_val:.3f}")
    print(f"Z = {p.z_val:.3f}")

    print("\nCOLLISION 3")
    print("-" * 40)
    print(f"Has collided : {collision.has_collided}")
    print(f"Object name  : {collision.object_name}")
    print(f"Object ID    : {collision.object_id}")

    if collision.has_collided:

        print("\n!!! COLLISION OCCURRED !!!")
        print(f"Object       : {collision.object_name}")

        print("\nImpact point:")
        print(
            f"X = {collision.impact_point.x_val:.3f}"
        )
        print(
            f"Y = {collision.impact_point.y_val:.3f}"
        )
        print(
            f"Z = {collision.impact_point.z_val:.3f}"
        )

        print("\nCollision normal:")
        print(
            f"X = {collision.normal.x_val:.3f}"
        )
        print(
            f"Y = {collision.normal.y_val:.3f}"
        )
        print(
            f"Z = {collision.normal.z_val:.3f}"
        )

    else:

        print("\nNO COLLISION AT X=6.2")

finally:

    print("\n" + "=" * 65)
    print("                    SHUTDOWN")
    print("=" * 65)

    try:
        client.moveByVelocityAsync(
            0,
            0,
            0,
            1,
            vehicle_name=VEHICLE_NAME
        ).join()
    except:
        pass

    try:
        client.landAsync(
            vehicle_name=VEHICLE_NAME
        ).join()
    except:
        pass

    client.armDisarm(
        False,
        vehicle_name=VEHICLE_NAME
    )

    client.enableApiControl(
        False,
        vehicle_name=VEHICLE_NAME
    )

    print("Diagnostic complete.")