import airsim
import time

print("=" * 65)
print("AIRSIM COLLISION DIAGNOSTIC")
print("=" * 65)

client = airsim.MultirotorClient()

print("\nConnecting to AirSim...")
client.confirmConnection()
print("Connected!")

# ---------------------------------------------------------
# RESET
# ---------------------------------------------------------

print("\nResetting simulation...")
client.reset()
time.sleep(3)

# ---------------------------------------------------------
# UAV STATE
# ---------------------------------------------------------

state = client.getMultirotorState()
collision = client.simGetCollisionInfo()

pos = state.kinematics_estimated.position

print("\nUAV STATE")
print("-" * 45)

print(f"X = {pos.x_val:.3f}")
print(f"Y = {pos.y_val:.3f}")
print(f"Z = {pos.z_val:.3f}")

# ---------------------------------------------------------
# COLLISION INFORMATION
# ---------------------------------------------------------

print("\nCOLLISION INFORMATION")
print("-" * 45)

print(f"Has collided : {collision.has_collided}")
print(f"Object name  : {collision.object_name}")
print(f"Object ID    : {collision.object_id}")
print(f"Time stamp   : {collision.time_stamp}")

print(
    f"Impact point : "
    f"X={collision.impact_point.x_val:.3f}, "
    f"Y={collision.impact_point.y_val:.3f}, "
    f"Z={collision.impact_point.z_val:.3f}"
)

print(
    f"Normal       : "
    f"X={collision.normal.x_val:.3f}, "
    f"Y={collision.normal.y_val:.3f}, "
    f"Z={collision.normal.z_val:.3f}"
)

# ---------------------------------------------------------
# SCENE OBJECTS
# ---------------------------------------------------------

print("\nSCENE OBJECTS")
print("-" * 45)

try:

    objects = client.simListSceneObjects()

    print(f"Total scene objects: {len(objects)}")

    for obj in objects:

        if (
            "Drone" in obj
            or "Cube" in obj
            or "Obstacle" in obj
            or "Ground" in obj
            or "Test" in obj
        ):
            print("  ", obj)

except Exception as e:

    print("Could not list scene objects:")
    print(e)

# ---------------------------------------------------------
# FINAL
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("DIAGNOSTIC COMPLETE")
print("=" * 65)