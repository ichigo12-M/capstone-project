import airsim
import time


print("\n========================================")
print("AirSim Obstacle Spawner")
print("========================================\n")


# ---------------------------------------------------------
# Connect to AirSim
# ---------------------------------------------------------

client = airsim.MultirotorClient()

client.confirmConnection()


# ---------------------------------------------------------
# Obstacle parameters
# ---------------------------------------------------------

asset_name = "1M_Cube_Chamfer"

object_name = "TestObstacle"


# ---------------------------------------------------------
# Position
#
# AirSim uses NED coordinates:
#
# +X = forward
# +Y = right
# +Z = down
#
# Drone starts around:
# X = 0
# Y = 0
# Z = -2
#
# Put obstacle 8 meters in front.
# ---------------------------------------------------------

position = airsim.Vector3r(
    8.0,
    0.0,
    -2.0
)


# ---------------------------------------------------------
# No rotation
# ---------------------------------------------------------

orientation = airsim.to_quaternion(
    0,
    0,
    0
)


pose = airsim.Pose(
    position,
    orientation
)


# ---------------------------------------------------------
# Make obstacle large enough to see
# ---------------------------------------------------------

scale = airsim.Vector3r(
    3.0,
    3.0,
    3.0
)


# ---------------------------------------------------------
# Spawn obstacle
# ---------------------------------------------------------

print("Spawning obstacle...")

success = client.simSpawnObject(
    object_name,
    asset_name,
    pose,
    scale,
    physics_enabled=False
)


print("\nSpawn result:")
print(success)


if success:

    print("\nObstacle spawned successfully!")

    print("Asset:", asset_name)

    print("Object:", object_name)

    print("Position:")
    print(
        "X = 8.0 m"
    )

    print(
        "Y = 0.0 m"
    )

    print(
        "Z = -2.0 m"
    )

else:

    print(
        "\nObstacle could not be spawned."
    )


print("\n========================================")
print("Obstacle spawner finished")
print("========================================")