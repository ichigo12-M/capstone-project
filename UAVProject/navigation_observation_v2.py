import airsim
import numpy as np
import time


# =========================================================
# CONFIGURATION
# =========================================================

LIDAR_RANGE = 30.0

TARGET = np.array([
    20.0,   # X target
    0.0,    # Y target
    -5.0    # Z target
], dtype=np.float32)


# =========================================================
# CONNECT TO AIRSIM
# =========================================================

client = airsim.MultirotorClient()
client.confirmConnection()

print("\nConnected to AirSim!")
print("Building navigation observation...\n")

time.sleep(1)


# =========================================================
# GET LIDAR DATA
# =========================================================

lidar = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name="Drone1"
)

if len(lidar.point_cloud) < 3:
    print("No LiDAR points received!")
    exit()

points = np.array(
    lidar.point_cloud,
    dtype=np.float32
).reshape(-1, 3)

print(f"LiDAR points received: {len(points)}")


# =========================================================
# CALCULATE LIDAR DISTANCES
# =========================================================

x = points[:, 0]
y = points[:, 1]

distance = np.sqrt(x ** 2 + y ** 2)

angles = np.degrees(
    np.arctan2(y, x)
)

# Convert angles to [-180, 180]
angles = (angles + 180) % 360 - 180


# =========================================================
# 8 LIDAR SECTORS
# =========================================================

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


# =========================================================
# CALCULATE P10 FOR EACH SECTOR
# =========================================================

lidar_observation = []

print("\nLiDAR P10 distances:")

for name, (start_angle, end_angle) in sectors.items():

    mask = (
        (angles >= start_angle)
        & (angles < end_angle)
    )

    sector_distances = distance[mask]

    if len(sector_distances) == 0:

        # If no points are returned,
        # assume maximum sensor range.
        p10 = LIDAR_RANGE

    else:

        p10 = np.percentile(
            sector_distances,
            10
        )

        # Keep within sensor range
        p10 = np.clip(
            p10,
            0.0,
            LIDAR_RANGE
        )

    lidar_observation.append(p10)

    print(
        f"{name:<15}: "
        f"{p10:.3f} m"
    )


# =========================================================
# NORMALIZE LIDAR
# =========================================================

lidar_observation = np.array(
    lidar_observation,
    dtype=np.float32
)

normalized_lidar = (
    lidar_observation / LIDAR_RANGE
)

normalized_lidar = np.clip(
    normalized_lidar,
    0.0,
    1.0
)


# =========================================================
# GET DRONE POSITION
# =========================================================

state = client.getMultirotorState()

position = state.kinematics_estimated.position

position_vector = np.array([
    position.x_val,
    position.y_val,
    position.z_val
], dtype=np.float32)


# =========================================================
# GET DRONE VELOCITY
# =========================================================

velocity = state.kinematics_estimated.linear_velocity

velocity_vector = np.array([
    velocity.x_val,
    velocity.y_val,
    velocity.z_val
], dtype=np.float32)


# =========================================================
# TARGET RELATIVE POSITION
# =========================================================

target_relative = (
    TARGET - position_vector
)


# =========================================================
# NORMALIZE TARGET RELATIVE POSITION
# =========================================================

# Keep values in a reasonable range for learning.

TARGET_SCALE = 50.0

normalized_target_relative = (
    target_relative / TARGET_SCALE
)

normalized_target_relative = np.clip(
    normalized_target_relative,
    -1.0,
    1.0
)


# =========================================================
# BUILD FINAL 17-DIMENSION OBSERVATION
# =========================================================

observation = np.concatenate([
    normalized_lidar,
    position_vector,
    velocity_vector,
    normalized_target_relative
])


# =========================================================
# PRINT RESULTS
# =========================================================

print("\n" + "=" * 70)

print("RAW LIDAR:")
print(
    np.round(
        lidar_observation,
        3
    )
)

print("\nNORMALIZED LIDAR:")
print(
    np.round(
        normalized_lidar,
        3
    )
)

print("\nDRONE POSITION:")
print(
    np.round(
        position_vector,
        3
    )
)

print("\nDRONE VELOCITY:")
print(
    np.round(
        velocity_vector,
        3
    )
)

print("\nTARGET:")
print(
    TARGET
)

print("\nTARGET RELATIVE POSITION:")
print(
    np.round(
        target_relative,
        3
    )
)

print("\nNORMALIZED TARGET RELATIVE:")
print(
    np.round(
        normalized_target_relative,
        3
    )
)

print("\nFINAL OBSERVATION:")
print(
    np.round(
        observation,
        3
    )
)

print("\nObservation shape:")
print(
    observation.shape
)

print("=" * 70)

print("\nExpected shape: (17,)")
print("Navigation observation test complete!")