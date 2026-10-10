import airsim
import numpy as np
import time


client = airsim.MultirotorClient()
client.confirmConnection()

VEHICLE = "Drone1"

# Target position in AirSim world coordinates.
# We will change this later when building the actual navigation environment.
TARGET = np.array([20.0, 0.0, -5.0], dtype=np.float32)


def get_lidar_observation():

    lidar = client.getLidarData(
        lidar_name="Lidar1",
        vehicle_name=VEHICLE
    )

    if len(lidar.point_cloud) == 0:
        return np.ones(8, dtype=np.float32) * 30.0

    points = np.array(
        lidar.point_cloud,
        dtype=np.float32
    ).reshape(-1, 3)

    # Horizontal distance only
    distances = np.sqrt(
        points[:, 0] ** 2 +
        points[:, 1] ** 2
    )

    # Horizontal angle
    angles = np.degrees(
        np.arctan2(points[:, 1], points[:, 0])
    )

    angles = (angles + 180) % 360 - 180

    # 8 sectors
    sector_ranges = [
        (-22.5, 22.5),       # Front
        (-67.5, -22.5),      # Front-right
        (-112.5, -67.5),     # Right
        (-157.5, -112.5),    # Back-right
        (157.5, 180),        # Back
        (-180, -157.5),      # Back
        (112.5, 157.5),      # Back-left
        (67.5, 112.5)        # Left
    ]

    result = []

    for low, high in sector_ranges:

        mask = (
            (angles >= low) &
            (angles < high)
        )

        if np.any(mask):
            value = np.min(distances[mask])
        else:
            value = 30.0

        # Limit maximum sensor distance
        value = min(float(value), 30.0)

        result.append(value)

    return np.array(result, dtype=np.float32)


def get_navigation_observation():

    # -----------------------------------------
    # LiDAR
    # -----------------------------------------

    lidar = get_lidar_observation()

    # -----------------------------------------
    # UAV state
    # -----------------------------------------

    state = client.getMultirotorState(
        vehicle_name=VEHICLE
    )

    position = state.kinematics_estimated.position
    velocity = state.kinematics_estimated.linear_velocity

    position_vector = np.array([
        position.x_val,
        position.y_val,
        position.z_val
    ], dtype=np.float32)

    velocity_vector = np.array([
        velocity.x_val,
        velocity.y_val,
        velocity.z_val
    ], dtype=np.float32)

    # -----------------------------------------
    # Target relative position
    # -----------------------------------------

    target_relative = TARGET - position_vector

    # -----------------------------------------
    # Combine everything
    # -----------------------------------------

    observation = np.concatenate([
        lidar,
        position_vector,
        velocity_vector,
        target_relative
    ])

    return observation


print("\n================================")
print("   NAVIGATION OBSERVATION")
print("================================")

while True:

    observation = get_navigation_observation()

    print("\nObservation:")
    print(observation)

    print("Shape:", observation.shape)

    print("\nLiDAR:")
    print(observation[0:8])

    print("\nPosition:")
    print(observation[8:11])

    print("\nVelocity:")
    print(observation[11:14])

    print("\nTarget relative:")
    print(observation[14:17])

    time.sleep(1)