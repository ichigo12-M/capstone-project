import airsim
import numpy as np
import time


print("Connecting to AirSim...")

client = airsim.MultirotorClient()
client.confirmConnection()

print("\n================================")
print("       UAV OBSERVATION")
print("================================")


def get_observation():

    # -----------------------------------------
    # 1. Get LiDAR data
    # -----------------------------------------

    lidar = client.getLidarData(
        lidar_name="Lidar1",
        vehicle_name="Drone1"
    )

    if len(lidar.point_cloud) == 0:
        lidar_distances = [30.0] * 8

    else:

        points = np.array(
            lidar.point_cloud,
            dtype=np.float32
        ).reshape(-1, 3)

        distances = np.linalg.norm(points, axis=1)

        # Horizontal angles
        angles = np.degrees(
            np.arctan2(points[:, 1], points[:, 0])
        )

        angles = (angles + 180) % 360 - 180

        lidar_distances = []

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

        for low, high in sector_ranges:

            mask = (angles >= low) & (angles < high)

            if np.any(mask):
                lidar_distances.append(
                    float(np.min(distances[mask]))
                )
            else:
                lidar_distances.append(30.0)

    # -----------------------------------------
    # 2. Get drone state
    # -----------------------------------------

    state = client.getMultirotorState(
        vehicle_name="Drone1"
    )

    position = state.kinematics_estimated.position
    velocity = state.kinematics_estimated.linear_velocity

    # -----------------------------------------
    # 3. Build observation vector
    # -----------------------------------------

    observation = np.array([
        # LiDAR
        *lidar_distances,

        # Position
        position.x_val,
        position.y_val,
        position.z_val,

        # Velocity
        velocity.x_val,
        velocity.y_val,
        velocity.z_val

    ], dtype=np.float32)

    return observation


# ---------------------------------------------
# Test observation
# ---------------------------------------------

while True:

    obs = get_observation()

    print("\nObservation vector:")
    print(obs)

    print("\nShape:", obs.shape)

    time.sleep(1)