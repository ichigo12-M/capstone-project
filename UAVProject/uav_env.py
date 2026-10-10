import airsim
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import time


class UAVNavigationEnv(gym.Env):

    def __init__(self):

        super().__init__()

        # =================================================
        # AIRSIM
        # =================================================

        self.client = airsim.MultirotorClient()
        self.client.confirmConnection()

        self.vehicle_name = "Drone1"
        self.lidar_name = "Lidar1"

        # =================================================
        # ENVIRONMENT
        # =================================================

        self.lidar_range = 30.0

        self.target = np.array(
            [20.0, 0.0, -5.0],
            dtype=np.float32
        )

        self.max_episode_steps = 300
        self.current_step = 0

        # Maximum commanded velocity
        self.max_speed = 1.5

        # Short action interval
        self.action_duration = 0.20

        # Safe altitude
        self.safe_altitude = -2.0

        self.previous_distance = None

        # =================================================
        # ACTION SPACE
        # =================================================

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32
        )

        # =================================================
        # OBSERVATION SPACE
        # =================================================

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(17,),
            dtype=np.float32
        )

    # =====================================================
    # OBSERVATION
    # =====================================================

    def _get_observation(self):

        # -------------------------------------------------
        # LiDAR
        # -------------------------------------------------

        lidar = self.client.getLidarData(
            lidar_name=self.lidar_name,
            vehicle_name=self.vehicle_name
        )

        if len(lidar.point_cloud) >= 3:

            points = np.array(
                lidar.point_cloud,
                dtype=np.float32
            ).reshape(-1, 3)

            x = points[:, 0]
            y = points[:, 1]

            distance = np.sqrt(
                x ** 2 + y ** 2
            )

            angles = np.degrees(
                np.arctan2(y, x)
            )

            angles = (
                (angles + 180) % 360
            ) - 180

        else:

            distance = np.array([])
            angles = np.array([])

        # -------------------------------------------------
        # 8 LiDAR sectors
        # -------------------------------------------------

        sectors = [
            (-22.5, 22.5),
            (22.5, 67.5),
            (67.5, 112.5),
            (112.5, 157.5),
            (157.5, 180.0),
            (-180.0, -157.5),
            (-157.5, -112.5),
            (-112.5, -67.5),
        ]

        lidar_values = []

        for start_angle, end_angle in sectors:

            if len(distance) == 0:

                p10 = self.lidar_range

            else:

                mask = (
                    (angles >= start_angle)
                    & (angles < end_angle)
                )

                sector_distances = distance[mask]

                if len(sector_distances) == 0:

                    p10 = self.lidar_range

                else:

                    p10 = np.percentile(
                        sector_distances,
                        10
                    )

            p10 = np.clip(
                p10,
                0.0,
                self.lidar_range
            )

            lidar_values.append(
                p10 / self.lidar_range
            )

        # -------------------------------------------------
        # Vehicle state
        # -------------------------------------------------

        state = self.client.getMultirotorState(
            vehicle_name=self.vehicle_name
        )

        position = state.kinematics_estimated.position

        position_vector = np.array(
            [
                position.x_val,
                position.y_val,
                position.z_val
            ],
            dtype=np.float32
        )

        velocity = state.kinematics_estimated.linear_velocity

        velocity_vector = np.array(
            [
                velocity.x_val,
                velocity.y_val,
                velocity.z_val
            ],
            dtype=np.float32
        )

        # -------------------------------------------------
        # Target-relative position
        # -------------------------------------------------

        target_relative = (
            self.target - position_vector
        )

        target_relative = np.clip(
            target_relative / 50.0,
            -1.0,
            1.0
        )

        # -------------------------------------------------
        # Normalize position
        # -------------------------------------------------

        position_normalized = np.clip(
            position_vector / 50.0,
            -1.0,
            1.0
        )

        # -------------------------------------------------
        # Normalize velocity
        # -------------------------------------------------

        velocity_normalized = np.clip(
            velocity_vector / 10.0,
            -1.0,
            1.0
        )

        # -------------------------------------------------
        # Final observation
        # -------------------------------------------------

        observation = np.concatenate(
            [
                np.array(
                    lidar_values,
                    dtype=np.float32
                ),
                position_normalized,
                velocity_normalized,
                target_relative
            ]
        )

        return observation.astype(
            np.float32
        )

    # =====================================================
    # RESET
    # =====================================================

    def reset(
        self,
        seed=None,
        options=None
    ):

        super().reset(seed=seed)

        self.current_step = 0
        self.previous_distance = None

        print("\nResetting AirSim environment...")

        # -------------------------------------------------
        # Reset simulator
        # -------------------------------------------------

        self.client.reset()

        time.sleep(1)

        # -------------------------------------------------
        # API control
        # -------------------------------------------------

        self.client.enableApiControl(
            True,
            vehicle_name=self.vehicle_name
        )

        self.client.armDisarm(
            True,
            vehicle_name=self.vehicle_name
        )

        time.sleep(0.5)

        # -------------------------------------------------
        # Takeoff
        # -------------------------------------------------

        print("Taking off...")

        self.client.takeoffAsync(
            vehicle_name=self.vehicle_name
        ).join()

        time.sleep(1)

        # -------------------------------------------------
        # Safe altitude
        # -------------------------------------------------

        print("Moving to safe altitude...")

        self.client.moveToZAsync(
            self.safe_altitude,
            1.0,
            vehicle_name=self.vehicle_name
        ).join()

        time.sleep(1)

        # -------------------------------------------------
        # Initial collision information
        # -------------------------------------------------

        collision = self.client.simGetCollisionInfo(
            vehicle_name=self.vehicle_name
        )

        if collision.has_collided:

            print(
                "WARNING: Active collision detected "
                "after takeoff!"
            )

        else:

            print(
                "Collision state clear. "
                "Ready for navigation."
            )

        # -------------------------------------------------
        # Initial observation
        # -------------------------------------------------

        observation = self._get_observation()

        # -------------------------------------------------
        # Initial distance
        # -------------------------------------------------

        state = self.client.getMultirotorState(
            vehicle_name=self.vehicle_name
        )

        position = state.kinematics_estimated.position

        position_vector = np.array(
            [
                position.x_val,
                position.y_val,
                position.z_val
            ],
            dtype=np.float32
        )

        self.previous_distance = np.linalg.norm(
            self.target - position_vector
        )

        info = {
            "distance_to_target":
                float(self.previous_distance),
            "collision":
                False
        }

        print(
            "Initial position:",
            np.round(
                position_vector,
                3
            )
        )

        print(
            f"Distance to target: "
            f"{self.previous_distance:.3f} m"
        )

        return observation, info

    # =====================================================
    # STEP
    # =====================================================

    def step(self, action):

        self.current_step += 1

        # -------------------------------------------------
        # Validate action
        # -------------------------------------------------

        action = np.asarray(
            action,
            dtype=np.float32
        )

        action = np.clip(
            action,
            -1.0,
            1.0
        )

        # -------------------------------------------------
        # Convert action to velocity
        # -------------------------------------------------

        vx = float(
            action[0] * self.max_speed
        )

        vy = float(
            action[1] * self.max_speed
        )

        vz = float(
            action[2] * self.max_speed
        )

        # -------------------------------------------------
        # Current altitude
        # -------------------------------------------------

        state = self.client.getMultirotorState(
            vehicle_name=self.vehicle_name
        )

        current_z = (
            state.kinematics_estimated
            .position.z_val
        )

        # Prevent descending below safe altitude
        if current_z >= self.safe_altitude:

            if vz > 0:

                vz = 0.0

        # -------------------------------------------------
        # Send velocity command
        #
        # IMPORTANT:
        # Do NOT call .join() here.
        #
        # PPO needs many environment steps and blocking
        # on every velocity command can stall the RPC loop.
        # -------------------------------------------------

        self.client.moveByVelocityAsync(
            vx,
            vy,
            vz,
            self.action_duration,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(
                is_rate=False,
                yaw_or_rate=0
            ),
            vehicle_name=self.vehicle_name
        )

        # Give AirSim a short amount of time to execute
        time.sleep(
            self.action_duration
        )

        # -------------------------------------------------
        # Observation after action
        # -------------------------------------------------

        observation = self._get_observation()

        # -------------------------------------------------
        # Current position
        # -------------------------------------------------

        state = self.client.getMultirotorState(
            vehicle_name=self.vehicle_name
        )

        position = state.kinematics_estimated.position

        current_position = np.array(
            [
                position.x_val,
                position.y_val,
                position.z_val
            ],
            dtype=np.float32
        )

        # -------------------------------------------------
        # Distance to target
        # -------------------------------------------------

        distance_to_target = np.linalg.norm(
            self.target - current_position
        )

        # -------------------------------------------------
        # Reward
        # -------------------------------------------------

        reward = -0.05

        if self.previous_distance is not None:

            progress = (
                self.previous_distance
                - distance_to_target
            )

            reward += (
                progress * 5.0
            )

        self.previous_distance = (
            distance_to_target
        )

        # -------------------------------------------------
        # Collision
        # -------------------------------------------------

        collision = self.client.simGetCollisionInfo(
            vehicle_name=self.vehicle_name
        )

        terminated = False

        if collision.has_collided:

            reward -= 100.0

            terminated = True

            print(
                "\nCOLLISION DETECTED!"
            )

            print(
                "Object:",
                collision.object_name
            )

        # -------------------------------------------------
        # Target reached
        # -------------------------------------------------

        if distance_to_target < 2.0:

            reward += 100.0

            terminated = True

            print(
                "\nTARGET REACHED!"
            )

        # -------------------------------------------------
        # Episode timeout
        # -------------------------------------------------

        truncated = (
            self.current_step
            >= self.max_episode_steps
        )

        # -------------------------------------------------
        # Info
        # -------------------------------------------------

        info = {
            "distance_to_target":
                float(distance_to_target),
            "collision":
                bool(collision.has_collided)
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )

    # =====================================================
    # CLOSE
    # =====================================================

    def close(self):

        print(
            "\nClosing UAV environment..."
        )

        try:

            self.client.hoverAsync(
                vehicle_name=self.vehicle_name
            ).join()

            time.sleep(0.5)

            self.client.landAsync(
                vehicle_name=self.vehicle_name
            ).join()

            time.sleep(1)

            self.client.armDisarm(
                False,
                vehicle_name=self.vehicle_name
            )

            self.client.enableApiControl(
                False,
                vehicle_name=self.vehicle_name
            )

        except Exception as e:

            print(
                f"Close warning: {e}"
            )

        print(
            "Environment closed."
        )