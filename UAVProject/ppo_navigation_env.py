import airsim
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import time


class PPONavigationEnv(gym.Env):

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
        # ENVIRONMENT PARAMETERS
        # =================================================

        self.lidar_range = 30.0

        self.safe_altitude = -2.0

        self.max_episode_steps = 200

        self.current_step = 0

        # Duration of each high-level maneuver
        self.action_duration = 0.30

        # Maneuver speed
        self.maneuver_speed = 1.5

        # Target success distance
        self.target_threshold = 2.0

        # =================================================
        # 8 HIGH-LEVEL MANEUVERS
        # =================================================

        diagonal = 1.0 / np.sqrt(2.0)

        self.maneuvers = np.array(
            [
                [1.0, 0.0],              # 0 Front
                [diagonal, diagonal],    # 1 Front-Right
                [0.0, 1.0],              # 2 Right
                [-diagonal, diagonal],   # 3 Back-Right
                [-1.0, 0.0],             # 4 Back
                [-diagonal, -diagonal],  # 5 Back-Left
                [0.0, -1.0],             # 6 Left
                [diagonal, -diagonal],   # 7 Front-Left
            ],
            dtype=np.float32
        )

        self.maneuver_names = [
            "Front",
            "Front-Right",
            "Right",
            "Back-Right",
            "Back",
            "Back-Left",
            "Left",
            "Front-Left",
        ]

        # =================================================
        # ACTION SPACE
        # =================================================

        self.action_space = spaces.Discrete(8)

        # =================================================
        # OBSERVATION SPACE
        # =================================================

        # 8 LiDAR
        # 3 position
        # 3 velocity
        # 3 target-relative
        #
        # Total = 17

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(17,),
            dtype=np.float32
        )

        # =================================================
        # TARGET
        # =================================================

        self.target = np.array(
            [20.0, 0.0, -2.0],
            dtype=np.float32
        )

        self.previous_distance = None

        # -------------------------------------------------
        # Airborne state
        # -------------------------------------------------

        self.airborne = False

    # =====================================================
    # TARGET GENERATION
    # =====================================================

    def _generate_target(self):

        target_x = self.np_random.uniform(
            12.0,
            25.0
        )

        target_y = self.np_random.uniform(
            -10.0,
            10.0
        )

        target_z = self.safe_altitude

        self.target = np.array(
            [
                target_x,
                target_y,
                target_z
            ],
            dtype=np.float32
        )

    # =====================================================
    # GET OBSERVATION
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
                (angles + 180.0) % 360.0
            ) - 180.0

        else:

            distance = np.array(
                [],
                dtype=np.float32
            )

            angles = np.array(
                [],
                dtype=np.float32
            )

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

        velocity = (
            state.kinematics_estimated.linear_velocity
        )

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
            target_relative / 30.0,
            -1.0,
            1.0
        )

        # -------------------------------------------------
        # Position normalization
        # -------------------------------------------------

        position_normalized = np.clip(
            position_vector / 30.0,
            -1.0,
            1.0
        )

        # -------------------------------------------------
        # Velocity normalization
        # -------------------------------------------------

        velocity_normalized = np.clip(
            velocity_vector / 5.0,
            -1.0,
            1.0
        )

        # -------------------------------------------------
        # Final 17D observation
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
        self.airborne = False

        print(
            "\nResetting PPO navigation episode..."
        )

        # -------------------------------------------------
        # Reset simulator
        # -------------------------------------------------

        self.client.reset()

        time.sleep(1.0)

        # -------------------------------------------------
        # Enable API control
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

        time.sleep(0.8)

        # -------------------------------------------------
        # Move to safe altitude
        # -------------------------------------------------

        self.client.moveToZAsync(
            self.safe_altitude,
            1.0,
            vehicle_name=self.vehicle_name
        ).join()

        time.sleep(1.0)

        # -------------------------------------------------
        # Mark drone airborne
        # -------------------------------------------------

        self.airborne = True

        # -------------------------------------------------
        # Read collision state AFTER airborne
        #
        # Any stale ground collision before this point
        # is ignored.
        # -------------------------------------------------

        collision = self.client.simGetCollisionInfo(
            vehicle_name=self.vehicle_name
        )

        if collision.has_collided:

            print(
                "Reset collision state:",
                collision.object_name
            )

            print(
                "Ignoring stale reset collision."
            )

        # -------------------------------------------------
        # Generate target
        # -------------------------------------------------

        self._generate_target()

        # -------------------------------------------------
        # Get current position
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

        # -------------------------------------------------
        # Initial distance
        # -------------------------------------------------

        self.previous_distance = np.linalg.norm(
            self.target - position_vector
        )

        # -------------------------------------------------
        # Observation
        # -------------------------------------------------

        observation = self._get_observation()

        info = {
            "distance_to_target":
                float(self.previous_distance),

            "target_x":
                float(self.target[0]),

            "target_y":
                float(self.target[1]),

            "target_z":
                float(self.target[2])
        }

        print(
            "Target:",
            np.round(
                self.target,
                2
            )
        )

        print(
            f"Initial distance: "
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

        action = int(action)

        if action < 0 or action >= 8:

            action = 0

        direction = self.maneuvers[action]

        vx = float(
            direction[0] *
            self.maneuver_speed
        )

        vy = float(
            direction[1] *
            self.maneuver_speed
        )

        # Horizontal navigation only.
        vz = 0.0

        # -------------------------------------------------
        # Execute maneuver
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

        time.sleep(
            self.action_duration
        )

        # -------------------------------------------------
        # Observation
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
        # Distance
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

        # Only evaluate collision while airborne.

        if self.airborne and collision.has_collided:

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

        if distance_to_target <= self.target_threshold:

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
                bool(
                    self.airborne
                    and collision.has_collided
                ),

            "action":
                int(action),

            "maneuver":
                self.maneuver_names[action]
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
            "\nClosing PPO navigation environment..."
        )

        try:

            self.client.hoverAsync(
                vehicle_name=self.vehicle_name
            ).join()

            time.sleep(0.5)

            self.client.landAsync(
                vehicle_name=self.vehicle_name
            ).join()

            time.sleep(1.0)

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
            "PPO navigation environment closed."
        )