import numpy as np
import gymnasium as gym
from gymnasium import spaces


class PPOTrainingEnv(gym.Env):
    """
    Fast 2D training environment for the UAV PPO high-level controller.

    Observation (17 values):
        8 LiDAR sector distances
        3 UAV position values
        3 UAV velocity values
        3 target-relative position values

    Actions (8):
        0 = Front
        1 = Front-Right
        2 = Right
        3 = Back-Right
        4 = Back
        5 = Back-Left
        6 = Left
        7 = Front-Left
    """

    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()

        # World
        self.world_min = -20.0
        self.world_max = 20.0

        # UAV
        self.position = np.zeros(2, dtype=np.float32)
        self.velocity = np.zeros(2, dtype=np.float32)

        # Target
        self.target = np.zeros(2, dtype=np.float32)

        # Obstacles:
        # [x, y, radius]
        self.obstacles = []

        # Episode configuration
        self.max_episode_steps = 150
        self.current_step = 0

        # Maximum simulated movement per PPO decision
        self.move_distance = 1.0

        # LiDAR range
        self.lidar_range = 10.0

        # Collision radius
        self.uav_radius = 0.45

        # Observation:
        # 8 lidar + 3 position + 3 velocity + 3 target relative
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(17,),
            dtype=np.float32
        )

        # 8 discrete high-level maneuvers
        self.action_space = spaces.Discrete(8)

    # ---------------------------------------------------------
    # RESET
    # ---------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0

        # Start UAV at origin
        self.position = np.array(
            [0.0, 0.0],
            dtype=np.float32
        )

        self.velocity = np.zeros(2, dtype=np.float32)

        # Random target
        while True:
            target = self.np_random.uniform(
                low=-15.0,
                high=15.0,
                size=2
            )

            if np.linalg.norm(target) > 8.0:
                break

        self.target = target.astype(np.float32)

        # Generate obstacles
        self.obstacles = []

        num_obstacles = self.np_random.integers(
            low=3,
            high=7
        )

        for _ in range(num_obstacles):

            for _attempt in range(100):

                obstacle = self.np_random.uniform(
                    low=-14.0,
                    high=14.0,
                    size=2
                )

                radius = float(
                    self.np_random.uniform(
                        0.8,
                        1.8
                    )
                )

                # Don't place obstacle too close to UAV
                if np.linalg.norm(obstacle - self.position) < 3.0:
                    continue

                # Don't place obstacle directly on target
                if np.linalg.norm(obstacle - self.target) < 2.5:
                    continue

                # Check overlap with existing obstacles
                valid = True

                for ox, oy, oradius in self.obstacles:
                    if np.linalg.norm(
                        obstacle - np.array([ox, oy])
                    ) < radius + oradius + 1.0:
                        valid = False
                        break

                if valid:
                    self.obstacles.append(
                        [
                            float(obstacle[0]),
                            float(obstacle[1]),
                            radius
                        ]
                    )
                    break

        observation = self._get_observation()

        info = {
            "distance_to_target": self._distance_to_target(),
            "collision": False
        }

        return observation, info

    # ---------------------------------------------------------
    # STEP
    # ---------------------------------------------------------

    def step(self, action):

        self.current_step += 1

        old_distance = self._distance_to_target()

        # Direction mapping
        directions = np.array([
            [1.0, 0.0],       # Front
            [1.0, 1.0],       # Front-Right
            [0.0, 1.0],       # Right
            [-1.0, 1.0],      # Back-Right
            [-1.0, 0.0],      # Back
            [-1.0, -1.0],     # Back-Left
            [0.0, -1.0],      # Left
            [1.0, -1.0],      # Front-Left
        ], dtype=np.float32)

        direction = directions[int(action)]

        # Normalize diagonal movement
        norm = np.linalg.norm(direction)

        if norm > 0:
            direction = direction / norm

        # Move UAV
        self.velocity = direction.copy()

        new_position = (
            self.position +
            direction * self.move_distance
        )

        # Keep UAV inside world
        new_position = np.clip(
            new_position,
            self.world_min,
            self.world_max
        )

        self.position = new_position

        # Check collision
        collision = self._check_collision()

        # New target distance
        new_distance = self._distance_to_target()

        # -------------------------------------------------
        # REWARD
        # -------------------------------------------------

        # Progress toward target
        progress = old_distance - new_distance

        reward = progress * 5.0

        # Small step penalty
        reward -= 0.05

        # Obstacle clearance
        clearance = self._minimum_obstacle_distance()

        if clearance < 3.0:
            reward -= (3.0 - clearance) * 0.5

        # Strong penalty for collision
        if collision:
            reward -= 100.0

        # Target reached
        target_reached = new_distance < 1.5

        if target_reached:
            reward += 100.0

        # Episode termination
        terminated = bool(
            collision or target_reached
        )

        truncated = bool(
            self.current_step >= self.max_episode_steps
        )

        observation = self._get_observation()

        info = {
            "distance_to_target": new_distance,
            "progress": progress,
            "clearance": clearance,
            "collision": collision,
            "target_reached": target_reached
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )

    # ---------------------------------------------------------
    # OBSERVATION
    # ---------------------------------------------------------

    def _get_observation(self):

        lidar = self._simulate_lidar()

        # Normalize LiDAR
        lidar_normalized = lidar / self.lidar_range

        # Position normalized
        position_normalized = (
            self.position / 20.0
        )

        # Velocity normalized
        velocity_normalized = (
            self.velocity / 1.0
        )

        # Target relative position
        target_relative = (
            self.target - self.position
        )

        target_relative_normalized = (
            target_relative / 20.0
        )

        # Z coordinate is fixed because this is a 2D trainer
        position_3d = np.array([
            position_normalized[0],
            position_normalized[1],
            0.0
        ], dtype=np.float32)

        velocity_3d = np.array([
            velocity_normalized[0],
            velocity_normalized[1],
            0.0
        ], dtype=np.float32)

        target_3d = np.array([
            target_relative_normalized[0],
            target_relative_normalized[1],
            0.0
        ], dtype=np.float32)

        observation = np.concatenate([
            lidar_normalized,
            position_3d,
            velocity_3d,
            target_3d
        ])

        return np.clip(
            observation,
            -1.0,
            1.0
        ).astype(np.float32)

    # ---------------------------------------------------------
    # SIMULATED LIDAR
    # ---------------------------------------------------------

    def _simulate_lidar(self):

        # 8 sectors
        distances = np.full(
            8,
            self.lidar_range,
            dtype=np.float32
        )

        # Sector angles
        sector_angles = np.array([
            0.0,
            45.0,
            90.0,
            135.0,
            180.0,
            -135.0,
            -90.0,
            -45.0
        ])

        for obstacle in self.obstacles:

            ox, oy, radius = obstacle

            relative = np.array([
                ox - self.position[0],
                oy - self.position[1]
            ])

            distance = np.linalg.norm(relative)

            if distance < 0.001:
                continue

            # Angle in degrees
            angle = np.degrees(
                np.arctan2(
                    relative[1],
                    relative[0]
                )
            )

            # Find closest sector
            angle_difference = np.abs(
                ((sector_angles - angle + 180) % 360) - 180
            )

            sector = int(
                np.argmin(angle_difference)
            )

            # Only consider obstacle if within sector
            if angle_difference[sector] <= 30.0:

                measured_distance = max(
                    0.1,
                    distance - radius
                )

                if measured_distance < distances[sector]:
                    distances[sector] = measured_distance

        return distances

    # ---------------------------------------------------------
    # COLLISION
    # ---------------------------------------------------------

    def _check_collision(self):

        for ox, oy, radius in self.obstacles:

            distance = np.linalg.norm(
                self.position -
                np.array([ox, oy])
            )

            if distance <= (
                radius +
                self.uav_radius
            ):
                return True

        return False

    # ---------------------------------------------------------
    # OBSTACLE CLEARANCE
    # ---------------------------------------------------------

    def _minimum_obstacle_distance(self):

        if not self.obstacles:
            return self.lidar_range

        minimum = self.lidar_range

        for ox, oy, radius in self.obstacles:

            distance = np.linalg.norm(
                self.position -
                np.array([ox, oy])
            )

            clearance = max(
                0.0,
                distance - radius
            )

            minimum = min(
                minimum,
                clearance
            )

        return minimum

    # ---------------------------------------------------------
    # TARGET DISTANCE
    # ---------------------------------------------------------

    def _distance_to_target(self):

        return float(
            np.linalg.norm(
                self.target -
                self.position
            )
        )