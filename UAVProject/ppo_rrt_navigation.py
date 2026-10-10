import airsim
import numpy as np
import time

from stable_baselines3 import PPO
from rrt_star import RRTStar


# =========================================================
# CONFIGURATION
# =========================================================

VEHICLE = "Drone1"
LIDAR = "Lidar1"

SAFE_ALTITUDE = -2.0

FINAL_TARGET = np.array(
    [15.0, 0.0],
    dtype=np.float32
)

SUBGOAL_DISTANCE = 5.0

WAYPOINT_SPEED = 1.0

WAYPOINT_THRESHOLD = 0.6


# =========================================================
# PPO MANEUVERS
# =========================================================

diagonal = 1.0 / np.sqrt(2.0)

MANEUVERS = np.array(
    [
        [1.0, 0.0],
        [diagonal, diagonal],
        [0.0, 1.0],
        [-diagonal, diagonal],
        [-1.0, 0.0],
        [-diagonal, -diagonal],
        [0.0, -1.0],
        [diagonal, -diagonal],
    ],
    dtype=np.float32
)

MANEUVER_NAMES = [
    "Front",
    "Front-Right",
    "Right",
    "Back-Right",
    "Back",
    "Back-Left",
    "Left",
    "Front-Left",
]


# =========================================================
# CONNECT
# =========================================================

print("\n========================================")
print("PPO + RRT* HYBRID NAVIGATION")
print("========================================\n")

client = airsim.MultirotorClient()

client.confirmConnection()


# =========================================================
# LOAD PPO
# =========================================================

print("\nLoading PPO model...")

model = PPO.load(
    "models/ppo_navigation_smoke_test",
    device="cpu"
)

print("PPO model loaded.")


# =========================================================
# COLLISION CHECK
# =========================================================

def check_real_collision():

    collision = client.simGetCollisionInfo(
        vehicle_name=VEHICLE
    )

    state = client.getMultirotorState(
        vehicle_name=VEHICLE
    )

    position = (
        state.kinematics_estimated.position
    )

    altitude = position.z_val

    # -----------------------------------------------------
    # AirSim sometimes keeps a stale Ground_* collision
    # object after reset/landing.
    #
    # At safe flight altitude this is NOT treated as
    # an active collision.
    # -----------------------------------------------------

    if collision.has_collided:

        object_name = collision.object_name

        penetration = collision.penetration_depth

        # Ignore stale Ground_* state while airborne.

        if (
            object_name.startswith("Ground_")
            and altitude < -1.0
            and penetration <= 0.001
        ):

            return False, collision

        # Otherwise this is treated as a real collision.

        return True, collision

    return False, collision


# =========================================================
# GET OBSERVATION
# =========================================================

def get_observation():

    lidar = client.getLidarData(
        lidar_name=LIDAR,
        vehicle_name=VEHICLE
    )

    if len(lidar.point_cloud) >= 3:

        raw_points = np.array(
            lidar.point_cloud,
            dtype=np.float32
        ).reshape(-1, 3)

        x = raw_points[:, 0]
        y = raw_points[:, 1]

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

        raw_points = np.empty(
            (0, 3),
            dtype=np.float32
        )

        distance = np.array(
            [],
            dtype=np.float32
        )

        angles = np.array(
            [],
            dtype=np.float32
        )

    # -----------------------------------------------------
    # Eight LiDAR sectors
    # -----------------------------------------------------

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

    for start, end in sectors:

        if len(distance) == 0:

            p10 = 30.0

        else:

            mask = (
                (angles >= start)
                &
                (angles < end)
            )

            sector = distance[mask]

            sector = sector[
                sector > 1.5
            ]

            if len(sector) == 0:

                p10 = 30.0

            else:

                p10 = np.percentile(
                    sector,
                    10
                )

        p10 = np.clip(
            p10,
            0.0,
            30.0
        )

        lidar_values.append(
            p10 / 30.0
        )

    # -----------------------------------------------------
    # Vehicle state
    # -----------------------------------------------------

    state = client.getMultirotorState(
        vehicle_name=VEHICLE
    )

    position = (
        state.kinematics_estimated.position
    )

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

    # -----------------------------------------------------
    # Target relative position
    # -----------------------------------------------------

    target_3d = np.array(
        [
            FINAL_TARGET[0],
            FINAL_TARGET[1],
            SAFE_ALTITUDE
        ],
        dtype=np.float32
    )

    target_relative = (
        target_3d - position_vector
    )

    target_relative = np.clip(
        target_relative / 30.0,
        -1.0,
        1.0
    )

    position_normalized = np.clip(
        position_vector / 30.0,
        -1.0,
        1.0
    )

    velocity_normalized = np.clip(
        velocity_vector / 5.0,
        -1.0,
        1.0
    )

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

    return (
        observation.astype(np.float32),
        position_vector,
        raw_points
    )


# =========================================================
# GET OBSTACLE POINTS
# =========================================================

def get_obstacle_points(raw_points):

    if len(raw_points) == 0:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    points = raw_points.copy()

    x = points[:, 0]
    y = points[:, 1]

    distance = np.sqrt(
        x ** 2 + y ** 2
    )

    # Remove UAV/self returns.

    points = points[
        distance > 1.5
    ]

    if len(points) == 0:

        return np.empty(
            (0, 2),
            dtype=np.float32
        )

    # -----------------------------------------------------
    # Current controlled cube experiment.
    #
    # LiDAR measurements established that the cube appears
    # approximately in this region.
    # -----------------------------------------------------

    cube_mask = (
        (points[:, 0] > 4.5)
        &
        (points[:, 0] < 7.5)
        &
        (points[:, 1] > -3.0)
        &
        (points[:, 1] < 2.5)
    )

    obstacle_points = points[
        cube_mask
    ][:, :2]

    return obstacle_points


# =========================================================
# MOVE TO WAYPOINT
# =========================================================

def move_to_waypoint(waypoint):

    while True:

        state = client.getMultirotorState(
            vehicle_name=VEHICLE
        )

        position = (
            state.kinematics_estimated.position
        )

        current = np.array(
            [
                position.x_val,
                position.y_val
            ],
            dtype=np.float32
        )

        difference = (
            waypoint - current
        )

        distance = np.linalg.norm(
            difference
        )

        if distance <= WAYPOINT_THRESHOLD:

            print(
                f"Reached waypoint "
                f"[{waypoint[0]:.2f}, "
                f"{waypoint[1]:.2f}]"
            )

            return True

        direction = (
            difference / distance
        )

        vx = float(
            direction[0] *
            WAYPOINT_SPEED
        )

        vy = float(
            direction[1] *
            WAYPOINT_SPEED
        )

        client.moveByVelocityAsync(
            vx,
            vy,
            0.0,
            0.25,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=airsim.YawMode(
                is_rate=False,
                yaw_or_rate=0
            ),
            vehicle_name=VEHICLE
        )

        time.sleep(0.25)

        # -------------------------------------------------
        # Check actual collision
        # -------------------------------------------------

        real_collision, collision = (
            check_real_collision()
        )

        if real_collision:

            print(
                "\n========================================"
            )

            print(
                "REAL COLLISION DETECTED!"
            )

            print(
                "Object:",
                collision.object_name
            )

            print(
                "Penetration:",
                collision.penetration_depth
            )

            print(
                "Stopping navigation."
            )

            return False


# =========================================================
# RESET
# =========================================================

print("\nResetting AirSim...")

client.reset()

time.sleep(1.0)


# =========================================================
# ARM
# =========================================================

client.enableApiControl(
    True,
    vehicle_name=VEHICLE
)

client.armDisarm(
    True,
    vehicle_name=VEHICLE
)

time.sleep(1.0)


# =========================================================
# TAKEOFF
# =========================================================

print("Taking off...")

client.takeoffAsync(
    vehicle_name=VEHICLE
).join()


time.sleep(1.0)


# =========================================================
# SAFE ALTITUDE
# =========================================================

print(
    "Moving to safe altitude..."
)

client.moveToZAsync(
    SAFE_ALTITUDE,
    1.0,
    vehicle_name=VEHICLE
).join()


# Give the vehicle time to stabilize.

time.sleep(2.0)


# =========================================================
# INITIAL COLLISION CHECK
# =========================================================

real_collision, collision = (
    check_real_collision()
)

if real_collision:

    print(
        "\nUnexpected collision before navigation."
    )

    print(
        "Object:",
        collision.object_name
    )

    print(
        "Penetration:",
        collision.penetration_depth
    )

    client.landAsync(
        vehicle_name=VEHICLE
    ).join()

    client.armDisarm(
        False,
        vehicle_name=VEHICLE
    )

    client.enableApiControl(
        False,
        vehicle_name=VEHICLE
    )

    raise SystemExit


print(
    "\nDrone is airborne and collision-free."
)


# =========================================================
# HYBRID NAVIGATION
# =========================================================

print("\n========================================")
print("STARTING PPO + RRT* NAVIGATION")
print("========================================\n")


for decision_number in range(8):

    # -----------------------------------------------------
    # Get current observation
    # -----------------------------------------------------

    (
        observation,
        position_3d,
        raw_points
    ) = get_observation()

    current_xy = np.array(
        [
            position_3d[0],
            position_3d[1]
        ],
        dtype=np.float32
    )

    final_distance = np.linalg.norm(
        FINAL_TARGET -
        current_xy
    )

    print(
        f"\n========== DECISION "
        f"{decision_number + 1} =========="
    )

    print(
        f"Current position: "
        f"[{current_xy[0]:.2f}, "
        f"{current_xy[1]:.2f}]"
    )

    print(
        f"Distance to target: "
        f"{final_distance:.2f} m"
    )

    # -----------------------------------------------------
    # PPO
    # -----------------------------------------------------

    action, _ = model.predict(
        observation,
        deterministic=True
    )

    action = int(action)

    maneuver = MANEUVER_NAMES[action]

    direction = MANEUVERS[action]

    print(
        f"\nPPO decision: "
        f"{action} = {maneuver}"
    )

    # -----------------------------------------------------
    # Local subgoal
    # -----------------------------------------------------

    subgoal = (
        current_xy
        +
        direction *
        SUBGOAL_DISTANCE
    )

    target_vector = (
        FINAL_TARGET -
        current_xy
    )

    target_distance = np.linalg.norm(
        target_vector
    )

    if target_distance <= SUBGOAL_DISTANCE:

        subgoal = FINAL_TARGET.copy()

    print(
        f"Local subgoal: "
        f"[{subgoal[0]:.2f}, "
        f"{subgoal[1]:.2f}]"
    )

    # -----------------------------------------------------
    # LiDAR obstacle extraction
    # -----------------------------------------------------

    obstacle_points = get_obstacle_points(
        raw_points
    )

    print(
        f"Raw LiDAR points: "
        f"{len(raw_points)}"
    )

    print(
        f"Obstacle points supplied "
        f"to RRT*: {len(obstacle_points)}"
    )

    if len(obstacle_points) > 0:

        print(
            "Obstacle X range: "
            f"{np.min(obstacle_points[:, 0]):.2f}"
            f" to "
            f"{np.max(obstacle_points[:, 0]):.2f}"
        )

        print(
            "Obstacle Y range: "
            f"{np.min(obstacle_points[:, 1]):.2f}"
            f" to "
            f"{np.max(obstacle_points[:, 1]):.2f}"
        )

    # -----------------------------------------------------
    # RRT*
    # -----------------------------------------------------

    planner = RRTStar(
        start=current_xy,
        goal=subgoal,
        obstacle_points=obstacle_points,

        x_bounds=(
            current_xy[0] - 5.0,
            current_xy[0] + 12.0
        ),

        y_bounds=(
            current_xy[1] - 8.0,
            current_xy[1] + 8.0
        ),

        max_iterations=1500,

        step_size=0.8,

        search_radius=2.0,

        obstacle_radius=1.2
    )

    print(
        "\nRunning RRT*..."
    )

    path = planner.plan()

    if path is None:

        print(
            "\nRRT* could not find a path."
        )

        break

    print(
        f"RRT* generated "
        f"{len(path)} waypoints."
    )

    # -----------------------------------------------------
    # Print path
    # -----------------------------------------------------

    print(
        "\nRRT* PATH:"
    )

    for i, point in enumerate(path):

        print(
            f"  {i:02d}: "
            f"X={point[0]:7.3f} "
            f"Y={point[1]:7.3f}"
        )

    # -----------------------------------------------------
    # Follow path
    # -----------------------------------------------------

    print(
        "\nFollowing RRT* path..."
    )

    success = True

    for waypoint in path[1:]:

        success = move_to_waypoint(
            waypoint
        )

        if not success:

            break

    if not success:

        break

    # -----------------------------------------------------
    # Check final target
    # -----------------------------------------------------

    state = client.getMultirotorState(
        vehicle_name=VEHICLE
    )

    position = (
        state.kinematics_estimated.position
    )

    current_xy = np.array(
        [
            position.x_val,
            position.y_val
        ],
        dtype=np.float32
    )

    distance_to_target = np.linalg.norm(
        FINAL_TARGET -
        current_xy
    )

    print(
        f"\nDistance to final target: "
        f"{distance_to_target:.2f} m"
    )

    if distance_to_target < 1.0:

        print(
            "\n========================================"
        )

        print(
            "TARGET REACHED!"
        )

        print(
            "========================================"
        )

        break


# =========================================================
# LAND
# =========================================================

print(
    "\nNavigation finished."
)

print(
    "Landing..."
)


client.landAsync(
    vehicle_name=VEHICLE
).join()


time.sleep(1.0)


client.armDisarm(
    False,
    vehicle_name=VEHICLE
)


client.enableApiControl(
    False,
    vehicle_name=VEHICLE
)


print(
    "\n========================================"
)

print(
    "PPO + RRT* DEMONSTRATION COMPLETE"
)

print(
    "========================================"
)