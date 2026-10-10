import time
import math
import numpy as np
import airsim

from rrt_star import RRTStar


# ============================================================
# CONFIGURATION
# ============================================================

START_X = 0.0
START_Y = 0.0
FLIGHT_Z = -2.0

GOAL_X = 15.0
GOAL_Y = 0.0

WAYPOINT_TOLERANCE = 0.7

# RRT* settings
RRT_MAX_ITERATIONS = 3000
RRT_STEP_SIZE = 0.8
RRT_SEARCH_RADIUS = 2.0
RRT_OBSTACLE_RADIUS = 1.0

# LiDAR filtering
MIN_HEIGHT = -1.0
MAX_HEIGHT = 1.5

# Ignore points extremely close to UAV
MIN_OBSTACLE_DISTANCE = 1.0


# ============================================================
# CONNECT
# ============================================================

print("=" * 65)
print("AUTONOMOUS UAV OBSTACLE AVOIDANCE DEMO")
print("LiDAR + RRT* + AirSim")
print("=" * 65)

print("\nConnecting to AirSim...")

client = airsim.MultirotorClient()
client.confirmConnection()

print("\nConnected!")


# ============================================================
# COLLISION CHECK
# ============================================================

def collision_detected():

    state = client.simGetCollisionInfo()

    return state.has_collided, state.object_name


# ============================================================
# GET UAV POSITION
# ============================================================

def get_position():

    state = client.getMultirotorState()

    pos = state.kinematics_estimated.position

    return np.array(
        [
            pos.x_val,
            pos.y_val
        ],
        dtype=np.float32
    )


# ============================================================
# PREPARE UAV
# ============================================================

print("\nPreparing UAV...")

try:
    client.landAsync().join()
except Exception:
    pass

time.sleep(1)

client.armDisarm(False)

client.enableApiControl(True)

client.armDisarm(True)

print("Taking off...")

client.takeoffAsync().join()

print("Moving to safe altitude...")

client.moveToZAsync(
    FLIGHT_Z,
    1.0
).join()

time.sleep(1)

collided, obj = collision_detected()

if collided:
    print("\nWARNING: Collision detected after takeoff!")
    print("Object:", obj)

    client.landAsync().join()
    client.armDisarm(False)
    client.enableApiControl(False)
    raise RuntimeError("UAV is not collision-free.")


print("\nUAV is airborne and collision-free.")


# ============================================================
# MOVE TO START
# ============================================================

print("\nMoving UAV to demonstration start...")

client.moveToPositionAsync(
    START_X,
    START_Y,
    FLIGHT_Z,
    1.0
).join()

time.sleep(1)

start_position = get_position()

print(
    "Actual start position: "
    f"[{start_position[0]:.2f}, {start_position[1]:.2f}]"
)

print(
    "Goal position: "
    f"[{GOAL_X:.2f}, {GOAL_Y:.2f}]"
)


# ============================================================
# READ LIDAR
# ============================================================

print("\n" + "=" * 65)
print("LIDAR OBSTACLE SCAN")
print("=" * 65)

lidar = client.getLidarData(
    lidar_name="Lidar1",
    vehicle_name="Drone1"
)

if len(lidar.point_cloud) < 3:

    print("\nERROR: No LiDAR points received.")

    client.landAsync().join()
    client.armDisarm(False)
    client.enableApiControl(False)

    raise RuntimeError("LiDAR returned no points.")


raw_points = np.array(
    lidar.point_cloud,
    dtype=np.float32
).reshape(-1, 3)

print(
    f"\nRaw LiDAR points: {len(raw_points)}"
)


# ============================================================
# LiDAR POINTS
# AirSim LiDAR coordinates are converted here to the UAV
# relative frame used by our RRT* planner.
# ============================================================

uav_state = client.getMultirotorState()

uav_pos = uav_state.kinematics_estimated.position

uav_x = uav_pos.x_val
uav_y = uav_pos.y_val
uav_z = uav_pos.z_val


relative_points = raw_points.copy()

relative_points[:, 0] -= uav_x
relative_points[:, 1] -= uav_y
relative_points[:, 2] -= uav_z


print(
    "\nUAV position:"
    f"\nX = {uav_x:.3f}"
    f"\nY = {uav_y:.3f}"
    f"\nZ = {uav_z:.3f}"
)


# ============================================================
# FILTER OBSTACLE POINTS
# ============================================================

obstacle_points = []

for point in relative_points:

    x = float(point[0])
    y = float(point[1])
    z = float(point[2])

    horizontal_distance = math.sqrt(
        x * x + y * y
    )

    # Height filter
    if z < MIN_HEIGHT:
        continue

    if z > MAX_HEIGHT:
        continue

    # Ignore points extremely close to UAV
    if horizontal_distance < MIN_OBSTACLE_DISTANCE:
        continue

    obstacle_points.append(
        [x, y]
    )


obstacle_points = np.array(
    obstacle_points,
    dtype=np.float32
)


print(
    f"\nFiltered obstacle points: "
    f"{len(obstacle_points)}"
)


if len(obstacle_points) == 0:

    print("\nWARNING: No obstacle points detected.")

    print(
        "Make sure the cube obstacle is positioned "
        "in front of the UAV."
    )

    client.landAsync().join()
    client.armDisarm(False)
    client.enableApiControl(False)

    raise RuntimeError("No obstacles detected.")


# ============================================================
# OBSTACLE STATISTICS
# ============================================================

distances = np.linalg.norm(
    obstacle_points,
    axis=1
)

closest_index = np.argmin(distances)

closest_point = obstacle_points[
    closest_index
]

print("\nObstacle statistics:")
print(
    f"Minimum distance : "
    f"{distances.min():.3f} m"
)

print(
    f"Median distance  : "
    f"{np.median(distances):.3f} m"
)

print(
    f"Closest point    : "
    f"X={closest_point[0]:.3f}, "
    f"Y={closest_point[1]:.3f}"
)

print(
    f"Obstacle X range : "
    f"{obstacle_points[:, 0].min():.3f} "
    f"to "
    f"{obstacle_points[:, 0].max():.3f}"
)

print(
    f"Obstacle Y range : "
    f"{obstacle_points[:, 1].min():.3f} "
    f"to "
    f"{obstacle_points[:, 1].max():.3f}"
)


# ============================================================
# RRT* PLANNING
# ============================================================

start = np.array(
    [0.0, 0.0],
    dtype=np.float32
)

goal = np.array(
    [GOAL_X, GOAL_Y],
    dtype=np.float32
)


print("\n" + "=" * 65)
print("RUNNING RRT*")
print("=" * 65)

print(
    f"\nStart: {start}"
)

print(
    f"Goal : {goal}"
)

print(
    f"Max iterations : {RRT_MAX_ITERATIONS}"
)

print(
    f"Step size      : {RRT_STEP_SIZE} m"
)

print(
    f"Search radius  : {RRT_SEARCH_RADIUS} m"
)

print(
    f"Obstacle radius: {RRT_OBSTACLE_RADIUS} m"
)


planner = RRTStar(
    start=start,
    goal=goal,
    obstacle_points=obstacle_points,
    x_bounds=(-5.0, 20.0),
    y_bounds=(-10.0, 10.0),
    max_iterations=RRT_MAX_ITERATIONS,
    step_size=RRT_STEP_SIZE,
    search_radius=RRT_SEARCH_RADIUS,
    obstacle_radius=RRT_OBSTACLE_RADIUS
)


print("\nPlanning path...")

path = planner.plan()


# ============================================================
# CHECK PATH
# ============================================================

if path is None or len(path) < 2:

    print("\nRRT* FAILED TO FIND A PATH.")

    client.landAsync().join()
    client.armDisarm(False)
    client.enableApiControl(False)

    raise RuntimeError(
        "RRT* could not find a collision-free path."
    )


path = np.array(
    path,
    dtype=np.float32
)


# Remove duplicate consecutive points

clean_path = [path[0]]

for point in path[1:]:

    if np.linalg.norm(
        point - clean_path[-1]
    ) > 0.05:

        clean_path.append(point)


path = np.array(
    clean_path,
    dtype=np.float32
)


# ============================================================
# PATH INFORMATION
# ============================================================

path_length = 0.0

for i in range(len(path) - 1):

    path_length += np.linalg.norm(
        path[i + 1] - path[i]
    )


print("\n" + "=" * 65)
print("RRT* SUCCESS")
print("=" * 65)

print(
    f"\nWaypoints   : {len(path)}"
)

print(
    f"Path length : {path_length:.3f} m"
)


print("\nGenerated path:")

for i, point in enumerate(path):

    print(
        f"{i:02d}: "
        f"X={point[0]:7.3f}, "
        f"Y={point[1]:7.3f}"
    )


# ============================================================
# FOLLOW PATH
# ============================================================

print("\n" + "=" * 65)
print("FOLLOWING RRT* PATH")
print("=" * 65)

navigation_success = True


for i in range(1, len(path)):

    waypoint = path[i]

    print(
        f"\nWaypoint {i}/{len(path)-1}: "
        f"[{waypoint[0]:.2f}, "
        f"{waypoint[1]:.2f}]"
    )

    # Check collision before movement

    collided, obj = collision_detected()

    if collided:

        print("\nCOLLISION DETECTED!")

        print(
            "Object:",
            obj
        )

        navigation_success = False
        break


    # Move toward waypoint

    client.moveToPositionAsync(
        float(waypoint[0]),
        float(waypoint[1]),
        FLIGHT_Z,
        1.0
    ).join()


    time.sleep(0.2)


    # Check collision after movement

    collided, obj = collision_detected()

    if collided:

        print("\nCOLLISION DETECTED!")

        print(
            "Object:",
            obj
        )

        navigation_success = False
        break


    current = get_position()

    distance_to_waypoint = np.linalg.norm(
        current - waypoint
    )

    print(
        f"Reached waypoint."
        f" Current=[{current[0]:.2f}, "
        f"{current[1]:.2f}]"
    )

    print(
        f"Waypoint distance: "
        f"{distance_to_waypoint:.2f} m"
    )


# ============================================================
# FINAL TARGET CHECK
# ============================================================

current = get_position()

final_distance = np.linalg.norm(
    current - goal
)


print("\n" + "=" * 65)

if navigation_success and final_distance < 1.5:

    print("🎯 TARGET REACHED")

    print(
        f"Final position: "
        f"[{current[0]:.2f}, {current[1]:.2f}]"
    )

    print(
        f"Final distance: "
        f"{final_distance:.2f} m"
    )

    print("✓ NO COLLISION")
    print("✓ RRT* PATH EXECUTED")
    print("✓ OBSTACLE AVOIDANCE DEMONSTRATED")

else:

    print("NAVIGATION DID NOT REACH TARGET")

    print(
        f"Final distance: "
        f"{final_distance:.2f} m"
    )


print("=" * 65)


# ============================================================
# LAND
# ============================================================

print("\nLanding...")

try:
    client.landAsync().join()
except Exception as e:
    print(
        "Landing warning:",
        e
    )


client.armDisarm(False)

client.enableApiControl(False)


print("\n" + "=" * 65)
print("FACULTY DEMONSTRATION COMPLETE")
print("=" * 65)