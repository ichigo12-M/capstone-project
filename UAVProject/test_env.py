import numpy as np
from uav_env import UAVNavigationEnv


print("\n========================================")
print("Starting UAV Gymnasium Environment Test")
print("========================================\n")


# ---------------------------------------------------------
# Create environment
# ---------------------------------------------------------

env = UAVNavigationEnv()

print("\nEnvironment created successfully!")


# ---------------------------------------------------------
# Reset environment
# ---------------------------------------------------------

observation, info = env.reset()

print("\nRESET COMPLETE")
print("-----------------------------")

print("Observation:")
print(np.round(observation, 3))

print("\nObservation shape:")
print(observation.shape)

print("\nObservation space:")
print(env.observation_space)

print("\nAction space:")
print(env.action_space)


# ---------------------------------------------------------
# Verify observation
# ---------------------------------------------------------

if observation.shape != (17,):

    print("\nERROR: Observation shape is incorrect!")

else:

    print("\nObservation shape is correct!")


# ---------------------------------------------------------
# Run 5 test actions
# ---------------------------------------------------------

print("\n========================================")
print("Running 5 test actions")
print("========================================")

for step in range(5):

    # Small forward movement
    action = np.array(
        [0.3, 0.0, 0.0],
        dtype=np.float32
    )

    print(f"\nStep {step + 1}")
    print("-----------------------------")

    print("Action:")
    print(action)

    observation, reward, terminated, truncated, info = env.step(
        action
    )

    print("Reward:")
    print(round(reward, 3))

    print("Distance to target:")
    print(round(info["distance_to_target"], 3))

    print("Collision:")
    print(info["collision"])

    print("Observation shape:")
    print(observation.shape)

    print("Terminated:")
    print(terminated)

    print("Truncated:")
    print(truncated)

    # Stop if episode ends
    if terminated or truncated:

        print("\nEpisode ended.")

        break


# ---------------------------------------------------------
# Close environment
# ---------------------------------------------------------

print("\n========================================")
print("Closing environment...")
print("========================================")

env.close()

print("\nEnvironment test complete! 🚀")