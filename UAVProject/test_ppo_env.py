import numpy as np

from ppo_navigation_env import PPONavigationEnv


print("\n========================================")
print("PPO Navigation Environment Test")
print("========================================\n")


env = PPONavigationEnv()

print("\nEnvironment created.")

print("Action space:")
print(env.action_space)

print("\nObservation space:")
print(env.observation_space)


# ---------------------------------------------------------
# Reset
# ---------------------------------------------------------

observation, info = env.reset()

print("\nRESET COMPLETE")
print("-----------------------------")

print("Observation:")
print(np.round(observation, 3))

print("\nObservation shape:")
print(observation.shape)

print("\nTarget:")
print(env.target)


# ---------------------------------------------------------
# Test all 8 high-level actions
# ---------------------------------------------------------

print("\n========================================")
print("Testing 8 PPO maneuver actions")
print("========================================")


for action in range(8):

    print(
        f"\nAction {action}: "
        f"{env.maneuver_names[action]}"
    )

    observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    print(
        "Reward:",
        round(reward, 3)
    )

    print(
        "Distance:",
        round(
            info["distance_to_target"],
            3
        )
    )

    print(
        "Collision:",
        info["collision"]
    )

    print(
        "Observation shape:",
        observation.shape
    )

    print(
        "Terminated:",
        terminated
    )

    if terminated or truncated:

        print(
            "\nEpisode ended early."
        )

        break


# ---------------------------------------------------------
# Close
# ---------------------------------------------------------

env.close()

print("\n========================================")
print("PPO environment test complete!")
print("========================================")