import numpy as np
from stable_baselines3 import PPO

from ppo_training_env import PPOTrainingEnv


MODEL_PATH = "models/best_ppo_navigation/best_model.zip"

NUM_EPISODES = 100


print("\n========================================")
print("PPO NAVIGATION EVALUATION")
print("========================================\n")


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

print("Loading trained PPO model...")

model = PPO.load(MODEL_PATH)

print("Model loaded successfully!\n")


# ---------------------------------------------------------
# CREATE ENVIRONMENT
# ---------------------------------------------------------

env = PPOTrainingEnv()


# ---------------------------------------------------------
# STATISTICS
# ---------------------------------------------------------

successes = 0
collisions = 0
timeouts = 0

episode_rewards = []
episode_lengths = []
final_distances = []

clearances = []


# ---------------------------------------------------------
# RUN EPISODES
# ---------------------------------------------------------

for episode in range(1, NUM_EPISODES + 1):

    observation, info = env.reset()

    total_reward = 0.0
    steps = 0

    terminated = False
    truncated = False

    final_info = info

    while not (terminated or truncated):

        action, _state = model.predict(
            observation,
            deterministic=True
        )

        observation, reward, terminated, truncated, info = env.step(
            int(action)
        )

        total_reward += reward
        steps += 1

        final_info = info

    # -----------------------------------------------------
    # RESULT
    # -----------------------------------------------------

    target_reached = final_info.get(
        "target_reached",
        False
    )

    collision = final_info.get(
        "collision",
        False
    )

    final_distance = final_info.get(
        "distance_to_target",
        999.0
    )

    clearance = final_info.get(
        "clearance",
        0.0
    )

    if target_reached:
        successes += 1

    elif collision:
        collisions += 1

    else:
        timeouts += 1

    episode_rewards.append(total_reward)
    episode_lengths.append(steps)
    final_distances.append(final_distance)
    clearances.append(clearance)

    # Print every 10 episodes
    if episode % 10 == 0:

        print(
            f"Episode {episode:3d}/{NUM_EPISODES} | "
            f"Success: {successes:3d} | "
            f"Collision: {collisions:3d} | "
            f"Timeout: {timeouts:3d}"
        )


# ---------------------------------------------------------
# RESULTS
# ---------------------------------------------------------

success_rate = (
    successes / NUM_EPISODES
) * 100.0

collision_rate = (
    collisions / NUM_EPISODES
) * 100.0

timeout_rate = (
    timeouts / NUM_EPISODES
) * 100.0


mean_reward = np.mean(
    episode_rewards
)

mean_length = np.mean(
    episode_lengths
)

mean_final_distance = np.mean(
    final_distances
)

mean_clearance = np.mean(
    clearances
)


print("\n========================================")
print("FINAL PPO EVALUATION")
print("========================================\n")

print(
    f"Total episodes       : {NUM_EPISODES}"
)

print(
    f"Successful episodes  : {successes}"
)

print(
    f"Collision episodes   : {collisions}"
)

print(
    f"Timeout episodes     : {timeouts}"
)

print(
    f"\nSuccess rate         : {success_rate:.2f}%"
)

print(
    f"Collision rate       : {collision_rate:.2f}%"
)

print(
    f"Timeout rate         : {timeout_rate:.2f}%"
)

print(
    f"\nMean reward          : {mean_reward:.2f}"
)

print(
    f"Mean episode length  : {mean_length:.2f}"
)

print(
    f"Mean final distance  : {mean_final_distance:.2f} m"
)

print(
    f"Mean obstacle clear. : {mean_clearance:.2f} m"
)


print("\n========================================")
print("Evaluation complete!")
print("========================================")


env.close()