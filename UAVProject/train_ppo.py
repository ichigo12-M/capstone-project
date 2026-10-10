import os

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from uav_env import UAVNavigationEnv


print("\n========================================")
print("PPO + AirSim Smoke Test")
print("========================================\n")


# =========================================================
# CREATE ENVIRONMENT
# =========================================================

env = UAVNavigationEnv()

print("\nEnvironment created.")


# =========================================================
# CHECK GYMNASIUM ENVIRONMENT
# =========================================================

print("\nRunning Stable-Baselines3 environment check...")

check_env(
    env,
    warn=True
)

print("\nEnvironment check PASSED!")


# =========================================================
# CREATE PPO MODEL
# =========================================================

print("\nCreating PPO model...")

model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    n_steps=128,
    batch_size=64,
    n_epochs=5,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    verbose=1,
    device="auto"
)

print("\nPPO model created successfully!")


# =========================================================
# SHORT SMOKE TEST
# =========================================================

print("\n========================================")
print("Starting short PPO smoke test")
print("========================================\n")

model.learn(
    total_timesteps=256
)

print("\n========================================")
print("PPO smoke test completed!")
print("========================================")


# =========================================================
# SAVE TEST MODEL
# =========================================================

os.makedirs(
    "models",
    exist_ok=True
)

model.save(
    "models/ppo_smoke_test"
)

print("\nModel saved to:")

print(
    "models/ppo_smoke_test"
)


# =========================================================
# CLOSE
# =========================================================

env.close()

print("\nDone! 🚀")