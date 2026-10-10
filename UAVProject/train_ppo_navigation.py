import os
import time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from ppo_training_env import PPOTrainingEnv


print("\n========================================")
print("PPO UAV NAVIGATION TRAINING")
print("========================================\n")


# ---------------------------------------------------------
# TRAINING ENVIRONMENT
# ---------------------------------------------------------

train_env = Monitor(PPOTrainingEnv())


# ---------------------------------------------------------
# EVALUATION ENVIRONMENT
# ---------------------------------------------------------

eval_env = Monitor(PPOTrainingEnv())


# ---------------------------------------------------------
# EVALUATION CALLBACK
# ---------------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

eval_callback = EvalCallback(
    eval_env,
    best_model_save_path="./models/best_ppo_navigation",
    log_path="./logs/",
    eval_freq=5000,
    n_eval_episodes=20,
    deterministic=True,
    verbose=1
)


# ---------------------------------------------------------
# CREATE PPO
# ---------------------------------------------------------

print("Creating PPO model...\n")

model = PPO(
    policy="MlpPolicy",
    env=train_env,

    learning_rate=3e-4,

    n_steps=2048,
    batch_size=64,
    n_epochs=10,

    gamma=0.99,
    gae_lambda=0.95,

    clip_range=0.2,

    ent_coef=0.01,

    verbose=1,

    device="cpu",

    tensorboard_log="./logs/"
)


print("PPO model created successfully!")
print("\nStarting training...\n")


# ---------------------------------------------------------
# TRAIN
# ---------------------------------------------------------

start_time = time.time()

model.learn(
    total_timesteps=100_000,
    callback=eval_callback,
    progress_bar=True
)

elapsed = time.time() - start_time


# ---------------------------------------------------------
# SAVE FINAL MODEL
# ---------------------------------------------------------

model.save(
    "models/ppo_navigation_trained"
)


print("\n========================================")
print("TRAINING COMPLETE")
print("========================================")

print(f"\nTraining time: {elapsed / 60:.2f} minutes")

print("\nFinal model saved to:")

print(
    "models/ppo_navigation_trained.zip"
)

print("\nBest evaluation model saved in:")

print(
    "models/best_ppo_navigation/"
)


# ---------------------------------------------------------
# CLOSE
# ---------------------------------------------------------

train_env.close()
eval_env.close()

print("\nDone! 🚀")