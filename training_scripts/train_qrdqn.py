#!/usr/bin/env python3
"""
Train a QR-DQN agent (sb3-contrib) on SlimeVolley-v0 (state observations).

QR-DQN (Quantile Regression DQN) is a distributional value-based algorithm: it
learns a distribution over returns instead of a single Q-value, which usually
makes it more stable / sample-efficient than vanilla DQN. Like DQN it needs a
*discrete* action space, so we reuse the shared DiscreteActionWrapper that maps
the env's MultiBinary(3) controls onto a Discrete(6) space.

Standard training pipeline:
  * env = gymnasium.make + DiscreteActionWrapper + Monitor
  * QRDQN("MlpPolicy", ...) with sensible off-policy hyperparameters
  * EvalCallback that periodically evaluates and writes the best checkpoint
  * model.learn(total_timesteps=...)

This file is configured for a SMOKE TEST (TOTAL_TIMESTEPS = 10_000) so it runs
quickly end-to-end. For real training, raise TOTAL_TIMESTEPS (a few million
steps) and N_EVAL_EPISODES (~1000, ideally only for the final benchmark).

Requires sb3-contrib:  pip install slimevolleygym[training]
"""

import os

import gymnasium as gym

import slimevolleygym
from slimevolleygym import DiscreteActionWrapper

from sb3_contrib import QRDQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.logger import configure

# ---- configuration ---------------------------------------------------------
TOTAL_TIMESTEPS = 10_000        # smoke test; use ~3e6+ for real training
SEED = 721
EVAL_FREQ = 5_000               # evaluate every N env steps (n_envs = 1)
N_EVAL_EPISODES = 10            # raise to ~1000 only for a final benchmark
LOGDIR = "zoo/qrdqn"           # best model + evaluation logs are written here


def make_env(seed):
    env = DiscreteActionWrapper(gym.make("SlimeVolley-v0"))
    env = Monitor(env)
    env.reset(seed=seed)
    return env


def train():
    os.makedirs(LOGDIR, exist_ok=True)
    logger = configure(LOGDIR, ["stdout", "csv"])

    env = make_env(SEED)
    eval_env = make_env(SEED + 1)

    # Off-policy QR-DQN hyperparameters (sb3-contrib API mirrors SB3 DQN):
    #   n_quantiles          number of quantiles the critic estimates
    #   buffer_size          replay buffer capacity
    #   learning_starts      steps of random exploration before learning
    #   train_freq / gradient_steps   how often / how much to update
    #   target_update_interval        hard target-network sync period
    #   exploration_*        epsilon-greedy schedule
    model = QRDQN(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        buffer_size=100_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=1_000,
        exploration_fraction=0.2,
        exploration_final_eps=0.02,
        policy_kwargs=dict(n_quantiles=50),
        verbose=1,
        seed=SEED,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=LOGDIR,
        log_path=LOGDIR,
        eval_freq=EVAL_FREQ,
        n_eval_episodes=N_EVAL_EPISODES,
        deterministic=True,
    )

    model.set_logger(logger)
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=eval_callback)
    model.save(os.path.join(LOGDIR, "qrdqn_slimevolley"))

    env.close()
    eval_env.close()
    print(f"Training complete. Artifacts written to {LOGDIR}/.")


if __name__ == "__main__":
    train()
