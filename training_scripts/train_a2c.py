#!/usr/bin/env python3
"""
Train an A2C agent (stable-baselines3) on SlimeVolley-v0 (state observations).

A2C (Advantage Actor-Critic) is a synchronous on-policy actor-critic method.
Unlike the value-based DQN / QR-DQN scripts it works directly with the env's
native MultiBinary(3) action space, so no action wrapper is needed. It is a
lightweight baseline to compare against PPO on this task.

Standard SB3 training pipeline:
  * env = gymnasium.make + Monitor
  * A2C("MlpPolicy", ...) with SB3 hyperparameters
  * EvalCallback that periodically evaluates and writes the best checkpoint
  * model.learn(total_timesteps=...)

This file is configured for a SMOKE TEST (TOTAL_TIMESTEPS = 10_000) so it runs
quickly end-to-end. For real training, raise TOTAL_TIMESTEPS (a few million
steps) and N_EVAL_EPISODES (~1000, ideally only for the final benchmark).

Requires stable-baselines3:  pip install slimevolleygym[training]
"""

import os

import gymnasium as gym

import slimevolleygym

from stable_baselines3 import A2C
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.logger import configure

# ---- configuration ---------------------------------------------------------
TOTAL_TIMESTEPS = 10_000        # smoke test; use ~3e6+ for real training
SEED = 721
EVAL_FREQ = 5_000               # evaluate every N env steps (n_envs = 1)
N_EVAL_EPISODES = 10            # raise to ~1000 only for a final benchmark
LOGDIR = "zoo/a2c"             # best model + evaluation logs are written here


def make_env(seed):
    env = Monitor(gym.make("SlimeVolley-v0"))
    env.reset(seed=seed)
    return env


def train():
    os.makedirs(LOGDIR, exist_ok=True)
    logger = configure(LOGDIR, ["stdout", "csv"])

    env = make_env(SEED)
    eval_env = make_env(SEED + 1)

    # On-policy A2C hyperparameters (SB3 API):
    #   n_steps              rollout length collected before each update
    #   gamma / gae_lambda   discount factor / GAE lambda
    #   ent_coef / vf_coef   entropy / value-loss coefficients
    model = A2C(
        "MlpPolicy",
        env,
        learning_rate=7e-4,
        n_steps=32,
        gamma=0.99,
        gae_lambda=1.0,
        ent_coef=0.0,
        vf_coef=0.5,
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
    model.save(os.path.join(LOGDIR, "a2c_slimevolley"))

    env.close()
    eval_env.close()
    print(f"Training complete. Artifacts written to {LOGDIR}/.")


if __name__ == "__main__":
    train()
