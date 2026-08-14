#!/usr/bin/env python3
"""
Train a DQN agent (stable-baselines3) on SlimeVolley-v0 (state observations).

DQN is a value-based, off-policy algorithm and therefore needs a *discrete*
action space. The SlimeVolley state env exposes MultiBinary(3) controls
(forward / backward / jump), so we wrap it with a small ActionWrapper that
presents a Discrete(6) space and maps each discrete action back to the
corresponding button triplet via SlimeVolleyEnv.action_table (the same 6-action
set used by the Atari-style variant).

Standard SB3 training pipeline:
  * environment created with gymnasium.make + DiscreteActionWrapper + Monitor
  * DQN("MlpPolicy", ...) with sensible off-policy hyperparameters
  * EvalCallback that periodically evaluates and writes the best checkpoint
  * model.learn(total_timesteps=...)

This file is configured for a SMOKE TEST (TOTAL_TIMESTEPS = 10_000) so it runs
quickly end-to-end. For real training, raise TOTAL_TIMESTEPS (a few million
steps) and N_EVAL_EPISODES (~1000).

Requires stable-baselines3:  pip install slimevolleygym[training]
"""

import os

import gymnasium as gym

import slimevolleygym
from slimevolleygym import SlimeVolleyEnv

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.logger import configure


class DiscreteActionWrapper(gym.ActionWrapper):
    """Expose SlimeVolley's MultiBinary(3) controls as a Discrete(6) action
    space so value-based algorithms (DQN) can train on the state env.

    The 6 actions match SlimeVolleyEnv.action_table:
      0 NOOP, 1 forward, 2 forward+jump, 3 jump, 4 backward+jump, 5 backward.
    """

    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(len(SlimeVolleyEnv.action_table))
        self._table = SlimeVolleyEnv.action_table

    def action(self, action):
        return self._table[int(action)]


# ---- configuration ---------------------------------------------------------
TOTAL_TIMESTEPS = 10_000        # smoke test; use ~3e6+ for real training
SEED = 721
EVAL_FREQ = 5_000               # evaluate every N env steps (n_envs = 1)
N_EVAL_EPISODES = 10            # raise to ~1000 for a trustworthy evaluation
LOGDIR = "zoo/dqn"             # best model + evaluation logs are written here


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

    # Off-policy DQN hyperparameters (SB3 API):
    #   buffer_size          replay buffer capacity
    #   learning_starts      steps of random exploration before learning
    #   train_freq / gradient_steps   how often / how much to update
    #   target_update_interval        hard target-network sync period
    #   exploration_*        epsilon-greedy schedule
    model = DQN(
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
    model.save(os.path.join(LOGDIR, "dqn_slimevolley"))

    env.close()
    eval_env.close()
    print(f"Training complete. Artifacts written to {LOGDIR}/.")


if __name__ == "__main__":
    train()
