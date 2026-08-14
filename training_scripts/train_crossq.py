#!/usr/bin/env python3
"""
Milestone A: Discrete-CrossQ vs the built-in baseline AI (SlimeVolley-v0).

Trains a from-scratch Discrete-CrossQ agent (BatchRenorm twin critic, no target
network, cross-batch update, automatic temperature) against the environment's
built-in opponent, using the Discrete(8) action adapter. Goal of milestone A:
positive average reward vs the baseline, with stable (non-NaN) losses and a
converging alpha.

This file defaults to a fast SMOKE configuration so it runs end-to-end quickly.
For a real Milestone-A run use the "medium" budget (see configs/crossq_medium.yaml):
    TOTAL_STEPS = 1_000_000, LEARNING_STARTS = 10_000, BUFFER_SIZE = 500_000,
    and CrossQConfig(bn_warmup=100_000, critic_hidden=(2048, 2048)) if compute allows.

Requires torch + sb3-contrib (installed with slimevolleygym[training]).
"""
import os

import numpy as np
import gymnasium as gym

import slimevolleygym
from slimevolleygym.crossq import SlimeVolleyDiscrete8, CrossQAgent, CrossQConfig, ReplayBuffer

# ---- configuration (SMOKE defaults; see docstring for the medium budget) ----
SEED = 0
TOTAL_STEPS = 5_000
LEARNING_STARTS = 500
BUFFER_SIZE = 50_000
BATCH_SIZE = 256
EVAL_EVERY = 2_500
EVAL_EPISODES = 5
LOGDIR = "zoo/crossq"


def make_env(seed=None):
  env = SlimeVolleyDiscrete8(gym.make("SlimeVolley-v0"))
  if seed is not None:
    env.reset(seed=seed)
  return env


def evaluate(agent, env, n_episodes):
  scores = []
  for ep in range(n_episodes):
    obs, _ = env.reset(seed=10_000 + ep)
    terminated = truncated = False
    total = 0.0
    while not (terminated or truncated):
      action = agent.act(obs, deterministic=True)
      obs, r, terminated, truncated, _ = env.step(action)
      total += r
    scores.append(total)
  return float(np.mean(scores)), float(np.std(scores))


def train():
  os.makedirs(LOGDIR, exist_ok=True)
  np.random.seed(SEED)
  import torch
  torch.manual_seed(SEED)

  env = make_env(SEED)
  eval_env = make_env(SEED + 1)

  cfg = CrossQConfig(obs_dim=12, n_actions=SlimeVolleyDiscrete8.N_ACTIONS,
                     critic_hidden=(1024, 1024))
  agent = CrossQAgent(cfg)
  buffer = ReplayBuffer(BUFFER_SIZE, cfg.obs_dim, device=cfg.device)

  best_score = -np.inf
  metrics = {}
  obs, _ = env.reset(seed=SEED)
  for step in range(1, TOTAL_STEPS + 1):
    if step < LEARNING_STARTS:
      action = env.action_space.sample()
    else:
      action = agent.act(obs, deterministic=False)

    next_obs, reward, terminated, truncated, _ = env.step(action)
    # bootstrap on time-limit truncation, but not on a genuine terminal (life lost)
    buffer.add(obs, action, reward, next_obs, float(terminated))
    obs = next_obs
    if terminated or truncated:
      obs, _ = env.reset()

    if step >= LEARNING_STARTS:
      # merge so actor-only metrics (entropy/actor_loss, updated every
      # policy_delay steps) persist between the steps that log them
      metrics.update(agent.update(buffer.sample(BATCH_SIZE), step))

    if step % 500 == 0 and metrics:
      print(f"step {step:6d}  critic_loss {metrics.get('critic_loss', float('nan')):.4f}  "
            f"alpha {metrics.get('alpha', float('nan')):.3f}  "
            f"entropy {metrics.get('entropy', float('nan')):.3f}  "
            f"q_mean {metrics.get('q_mean', float('nan')):.3f}")

    if step % EVAL_EVERY == 0 and step >= LEARNING_STARTS:
      mean, std = evaluate(agent, eval_env, EVAL_EPISODES)
      print(f"[eval] step {step}: reward {mean:+.3f} ± {std:.3f} vs baseline")
      if mean > best_score:
        best_score = mean
        agent.save(os.path.join(LOGDIR, "crossq.pt"))
        print(f"  saved new best (score {mean:+.3f}) -> {LOGDIR}/crossq.pt")

  # always save a final checkpoint too
  agent.save(os.path.join(LOGDIR, "crossq_final.pt"))
  env.close(); eval_env.close()
  print(f"Training complete. Best eval score {best_score:+.3f}. Models in {LOGDIR}/")


if __name__ == "__main__":
  train()
