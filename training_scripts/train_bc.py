#!/usr/bin/env python3
"""
Behavior Cloning: imitate the built-in baseline policy (state observations).

This is the simplest imitation-learning approach and fits the repo's original
motivation ("imitation learning algorithms"). It has two phases:

  1. Collect demonstrations: let the BaselinePolicy play as the right agent and
     record every (observation, action) pair it produces.
  2. Supervised training: fit a small MLP (slimevolleygym.bc.BCPolicyNet) to map
     observation -> the 3 button logits, with binary cross-entropy.

The env action space is MultiBinary(3), so the baseline's action is already a
{0,1}^3 target vector — no wrapper needed. The trained network is saved as a
torch state_dict and can be evaluated with:

    python eval_agents.py --right bc --left baseline

Note: the baseline is a small *recurrent* net, so a memoryless MLP can only
approximate it from the instantaneous observation; BC here is a demonstration of
the imitation pipeline rather than a way to perfectly reproduce the baseline.
For a stronger imitator, feed demonstrations from a better agent, or follow BC
with RL fine-tuning.

Requires torch (installed with slimevolleygym[training]).
"""

import os

import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn

import slimevolleygym
from slimevolleygym import BaselinePolicy
from slimevolleygym.bc import BCPolicyNet

# Settings
SEED = 721
DEMO_EPISODES = 100          # episodes of baseline play to record
EPOCHS = 20
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
LOGDIR = "zoo/bc"


def collect_demonstrations(n_episodes, seed):
  """Run the baseline as the right agent and record (obs, action) pairs."""
  env = gym.make("SlimeVolley-v0")
  demonstrator = BaselinePolicy()
  obs_list, act_list = [], []
  for ep in range(n_episodes):
    obs, _ = env.reset(seed=seed + ep)
    demonstrator.reset()
    terminated = truncated = False
    while not (terminated or truncated):
      action = demonstrator.predict(obs)          # [forward, backward, jump]
      obs_list.append(np.asarray(obs, dtype=np.float32))
      act_list.append(np.asarray(action, dtype=np.float32))
      obs, _, terminated, truncated, _ = env.step(action)
  env.close()
  return np.asarray(obs_list), np.asarray(act_list)


def train():
  os.makedirs(LOGDIR, exist_ok=True)
  torch.manual_seed(SEED)

  print(f"Collecting demonstrations from {DEMO_EPISODES} baseline episodes...")
  obs, act = collect_demonstrations(DEMO_EPISODES, SEED)
  print(f"Collected {len(obs)} (obs, action) pairs.")

  X = torch.as_tensor(obs)
  Y = torch.as_tensor(act)
  dataset = torch.utils.data.TensorDataset(X, Y)
  loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

  net = BCPolicyNet()
  optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
  loss_fn = nn.BCEWithLogitsLoss()

  for epoch in range(1, EPOCHS + 1):
    total = 0.0
    for xb, yb in loader:
      optimizer.zero_grad()
      loss = loss_fn(net(xb), yb)
      loss.backward()
      optimizer.step()
      total += loss.item() * len(xb)
    avg = total / len(dataset)
    # per-button accuracy of the imitator on the demonstration set
    with torch.no_grad():
      pred = (net(X) > 0).float()
      acc = (pred == Y).float().mean().item()
    print(f"epoch {epoch:3d}  bce {avg:.4f}  demo_acc {acc:.3f}")

  out_path = os.path.join(LOGDIR, "bc_policy.pt")
  torch.save(net.state_dict(), out_path)
  print(f"Training complete. BC policy saved to {out_path}")


if __name__ == "__main__":
  train()
