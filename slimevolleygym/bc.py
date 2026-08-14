"""
Behavior Cloning (imitation) policy for SlimeVolley.

A small PyTorch MLP that imitates a demonstrator (e.g. the built-in
BaselinePolicy) by supervised learning on (observation, action) pairs. The
env's action is MultiBinary(3) — three independent buttons (forward, backward,
jump) — so this is multi-label binary classification: the network outputs 3
logits trained with binary cross-entropy, and at inference a button is pressed
when its logit is > 0 (equivalently sigmoid > 0.5).

torch is only imported here (not in the package __init__), so the core
environment stays dependency-light; this module is loaded lazily by the BC
training script and by eval_agents.
"""
import os

import numpy as np
import torch
import torch.nn as nn

OBS_DIM = 12
ACT_DIM = 3
HIDDEN = 64


class BCPolicyNet(nn.Module):
  """MLP mapping a 12-dim state observation to 3 button logits."""

  def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=HIDDEN):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(obs_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, act_dim),
    )

  def forward(self, x):
    return self.net(x)  # raw logits (apply sigmoid for probabilities)


class BCPolicy:
  """Wraps a trained BCPolicyNet so it can be used as an agent policy.

  predict(obs) returns a 3-dim {0,1} action, matching the interface of the
  other policies (BaselinePolicy, PPOPolicy, ...).
  """

  def __init__(self, path):
    assert os.path.exists(path), path + " doesn't exist. Train a BC model first (train_bc.py)."
    self.net = BCPolicyNet()
    state = torch.load(path, map_location="cpu", weights_only=True)
    self.net.load_state_dict(state)
    self.net.eval()

  def predict(self, obs):
    with torch.no_grad():
      x = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
      logits = self.net(x)
    return (logits.numpy() > 0).astype(int)  # threshold logits at 0
