#!/usr/bin/env python3
"""
Minimal GAIL (Generative Adversarial Imitation Learning) from scratch.

The standard `imitation` library pins older gymnasium / stable-baselines3 and
would downgrade this project's modernized baseline, so instead we implement a
small self-contained GAIL on top of SB3's PPO:

  * Generator: an SB3 PPO agent playing SlimeVolley-v0.
  * Discriminator: a PyTorch MLP D(state, action) trained to tell expert
    (baseline) transitions apart from the PPO agent's transitions.
  * The environment reward is REPLACED by an imitation reward derived from the
    discriminator: r(s, a) = -log D(s, a), where D outputs the probability that
    (s, a) came from the *policy*. The agent is rewarded for producing
    transitions the discriminator mistakes for the expert's.

Training alternates (as in Ho & Ermon, 2016): each PPO rollout is collected with
the current discriminator supplying rewards, then the discriminator is updated
on a batch of expert vs policy transitions.

Because the reward wrapper shares a live discriminator object with the training
callback, this runs in a SINGLE process (no SubprocVecEnv). The result is an
ordinary PPO model, so it evaluates with the existing PPO path, e.g.:

    python eval_agents.py --right gail --left baseline

Reference: Ho & Ermon, "Generative Adversarial Imitation Learning", NeurIPS 2016
(https://arxiv.org/abs/1606.03476).

Requires torch + stable-baselines3 (installed with slimevolleygym[training]).
"""

import os
from collections import deque

import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn

import slimevolleygym
from slimevolleygym import BaselinePolicy

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

# Settings
SEED = 721
TOTAL_TIMESTEPS = 10_000     # smoke test; use a few million for real training
DEMO_EPISODES = 50           # baseline episodes recorded as expert demonstrations
N_STEPS = 1024               # PPO rollout length (also disc-update cadence)
DISC_UPDATES = 5             # discriminator gradient steps per PPO rollout
DISC_BATCH = 128
DISC_LR = 1e-3
BUFFER_CAP = 20_000          # cap on stored policy transitions
LOGDIR = "zoo/gail"

OBS_DIM = 12
ACT_DIM = 3


class Discriminator(nn.Module):
  """D(state, action) -> logit; sigmoid(logit) = P(transition came from policy)."""

  def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, hidden=64):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(obs_dim + act_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, 1),
    )

  def forward(self, obs, act):
    return self.net(torch.cat([obs, act], dim=-1))

  def reward(self, obs, act):
    # imitation reward for a single (obs, action): high when D thinks it's expert
    with torch.no_grad():
      o = torch.as_tensor(np.asarray(obs), dtype=torch.float32).unsqueeze(0)
      a = torch.as_tensor(np.asarray(act), dtype=torch.float32).unsqueeze(0)
      d = torch.sigmoid(self.forward(o, a)).clamp(1e-6, 1 - 1e-6)
      return float(-torch.log(d).item())


class GAILRewardWrapper(gym.Wrapper):
  """Replace the env reward with the discriminator's imitation reward, and log
  the policy's (state, action) transitions for the discriminator update."""

  def __init__(self, env, discriminator, policy_buffer):
    super().__init__(env)
    self.disc = discriminator
    self.buffer = policy_buffer
    self._last_obs = None

  def reset(self, *, seed=None, options=None):
    obs, info = self.env.reset(seed=seed, options=options)
    self._last_obs = np.asarray(obs, dtype=np.float32)
    return obs, info

  def step(self, action):
    obs, _env_reward, terminated, truncated, info = self.env.step(action)
    a = np.asarray(action, dtype=np.float32)
    self.buffer.append((self._last_obs, a))
    reward = self.disc.reward(self._last_obs, a)
    self._last_obs = np.asarray(obs, dtype=np.float32)
    return obs, reward, terminated, truncated, info


class DiscriminatorCallback(BaseCallback):
  """After each PPO rollout, train the discriminator on expert vs policy data."""

  def __init__(self, discriminator, expert_obs, expert_act, policy_buffer,
               optimizer, n_updates, batch_size):
    super().__init__()
    self.disc = discriminator
    self.expert_obs = expert_obs
    self.expert_act = expert_act
    self.buffer = policy_buffer
    self.optimizer = optimizer
    self.n_updates = n_updates
    self.batch_size = batch_size
    self.bce = nn.BCEWithLogitsLoss()

  def _on_step(self) -> bool:
    return True

  def _on_rollout_end(self) -> None:
    if len(self.buffer) < self.batch_size:
      return
    n_expert = len(self.expert_obs)
    for _ in range(self.n_updates):
      ei = np.random.randint(0, n_expert, self.batch_size)
      eo = torch.as_tensor(self.expert_obs[ei])
      ea = torch.as_tensor(self.expert_act[ei])

      pi = np.random.randint(0, len(self.buffer), self.batch_size)
      batch = [self.buffer[k] for k in pi]
      po = torch.as_tensor(np.array([b[0] for b in batch], dtype=np.float32))
      pa = torch.as_tensor(np.array([b[1] for b in batch], dtype=np.float32))

      e_logit = self.disc(eo, ea)   # expert -> target 0
      p_logit = self.disc(po, pa)   # policy -> target 1
      loss = (self.bce(e_logit, torch.zeros_like(e_logit))
              + self.bce(p_logit, torch.ones_like(p_logit)))

      self.optimizer.zero_grad()
      loss.backward()
      self.optimizer.step()
    self.logger.record("gail/disc_loss", float(loss.item()))


def collect_expert(n_episodes, seed):
  """Record (obs, action) pairs from the baseline policy playing as right agent."""
  env = gym.make("SlimeVolley-v0")
  demonstrator = BaselinePolicy()
  obs_list, act_list = [], []
  for ep in range(n_episodes):
    obs, _ = env.reset(seed=seed + ep)
    demonstrator.reset()
    terminated = truncated = False
    while not (terminated or truncated):
      action = demonstrator.predict(obs)
      obs_list.append(np.asarray(obs, dtype=np.float32))
      act_list.append(np.asarray(action, dtype=np.float32))
      obs, _, terminated, truncated, _ = env.step(action)
  env.close()
  return np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32)


def train():
  os.makedirs(LOGDIR, exist_ok=True)
  torch.manual_seed(SEED)
  np.random.seed(SEED)

  print(f"Collecting expert demonstrations from {DEMO_EPISODES} baseline episodes...")
  expert_obs, expert_act = collect_expert(DEMO_EPISODES, SEED)
  print(f"Collected {len(expert_obs)} expert transitions.")

  disc = Discriminator()
  disc_optimizer = torch.optim.Adam(disc.parameters(), lr=DISC_LR)
  policy_buffer = deque(maxlen=BUFFER_CAP)

  env = Monitor(GAILRewardWrapper(gym.make("SlimeVolley-v0"), disc, policy_buffer))
  env.reset(seed=SEED)

  model = PPO("MlpPolicy", env, n_steps=N_STEPS, batch_size=64, n_epochs=10,
              gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
              verbose=1, seed=SEED)

  callback = DiscriminatorCallback(disc, expert_obs, expert_act, policy_buffer,
                                   disc_optimizer, DISC_UPDATES, DISC_BATCH)

  model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback)

  model.save(os.path.join(LOGDIR, "gail_ppo"))
  torch.save(disc.state_dict(), os.path.join(LOGDIR, "discriminator.pt"))
  env.close()
  print(f"Training complete. Generator (PPO) saved to {LOGDIR}/gail_ppo.zip")


if __name__ == "__main__":
  train()
