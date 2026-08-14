"""Uniform replay buffer for off-policy Discrete-CrossQ."""
import numpy as np
import torch


class ReplayBuffer:
  def __init__(self, capacity, obs_dim, device="cpu"):
    self.capacity = int(capacity)
    self.device = device
    self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
    self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
    self.actions = np.zeros((self.capacity,), dtype=np.int64)
    self.rewards = np.zeros((self.capacity,), dtype=np.float32)
    self.dones = np.zeros((self.capacity,), dtype=np.float32)
    self.pos = 0
    self.full = False

  def add(self, obs, action, reward, next_obs, done):
    i = self.pos
    self.obs[i] = obs
    self.actions[i] = action
    self.rewards[i] = reward
    self.next_obs[i] = next_obs
    self.dones[i] = done
    self.pos = (self.pos + 1) % self.capacity
    self.full = self.full or self.pos == 0

  def __len__(self):
    return self.capacity if self.full else self.pos

  def sample(self, batch_size):
    idx = np.random.randint(0, len(self), size=batch_size)
    to = lambda a: torch.as_tensor(a[idx], device=self.device)
    return (to(self.obs), to(self.actions), to(self.rewards),
            to(self.next_obs), to(self.dones))
