"""CrossQ networks: a BatchRenorm twin critic and a categorical actor.

Design (Discrete-CrossQ):
  * Critic maps a state to a Q-value PER action (Q(s) in R^|A|), unlike the
    continuous CrossQ critic Q(s, a). BatchRenorm is applied to the input and
    after every hidden linear (this is the CrossQ ingredient that replaces the
    target network). Two independent critics (twin) reduce overestimation.
  * Actor is a plain categorical policy MLP with NO normalization.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from sb3_contrib.common.torch_layers import BatchRenorm1d


class _QNet(nn.Module):
  """Single Q-network: state -> per-action Q-values, with BatchRenorm."""

  def __init__(self, obs_dim, n_actions, hidden=(1024, 1024),
               bn_momentum=0.01, bn_warmup=100_000):
    super().__init__()
    layers = [BatchRenorm1d(obs_dim, momentum=bn_momentum, warmup_steps=bn_warmup)]
    last = obs_dim
    for h in hidden:
      layers += [
          nn.Linear(last, h),
          BatchRenorm1d(h, momentum=bn_momentum, warmup_steps=bn_warmup),
          nn.ReLU(),
      ]
      last = h
    layers += [nn.Linear(last, n_actions)]
    self.net = nn.Sequential(*layers)

  def forward(self, s):
    return self.net(s)


class TwinCritic(nn.Module):
  """Two Q-networks; forward returns (q1, q2), each (batch, |A|)."""

  def __init__(self, obs_dim, n_actions, hidden=(1024, 1024),
               bn_momentum=0.01, bn_warmup=100_000):
    super().__init__()
    self.q1 = _QNet(obs_dim, n_actions, hidden, bn_momentum, bn_warmup)
    self.q2 = _QNet(obs_dim, n_actions, hidden, bn_momentum, bn_warmup)

  def forward(self, s):
    return self.q1(s), self.q2(s)


class CategoricalActor(nn.Module):
  """Categorical policy MLP (no normalization)."""

  def __init__(self, obs_dim, n_actions, hidden=(256, 256)):
    super().__init__()
    layers = []
    last = obs_dim
    for h in hidden:
      layers += [nn.Linear(last, h), nn.ReLU()]
      last = h
    layers += [nn.Linear(last, n_actions)]
    self.net = nn.Sequential(*layers)

  def forward(self, s):
    return self.net(s)  # logits

  def probs_log_probs(self, s):
    logits = self.forward(s)
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    return probs, log_probs

  @torch.no_grad()
  def act(self, s, deterministic=False):
    logits = self.forward(s)
    if deterministic:
      return int(logits.argmax(dim=-1).item())
    return int(torch.distributions.Categorical(logits=logits).sample().item())
