"""Discrete-CrossQ agent: the update rule (no target network, cross-batch).

Combines CrossQ (Bhatt et al., ICLR 2024) with Discrete SAC (Christodoulou 2019):

  * No target network. The TD target is computed from the SAME critic, in the
    same forward pass as Q(s) ("cross-batch"): the current and next states are
    concatenated and passed through the BatchRenorm critic once, so the BN
    statistics are shared/consistent and updated exactly once per step.
  * Discrete SAC value/actor losses use analytic expectations over the finite
    action set (no reparameterisation / sampling of actions in the loss).
  * The actor loss reuses the Q(s) values already produced by the cross-batch
    forward (detached) instead of a second critic forward, which both saves
    compute and avoids double-updating the BatchRenorm running statistics.
  * Automatic temperature alpha targets a policy entropy of
    target_entropy_scale * log|A|.

BN-mode discipline (the main CrossQ footgun): the critic is always used in
train() mode during updates so it normalises with batch statistics both for the
TD target and the Q used in the actor loss.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from slimevolleygym.crossq.networks import TwinCritic, CategoricalActor


@dataclass
class CrossQConfig:
  obs_dim: int = 12
  n_actions: int = 8
  gamma: float = 0.99
  lr_actor: float = 1e-3
  lr_critic: float = 1e-3
  lr_alpha: float = 1e-3
  adam_beta1: float = 0.5
  adam_beta2: float = 0.999
  policy_delay: int = 3
  critic_hidden: tuple = (1024, 1024)   # paper uses 2048; 1024 for CPU/Windows
  actor_hidden: tuple = (256, 256)
  bn_momentum: float = 0.01
  bn_warmup: int = 100_000
  target_entropy_scale: float = 0.7      # H_target = scale * log|A|
  device: str = "cpu"


class CrossQAgent:
  def __init__(self, cfg: CrossQConfig):
    self.cfg = cfg
    self.device = torch.device(cfg.device)

    self.critic = TwinCritic(cfg.obs_dim, cfg.n_actions, cfg.critic_hidden,
                             cfg.bn_momentum, cfg.bn_warmup).to(self.device)
    self.actor = CategoricalActor(cfg.obs_dim, cfg.n_actions,
                                  cfg.actor_hidden).to(self.device)

    betas = (cfg.adam_beta1, cfg.adam_beta2)
    self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic, betas=betas)
    self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor, betas=betas)

    # temperature (log-space for positivity)
    self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
    self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha, betas=betas)
    # desired policy entropy (positive); max entropy is log|A|
    self.target_entropy = cfg.target_entropy_scale * float(np.log(cfg.n_actions))

  @property
  def alpha(self):
    return self.log_alpha.exp().detach()

  def act(self, obs, deterministic=False):
    self.actor.eval()
    s = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).unsqueeze(0)
    return self.actor.act(s, deterministic=deterministic)

  def update(self, batch, step):
    s, a, r, s2, done = batch
    s = s.float(); s2 = s2.float(); r = r.float(); done = done.float()
    B = s.shape[0]

    # ---- Critic update: cross-batch, no target network ----
    self.critic.train()
    q1_all, q2_all = self.critic(torch.cat([s, s2], dim=0))  # single BN-updating forward
    q1_s, q1_s2 = q1_all[:B], q1_all[B:]
    q2_s, q2_s2 = q2_all[:B], q2_all[B:]

    with torch.no_grad():
      p2, logp2 = self.actor.probs_log_probs(s2)
      min_q2 = torch.min(q1_s2, q2_s2)
      v_next = (p2 * (min_q2 - self.alpha * logp2)).sum(dim=-1)   # analytic V(s')
      y = r + self.cfg.gamma * (1.0 - done) * v_next

    a_idx = a.long().unsqueeze(1)
    q1_sa = q1_s.gather(1, a_idx).squeeze(1)
    q2_sa = q2_s.gather(1, a_idx).squeeze(1)
    critic_loss = F.mse_loss(q1_sa, y) + F.mse_loss(q2_sa, y)

    self.critic_opt.zero_grad()
    critic_loss.backward()
    self.critic_opt.step()

    logs = {"critic_loss": float(critic_loss.item()),
            "alpha": float(self.alpha.item()), "q_mean": float(q1_sa.mean().item())}

    # ---- Actor + alpha (delayed) ----
    if step % self.cfg.policy_delay == 0:
      # reuse the cross-batch Q(s) (detached) -> no extra BN-updating forward
      q_pi = torch.min(q1_s, q2_s).detach()
      probs, log_probs = self.actor.probs_log_probs(s)
      actor_loss = (probs * (self.alpha * log_probs - q_pi)).sum(dim=-1).mean()

      self.actor_opt.zero_grad()
      actor_loss.backward()
      self.actor_opt.step()

      # temperature: drive entropy toward target_entropy
      entropy = -(probs * log_probs).sum(dim=-1)
      alpha_loss = -(self.log_alpha * (self.target_entropy - entropy).detach()).mean()
      self.alpha_opt.zero_grad()
      alpha_loss.backward()
      self.alpha_opt.step()

      logs.update({"actor_loss": float(actor_loss.item()),
                   "entropy": float(entropy.mean().item())})

    return logs

  def state_dict(self):
    return {"actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "cfg": self.cfg.__dict__}

  def save(self, path):
    torch.save(self.state_dict(), path)
