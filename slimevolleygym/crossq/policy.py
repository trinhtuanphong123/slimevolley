"""Load a trained Discrete-CrossQ actor and use it as an agent policy."""
import os

import numpy as np
import torch

from slimevolleygym.crossq.networks import CategoricalActor
from slimevolleygym.crossq.adapter import SlimeVolleyDiscrete8


class CrossQPolicy:
  """predict(obs) -> 3-dim {0,1} action, for use in eval_agents / rollouts."""

  def __init__(self, path):
    assert os.path.exists(path), path + " doesn't exist. Train a CrossQ model first (train_crossq.py)."
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg", {})
    obs_dim = cfg.get("obs_dim", 12)
    n_actions = cfg.get("n_actions", 8)
    actor_hidden = tuple(cfg.get("actor_hidden", (256, 256)))
    self.actor = CategoricalActor(obs_dim, n_actions, actor_hidden)
    self.actor.load_state_dict(ckpt["actor"])
    self.actor.eval()

  def predict(self, obs):
    s = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
      i = int(self.actor(s).argmax(dim=-1).item())
    return SlimeVolleyDiscrete8.decode(i)
