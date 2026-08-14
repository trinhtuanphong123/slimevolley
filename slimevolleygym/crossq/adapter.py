"""Action-space adapter: expose SlimeVolley as Discrete(8)."""
import gymnasium as gym
from gymnasium import spaces


class SlimeVolleyDiscrete8(gym.ActionWrapper):
  """Expose SlimeVolley's MultiBinary(3) controls as a Discrete(8) action space.

  All 2^3 = 8 button combinations are enumerated, so training and acting use the
  same consistent discrete index. Action index i decodes to the button triplet
  [forward, backward, jump] via its bits:

    i -> [i & 1, (i >> 1) & 1, (i >> 2) & 1]

  (Note: indices 3 = [1,1,0] and 7 = [1,1,1] press forward+backward together,
  which the game treats like NOOP / jump respectively; they are redundant but
  kept so |A| = 8 matches the CrossQ playbook.)
  """

  N_ACTIONS = 8

  def __init__(self, env):
    super().__init__(env)
    self.action_space = spaces.Discrete(self.N_ACTIONS)

  @staticmethod
  def decode(i):
    i = int(i)
    return [i & 1, (i >> 1) & 1, (i >> 2) & 1]

  def action(self, action):
    return self.decode(action)
