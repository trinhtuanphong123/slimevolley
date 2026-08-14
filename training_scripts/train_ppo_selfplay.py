#!/usr/bin/env python3

# Self-play PPO trainer with Fictitious Self-Play (stable-baselines3).
#
# A pool of past "champions" is kept on disk (history_*.zip). Instead of always
# facing the single latest champion, each episode samples an opponent from the
# whole pool (Fictitious Self-Play). This prevents the agent from overfitting to
# — and cycling against — one specific opponent, which makes the learned policy
# stronger and more robust. A new champion is promoted only when the current
# agent beats its evaluation opponents by BEST_THRESHOLD.
#
# Requires stable-baselines3: pip install slimevolleygym[training]

import os
import random
import gymnasium as gym
import slimevolleygym

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from shutil import copyfile

# Settings
SEED = 17
NUM_TIMESTEPS = int(1e9)
EVAL_FREQ = int(1e5)
EVAL_EPISODES = int(1e2)
BEST_THRESHOLD = 0.5  # must achieve a mean score above this to replace prev best self

# Fictitious Self-Play: each episode faces the newest champion with probability
# OPPONENT_LATEST_PROB, otherwise an opponent sampled uniformly from the pool of
# all past champions. 1.0 recovers the old "always latest" behaviour.
OPPONENT_LATEST_PROB = 0.5
MODEL_CACHE_SIZE = 20  # cap on cached loaded opponents (bounds memory)

LOGDIR = "ppo_selfplay"


class SlimeVolleySelfPlayEnv(slimevolleygym.SlimeVolleyEnv):
  # the normal single-player env, but the opponent is the best self-play model
  def __init__(self, render_mode=None):
    super(SlimeVolleySelfPlayEnv, self).__init__(render_mode=render_mode)
    self.policy = self          # the opponent policy is 'self'
    self.best_model = None
    self.best_model_filename = None
    self._model_cache = {}      # filename -> loaded PPO model (FSP opponent pool)

  def predict(self, obs):  # the opponent's policy
    if self.best_model is None:
      return self.action_space.sample()  # random action until a champion exists
    else:
      action, _ = self.best_model.predict(obs, deterministic=True)
      return action

  def _sample_opponent(self, modellist):
    # modellist is sorted oldest -> newest.
    if len(modellist) == 1 or random.random() < OPPONENT_LATEST_PROB:
      return modellist[-1]           # face the latest champion
    return random.choice(modellist)  # otherwise sample uniformly from the pool

  def _get_model(self, filename):
    # cache loaded opponents so re-sampling the same champion is cheap
    model = self._model_cache.get(filename)
    if model is None:
      model = PPO.load(filename, env=self)
      if len(self._model_cache) >= MODEL_CACHE_SIZE:
        self._model_cache.pop(next(iter(self._model_cache)))  # bound memory
      self._model_cache[filename] = model
    return model

  def reset(self, *, seed=None, options=None):
    # Fictitious Self-Play: sample an opponent from the pool of past champions
    # instead of always using the latest one.
    modellist = sorted(f for f in os.listdir(LOGDIR)
                       if f.startswith("history")) if os.path.exists(LOGDIR) else []
    if len(modellist) > 0:
      filename = os.path.join(LOGDIR, self._sample_opponent(modellist))
      if filename != self.best_model_filename:
        self.best_model_filename = filename
        self.best_model = self._get_model(filename)
    return super(SlimeVolleySelfPlayEnv, self).reset(seed=seed, options=options)


class SelfPlayCallback(EvalCallback):
  # only promote a new champion if it beats the prev self by BEST_THRESHOLD;
  # after saving, reset the best score to BEST_THRESHOLD
  def __init__(self, *args, **kwargs):
    super(SelfPlayCallback, self).__init__(*args, **kwargs)
    self.best_mean_reward = BEST_THRESHOLD
    self.generation = 0

  def _on_step(self) -> bool:
    result = super(SelfPlayCallback, self)._on_step()
    if result and self.best_mean_reward > BEST_THRESHOLD:
      self.generation += 1
      print("SELFPLAY: mean_reward achieved:", self.best_mean_reward)
      print("SELFPLAY: new best model, bumping up generation to", self.generation)
      source_file = os.path.join(LOGDIR, "best_model.zip")
      backup_file = os.path.join(LOGDIR, "history_" + str(self.generation).zfill(8) + ".zip")
      if os.path.exists(source_file):
        copyfile(source_file, backup_file)
      self.best_mean_reward = BEST_THRESHOLD
    return result


def train():
  os.makedirs(LOGDIR, exist_ok=True)
  logger = configure(LOGDIR, ["stdout", "csv"])

  env = Monitor(SlimeVolleySelfPlayEnv())
  env.reset(seed=SEED)

  eval_env = Monitor(SlimeVolleySelfPlayEnv())
  eval_env.reset(seed=SEED + 1)

  model = PPO("MlpPolicy", env,
              n_steps=4096, batch_size=64, n_epochs=10,
              learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
              clip_range=0.2, ent_coef=0.0, verbose=2, seed=SEED)

  eval_callback = SelfPlayCallback(eval_env,
    best_model_save_path=LOGDIR,
    log_path=LOGDIR,
    eval_freq=EVAL_FREQ,
    n_eval_episodes=EVAL_EPISODES,
    deterministic=False)

  model.set_logger(logger)
  model.learn(total_timesteps=NUM_TIMESTEPS, callback=eval_callback)

  model.save(os.path.join(LOGDIR, "final_model"))
  env.close()


if __name__ == "__main__":
  train()
