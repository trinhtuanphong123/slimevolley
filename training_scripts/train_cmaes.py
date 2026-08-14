#!/usr/bin/env python3
"""
Train a SlimeVolley agent with CMA-ES on the tiny MLP policy (mlp.Model).

This is a neuroevolution counterpart to train_ga_selfplay.py: it optimises the
same 273-parameter feed-forward policy (slimevolleylite), but with CMA-ES
(Covariance Matrix Adaptation Evolution Strategy) instead of the mutation-only
genetic algorithm. CMA-ES adapts a full search distribution (mean + covariance)
each generation, which typically converges more reliably than a plain GA on a
smooth, low-dimensional objective like this one.

Objective: maximise the average game score against the built-in baseline policy
(the env's default left-hand opponent). This differs from the GA script, which
trains via self-play tournaments; here the fitness is a clean, fixed objective
(score vs baseline) so results are directly comparable to the "vs baseline"
column of the leaderboard.

The best individual is saved as JSON in the SAME format as the GA
(`[params, fitness]`), so it loads with `makeSlimePolicyLite` and can be
evaluated directly, e.g.:

    python eval_agents.py --right ga --rightpath zoo/cmaes/cmaes.json --left baseline

Requires the `cma` package:  pip install slimevolleygym[training]
"""

import os
import json

import numpy as np
import gymnasium as gym
import cma

import slimevolleygym
from slimevolleygym.mlp import Model, games

# Settings
SEED = 0
SIGMA_INIT = 0.5          # initial CMA-ES step size (GA inits params ~ N(0, 0.5))
POPSIZE = 16              # CMA-ES population size per generation
MAX_GENERATIONS = 3000    # raise for real training (GA uses up to 500k tournaments)
EVAL_EPISODES = 4         # episodes averaged per fitness evaluation (reduces noise)
SAVE_FREQ = 20            # save the current best every N generations
LOGDIR = "zoo/cmaes"


def rollout_vs_baseline(policy, env, seed):
  """Play one episode of `policy` (right agent) vs the built-in baseline (left).

  Returns the cumulative score from the policy's perspective (net matches won).
  """
  obs, _ = env.reset(seed=seed)
  terminated = False
  truncated = False
  total_reward = 0.0
  while not (terminated or truncated):
    action = policy.predict(obs)               # tiny MLP -> 3-dim button vector
    obs, reward, terminated, truncated, _ = env.step(action)  # left = baseline
    total_reward += reward
  return total_reward


def make_fitness(policy, env, base_seed):
  """Return a function mapping parameter vectors to a CMA-ES loss (to minimise).

  CMA-ES minimises, so we return the negative average score. Each candidate is
  evaluated over EVAL_EPISODES episodes with varying seeds to reduce variance.
  """
  def fitness(params):
    policy.set_model_params(np.asarray(params))
    scores = [rollout_vs_baseline(policy, env, seed=base_seed + i)
              for i in range(EVAL_EPISODES)]
    return -float(np.mean(scores))   # negate: CMA-ES minimises
  return fitness


def train():
  os.makedirs(LOGDIR, exist_ok=True)

  policy = Model(games['slimevolleylite'])
  n_params = policy.param_count
  print("Number of parameters of the neural net policy:", n_params)  # 273

  env = gym.make("SlimeVolley-v0")
  env.reset(seed=SEED)

  es = cma.CMAEvolutionStrategy(
    n_params * [0.0], SIGMA_INIT,
    {'popsize': POPSIZE, 'seed': SEED + 1, 'verbose': -9},
  )

  best_params = None
  best_score = -np.inf   # best (highest) average score seen so far

  for generation in range(1, MAX_GENERATIONS + 1):
    solutions = es.ask()
    # rotate the evaluation seeds each generation so we don't overfit to a
    # fixed set of ball trajectories
    fitness = make_fitness(policy, env, base_seed=SEED + 1000 * generation)
    losses = [fitness(s) for s in solutions]
    es.tell(solutions, losses)

    gen_best_idx = int(np.argmin(losses))
    gen_best_score = -losses[gen_best_idx]
    if gen_best_score > best_score:
      best_score = gen_best_score
      best_params = np.array(solutions[gen_best_idx])

    if generation % 10 == 0:
      print(f"gen {generation:5d}  gen_best {gen_best_score:+.3f}  "
            f"all_time_best {best_score:+.3f}")

    if generation % SAVE_FREQ == 0 and best_params is not None:
      out_path = os.path.join(LOGDIR, "cmaes.json")
      with open(out_path, 'wt') as out:
        # same format as the GA: [params, score]
        json.dump([best_params.tolist(), best_score], out,
                  sort_keys=True, indent=0, separators=(',', ': '))

  env.close()
  print(f"Training complete. Best avg score vs baseline: {best_score:+.3f}")
  print(f"Best policy saved to {os.path.join(LOGDIR, 'cmaes.json')}")


if __name__ == "__main__":
  train()
