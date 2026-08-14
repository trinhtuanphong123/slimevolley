# Slime Volleyball Gym Environment

![CI](https://github.com/trinhtuanphong123/slimevolley/actions/workflows/ci.yml/badge.svg)

<p align="left">
  <img width="100%" src="https://otoro.net/img/slimegym/pixel.gif"></img>
</p>

Slime Volleyball is a game created in the early 2000s by an unknown author.

*“The physics of the game are a little ‘dodgy,’ but its simple gameplay made it instantly addictive.”*<br/>

---

SlimeVolleyGym is a simple gym environment for testing single and multi-agent reinforcement learning algorithms.

The game is very simple: the agent's goal is to get the ball to land on the ground of its opponent's side, causing its opponent to lose a life. Each agent starts off with five lives. The episode ends when either agent loses all five lives, or after 3000 timesteps has passed. An agent receives a reward of +1 when its opponent loses or -1 when it loses a life.

This environment is based on [Neural Slime Volleyball](https://otoro.net/slimevolley/), a JavaScript game created by David Ha in [2015](https://blog.otoro.net/2015/03/28/neural-slime-volleyball/) that used self-play and evolution to train a simple neural network agent to play the game better than most human players. It was ported to Python as a lightweight and fast gym environment — a testbed for more advanced RL methods such as multi-agent, self-play, continual learning, and imitation learning. (See [Credits](#credits).)

### Note: Regarding Libraries

- This fork has been modernized to use [Gymnasium](https://gymnasium.farama.org/) (the maintained successor to OpenAI Gym). The training/evaluation scripts use [stable-baselines3](https://github.com/DLR-RM/stable-baselines3) (the PyTorch rewrite) instead of the old TensorFlow `stable-baselines`. Parallel training uses SB3's `VecEnv` — `mpi4py` is no longer required.

- The Gymnasium API differs from old Gym: `step()` returns the 5-tuple `(obs, reward, terminated, truncated, info)`, `reset()` returns `(obs, info)`, and rendering is selected via `render_mode` at construction (e.g. `gym.make("SlimeVolley-v0", render_mode="human")`). `env.seed()` is gone — pass the seed to `reset(seed=...)`.

- Rendering is implemented with a small self-contained pyglet viewer directly in `slimevolleygym/slimevolley.py`, since the old `gym.envs.classic_control.rendering` module was removed in modern Gym/Gymnasium.

- The pre-trained GA agent in `zoo/` is stored as a plain JSON weight dump and still loads fine. The legacy `stable-baselines` (TF) PPO `.zip` models were not portable to `stable-baselines3` (PyTorch) and have been removed — retrain them with the updated SB3 scripts if you need PPO agents.

- Gymnasium and stable-baselines3 release independently and SB3 lags behind Gymnasium's newest version. On import, `slimevolleygym` runs a best-effort check that warns immediately if the installed Gymnasium is outside SB3's declared supported range. To verify an environment is SB3-compatible, you can also run SB3's own checker: `from stable_baselines3.common.env_checker import check_env; check_env(your_env)`.

### Notable features

- Only dependencies are gym and numpy. No other libraries needed to run the env, making it less likely to break.

- In the normal single agent setting, the agent plays against a tiny 120-parameter [neural network](https://otoro.net/slimevolley/) baseline agent from 2015. This opponent can easily be replaced by another policy to enable a multi-agent or self-play environment.

- Runs at around 12.5K timesteps per second on 2015 MacBook (core i7) for state-space observations, resulting in faster iteration in experiments.

- A [tutorial](TRAINING.md) demonstrating several different training methods (e.g. single agent, self-play, evolution) that require only a single CPU machine in most cases. Potentially useful for educational purposes.

- Training scripts (in `training_scripts/`) cover PPO (single-CPU, parallel `VecEnv`, self-play, and pixel/CNN) and a genetic algorithm with self-play, plus — added in this fork — DQN / QR-DQN / A2C (stable-baselines3 / sb3-contrib), CMA-ES neuroevolution, imitation learning (Behavior Cloning and a from-scratch GAIL), and a hand-written **Discrete-CrossQ** agent (CrossQ + Discrete SAC).

- A pixel observation mode is available. Observations are directly rendered to numpy arrays and runs on headless cloud machines. The pixel version of the environment mimics gym environments based on the Atari Learning Environment and has been tested on several Atari gym wrappers and RL models tuned for Atari.

- The opponent's observation is made available in the optional `info` object returned by `env.step()` for both state and pixel settings. The observations are constructed as if the agent is always playing on the right court, even if it is playing on the left court, so an agent trained to play on one side can play on the other side without adjustment.

This environment is meant to complement existing simple benchmark tasks, such as CartPole, Lunar Lander, Bipedal Walker, Car Racing, and continuous control tasks (MuJoCo / PyBullet / DM Control), but with an extra game-playing element. The motivation is to easily enable trained agents to play against each other, and also let us easily train agents directly in a multi-agent setting, thus adding an extra dimension for evaluating an agent's performance.

## Installation

Install the environment and example scripts from this repository:

```
git clone https://github.com/trinhtuanphong123/slimevolley.git
cd slimevolley
pip install -e .
```

To also run the training / evaluation scripts (stable-baselines3 + PyTorch):

```
pip install -e .[training]
```

## Basic Usage

After installing from the repo, you can play the game against the baseline agent by running:

```
python test_state.py
```

<p align="left">
  <img width="50%" src="https://otoro.net/img/slimegym/state.gif"></img>
  <!--<br/><i>State-space observation mode.</i>-->
</p>

You can control the agent on the right using the arrow keys, or the agent on the left using (A, W, D).

Similarly, `test_pixel.py` allows you to play in the pixelated environment, and `test_atari.py` lets you play the game by observing the preprocessed stacked frames (84px x 84px x 4 frames) typically done for Atari RL agents:

<p align="left">
  <img width="50%" src="https://media.giphy.com/media/W3NItV6PINmbgUFKPf/giphy.gif"></img>
  <br/><i>Atari gym wrappers combine 4 frames as one observation.</i>
</p>

## Environments

There are two types of environments: state-space observation or pixel observations:

|Environment Id|Observation Space|Action Space
|---|---|---|
|SlimeVolley-v0|Box(12)|MultiBinary(3)
|SlimeVolleyPixel-v0|Box(84, 168, 3)|MultiBinary(3)
|SlimeVolleyNoFrameskip-v0|Box(84, 168, 3)|Discrete(6)

`SlimeVolleyNoFrameskip-v0` identical to `SlimeVolleyPixel-v0` except that the action space is now a one-hot vector typically used in Atari RL agents.

In state-space observation, the 12-dim vector corresponds to the following states:

<img src="https://render.githubusercontent.com/render/math?math=\left(x_{agent}, y_{agent}, \dot{x}_{agent}, \dot{y}_{agent}, x_{ball}, y_{ball}, \dot{x}_{ball}, \dot{y}_{ball}, x_{opponent}, y_{opponent}, \dot{x}_{opponent}, \dot{y}_{opponent}\right)"></img>

The origin point (0, 0) is located at the bottom of the fence.

Both state and pixel observations are presented assuming the agent is playing on the right side of the screen.

### Using Multi-Agent Environment

It is straight forward to modify the gym loop to enable multi-agent or self-play. Here is a basic gym loop:

```python
import gymnasium as gym
import slimevolleygym

env = gym.make("SlimeVolley-v0", render_mode="human")

obs, info = env.reset(seed=0)
terminated = False
truncated = False
total_reward = 0

while not (terminated or truncated):
  action = my_policy(obs)
  obs, reward, terminated, truncated, info = env.step(action)
  total_reward += reward

print("score:", total_reward)
```

The `info` object contains extra information including the observation for the opponent:

```
info = {
  'ale.lives': agent's lives left,
  'ale.otherLives': opponent's lives left,
  'otherObs': opponent's observations,
  'state': agent's state (same as obs in state mode),
  'otherState': opponent's state (same as otherObs in state mode),
}
```

This modification allows you to evaluate `policy1` against `policy2`

```python
obs1, info = env.reset(seed=0)
obs2 = obs1 # both sides always see the same initial observation.

terminated = False
truncated = False
total_reward = 0

while not (terminated or truncated):

  action1 = policy1(obs1)
  action2 = policy2(obs2)

  obs1, reward, terminated, truncated, info = env.step(action1, action2) # extra argument
  obs2 = info['otherObs']

  total_reward += reward

print("policy1's score:", total_reward)
print("policy2's score:", -total_reward)
```

Note that in both state and pixel modes, `otherObs` is given as if the agent is playing on the right side of the screen, so one can swap an agent to play either side without modifying the agent.

<p align="left">
  <img width="50%" src="https://media.giphy.com/media/IeA1Nv2WZSOoZJrh6Z/giphy.gif"></img>
  <br/><i>Opponent's observation is rendered in the smaller window.</i>
</p>

One can consider replacing `policy2` with earlier versions of your agent (self-play) and wrapping the multi-agent environment as if it were a single-agent environment so that it can use standard RL algorithms. There are several examples of these techniques described in more detail in the [TRAINING.md](TRAINING.md) tutorial.

## Evaluating against other agents

Several pre-trained agents (`ppo`, `ga`, `baseline`) are discussed in the [TRAINING.md](TRAINING.md) tutorial.

You can run them against each other using the following command:

```
python eval_agents.py --left ppo --right ga --render
```

<p align="left">
  <!--<img width="50%" src="https://media.giphy.com/media/VGPfocuIS7YYh6kyMv/giphy.gif"></img>-->
  <img width="50%" src="https://media.giphy.com/media/WsMaF3xeATeiCv7dBq/giphy.gif"></img>
  <br/><i>Evaluating PPO agent (left) against GA (right).</i>
</p>

It should be relatively straightforward to modify `eval_agents.py` to include your custom agent.

## Leaderboard

The scores below are reference results from the original project against the built-in
baseline policy. New agents trained with the scripts in `training_scripts/`
(PPO, GA, DQN, QR-DQN, A2C, CMA-ES, BC, GAIL, CrossQ) can be benchmarked with `eval_agents.py` and added here.

### SlimeVolley-v0

|Method|Average Score|Episodes|Other Info
|---|---|---|---|
|Maximum Possible Score|5.0|  | 
|PPO | 1.377 ± 1.133 | 1000 | [link](TRAINING.md)
|GA (Self-Play) | 0.353 ± 0.728 | 1000 | [link](TRAINING.md)
|PPO (Self-Play) | -0.371 ± 1.085 | 1000 | [link](TRAINING.md)
|Random Policy | -4.866 ± 0.372 | 1000 | 

### SlimeVolley-v0 (Sample Efficiency)

For sample efficiency, we can measure how many timesteps it took to train an agent that can achieve a positive average score (over 1000 episodes) against the built-in baseline policy:

|Method| Timesteps (Best) | Timesteps (Median)| Trials | Other Info
|---|---|---|---|---|
|PPO | 1.274M | 2.998M | 17 | [link](TRAINING.md)

### SlimeVolley-v0 (Against Other Agents)

Table of average scores achieved versus agents other than the default baseline policy (1000 episodes via [eval_agents.py](eval_agents.py)):

|Method|Baseline|PPO|GA (Self-Play)| Other Info
|---|---|---|---|---|
|PPO |  1.377 ± 1.133 | — | -3.128 ± 1.509 | [link](TRAINING.md)
|GA (Self-Play) | 0.353 ± 0.728  | 3.128 ± 1.509 | — | [link](TRAINING.md)
|PPO (Self-Play) | -0.371 ± 1.085  | 0.119 ± 1.46 | -0.42 ± 0.717 | [link](TRAINING.md)

It is interesting to note that while GA (Self-Play) did not perform as well against the baseline policy compared to PPO, it is a superior policy if evaluated against the PPO method that trained directly against the baseline policy.

### SlimeVolleyPixel-v0

Results for pixel observation version of the environment (`SlimeVolleyPixel-v0` or `SlimeVolleyNoFrameskip-v0`):

|Pixel Observation|Average Score|Episodes|Other Info
|---|---|---|---|
|Maximum Possible Score|5.0| | |
|PPO | 0.435 ± 0.961 | 1000 | [link](TRAINING.md)
|Random Policy | -4.866 ± 0.372 | 1000 | 

### This fork's agents (to benchmark)

The tables above are reference numbers from the original project. This fork adds
several training scripts; the table below tracks agents trained **here**. To fill
a row: run its train command (raise `TOTAL_TIMESTEPS` / `MAX_GENERATIONS` in the
script from the default smoke size to a real budget first — see [TRAINING.md](TRAINING.md)),
then run its eval command and paste the reported `mean ± std`.

`EvalCallback` writes the best checkpoint to `zoo/<algo>/best_model.zip`
(CMA-ES/GA write a JSON weight dump instead). Scores are the average over 1000
episodes vs the built-in baseline (higher is better; max 5.0).

| Method | Train | Evaluate | Avg score vs baseline |
|---|---|---|---|
| PPO (parallel) | `python training_scripts/train_ppo_vec.py` | `python eval_agents.py --right ppo --left baseline` | _TBD_ |
| PPO (self-play / FSP) | `python training_scripts/train_ppo_selfplay.py` | `python eval_agents.py --right ppo --rightpath ppo_selfplay/best_model.zip --left baseline` | _TBD_ |
| A2C | `python training_scripts/train_a2c.py` | `python eval_agents.py --right a2c --left baseline` | _TBD_ |
| DQN | `python training_scripts/train_dqn.py` | `python eval_agents.py --right dqn --left baseline` | _TBD_ |
| QR-DQN | `python training_scripts/train_qrdqn.py` | `python eval_agents.py --right qrdqn --left baseline` | _TBD_ |
| GA (self-play) | `python training_scripts/train_ga_selfplay.py` | `python eval_agents.py --right ga --rightpath ga_selfplay/ga_<N>.json --left baseline` | _TBD_ |
| CMA-ES | `python training_scripts/train_cmaes.py` | `python eval_agents.py --right ga --rightpath zoo/cmaes/cmaes.json --left baseline` | _TBD_ |
| Behavior Cloning | `python training_scripts/train_bc.py` | `python eval_agents.py --right bc --left baseline` | _TBD_ |
| GAIL | `python training_scripts/train_gail.py` | `python eval_agents.py --right gail --left baseline` | _TBD_ |
| Discrete-CrossQ | `python training_scripts/train_crossq.py` | `python eval_agents.py --right crossq --left baseline` | _TBD_ |

You can also pit any two agents against each other, e.g.
`python eval_agents.py --right qrdqn --left ga`.

## Credits

This project is a fork of [David Ha's **slimevolleygym**](https://github.com/hardmaru/slimevolleygym), modernized for [Gymnasium](https://gymnasium.farama.org/) and [stable-baselines3](https://github.com/DLR-RM/stable-baselines3). The original environment, the 2015 baseline agent, and the training tutorials are the work of David Ha, used here under the Apache 2.0 License (see [LICENSE](LICENSE)).
