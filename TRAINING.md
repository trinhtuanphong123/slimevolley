# A Tutorial on Training Self-Play Agents

Here, we provide training examples of self-play methods (genetic algorithm and PPO) and show that self-play can produce agents that defeat the baseline policy without the need to train against it. Before going into self-play, we first go through examples that use standard RL methods (PPO, A2C, DQN, QR-DQN via [stable-baselines3](https://github.com/DLR-RM/stable-baselines3) / [sb3-contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)) to train an agent in the standard single-agent environment, where the agent learns by playing against the “expert” baseline policy from [2015](https://otoro.net/slimevolley/).

This fork extends the original tutorial with several additional training scripts: value-based RL (`train_dqn.py`, `train_qrdqn.py`), A2C (`train_a2c.py`), CMA-ES neuroevolution (`train_cmaes.py`), Fictitious Self-Play (upgraded `train_ppo_selfplay.py`), imitation learning — Behavior Cloning (`train_bc.py`) and GAIL (`train_gail.py`) — and a hand-written Discrete-CrossQ agent (`train_crossq.py`). Each is summarized below.

> **Note (modernized fork):** the training scripts now use stable-baselines3 (`PPO`) on Gymnasium rather than the old TensorFlow `stable-baselines` (`PPO1`). The `PPO1` hyperparameters map to SB3 `PPO` as follows: `timesteps_per_actorbatch`→`n_steps`, `optim_epochs`→`n_epochs`, `optim_stepsize`→`learning_rate`, `optim_batchsize`→`batch_size`, `lam`→`gae_lambda`, `entcoeff`→`ent_coef`, `clip_param`→`clip_range`. Multi-worker training (formerly MPI) now uses SB3's `SubprocVecEnv`.

## SlimeVolley-v0: State Observation Environment

<p align="left">
  <img width="100%" src="https://otoro.net/img/slimegym/state.gif"></img>
</p>

We will first train agents to play Slime Volleyball using state observations (SlimeVolley-v0) and discuss various methods for training agents via self-play. First, we would like to measure the performance of agents trained to play directly in the single-agent environment against the built-in opponent that is controlled by the baseline policy.

## PPO Example: Train directly against baseline policy

In this first [example](training_scripts/train_ppo.py), we run stable-baseline's PPO implementation to train an agent to play `SlimeVolley-v0`. In this environment, the agent will play against the built-in baseline policy.

To get a sense of the sample efficiency of the standard [PPO algorithm](https://arxiv.org/abs/1707.06347) for this task, below are results from running a single-thread PPO trainer (see [code](training_scripts/train_ppo.py)) 17 times with different initial random seeds. The hyperparameters used are roughly the same as the ones in the [stable-baselines](https://github.com/hill-a/stable-baselines) examples chosen for mujoco environments. Training stops when the policy evaluated 1000 times achieves a mean score above zero versus the baseline policy inside the environment.

![ppo_training](figure/ppo_results.svg)

Out of 17 trials with different initial random seeds, the best one solved the task in 1.274M timesteps, and the median number of timesteps is 2.998M. On a single CPU machine, the wall clock speed to train 1M steps is roughly 1 hour, so we can expect to see the agent learning a reasonable policy after a few hours of training. It is interesting to note that some trials took PPO a long time to learn a reasonable strategy, and it could be due to the fact that we are training a randomly initialized network that knows nothing about Slime Volleyball, against an expert player right at the beginning. It's like an infant learning to play volleyball against an Olympic gold medalist. Here, our agent will likely receive the lowest possible score all the time regardless of any small improvement, making it difficult to learn from constant failure. That PPO still manages to eventually find a good policy is a testament of how good it is. This is an important point that we will revisit.

In addition to sample efficiency, we want to know what the best possible performance we can get out of PPO. We ran multi-processor PPO (see [code](training_scripts/train_ppo_vec.py)) on a 96-core CPU machine for a while and achieved an average score of 1.377 ± 1.133 over 1000 trials. The highest possible score is 5.0.

<p align="left">
  <img width="50%" src="figure/mpi_ppo_results.svg"></img>
  <br/><i>Training multi-processor version of PPO. Optimized for wall clock over sample efficiency.</i>
</p>

While PPO trained an agent to play Slime Volleyball against an expert baseline policy, it is of no surprise that, given enough training, it can eventually defeat the baseline policy consistently. We want to see if methods trained with self-play, *without* access to an expert baseline policy, are good enough to consistently beat the baseline policy. Afterall, the baseline policy was also originally trained using [self-play](https://blog.otoro.net/2015/03/28/neural-slime-volleyball/) in 2015. We can also investigate whether the PPO method trained against the baseline policy overfits to that particular agent.

## Other Single-Agent RL Algorithms

PPO is not the only option for training directly against the baseline. This fork adds a few more stable-baselines3 / sb3-contrib training scripts, all following the same "train against the built-in opponent" setup:

- **A2C** ([`train_a2c.py`](training_scripts/train_a2c.py)) — a lightweight synchronous actor-critic. Like PPO it works directly with the env's native `MultiBinary(3)` action space.
- **DQN** ([`train_dqn.py`](training_scripts/train_dqn.py)) and **QR-DQN** ([`train_qrdqn.py`](training_scripts/train_qrdqn.py)) — value-based methods. These require a *discrete* action space, so they wrap the env with `DiscreteActionWrapper`, which exposes the three buttons as a single `Discrete(6)` action and maps each index back to a button triplet via `SlimeVolleyEnv.action_table`. QR-DQN is the distributional variant of DQN and is usually more stable / sample-efficient.

```
python training_scripts/train_a2c.py     # A2C
python training_scripts/train_dqn.py      # DQN   (Discrete(6) via wrapper)
python training_scripts/train_qrdqn.py    # QR-DQN (sb3-contrib)
```

Each script is configured as a quick smoke test by default (`TOTAL_TIMESTEPS = 10_000`); raise it (a few million steps) for real training. The resulting checkpoints can be evaluated with `eval_agents.py` (`--right a2c`, `--right qrdqn`, ...).

# Self-Play Methods

We have shown that standard RL algorithms can defeat the baseline policy in SlimeVolley-v0 by simply training agents to play from scratch directly against the built-in opponent. But what if we didn't have an expert opponent to begin with to learn from? With self-play, we train agents to play against a version of itself (either a past version for the case of PPO, or a sibling in the case of a genetic algorithm (GA)), so they can become incrementally better players over time. We also want to measure the performance of agents trained using self-play against agents trained against the expert.

## Self-Play via Genetic Algorithm

While self-play has gained popularity in Deep RL, it has actually been around for decades in genetic algorithms (see references below) in the evolutionary computing literature. It is also really easy to implement–our [example](training_scripts/train_ga_selfplay.py) consists of a dozen or so lines of code that implements it.

For demonstration purposes, we are going to use the simplest version of tournament selection GA, without any bells and whistles. It is even simpler than the genetic algorithm in [2015](https://blog.otoro.net/2015/03/28/neural-slime-volleyball/) that trained the baseline policy.

Tournament Selection by Genetic Algorithm:
```
Create a population of agents with random initial parameters.
Play a total of N games. For each game:
  Randomly choose two agents in the population and have them play against each other.
  If the game is tied, add a bit of noise to the second agent's parameters.
  Otherwise, replace the loser with a clone of the winner, and add a bit of noise to the clone.
```

In Python pseudocode:
```python
# param_count is the number of weight parameters in the neural net agent
population = np.random.normal(size=(population_size, param_count))

epsilon = 0.1 # small amount of gaussian noise to be added to weights

for tournament in range(total_tournaments):

  # randomly choose two different agents in the population
  m, n = np.random.choice(population_size, 2, replace=False)

  policy1.set_model_params(population[m])
  policy2.set_model_params(population[n])

  # tournament between the mth and nth member of the population
  score = rollout(env, policy1, policy2)

  # if score is positive, it means policy1 won.
  if score == 0: # if the game is tied, add noise to one of the agents.
    population[n] += np.random.normal(size=param_count) * epsilon
  if score > 0: # erase the loser, set it to the winner and add some noise
    population[n] = population[m] + np.random.normal(size=param_count) * epsilon
  if score < 0:
    population[m] = population[n] + np.random.normal(size=param_count) * epsilon
```

In the actual [code](training_scripts/train_ga_selfplay.py), we track how many generations an agent has survived for (e.g. its evolutionary lineage), as a proxy for how good it is within the population without actually computing who is best to save time.

We ran this code for 500,000 tournaments on a single CPU which took only a few hours. Due to the simplicity of this method, the wall clock time per step is surprisingly fast compared to RL or even other ES algorithms. As a challenge, you may want to try implementing an asynchronous parallel processing version of this algorithm for performance.

After 500K games, the agent in the population that had the longest evolutionary lineage is used as a proxy for the best agent in the population. It played against the original baseline policy for the first time, and achieved an average score of 0.353 ± 0.728 over 1000 episodes. While it underperformed PPO which trained directly against the baseline policy, we notice when we evaluated self-play GA against PPO and measured the agents' performance head on, the GA completely dominated the PPO agent, suggesting that the earlier agents had somewhat overfit to a particular opponent's playing style.

We also logged the historical agent parameters during the tournament selection process, and evaluated each of them against the baseline policy afterwards to get a sense of the improvement over time:

![self_play_ga_training](figure/ga_results.svg)

**References**

*Blickle and Thiele, [A comparison of selection schemes used in evolutionary algorithms](https://pdfs.semanticscholar.org/a553/2dda955228ea44e2d224c6b42916959705b1.pdf), Evolutionary Computation, 1996.*

*Miller and Goldberg, [Genetic algorithms, tournament selection, and the effects of noise](https://pdfs.semanticscholar.org/df6e/e94e2cf14c38e9cff4d2446a50db0aedd4ca.pdf), Complex Systems, 1995.*

## Neuroevolution via CMA-ES

The tournament GA above is a mutation-only evolutionary method. A natural point of comparison is [CMA-ES](https://arxiv.org/abs/1604.00772) (Covariance Matrix Adaptation Evolution Strategy), which optimises the *same* 273-parameter policy but adapts a full search distribution (mean + covariance) each generation, and usually converges more reliably on smooth, low-dimensional objectives.

[`train_cmaes.py`](training_scripts/train_cmaes.py) optimises the policy to maximise the average game score against the built-in baseline (a clean, fixed objective, unlike the GA's self-play tournaments — so the number is directly comparable to the "vs baseline" column of the results table). It saves the best individual as JSON in the **same format as the GA** (`[params, score]`), so the two are interchangeable at evaluation time:

```
python training_scripts/train_cmaes.py
python eval_agents.py --right ga --rightpath zoo/cmaes/cmaes.json --left baseline
```

Because CMA-ES and the GA share the `slimevolleylite` policy architecture, this makes it easy to compare an adaptive evolution strategy against the simple tournament GA on identical footing. (`train_cmaes.py` uses [`cma`](https://github.com/CMA-ES/pycma); it is installed with `slimevolleygym[training]`.)

## Self-Play via PPO

Reinforcement learning can also incorporate self-play, by incorporating in the environment an earlier version of the agent, allowing the agent to continually learn to improve against itself. This approach also leads to a natural curriculum that adapts to the agent's current abilities, because unlike starting out against an expert opponent, here, the level of difficulty will be on par with the agent. An outline of a self-play algorithm for RL:

```text
Champion List:
Initially, this list contains a random policy agent.

Environment:
At the beginning of each episode, load the most recent agent archived in the Champion List.
Set this agent to be the Opponent.

Agent:
Trains inside the Environment against the Opponent with our choice of RL method.
Once the performance exceeds some threshold, checkpoint the agent into the Champion List.
```

There are a few ways we can implement this algorithm. We can wrap the multi-agent loop in a new gym environment, and train the agent in the new environment. Alternatively, an easier way is to directly replace the `policy` object in the `SlimeVolley-v0` environment with previous checkpointed PPO agents (see [code](training_scripts/train_ppo_selfplay.py)). In our example, the current PPO agent must achieve an average score above 0.5 against the previous champion in order to become the next champion. After running the self-play code, the training converged at around 140 generations (it takes a long time after that to produce the next Champion). The most recent champion is then evaluated for the first time against the baseline policy achieving an average score of -0.371 ± 1.085 over 1000 episodes. We also logged all previous Champion policies and evaluated those as well against the baseline policy to retroactively measure its training progress:

![self_play_ppo_training](figure/sp_results.svg)

Note that Bansal et al. (see References below) discuss alternate ways to sample from the history of archived agents, since always setting the opponent to the *most recent* champion may lead to the agent specializing at playing against its own latest policy (and cycling between strategies). This may explain the fluctuations observed in the performance chart.

**Fictitious Self-Play (implemented in this fork).** Rather than leaving this as an exercise, [`train_ppo_selfplay.py`](training_scripts/train_ppo_selfplay.py) now samples the opponent from the *whole pool* of archived champions each episode: the newest champion with probability `OPPONENT_LATEST_PROB` (default 0.5), otherwise one drawn uniformly from the pool. This is a lightweight form of Fictitious Self-Play (FSP) and tends to produce a more robust policy that is less prone to overfitting to — or cycling against — any single opponent. Loaded opponents are cached to keep re-sampling cheap. Setting `OPPONENT_LATEST_PROB = 1.0` recovers the original "always latest" behaviour. A natural next step is Prioritized FSP (weighting the sampling toward opponents the agent currently struggles against).

**References**

Bansal et al., [Emergent complexity via multi-agent competition](https://arxiv.org/abs/1710.03748), ICLR, 2018.

## Results Summary

Table of average scores of various methods discussed versus the default baseline policy ([1000 episodes](eval_agents.py)):

|Method|Average Score
|---|---|
|Maximum Possible Score|5.0
|PPO | 1.377 ± 1.133
|GA (Self-Play) | 0.353 ± 0.728
|PPO (Self-Play) | -0.371 ± 1.085
|Random Policy | -4.866 ± 0.372

Table of average scores of the discussed approaches versus each other ([1000 episodes](eval_agents.py)):

|Method|PPO|GA<br/>(Self-Play) |PPO<br/>(Self-Play)
|---|---|---|---|
|PPO | — | -3.128 ± 1.509 | -0.119 ± 1.4
|GA<br/>(Self-Play) | 3.128 ± 1.509 | —  | 0.42 ± 0.717
|PPO<br/>(Self-Play) | 0.119 ± 1.46 | -0.420 ± 0.717 | —

In the above table, the score represents the agent under the Method column playing against the Method in the top row. While we saw earlier that the simple GA didn't perform as well as methods that trained against the baseline policy, the GA ended up defeating all other approaches, and also completely dominated PPO. Performing well against one opponent may not necessarily transfer to other opponents.

The numbers above are from the original tutorial. The additional agents introduced in this fork (A2C, DQN, QR-DQN, CMA-ES, Behavior Cloning) can be trained with their respective scripts and dropped straight into `eval_agents.py` to extend these tables — e.g. `python eval_agents.py --right qrdqn --left ga`.

# Imitation Learning

So far every method learned a policy from *reward* (RL) or from *game outcomes* (evolution). A different paradigm is imitation learning: learn to reproduce the behaviour of a demonstrator directly, from examples of what it did.

## Behavior Cloning

Behavior Cloning (BC) is the simplest imitation method: collect `(observation, action)` pairs from a demonstrator and train a network to predict the action from the observation — plain supervised learning. [`train_bc.py`](training_scripts/train_bc.py) uses the built-in **baseline policy** as the demonstrator, records its play, and fits a small MLP ([`slimevolleygym.bc.BCPolicyNet`](slimevolleygym/bc.py)). Since the action space is `MultiBinary(3)` (three independent buttons), this is multi-label binary classification trained with binary cross-entropy.

```
python training_scripts/train_bc.py
python eval_agents.py --right bc --left baseline
```

One caveat worth understanding: the baseline is a small *recurrent* network, whereas the BC network is memoryless (it sees only the current observation). A memoryless MLP can therefore only *approximate* the baseline, and BC also suffers from the usual distribution-shift problem (small errors compound once the agent drifts into states the demonstrator rarely visited). BC here is best viewed as a demonstration of the imitation pipeline and a warm-start; for a stronger imitator one can gather demonstrations from a better agent, add recurrence, or follow BC with RL fine-tuning.

## Adversarial Imitation (GAIL)

BC learns from expert actions in isolation and suffers from distribution shift. [GAIL](https://arxiv.org/abs/1606.03476) (Generative Adversarial Imitation Learning) instead trains the agent to make its *whole trajectory distribution* indistinguishable from the expert's, via a GAN-style setup:

- **Generator:** an SB3 PPO agent playing the game.
- **Discriminator:** a small network `D(state, action)` trained to tell expert (baseline) transitions from the agent's transitions.
- The environment reward is **replaced** by an imitation reward `r(s, a) = -log D(s, a)` — the agent is rewarded for producing transitions the discriminator mistakes for the expert's. Training alternates between PPO rollouts and discriminator updates.

The popular [`imitation`](https://github.com/HumanCompatibleAI/imitation) library pins older `gymnasium` (0.29.x) / `stable-baselines3` (2.2.x), which would downgrade this project's `gymnasium>=1.3` / `SB3>=2.9` baseline and break the env. So rather than depend on it, [`train_gail.py`](training_scripts/train_gail.py) implements a small **self-contained GAIL from scratch** (PPO generator + a PyTorch discriminator reward wrapper + an update callback), adding no conflicting dependencies. The result is an ordinary PPO model, so it evaluates through the normal PPO path:

```
python training_scripts/train_gail.py
python eval_agents.py --right gail --left baseline
```

Because the reward wrapper shares a live discriminator with the training callback, GAIL here runs in a single process (no `SubprocVecEnv`).

# Advanced Off-Policy RL: Discrete-CrossQ

The methods above mostly wire up existing library algorithms. This section is a
from-scratch implementation of a recent research algorithm, adapted to
SlimeVolley's discrete actions — a good base for deeper experiments (e.g. a
thesis).

[**CrossQ**](https://arxiv.org/abs/1902.05605) (Bhatt et al., ICLR 2024) is an
off-policy actor-critic that reaches SAC-level (or better) sample efficiency at a
low update-to-data ratio of 1, by two changes to the critic instead of the usual
bias-reduction machinery:

1. **No target network.** The TD target is computed from the *same* critic.
2. **BatchRenorm in the critic**, combined with a **cross-batch** forward pass:
   the current and next states are concatenated and pushed through the critic in
   one go, so the normalization statistics are shared and consistent between
   `Q(s)` and the bootstrap `Q(s')`.

It also uses a wider critic and a low Adam `beta1`. CrossQ's official form (and
sb3-contrib's `CrossQ`) is **continuous-only**, so to use it on SlimeVolley we
combine it with **Discrete SAC** ([Christodoulou 2019](https://arxiv.org/abs/1910.07207)):
the critic outputs a Q-value per action, and the value/actor/temperature losses
are computed as **analytic expectations** over the finite action set (no action
sampling). Action space is `Discrete(8)` (all 2³ button combinations).

The implementation lives in [`slimevolleygym/crossq/`](slimevolleygym/crossq/)
(adapter, BatchRenorm twin critic, categorical actor, replay buffer, agent) with
the update rule in `agent.py`. One subtlety dominates correctness: **BatchRenorm
mode must be consistent** between computing the TD target and the actor's Q. The
implementation keeps the critic in train mode and lets the actor loss **reuse the
`Q(s)` already produced by the cross-batch forward** (detached), so the BatchRenorm
running statistics update exactly once per step — the most common bug when
removing the target network.

**Milestone A** (implemented) trains Discrete-CrossQ directly against the built-in
baseline:

```
python training_scripts/train_crossq.py
```

The script ships with a fast smoke configuration; for a real run use the medium
budget in [`configs/crossq_medium.yaml`](configs/crossq_medium.yaml)
(`total_steps ≈ 1M`, `learning_starts = 10_000`, `buffer_size = 500_000`, and a
wider critic if compute allows). Evaluate the saved agent like any other:

```
python eval_agents.py --right crossq --left baseline
```

Planned follow-up milestones (not yet implemented) make this a fuller study:
**B** — ablation (full CrossQ vs no-BatchRenorm vs re-added target network) to
isolate what BatchRenorm buys; **C/D** — self-play with a Prioritized Fictitious
Self-Play opponent pool and internal Elo; **E** — multi-seed report (mean ± std).

> ⚠️ The "medium" hyperparameters (critic width, `beta1`, BatchRenorm warmup)
> mirror the CrossQ playbook and should be re-checked against the paper before
> being cited in a report.

# Pixel Observation Environment

Training an agent to play Slime Volleyball only from pixel observations is more challenging–not only does the agent need to work with a much larger observation space, it also needs to learn to infer important information such as velocities that are not explicitly provided. We approach this problem by taking advantage of the vast existing work in Deep RL that focused on training agents to play Atari games from pixels, and created the pixel version of the environment that looks and feels like an Atari gym environment. As an added bonus, we can use the same hyper parameters for existing methods that were already tuned for Atari games, without the need to perform hyper parameter search from scratch.

## Pixel Observation PPO

The PPO implementation in stable-baselines3 includes a CNN Policy for working with pixel observations. The standard pre-processing for Atari RL agents is to first convert each RGB frame into grayscale, resize them to 84x84 pixels, and consecutive 4 frames are stacked together as one observation so local temporal information could be inferred.

<p align="left">
  <img width="50%" src="https://media.giphy.com/media/W3NItV6PINmbgUFKPf/giphy.gif"></img>
  <br/><i>PPO trained to play from pixels using hyperparameters and settings (e.g. 4-frame stacking) pre-tuned for Atari.</i>
</p>

Although not required, we did find that it was easier to train the pixel observation version of the PPO agent using a reward function that incorporated a small survival reward to facilitate early learning. This can be incorporated by applying the wrapper `SurvivalRewardEnv` over the original environment (before the Atari pre-processing), or simply make the environment using the registered env ID `SlimeVolleySurvivalNoFrameskip-v0` (refer to [code](training_scripts/train_ppo_pixel.py)).

The agent is evaluated in the original environment without the extra survival bonus rewards. The best PPO agent (using pixel observations) achieved a score of 0.435 ± 0.961 versus the baseline policy (using state observations).

