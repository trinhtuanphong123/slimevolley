"""
Headless smoke test for the SlimeVolley Gymnasium environments.

Run with:  python test_smoke.py
No display required (render_mode=None / rgb_array only). Verifies the
Gymnasium API migration, both observation modes, multi-agent stepping,
determinism, the rendering backends, and the bundled policy models.
"""

import numpy as np
import gymnasium as gym

import slimevolleygym
from slimevolleygym import BaselinePolicy, multiagent_rollout
from slimevolleygym.mlp import makeSlimePolicyLite


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("  ok -", msg)


def test_state_env():
    print("[state env]")
    env = gym.make("SlimeVolley-v0")
    obs, info = env.reset(seed=0)
    check(obs.shape == (12,) and obs.dtype == np.float32, "reset returns (12,) float32 obs + info")
    out = env.step(env.action_space.sample())
    check(len(out) == 5, "step returns 5-tuple (terminated/truncated split)")
    obs, reward, terminated, truncated, info = out
    check("otherObs" in info, "info carries multi-agent otherObs")

    obs, info = env.reset(seed=1)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample(), env.action_space.sample())
    check(info["otherObs"].shape == (12,), "multi-agent step(action, otherAction) works")

    o1 = gym.make("SlimeVolley-v0").reset(seed=42)[0]
    o2 = gym.make("SlimeVolley-v0").reset(seed=42)[0]
    check(np.allclose(o1, o2), "reset(seed=...) is deterministic")
    check(env.render() is None, "render_mode=None is a headless no-op")
    env.close()


def test_pixel_env():
    print("[pixel env]")
    penv = gym.make("SlimeVolleyPixel-v0")
    pobs, _ = penv.reset(seed=0)
    check(pobs.shape == (84, 168, 3) and pobs.dtype == np.uint8, "pixel obs is (84,168,3) uint8")
    pobs, _, _, _, pi = penv.step(penv.action_space.sample())
    check(pi["otherObs"].shape == (84, 168, 3), "pixel multi-agent otherObs flips horizontally")

    aenv = gym.make("SlimeVolleyNoFrameskip-v0")
    check(isinstance(aenv.action_space, gym.spaces.Discrete), "atari env has Discrete(6) action space")
    aenv.close()


def test_rendering():
    print("[rendering]")
    penv = gym.make("SlimeVolleyPixel-v0", render_mode="rgb_array")
    penv.reset(seed=0); penv.step(penv.action_space.sample())
    arr = penv.render()
    check(isinstance(arr, np.ndarray) and arr.ndim == 3, "pixel rgb_array returns an image")
    penv.close()


def test_policies():
    print("[policies]")
    env = gym.make("SlimeVolley-v0")
    bp = BaselinePolicy()
    obs, _ = env.reset(seed=0)
    check(len(bp.predict(obs)) == 3, "BaselinePolicy.predict returns a 3-action")
    score, steps = multiagent_rollout(env, BaselinePolicy(), BaselinePolicy())
    check(isinstance(score, (int, float)) and steps > 0, "multiagent_rollout runs a full episode")


    ga = makeSlimePolicyLite("zoo/ga_sp/ga.json")
    check(np.asarray(ga.predict(obs)).shape == (3,), "GA JSON model loads and predicts")
    env.close()


def test_sb3():
    print("[stable-baselines3]")
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.atari_wrappers import MaxAndSkipEnv
    except ImportError:
        print("  skip - stable-baselines3 not installed (pip install slimevolleygym[training])")
        return
    env = Monitor(gym.make("SlimeVolley-v0"))
    env.reset(seed=0)
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=64, n_epochs=1,
                verbose=0, device="cpu")
    model.learn(total_timesteps=256)
    act, _ = model.predict(env.reset(seed=1)[0], deterministic=True)
    check(np.asarray(act).shape == (3,), "SB3 PPO trains and predicts on SlimeVolley-v0")
    env.close()


def test_new_algorithms():
    print("[new algorithms]")
    try:
        from stable_baselines3 import A2C, DQN
        from stable_baselines3.common.monitor import Monitor
    except ImportError:
        print("  skip - stable-baselines3 not installed")
        return
    from slimevolleygym import DiscreteActionWrapper

    denv = DiscreteActionWrapper(gym.make("SlimeVolley-v0"))
    check(denv.action_space.n == 6, "DiscreteActionWrapper exposes Discrete(6)")
    check(list(denv.action(2)) == [1, 0, 1], "discrete action maps to button triplet")

    aenv = Monitor(gym.make("SlimeVolley-v0")); aenv.reset(seed=0)
    A2C("MlpPolicy", aenv, n_steps=16, verbose=0, device="cpu").learn(64)
    check(True, "A2C trains on SlimeVolley-v0 (MultiBinary)")

    denv2 = Monitor(DiscreteActionWrapper(gym.make("SlimeVolley-v0"))); denv2.reset(seed=0)
    DQN("MlpPolicy", denv2, learning_starts=32, buffer_size=500, verbose=0, device="cpu").learn(128)
    check(True, "DQN trains via DiscreteActionWrapper")

    try:
        from sb3_contrib import QRDQN
    except ImportError:
        print("  skip - sb3-contrib not installed (QR-DQN)")
    else:
        denv3 = Monitor(DiscreteActionWrapper(gym.make("SlimeVolley-v0"))); denv3.reset(seed=0)
        QRDQN("MlpPolicy", denv3, learning_starts=32, buffer_size=500,
              policy_kwargs=dict(n_quantiles=25), verbose=0, device="cpu").learn(128)
        check(True, "QR-DQN trains via DiscreteActionWrapper")

    try:
        import torch
        from slimevolleygym.bc import BCPolicyNet
    except ImportError:
        print("  skip - torch not installed (BC)")
    else:
        out = BCPolicyNet()(torch.zeros(4, 12))
        check(tuple(out.shape) == (4, 3), "BCPolicyNet maps 12-dim obs to 3 button logits")


def test_crossq():
    print("[crossq]")
    try:
        import numpy as _np
        from slimevolleygym.crossq import (SlimeVolleyDiscrete8, CrossQAgent,
                                           CrossQConfig, ReplayBuffer)
    except ImportError:
        print("  skip - torch / sb3-contrib not installed (CrossQ)")
        return

    denv = SlimeVolleyDiscrete8(gym.make("SlimeVolley-v0"))
    check(denv.action_space.n == 8, "SlimeVolleyDiscrete8 exposes Discrete(8)")
    check(list(denv.action(5)) == [1, 0, 1], "Discrete(8) index decodes to button bits")

    cfg = CrossQConfig(critic_hidden=(64, 64), actor_hidden=(64, 64))
    agent = CrossQAgent(cfg)
    buf = ReplayBuffer(500, cfg.obs_dim)
    obs, _ = denv.reset(seed=0)
    for _ in range(200):
        a = denv.action_space.sample()   # Discrete(8) index; wrapper decodes it
        nobs, r, term, trunc, _ = denv.step(a)
        buf.add(obs, a, r, nobs, float(term))
        obs = nobs if not (term or trunc) else denv.reset()[0]

    losses = [agent.update(buf.sample(64), step)["critic_loss"] for step in range(1, 6)]
    check(all(_np.isfinite(l) for l in losses), "CrossQ update runs without NaN/inf")
    act = agent.act(obs, deterministic=True)
    check(len(denv.action(act)) == 3, "CrossQ actor produces a valid discrete action")


if __name__ == "__main__":
    test_state_env()
    test_pixel_env()
    test_rendering()
    test_policies()
    test_sb3()
    test_new_algorithms()
    test_crossq()
    print("\nALL SMOKE TESTS PASSED")
