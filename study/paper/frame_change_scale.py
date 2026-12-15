"""How large the change between two consecutive observations is, against the spread of the observation itself,
on the two tasks that hide the velocity (as the agents are shown them, no change in the fix handed over).

    python study/paper/frame_change_scale.py [REPO]

A stack of frames holds the velocity only as the difference of two of its entries. The ratio printed here is
rms(frame[t] - frame[t-1]) / sd(frame), per observation entry: near 1 the difference is as large as the entries
it is taken from, near 0 it is a small difference of large numbers.

HalfCheetah: 5 episodes of 1,000 steps under uniform random actions (seeds 1000 to 1004).
Docking: the study's 100 test episodes (seed 10,000), once under uniform random thrust and once under the
full-state reference controller, which docks.
"""
import os
import sys

import numpy as np

REPO = (os.path.abspath(sys.argv[1]) if len(sys.argv) > 1
        else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
os.chdir(REPO)
from envs.environments import create_env, DOCKING_ENV  # noqa: E402
from envs.docking_reference import Controller  # noqa: E402


def ratio(frames, episode):
    frames, episode = np.asarray(frames, float), np.asarray(episode)
    same = episode[1:] == episode[:-1]
    step = (frames[1:] - frames[:-1])[same]
    return np.sqrt((step ** 2).mean(0)), frames.std(0), int(same.sum())


def conditioning(frames, episode):
    """Per entry: correlation of a frame with the one before it, and the condition number (1 + rho) / (1 - rho)
    of the 2 x 2 correlation matrix of the pair, which is what a 2-frame stack hands a network for that entry."""
    frames, episode = np.asarray(frames, float), np.asarray(episode)
    same = episode[1:] == episode[:-1]
    now, before = frames[1:][same], frames[:-1][same]
    rho = np.array([np.corrcoef(now[:, j], before[:, j])[0, 1] for j in range(frames.shape[1])])
    return rho, (1 + rho) / (1 - rho)


print("== HalfCheetah, velocities removed, random actions ==")
env = create_env("HalfCheetah-v5", quiet=True, pomdp_type="remove_velocity")
rng = np.random.default_rng(0)
frames, episode = [], []
for ep in range(5):
    obs, _ = env.reset(seed=1000 + ep)
    frames.append(obs), episode.append(ep)
    for _ in range(1000):
        obs, *_ = env.step(rng.uniform(-1, 1, size=env.action_space.shape).astype(np.float32))
        frames.append(obs), episode.append(ep)
step, spread, pairs = ratio(frames, episode)
names = ["torso height", "torso pitch", "back thigh", "back shin", "back foot", "front thigh", "front shin", "front foot"]
for j, name in enumerate(names):
    print(f"  {name:<13} rms change per step {step[j]:6.3f}   sd of the entry {spread[j]:6.3f}   ratio {step[j] / spread[j]:5.2f}")
r = step / spread
print(f"  {pairs} pairs; ratio over the eight entries: lowest {r.min():.2f}, median {np.median(r):.2f}, highest {r.max():.2f}")
hc_ratio = float(np.median(r))
rho, kappa = conditioning(frames, episode)
print("  correlation of an entry with itself one step earlier:", np.round(rho, 3))
print("  condition number of the pair, (1 + rho) / (1 - rho):  ", np.round(kappa, 1),
      f"  six joint angles: {kappa[2:].min():.1f} to {kappa[2:].max():.1f}")

print("\n== Docking, velocity hidden, position fixes alone (entries are metres / 100) ==")
results = {}
for policy in ("random thrust", "reference controller, full state"):
    env = create_env(env_type=DOCKING_ENV, quiet=True, pomdp_type="remove_velocity", prev_action=False)
    assert env.observation_space.shape == (3,), env.observation_space.shape
    sc = env.unwrapped.scenario
    ctrl = Controller(sc, "truth")
    rng = np.random.default_rng(0)
    frames, episode, speed, outcomes = [], [], [], []
    env.reset(seed=10_000)
    for ep in range(100):
        obs, info = env.reset()
        ctrl.reset()
        frames.append(obs), episode.append(ep)
        done = False
        while not done:
            if policy == "random thrust":
                action = rng.uniform(-1, 1, size=3).astype(np.float32)
            else:
                action = ctrl.act(info)
            obs, _, terminated, truncated, info = env.step(action)
            frames.append(obs), episode.append(ep)
            speed.append(float(np.linalg.norm(info["state"][3:6])))
            done = terminated or truncated
        outcomes.append(info["outcome"]["status"])
    step, spread, pairs = ratio(frames, episode)
    r = step / spread
    results[policy] = float(np.median(r))
    ends = ", ".join(f"{s} {outcomes.count(s)}" for s in sorted(set(outcomes)))
    print(f"  {policy}: {pairs} pairs; episodes ended: {ends}")
    print(f"    rms change per step {np.round(step, 4)} (x 100 = metres)   sd of the entry {np.round(spread, 3)}")
    print(f"    ratio per entry {np.round(r, 4)}; median {np.median(r):.4f}; speed: mean {np.mean(speed):.2f}, highest {np.max(speed):.2f} m/s")
    rho, kappa = conditioning(frames, episode)
    print(f"    correlation with the entry one step earlier {np.round(rho, 6)}; condition number of the pair {np.round(kappa, 0)}")

print("\n== Side by side: the change between two frames as a share of the frames' own spread ==")
print(f"  HalfCheetah (median of 8 entries, random actions): {hc_ratio:.2f}")
for policy, value in results.items():
    print(f"  docking, {policy}: {value:.4f}   (HalfCheetah's is {hc_ratio / value:.0f} times larger)")
print("  docking with the change in the fix handed over: that entry is the change / 0.5 m, i.e. 200 times its size")
print("  inside a fix entry (metres / 100).")
