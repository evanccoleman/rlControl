"""What doing nothing scores on the docking task, on the study's 100 test episodes (seed 10,000), velocity hidden.

    python study/paper/passive_policies.py [REPO]

Three policies that use no observation: zero thrust, uniform random thrust, and full thrust straight out (away from
the target, which needs the true state and is here only as the upper bound on "leave as fast as possible").
They are there for comparison with the agents trained on position fixes alone, which never dock (their returns
are in the output of tables.py): do those agents do better or worse than doing nothing?
REPO is the repository folder; it defaults to the one this file is in.
"""
import os
import sys

import numpy as np

REPO = (os.path.abspath(sys.argv[1]) if len(sys.argv) > 1
        else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
os.chdir(REPO)
from envs.environments import create_env, DOCKING_ENV  # noqa: E402


def run(policy):
    env = create_env(env_type=DOCKING_ENV, quiet=True, pomdp_type="remove_velocity", prev_action=False)
    rng = np.random.default_rng(0)
    env.reset(seed=10_000)
    returns, lengths, ends, far = [], [], [], []
    for _ in range(100):
        obs, info = env.reset()
        total, steps, done = 0.0, 0, False
        while not done:
            if policy == "zero thrust":
                action = np.zeros(3, dtype=np.float32)
            elif policy == "random thrust":
                action = rng.uniform(-1, 1, size=3).astype(np.float32)
            else:                                           # full thrust away from the target
                r = np.asarray(info["state"][:3], dtype=float)
                action = (r / max(np.linalg.norm(r), 1e-9)).astype(np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            steps += 1
            done = terminated or truncated
        returns.append(total), lengths.append(steps), ends.append(info["outcome"]["status"])
        far.append(float(np.linalg.norm(info["state"][:3])))
    share = {s: ends.count(s) / 100 for s in sorted(set(ends))}
    print(f"  {policy:<34} return {np.mean(returns):7.1f}   episode length {np.mean(lengths):5.0f} of 500   ends: {share}   "
          f"final distance, median {np.median(far):5.0f} m")


print("== policies that use no observation, on the 100 test episodes (published reward) ==")
for policy in ("zero thrust", "random thrust", "full thrust away from the target"):
    run(policy)
