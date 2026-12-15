"""What the agent is shown on HalfCheetah with velocities removed, and what a difference of two frames recovers.

    python study/paper/halfcheetah_frame_differences.py [REPO]

Builds the two HalfCheetah conditions through the repo's own create_env, drives both with the same random
actions from the same reset, and compares what each returns with MuJoCo's own qpos and qvel.
"""
import os
import sys

import numpy as np

REPO = (os.path.abspath(sys.argv[1]) if len(sys.argv) > 1
        else os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
os.chdir(REPO)
from envs.environments import create_env  # noqa: E402

full = create_env("HalfCheetah-v5", quiet=True)
part = create_env("HalfCheetah-v5", quiet=True, pomdp_type="remove_velocity")
print("observation sizes: full", full.observation_space.shape, " velocities removed", part.observation_space.shape)
dt = float(full.unwrapped.dt)
print(f"time per environment step: {dt} s ({full.unwrapped.frame_skip} simulator steps of {full.unwrapped.model.opt.timestep} s)")

rng = np.random.default_rng(0)
same_part, same_pos, same_vel = True, True, True
P, V = [], []                                   # shown positions and MuJoCo's velocities, per step
for episode in range(5):
    of, _ = full.reset(seed=1000 + episode)
    op, _ = part.reset(seed=1000 + episode)
    for step in range(1000):
        a = rng.uniform(-1, 1, size=full.action_space.shape).astype(np.float32)
        of, *_ = full.step(a)
        op, *_ = part.step(a)
        qpos, qvel = full.unwrapped.data.qpos.copy(), full.unwrapped.data.qvel.copy()
        same_part &= bool(np.allclose(op, of[:8], atol=1e-6))
        same_pos &= bool(np.allclose(of[:8], qpos[1:], atol=1e-6))
        same_vel &= bool(np.allclose(of[8:], qvel, atol=1e-6))
        P.append((episode, op.astype(float)))
        V.append(qvel)
print("velocities-removed observation = first 8 entries of the full one:", same_part)
print("those 8 entries = qpos[1:] (torso height, torso pitch, six joint angles; forward position x is not shown):", same_pos)
print("the 9 removed entries = qvel (forward speed, then the rates of those eight):", same_vel)

ep = np.array([e for e, _ in P])
pos = np.array([p for _, p in P])
vel = np.array(V)
ok = ep[1:] == ep[:-1]                           # consecutive steps of one episode
diff = (pos[1:] - pos[:-1])[ok] / dt             # what two frames give
now = vel[1:][ok][:, 1:]                         # the eight rates at the later frame
mid = 0.5 * (vel[1:] + vel[:-1])[ok][:, 1:]      # their average over the step, by the two ends
names = ["torso height", "torso pitch", "back thigh", "back shin", "back foot", "front thigh", "front shin", "front foot"]
print("\ndifference of two shown frames / dt, against the removed rate at the later frame (random actions, 4,995 pairs):")
for j, name in enumerate(names):
    r = np.corrcoef(diff[:, j], now[:, j])[0, 1]
    rmse = np.sqrt(np.mean((diff[:, j] - now[:, j]) ** 2))
    print(f"  {name:<13} correlation {r:5.2f}   rms error {rmse:6.2f}   rms of the rate itself {np.sqrt(np.mean(now[:, j] ** 2)):6.2f}")
r_all = np.corrcoef(diff.ravel(), now.ravel())[0, 1]
r_mid = np.corrcoef(diff.ravel(), mid.ravel())[0, 1]
print(f"  all eight together: correlation {r_all:.3f} with the rate at the later frame, {r_mid:.3f} with the mean of the two ends")
unexplained = np.mean((diff - now) ** 2) / np.mean(now ** 2)
print(f"  share of the rates' mean square not given by the difference: {unexplained:.1%}")
print("\nforward speed (qvel[0]): its position x is not in either observation, so no difference of shown frames gives it.")
print(f"  forward speed under these random actions: mean {vel[:, 0].mean():+.2f}, sd {vel[:, 0].std():.2f} m/s")
