"""Save reference trajectories from AFRL's Docking-v0 simulator, for testing docking_env.py.

Run once in an environment that has safe-autonomy-sims (Python 3.10 only):

    python make_afrl_reference.py afrl_docking_reference.npz

It applies random thrust for 300 one-second steps in each of 5 runs and stores the simulator's
own double-precision states. `python docking_env.py --afrl afrl_docking_reference.npz` then
replays the same thrust through cw_matrices at AFRL's mass and mean motion, with no need for
the package.
"""
import sys

import gymnasium
import numpy as np
import safe_autonomy_sims.gym  # noqa: F401  (registers Docking-v0)

RUNS, STEPS = 5, 300
MASS, MEAN_MOTION = 12.0, 0.001027   # Docking-v0's deputy mass (kg) and mean motion (rad/s)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "afrl_docking_reference.npz"
    # Docking-v0 cuts an episode once the speed limit has been exceeded for long enough. That is a
    # rule of the task, not of the simulator, so it is switched off to keep full-length runs.
    env = gymnasium.make("Docking-v0", max_v_violation=10**9)
    rng = np.random.default_rng(0)
    states, forces = np.zeros((RUNS, STEPS + 1, 6)), np.zeros((RUNS, STEPS, 3))
    for run in range(RUNS):
        env.reset(seed=run)
        deputy = env.unwrapped.deputy
        dynamics = getattr(deputy, "dynamics", None)
        for name, expected in (("m", MASS), ("n", MEAN_MOTION)):
            found = getattr(dynamics, name, getattr(deputy, name, None))
            if found is not None:
                assert abs(float(found) - expected) < 1e-12, f"package {name} = {found}, expected {expected}"
        states[run, 0] = deputy.state
        for k in range(STEPS):
            f = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)   # newtons; the action space is float32
            _, _, terminated, truncated, _ = env.step(f)
            assert not (terminated or truncated), "episode ended early; change the seed"
            forces[run, k] = f.astype(np.float64)
            states[run, k + 1] = env.unwrapped.deputy.state
    np.savez(out, states=states, forces=forces, mass=MASS, n=MEAN_MOTION, dt=1.0,
             source="safe-autonomy-sims 4.2.3 Docking-v0, deputy.state after each env.step")
    print(f"saved {RUNS} runs of {STEPS} steps to {out}; start distances "
          + ", ".join(f"{np.linalg.norm(s[0, :3]):.0f} m" for s in states))


if __name__ == "__main__":
    main()
