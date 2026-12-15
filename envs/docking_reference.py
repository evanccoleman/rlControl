"""Classical reference controllers for docking_env.py, and what they can do with limited memory.

Run from envs/ (or give the path: python envs/docking_reference.py ...).

    python docking_reference.py                        # table by memory class and outage length
    python docking_reference.py --outages 0 8 32 --episodes 500
    python docking_reference.py --crash-rule           # a fast arrival ends the episode as a failure
    python docking_reference.py --demo outage --outage-length 8 --estimator kalman
    python docking_reference.py --check                # batch simulation against the Gymnasium env
    python docking_reference.py --previous-command     # is the previous command a memory?

The controller is one guidance law, a braking curve tracked by a velocity loop. What changes
between rows is the state estimate it is fed, built from noise-free position fixes that outages
blank from time to time:

  full state        the true position and velocity, never blanked: the ceiling
  no memory         the current fix only; without a velocity the law reduces to static feedback,
                    and without a fix it coasts (holding a command would be remembering it).
                    Its laws include thrusting straight away from the target, which the
                    published reward pays better than any of its laws that stay
  k frames          least squares over the valid fixes among the last k steps. With actions, the
                    thrust commanded in between is accounted for; without, it is ignored
  Kalman filter     every fix since the start, dead-reckoned through gaps with the commanded thrust

When a k-frame window holds fewer than two valid fixes it yields no velocity, and the controller
falls back to holding its last command or to coasting. Each cell reports the better of the swept
laws and fallbacks by mean return. These are reference points, not bounds.

"No memory" means the fix alone. The previous command is not part of it: a static function of
the fix and the previous command can write the fix into its command and read it back one step
later (command_as_memory below), which is a memory of one frame. --previous-command shows it.
"""
import argparse
import itertools

import numpy as np

try:                                   # run from envs/, or with envs/ on the path
    from docking_env import Scenario, make_env, outage_schedule
except ImportError:
    try:                               # imported from the repo root as envs.docking_reference
        from envs.docking_env import Scenario, make_env, outage_schedule
    except ImportError:                # run by path where Python leaves the script's folder off its path
        import os
        import sys
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from docking_env import Scenario, make_env, outage_schedule

C = np.hstack([np.eye(3), np.zeros((3, 3))])   # a fix measures position


# ----------------------------------------------------------------------------------------------
# Control laws: command (N, 3) from a state estimate (N, 6)
# ----------------------------------------------------------------------------------------------
def braking_curve(sc, decel=0.5, final_speed=0.08, final_distance=1.5, gain=1.0):
    """Fly at the target along v = sqrt(v_f^2 + 2 a (d - d_f)), with a = decel * full thrust."""
    a_brake = decel * sc.accel

    def law(xhat):
        p, v = xhat[:, :3], xhat[:, 3:]
        d = np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-9)
        wanted = -(p / d) * np.sqrt(final_speed**2 + 2.0 * a_brake * np.maximum(d - final_distance, 0.0))
        return gain * (wanted - v) / (sc.accel * sc.dt)
    return law


def static_feedback(kp):
    return lambda xhat: -kp * xhat[:, :3]


def constant_push(level):
    return lambda xhat: -level * xhat[:, :3] / np.maximum(np.linalg.norm(xhat[:, :3], axis=1, keepdims=True), 1e-9)


def thrust_away(level):
    """Leave: the published reward charges for every step in range and nothing for drifting out."""
    return lambda xhat: level * xhat[:, :3] / np.maximum(np.linalg.norm(xhat[:, :3], axis=1, keepdims=True), 1e-9)


def command_as_memory(sc, decel=0.5, final_speed=0.08, gain=1.0, q=0.02, window=10.0, span=0.9):
    """A static function of (fix, previous command) that has a velocity all the same.

    Pair it with FixAndPreviousCommand. The command is rounded to multiples of q, and the fix,
    modulo `window` metres, is written into the remainder. One step later the remainder is read
    back and differenced with the new fix, and the braking curve gets the velocity it needs.
    """
    curve = braking_curve(sc, decel, final_speed, gain=gain)

    def law(z):
        p, u_prev = z[:, :3], z[:, 3:]
        r = u_prev / q
        written = (r - np.round(r)) / span + 0.5                 # the last fix modulo the window, as a fraction
        moved = (p - window * written + window / 2) % window - window / 2
        v = moved / sc.dt + 0.5 * sc.accel * u_prev * sc.dt
        v = np.where(np.all(u_prev == 0.0, axis=1, keepdims=True), 0.0, v)    # first step: nothing written yet
        c = np.clip(curve(np.hstack([p, v])), -1.0 + q, 1.0 - q)
        return q * np.round(c / q) + q * span * ((p % window) / window - 0.5)
    return law


# ----------------------------------------------------------------------------------------------
# Estimators: update(fix, valid, previous command, true state) -> estimate (N, 6), usable (N,)
# ----------------------------------------------------------------------------------------------
class Truth:
    def __init__(self, sc, episodes):
        pass

    def update(self, y, valid, a_prev, x):
        return x, np.ones(len(x), dtype=bool)


class FixOnly:
    """No memory: the current fix, with the velocity entries left at zero."""

    def __init__(self, sc, episodes):
        pass

    def update(self, y, valid, a_prev, x):
        return np.hstack([y, np.zeros_like(y)]), valid.copy()


class FixAndPreviousCommand:
    """The current fix with the previous command in place of the velocity: what an agent without
    memory would see if the previous action were left in its observation."""

    def __init__(self, sc, episodes):
        pass

    def update(self, y, valid, a_prev, x):
        return np.hstack([y, a_prev]), valid.copy()


class Stack:
    """Least squares over the valid fixes among the last k steps."""

    def __init__(self, sc, episodes, k, use_actions=True):
        self.k, self.use_actions = k, use_actions
        phi = [np.linalg.matrix_power(sc.A, i) for i in range(k)]
        gamma = [np.hstack([phi[i - 1 - j] @ sc.B if j < i else np.zeros((6, 3)) for j in range(k - 1)])
                 for i in range(k)]                                    # effect of the k-1 commands on step i
        self.G = np.stack([C @ phi[i] for i in range(k)])              # (k, 3, 6)
        self.D = np.stack([C @ gamma[i] for i in range(k)])            # (k, 3, 3(k-1))
        self.GtG = np.einsum("iab,iac->ibc", self.G, self.G)           # (k, 6, 6)
        self.phi_last, self.gamma_last = phi[k - 1], gamma[k - 1]
        self.Y, self.W = np.zeros((episodes, k, 3)), np.zeros((episodes, k))
        self.U = np.zeros((episodes, k - 1, 3))

    def update(self, y, valid, a_prev, x):
        self.Y, self.W, self.U = np.roll(self.Y, -1, axis=1), np.roll(self.W, -1, axis=1), np.roll(self.U, -1, axis=1)
        self.Y[:, -1], self.W[:, -1], self.U[:, -1] = y, valid, a_prev
        u = self.U.reshape(len(y), -1) if self.use_actions else np.zeros((len(y), 3 * (self.k - 1)))
        resid = self.Y - np.einsum("iab,nb->nia", self.D, u)
        usable = self.W.sum(axis=1) >= 2
        xhat = np.zeros((len(y), 6))
        if usable.any():
            M = np.einsum("ni,ibc->nbc", self.W[usable], self.GtG)
            rhs = np.einsum("ni,iab,nia->nb", self.W[usable], self.G, resid[usable])
            z = np.linalg.solve(M, rhs[:, :, None])[:, :, 0]
            xhat[usable] = z @ self.phi_last.T + u[usable] @ self.gamma_last.T
        return xhat, usable


class Kalman:
    """Kalman filter on position fixes, coasting through gaps on the commanded thrust."""

    def __init__(self, sc, episodes, fix_sigma=1e-3):
        self.sc = sc
        prior = np.diag([sc.start_distance[1]**2] * 3 + [max(sc.start_speed, 0.1)**2] * 3)
        self.P = np.tile(prior, (episodes, 1, 1))
        self.x = np.zeros((episodes, 6))
        self.R, self.Q = np.eye(3) * fix_sigma**2, np.eye(6) * 1e-12
        self.fixes, self.started = np.zeros(episodes, dtype=int), False

    def update(self, y, valid, a_prev, x):
        A, B = self.sc.A, self.sc.B
        if self.started:
            self.x = self.x @ A.T + a_prev @ B.T
            self.P = A @ self.P @ A.T + self.Q
        self.started = True
        if valid.any():
            P = self.P[valid]
            K = P[:, :, :3] @ np.linalg.inv(P[:, :3, :3] + self.R)
            self.x[valid] += np.einsum("nab,nb->na", K, y[valid] - self.x[valid, :3])
            IKC = np.eye(6) - K @ C
            self.P[valid] = IKC @ P @ IKC.transpose(0, 2, 1) + K @ self.R @ K.transpose(0, 2, 1)
        self.fixes += valid
        return self.x.copy(), self.fixes >= 2


# ----------------------------------------------------------------------------------------------
# Batch simulation
# ----------------------------------------------------------------------------------------------
def simulate(sc, make_estimator, law, fallback="hold", outage_length=0, episodes=300, seed=10_000,
             visible=None, starts=None, schedules=None):
    """Run a batch of episodes. The same seed gives every estimator the same starts and outages."""
    rng = np.random.default_rng(seed)
    x = sc.sample_start(rng, episodes) if starts is None else np.array(starts, dtype=np.float64)
    episodes = len(x)
    if schedules is None:
        schedules = np.stack([outage_schedule(rng, sc.max_steps + 1, outage_length, visible) for _ in range(episodes)])
    est = make_estimator(sc, episodes)
    active = np.ones(episodes, dtype=bool)
    docked, lost, fast, crashed = (np.zeros(episodes, dtype=bool) for _ in range(4))
    steps = np.full(episodes, sc.max_steps)
    ret, dv, blind, a_prev = np.zeros(episodes), np.zeros(episodes), np.zeros(episodes), np.zeros((episodes, 3))
    for t in range(sc.max_steps):
        xhat, usable = est.update(x[:, :3], schedules[:, t], a_prev, x)
        cmd = np.where(usable[:, None], law(xhat), a_prev if fallback == "hold" else 0.0)
        cmd = np.clip(cmd, -1.0, 1.0)
        x_new, reward, ev = sc.advance(x, cmd)
        x = np.where(active[:, None], x_new, x)
        ret += reward * active
        dv += ev["effort"] * sc.accel * sc.dt * active
        blind += (~usable) & active
        fast |= ev["fast"] & active
        done = active & (ev["docked"] | ev["lost"] | ev["crashed"])
        docked |= active & ev["docked"]
        crashed |= active & ev["crashed"]
        lost |= active & ev["lost"] & ~ev["docked"] & ~ev["crashed"]
        steps[done] = t + 1
        active &= ~done
        a_prev = cmd
        if not active.any():
            break
    return dict(docked=docked.mean(), clean=(docked & ~fast).mean(), lost=lost.mean(), fast=fast.mean(),
                crashed=crashed.mean(), timeout=(~docked & ~lost & ~crashed).mean(),
                steps=float(np.median(steps[docked])) if docked.any() else float("nan"),
                dv=dv.mean(), blind=blind.mean(), ret=ret.mean(), final=x, step_counts=steps)


def best(sc, make_estimator, laws, fallbacks, outage_length, episodes):
    runs = []
    for (name, law), fb in itertools.product(laws, fallbacks):
        r = simulate(sc, make_estimator, law, fb, outage_length, episodes)
        r["choice"] = name + (f", {fb} when blind" if len(fallbacks) > 1 else "")
        runs.append(r)
    return max(runs, key=lambda r: r["ret"])


def table(outages, episodes, crash_rule=False):
    sc = Scenario(crash_ends_episode=crash_rule)
    curve = [(f"brake at {d:.0%} thrust, arrive at {v} m/s, gain {g}", braking_curve(sc, d, v, gain=g))
             for d, v, g in itertools.product((0.25, 0.5, 0.75), (0.05, 0.08), (1.0, 0.5))]
    memoryless = curve + [(f"static gain {k}", static_feedback(k)) for k in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)] \
        + [(f"constant push {c}", constant_push(c)) for c in (0.05, 0.2, 1.0)] \
        + [(f"thrust away at {c:.0%}", thrust_away(c)) for c in (0.25, 0.5, 1.0)]
    classes = [("no memory", FixOnly, memoryless, ("coast",))]
    classes += [(f"{k} frames", (lambda s, n, k=k: Stack(s, n, k)), curve, ("hold", "coast")) for k in (2, 4, 8, 16)]
    classes += [("4 frames, no actions", (lambda s, n: Stack(s, n, 4, use_actions=False)), curve, ("hold", "coast")),
                ("Kalman filter", Kalman, curve, ("coast",))]

    def show(label, length, r):
        gap = "none" if length == 0 else f"{length:>2d} steps"
        safety = f"crashed {r['crashed']:.2f} timeout {r['timeout']:.2f}" if crash_rule else f"docked without a fast arrival {r['clean']:.2f}"
        print(f"{label:<21} | outage {gap:>8} | docked {r['docked']:.2f} | {safety} "
              f"| median {r['steps']:>4.0f} steps | delta-v {r['dv']:>5.2f} m/s | blind {r['blind']:>5.1f} steps "
              f"| return {r['ret']:>7.1f} | {r['choice']}")

    rule = "a fast arrival ends the episode as a crash" if crash_rule else "a fast arrival is allowed (SpaceGym's rule)"
    print(f"{episodes} episodes per cell; {rule}; fixes are noise-free; outages blank a quarter of the steps")
    show("full state", 0, best(sc, Truth, curve, ("coast",), 0, episodes))
    for length in outages:
        for label, make, laws, fallbacks in classes:
            show(label, length, best(sc, make, laws, fallbacks, length, episodes))


def previous_command(episodes):
    """Is [fix, previous command] an observation without memory? Static laws on it, velocity hidden."""
    sc = Scenario()
    settings = list(itertools.product((0.25, 0.5, 0.75), (0.05, 0.08), (1.0, 0.5)))
    curve = [braking_curve(sc, d, v, gain=g) for d, v, g in settings]
    fix_only = curve + [static_feedback(k) for k in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)] \
        + [constant_push(c) for c in (0.05, 0.2, 1.0)] + [thrust_away(c) for c in (0.25, 0.5, 1.0)]
    gains = list(itertools.product((1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0),
                                   (-0.99, -0.95, -0.9, -0.7, -0.5, -0.3, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99)))
    linear = [(lambda z, k=k, L=L: -k * z[:, :3] - L * z[:, 3:]) for k, L in gains]
    coded = [command_as_memory(sc, d, v, g) for d, v, g in settings]
    rows = [("the fix alone", FixOnly, fix_only),
            ("fix and previous command, linear law", FixAndPreviousCommand, linear),
            ("fix and previous command, fix written into the command", FixAndPreviousCommand, coded),
            ("2 frames, for comparison", lambda s, n: Stack(s, n, 2), curve)]
    print(f"{episodes} episodes, velocity hidden, no outages; each row is the best of its laws by mean return")
    for label, make, laws in rows:
        r = max((simulate(sc, make, law, "coast", 0, episodes) for law in laws), key=lambda r: r["ret"])
        print(f"{label:<55} | {len(laws):>2d} laws | docked {r['docked']:.2f} | return {r['ret']:>7.1f} "
              f"| median {r['steps']:>4.0f} steps | delta-v {r['dv']:>5.2f} m/s")

    # the linear law u_t = -k p_t - L u_(t-1) without the thrust limit: is any gain pair stable?
    ks, Ls = np.logspace(-5, 2, 71), np.linspace(-0.999, 0.999, 81)
    radius = [np.abs(np.linalg.eigvals(np.block([[sc.A - k * sc.B @ C, -L * sc.B], [-k * C, -L * np.eye(3)]]))).max()
              for k, L in itertools.product(ks, Ls)]
    print(f"linear law without the thrust limit: smallest closed-loop spectral radius over {len(radius)} gain pairs "
          f"{min(radius):.9f}; pairs below 1: {sum(r < 1.0 for r in radius)}")


# ----------------------------------------------------------------------------------------------
# One controller on the Gymnasium environment
# ----------------------------------------------------------------------------------------------
class Controller:
    """Estimator plus law for a single episode of docking_env.make_env(...)."""

    def __init__(self, sc, estimator="kalman", k=4, law=None, fallback="hold"):
        make = {"truth": Truth, "kalman": Kalman, "stack": lambda s, n: Stack(s, n, k)}[estimator]
        self.sc, self.make, self.fallback = sc, make, fallback
        self.law = law or braking_curve(sc)

    def reset(self):
        self.est, self.a_prev = self.make(self.sc, 1), np.zeros((1, 3))

    def act(self, info):
        """Uses the double-precision truth in `info` for the fix, so runs match the batch simulation."""
        x = info["state"][None, :]
        xhat, usable = self.est.update(x[:, :3], np.array([info.get("valid", True)]), self.a_prev, x)
        cmd = self.law(xhat) if usable[0] else (self.a_prev if self.fallback == "hold" else np.zeros((1, 3)))
        self.a_prev = np.clip(cmd, -1.0, 1.0)
        return self.a_prev[0].astype(np.float32)


def run_env(condition, outage_length, estimator, k, episodes, seed=0, law=None, fallback="hold"):
    env = make_env(condition, outage_length=outage_length)
    sc = env.unwrapped.scenario
    ctrl, outcomes, starts, schedules = Controller(sc, estimator, k, law, fallback), [], [], []
    for ep in range(episodes):
        _, info = env.reset(seed=seed + ep)
        ctrl.reset()
        starts.append(info["state"].copy())
        schedules.append(getattr(env, "_valid", np.ones(sc.max_steps + 1, dtype=bool)).copy())
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(ctrl.act(info))
            done = terminated or truncated
        outcomes.append(dict(info["outcome"], final=info["state"].copy()))
    return sc, outcomes, np.array(starts), np.array(schedules)


def demo(condition, outage_length, estimator, k, episodes):
    estimator = "truth" if condition == "full" else estimator
    _, outcomes, _, _ = run_env(condition, outage_length, estimator, k, episodes)
    status = [o["status"] for o in outcomes]
    print(f"{condition}, {estimator}" + (f" (k = {k})" if estimator == "stack" else "") + f", {episodes} episodes: "
          + ", ".join(f"{s} {status.count(s)}" for s in sorted(set(status)))
          + f" | median {np.median([o['steps'] for o in outcomes]):.0f} steps | mean delta-v {np.mean([o['delta_v'] for o in outcomes]):.2f} m/s"
          + f" | fast arrivals {sum(o['fast_arrival'] for o in outcomes)}")


def check(episodes=20):
    """The Gymnasium environment and the batch simulation should produce the same episodes."""
    for condition, length, estimator, k in (("full", 0, "truth", 0), ("position", 0, "stack", 2),
                                            ("outage", 8, "kalman", 0), ("outage", 8, "stack", 4)):
        sc, outcomes, starts, schedules = run_env(condition, length, estimator, k, episodes)
        make = {"truth": Truth, "kalman": Kalman, "stack": lambda s, n: Stack(s, n, k)}[estimator]
        r = simulate(sc, make, braking_curve(sc), "hold", length, starts=starts, schedules=schedules)
        env_steps = np.array([o["steps"] for o in outcomes])
        same = env_steps == r["step_counts"]
        gap = np.abs(np.array([o["final"] for o in outcomes]) - r["final"]).max()
        print(f"{condition:<8} {estimator:<6} | episodes with the same length {same.sum()} of {episodes} "
              f"| largest difference in final state {gap:.1e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--outages", type=int, nargs="*", default=[0, 2, 4, 8, 16, 32])
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--demo", choices=["full", "position", "outage"])
    parser.add_argument("--outage-length", type=int, default=8)
    parser.add_argument("--estimator", choices=["kalman", "stack"], default="kalman")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--crash-rule", action="store_true", help="a fast arrival ends the episode as a failure")
    parser.add_argument("--previous-command", action="store_true",
                        help="static laws on [fix, previous command]: is the previous command a memory?")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.previous_command:
        previous_command(args.episodes)
    elif args.demo:
        demo(args.demo, args.outage_length, args.estimator, args.k, min(args.episodes, 100))
    else:
        table(args.outages, args.episodes, args.crash_rule)
