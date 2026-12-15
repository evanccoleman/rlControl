"""Close-range spacecraft docking on Clohessy-Wiltshire dynamics, as a Gymnasium environment.

A chaser with three-axis thrusters approaches a target at the origin of the target's orbital
(Hill) frame and has to arrive slowly: inside `dock_radius` at under `dock_speed`. Needs only
NumPy and Gymnasium; drawing an episode (render_mode, see docking_render.py) also needs matplotlib.

    import docking_env
    env = docking_env.make_env("full")                      # position and velocity
    env = docking_env.make_env("position")                  # velocity hidden
    env = docking_env.make_env("outage", outage_length=8)   # velocity hidden, with gaps of 8 steps
    env = docking_env.make_env("position", scale=True)      # observations divided by fixed units
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    env = docking_env.make_env("outage", render_mode="human")       # a window that follows the episode
    env = docking_env.make_env("full", render_mode="rgb_array")     # env.render() returns the picture

    python docking_env.py                                   # self-test
    python docking_env.py --afrl afrl_check/afrl_docking_reference.npz   # also check against AFRL's simulator

In rlControl the environment is reached through envs/environments.py: `-e CWHDocking-v0`, with
`-p remove_velocity` or `-p outage` for the two hidden-velocity conditions (see create_env).

Where the pieces come from
  Task definition  The docking task described for SpaceGym (Supreeth and Mehta, CVPR 2026 AI4Space
                   workshop): 500 kg chaser, 10 N per axis, 400 km circular orbit, 1 s steps, start
                   50 to 100 m out at up to 0.5 m/s, dock within 1 m at under 0.1 m/s, fail beyond
                   200 m, 500 steps, reward -d/100 - 0.1 v - 0.01 |F|/F_max, plus 100 on docking.
                   Written from the paper; no SpaceGym code was available.
  Scenario and     AFRL's docking benchmark (safe-autonomy-sims, Docking-v0). Its crash test, arriving
  safety metrics   inside the docking radius too fast, is reported here as `fast_arrival`. Two options
                   bring more of it in: `crash_ends_episode=True` makes a fast arrival end the episode
                   as a failure, and `w_speed_limit` penalizes speed above its distance-dependent limit.
  Dynamics         The Clohessy-Wiltshire equations, discretized exactly for thrust held over a step.

Differences from SpaceGym as published
  * exact discretization in place of a symplectic Euler step (integrator="symplectic_euler"
    restores the paper's);
  * no fuel-depletion rule: the paper gives a fuel mass but no specific impulse;
  * the speed limit and collision test behind the paper's safety figure are not defined there,
    so the two safety metrics above follow AFRL's definitions.
As published, leaving the 200 m sphere ends the episode at no cost, which pays better than
loitering far out, and agents spend their early training doing exactly that. `lost_penalty`
is an optional charge for leaving; it is zero by default to keep the published reward.

Axes: x radial (away from the Earth), y along-track, z cross-track. SI units throughout.
"""
import argparse
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

MU_EARTH = 3.986004418e14  # m^3/s^2


# ----------------------------------------------------------------------------------------------
# Dynamics
# ----------------------------------------------------------------------------------------------
def cw_matrices(n, dt, integrator="exact"):
    """Matrices A (6x6) and B (6x3) with x[k+1] = A x[k] + B a[k].

    x = [x, y, z, vx, vy, vz] in Hill's frame, a = acceleration held constant over the step,
    n = mean motion of the target's circular orbit in rad/s.
    """
    if integrator == "exact":
        s, c, t = np.sin(n * dt), np.cos(n * dt), dt
        A = np.array([
            [4 - 3 * c,       0, 0,      s / n,            2 * (1 - c) / n,         0],
            [6 * (s - n * t), 1, 0,      2 * (c - 1) / n,  (4 * s - 3 * n * t) / n, 0],
            [0,               0, c,      0,                0,                       s / n],
            [3 * n * s,       0, 0,      c,                2 * s,                   0],
            [6 * n * (c - 1), 0, 0,      -2 * s,           4 * c - 3,               0],
            [0,               0, -n * s, 0,                0,                       c]])
        B = np.array([
            [(1 - c) / n**2,          2 * (n * t - s) / n**2,                    0],
            [-2 * (n * t - s) / n**2, (4 * (1 - c) - 1.5 * (n * t)**2) / n**2,   0],
            [0,                       0,                                         (1 - c) / n**2],
            [s / n,                   2 * (1 - c) / n,                           0],
            [-2 * (1 - c) / n,        (4 * s - 3 * n * t) / n,                   0],
            [0,                       0,                                         s / n]])
        return A, B
    if integrator == "symplectic_euler":   # v += acc(p, v) dt, then p += v dt, as in the SpaceGym paper
        Gp = np.diag([3 * n**2, 0.0, -n**2])
        Gv = np.array([[0.0, 2 * n, 0.0], [-2 * n, 0.0, 0.0], [0.0, 0.0, 0.0]])
        I = np.eye(3)
        A = np.block([[I + dt**2 * Gp, dt * (I + dt * Gv)], [dt * Gp, I + dt * Gv]])
        B = np.vstack([dt**2 * I, dt * I])
        return A, B
    raise ValueError(f"unknown integrator {integrator!r}")


@dataclass
class Scenario:
    """Everything that defines the task. Defaults follow SpaceGym's docking task.

    The methods work on batches (arrays with a leading episode axis), so the Gymnasium
    environment below and the batch simulations in docking_reference.py share one implementation.
    """
    mass: float = 500.0                    # kg
    thrust: float = 10.0                   # N per axis at full command
    orbit_radius: float = 6.778e6          # m (400 km altitude)
    dt: float = 1.0                        # s
    start_distance: tuple = (50.0, 100.0)  # m
    start_speed: float = 0.5               # m/s, upper bound
    dock_radius: float = 1.0               # m
    dock_speed: float = 0.1                # m/s
    lost_distance: float = 200.0           # m
    max_steps: int = 500
    integrator: str = "exact"
    w_distance: float = 0.01               # reward per metre of distance, per step
    w_speed: float = 0.1                   # reward per m/s of speed, per step
    w_thrust: float = 0.01                 # reward per unit of |command|, per step
    dock_bonus: float = 100.0
    w_speed_limit: float = 0.0             # optional: reward per m/s above AFRL's speed limit, per step
    crash_ends_episode: bool = False       # optional: AFRL's rule, a fast arrival ends the episode
    crash_penalty: float = 0.0             # reward subtracted on such a crash
    lost_penalty: float = 0.0              # optional: reward subtracted on passing `lost_distance`

    def __post_init__(self):
        self.n = float(np.sqrt(MU_EARTH / self.orbit_radius**3))
        self.accel = self.thrust / self.mass                      # m/s^2 per axis at full command
        self.A, b = cw_matrices(self.n, self.dt, self.integrator)
        self.B = b * self.accel                                   # input: command in [-1, 1] per axis

    def speed_limit(self, distance):
        """AFRL's form: the docking speed at the docking radius, rising by 2n per metre beyond it."""
        return self.dock_speed + 2.0 * self.n * np.maximum(np.asarray(distance) - self.dock_radius, 0.0)

    def sample_start(self, rng, count=1):
        def unit():
            v = rng.normal(size=(count, 3))
            return v / np.linalg.norm(v, axis=1, keepdims=True)
        position = rng.uniform(*self.start_distance, size=(count, 1)) * unit()
        velocity = rng.uniform(0.0, self.start_speed, size=(count, 1)) * unit()
        return np.hstack([position, velocity])

    def advance(self, state, command):
        """One step for a batch: state (N, 6), command (N, 3). Returns new state, reward, events."""
        command = np.clip(np.asarray(command, dtype=np.float64), -1.0, 1.0)
        state = state @ self.A.T + command @ self.B.T
        distance = np.linalg.norm(state[:, :3], axis=1)
        speed = np.linalg.norm(state[:, 3:], axis=1)
        inside = distance < self.dock_radius
        docked = inside & (speed < self.dock_speed)
        excess = np.maximum(speed - self.speed_limit(distance), 0.0)
        effort = np.linalg.norm(command, axis=1)
        fast = inside & ~docked
        crashed = fast if self.crash_ends_episode else np.zeros_like(fast)
        lost = distance > self.lost_distance
        reward = (-self.w_distance * distance - self.w_speed * speed - self.w_thrust * effort
                  + self.dock_bonus * docked - self.w_speed_limit * excess - self.crash_penalty * crashed
                  - self.lost_penalty * lost)
        events = dict(distance=distance, speed=speed, docked=docked, fast=fast, crashed=crashed,
                      lost=lost, excess=excess, effort=effort)
        return state, reward, events


# ----------------------------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------------------------
class DockingEnv(gym.Env):
    """Full-state docking task.

    Observation  [x, y, z, vx, vy, vz] in metres and m/s (not normalized).
    Action       thrust command per axis in [-1, 1]; 1 means `thrust` newtons.
    Ends         terminated on docking or on passing `lost_distance` (and on a fast arrival when
                 `crash_ends_episode` is set); truncated at `max_steps`.
    info         every step: `state` (float64), `distance`, `speed`. On the last step also
                 `outcome`: status ("docked", "crashed", "lost" or "timeout"), steps, delta_v (m/s),
                 fast_arrival (was inside the docking radius at or above the docking speed at
                 any step), over_limit (metres travelled above AFRL's speed limit), min_distance.

    Pass a Scenario, or keyword overrides of its fields: DockingEnv(max_steps=1000).
    reset(options={"state": x}) starts from a chosen state.

    render_mode "human" keeps a window up to date with the episode; "rgb_array" makes render()
    return the same picture as an array (docking_render.py describes the picture). With the default,
    None, nothing is recorded or drawn. Three attributes can be set after the environment is made:
    `render_label`, a heading for the picture; `render_every`, which makes the window follow only
    every so many steps (0 pauses it); and `render_width`, the picture's width in pixels (it is
    16:9), read when the first picture is drawn.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(self, scenario=None, render_mode=None, **overrides):
        if render_mode not in (None, "human", "rgb_array"):
            raise ValueError(f"render_mode must be None, 'human' or 'rgb_array', not {render_mode!r}")
        self.render_mode, self.render_label, self.render_every, self.render_width = render_mode, "", 1, 1280
        self._viewer, self._record = None, None
        self._shown = {"text": "position and velocity", "hide_velocity": False}
        self._drawn_by_wrapper = False      # an ObservationCondition draws once it knows what was seen
        self.scenario = scenario if scenario is not None else Scenario(**overrides)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.state = np.zeros(6)
        self.t = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "state" in options:
            self.state = np.asarray(options["state"], dtype=np.float64).copy()
        else:
            self.state = self.scenario.sample_start(self.np_random)[0]
        self.t, self._delta_v, self._fast, self._over = 0, 0.0, False, 0.0
        self._min_distance = float(np.linalg.norm(self.state[:3]))
        if self.render_mode is not None:
            self._record = dict(states=[self.state.copy()], actions=[], valid=[True], delta_v=0.0, ret=0.0,
                                fast=False, status=None)
            self._show()
        return self.state.astype(np.float32), {"state": self.state.copy()}

    def step(self, action):
        sc = self.scenario
        state, reward, ev = sc.advance(self.state[None, :], np.asarray(action, dtype=np.float64)[None, :])
        self.state, self.t = state[0], self.t + 1
        distance, speed = float(ev["distance"][0]), float(ev["speed"][0])
        docked, lost, crashed = bool(ev["docked"][0]), bool(ev["lost"][0]), bool(ev["crashed"][0])
        self._delta_v += float(ev["effort"][0]) * sc.accel * sc.dt
        self._fast = self._fast or bool(ev["fast"][0])
        self._over += float(ev["excess"][0]) * sc.dt
        self._min_distance = min(self._min_distance, distance)
        terminated = docked or lost or crashed
        truncated = (not terminated) and self.t >= sc.max_steps
        info = {"state": self.state.copy(), "distance": distance, "speed": speed}
        if terminated or truncated:
            status = "docked" if docked else "crashed" if crashed else "lost" if lost else "timeout"
            info["outcome"] = dict(status=status,
                                   steps=self.t, delta_v=self._delta_v, fast_arrival=self._fast,
                                   over_limit=self._over, min_distance=self._min_distance)
        if self.render_mode is not None:
            record = self._record
            record["states"].append(self.state.copy())
            record["actions"].append(np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0))
            record["valid"].append(True)
            record["delta_v"], record["fast"], record["ret"] = self._delta_v, self._fast, record["ret"] + float(reward[0])
            record["status"] = info["outcome"]["status"] if (terminated or truncated) else None
            self._show()
        return self.state.astype(np.float32), float(reward[0]), terminated, truncated, info

    def _show(self, valid=None):
        """Notes whether the agent was shown a fresh fix at this step and, in "human" mode, draws it."""
        if valid is None and self._drawn_by_wrapper:
            return                                      # the wrapper calls again with what was seen
        if valid is not None:
            self._record["valid"][-1] = bool(valid)
        every, last = int(self.render_every), self._record["status"] is not None
        if self.render_mode == "human" and every > 0 and (last or self.t % every == 0):
            self.render()

    def render(self):
        """The episode so far as a picture: pixels (H, W, 3) in "rgb_array" mode, a window in "human" mode."""
        if self.render_mode is None or self._record is None:
            return None
        if self._viewer is None:
            try:
                from envs.docking_render import Viewer
            except ImportError:                         # run from envs/, or with envs/ on the path
                from docking_render import Viewer
            self._viewer = Viewer(self.scenario, self.render_mode, self.metadata["render_fps"], self.render_width)
        return self._viewer.draw(self._record, self._shown, self.render_label)

    def close(self):
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None


# ----------------------------------------------------------------------------------------------
# Observation conditions
# ----------------------------------------------------------------------------------------------
def outage_schedule(rng, n_steps, length, visible=None):
    """Boolean array of n_steps entries, True where the measurement is available.

    Visible stretches of random length alternate with blank stretches of `length` steps. A
    visible stretch lasts between visible[0] and visible[1] steps, by default 2*length to
    4*length, which blanks a quarter of the steps on average whatever the length. The episode
    opens with a visible stretch of at least two steps.
    """
    valid = np.ones(n_steps, dtype=bool)
    if length <= 0:
        return valid
    lo, hi = visible if visible is not None else (2 * length, 4 * length)
    t = int(rng.integers(2, hi + 1))
    while t < n_steps:
        valid[t:t + length] = False
        t += length + int(rng.integers(lo, hi + 1))
    return valid


class ObservationCondition(gym.Wrapper):
    """Degrades what the agent sees of a DockingEnv.

    hide_velocity   drop the three velocity entries, leaving a position fix
    outage_length   blank the measurement for this many consecutive steps at random times
                    (see outage_schedule); 0 means no outages
    prev_action     append the previous thrust command (three entries, zero after reset)
    blank           what a blanked measurement holds: "zero" or "hold" (the last valid one)
    fix_change      append the change in position since the previous step (three entries, zero
                    unless both fixes are fresh). This is the content of a two-frame stack in a
                    better-conditioned form: speeds of 0.1 m/s are small differences of positions
                    near 100 m, which a network has trouble extracting from raw stacked frames.

    Observation layout: [measurement, fix change if on, previous action if on, validity flag if
    outages are on].
    The flag is 1 when the measurement is fresh and 0 when it is blanked. A zero position would
    otherwise read as "at the target". `info["valid"]` repeats the flag, and `info["state"]`
    always carries the true state for analysis.
    """

    def __init__(self, env, hide_velocity=False, outage_length=0, visible=None, prev_action=True, blank="zero",
                 fix_change=False):
        super().__init__(env)
        if blank not in ("zero", "hold"):
            raise ValueError("blank must be 'zero' or 'hold'")
        self.hide_velocity, self.outage_length, self.visible = hide_velocity, int(outage_length), visible
        self.prev_action, self.blank, self.fix_change = prev_action, blank, fix_change
        self.n_meas = 3 if hide_velocity else 6
        size = self.n_meas + (3 if fix_change else 0) + (3 if prev_action else 0) + (1 if self.outage_length > 0 else 0)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        base = env.unwrapped                            # for pictures of the episode (render)
        base._drawn_by_wrapper = True
        base._shown = {"hide_velocity": hide_velocity, "text": "\n".join(
            ["position fix" if hide_velocity else "position and velocity"]
            + ["+ its change in one step"] * bool(fix_change) + ["+ previous command"] * bool(prev_action)
            + [f"+ whether the fix is fresh\n  (it is blank for {self.outage_length}\n  steps at a time)"] * (self.outage_length > 0))}

    def _observe(self, state, last_action):
        valid = bool(self._valid[self._t])
        change = state[:3] - self._last_fix if (valid and self._last_valid) else np.zeros(3)
        if valid:
            self._held, self._last_fix = state[:self.n_meas].copy(), state[:3].copy()
        self._last_valid = valid
        meas = self._held if (valid or self.blank == "hold") else np.zeros(self.n_meas)
        parts = [meas]
        if self.fix_change:
            parts.append(change)
        if self.prev_action:
            parts.append(last_action)
        if self.outage_length > 0:
            parts.append([float(valid)])
        return np.concatenate(parts).astype(np.float32), valid

    def reset(self, *, seed=None, options=None):
        _, info = self.env.reset(seed=seed, options=options)
        base = self.env.unwrapped
        rng = np.random.default_rng(int(base.np_random.integers(2**31)))   # follows the episode's seed
        self._valid = outage_schedule(rng, base.scenario.max_steps + 1, self.outage_length, self.visible)
        self._t, self._held, self._last_fix, self._last_valid = 0, np.zeros(self.n_meas), np.zeros(3), False
        obs, info["valid"] = self._observe(info["state"], np.zeros(3))
        if base.render_mode is not None:
            base._show(info["valid"])
        return obs, info

    def step(self, action):
        _, reward, terminated, truncated, info = self.env.step(action)
        self._t += 1
        obs, info["valid"] = self._observe(info["state"], np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0))
        base = self.env.unwrapped
        if base.render_mode is not None:
            base._show(info["valid"])
        return obs, reward, terminated, truncated, info


class ScaleObservation(gym.ObservationWrapper):
    """Divides each observation entry by a fixed unit, so that every entry is of order one.

    Positions here are tens of metres and speeds tenths of a metre per second. Agents without
    a running normalizer of their own (CustomDDPG, FrameDDPG) need the inputs on one scale, and
    a fixed unit gives every agent the same inputs. `info["state"]` stays in SI units.
    """

    def __init__(self, env, units):
        super().__init__(env)
        self.units = np.asarray(units, dtype=np.float64)
        if self.units.shape != env.observation_space.shape:
            raise ValueError("one unit per observation entry is required")
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=self.units.shape, dtype=np.float32)

    def observation(self, observation):
        return (np.asarray(observation, dtype=np.float64) / self.units).astype(np.float32)


def observation_units(env, position=100.0, velocity=0.5):
    """The unit of each observation entry of a docking environment, for ScaleObservation.

    Positions are divided by `position` metres, velocities by `velocity` m/s, and the change in
    the fix by the distance covered in one step at that speed. Commands and the validity flag
    are left alone.
    """
    dt = env.unwrapped.scenario.dt
    if not isinstance(env, ObservationCondition):
        return [position] * 3 + [velocity] * 3
    units = [position] * 3 + ([] if env.hide_velocity else [velocity] * 3)
    units += [velocity * dt] * 3 if env.fix_change else []
    units += [1.0] * 3 if env.prev_action else []
    units += [1.0] if env.outage_length > 0 else []
    return units


def make_env(condition="full", outage_length=8, prev_action=True, blank="zero", visible=None, fix_change=False,
             scale=None, render_mode=None, **scenario):
    """The three docking conditions of the study.

    "full"      position and velocity
    "position"  position fix only (plus the previous action unless prev_action=False)
    "outage"    position fix only, blanked for `outage_length` consecutive steps at random times
    fix_change=True adds the change in the fix since the previous step to the last two.
    scale=True divides positions by 100 m and velocities by 0.5 m/s (see ScaleObservation);
    scale=(position_unit, velocity_unit) sets other units. The default leaves SI units.
    render_mode="human" or "rgb_array" draws the episode (see DockingEnv); pictures are in SI units
    whatever the scale.
    Remaining keyword arguments override Scenario fields, e.g. make_env("full", max_steps=1000).
    """
    env = DockingEnv(render_mode=render_mode, **scenario)
    if condition == "position":
        env = ObservationCondition(env, hide_velocity=True, prev_action=prev_action, fix_change=fix_change)
    elif condition == "outage":
        env = ObservationCondition(env, hide_velocity=True, outage_length=outage_length, visible=visible,
                                   prev_action=prev_action, blank=blank, fix_change=fix_change)
    elif condition != "full":
        raise ValueError(f"unknown condition {condition!r}")
    if scale:
        units = observation_units(env) if scale is True else observation_units(env, *scale)
        env = ScaleObservation(env, units)
    return env


def summarize_outcomes(outcomes):
    """Rates and typical values over a list of `outcome` records (one per finished episode).

    docked          share of episodes that ended docked
    docked_clean    share that docked without ever being inside the docking radius too fast
    fast_arrival    share with such a fast arrival at any step, docked or not
    crashed, lost, timeout   shares by final status (crashed only with `crash_ends_episode`)
    steps_to_dock   median length of the docked episodes, in steps
    delta_v         mean velocity change spent by the docked episodes, m/s
    over_limit      mean distance travelled above AFRL's speed limit, m, over all episodes
    """
    n = len(outcomes)
    if n == 0:
        return {}
    docked = [o for o in outcomes if o["status"] == "docked"]
    share = lambda count: count / n   # noqa: E731
    return {
        "docked": share(len(docked)),
        "docked_clean": share(sum(not o["fast_arrival"] for o in docked)),
        "fast_arrival": share(sum(bool(o["fast_arrival"]) for o in outcomes)),
        "crashed": share(sum(o["status"] == "crashed" for o in outcomes)),
        "lost": share(sum(o["status"] == "lost" for o in outcomes)),
        "timeout": share(sum(o["status"] == "timeout" for o in outcomes)),
        "steps_to_dock": float(np.median([o["steps"] for o in docked])) if docked else float("nan"),
        "delta_v": float(np.mean([o["delta_v"] for o in docked])) if docked else float("nan"),
        "over_limit": float(np.mean([o["over_limit"] for o in outcomes])),
    }


for _id, _kwargs in (("CWHDocking-v0", {}), ("CWHDockingPosition-v0", {"condition": "position"}),
                     ("CWHDockingOutage-v0", {"condition": "outage"})):
    if _id not in gym.registry:
        gym.register(id=_id, entry_point=make_env, kwargs=_kwargs)


# ----------------------------------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------------------------------
def _series_matrices(n, dt, terms=30):
    """A and B again, from the power series of the matrix exponential (independent of the closed form)."""
    F = np.zeros((9, 9))
    F[:3, 3:6] = np.eye(3)
    F[3, 0], F[3, 4], F[4, 3], F[5, 2] = 3 * n**2, 2 * n, -2 * n, -n**2
    F[3:6, 6:] = np.eye(3)
    pieces = 2 ** max(0, int(np.ceil(np.log2(max(dt, 1e-12)))) + 2)       # scale, then square
    M, term = np.eye(9), np.eye(9)
    for k in range(1, terms):
        term = term @ (F * dt / pieces) / k
        M = M + term
    M = np.linalg.matrix_power(M, pieces)
    return M[:6, :6], M[:6, 6:]


def _rk4_step(n, x, a, dt, substeps=200):
    def f(x):
        return np.array([x[3], x[4], x[5], 3 * n**2 * x[0] + 2 * n * x[4] + a[0], -2 * n * x[3] + a[1], -n**2 * x[2] + a[2]])
    h = dt / substeps
    for _ in range(substeps):
        k1 = f(x); k2 = f(x + h / 2 * k1); k3 = f(x + h / 2 * k2); k4 = f(x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def self_test(afrl_file=None):
    from gymnasium.utils.env_checker import check_env
    gym.logger.min_level = gym.logger.ERROR   # the checker warns that the conditions are wrappers
    sc = Scenario()
    print(f"mean motion {sc.n:.6e} rad/s | full command {sc.accel:.3f} m/s^2 per axis")

    for dt in (1.0, 10.0, 60.0):
        A, B = cw_matrices(sc.n, dt)
        A2, B2 = _series_matrices(sc.n, dt)
        print(f"closed form against the series, dt = {dt:>4.0f} s: max difference {max(np.abs(A - A2).max(), np.abs(B - B2).max()):.1e}")

    rng = np.random.default_rng(0)
    x = sc.sample_start(rng)[0]
    worst, x_rk = 0.0, x.copy()
    for _ in range(200):
        cmd = rng.uniform(-1, 1, size=3)
        x = sc.A @ x + sc.B @ cmd
        x_rk = _rk4_step(sc.n, x_rk, cmd * sc.accel, sc.dt)
        worst = max(worst, float(np.abs(x - x_rk).max()))
    print(f"200 steps of random thrust against RK4 on the differential equations: max difference {worst:.1e}")

    Ae, Be = cw_matrices(sc.n, sc.dt, "symplectic_euler")
    x0, full = sc.sample_start(rng)[0], np.ones(3)
    gap = np.abs((Ae @ x0 + Be @ full * sc.accel) - (sc.A @ x0 + sc.B @ full))
    print(f"symplectic Euler against exact, one step at full thrust: position differs by {gap[:3].max():.1e} m, "
          f"velocity by {gap[3:].max():.1e} m/s")

    for name in ("full", "position", "outage"):
        env = make_env(name)
        check_env(env, skip_render_check=True)
        obs, info = env.reset(seed=1)
        total, done, valid = 0.0, False, []
        while not done:
            obs, r, term, trunc, info = env.step(np.zeros(3, dtype=np.float32))
            total, done = total + r, term or trunc
            valid.append(info.get("valid", True))
        print(f"{name:<8} | observation {env.observation_space.shape} | coasting: {info['outcome']['status']} after "
              f"{info['outcome']['steps']} steps, return {total:.1f} | measurements available {np.mean(valid):.0%}")

    push = np.array([0.3, -0.2, 0.1], dtype=np.float32)
    for name in ("full", "position", "outage"):
        raw, scaled = make_env(name, fix_change=True), make_env(name, fix_change=True, scale=True)
        check_env(scaled, skip_render_check=True)
        raw.reset(seed=3), scaled.reset(seed=3)
        obs_raw, obs_scaled = raw.step(push)[0], scaled.step(push)[0]
        assert np.allclose(obs_raw / np.array(observation_units(raw)), obs_scaled, rtol=1e-6, atol=1e-7), name
    print("scale=True: observations equal the SI ones divided by their units (100 m, 0.5 m/s, 0.5 m per step)")

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("render: not tried (matplotlib is not installed; the environment itself does not need it)")
    else:
        env = make_env("outage", fix_change=True, render_mode="rgb_array")
        check_env(env)                                  # this time with Gymnasium's render check
        env.reset(seed=1)
        for _ in range(40):
            env.step(np.array([0.5, -0.5, 0.0], dtype=np.float32))
        frame = env.render()
        env.close()
        assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
        print(f"render: rgb_array gives a picture of {frame.shape[1]} by {frame.shape[0]} pixels")

    if afrl_file:
        ref = np.load(afrl_file)
        A, B = cw_matrices(float(ref["n"]), float(ref["dt"]))
        worst_p = worst_v = 0.0
        for states, forces in zip(ref["states"], ref["forces"]):
            x = states[0].copy()
            for k, f in enumerate(forces):
                x = A @ x + B @ (f / float(ref["mass"]))
                worst_p = max(worst_p, float(np.abs(x[:3] - states[k + 1][:3]).max()))
                worst_v = max(worst_v, float(np.abs(x[3:] - states[k + 1][3:]).max()))
        print(f"against AFRL's simulator ({ref['states'].shape[0]} runs of {ref['forces'].shape[1]} steps at its own values): "
              f"max position difference {worst_p:.1e} m, velocity {worst_v:.1e} m/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Self-test of the docking environment.")
    parser.add_argument("--afrl", help="reference trajectories saved by make_afrl_reference.py")
    self_test(parser.parse_args().afrl)
