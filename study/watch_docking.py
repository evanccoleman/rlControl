# watch_docking.py

"""
Shows docking episodes as they are flown, in a window or as a recording:
a saved agent of the study, a reference controller, or no control at all.

    python study/watch_docking.py --list                     # the runs that have a saved agent
    python study/watch_docking.py --run docking__dock_outage__rppo__fixchange__s100
    python study/watch_docking.py --run docking__dock_outage__ppo__fixchange__s100 --survey
    python study/watch_docking.py --run docking__dock_outage__ppo__fixchange__s100 \
        --episodes 3 7 12 --save ppo_outages.gif
    python study/watch_docking.py --cell outages             # the reference controller
    python study/watch_docking.py --cell outages --controller frames --frames 4
    python study/watch_docking.py --cell full --controller zero --save drift.mp4

What is flown. The episodes are the study's test episodes: episode 3 here
is the third of the 100 that every agent and reference controller is tested
on, in that observation cell. A saved agent acts as it does in the study's
tests (walkers_v5.py's test_agent), exploration noise off, through the same
functions (agents/episodes.py). --survey flies all of them without drawing
and prints one line per episode, which is the way to find the episodes worth
watching; its docked share should equal that test's row in the run's
evaluations.csv.

Which agent. A run keeps one agent in <output_dir>/saved_agents/<run name>/:
the best of its tests number 10, 20, 30 and 40 by mean return, with its
normalization statistics. That is not always the agent at the end of
training, and the paper scores the last 10 tests, so the heading and the
first printed line say which test the agent is from. Runs made with
--no_save have nothing to show.

Without --run, --cell picks the observation cell and --controller what flies:
    reference   the braking-curve law on the true state (cell full) or on a
                Kalman filter's estimate (the other cells)
    frames      the same law on a velocity taken from the last --frames fixes,
                holding its command through an outage
    zero        no thrust
    random      a random command at every step
The laws use the settings that study/reference_scores.py chose, so a survey
of reference or frames reproduces that controller's row of reference.csv.

The picture is drawn by the environment itself (envs/docking_render.py). A
window needs a display; without one, use --save. A .gif needs nothing beyond
the study's requirements. A .mp4 also needs imageio-ffmpeg (it is in
requirements.txt). Nothing in the run's folder is changed.
"""

import argparse
import csv
import glob
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import gymnasium as gym
import numpy as np

from agents.episodes import run_many_episodes
from agents.factory import create_agent
from envs.docking_reference import Controller, braking_curve
from envs.environments import DOCKING_ENV, create_env

# the four observation cells of the study, as create_env() options
CELLS = {"full": dict(pomdp_type=None, fix_change=False),
         "fixes": dict(pomdp_type="remove_velocity", fix_change=False),
         "change": dict(pomdp_type="remove_velocity", fix_change=True),
         "outages": dict(pomdp_type="outage", fix_change=True)}
CELL_NAMES = {"full": "position and velocity", "fixes": "velocity hidden, fixes alone",
              "change": "velocity hidden, fix and its change", "outages": "outages"}
AGENT_NAMES = {"ppo": "PPO", "rppo": "RPPO (LSTM)", "ddpg": "DDPG", "td3": "TD3", "sac": "SAC",
               "customddpg": "CustomDDPG", "frameddpg": "FrameDDPG"}

def cell_of(pomdp_type, fix_change):
    """The name of the observation cell with these two settings."""
    for name, options in CELLS.items():
        if options == dict(pomdp_type=pomdp_type, fix_change=bool(fix_change)):
            return name
    return "full" if pomdp_type is None else "outages"

def saved_runs(output_dir):
    """Names of the docking runs under output_dir that have a saved agent."""
    names = []
    for folder in sorted(glob.glob(os.path.join(output_dir, "saved_agents", "*"))):
        details = os.path.join(output_dir, "training_runs", os.path.basename(folder), "details.json")
        if glob.glob(os.path.join(folder, "agent*", "ver_*.zip")) and os.path.exists(details):
            with open(details) as f:
                if json.load(f).get("env_type") == DOCKING_ENV:
                    names.append(os.path.basename(folder))
    return names

def load_run(run, output_dir, render_mode):
    """The saved agent of a run and a test env built like the run's."""
    with open(os.path.join(output_dir, "training_runs", run, "details.json")) as f:
        details = json.load(f)
    if details["env_type"] != DOCKING_ENV:
        sys.exit(f"{run} is not a docking run (its environment is {details['env_type']}).")
    zips = sorted(glob.glob(os.path.join(output_dir, "saved_agents", run, "agent*", "ver_*.zip")))
    if not zips:
        sys.exit(f"{run} has no saved agent under {output_dir}/saved_agents. A run saves one at "
                 f"its tenth test unless it was started with --no_save.")
    agent_zip = zips[-1]

    env = create_env(env_type=DOCKING_ENV, quiet=render_mode != "human", render_mode=render_mode,
                     pomdp_type=details["pomdp_type"],
                     stack_size=details["stack_size"],
                     prev_action=(None if details.get("prev_action") is None
                                  else details["prev_action"] == "on"),
                     docking_options={"outage_length": details["outage_length"],
                                      "fix_change": details["fix_change"],
                                      "lost_penalty": details["lost_penalty"],
                                      "crash_ends_episode": details["crash_rule"]})
    agent = create_agent(agent_type=details["agent_type"], load_agent=agent_zip, env=env, seed=0)

    # which test the agent is from, and what the run recorded for that test
    test = int(os.path.basename(agent_zip)[len("ver_"):-len(".zip")])
    steps = details["num_train"] + (test - 1) * details["training_interval"]
    recorded = None
    with open(os.path.join(output_dir, "training_runs", run, "evaluations.csv")) as f:
        for row in csv.DictReader(f):
            if int(row["test"]) == test - 1:
                recorded = row
    name = AGENT_NAMES.get(details["agent_type"], details["agent_type"])
    if details["stack_size"]:
        name += f" + stack of {details['stack_size']}"
    cell = cell_of(details["pomdp_type"], details["fix_change"])
    return dict(env=env, agent=agent, agent_type=details["agent_type"], cell=cell,
                test_seed=details["test_seeds"][0], num_test=details["num_test"],
                label=f"{name}, seed {details['seeds'][0]}, after {steps:,} steps",
                test=test, steps=steps, recorded=recorded)

def controller_env(cell, controller, frames, outage_length, render_mode):
    """A test env of one cell and a function that flies one episode in it."""
    options = CELLS[cell]
    env = create_env(env_type=DOCKING_ENV, quiet=render_mode != "human", render_mode=render_mode,
                     pomdp_type=options["pomdp_type"],
                     prev_action=None if cell == "full" else False,
                     docking_options={"outage_length": outage_length,
                                      "fix_change": options["fix_change"]})
    scenario = env.unwrapped.scenario
    rng = np.random.default_rng(0)

    if controller == "reference":
        # the settings chosen by study/reference_scores.py, in every cell
        pilot = Controller(scenario, "truth" if cell == "full" else "kalman",
                           law=braking_curve(scenario, 0.75, 0.08, gain=0.5), fallback="coast")
        label = "Reference controller" + ("" if cell == "full" else " (Kalman filter)")
    elif controller == "frames":
        if cell == "full":
            sys.exit("--controller frames is for the cells without velocity; cell full has it.")
        decel = 0.5 if cell == "outages" else 0.75
        pilot = Controller(scenario, "stack", k=frames,
                           law=braking_curve(scenario, decel, 0.08, gain=0.5), fallback="hold")
        label = f"Reference law on the last {frames} fixes"
    else:
        pilot = None
        label = "No thrust" if controller == "zero" else "Random thrust"

    def fly(env, infos):
        _, info = env.reset()
        if pilot is not None:
            pilot.reset()
        done = False
        while not done:
            if pilot is not None:
                command = pilot.act(info)
            elif controller == "zero":
                command = np.zeros(3, dtype=np.float32)
            else:
                command = rng.uniform(-1.0, 1.0, size=3).astype(np.float32)
            _, _, terminated, truncated, info = env.step(command)
            done = terminated or truncated
        infos.append(info)

    return env, fly, label

class Film:
    """Writes the frames it is handed to a .gif or .mp4 file."""

    def __init__(self, path, fps):
        try:
            import imageio.v2 as imageio
        except ImportError:
            sys.exit("Saving a recording needs imageio (pip install imageio). It is in requirements-study.txt.")
        self.count = 0
        kind = os.path.splitext(path)[1].lower()
        if kind == ".gif":
            self.writer = imageio.get_writer(path, mode="I", duration=1000.0 / fps, loop=0)
        elif kind == ".mp4":
            try:
                import imageio_ffmpeg  # noqa: F401  (imageio's .mp4 writer)
            except ImportError:
                sys.exit("Saving a .mp4 needs imageio-ffmpeg (pip install imageio-ffmpeg). "
                         "A .gif needs nothing more than is installed.")
            self.writer = imageio.get_writer(path, fps=fps, macro_block_size=2, quality=7)
        else:
            sys.exit("--save takes a file name that ends in .gif or .mp4.")

    def add(self, frame, repeat=1):
        for _ in range(repeat):
            self.writer.append_data(frame)
        self.count += repeat

    def close(self):
        self.writer.close()

class Filming(gym.Wrapper):
    """
    Hands the env's picture to a film while someone else steps the env:
    the start of an episode, every N-th step, and the last step, held.
    Observations, rewards and infos pass through untouched. Nothing is
    filmed while `on` is False.
    """

    def __init__(self, env, film, every, hold_frames):
        super().__init__(env)
        self.film, self.every, self.hold_frames, self.on = film, every, hold_frames, False
        self._steps = 0

    def reset(self, *, seed=None, options=None):
        result = self.env.reset(seed=seed, options=options)
        self._steps = 0
        if self.on:
            self.film.add(self.env.render())
        return result

    def step(self, action):
        result = self.env.step(action)
        self._steps += 1
        if self.on and (result[2] or result[3]):
            self.film.add(self.env.render(), repeat=1 + self.hold_frames)
        elif self.on and self._steps % self.every == 0:
            self.film.add(self.env.render())
        return result

def main():
    parser = argparse.ArgumentParser(
        description="Watch or record docking episodes of a saved agent or a reference controller.",
        epilog="The top of this file has examples and says what each choice means.")
    parser.add_argument("--run", help="the name of a run with a saved agent")
    parser.add_argument("--output_dir", default="outputs",
                        help="the outputs folder that holds the run (default: outputs)")
    parser.add_argument("--list", action="store_true", help="list the runs that have a saved agent and stop")
    parser.add_argument("--cell", choices=list(CELLS),
                        help="without --run: the observation cell (full; fixes: velocity hidden, fixes alone; "
                             "change: fix and its change; outages)")
    parser.add_argument("--controller", choices=("reference", "frames", "zero", "random"), default="reference",
                        help="without --run: what flies (default: reference)")
    parser.add_argument("--frames", type=int, default=4, help="fixes used by --controller frames (default: 4)")
    parser.add_argument("--outage_length", type=int, default=32,
                        help="without --run: steps a fix stays blank in cell outages (default: 32, the study's)")
    parser.add_argument("--test_seed", type=int, default=10_000,
                        help="without --run: seed of the test episodes (default: 10000, the study's)")
    parser.add_argument("--episodes", type=int, nargs="+", default=None, metavar="K",
                        help="which test episodes to show, counted from 1; they are flown in "
                             "increasing order (default: 1 2 3)")
    parser.add_argument("--survey", action="store_true",
                        help="fly the test episodes without drawing, print one line for each, and stop; "
                             "all of them unless --episodes is given")
    parser.add_argument("--save", metavar="FILE", help="record to FILE (.gif or .mp4) and open no window")
    parser.add_argument("--fps", type=int, default=20, help="frames per second (default: 20)")
    parser.add_argument("--every", type=int, default=1, metavar="N",
                        help="draw every N-th step; a step is one second of flight (default: 1)")
    parser.add_argument("--hold", type=float, default=2.0, help="seconds to hold an episode's last frame (default: 2)")
    parser.add_argument("--width", type=int, default=1280, help="width of the picture in pixels (default: 1280)")
    args = parser.parse_args()

    if args.list:
        names = saved_runs(args.output_dir)
        print("\n".join(names) if names else f"No docking run under {args.output_dir} has a saved agent.")
        return
    if not args.run and not args.cell:
        parser.error("give --run NAME (a saved agent) or --cell CELL (a reference controller); --list shows the runs")
    if min(args.episodes or [1]) < 1 or args.every < 1 or args.fps < 1 or args.width < 640:
        parser.error("--episodes, --every and --fps count from 1, and --width is at least 640")

    if args.run and not os.path.exists(os.path.join(args.output_dir, "training_runs", args.run, "details.json")):
        sys.exit(f"No run named {args.run} under {args.output_dir}/training_runs. "
                 f"--list shows the runs that have a saved agent.")

    render_mode = None if args.survey else ("rgb_array" if args.save else "human")
    if render_mode == "human":
        import matplotlib
        import matplotlib.pyplot as plt
        if matplotlib.get_backend().lower() in ("agg", "pdf", "ps", "svg", "cairo", "template"):
            sys.exit("matplotlib found no display to open a window on. Record instead: --save episodes.gif")

    # what flies, and where
    if args.run:
        loaded = load_run(args.run, args.output_dir, render_mode)
        env, label, cell = loaded["env"], loaded["label"], loaded["cell"]
        test_seed, num_test = loaded["test_seed"], loaded["num_test"]
        note = f"{args.run}: {label}; cell: {CELL_NAMES[cell]}; saved at test {loaded['test']}"
        if loaded["recorded"] is not None:
            note += (f", where the run recorded {100 * float(loaded['recorded']['docked']):.0f}% docked "
                     f"and a mean return of {float(loaded['recorded']['mean_return']):.1f}")
        print(note)

        def fly(env, infos):
            run_many_episodes(loaded["agent"], env, num_episodes=1,
                              agent_type=loaded["agent_type"], episode_infos=infos)
    else:
        env, fly, label = controller_env(args.cell, args.controller, args.frames,
                                         args.outage_length, render_mode)
        cell, test_seed, num_test = args.cell, args.test_seed, 100
        print(f"{label}; cell: {CELL_NAMES[cell]}")

    base = env.unwrapped
    base.render_width = args.width
    film = None
    if render_mode == "rgb_array":
        film = Film(args.save, args.fps)
        env = Filming(env, film, args.every, int(round(args.hold * args.fps)))
    episodes = sorted(set(args.episodes)) if args.episodes else (
        list(range(1, num_test + 1)) if args.survey else [1, 2, 3])

    infos, at = [], 0
    base.render_every = 0                      # nothing is shown until a chosen episode starts
    env.reset(seed=test_seed)                  # as test_agent() does, so the episodes are the study's
    for k in episodes:
        for _ in range(k - at - 1):            # the test episodes in between pass unseen
            env.reset()
        at = k
        base.render_label = f"{label}   |   {CELL_NAMES[cell]}   |   test episode {k}"
        base.render_every = args.every
        if film is not None:
            env.on = True
        fly(env, infos)
        base.render_every = 0
        if film is not None:
            env.on = False
        if render_mode == "human":
            plt.pause(args.hold)
        outcome = infos[-1]["outcome"]
        print(f"test episode {k:>3}: {outcome['status']:<8} after {outcome['steps']:>3} steps | "
              f"return {float(infos[-1]['episode']['r']):>7.1f} | "
              f"velocity change {outcome['delta_v']:.2f} m/s | closest {outcome['min_distance']:.2f} m"
              + (" | fast arrival" if outcome["fast_arrival"] else ""))

    statuses = [info["outcome"]["status"] for info in infos]
    if len(infos) > 1:
        print(f"{len(infos)} episodes: " + ", ".join(f"{statuses.count(s)} {s}" for s in sorted(set(statuses)))
              + f" | docked {100 * statuses.count('docked') / len(infos):.0f}%"
              + f" | mean return {np.mean([float(info['episode']['r']) for info in infos]):.2f}")
    if film is not None:
        film.close()
        print(f"wrote {args.save}: {film.count} frames at {args.fps} per second")
    if render_mode == "human":
        print("Close the window to finish.")
        plt.ioff()
        plt.show()
    env.close()

if __name__ == "__main__":
    main()
