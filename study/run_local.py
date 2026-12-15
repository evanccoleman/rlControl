# run_local.py

"""
Runs the commands of one or more stages on a workstation, several at a time.
It needs only Python, so it works the same on Linux, macOS and Windows.

    python study/run_local.py smoke                    # a stage by name
    python study/run_local.py gateB --only ppo         # only runs whose name contains "ppo"
    python study/run_local.py gateA gateB --at_once 8  # two stages in one queue, 8 runs at a time
    python study/run_local.py gateB --list             # what would run and what it costs; runs nothing

Run it from anywhere; it works from the repo root. Finished runs are skipped,
so the same line can be given again after a reboot or a Ctrl-C, and only what
is left is done. A run that was cut short starts over.

Closing the terminal stops the runs, as Ctrl-C does. For a long stage, start
it inside tmux, or with nohup:

    nohup python study/run_local.py gateB --only ppo > gateB_ppo.out 2>&1 &
    tail -f gateB_ppo.out                       # watch it; Ctrl-C leaves the runs going
    pkill -TERM -f study/run_local.py           # stop it, and the runs with it

Runs go shortest first, so that results arrive early (--order slow or listed
changes that). Each run uses one processor core and the CPU only: the
graphics card is hidden from the runs unless --gpu is given. --at_once is
how many run together; it defaults to half the logical processors, which on
most desktops is the number of cores. The runs are started at low priority,
so the machine stays usable while they go.

Memory is watched as well. An off-policy run's replay buffer grows as it
trains, so each run has an expected peak, and a run is started only while the
peaks of those going fit in the memory that was free at the start, less a
reserve (on Linux; elsewhere, or to change it, give --memory_gb).

The time left is worked out from how far each run has got, which it reports
after every test, and is printed when a run finishes and every half hour.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Hours per million steps on one core of a 2.1 GHz Xeon (study/README.md,
# "What it costs"), with the arms not timed there filled in from their
# neighbours. They set the order of the runs and the first estimate. After
# that the estimate follows the progress the runs themselves report.
HOURS_PER_MILLION = {
    "hc":   {"ppo": 0.6, "ppo_stack": 0.7, "rppo": 2.6, "customddpg": 1.8, "frameddpg": 1.9,
             "ddpg": 2.5, "td3": 2.9, "td3_stack": 3.0, "sac": 3.3},
    "dock": {"ppo": 0.5, "ppo_stack": 0.55, "rppo": 2.4, "customddpg": 1.9, "frameddpg": 2.0,
             "ddpg": 2.6, "td3": 3.2, "td3_stack": 3.3, "sac": 3.2},
}
STARTUP_HOURS = 0.005          # imports and the first test, whatever the run's length

# Bytes of replay buffer per stored transition, read off the buffers
# themselves: arrays allocated up front for the Stable-Baselines3 agents,
# and a list of tuples of small arrays for CustomDDPG and FrameDDPG. The
# stack arms are for 4 frames. PPO and RPPO keep no replay buffer.
BYTES_PER_TRANSITION = {
    "hc_full":     {"customddpg": 508, "frameddpg": 1596, "ddpg": 308, "td3": 308, "td3_stack": 1124, "sac": 308},
    "hc_novel":    {"customddpg": 572, "frameddpg": 764, "ddpg": 100, "td3": 100, "td3_stack": 292, "sac": 100},
    "dock_full":   {"customddpg": 536, "frameddpg": 680, "ddpg": 72, "td3": 72, "td3_stack": 216, "sac": 72},
    "dock_novel":  {"customddpg": 512, "frameddpg": 680, "ddpg": 48, "td3": 48, "td3_stack": 216, "sac": 48},
    "dock_outage": {"customddpg": 520, "frameddpg": 712, "ddpg": 56, "td3": 56, "td3_stack": 248, "sac": 56},
}
BUFFER_SIZE = 1_000_000        # transitions a replay buffer holds before it wraps around
BASE_GB = 0.5                  # a run apart from its replay buffer (measured: 0.37 to 0.44 GB)
BUFFER_MARGIN = 1.15           # allocator overhead, and the extra observation entries of some variants
RESERVE_GB = 1.5               # left free for the rest of the machine when the budget is read off it
STACK_ARMS = ("frameddpg", "td3_stack", "ppo_stack")
WARM_UP_STEPS = 10_000         # an off-policy run's first steps are random and cost almost nothing
OFF_POLICY_ARMS = ("customddpg", "frameddpg", "ddpg", "td3", "td3_stack", "sac")

def read_runs(source):
    """
    One dictionary per command of a stage: a stage name (its file is
    study/commands/<name>.txt) or the path of a commands file.
    """
    path = source if os.path.isfile(source) else os.path.join(REPO, "study", "commands", f"{source}.txt")
    if not os.path.isfile(path):
        sys.exit(f"No commands file for '{source}'. Stages are the files in study/commands/; "
                 f"python study/make_manifest.py writes them.")
    runs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # "python training/walkers_v5.py ... > outputs/logs/NAME.log 2>&1"
            command, _, log = line.partition(" > ")
            argv = shlex.split(command)
            log = log.replace("2>&1", "").strip()
            option = lambda flag, default=None: argv[argv.index(flag) + 1] if flag in argv else default
            name = option("--run_name")
            if name is None:
                sys.exit(f"A command in {path} has no --run_name:\n{line}")

            # the condition and the arm, from the name the manifest gave or else from the options
            task = "hc" if option("-e", "").startswith("HalfCheetah") else "dock"
            hidden = {None: "full", "remove_velocity": "novel"}.get(option("-p"), "outage")
            condition = f"{task}_{hidden if task == 'dock' or hidden != 'outage' else 'novel'}"
            arm = option("-a", "")
            if name.count("__") >= 4:
                condition, arm = name.split("__")[1:3]
            steps = int(option("-m", 1_000_000))

            hours = HOURS_PER_MILLION[task].get(arm, 2.5)
            if "rlzoo" in name:
                hours *= 1.15                  # an update after every step, in larger batches
            frames = int(option("--stack_size", 4)) / 4 if arm in STACK_ARMS else 1.0
            buffer = BYTES_PER_TRANSITION.get(condition, {}).get(arm, 0) * frames * min(steps, BUFFER_SIZE)
            runs.append({"name": name,
                         "arm": arm,
                         "argv": [sys.executable] + argv[1:],
                         "log": log or os.path.join(option("--output_dir", "outputs"), "logs", f"{name}.log"),
                         "output_dir": option("--output_dir", "outputs"),
                         "steps": steps,
                         "hours": STARTUP_HOURS + hours * steps / 1e6,
                         "memory": BASE_GB + BUFFER_MARGIN * buffer / 1e9})
    return runs

def run_folder(run):
    return os.path.join(REPO, run["output_dir"], "training_runs", run["name"])

def is_finished(run):
    try:
        with open(os.path.join(run_folder(run), "details.json")) as f:
            return bool(json.load(f).get("finished"))
    except (OSError, ValueError):
        return False

def steps_reported(run):
    """How far a run has got: the steps of its latest test, from its evaluations.csv."""
    try:
        with open(os.path.join(run_folder(run), "evaluations.csv")) as f:
            lines = f.read().strip().splitlines()
        return int(lines[-1].split(",")[lines[0].split(",").index("asked_steps")])
    except (OSError, ValueError, IndexError):
        return 0

def free_memory_gb():
    """Memory that can be used without swapping, on Linux; None where it cannot be read."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except (OSError, ValueError):
        pass
    return None

def clock(hours):
    if hours < 1 / 60:
        return "under a minute"
    if hours < 1:
        return f"{hours * 60:.0f} min"
    return f"{hours:.1f} h"

def about(hours):
    return clock(hours) if hours < 1 / 60 else "about " + clock(hours)

def stop_on_signal(signum, frame):
    """A closed terminal or a kill is handled like Ctrl-C, so that no run is left going unwatched."""
    raise KeyboardInterrupt

def start(run, env, low_priority):
    log_path = os.path.join(REPO, run["log"])
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log = open(log_path, "w")
    options = {"cwd": REPO, "stdout": log, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL, "env": env}
    if low_priority and os.name == "nt":
        options["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS
    elif low_priority:
        options["preexec_fn"] = lambda: os.nice(10)
    process = subprocess.Popen(run["argv"], **options)
    return {"run": run, "process": process, "log": log, "started": time.time(),
            "steps": 0, "whole": None, "looked": 0.0}

def whole_run_hours(run, steps, hours_so_far):
    """A run's length, from the steps it has reported and the time they took; None if too early to say."""
    free = WARM_UP_STEPS if run["arm"] in OFF_POLICY_ARMS else 0
    if steps <= free:
        return None
    return hours_so_far * max(run["steps"] - free, 1) / (steps - free)

class Pace:
    """
    How long runs take here against the reference hours, arm by arm. A run
    counts as soon as it has reported its first test, so a slow arm shows
    in the estimate within minutes and not when its first run ends.
    """

    def __init__(self):
        self.ratios = {}                       # run name -> (arm, hours here / reference hours)

    def note(self, run, hours_here):
        self.ratios[run["name"]] = (run["arm"], hours_here / run["hours"])

    def ratio(self, arm=None):
        values = [r for a, r in self.ratios.values() if arm is None or a == arm]
        if not values and arm is not None:
            return self.ratio()
        return sum(values) / len(values) if values else 1.0

    def by_arm(self):
        arms = sorted({a for a, _ in self.ratios.values()})
        return ", ".join(f"{arm} {self.ratio(arm):.2f}" for arm in arms)

def hours_left(job, pace, now):
    """What a run that is going still needs: from its own progress if it has reported any."""
    spent = (now - job["started"]) / 3600
    whole = job["whole"] or job["run"]["hours"] * pace.ratio(job["run"]["arm"])
    return max(whole - spent, 0.0)

def main():
    parser = argparse.ArgumentParser(description="Run stages of the study on this machine.")
    parser.add_argument("stages", nargs="+", help="stage names (smoke, gateA, gateB, ...) or commands files")
    parser.add_argument("--at_once", type=int, default=None,
                        help="runs going at the same time (default: half the logical processors)")
    parser.add_argument("--memory_gb", type=float, default=None,
                        help="memory the runs may fill between them (default on Linux: what is free at the start, "
                             f"less {RESERVE_GB:g} GB; 0 for no limit)")
    parser.add_argument("--only", nargs="+", default=[], metavar="TEXT",
                        help="keep the runs whose name contains every TEXT, e.g. --only dock_novel ppo")
    parser.add_argument("--skip", nargs="+", default=[], metavar="TEXT",
                        help="leave out the runs whose name contains any TEXT")
    parser.add_argument("--order", choices=["fast", "slow", "listed"], default="fast",
                        help="shortest runs first (default), longest first, or as the file lists them")
    parser.add_argument("--hours", type=float, default=None,
                        help="start no new run after this many hours; those going are left to finish")
    parser.add_argument("--every", type=float, default=30.0, metavar="MINUTES",
                        help="print where things stand this often (default 30)")
    parser.add_argument("--list", action="store_true", help="show what would run, and run nothing")
    parser.add_argument("--gpu", action="store_true", help="let the runs see the graphics card")
    parser.add_argument("--full_priority", action="store_true", help="do not lower the runs' priority")
    args = parser.parse_args()

    runs, seen = [], set()
    for stage in args.stages:
        for run in read_runs(stage):
            if run["name"] not in seen:
                seen.add(run["name"])
                runs.append(run)
    asked = len(runs)
    runs = [r for r in runs if all(text in r["name"] for text in args.only)
            and not any(text in r["name"] for text in args.skip)]
    chosen = len(runs)
    runs = [r for r in runs if not is_finished(r)]
    if args.order != "listed":
        runs.sort(key=lambda r: r["hours"], reverse=(args.order == "slow"))

    processors = os.cpu_count() or 2
    at_once = args.at_once or max(1, processors // 2)
    if args.memory_gb is None:
        free = free_memory_gb()
        budget = None if free is None else max(free - RESERVE_GB, 1.0)
    else:
        budget = args.memory_gb or None
    total = sum(r["hours"] for r in runs)
    longest = max((r["hours"] for r in runs), default=0.0)
    print(f"{asked} runs in {', '.join(args.stages)}; {chosen} chosen; {chosen - len(runs)} already finished; "
          f"{len(runs)} to run")
    print(f"{at_once} at a time on {processors} logical processors"
          + ("" if args.at_once else " (give --at_once to change it)"))
    if runs:
        heaviest = sorted((r["memory"] for r in runs), reverse=True)[:at_once]
        print(f"Memory: the {len(heaviest)} largest runs would peak at {sum(heaviest):.1f} GB together; "
              + ("no limit is set (give --memory_gb to set one)." if budget is None else
                 f"a run starts only while the peaks of those going stay within {budget:.1f} GB"
                 + ("." if args.memory_gb else " (give --memory_gb to change it).")))
        amount = f"{total:.0f} core-hours" if total >= 10 else f"{clock(total)} of one core's time"
        print(f"Estimate: {amount} on the 2.1 GHz core the timings were taken on (longest run "
              f"{clock(longest)}), so {about(max(total / at_once, longest))} at {at_once} at a time on cores "
              f"like that one. It is corrected from the runs' own progress.", flush=True)
    if args.list:
        for run in runs:
            print(f"  {clock(run['hours']):>14}  {run['memory']:4.1f} GB  {run['name']}")
        return
    if not runs:
        print("Nothing to do.")
        return

    env = dict(os.environ)
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    if not args.gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""       # the runs compute on the CPU, as they do on the cluster

    # A closed terminal or a kill stops the runs, as Ctrl-C does. Under nohup the
    # hang-up signal is already ignored, and it is left that way.
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        if hasattr(signal, name) and signal.getsignal(getattr(signal, name)) != signal.SIG_IGN:
            signal.signal(getattr(signal, name), stop_on_signal)

    began = time.time()
    waiting, going, done, failed = list(runs), [], [], []
    pace = Pace()
    stopped_early = False
    last_report = began
    run_seconds = 0.0                         # the runs' time so far, summed: the number going, over time

    def report(first):
        """One line: what just happened, how many are going, and the time left."""
        now = time.time()
        lefts = [hours_left(job, pace, now) for job in going]
        rest = sum(lefts) + (0.0 if stopped_early else sum(r["hours"] * pace.ratio(r["arm"]) for r in waiting))
        # how many go at once in practice: fewer than --at_once when memory holds runs back
        together = min(at_once, max(run_seconds / max(now - began, 1.0), 1.0)) if now - began > 600 else at_once
        left = max(rest / together, max(lefts, default=0.0))
        state = f"{len(going)} going, {len(waiting)} waiting"
        if budget is not None and going:
            state += f", peaks {sum(j['run']['memory'] for j in going):.1f} of {budget:.1f} GB"
        note = " for the runs still going" if stopped_early else ""
        print(f"{first} | {state} | {about(left)} left{note}", flush=True)

    announce = []                             # runs that have just ended, reported once the next have started
    try:
        while waiting or going or announce:
            out_of_time = args.hours is not None and time.time() - began > args.hours * 3600
            if out_of_time and waiting and not stopped_early:
                print(f"{args.hours:g} hours are up: {len(waiting)} runs are left for next time, "
                      f"{len(going)} are finishing")
                stopped_early = True
            while waiting and len(going) < at_once and not out_of_time:
                # the first waiting run whose expected peak still fits
                spoken_for = sum(job["run"]["memory"] for job in going)
                fits = [i for i, r in enumerate(waiting) if budget is None or spoken_for + r["memory"] <= budget]
                if not fits and going:
                    break                      # wait for a run to end and free its memory
                going.append(start(waiting.pop(fits[0] if fits else 0), env, not args.full_priority))
            for first in announce:
                report(first)
            announce.clear()
            if not going:
                break
            time.sleep(1.0)
            run_seconds += len(going) * 1.0
            now = time.time()

            for job in list(going):
                # progress: the run rewrites its evaluations.csv after every test
                if now - job["looked"] > 20:
                    job["looked"] = now
                    steps = steps_reported(job["run"])
                    if steps > job["steps"]:
                        job["steps"] = steps
                        job["whole"] = whole_run_hours(job["run"], steps, (now - job["started"]) / 3600)
                        if job["whole"]:
                            pace.note(job["run"], job["whole"])

                code = job["process"].poll()
                if code is None:
                    continue
                going.remove(job)
                job["log"].close()
                took = (now - job["started"]) / 3600
                run = job["run"]
                if code == 0 and is_finished(run):
                    done.append(run)
                    pace.note(run, took)
                    announce.append(f"[{len(done) + len(failed):>3}/{len(runs)}] {run['name']} took {clock(took)}")
                    last_report = now
                else:
                    failed.append(run)
                    print(f"  FAILED {run['name']} after {clock(took)}; see {run['log']}", flush=True)

            if going and now - last_report > args.every * 60:
                report(f"[{time.strftime('%a %H:%M')}] {len(done)} of {len(runs)} finished")
                last_report = now
    except KeyboardInterrupt:
        print(f"\nStopping {len(going)} runs. Give the same command again to carry on; finished runs are kept.")
        for job in going:
            job["process"].terminate()
        for job in going:
            try:
                job["process"].wait(timeout=20)
            except subprocess.TimeoutExpired:
                job["process"].kill()
            job["log"].close()
        sys.exit(1)

    elapsed = (time.time() - began) / 3600
    print(f"{len(done)} finished and {len(failed)} failed in {clock(elapsed)}; {len(waiting)} not started")
    if sum(r["hours"] for r in done) >= 1.0:       # short runs are mostly start-up, and say little about speed
        print(f"Time per run here against the 2.1 GHz core, with up to {at_once} going at once: {pace.by_arm()}.")
    print("Tables: python study/collect_results.py")
    if failed:
        sys.exit(1)

if __name__ == "__main__":
    main()
