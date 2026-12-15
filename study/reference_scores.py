# reference_scores.py

"""
Scores the classical reference controllers on the same test episodes that the
agents are tested on, so that each agent can stand beside the controller that
sees the same information.

    python study/reference_scores.py

writes outputs/summary/reference.csv and prints it: one row per docking
condition and controller, with the mean test return and how the episodes
ended (same columns as evaluations.csv).

The controllers are those of envs/docking_reference.py: one guidance law (a
braking curve) fed by the true state, by a least-squares fit to the last k
position fixes, or by a Kalman filter. Each controller's settings are chosen
on 300 separate episodes and then scored on the test episodes.

"no memory" is the best of the static functions of the position fix that
are swept. They include leaving (thrusting straight away from the target),
which the published reward pays better than any of those that stay.
"fix + previous command" is a static function too, but of the fix and the
previous command: it writes the fix into its command and reads it back a
step later. It is there to show why the arms without memory are not given
their previous action.
"""

import argparse
import csv
import itertools
import os
import sys

# add project root to path so shared packages are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from envs.environments import create_env, DOCKING_ENV
from envs.docking_reference import (braking_curve, static_feedback, constant_push,
                                    thrust_away, command_as_memory,
                                    Truth, FixOnly, FixAndPreviousCommand,
                                    Stack, Kalman, simulate)

CONDITIONS = {"dock_full": None, "dock_novel": "remove_velocity", "dock_outage": "outage"}

def test_episodes(pomdp_type, outage_length, num_test, test_seed, lost_penalty=0.0):
    """
    The starting states and outage schedules of the test episodes, read
    from the env exactly as walkers_v5.py's test_agent() produces them.
    """
    env = create_env(env_type=DOCKING_ENV, quiet=True, pomdp_type=pomdp_type,
                     docking_options={"outage_length": outage_length,
                                      "lost_penalty": lost_penalty})
    scenario = env.unwrapped.scenario
    env.reset(seed=test_seed)
    starts, schedules = [], []
    for _ in range(num_test):
        _, info = env.reset()
        starts.append(info["state"].copy())
        # the wrapper that hides measurements holds the episode's schedule
        layer, schedule = env, None
        while schedule is None and hasattr(layer, "env"):
            schedule = getattr(layer, "_valid", None)
            layer = layer.env
        if schedule is None:
            schedule = np.ones(scenario.max_steps + 1, dtype=bool)
        schedules.append(np.array(schedule, dtype=bool))
    return scenario, np.array(starts), np.array(schedules)

def score(scenario, make_estimator, laws, fallbacks, outage_length, starts, schedules):
    """
    Chooses the law and the fallback on 300 other episodes (by mean
    return), then scores that choice on the test episodes.
    """
    choices = list(itertools.product(laws, fallbacks))
    tuned = [simulate(scenario, make_estimator, law, fallback, outage_length,
                      episodes=300, seed=20_000)["ret"]
             for (_, law), fallback in choices]
    (name, law), fallback = choices[int(np.argmax(tuned))]
    result = simulate(scenario, make_estimator, law, fallback, outage_length,
                      starts=starts, schedules=schedules)
    return {"mean_return": result["ret"], "docked": result["docked"],
            "docked_clean": result["clean"], "fast_arrival": result["fast"],
            "lost": result["lost"], "timeout": result["timeout"],
            "steps_to_dock": result["steps"], "delta_v": result["dv"],
            "settings": f"{name}; {fallback} when blind"}

def main():
    parser = argparse.ArgumentParser(description="Reference controllers on the study's test episodes.")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--outage_length", type=int, default=32)
    parser.add_argument("--num_test", type=int, default=100)
    parser.add_argument("--test_seed", type=int, default=10_000)
    parser.add_argument("--lost_penalty", type=float, default=0.0,
                        help="the --lost_penalty of the runs, if they used one")
    args = parser.parse_args()

    rows = []
    for condition, pomdp_type in CONDITIONS.items():
        length = args.outage_length if condition == "dock_outage" else 0
        scenario, starts, schedules = test_episodes(pomdp_type, length,
                                                    args.num_test, args.test_seed,
                                                    args.lost_penalty)

        # the same laws that envs/docking_reference.py sweeps
        curve = [(f"brake at {d:.0%} thrust, arrive at {v} m/s, gain {g}",
                  braking_curve(scenario, d, v, gain=g))
                 for d, v, g in itertools.product((0.25, 0.5, 0.75), (0.05, 0.08), (1.0, 0.5))]
        memoryless = curve \
            + [(f"static gain {k}", static_feedback(k)) for k in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)] \
            + [(f"constant push {c}", constant_push(c)) for c in (0.05, 0.2, 1.0)] \
            + [(f"thrust away at {c:.0%}", thrust_away(c)) for c in (0.25, 0.5, 1.0)]
        coded = [(f"fix written into the command; brake at {d:.0%} thrust, arrive at {v} m/s, gain {g}",
                  command_as_memory(scenario, d, v, g))
                 for d, v, g in itertools.product((0.25, 0.5, 0.75), (0.05, 0.08), (1.0, 0.5))]

        if condition == "dock_full":
            controllers = [("full state", Truth, curve, ("coast",))]
        else:
            # without memory there is no command to hold through an outage
            controllers = [("no memory", FixOnly, memoryless, ("coast",))]
            if condition == "dock_novel":
                controllers += [("fix + previous command", FixAndPreviousCommand, coded, ("coast",))]
            # what --fix_change hands an arm without memory: the velocity whenever this fix and
            # the one before it are both valid, nothing to hold when blind
            controllers += [("fix + change, no memory",
                             (lambda s, n: Stack(s, n, 2, use_actions=False)), curve, ("coast",))]
            controllers += [(f"{k} frames", (lambda s, n, k=k: Stack(s, n, k)), curve, ("hold", "coast"))
                            for k in (2, 4, 8)]
            controllers += [("Kalman filter", Kalman, curve, ("coast",))]

        for label, make_estimator, laws, fallbacks in controllers:
            result = score(scenario, make_estimator, laws, fallbacks, length, starts, schedules)
            rows.append({"condition": condition, "controller": label, **result})

    summary_dir = f"{args.output_dir}/summary"
    os.makedirs(summary_dir, exist_ok=True)
    with open(f"{summary_dir}/reference.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'condition':<12} {'controller':<23} {'return':>8} {'docked':>7} {'clean':>6} "
          f"{'lost':>6} {'steps':>6} {'delta-v':>8}")
    for row in rows:
        print(f"{row['condition']:<12} {row['controller']:<23} {row['mean_return']:>8.1f} "
              f"{row['docked']:>7.0%} {row['docked_clean']:>6.0%} {row['lost']:>6.0%} "
              f"{row['steps_to_dock']:>6.0f} {row['delta_v']:>8.2f}")
    print(f"-> {summary_dir}/reference.csv")

if __name__ == "__main__":
    main()
