# collect_results.py

"""
Collects the runs of the memory study into tables, at any time.

    python study/collect_results.py                  # every stage found
    python study/collect_results.py --stage gateA    # one stage

Reads outputs/training_runs/<stage>__<condition>__<arm>__<variant>__s<seed>/
(the runs listed by make_manifest.py) and writes into outputs/summary/

    runs.csv              one row per run: how far it is and its latest test
    summary_<stage>.csv   one row per condition, arm and variant: the score
    summary_<stage>.md    over the seeds that have finished (same table)
    plot_<stage>_<condition>.json
                          instructions for graphing/graphit.py

and, for each condition, arm and variant, the finished seeds side by side in
outputs/training_runs/<stage>__<condition>__<arm>__<variant>/, in the layout
graphit.py already reads. Unfinished runs are counted and listed in runs.csv
but are left out of the scores and plots.

The score of a HalfCheetah run is its average test return over the last 5%
of its tests (the last 5 of 100). A docking run is read over the last quarter
of its tests (the last 10 of 40): its score, the share of test episodes that
docked, and how the others ended are averages over those tests. One test is
not enough there, because some agents dock in every episode of one test and
in none of the next. Over seeds the table gives the mean, the sample standard
deviation (divided by the number of seeds less one), and the interquartile
mean (the mean of the middle half) with a 95% bootstrap interval.

Uses only numpy and the standard library.
"""

import argparse
import csv
import glob
import json
import os
import re

import numpy as np

# gate A: scores on HalfCheetah with all observations must reach this
# share of RL Baselines3 Zoo's published scores (HalfCheetah-v3, 1M steps)
ZOO_SCORES = {"td3": 9656, "sac": 9535, "ppo": 5819}
GATE_A_SHARE = 0.8

# gate B: share of test episodes that must end docked, on every seed
GATE_B_DOCKED = 0.95

# share of a run's tests, counted from the end, that its results are read over
LAST_TESTS = {"halfcheetah": 0.05, "docking": 0.25}

DOCKING_COLUMNS = ["docked", "docked_clean", "fast_arrival", "lost",
                   "timeout", "steps_to_dock", "delta_v"]

def to_float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")

def read_runs(output_dir):
    """
    Reads every study run found in the output directory.
    """
    runs = []
    for run_dir in sorted(glob.glob(f"{output_dir}/training_runs/*")):
        parts = os.path.basename(run_dir).split("__")
        if len(parts) != 5 or not re.fullmatch(r"s\d+", parts[4]):
            continue   # not a run of the study
        details_path = f"{run_dir}/details.json"
        evals_path = f"{run_dir}/evaluations.csv"
        if not (os.path.exists(details_path) and os.path.exists(evals_path)):
            continue   # started, but no test results yet
        with open(details_path) as f:
            details = json.load(f)
        with open(evals_path) as f:
            tests = list(csv.DictReader(f))
        if not tests:
            continue

        tests_total = ((details["max_steps"] - details["num_train"])
                       // details["training_interval"] + 1)
        returns = np.array([to_float(t["mean_return"]) for t in tests])
        docking = "docked" in tests[-1]
        share = LAST_TESTS["docking" if docking else "halfcheetah"]
        last_few = max(1, round(share * tests_total))
        run = {"stage": parts[0], "condition": parts[1], "arm": parts[2],
               "variant": parts[3], "seed": int(parts[4][1:]),
               "run_name": os.path.basename(run_dir),
               "finished": bool(details.get("finished", False)),
               "tests_done": len(tests), "tests_total": tests_total,
               "steps": int(to_float(tests[-1]["steps"])),
               "hours": round(to_float(tests[-1]["wall_seconds"]) / 3600, 2),
               "score": float(np.mean(returns[-last_few:])),
               "best_return": float(np.max(returns)),
               "returns": returns,
               "own_steps": np.array([to_float(t["steps"]) for t in tests]),
               }

        # docking runs: how the test episodes ended over the last quarter of
        # the tests, the first test in which at least 95% of them docked,
        # and the test from which that held to the end
        if docking:
            for column in DOCKING_COLUMNS:
                values = np.array([to_float(t.get(column)) for t in tests[-last_few:]])
                run[column] = (float(np.mean(values[~np.isnan(values)]))
                               if np.any(~np.isnan(values)) else float("nan"))
            run["docked_last_test"] = to_float(tests[-1]["docked"])
            run["docked_curve"] = np.array([to_float(t["docked"]) for t in tests])
            passed = run["docked_curve"] >= GATE_B_DOCKED
            reached = [int(to_float(t["steps"])) for t, ok in zip(tests, passed) if ok]
            run["steps_to_95"] = reached[0] if reached else ""
            held = len(tests)
            while held > 0 and passed[held - 1]:
                held -= 1
            run["holds_95_from"] = int(to_float(tests[held]["steps"])) if held < len(tests) else ""
        runs.append(run)
    return runs

def interquartile_mean(values):
    """Mean of the middle half of the values (the lowest and highest quarters dropped)."""
    values = np.sort(np.asarray(values, dtype=float))
    cut = int(np.floor(0.25 * len(values)))
    return float(np.mean(values[cut:len(values) - cut]))

def bootstrap_interval(values, statistic, draws=2000, seed=0):
    """95% interval of a statistic, from resampling the seeds with replacement."""
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    resampled = [statistic(rng.choice(values, size=len(values), replace=True))
                 for _ in range(draws)]
    low, high = np.percentile(resampled, [2.5, 97.5])
    return float(low), float(high)

def group_runs(runs):
    groups = {}
    for run in runs:
        key = (run["stage"], run["condition"], run["arm"], run["variant"])
        groups.setdefault(key, []).append(run)
    return groups

def summarize(groups, expected):
    """
    One row per condition, arm and variant.
    """
    rows = []
    for key in sorted(groups):
        stage, condition, arm, variant = key
        found = groups[key]
        done = [run for run in found if run["finished"]]
        row = {"stage": stage, "condition": condition, "arm": arm,
               "variant": variant,
               "seeds_finished": len(done),
               "seeds_started": len(found),
               "seeds_planned": expected.get(key, ""),
               }
        if done:
            scores = [run["score"] for run in done]
            low, high = bootstrap_interval(scores, interquartile_mean)
            row.update({"score_mean": np.mean(scores),
                        # spread over seeds: the sample value (n - 1), as a paper reports it
                        "score_std": np.std(scores, ddof=1) if len(scores) > 1 else 0.0,
                        "score_iqm": interquartile_mean(scores),
                        "iqm_low": low, "iqm_high": high,
                        "score_min": np.min(scores),
                        "score_max": np.max(scores),
                        "hours_mean": np.mean([run["hours"] for run in done]),
                        })
            if "docked" in done[0]:
                docked = [run["docked"] for run in done]
                row["docked_mean"] = np.mean(docked)
                row["seeds_docking_95"] = sum(d >= GATE_B_DOCKED for d in docked)
                row["docked_last_test"] = np.mean([run["docked_last_test"] for run in done])
                row["seeds_holding_95"] = sum(run["holds_95_from"] != "" for run in done)
                for column in ("docked_clean", "fast_arrival", "lost", "timeout"):
                    row[column] = np.mean([run[column] for run in done])
                # medians over the seeds that docked at all
                for column in ("steps_to_dock", "delta_v"):
                    values = [run[column] for run in done if not np.isnan(run[column])]
                    row[column] = np.median(values) if values else float("nan")
        rows.append(row)
    return rows

def show(value):
    """Formats a table entry."""
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return ""
        if abs(value) >= 100:
            return f"{value:.0f}"
        return f"{value:.2f}"
    return str(value)

def write_table(rows, path_stem):
    columns = []
    for row in rows:
        for column in row:
            if column not in columns:
                columns.append(column)
    with open(path_stem + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)
    with open(path_stem + ".md", "w") as f:
        f.write("| " + " | ".join(columns) + " |\n")
        f.write("|" + "---|" * len(columns) + "\n")
        for row in rows:
            f.write("| " + " | ".join(show(row.get(c, "")) for c in columns) + " |\n")

def write_group_curves(groups, output_dir):
    """
    Puts the finished seeds of each group side by side, in the layout
    graphing/graphit.py reads. Docking groups get a second directory,
    ending in __docked, that holds the share of test episodes docked.
    """
    written = {}
    for (stage, condition, arm, variant), found in groups.items():
        done = [run for run in found if run["finished"]]
        if not done:
            continue
        # keep the seeds that ran the usual number of tests
        lengths = [run["tests_done"] for run in done]
        usual = max(set(lengths), key=lengths.count)
        done = [run for run in done if run["tests_done"] == usual]
        name = f"{stage}__{condition}__{arm}__{variant}"
        curves = [(name, "returns")]
        if "docked_curve" in done[0]:
            curves.append((name + "__docked", "docked_curve"))
        for dirname, field in curves:
            run_dir = f"{output_dir}/training_runs/{dirname}"
            os.makedirs(run_dir, exist_ok=True)
            table = np.array([run[field] for run in done])
            steps = np.array([run["own_steps"] for run in done])
            np.savetxt(f"{run_dir}/each_agent_avgs.txt", table)
            np.savetxt(f"{run_dir}/cross_agent_avgs.txt", table.mean(axis=0))
            np.savetxt(f"{run_dir}/each_agent_steps.txt", steps, fmt="%d")
            with open(f"{run_dir}/details.json", "w") as f:
                json.dump({"collected_from": [run["run_name"] for run in done],
                           "seeds": [run["seed"] for run in done],
                           "curve": field}, f, indent=4)
        written[(stage, condition, arm, variant)] = name
    return written

def write_plot_instructions(written, summary_dir):
    """
    One instructions file per stage and condition for graphit.py, with
    every arm that has finished seeds (and one more for the docked share).
    """
    by_plot = {}
    for (stage, condition, arm, variant), name in sorted(written.items()):
        label = arm if variant == "base" else f"{arm} ({variant})"
        by_plot.setdefault((stage, condition), {})[label] = name
    for (stage, condition), runs in by_plot.items():
        plots = [("", "Average Rewards", None, runs)]
        if condition.startswith("dock"):
            plots.append(("_docked", "Share of Test Episodes Docked", [0, 1.02],
                          {label: name + "__docked" for label, name in runs.items()}))
        for suffix, ylabel, ylim, plot_runs in plots:
            instructions = {"title": f"{stage}: {condition}",
                            "output_filename": f"{stage}_{condition}{suffix}.png",
                            "runs": plot_runs,
                            "ylabel": ylabel,
                            "ylim": ylim,
                            # the x axis comes from each_agent_steps.txt
                            "step_start": 0, "step_interval": 1, "step_max": 0}
            with open(f"{summary_dir}/plot_{stage}_{condition}{suffix}.json", "w") as f:
                json.dump(instructions, f, indent=4)

def check_gates(rows, runs):
    """
    Prints whether the two gates of the plan are met by what has finished.
    """
    lines = []
    for row in rows:
        if (row["stage"], row["condition"], row["variant"]) == ("gateA", "hc_full", "base") \
                and row["arm"] in ZOO_SCORES and "score_mean" in row:
            needed = GATE_A_SHARE * ZOO_SCORES[row["arm"]]
            verdict = "meets" if row["score_mean"] >= needed else "BELOW"
            lines.append(f"gate A  {row['arm']:<5} mean score {row['score_mean']:.0f} over "
                         f"{row['seeds_finished']} seeds; needs {needed:.0f} "
                         f"(80% of the Zoo's {ZOO_SCORES[row['arm']]}): {verdict}")
        if row["stage"] == "gateA" and row["variant"] == "rlzoo" and "score_mean" in row:
            lines.append(f"gate A  {row['arm']:<5} with the Zoo's own settings: mean score "
                         f"{row['score_mean']:.0f} over {row['seeds_finished']} seeds")
        gates = {"gateB": "gate B", "gateB2": "gate B2", "gateC": "gate C"}
        if row["stage"] in gates and "docked_mean" in row:
            gate = gates[row["stage"]]
            lines.append(f"{gate:<7} {row['condition']:<11} {row['arm']:<10} {row['variant']:<9} "
                         f"docked {row['docked_mean']:.0%} over the last quarter of tests "
                         f"({row['docked_last_test']:.0%} in the last test); "
                         f"{row['seeds_docking_95']} of {row['seeds_finished']} seeds at 95% over the quarter, "
                         f"{row['seeds_holding_95']} holding 95% at the end")
    return lines

def main():
    parser = argparse.ArgumentParser(description="Collect the study's runs into tables.")
    parser.add_argument("--output_dir", default="outputs",
                        help="the --output_dir of the runs (default outputs)")
    parser.add_argument("--stage", default=None,
                        help="only this stage (default: every stage found)")
    args = parser.parse_args()

    runs = read_runs(args.output_dir)
    if args.stage is not None:
        runs = [run for run in runs if run["stage"] == args.stage]
    if not runs:
        print("No runs with test results found.")
        return

    # how many seeds the manifest plans for each group, if it is there
    expected = {}
    manifest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.csv")
    if os.path.exists(manifest):
        with open(manifest) as f:
            for row in csv.DictReader(f):
                key = (row["stage"], row["condition"], row["arm"], row["variant"])
                expected[key] = expected.get(key, 0) + 1

    summary_dir = f"{args.output_dir}/summary"
    os.makedirs(summary_dir, exist_ok=True)

    # one row per run
    run_columns = ["stage", "condition", "arm", "variant", "seed", "finished",
                   "tests_done", "tests_total", "steps", "hours", "score",
                   "best_return"] + DOCKING_COLUMNS + ["docked_last_test", "steps_to_95",
                                                       "holds_95_from", "run_name"]
    with open(f"{summary_dir}/runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=run_columns, restval="",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)

    # one row per condition, arm and variant, stage by stage
    groups = group_runs(runs)
    rows = summarize(groups, expected)
    for stage in sorted({row["stage"] for row in rows}):
        stage_rows = [row for row in rows if row["stage"] == stage]
        write_table(stage_rows, f"{summary_dir}/summary_{stage}")
        finished = sum(row["seeds_finished"] for row in stage_rows)
        started = sum(row["seeds_started"] for row in stage_rows)
        planned = sum(count for key, count in expected.items() if key[0] == stage)
        print(f"{stage}: {finished} runs finished, {started - finished} still running "
              f"or cut short, {planned if planned else '?'} planned "
              f"-> {summary_dir}/summary_{stage}.md")

    written = write_group_curves(groups, args.output_dir)
    write_plot_instructions(written, summary_dir)

    for line in check_gates(rows, runs):
        print(line)

if __name__ == "__main__":
    main()
