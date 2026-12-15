"""
Rows of the paper's two result tables (LaTeX tabular bodies), built from the study's result folders with the
collector's own definitions. Every number is printed as it goes.

    python study/paper/tables.py --halfcheetah HC_OUTPUTS --docking DOCKING_OUTPUTS [DOCKING_OUTPUTS ...] \
        --reference REFERENCE_CSV --out TABLES_DIR [--original ORIGINAL_RUNS]

HC_OUTPUTS        an outputs folder holding the 180 runs of the halfcheetah stage
DOCKING_OUTPUTS   one or more outputs folders that together hold the 120 runs of the docking stage
REFERENCE_CSV     the reference controllers on the test episodes: summary/reference.csv from study/reference_scores.py
TABLES_DIR        where the rows go: tab_halfcheetah_body.tex (Table 4) and tab_docking_body.tex (Table 5)
ORIGINAL_RUNS     optional: saved_outputs/training_runs. With it the scores of the spring 2026 runs are printed and
                  written to tab_initial_body.tex. That table is not in the paper.

Also printed, for the text: how test episodes ended, the outage cell seed by seed, the step from which 95% docking
held, and the docked share by quarter of training. The result folders are read as data.
"""
import argparse
import csv
import importlib.util
import os

import numpy as np

parser = argparse.ArgumentParser(description="Rows of the paper's two result tables, and the numbers quoted with them.")
parser.add_argument("--halfcheetah", required=True, help="outputs folder with the 180 runs of the halfcheetah stage")
parser.add_argument("--docking", required=True, nargs="+",
                    help="outputs folders that together hold the 120 runs of the docking stage")
parser.add_argument("--reference", required=True, help="summary/reference.csv written by study/reference_scores.py")
parser.add_argument("--out", required=True, help="folder for the .tex rows")
parser.add_argument("--original", default=None,
                    help="saved_outputs/training_runs, to add the spring 2026 runs (not in the paper)")
args = parser.parse_args()
original, hc_out, reference_csv, tables_dir, docking_outs = args.original, args.halfcheetah, args.reference, args.out, args.docking
os.makedirs(tables_dir, exist_ok=True)

# the collector's own definitions: study/collect_results.py, one folder up
collector_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "collect_results.py")
spec = importlib.util.spec_from_file_location("collect_results", collector_path)
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


def num(value, decimals=0):
    """A number for LaTeX text mode: thousands separators and a true minus sign."""
    text = f"{abs(value):,.{decimals}f}"
    if float(text.replace(",", "")) == 0:
        return text
    return ("$-$" if value < 0 else "") + text


def pm(mean, sd, decimals=0):
    return f"{num(mean, decimals)} $\\pm$ {num(sd, decimals)}"


def interval(mid, low, high, decimals=0):
    return f"{num(mid, decimals)} ({num(low, decimals)} to {num(high, decimals)})"


def rows_of(output_dirs, stage):
    runs = []
    for folder in output_dirs:
        found = collector.read_runs(folder)
        print(f"  [{folder}: {len(found)} runs, stages {sorted(set(r['stage'] for r in found))}]")
        runs += [r for r in found if r["stage"] == stage]
    assert all(run["finished"] for run in runs)
    rows = collector.summarize(collector.group_runs(runs), {})
    return {(r["condition"], r["arm"], r["variant"]): r for r in rows}, runs


# ------------------------------------------------------------------------------------------
# The spring 2026 runs (optional, not in the paper): mean and sample SD over four seeds of each seed's last
# 50 evaluations
# ------------------------------------------------------------------------------------------
INITIAL = [("DDPG (SB3)", "none", "ddpg_halfcheetah_mdp_2026-02-23_22-47-35", "ddpg_halfcheetah_pomdp_2026-02-26_09-56-02"),
           ("CustomDDPG", "none", "customddpg_halfcheetah_mdp_2026-02-25_20-37-11", "customddpg_halfcheetah_pomdp_2026-02-25_20-43-50"),
           ("FrameDDPG", "stack", "frameddpg_halfcheetah_mdp_2026-03-19_23-45-45", "frameddpg_halfcheetah_pomdp_2026-03-20_00-22-31"),
           ("TD3", "none", "td3_halfcheetah_mdp_2026-02-25_15-09-58", "td3_halfcheetah_pomdp_2026-02-25_15-09-58"),
           ("SAC", "none", "sac_halfcheetah_mdp_2026-02-25_15-09-58", "sac_halfcheetah_pomdp_2026-02-25_15-09-58"),
           ("PPO", "none", "ppo_halfcheetah_mdp_2026-02-25_15-09-58", "ppo_halfcheetah_pomdp_2026-02-25_15-09-58"),
           ("RPPO", "LSTM", "rppo_halfcheetah_mdp_2026-02-25_15-09-58", "rppo_halfcheetah_pomdp_2026-02-25_15-09-58"),
           ("FrameDDPG, tuned", "stack", "tuned_frameddpg_halfcheetah_mdp_2026-04-14_10-13-12", "tuned_frameddpg_halfcheetah_pomdp_2026-04-14_10-13-12"),
           ("RPPO, tuned", "LSTM", "tuned_rppo_halfcheetah_mdp_2026-04-14_10-13-12", "tuned_rppo_halfcheetah_pomdp_2026-04-14_10-13-12")]


def initial_score(run_name):
    per_seed = []
    with open(os.path.join(original, run_name, "each_agent_avgs.txt")) as f:
        for line in f:
            values = [float(x) for x in line.split()]
            if values:
                per_seed.append(values)
    arr = np.array(per_seed)
    assert arr.shape == (4, 1000), (run_name, arr.shape)
    final = arr[:, -50:].mean(axis=1)
    return final.mean(), final.std(ddof=1), final


if original:
    lines = []
    print("== Spring 2026 runs (4 seeds, last 50 of 1,000 evaluations) ==")
    for label, memory, mdp, pomdp in INITIAL:
        m_mean, m_sd, m_all = initial_score(mdp)
        p_mean, p_sd, p_all = initial_score(pomdp)
        print(f"  {label:<18} {memory:<6} MDP {m_mean:8.1f} +- {m_sd:7.1f}   POMDP {p_mean:8.1f} +- {p_sd:7.1f}")
        if label == "FrameDDPG, tuned":
            lines.append("\\hline")
        lines.append(f"\\textbf{{{label}}} & {memory} & {pm(m_mean, m_sd)} & {pm(p_mean, p_sd)} \\\\")
    second = initial_score("frameddpg_halfcheetah_pomdp_2026-03-28_15-44-11")
    print(f"  second FrameDDPG POMDP run set: {second[0]:.1f} +- {second[1]:.1f}")
    with open(os.path.join(tables_dir, "tab_initial_body.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")

# ------------------------------------------------------------------------------------------
# HalfCheetah
# ------------------------------------------------------------------------------------------
HC_ARMS = [("ppo", "PPO", "none"), ("ppo_stack", "PPO + stack", "stack"), ("rppo", "RPPO", "LSTM"), None,
           ("ddpg", "DDPG (SB3)", "none"), ("customddpg", "CustomDDPG", "none"), ("frameddpg", "FrameDDPG", "stack"), None,
           ("td3", "TD3", "none"), ("td3_stack", "TD3 + stack", "stack"), None,
           ("sac", "SAC", "none")]
hc, hc_runs = rows_of([hc_out], "halfcheetah")
assert len(hc_runs) == 180
lines = []
print("\n== HalfCheetah (10 seeds, last 5 of 100 tests) ==")
for arm in HC_ARMS:
    if arm is None:
        lines.append("\\hline")
        continue
    key, label, memory = arm
    full, hidden = hc[("hc_full", key, "base")], hc[("hc_novel", key, "base")]
    assert full["seeds_finished"] == hidden["seeds_finished"] == 10
    kept = 100 * hidden["score_mean"] / full["score_mean"]
    print(f"  {label:<12} full {full['score_mean']:8.1f} +- {full['score_std']:7.1f} IQM {full['score_iqm']:8.1f} "
          f"[{full['iqm_low']:8.1f}, {full['iqm_high']:8.1f}]  hidden {hidden['score_mean']:8.1f} +- {hidden['score_std']:7.1f} "
          f"IQM {hidden['score_iqm']:8.1f} [{hidden['iqm_low']:8.1f}, {hidden['iqm_high']:8.1f}]  kept {kept:5.1f}%")
    lines.append(f"\\textbf{{{label}}} & {memory} & {pm(full['score_mean'], full['score_std'])} & "
                 f"{interval(full['score_iqm'], full['iqm_low'], full['iqm_high'])} & "
                 f"{pm(hidden['score_mean'], hidden['score_std'])} & "
                 f"{interval(hidden['score_iqm'], hidden['iqm_low'], hidden['iqm_high'])} & {kept:.0f} \\\\")
with open(os.path.join(tables_dir, "tab_halfcheetah_body.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")

# ------------------------------------------------------------------------------------------
# Docking, with the reference controllers
# ------------------------------------------------------------------------------------------
with open(reference_csv, newline="") as f:
    reference = {(r["condition"], r["controller"]): r for r in csv.DictReader(f)}
dock, dock_runs = rows_of(docking_outs, "docking")
assert len(dock_runs) == 120

CELLS = [("Position and velocity", "dock_full", "base",
          [("full state", "Reference: guidance law on the true state")]),
         ("Velocity hidden: position fixes alone", "dock_novel", "base",
          [("no memory", "Reference: best static law of the fix"),
           ("2 frames", "Reference: velocity from the last two fixes")]),
         ("Velocity hidden: fix and its change", "dock_novel", "fixchange",
          [("fix + change, no memory", "Reference: static law of fix and change"),
           ("Kalman filter", "Reference: Kalman filter")]),
         ("Fix and its change, with 32-step outages", "dock_outage", "fixchange",
          [("fix + change, no memory", "Reference: static law, coasting when blind"),
           ("8 frames", "Reference: least squares over eight steps"),
           ("Kalman filter", "Reference: Kalman filter")])]
ARMS = [("ppo", "PPO"), ("ppo_stack", "PPO + stack"), ("rppo", "RPPO")]


def ret(value):
    return 1 if abs(value) < 100 else 0


lines = []
print("\n== Docking (10 seeds, last 10 of 40 tests) ==")
for title, condition, variant, references in CELLS:
    lines.append("\\hline")
    lines.append(f"\\multicolumn{{7}}{{l}}{{\\textbf{{{title}}}}} \\\\")
    for controller, label in references:
        r = reference[(condition, controller)]
        value, docked = float(r["mean_return"]), 100 * float(r["docked"])
        steps = "--" if r["steps_to_dock"] in ("", "nan") else f"{float(r['steps_to_dock']):.0f}"
        dv = "--" if steps == "--" else f"{float(r['delta_v']):.2f}"
        print(f"  {title:<42} {label:<46} return {value:8.2f}  docked {docked:5.1f}%  clean {100 * float(r['docked_clean']):5.1f}%  "
              f"lost {100 * float(r['lost']):5.1f}%  steps {steps}  dv {dv}   [{r['settings'][:70]}]")
        lines.append(f"\\quad {label} & {docked:.1f} & -- & {num(value, ret(value))} & -- & {steps} & {dv} \\\\")
    for arm, label in ARMS:
        r = dock[(condition, arm, variant)]
        assert r["seeds_finished"] == 10
        docked = 100 * r["docked_mean"]
        # too few docked episodes to summarize when under 1% docked
        steps = "--" if np.isnan(r["steps_to_dock"]) or docked < 1 else f"{r['steps_to_dock']:.0f}"
        dv = "--" if steps == "--" else f"{r['delta_v']:.2f}"
        d = ret(r["score_mean"])
        clean_of_docked = r["docked_clean"] / r["docked_mean"] if r["docked_mean"] > 0 else float("nan")
        print(f"  {title:<42} {label:<46} return {r['score_mean']:8.2f} +- {r['score_std']:6.2f}  IQM {r['score_iqm']:8.2f} "
              f"[{r['iqm_low']:8.2f}, {r['iqm_high']:8.2f}]  docked {docked:6.2f}%  seeds>=95% {r['seeds_docking_95']} "
              f"(holding {r['seeds_holding_95']})  steps {steps}  dv {dv}  clean/docked {clean_of_docked:.2f}  "
              f"fast {r['fast_arrival']:.3f} lost {r['lost']:.3f} timeout {r['timeout']:.3f}")
        lines.append(f"\\quad \\textbf{{{label}}} & {docked:.1f} & {r['seeds_docking_95']} & {pm(r['score_mean'], r['score_std'], d)} & "
                     f"{interval(r['score_iqm'], r['iqm_low'], r['iqm_high'], d)} & {steps} & {dv} \\\\")
with open(os.path.join(tables_dir, "tab_docking_body.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")

# the LSTM and PPO through outages, seed by seed (for the text)
print("\n== Outages, by seed (100 to 109): docked share over the last 10 tests ==")
for arm, label in ARMS:
    runs = sorted((r for r in dock_runs if r["condition"] == "dock_outage" and r["arm"] == arm), key=lambda r: r["seed"])
    print(f"  {label:<12}", " ".join(f"{r['docked']:.2f}" for r in runs),
          "| seeds with any docking:", sum(r["docked"] > 0 for r in runs),
          "| seeds >= 0.5:", sum(r["docked"] >= 0.5 for r in runs))

# when 95% docking was first reached and from when it held; docked share by quarter of training
print("\n== Docking: steps (thousands) from which >= 95% held to the end, median over the seeds that held; first reach; quarters ==")
for title, condition, variant, _ in CELLS:
    for arm, label in ARMS:
        runs = sorted((r for r in dock_runs if r["condition"] == condition and r["arm"] == arm and r["variant"] == variant),
                      key=lambda r: r["seed"])
        held = [r["holds_95_from"] for r in runs if r["holds_95_from"] != ""]
        first = [r["steps_to_95"] for r in runs if r["steps_to_95"] != ""]
        curve = np.array([r["docked_curve"] for r in runs])           # seeds x 40 tests
        quarters = [curve[:, i:i + 10].mean() for i in (0, 10, 20, 30)]
        text = (f"held by {len(held)} seeds, median from {np.median(held) / 1000:.0f}k" if held else "held by 0 seeds")
        reach = (f"first reached by {len(first)} seeds, between {min(first) / 1000:.0f}k and {max(first) / 1000:.0f}k"
                 if first else "never reached")
        print(f"  {title:<42} {label:<12} {text:<40} {reach:<52} quarters " + " ".join(f"{q:.2f}" for q in quarters))

print("\ntables written to", tables_dir)
