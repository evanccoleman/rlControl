"""Differences between agents on HalfCheetah, as quoted in the paper's text, with the checks behind them.

    python study/paper/halfcheetah_contrasts.py HC_OUTPUTS

HC_OUTPUTS is an outputs folder holding the 180 runs of the halfcheetah stage (9 agents x 2 conditions x 10 seeds,
seeds 100 to 109, 1M steps each), in which `python study/collect_results.py --output_dir HC_OUTPUTS --stage halfcheetah`
has written summary/summary_halfcheetah.csv.

Reads HC_OUTPUTS/training_runs/halfcheetah__<condition>__<arm>__base__s<seed>/evaluations.csv (100 tests of 10
episodes, one every 10,000 steps). Score of a run = mean test return over its last 5 tests (960k to 1M steps), as the
collector defines it. Differences of means carry 95% percentile intervals from 20,000 bootstrap draws, seeds resampled
within each agent. The generator's seed is fixed and the draws are made in the order printed, so the numbers are the
same on every run.

Sections: 0 completeness, 1 scores by cell against the collector's table, 2 what removing velocities costs each agent,
3 differences between agents (the intervals quoted in the paper), 4 scores by seed, 5 shape of learning, 6 wall time.
Everything read here is data: it is parsed as numbers and never executed.
"""
import csv
import glob
import os
import sys

import numpy as np

OUT = sys.argv[1]
CONDITIONS = [("hc_full", "full state"), ("hc_novel", "velocities removed")]
ARMS = [("ppo", "PPO", "none", "PPO"), ("ppo_stack", "PPO, 4-frame stack", "stack", "PPO"),
        ("rppo", "RecurrentPPO", "LSTM", "PPO"),
        ("customddpg", "CustomDDPG", "none", "DDPG"), ("ddpg", "DDPG (SB3)", "none", "DDPG"),
        ("frameddpg", "FrameDDPG", "stack", "DDPG"),
        ("td3", "TD3", "none", "TD3"), ("td3_stack", "TD3, 4-frame stack", "stack", "TD3"),
        ("sac", "SAC", "none", "SAC")]
NAME = {a: n for a, n, _, _ in ARMS}
LAST = 5
rng = np.random.default_rng(20261130)


def load(condition, arm):
    """{seed: (asked_steps, mean_return, own_steps, hours)} for the finished runs of one cell."""
    runs = {}
    pattern = os.path.join(OUT, "training_runs", f"halfcheetah__{condition}__{arm}__base__s[0-9]*")
    for folder in sorted(glob.glob(pattern)):
        seed = int(folder.rsplit("__s", 1)[1])
        with open(os.path.join(folder, "evaluations.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        runs[seed] = (np.array([int(r["asked_steps"]) for r in rows]),
                      np.array([float(r["mean_return"]) for r in rows]),
                      np.array([int(r["steps"]) for r in rows]),
                      float(rows[-1]["wall_seconds"]) / 3600.0)
    return runs


def iqm(x):
    x = np.sort(np.asarray(x, float))
    cut = int(0.25 * len(x))
    return float(x[cut:len(x) - cut].mean())


def boot_diff(a, b, n=20000):
    """Difference of means a - b with a 95% percentile interval, seeds resampled within each arm."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    da = a[rng.integers(0, len(a), (n, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), (n, len(b)))].mean(1)
    lo, hi = np.percentile(da - db, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi)


data = {(c, a): load(c, a) for c, _ in CONDITIONS for a, *_ in ARMS}
score = {k: {s: float(v[1][-LAST:].mean()) for s, v in runs.items()} for k, runs in data.items()}

print("== 0. Completeness ==")
total = 0
for (c, a), runs in data.items():
    total += len(runs)
    tests = sorted({len(v[0]) for v in runs.values()})
    last = sorted({int(v[0][-1]) for v in runs.values()})
    own = [int(v[2][-1]) for v in runs.values()]
    if len(runs) != 10 or tests != [100] or last != [1_000_000]:
        print(f"  CHECK {c} {a}: runs {len(runs)} tests {tests} last asked step {last}")
    if set(runs) != set(range(100, 110)):
        print(f"  CHECK {c} {a}: seeds {sorted(runs)}")
    if min(own) < 1_000_000 or max(own) > 1_010_000:
        print(f"  CHECK {c} {a}: agent's own final step count {min(own)} to {max(own)}")
print(f"  runs read: {total} (18 cells; every unlisted cell has 10 seeds, 100 tests, the last at 1,000,000 asked steps)")

collector = {}
with open(os.path.join(OUT, "summary", "summary_halfcheetah.csv"), newline="") as f:
    for r in csv.DictReader(f):
        collector[(r["condition"], r["arm"])] = r

print("\n== 1. Score by cell: mean +- SD over 10 seeds (ddof 1) | IQM [collector's 95% interval] | lowest and highest seed ==")
worst = 0.0
for c, clabel in CONDITIONS:
    print(f"-- {clabel} --")
    for a, name, memory, family in ARMS:
        x = np.array(list(score[(c, a)].values()))
        col = collector[(c, a)]
        worst = max(worst, abs(x.mean() - float(col["score_mean"])), abs(iqm(x) - float(col["score_iqm"])))
        sd1, sd0 = x.std(ddof=1), x.std(ddof=0)
        print(f"  {name:<20}{memory:<6} {x.mean():8.0f} +- {sd1:5.0f} (ddof0 {sd0:5.0f}; collector {float(col['score_std']):5.0f})"
              f" | IQM {iqm(x):6.0f} [{float(col['iqm_low']):6.0f}, {float(col['iqm_high']):6.0f}]"
              f" | {x.min():6.0f} to {x.max():6.0f} | {float(col['hours_mean']):.2f} h/run")
print(f"  largest gap between my mean or IQM and the collector's: {worst:.3f}")

print("\n== 2. What removing velocities costs each arm: hidden / full (means), and hidden - full with a 95% interval ==")
for a, name, memory, family in ARMS:
    full = np.array(list(score[("hc_full", a)].values()))
    hid = np.array(list(score[("hc_novel", a)].values()))
    d, lo, hi = boot_diff(hid, full)
    print(f"  {name:<20}{memory:<6} full {full.mean():6.0f}  hidden {hid.mean():6.0f}  kept {hid.mean() / full.mean():5.1%}"
          f"  change {d:7.0f} [{lo:7.0f}, {hi:7.0f}]")

print("\n== 3. Contrasts between arms: difference of mean scores (first - second) with a 95% bootstrap interval ==")
PAIRS = [("ppo_stack", "ppo"), ("rppo", "ppo"), ("rppo", "ppo_stack"), ("frameddpg", "customddpg"), ("td3_stack", "td3"),
         ("customddpg", "ddpg"), ("ppo", "td3"), ("ppo", "sac"), ("frameddpg", "ppo"), ("frameddpg", "rppo"),
         ("td3_stack", "ppo_stack"), ("frameddpg", "td3_stack")]
for c, clabel in CONDITIONS:
    print(f"-- {clabel} --")
    for a, b in PAIRS:
        xa, xb = np.array(list(score[(c, a)].values())), np.array(list(score[(c, b)].values()))
        d, lo, hi = boot_diff(xa, xb)
        flag = "" if lo <= 0 <= hi else "  (interval excludes 0)"
        print(f"  {NAME[a]:<20} - {NAME[b]:<20} {d:7.0f} [{lo:7.0f}, {hi:7.0f}]  ratio {xa.mean() / xb.mean():5.2f}{flag}")

print("\n== 4. Scores by seed (100 to 109) ==")
for c, clabel in CONDITIONS:
    print(f"-- {clabel} --")
    for a, name, memory, family in ARMS:
        print(f"  {name:<20}" + " ".join(f"{score[(c, a)][s]:6.0f}" for s in range(100, 110)))

print("\n== 5. Shape of learning: mean over seeds of the 5-test average ending at each point; best such average; seeds whose")
print("      final score is under 80% of their own best 5-test average (lost ground after a peak) ==")
MARKS = [100_000, 250_000, 500_000, 750_000, 1_000_000]
for c, clabel in CONDITIONS:
    print(f"-- {clabel} --   " + "  ".join(f"{m // 1000:>5}k" for m in MARKS) + "    best  seeds fallen  rise 750k->1M")
    for a, name, memory, family in ARMS:
        at, best, fallen = {m: [] for m in MARKS}, [], 0
        for s, (steps, ret, own, hours) in data[(c, a)].items():
            roll = np.convolve(ret, np.ones(LAST) / LAST, mode="valid")          # roll[i] = mean of tests i..i+4
            for m in MARKS:
                i = int(np.searchsorted(steps, m))                                # index of the test at m steps
                at[m].append(ret[max(0, i - LAST + 1):i + 1].mean())
            best.append(roll.max())
            fallen += int(ret[-LAST:].mean() < 0.8 * roll.max())
        means = [np.mean(at[m]) for m in MARKS]
        print(f"  {name:<20}" + "  ".join(f"{v:6.0f}" for v in means)
              + f"  {np.mean(best):6.0f}  {fallen:>4} of 10    {means[4] - means[3]:+6.0f}")

print("\n== 6. Wall time per run, hours (school workstation, up to 16 at once): mean (lowest to highest) ==")
hours_all = 0.0
for a, name, memory, family in ARMS:
    h = np.array([v[3] for c, _ in CONDITIONS for v in data[(c, a)].values()])
    hours_all += h.sum()
    print(f"  {name:<20}{h.mean():5.2f} ({h.min():.2f} to {h.max():.2f})")
print(f"  total core-hours over the 180 runs: {hours_all:.0f}")
