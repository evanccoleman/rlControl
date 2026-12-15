"""Differences between agents on the docking task, as quoted in the paper's text, with the checks behind them
(the docking stage: three agents, four observation cells, ten seeds, 2M steps, 40 tests of 100 episodes).

    python study/paper/docking_contrasts.py DOCKING_OUTPUTS [DOCKING_OUTPUTS ...]

Reads training_runs/docking__<condition>__<arm>__<variant>__s<seed>/evaluations.csv from every folder given.
"Last quarter" = the 10 tests from 1.55M to 2M steps. Intervals: 95% bootstrap over seeds, 10,000 draws, each arm
resampled on its own (the arms do not share anything by seed but the test episodes).
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np

ROOTS = sys.argv[1:]
CELLS = [("dock_full", "base", "full state"), ("dock_novel", "base", "hidden, fixes alone"),
         ("dock_novel", "fixchange", "hidden, with the change"), ("dock_outage", "fixchange", "outages, with the change")]
ARMS = [("ppo", "PPO, no memory"), ("ppo_stack", "PPO, 4-frame stack"), ("rppo", "RecurrentPPO")]
REFERENCE = {  # reference controllers on the same 100 test episodes (study/reference_scores.py): return, steps to dock
    "full state": [("full state", 47.6, 120)],
    "hidden, with the change": [("fix + change, no memory", 46.5, 124), ("Kalman filter", 46.6, 122)],
    "outages, with the change": [("fix + change, no memory (coasts when blind)", 37.0, 178), ("Kalman filter", 46.6, 122)],
}

groups = defaultdict(list)
for root in ROOTS:
    for folder in sorted(glob.glob(os.path.join(root, "training_runs", "docking__*__s[0-9]*"))):
        parts = os.path.basename(folder).split("__")
        if len(parts) != 5:
            continue
        _, condition, arm, variant, seed = parts
        with open(os.path.join(folder, "evaluations.csv")) as f:
            rows = list(csv.DictReader(f))
        data = {}
        for column in rows[0]:
            try:
                data[column] = np.array([float(r[column]) if r[column] not in ("", "nan") else np.nan for r in rows])
            except ValueError:
                pass
        groups[(condition, variant, arm)].append((int(seed[1:]), data))
groups = {k: sorted(v, key=lambda x: x[0]) for k, v in groups.items()}
assert all(len(v) == 10 and [s for s, _ in v] == list(range(100, 110)) for v in groups.values()), "seeds"
assert all(len(d["docked"]) == 40 and d["asked_steps"][-1] == 2_000_000 for v in groups.values() for _, d in v), "tests"
print(f"{sum(len(v) for v in groups.values())} runs in {len(groups)} groups, 10 seeds each, 40 tests each, last at 2,000,000 steps")

LAST = slice(30, 40)


def per_seed(cell, arm, column):
    return np.array([np.nanmean(d[column][LAST]) if np.any(~np.isnan(d[column][LAST])) else np.nan
                     for _, d in groups[(cell[0], cell[1], arm)]])


def diff_interval(a, b, draws=10_000, seed=0):
    rng = np.random.default_rng(seed)
    res = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(draws)]
    lo, hi = np.percentile(res, [2.5, 97.5])
    return float(a.mean() - b.mean()), float(lo), float(hi)


print("\n== 1. Differences between arms over the last quarter (first - second), with 95% intervals ==")
for cell in CELLS:
    print(f"-- {cell[2]} --")
    for first, second in (("rppo", "ppo"), ("ppo_stack", "ppo"), ("rppo", "ppo_stack")):
        names = dict(ARMS)
        for column, unit, fmt in (("docked", "docked share", "+.3f"), ("mean_return", "return", "+.1f")):
            d, lo, hi = diff_interval(per_seed(cell, first, column), per_seed(cell, second, column))
            flag = "  (interval excludes 0)" if lo > 0 or hi < 0 else ""
            print(f"  {names[first]:<19} - {names[second]:<19} {unit:<13} {format(d, fmt):>8} [{format(lo, fmt)}, {format(hi, fmt)}]{flag}")

print("\n== 2. Against the reference controllers (same 100 test episodes): return and steps to dock over the last quarter ==")
for cell in CELLS:
    if cell[2] not in REFERENCE:
        continue
    print(f"-- {cell[2]} --")
    for name, ret, steps in REFERENCE[cell[2]]:
        print(f"  reference: {name:<44} return {ret:6.1f}   steps {steps}")
    for arm, label in ARMS:
        r, s, dk = per_seed(cell, arm, "mean_return"), per_seed(cell, arm, "steps_to_dock"), per_seed(cell, arm, "docked")
        best = REFERENCE[cell[2]][-1]
        print(f"  {label:<55} return {r.mean():6.1f}   steps {np.nanmean(s):5.0f}   docked {dk.mean():.3f}   "
              f"return short of the {best[0]}: {best[1] - r.mean():6.1f}   best seed {r.max():5.1f}")

print("\n== 3. Fixes alone: did any run dock at all? Highest docked share in any single test, by seed; and how episodes end ==")
cell = CELLS[1]
for arm, label in ARMS:
    runs = groups[(cell[0], cell[1], arm)]
    top = [float(np.max(d["docked"])) for _, d in runs]
    print(f"  {label:<20} highest in any test, by seed: {' '.join(f'{v:.2f}' for v in top)}   tests with any docking: "
          f"{sum(int(np.sum(d['docked'] > 0)) for _, d in runs)} of {40 * len(runs)}")
    print(f"  {'':<20} last quarter: lost {per_seed(cell, arm, 'lost').mean():.2f}, timed out {per_seed(cell, arm, 'timeout').mean():.2f}, "
          f"episode length {per_seed(cell, arm, 'mean_length').mean():.0f} of 500, return {per_seed(cell, arm, 'mean_return').mean():.0f}")
    by_step = [np.mean([d["mean_return"][i] for _, d in runs]) for i in (9, 19, 29, 39)]
    lost_by_step = [np.mean([d["lost"][i] for _, d in runs]) for i in (9, 19, 29, 39)]
    print(f"  {'':<20} return at 0.5M, 1M, 1.5M, 2M: {' '.join(f'{v:7.0f}' for v in by_step)}   lost share: {' '.join(f'{v:.2f}' for v in lost_by_step)}")

print("\n== 4. Outages: the LSTM seed by seed over the last quarter (10 tests each) ==")
cell = CELLS[3]
print("  seed  mean  lowest highest  tests>=95%  last test  return  steps to dock   first test >=95% (k steps)")
for seed, d in groups[(cell[0], cell[1], "rppo")]:
    q = d["docked"][LAST]
    first = next((int(d["asked_steps"][i] // 1000) for i in range(40) if d["docked"][i] >= 0.95), None)
    print(f"  {seed}  {q.mean():.2f}   {q.min():.2f}    {q.max():.2f}      {int(np.sum(q >= 0.95)):>2}        {q[-1]:.2f}    {np.nanmean(d['mean_return'][LAST]):6.1f}"
          f"     {np.nanmean(d['steps_to_dock'][LAST]):5.0f}          {first}")
allq = np.array([d["docked"][LAST] for _, d in groups[(cell[0], cell[1], "rppo")]])
print(f"  tests in the last quarter at 95% or more: {int(np.sum(allq >= 0.95))} of {allq.size}; under 50%: {int(np.sum(allq < 0.5))}; at 0: {int(np.sum(allq == 0))}")
print("  the same for PPO without memory:")
allp = np.array([d["docked"][LAST] for _, d in groups[(cell[0], cell[1], "ppo")]])
print(f"  tests in the last quarter at 95% or more: {int(np.sum(allp >= 0.95))} of {allp.size}; under 50%: {int(np.sum(allp < 0.5))}; at 0: {int(np.sum(allp == 0))}")
print("  mean docked share over the ten seeds, every fourth test (0.2M steps apart):")
for arm, label in ARMS:
    runs = groups[(cell[0], cell[1], arm)]
    print(f"  {label:<20}", " ".join(f"{np.mean([d['docked'][i] for _, d in runs]):.2f}" for i in range(3, 40, 4)))
print("  seeds at 95% or more over each quarter of training (tests 1-10, 11-20, 21-30, 31-40), and mean docked share:")
for arm, label in ARMS:
    runs = groups[(cell[0], cell[1], arm)]
    parts = []
    for k in range(4):
        vals = np.array([d["docked"][10 * k:10 * k + 10].mean() for _, d in runs])
        parts.append(f"{int(np.sum(vals >= 0.95))} seeds, {vals.mean():.2f}")
    print(f"  {label:<20}", " | ".join(parts))

print("\n== 5. When docking, how well: clean share of docked episodes, steps to dock and delta-v over the last quarter ==")
for cell in CELLS:
    if cell[2] == "hidden, fixes alone":
        continue
    for arm, label in ARMS:
        dk, clean = per_seed(cell, arm, "docked"), per_seed(cell, arm, "docked_clean")
        if dk.mean() < 0.01:
            continue
        print(f"  {cell[2]:<26}{label:<20} docked {dk.mean():.3f}   of those within the speed rule {np.sum(clean) / np.sum(dk):.2f}   "
              f"steps {np.nanmean(per_seed(cell, arm, 'steps_to_dock')):4.0f}   delta-v {np.nanmean(per_seed(cell, arm, 'delta_v')):.2f} m/s")

print("\n== 5b. Steps to dock and delta-v two ways: median over the seeds that docked (the collector's table) and mean over them ==")
for cell in CELLS:
    for arm, label in ARMS:
        s, dv, dk = per_seed(cell, arm, "steps_to_dock"), per_seed(cell, arm, "delta_v"), per_seed(cell, arm, "docked")
        if np.all(np.isnan(s)):
            continue
        print(f"  {cell[2]:<26}{label:<20} seeds that docked {int(np.sum(~np.isnan(s))):>2}   steps: median {np.nanmedian(s):6.1f}  mean {np.nanmean(s):6.1f}"
              f"  (lowest {np.nanmin(s):.0f}, highest {np.nanmax(s):.0f})   delta-v: median {np.nanmedian(dv):.2f}  mean {np.nanmean(dv):.2f} m/s")

print("\n== 6. How long each arm takes to learn: step from which 95% docking holds to the end, median over seeds that hold (k steps) ==")
for cell in CELLS:
    for arm, label in ARMS:
        holds = []
        for _, d in groups[(cell[0], cell[1], arm)]:
            ok = d["docked"] >= 0.95
            if ok[-1]:
                i = 39
                while i > 0 and ok[i - 1]:
                    i -= 1
                holds.append(d["asked_steps"][i] / 1000)
        if holds:
            print(f"  {cell[2]:<26}{label:<20} {len(holds):>2} of 10 hold at the end; from a median of {np.median(holds):5.0f}k (range {min(holds):.0f}k to {max(holds):.0f}k)")
        else:
            print(f"  {cell[2]:<26}{label:<20}  0 of 10 hold at the end")

print("\n== 7. Wall time per run, hours ==")
for arm, label in ARMS:
    hours = [d["wall_seconds"][-1] / 3600 for key, v in groups.items() if key[2] == arm for _, d in v]
    print(f"  {label:<20} mean {np.mean(hours):.2f} (lowest {min(hours):.2f}, highest {max(hours):.2f}); total {np.sum(hours):.0f} core-hours over {len(hours)} runs")
