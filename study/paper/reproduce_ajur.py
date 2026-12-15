"""Rebuild AJUR tables, data figures and contrasts from the 300 archived runs."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "study/paper/ajur_assets"
OUT = ROOT / "outputs/ajur_replay"
ARCHIVES = {
    "docking.zip": "ac1d59bd6884db47fecd2466f4f9de3956f8de82a557e1e2c7d5c14056f2f9f2",
    "ajur_remaining_runs.zip": "25b8b0323dbedfbe703eb46a17d2ab5330d04b8c594ff64ff06c734cda66f008",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def restore():
    manifest = read_csv(ROOT / "study/manifest.csv")
    missing = sorted({r["params_file"] for r in manifest if not (ROOT / r["params_file"]).is_file()})
    require(not missing, f"Missing configurations: {missing}")
    main = {r["run_name"]: r for r in manifest if r["stage"] in ("halfcheetah", "docking")}
    require(len(main) == 300 and sum(r["stage"] == "docking" for r in main.values()) == 120,
            "Expected 180 HalfCheetah and 120 docking runs")
    seen = set()
    count = 0
    for filename, expected in ARCHIVES.items():
        path = ROOT / "saved_outputs" / filename
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Archive checksum mismatch: {path}")
        with ZipFile(path) as z:
            entries = set(z.namelist())
            for name, r in main.items():
                prefix = f"outputs/training_runs/{name}/"
                if prefix + "evaluations.csv" not in entries:
                    continue
                require(name not in seen, "Duplicate run " + name)
                seen.add(name)
                folder = OUT / "training_runs" / name
                folder.mkdir(parents=True, exist_ok=True)
                for f in ("details.json", "evaluations.csv", "each_agent_steps.txt",
                          "each_agent_avgs.txt", "cross_agent_avgs.txt"):
                    (folder / f).write_bytes(z.read(prefix + f))
                meta = json.loads((folder / "details.json").read_bytes())
                params = json.loads((ROOT / r["params_file"]).read_bytes())
                cmd = r["command"].split(" >")[0].removeprefix("python ")
                require(meta["finished"] and meta["run_name"] == name and
                        meta["hyperparameters"] == params and meta["command"] == cmd,
                        f"Manifest or setting mismatch in {name}")
                rows = read_csv(folder / "evaluations.csv")
                step = 10000 if r["stage"] == "halfcheetah" else 50000
                require([int(x["asked_steps"]) for x in rows] == list(range(step, int(r["steps"]) + 1, step))
                        and all(x["seed"] == r["seed"] for x in rows), f"Invalid checkpoints in {name}")
                count += len(rows)
    require(seen == set(main), f"Missing runs: {sorted(set(main) - seen)}")
    print(f"Verified {len(seen)} main runs and {count:,} checkpoint records.", flush=True)


def run(script, *args, log=None):
    cmd = [sys.executable, str(ROOT / "study" / script), *map(str, args)]
    if log:
        with (OUT / log).open("w", encoding="utf-8") as output:
            subprocess.run(cmd, cwd=ROOT, check=True, stdout=output)
    else:
        subprocess.run(cmd, cwd=ROOT, check=True)


def format_tables():
    # Preserve tables.py estimates, adapting columns and labels to the revised manuscript.
    refs = iter(["true state", "best tested static position law", "two-fix estimate",
                 "fix/change estimate; no action correction", "Kalman filter",
                 "fix/change estimate; coast when pair unavailable", "eight-step least squares",
                 "Kalman filter"])
    for file, table in (("tab_halfcheetah_body.tex", 4), ("tab_docking_body.tex", 5)):
        lines = []
        for line in (OUT / "original" / file).read_text().splitlines():
            if " & " in line:
                fields = line.split(" & ")
                if table == 4:
                    del fields[1]
                elif "Reference:" in fields[0]:
                    fields[0] = r"\parbox[t]{.25\linewidth}{\raggedright Reference: " + next(refs) + "}"
                for i, value in enumerate(fields):
                    if " (" in value and " to " in value:
                        fields[i] = r"\shortstack{" + value.replace(" (", r"\\(") + "}"
                line = " & ".join(fields)
            lines.append(line)
        (OUT / f"table{table}_body.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def outcomes(reference):
    # The denominator is all evaluation episodes, including unsuccessful attempts.
    refs = {(r["condition"], r["controller"]): r for r in read_csv(reference)}
    rows = [r for r in read_csv(OUT / "summary/runs.csv") if r["stage"] == "docking"]
    cells = [
        ("Position and velocity", "dock_full", "base", [("full state", "true state")]),
        ("Position only", "dock_novel", "base",
         [("no memory", "static position law"), ("2 frames", "two-fix estimate")]),
        ("Position and position difference", "dock_novel", "fixchange",
         [("fix + change, no memory", "fix/change estimate"), ("Kalman filter", "Kalman filter")]),
        ("Position and difference, with 32-step outages", "dock_outage", "fixchange",
         [("fix + change, no memory", "fix/change; coasting"), ("8 frames", "eight-step estimate"),
          ("Kalman filter", "Kalman filter")]),
    ]
    lines, outage = [], {}
    columns = ["docked", "docked_clean", "fast_arrival"]
    for title, condition, variant, controllers in cells:
        lines.extend([r"\hline", r"\multicolumn{4}{l}{\textbf{" + title + r"}} \\"])
        for key, label in controllers:
            r = refs[condition, key]
            entries = [f"{100 * float(r[c]):.1f}" for c in columns]
            lines.append("Reference: " + label + " & " + " & ".join(entries) + r" \\")
        for arm, label in [("ppo", "PPO"), ("ppo_stack", "PPO + stack"), ("rppo", "RPPO")]:
            group = sorted([r for r in rows if (r["condition"], r["variant"], r["arm"])
                            == (condition, variant, arm)], key=lambda r: int(r["seed"]))
            require([int(r["seed"]) for r in group] == list(range(100, 110)), "Invalid seed group")
            rates = np.array([[float(r[c]) for c in columns] for r in group])
            require(np.isfinite(rates).all() and (rates[:, 1] <= rates[:, 0]).all(), "Invalid outcomes")
            mean, sd = rates.mean(axis=0) * 100, rates.std(axis=0, ddof=1) * 100
            fields = [r"\quad " + label, f"{mean[0]:.1f}"] + [
                "$" + rf"{mean[i]:.1f}\pm{sd[i]:.1f}$" for i in (1, 2)]
            lines.append(" & ".join(fields) + r" \\")
            if condition == "dock_outage":
                outage[arm] = rates
    (OUT / "table6_body.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    messages = []
    for i, metric in enumerate(columns[:2]):
        a, b = outage["rppo"][:, i], outage["ppo"][:, i]
        rng = np.random.default_rng(0)
        draws = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(10000)]
        lo, hi = 100 * np.percentile(draws, [2.5, 97.5])
        messages.append(f"Outages, RPPO minus PPO, {metric}: {100*(a.mean()-b.mean()):.1f} "
                        f"percentage points (95% interval {lo:.1f} to {hi:.1f})")
    print(*messages, sep="\n")
    (OUT / "outage_contrasts.txt").write_text("\n".join(messages) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Rerun reference controllers and diagnostics")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    restore()
    run("collect_results.py", "--output_dir", OUT)
    reference = OUT / "summary/reference.csv"
    if args.full:
        run("reference_scores.py", "--output_dir", OUT, log="reference.log")
        run("../envs/docking_env.py", "--afrl", ROOT / "envs/afrl_check/afrl_docking_reference.npz",
            log="afrl.log")
        for script in ("halfcheetah_frame_differences", "frame_change_scale"):
            run("paper/" + script + ".py", log=script + ".log")
    else:
        shutil.copyfile(ASSETS / "reference.csv", reference)
    inputs = ["--halfcheetah", OUT, "--docking", OUT]
    run("paper/tables.py", *inputs, "--reference", reference, "--out", OUT / "original", log="tables.log")
    format_tables()
    outcomes(reference)
    for name in ("halfcheetah_contrasts", "docking_contrasts"):
        run("paper/" + name + ".py", OUT, log=name + ".txt")
    run("paper/figures.py", *inputs, "--out", OUT / "figures", "--fonts", ASSETS / "fonts")
    shutil.copyfile(ASSETS / "manuscript_figures/fig1_halfcheetah.png", OUT / "figures/fig1_halfcheetah.png")
    print(f"AJUR outputs: {OUT}")


if __name__ == "__main__":
    main()
