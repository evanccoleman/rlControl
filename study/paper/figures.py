"""
The paper's three data figures, drawn from the study's result folders with plain matplotlib.

    python study/paper/figures.py --halfcheetah HC_OUTPUTS --docking DOCKING_OUTPUTS [DOCKING_OUTPUTS ...] \
        --out FIGURES_DIR [--fonts FONT_DIR] [--original ORIGINAL_RUNS]

HC_OUTPUTS        an outputs folder holding the 180 runs of the halfcheetah stage
DOCKING_OUTPUTS   one or more outputs folders that together hold the 120 runs of the docking stage
FIGURES_DIR       where the PNG files are written
FONT_DIR          optional folder with EBGaramond-*.ttf, the journal's typeface; without it the default serif is used
ORIGINAL_RUNS     optional: saved_outputs/training_runs. With it the learning curves of the spring 2026 runs are drawn
                  as fig2_initial_curves.png. That figure is not in the paper.

The files, by the number of the figure in the paper:
    fig3_halfcheetah_curves.png   Figure 3 (learning curves on HalfCheetah)
    fig4_halfcheetah_scores.png   Figure 4 (final score of every run on HalfCheetah)
    fig5_docking_curves.png       Figure 5 (share of test episodes docked, over training)
Figure 1 is a picture of the HalfCheetah environment and is not drawn here. Figure 2, the picture of the docking
task, is drawn by docking_task_figure.py. (In drafts without that picture these three were Figures 2, 3 and 4.)

Each figure is 7.0 in wide, the text width of AJUR's page, with lettering of 7 to 8.5 pt.
"""
import argparse
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
parser.add_argument("--original", default=None)
parser.add_argument("--halfcheetah", required=True)
parser.add_argument("--docking", required=True, nargs="+")
parser.add_argument("--out", required=True)
parser.add_argument("--fonts", default=None)
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 8.0,
    "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "axes.linewidth": 0.6, "patch.linewidth": 0.6, "axes.spines.right": False, "axes.spines.top": False,
    "axes.titlelocation": "left", "legend.frameon": False,
    "xtick.major.size": 3.0, "xtick.major.width": 0.6, "ytick.major.size": 3.0, "ytick.major.width": 0.6,
    "savefig.bbox": "tight", "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif",
})
if args.fonts:
    found = [f for f in sorted(glob.glob(os.path.join(args.fonts, "EBGaramond-*.ttf"))) if "[" not in f]
    for f in found:
        font_manager.fontManager.addfont(f)
    if found:
        plt.rcParams["font.family"] = "EB Garamond"

GREY, ORANGE, BLUE, BAND = "#4d4d4d", "#E69F00", "#0072B2", "#ececec"      # no memory, stack, LSTM; scored tests
DASH = (0, (4, 2))
SMALL = plt.rcParams["legend.fontsize"]
LABEL = plt.rcParams["axes.labelsize"]
thousands = FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1000:.0f}k".replace("-", "−"))
plain = FuncFormatter(lambda v, _: f"{v:g}")


def save(fig, name):
    path = os.path.join(args.out, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def family_grid():
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.955, top=0.93, bottom=0.115, wspace=0.08, hspace=0.14)
    return fig, axes


def key(ax, entries, width):
    ax.legend(handles=[Line2D([], [], color=c, linestyle=s, linewidth=width, label=l) for l, c, s in entries],
              loc="upper left", bbox_to_anchor=(0.03, 1.0), fontsize=SMALL, handlelength=2.0, handletextpad=0.5,
              labelspacing=0.25, borderaxespad=0.2)


def row_label(ax, text, x=1.05, colour="black"):
    ax.text(x, 0.5, text, transform=ax.transAxes, rotation=270, ha="left", va="center", fontsize=LABEL,
            color=colour, linespacing=1.15)


# ----------------------------------------------------------------------------------------------
# Optional, not in the paper: the spring 2026 runs, from their saved evaluations (4 seeds, 1,000 evaluations per run)
# ----------------------------------------------------------------------------------------------
INITIAL = [
    ("PPO family (on-policy)", [
        ("PPO", GREY, "-", "ppo_halfcheetah_mdp_2026-02-25_15-09-58", "ppo_halfcheetah_pomdp_2026-02-25_15-09-58"),
        ("RPPO", BLUE, "-", "rppo_halfcheetah_mdp_2026-02-25_15-09-58", "rppo_halfcheetah_pomdp_2026-02-25_15-09-58"),
        ("RPPO, tuned", BLUE, DASH, "tuned_rppo_halfcheetah_mdp_2026-04-14_10-13-12", "tuned_rppo_halfcheetah_pomdp_2026-04-14_10-13-12")]),
    ("DDPG family (off-policy)", [
        ("CustomDDPG", GREY, "-", "customddpg_halfcheetah_mdp_2026-02-25_20-37-11", "customddpg_halfcheetah_pomdp_2026-02-25_20-43-50"),
        ("DDPG (SB3)", GREY, DASH, "ddpg_halfcheetah_mdp_2026-02-23_22-47-35", "ddpg_halfcheetah_pomdp_2026-02-26_09-56-02"),
        ("FrameDDPG", ORANGE, "-", "frameddpg_halfcheetah_mdp_2026-03-19_23-45-45", "frameddpg_halfcheetah_pomdp_2026-03-20_00-22-31"),
        ("FrameDDPG, tuned", ORANGE, DASH, "tuned_frameddpg_halfcheetah_mdp_2026-04-14_10-13-12", "tuned_frameddpg_halfcheetah_pomdp_2026-04-14_10-13-12")]),
    ("TD3 and SAC (off-policy)", [
        ("TD3", GREY, "-", "td3_halfcheetah_mdp_2026-02-25_15-09-58", "td3_halfcheetah_pomdp_2026-02-25_15-09-58"),
        ("SAC", GREY, DASH, "sac_halfcheetah_mdp_2026-02-25_15-09-58", "sac_halfcheetah_pomdp_2026-02-25_15-09-58")])]
WINDOW = 10      # evaluations averaged for display


def initial_curves(run):
    rows = []
    with open(os.path.join(args.original, run, "each_agent_avgs.txt")) as f:
        for line in f:
            values = [float(v) for v in line.split()]
            if values:
                rows.append(values)
    arr = np.array(rows)
    assert arr.shape == (4, 1000), (run, arr.shape)
    blocks = arr.reshape(4, 1000 // WINDOW, WINDOW).mean(axis=2)
    steps = (np.arange(1, 1000 // WINDOW + 1) * WINDOW * 1000) / 1e6
    return steps, blocks


if args.original:
    fig, axes = family_grid()
    for j, (family, lines) in enumerate(INITIAL):
        for i, label in enumerate(("All observations", "Velocities removed")):
            ax = axes[i, j]
            for name, colour, style, mdp, pomdp in lines:
                x, y = initial_curves(mdp if i == 0 else pomdp)
                mean, sd = y.mean(0), y.std(0, ddof=1)
                ax.fill_between(x, mean - sd, mean + sd, color=colour, alpha=0.11, linewidth=0)
                ax.plot(x, mean, color=colour, linestyle=style, linewidth=1.2)
            ax.set_xlim(0, 1.0)
            ax.set_ylim(-2500, 5200)
            ax.set_xticks([0, 0.5, 1.0])
            ax.xaxis.set_major_formatter(plain)
            ax.set_yticks([-2000, 0, 2000, 4000])
            ax.yaxis.set_major_formatter(thousands)
            if i == 0:
                ax.set_title(family)
            else:
                key(ax, [(n, c, s) for n, c, s, _, _ in lines], 1.2)
            if j == 2:
                row_label(ax, label)
    axes[0, 0].set_ylabel("Evaluation return")
    axes[1, 0].set_ylabel("Evaluation return")
    axes[1, 1].set_xlabel("Training steps as plotted in the initial study (millions)")
    save(fig, "fig2_initial_curves.png")


# ----------------------------------------------------------------------------------------------
# Figures 2 and 3 of the paper: HalfCheetah (10 seeds, a test of 10 episodes every 10,000 steps)
# ----------------------------------------------------------------------------------------------
def hc_tests(condition, arm):
    out = []
    pattern = f"{args.halfcheetah}/training_runs/halfcheetah__{condition}__{arm}__base__s[0-9]*"
    for folder in sorted(glob.glob(pattern)):
        with open(os.path.join(folder, "evaluations.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 100 and int(rows[-1]["asked_steps"]) == 1_000_000
        out.append([float(r["mean_return"]) for r in rows])
        steps = np.array([int(r["asked_steps"]) for r in rows])
    assert len(out) == 10, (condition, arm, len(out))
    return steps / 1e6, np.array(out)


FAMILIES = [("PPO family (on-policy)", [("ppo", "PPO", GREY, "-"), ("ppo_stack", "PPO + stack", ORANGE, "-"), ("rppo", "RPPO", BLUE, "-")]),
            ("DDPG family (off-policy)", [("customddpg", "CustomDDPG", GREY, "-"), ("ddpg", "DDPG (SB3)", GREY, DASH), ("frameddpg", "FrameDDPG", ORANGE, "-")]),
            ("TD3 and SAC (off-policy)", [("td3", "TD3", GREY, "-"), ("sac", "SAC", GREY, DASH), ("td3_stack", "TD3 + stack", ORANGE, "-")])]
fig, axes = family_grid()
for i, (condition, label) in enumerate([("hc_full", "Full state"), ("hc_novel", "Velocities removed")]):
    for j, (family, arms) in enumerate(FAMILIES):
        ax = axes[i, j]
        for arm, name, colour, style in arms:
            x, y = hc_tests(condition, arm)
            mean, sd = y.mean(0), y.std(0, ddof=1)
            ax.fill_between(x, mean - sd, mean + sd, color=colour, alpha=0.13, linewidth=0)
            ax.plot(x, mean, color=colour, linestyle=style, linewidth=1.3)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-2000, 13500)
        ax.set_xticks([0, 0.5, 1.0])
        ax.xaxis.set_major_formatter(plain)
        ax.set_yticks(range(0, 12001, 4000))
        ax.yaxis.set_major_formatter(thousands)
        if i == 0:
            ax.set_title(family)
        else:      # the key sits in the lower row, above the curves, where every panel is empty
            key(ax, [(n, c, s) for _, n, c, s in arms], 1.3)
    row_label(axes[i, 2], label)
axes[0, 0].set_ylabel("Test return")
axes[1, 0].set_ylabel("Test return")
axes[1, 1].set_xlabel("Training steps (millions)")
save(fig, "fig3_halfcheetah_curves.png")

ARMS = [("ppo", "PPO", GREY, 0.0), ("ppo_stack", "PPO\n+ stack", ORANGE, 1.0), ("rppo", "RPPO", BLUE, 2.0),
        ("ddpg", "DDPG\n(SB3)", GREY, 3.6), ("customddpg", "Custom\nDDPG", GREY, 4.6), ("frameddpg", "Frame\nDDPG", ORANGE, 5.6),
        ("td3", "TD3", GREY, 7.2), ("td3_stack", "TD3\n+ stack", ORANGE, 8.2), ("sac", "SAC", GREY, 9.8)]
rng = np.random.default_rng(3)      # sideways spread of the dots only
fig, ax = plt.subplots(figsize=(7.0, 3.3))
fig.subplots_adjust(left=0.085, right=0.995, top=0.97, bottom=0.215)
for arm, name, colour, x in ARMS:
    for condition, dx, filled in [("hc_full", -0.2, False), ("hc_novel", 0.2, True)]:
        s = hc_tests(condition, arm)[1][:, -5:].mean(axis=1)          # a run's score: its last 5 tests
        xs = x + dx + rng.uniform(-0.085, 0.085, size=len(s))
        ax.scatter(xs, s, s=13, marker="o", linewidths=0.8, edgecolors=colour,
                   facecolors=colour if filled else "white", alpha=0.9, zorder=3)
        ax.hlines(s.mean(), x + dx - 0.17, x + dx + 0.17, colors="black", linewidth=1.5, zorder=4)
ax.set_xticks([x for *_, x in ARMS])
ax.set_xticklabels([name for _, name, _, _ in ARMS])
ax.set_xlim(-0.65, 10.45)
ax.set_ylim(-1100, 12700)
ax.set_yticks(range(0, 12001, 2000))
ax.yaxis.set_major_formatter(thousands)
ax.set_ylabel("Final test return")
ax.tick_params(axis="x", length=0)
for x0, x1, text in ((-0.45, 2.45, "on-policy"), (3.15, 10.25, "off-policy")):
    ax.plot([x0, x1], [-0.175, -0.175], color="black", linewidth=0.6, transform=ax.get_xaxis_transform(), clip_on=False)
    ax.text((x0 + x1) / 2, -0.19, text, ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=LABEL)
handles = [Line2D([], [], marker="o", linestyle="", markersize=4.2, markerfacecolor="white", markeredgecolor=GREY, label="full state"),
           Line2D([], [], marker="o", linestyle="", markersize=4.2, markerfacecolor=GREY, markeredgecolor=GREY, label="velocities removed"),
           Line2D([], [], color="black", linewidth=1.5, label="mean of 10 seeds"),
           Line2D([], [], marker="s", linestyle="", markersize=4.5, color=GREY, label="no memory"),
           Line2D([], [], marker="s", linestyle="", markersize=4.5, color=ORANGE, label="four-frame stack"),
           Line2D([], [], marker="s", linestyle="", markersize=4.5, color=BLUE, label="LSTM")]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1, fontsize=SMALL, handletextpad=0.5,
          labelspacing=0.3, borderaxespad=0.1, handlelength=1.4)
save(fig, "fig4_halfcheetah_scores.png")


# ----------------------------------------------------------------------------------------------
# Figure 4 of the paper: docking (10 seeds, a test on the same 100 episodes every 50,000 steps)
# ----------------------------------------------------------------------------------------------
DOCK_ARMS = [("ppo", "PPO\n(no memory)", GREY), ("ppo_stack", "PPO + stack\n(four frames)", ORANGE), ("rppo", "RPPO\n(LSTM)", BLUE)]
CELLS = [("dock_full", "base", "Position and velocity"), ("dock_novel", "base", "Velocity hidden:\nposition fixes alone"),
         ("dock_novel", "fixchange", "Velocity hidden:\nfix and its change"), ("dock_outage", "fixchange", "32-step outages:\nfix and its change")]


def dock_tests(condition, variant, arm):
    out = []
    for root in args.docking:
        for folder in sorted(glob.glob(f"{root}/training_runs/docking__{condition}__{arm}__{variant}__s[0-9]*")):
            with open(os.path.join(folder, "evaluations.csv"), newline="") as f:
                rows = list(csv.DictReader(f))
            steps = np.array([int(r["asked_steps"]) for r in rows])
            assert len(rows) == 40 and steps[-1] == 2_000_000
            out.append(np.array([float(r["docked"]) for r in rows]))
    assert len(out) == 10, (condition, variant, arm, len(out))
    return steps / 1e6, 100 * np.array(out)


fig, axes = plt.subplots(3, 4, figsize=(7.0, 4.05), sharex=True, sharey=True)
fig.subplots_adjust(left=0.078, right=0.925, top=0.9, bottom=0.115, wspace=0.12, hspace=0.2)
for i, (arm, arm_label, colour) in enumerate(DOCK_ARMS):
    for j, (condition, variant, cell_label) in enumerate(CELLS):
        ax = axes[i, j]
        x, y = dock_tests(condition, variant, arm)
        ax.axvspan(1.525, 2.0, color=BAND, linewidth=0, zorder=0)       # the 10 tests that are scored
        for run in y:
            ax.plot(x, run, color=colour, linewidth=0.6, alpha=0.55, zorder=2)
        ax.plot(x, y.mean(0), color="black", linewidth=1.4, zorder=3)
        ax.set_xlim(0, 2.0)
        ax.set_ylim(-6, 106)
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 50, 100])
        if i == 0:
            ax.set_title(cell_label)
    row_label(axes[i, 3], arm_label, x=1.07, colour=colour)
axes[1, 0].set_ylabel("Test episodes docked (%)")
axes[2, 1].set_xlabel("Training steps (millions)", x=1.06)
handles = [Line2D([], [], color=GREY, linewidth=0.6, alpha=0.7, label="one seed (of 10)"),
           Line2D([], [], color="black", linewidth=1.4, label="mean of the 10"),
           Patch(facecolor=BAND, edgecolor="none", label="tests scored")]
axes[0, 1].legend(handles=handles, loc="center", bbox_to_anchor=(0.42, 0.58), fontsize=SMALL, handlelength=1.3,
                  handletextpad=0.5, labelspacing=0.35, borderaxespad=0.0)
axes[1, 1].text(0.40, 0.55, "no episode docked\nin any test,\nfor any agent", transform=axes[1, 1].transAxes,
                ha="center", va="center", fontsize=SMALL, color="#4d4d4d", linespacing=1.2)
save(fig, "fig5_docking_curves.png")
