"""
Figure 2 of the paper: a picture of the docking task, drawn with plain matplotlib.

    python study/paper/docking_task_figure.py --out FIGURES_DIR [--fonts FONT_DIR]

FIGURES_DIR   where fig2_docking_task.png is written
FONT_DIR      folder with EBGaramond-*.ttf, the journal's typeface. Without it the default serif is used, which is
              wider: the labels were placed for EB Garamond, so give it for the paper's figure

Three panels, each a closer view than the one before:
    a   where the task takes place: the target on its orbit, and the two directions positions are measured
        along (a sketch, not to scale)
    b   the task to scale, in the plane of the orbit: the shell the chaser starts in, the distance beyond which
        an episode is lost, and one flight
    c   the last metres of that flight and the docking zone
A key under b and c names the marks they share.

Nothing is read from the study's result folders. The flight is flown here: the reference controller that is
given the true state (the "full state" row of reference.csv, with the settings study/reference_scores.py chose)
on test episode 79 of the cell with position and velocity. That episode was picked for the picture: its flight
stays within 3 m of the orbital plane, so a flat picture of it is a fair one, and it comes in from the upper left,
clear of the lines that join panels b and c. The sizes in the picture and the numbers printed on it are read from
the environment and from the flight; only the places of the labels are set by hand, for this flight.

The figure is 7.0 in wide, the text width of AJUR's page, with lettering of 7 to 8.5 pt, like the others.
"""
import argparse
import glob
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, ConnectionPatch, Patch, Wedge

from envs.docking_reference import Controller, braking_curve
from envs.environments import DOCKING_ENV, create_env

NAME = "fig2_docking_task.png"
EPISODE = 79
BLUE, GREEN, INK, NOTE, EARTH = "#0072B2", "#009E73", "#222222", "#4d4d4d", "#d9d9d9"
DASH = (0, (4, 2.5))
STYLE = {
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 8.0,
    "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
    "axes.linewidth": 0.6, "patch.linewidth": 0.6, "axes.titlelocation": "left", "legend.frameon": False,
    "xtick.major.size": 3.0, "xtick.major.width": 0.6, "ytick.major.size": 3.0, "ytick.major.width": 0.6,
    "savefig.bbox": "tight", "savefig.dpi": 400, "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif",
}
BASE, SMALL = STYLE["font.size"], STYLE["legend.fontsize"]


def set_style(fonts=None):
    """The lettering and line weights of the paper's figures, starting from matplotlib's defaults."""
    matplotlib.rcdefaults()
    plt.rcParams.update(STYLE)
    if fonts:
        found = [f for f in sorted(glob.glob(os.path.join(fonts, "EBGaramond-*.ttf"))) if "[" not in f]
        for f in found:
            font_manager.fontManager.addfont(f)
        if found:
            plt.rcParams["font.family"] = "EB Garamond"
            return
    print("note: drawn without the journal's typeface (--fonts). The labels were placed for EB Garamond, "
          "and in a wider typeface some of them touch.")


def reference_flight(episode=EPISODE, test_seed=10_000):
    """States (steps + 1, 6) of one test episode flown by the full-state reference controller, and its outcome."""
    env = create_env(env_type=DOCKING_ENV, quiet=True)
    scenario = env.unwrapped.scenario
    pilot = Controller(scenario, "truth", law=braking_curve(scenario, 0.75, 0.08, gain=0.5), fallback="coast")
    env.reset(seed=test_seed)                      # as the study's tests do
    for _ in range(episode):
        _, info = env.reset()
    pilot.reset()
    states, done = [info["state"].copy()], False
    while not done:
        _, _, terminated, truncated, info = env.step(pilot.act(info))
        states.append(info["state"].copy())
        done = terminated or truncated
    return scenario, np.array(states), info["outcome"]


def letter(ax, text, left):
    """A bold panel letter beside the first line of the panel's two-line title."""
    ax.text(left, 1.097, text, transform=ax.transAxes, ha="right", va="baseline", fontsize=BASE + 1, fontweight="bold")


def note(ax, text, at, to=None, ha="left", va="center", colour=NOTE):
    """A label at `at`, with a thin leader to `to` when one is given (both in data units)."""
    if to is None:
        return ax.text(*at, text, ha=ha, va=va, fontsize=SMALL, color=colour, linespacing=1.1)
    return ax.annotate(text, xy=to, xytext=at, ha=ha, va=va, fontsize=SMALL, color=colour, linespacing=1.1,
                       arrowprops=dict(arrowstyle="-", color=NOTE, linewidth=0.5, shrinkA=1.5, shrinkB=1.5))


def draw(fonts=None):
    """Returns the figure and the flight it shows."""
    set_style(fonts)
    scenario, states, outcome = reference_flight()
    x, y = states[:, 0], states[:, 1]              # away from the Earth; along the direction of travel
    distance = np.linalg.norm(states[:, :3], axis=1)
    speed = np.linalg.norm(states[:, 3:], axis=1)
    steps = len(states) - 1
    inner, outer = scenario.start_distance
    altitude = (scenario.orbit_radius - 6.378e6) / 1e3

    width, height, side, bottom = 7.0, 3.34, 2.12, 0.86
    fig = plt.figure(figsize=(width, height))
    place = lambda left, w: fig.add_axes([left / width, bottom / height, w / width, side / height])  # noqa: E731
    ax_a, ax_b, ax_c = place(0.20, 1.25), place(2.07, side), place(4.39, side)

    # a: the setting, not to scale. Lengths are in inches of the page.
    ax_a.set_xlim(0, 1.25)
    ax_a.set_ylim(0, side)
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    centre, ground, orbit = (0.62, -1.95), 2.55, 3.22
    across = np.linspace(0, 1.25, 200)
    arc = lambda radius, at=across: centre[1] + np.sqrt(radius**2 - (at - centre[0])**2)  # noqa: E731
    ax_a.fill_between(across, 0, arc(ground), fc=EARTH, ec="none")
    ax_a.plot(across, arc(ground), color=NOTE, lw=0.6)
    ax_a.plot(across, arc(orbit), color=NOTE, lw=0.6, ls=DASH)
    target = (centre[0], centre[1] + orbit)
    ax_a.plot(*target, marker="+", color=INK, ms=7, mew=1.0)
    for dx, dy in ((0.0, 0.52), (0.48, 0.0)):
        ax_a.annotate("", xy=(target[0] + dx, target[1] + dy), xytext=target,
                      arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=1.0, shrinkA=3.5, shrinkB=0, mutation_scale=7))
    ax_a.text(target[0] + 0.06, target[1] + 0.40, "x: away from\nthe Earth", ha="left", va="center", fontsize=SMALL,
              color=BLUE, linespacing=1.1)
    ax_a.text(target[0] + 0.30, target[1] - 0.10, "y: direction\nof travel", ha="center", va="top", fontsize=SMALL,
              color=BLUE, linespacing=1.1)
    ax_a.text(target[0] - 0.08, target[1] - 0.07, "target", ha="right", va="top", fontsize=SMALL, color=INK)
    ax_a.text(0.02, arc(orbit, 0.02) + 0.045, "orbit", ha="left", va="bottom", fontsize=SMALL, color=NOTE)
    span = 0.22
    ax_a.annotate("", xy=(span, arc(orbit, span)), xytext=(span, arc(ground, span)),
                  arrowprops=dict(arrowstyle="<->", color=NOTE, linewidth=0.5, shrinkA=0, shrinkB=0, mutation_scale=5))
    ax_a.text(span + 0.05, (arc(ground, span) + arc(orbit, span)) / 2, f"{altitude:.0f} km", ha="left", va="center",
              fontsize=SMALL, color=NOTE)
    ax_a.text(centre[0], 0.33, "Earth", ha="center", va="center", fontsize=SMALL, color=INK)
    ax_a.text(centre[0], 0.04, "(not to scale)", ha="center", va="bottom", fontsize=SMALL, color=NOTE)
    ax_a.set_title("Positions are measured\nfrom the orbiting target", linespacing=1.1)

    # b: the task to scale, in the orbital plane
    reach = 1.08 * scenario.lost_distance
    ax_b.set_xlim(-reach, reach)
    ax_b.set_ylim(-reach, reach)
    ax_b.set_aspect("equal")
    ax_b.add_patch(Wedge((0, 0), outer, 0, 360, width=outer - inner, fc=BLUE, alpha=0.13, ec="none"))
    ax_b.add_patch(Circle((0, 0), scenario.lost_distance, fill=False, ec=INK, lw=0.8, ls=DASH))
    ax_b.plot(y, x, color=BLUE, lw=1.2, solid_capstyle="round")
    ax_b.plot(y[::10], x[::10], ls="none", marker="o", ms=2.6, mfc=BLUE, mec="white", mew=0.3)
    ax_b.plot([0], [0], marker="+", color=INK, ms=7, mew=1.0)
    ticks = [-scenario.lost_distance, -outer, 0, outer, scenario.lost_distance]
    ax_b.set_xticks(ticks)
    ax_b.set_yticks(ticks)
    ax_b.set_xlabel("along the direction of travel, y (m)")
    ax_b.set_ylabel("away from the Earth, x (m)", labelpad=1)
    fastest = int(np.argmax(speed))
    note(ax_b, f"fastest here,\n{speed[fastest]:.1f} m/s", at=(8, 150), to=(y[fastest], x[fastest]), va="center")
    ax_b.set_title(f"The chaser starts {inner:g} to {outer:g} m away\nand has {scenario.max_steps * scenario.dt:g} s to reach the target",
                   linespacing=1.1)

    # c: the last metres of the same flight, from where it enters the view
    view = 3.3 * scenario.dock_radius
    ax_c.set_xlim(-view, view)
    ax_c.set_ylim(-view, view)
    ax_c.set_aspect("equal")
    ax_c.yaxis.tick_right()
    ax_c.yaxis.set_label_position("right")
    ax_c.add_patch(Circle((0, 0), scenario.dock_radius, fc=GREEN, alpha=0.30, ec="none"))
    ax_c.add_patch(Circle((0, 0), scenario.dock_radius, fill=False, ec=GREEN, lw=0.8))
    first = int(np.argmax(np.maximum(np.abs(x), np.abs(y)) < view))        # the first step inside the view
    before, after = np.abs(states[first - 1, :2]), np.abs(states[first, :2])
    share = max((b - view) / (b - a) for b, a in zip(before, after) if b > view)    # where that step crosses the edge
    edge = (y[first - 1] + share * (y[first] - y[first - 1]), x[first - 1] + share * (x[first] - x[first - 1]))
    ax_c.plot(np.r_[edge[0], y[first:]], np.r_[edge[1], x[first:]], color=BLUE, lw=1.2, solid_capstyle="round")
    ax_c.plot(y[first:], x[first:], ls="none", marker="o", ms=2.6, mfc=BLUE, mec="white", mew=0.3)
    ax_c.plot([0], [0], marker="+", color=INK, ms=7, mew=1.0)
    ax_c.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax_c.set_yticks([-3, -2, -1, 0, 1, 2, 3])
    ax_c.set_xlabel("y (m)")
    ax_c.set_ylabel("x (m)", labelpad=2)
    note(ax_c, f"docked after {steps} s,\nmoving at {speed[-1]:.2f} m/s", at=(0.25, 2.5), to=(y[-1], x[-1]), va="center")
    note(ax_c, f"docking zone: within\n{scenario.dock_radius:g} m of the target", at=(0, -1.25), ha="center", va="top", colour=INK)
    ax_c.set_title(f"To dock, it must be within {scenario.dock_radius:g} m\nand slower than {scenario.dock_speed:g} m/s",
                   linespacing=1.1)

    # c is an enlargement of the middle of b
    for corner in ((0, 0), (0, 1)):
        fig.add_artist(ConnectionPatch(xyA=(0, 0), coordsA=ax_b.transData, xyB=corner, coordsB=ax_c.transAxes,
                                       color=NOTE, linewidth=0.5, alpha=0.7))
    letter(ax_a, "a", -0.04 * side / 1.25)
    letter(ax_b, "b", -0.04)
    letter(ax_c, "c", -0.04)

    # one key for the marks of b and c, under them
    key = [Patch(fc=BLUE, alpha=0.13, ec="none", label=f"where the chaser may start ({inner:g} to {outer:g} m)"),
           Line2D([], [], color=INK, lw=0.8, ls=DASH, label=f"beyond this, the episode is lost ({scenario.lost_distance:g} m)"),
           Line2D([], [], color=BLUE, lw=1.2, marker="o", ms=2.6, mfc=BLUE, mec="white", mew=0.3,
                  label="one flight, with a dot every 10 s in b and every second in c"),
           Line2D([], [], color=INK, ls="none", marker="+", ms=7, mew=1.0, label="target")]
    fig.legend(handles=key, loc="lower center", bbox_to_anchor=(4.29 / width, 0.02 / height), ncol=2, fontsize=SMALL,
               handlelength=1.7, handletextpad=0.5, columnspacing=1.5, labelspacing=0.35, borderaxespad=0.0)
    flight = dict(states=states, outcome=outcome, steps=steps, start_distance=float(distance[0]),
                  start_speed=float(speed[0]), top_speed=float(speed.max()), final_speed=float(speed[-1]),
                  final_distance=float(distance[-1]), largest_z=float(np.abs(states[:, 2]).max()),
                  largest_z_near=float(np.abs(states[first:, 2]).max()))
    return fig, flight


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--out", required=True)
    parser.add_argument("--fonts", default=None)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig, flight = draw(args.fonts)
    path = os.path.join(args.out, NAME)
    fig.savefig(path)
    plt.close(fig)
    print(f"flight shown: test episode {EPISODE}, {flight['outcome']['status']} after {flight['steps']} s; "
          f"start {flight['start_distance']:.1f} m at {flight['start_speed']:.2f} m/s; "
          f"top speed {flight['top_speed']:.2f} m/s; arrives at {flight['final_distance']:.2f} m and "
          f"{flight['final_speed']:.3f} m/s; never more than {flight['largest_z']:.1f} m out of the orbital plane")
    print("wrote", path)


if __name__ == "__main__":
    main()
