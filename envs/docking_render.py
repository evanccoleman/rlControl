"""Pictures of a docking episode, drawn with matplotlib.

DockingEnv.render() draws through this module. It is imported only when a picture is asked for, so
training needs no matplotlib. One frame shows an episode up to the present step:

  Two views    the flight in the orbital plane and across it, at one scale, with the starting shell,
               the docking zone and the 200 m limit. The path is grey where the position fix was
               blank, and the arrow is the thrust command.
  Three plots  distance, speed and thrust command against time, with the docking thresholds marked
               and the blank stretches shaded.
  A column     what the agent is shown, the step, distance, speed, velocity change used and return,
               and how the episode ended.

The views zoom in twice as the chaser closes, and out again if it leaves, so that the 1 m docking
zone can be seen at the end. Axes: x away from the Earth, y along the direction of travel, z out of
the orbital plane. Metres and seconds throughout.
"""
import time

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Wedge

BLUE, ORANGE, GREEN, YELLOW = "#0072B2", "#D55E00", "#009E73", "#E69F00"
INK, GREY, LIGHT = "#222222", "#8C8C8C", "#E4E4E4"

LEVELS = (6.0, 30.0, 120.0, 220.0)     # half-widths of the two views, m
ENDINGS = {"docked": "DOCKED", "lost": "LOST", "timeout": "TIME OUT", "crashed": "ARRIVED TOO FAST"}


def choose_level(distance, current=None):
    """Half-width of the views for this distance. It changes only at a margin, so the views do not flicker."""
    fitting = next((level for level in LEVELS if distance <= 0.85 * level), LEVELS[-1])
    if current is None or distance > 0.9 * current:
        return max(fitting, current or 0.0)
    smaller = [level for level in LEVELS if level < current]
    if smaller and distance <= 0.7 * smaller[-1]:
        return smaller[-1]
    return current


class Viewer:
    """Draws frames of one DockingEnv. mode "rgb_array" returns pixels; "human" keeps a window up to date."""

    def __init__(self, scenario, mode="rgb_array", fps=20, width=1280):
        self.sc, self.mode, self.fps, self.width = scenario, mode, fps, int(width)
        self.level, self._shaded, self._shown_at = None, [], time.perf_counter()
        size = (self.width / 100.0, self.width * 9.0 / 16.0 / 100.0)
        if mode == "human":
            import matplotlib.pyplot as plt
            self.plt = plt
            plt.ion()
            self.fig = plt.figure(figsize=size, dpi=100)
        else:
            self.fig = Figure(figsize=size, dpi=100)
            FigureCanvasAgg(self.fig)
        self._build()

    # ------------------------------------------------------------------------------------------
    def _build(self):
        fig, sc, fs = self.fig, self.sc, 10.0 * self.width / 1280.0
        self.fs = fs
        fig.patch.set_facecolor("white")
        self.head = fig.text(0.06, 0.955, "", fontsize=fs * 1.25, color=INK, va="center")
        self.ending = fig.text(0.985, 0.955, "", fontsize=fs * 1.35, va="center", ha="right", fontweight="bold")

        side_h = 0.56
        side_w = side_h * 9.0 / 16.0
        views = (("In the orbital plane", "along the direction of travel, y (m)", 1, 0.06),
                 ("Across the orbital plane", "out of the orbital plane, z (m)", 2, 0.06 + side_w + 0.075))
        self.views = []
        for title, xlabel, column, left in views:
            ax = fig.add_axes([left, 0.345, side_w, side_h])
            ax.set_title(title, fontsize=fs * 1.1, loc="left", color=INK)
            ax.view_title = title
            ax.set_xlabel(xlabel, fontsize=fs)
            ax.set_ylabel("away from the Earth, x (m)", fontsize=fs)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=fs * 0.9)
            ax.grid(True, color=LIGHT, lw=0.6)
            ax.set_axisbelow(True)
            inner, outer = sc.start_distance
            ax.add_patch(Wedge((0, 0), outer, 0, 360, width=outer - inner, fc=BLUE, alpha=0.10, ec="none"))
            ax.add_patch(Circle((0, 0), sc.lost_distance, fill=False, ec=INK, ls=(0, (5, 4)), lw=1.2))
            ax.add_patch(Circle((0, 0), sc.dock_radius, fc=GREEN, alpha=0.35, ec=GREEN, lw=1.2))
            ax.plot([0], [0], marker="+", color=INK, ms=fs * 0.9, mew=1.4, zorder=5)
            trail, = ax.plot([], [], color=BLUE, lw=2.0, zorder=3)
            blind, = ax.plot([], [], color=GREY, lw=2.6, zorder=4)
            dot, = ax.plot([], [], marker="o", ms=fs * 0.8, mew=1.6, color=BLUE, zorder=7)
            arrow = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=fs * 1.3, color=ORANGE,
                                    lw=2.0, zorder=6, visible=False)
            ax.add_patch(arrow)
            self.views.append((ax, column, trail, blind, dot, arrow))

        def plot(left, width, title):
            ax = fig.add_axes([left, 0.085, width, 0.165])
            ax.set_title(title, fontsize=fs, loc="left", color=INK)
            ax.set_xlabel("time (s)", fontsize=fs * 0.9, labelpad=1)
            ax.tick_params(labelsize=fs * 0.85)
            ax.grid(True, color=LIGHT, lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            return ax

        def threshold(ax, level, text, dashed=False):
            ax.axhline(level, color=INK if dashed else GREEN, lw=1.2, ls=(0, (5, 4)) if dashed else "-")
            ax.text(0.995, level, text, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                    fontsize=fs * 0.85, color=INK if dashed else GREEN)

        self.ax_d = plot(0.06, 0.255, "Distance to the target (m)")
        self.ax_d.set_yscale("log")
        self.ax_d.set_ylim(0.3, 500.0)
        threshold(self.ax_d, sc.dock_radius, "dock inside")
        threshold(self.ax_d, sc.lost_distance, "lost beyond", dashed=True)
        self.line_d, = self.ax_d.plot([], [], color=BLUE, lw=2.0)

        self.ax_v = plot(0.385, 0.255, "Speed (m/s)")
        threshold(self.ax_v, sc.dock_speed, "dock below")
        self.line_v, = self.ax_v.plot([], [], color=BLUE, lw=2.0)

        self.ax_u = plot(0.71, 0.275, "Thrust command on each axis")
        self.ax_u.set_ylim(-1.15, 1.15)
        self.lines_u = [self.ax_u.plot([], [], color=colour, lw=1.6, drawstyle="steps-post", label=name)[0]
                        for colour, name in ((INK, "x"), (BLUE, "y"), (YELLOW, "z"))]
        self.ax_u.legend(loc="upper right", ncol=3, frameon=False, fontsize=fs * 0.85, handlelength=1.4,
                         columnspacing=1.0, borderaxespad=0.1)

        self.numbers = fig.text(0.80, 0.905, "", fontsize=fs * 0.95, color=INK, va="top", family="monospace",
                                linespacing=1.45)
        inner, outer = sc.start_distance
        key = [Line2D([], [], color=BLUE, lw=2.0, label="path of the chaser"),
               Line2D([], [], color=GREY, lw=2.6, label="path while the fix is blank"),
               Line2D([], [], color=ORANGE, lw=2.0, marker=">", ms=fs * 0.6, label="thrust command"),
               Patch(fc=GREEN, alpha=0.35, ec=GREEN, label=f"docking zone, {sc.dock_radius:g} m"),
               Patch(fc=BLUE, alpha=0.10, ec="none", label=f"starting shell, {inner:g} to {outer:g} m"),
               Line2D([], [], color=INK, lw=1.2, ls=(0, (5, 4)), label=f"lost beyond {sc.lost_distance:g} m")]
        fig.legend(handles=key, loc="lower left", bbox_to_anchor=(0.792, 0.335), frameon=False, fontsize=fs * 0.9,
                   handlelength=1.8, labelspacing=0.45, borderaxespad=0.0)

    # ------------------------------------------------------------------------------------------
    def draw(self, record, shown, label=""):
        """One frame from the env's record of the episode so far. Returns pixels (H, W, 3) or None."""
        sc, fs = self.sc, self.fs
        states = np.asarray(record["states"], dtype=float)
        actions = np.asarray(record["actions"], dtype=float).reshape(-1, 3)
        valid = np.asarray(record["valid"], dtype=bool)
        t = len(states) - 1
        distance = np.linalg.norm(states[:, :3], axis=1)
        speed = np.linalg.norm(states[:, 3:], axis=1)
        self.level = choose_level(distance[-1], None if t == 0 else self.level)
        blank_ends = ~valid
        blank_ends[:-1] |= ~valid[1:]                     # both ends of a step that arrived blank

        for ax, column, trail, blind, dot, arrow in self.views:
            across, up = states[:, column], states[:, 0]
            ax.set_xlim(-self.level, self.level)
            ax.set_ylim(-self.level, self.level)
            ax.set_title(f"{ax.view_title}, {2 * self.level:g} m across", fontsize=fs * 1.1, loc="left", color=INK)
            trail.set_data(across, up)
            blind.set_data(np.where(blank_ends, across, np.nan), np.where(blank_ends, up, np.nan))
            dot.set_data([across[-1]], [up[-1]])
            dot.set_markerfacecolor(BLUE if valid[-1] else "white")
            dot.set_markeredgecolor(BLUE if valid[-1] else GREY)
            command = actions[-1] if len(actions) else np.zeros(3)
            reach = 0.25 * self.level
            arrow.set_positions((across[-1], up[-1]),
                                (across[-1] + reach * command[column], up[-1] + reach * command[0]))
            arrow.set_visible(bool(np.hypot(command[column], command[0]) > 0.03))

        clock = np.arange(t + 1)
        right = max(150.0, 1.12 * t)
        self.line_d.set_data(clock, np.maximum(distance, 1e-3))
        self.line_v.set_data(clock, speed)
        for axis, line in enumerate(self.lines_u):
            line.set_data(clock[:-1], actions[:, axis])
        self.ax_v.set_ylim(0.0, max(1.6, 1.15 * float(speed.max())))
        self.ax_v.set_title("Speed (m/s), hidden from the agent" if shown.get("hide_velocity") else "Speed (m/s)",
                            fontsize=fs, loc="left", color=INK)
        for patch in self._shaded:
            patch.remove()
        self._shaded = []
        for ax in (self.ax_d, self.ax_v, self.ax_u):
            ax.set_xlim(0.0, right)
            if not valid.all():
                self._shaded.append(ax.fill_between(clock, 0, 1, where=~valid, step="post", color=GREY, alpha=0.25,
                                                    lw=0, transform=ax.get_xaxis_transform(), zorder=0))

        now = distance[-1]
        lines = ["shown to the agent"]
        lines += ["  " + part for part in shown.get("text", "position and velocity").split("\n")]
        lines += ["",
                  f"step             {t} of {sc.max_steps}",
                  f"distance         {now:.2f} m" if now < 10 else f"distance         {now:.1f} m",
                  f"speed            {speed[-1]:.2f} m/s",
                  f"out of plane     {states[-1, 2]:+.1f} m",
                  f"velocity change  {record['delta_v']:.2f} m/s",
                  f"return so far    {record['ret']:.1f}",
                  f"position fix     {'fresh' if valid[-1] else 'BLANK'}"]
        if record.get("fast"):
            lines.append("fast arrival     yes")
        self.numbers.set_text("\n".join(lines))
        self.head.set_text(label)
        status = record.get("status")
        self.ending.set_text(f"{ENDINGS.get(status, status.upper())} at {t} s" if status else "")
        self.ending.set_color(GREEN if status == "docked" else ORANGE)

        if self.mode == "human":
            self.fig.canvas.draw_idle()
            wait = 1.0 / self.fps - (time.perf_counter() - self._shown_at)
            self.plt.pause(max(wait, 0.001))
            self._shown_at = time.perf_counter()
            return None
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def close(self):
        if self.mode == "human":
            self.plt.close(self.fig)
