"""Debug plots for press windows, in normalised coordinates (defending goal at -x)."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..viz import draw_pitch
from .detection import zone_length

ATT, DEF, LINE, PRESS, BALL, ZONE = "#C9CFCA", "#8FB8AA", "#1C5145", "#C2452D", "#93362B", "#E8A33D"


def _zone_polygon(cx, cy, cfg, n=120):
    """Outline of the carrier's pressure zone."""
    gx, gy = -cfg.pitch_length_m / 2 - cx, -cy
    base = np.arctan2(gy, gx)
    phi = np.linspace(-np.pi, np.pi, n)
    r = zone_length(np.abs(phi), cfg.press_detection.d_front_m, cfg.press_detection.d_back_m)
    return cx + r * np.cos(base + phi), cy + r * np.sin(base + phi)


def plot_press_frame(pm, pf, window, frame_id, cfg, ax=None, title=None):
    """Plot one frame of a press window: players, carrier zone, back line, pressers."""
    A = pm.arrays
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 6))
    draw_pitch(ax, cfg.pitch_length_m, cfg.pitch_width_m)
    i = A.frame_index[int(frame_id)]
    fr = pm.frames.set_index("frame_id").loc[int(frame_id)]
    on = ~np.isnan(A.x[i])
    att = on & (A.team_ids == fr.att_team)
    dfd = on & (A.team_ids == fr.def_team)
    ax.scatter(A.x[i, att], A.y[i, att], s=55, c=ATT, ec="#7E8880", lw=.7, zorder=3)
    ax.scatter(A.x[i, dfd], A.y[i, dfd], s=55, c=DEF, ec="#3F6F60", lw=.7, zorder=3)

    cid = fr.carrier_id
    if isinstance(cid, str) and cid in A.player_index:
        c = A.player_index[cid]
        zx, zy = _zone_polygon(A.x[i, c], A.y[i, c], cfg)
        ax.fill(zx, zy, color=ZONE, alpha=.18, zorder=2)
        ax.plot(zx, zy, color=ZONE, lw=1, zorder=2)
        ax.scatter(A.x[i, c], A.y[i, c], s=110, c=ATT, ec="black", lw=1.6, zorder=4)

    rows = pf[pf.frame_id == frame_id]
    for _, r in rows.iterrows():
        j = A.player_index[r.player_id]
        col = PRESS if r.press else LINE
        ax.scatter(A.x[i, j], A.y[i, j], s=140, c=col, ec="black", lw=1, zorder=5)
        ax.arrow(A.x[i, j], A.y[i, j], A.vx[i, j], A.vy[i, j], color=col, width=.25,
                 head_width=1.2, length_includes_head=True, zorder=5)
        cs = "" if np.isnan(r.closing_speed) else f" {r.closing_speed:+.1f}"
        ax.annotate(f"{r.position}{cs}", (A.x[i, j], A.y[i, j] + 2.6), fontsize=7.5,
                    ha="center", color=col, fontweight="bold", zorder=6)
    ax.scatter(fr.ball_xn, fr.ball_yn, s=45, c=BALL, ec="white", lw=1, zorder=7)
    ax.set_title(title or f"{window.window_id}  frame {frame_id}  "
                 f"({window.start_frame}-{window.end_frame})", fontsize=9, loc="left")
    return ax


def plot_window_grid(pm, pf, window, cfg, n=4, path=None):
    """Frames spread evenly across one press window."""
    frames = np.unique(np.linspace(window.start_frame, window.end_frame, n).round().astype(int))
    fig, axes = plt.subplots(1, len(frames), figsize=(6 * len(frames), 4.6))
    for ax, f in zip(np.atleast_1d(axes), frames):
        plot_press_frame(pm, pf, window, f, cfg, ax=ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig
