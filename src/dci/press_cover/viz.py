"""Debug plots for press windows, in normalised coordinates (defending goal at -x)."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter

from ..viz import draw_pitch
from .detection import zone_length
from .stability import claimant_indices, claims, frame_stability

ATT, DEF, LINE, PRESS, BALL, ZONE = "#C9CFCA", "#8FB8AA", "#1C5145", "#C2452D", "#93362B", "#E8A33D"
SAFE, EXPOSED = "#3C8D5A", "#D1342F"


ROLE_COLOURS = {"presser": PRESS, "runner_tracker": "#2B6CB0", "lane_blocker": "#6B46C1",
                "cover_behind": "#0E7C86", "holder": LINE}
ROLE_TAGS = {"presser": "P", "runner_tracker": "RT", "lane_blocker": "LN",
             "cover_behind": "CB", "holder": "H"}


def _role_lookup(window, active_pressers=()) -> dict:
    """Frame-specific player role from a window summary and active pressers."""
    if not hasattr(window, "presser_ids"):
        return {}
    players = set(window.presser_ids) | set(window.coverer_ids) | set(window.holder_ids)
    out = {p: ("holder", None) for p in players}
    out.update({p: (k, ref) for p, k, ref in
                zip(window.coverer_ids, window.coverer_types, window.coverer_refs)})
    out.update({p: ("presser", None) for p in active_pressers})
    return out


def _zone_polygon(cx, cy, cfg, n=120):
    """Outline of the carrier's pressure zone."""
    gx, gy = -cfg.pitch_length_m / 2 - cx, -cy
    base = np.arctan2(gy, gx)
    phi = np.linspace(-np.pi, np.pi, n)
    r = zone_length(np.abs(phi), cfg.press_detection.d_front_m, cfg.press_detection.d_back_m)
    return cx + r * np.cos(base + phi), cy + r * np.sin(base + phi)


def _overlay_targets(ax, members, frame_id):
    """Each unit member's target: x marker, dashed link, filled when on task."""
    for r in members[members.frame_id == frame_id].itertuples():
        if not np.isfinite(r.target_x):
            continue
        col = ROLE_COLOURS[r.role]
        ax.scatter(r.target_x, r.target_y, s=70, marker="X", c=col if r.on_task else "white",
                   ec=col, lw=1.4, zorder=6)


def _overlay_gaps(ax, pm, window, frame_id, cfg, active_pressers, presser_start_y):
    """Remaining-line gaps at line depth (green safe / red exposed) and claim links.

    Returns the frame's stability (True/False) or None when it is not scoreable.
    """
    A = pm.arrays
    i = A.frame_index[int(frame_id)]
    line = pm.backline[pm.backline.frame_id == frame_id]
    active_pressers = set(active_pressers)
    rest = [p for p in line.player_id if p not in active_pressers]
    if not rest or not active_pressers:
        return None
    r = np.array([A.player_index[p] for p in rest])
    r_xy = np.column_stack([A.x[i, r], A.y[i, r]])
    fr = pm.frames.set_index("frame_id").loc[int(frame_id)]
    on = ~np.isnan(A.x[i])
    c = A.player_index.get(fr.carrier_id, -1) if isinstance(fr.carrier_id, str) else -1
    att = np.flatnonzero(on & (A.team_ids == window.attacking_team_id) & ~A.is_gk)
    att = att[att != c]
    dfd = claimant_indices(
        A, i, window.defending_team_id, active_pressers, r, cfg)
    att_xy = np.column_stack([A.x[i, att], A.y[i, att]])
    def_xy = np.column_stack([A.x[i, dfd], A.y[i, dfd]])
    stable, exposures, spans, _ = frame_stability(
        r_xy, att_xy, def_xy, cfg, [y for y in presser_start_y if np.isfinite(y)])
    line_x, sc = r_xy[:, 0].mean(), cfg.stability
    ax.add_patch(plt.Rectangle((line_x - sc.depth_behind_m, -cfg.pitch_width_m / 2),
                               sc.depth_behind_m + sc.depth_front_m, cfg.pitch_width_m,
                               fc="#5B8DB8", alpha=.06, zorder=1))
    bad = {g for g, _, _ in exposures}
    for g, (lo, hi, _, _) in enumerate(spans):
        ax.plot([line_x, line_x], [lo, hi], color=EXPOSED if g in bad else SAFE, lw=3,
                alpha=.75, solid_capstyle="butt", zorder=2)
    in_band = ((att_xy[:, 0] >= line_x - sc.depth_behind_m)
               & (att_xy[:, 0] <= line_x + sc.depth_front_m))
    in_gap = np.zeros(len(att_xy), dtype=bool)
    for lo, hi, _, _ in spans:
        in_gap |= (att_xy[:, 1] > lo) & (att_xy[:, 1] < hi)
    evaluated = np.flatnonzero(in_band & in_gap)
    claimed_by = np.full(len(att_xy), -1)
    claimed_by[evaluated], _ = claims(att_xy[evaluated], def_xy, cfg)
    for k in evaluated:
        if claimed_by[k] >= 0:
            j = claimed_by[k]
            ax.plot([att_xy[k, 0], def_xy[j, 0]], [att_xy[k, 1], def_xy[j, 1]],
                    color="#555", lw=.9, zorder=3)
    for _, k, _ in exposures:
        ax.scatter(att_xy[k, 0], att_xy[k, 1], s=230, facecolors="none", ec=EXPOSED, lw=2, zorder=6)
    return stable


def plot_press_frame(pm, pf, window, frame_id, cfg, ax=None, title=None, members=None):
    """Plot one frame of a press window: players, carrier zone, back line, roles.

    With a role-table row as `window`, also draws stability gaps and claims;
    with `members` (member_frames rows), also draws each member's target.
    """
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

    rows = pf[pf.frame_id == frame_id].set_index("player_id")
    line = pm.backline[pm.backline.frame_id == frame_id]
    active_pressers = {p for p in window.presser_ids
                       if p in rows.index and bool(rows.at[p, "press"])}
    role = _role_lookup(window, active_pressers)
    presser_start_y = []
    for p in active_pressers:
        first = pf[(pf.player_id == p) & pf.press
                   & pf.frame_id.between(window.start_frame, window.end_frame)].frame_id.min()
        if np.isfinite(first):
            presser_start_y.append(A.y[A.frame_index[int(first)], A.player_index[p]])
    for r in line.itertuples():
        j = A.player_index[r.player_id]
        kind, ref = role.get(r.player_id, (None, None))
        pressing = r.player_id in rows.index and rows.at[r.player_id, "press"]
        col = ROLE_COLOURS.get(kind, PRESS if pressing else LINE)
        ax.scatter(A.x[i, j], A.y[i, j], s=140, c=col, ec="black", lw=2 if pressing else 1, zorder=5)
        if A.velocity_valid[i, j]:
            ax.arrow(A.x[i, j], A.y[i, j], A.vx[i, j], A.vy[i, j], color=col, width=.25,
                     head_width=1.2, length_includes_head=True, zorder=5)
        if ref is not None and ref in A.player_index and not np.isnan(A.x[i, A.player_index[ref]]):
            k = A.player_index[ref]
            ax.plot([A.x[i, j], A.x[i, k]], [A.y[i, j], A.y[i, k]], ls=":", color=col, lw=1.3, zorder=4)
        label = r.position + (f" {ROLE_TAGS[kind]}" if kind else "")
        if r.player_id in rows.index and not np.isnan(rows.at[r.player_id, "approach_speed"]):
            label += f" {rows.at[r.player_id, 'approach_speed']:+.1f}"
        ax.annotate(label, (A.x[i, j], A.y[i, j] + 2.6), fontsize=7.5,
                    ha="center", color=col, fontweight="bold", zorder=6)
    ax.scatter(fr.ball_xn, fr.ball_yn, s=45, c=BALL, ec="white", lw=1, zorder=7)
    readout = ""
    if role:
        stable = _overlay_gaps(ax, pm, window, frame_id, cfg,
                               active_pressers, presser_start_y)
        readout += "   S=" + ("-" if stable is None else str(int(stable)))
    if members is not None:
        _overlay_targets(ax, members, frame_id)
        m = members[members.frame_id == frame_id]
        if window.n_coverers == 0:
            readout = "   I_unit=NA (no cover)" + readout
        elif len(m) and m.valid.all():
            readout = f"   I_unit={int((m.on_task & m.valid).all())}" + readout
        else:
            readout = "   I_unit=-" + readout
    ax.set_title(title or f"{window.window_id}  frame {frame_id}  "
                 f"({window.start_frame}-{window.end_frame}){readout}", fontsize=9, loc="left")
    return ax


def animate_press_window(pm, pf, window, cfg, members=None, path=None, fps=5, pad=5):
    """Animate a press window (plus `pad` frames either side) to a GIF."""
    lo = max(window.start_frame - pad, int(pm.frames.frame_id.min()))
    hi = window.end_frame + pad
    frames = [f for f in range(lo, hi + 1) if f in pm.arrays.frame_index]
    fig, ax = plt.subplots(figsize=(10, 6.8))

    def draw(f):
        ax.clear()
        inside = window.start_frame <= f <= window.end_frame
        plot_press_frame(pm, pf, window, f, cfg, ax=ax, members=members if inside else None,
                         title=None if inside else f"{window.window_id}  frame {f}  (outside window)")

    anim = FuncAnimation(fig, draw, frames=frames, interval=1000 / fps)
    if path:
        anim.save(path, writer=PillowWriter(fps=fps), dpi=80)
        plt.close(fig)
    return anim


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
