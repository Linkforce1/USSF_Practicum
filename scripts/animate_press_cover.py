"""Presentation animation of one press-cover window.

    python3 scripts/animate_press_cover.py --window 2012163_0023
    python3 scripts/animate_press_cover.py --window 2035161_0119 --speed 0.5 --pad 15

    python3 scripts/animate_press_cover.py --window 2031867_0002 \
        --block-run local/databricks_runs/all-20261028T201413Z --out local/scenario_overlap

Re-runs the press-cover pipeline for the window's match, so every on-screen
sync / stability tick is the pipeline's own frame score.  Writes a GIF and a
key-frame PNG (default local/press_cover_anim/, gitignored).  Both are drawn
from tracking data: keep them internal.

With --block-run (a completed run directory holding block/coordination_rates.parquet),
the animation also shows which frames sit in an eligible block window for the
defending team, that window's phase, and SkillCorner's phase label per frame.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dci.paths import data_root                                          # noqa: E402
from dci.phases import phase_at, phase_intervals                         # noqa: E402
from dci.viz import draw_pitch                                           # noqa: E402
from dci.press_cover.config import load_config                           # noqa: E402
from dci.press_cover.detection import detect_presses                     # noqa: E402
from dci.press_cover.pipeline import apply_eligibility, shared_frame_rates  # noqa: E402
from dci.press_cover.preprocess import preprocess_match                  # noqa: E402
from dci.press_cover.roles import assign_roles                           # noqa: E402
from dci.press_cover.stability import window_stability                   # noqa: E402
from dci.press_cover.sync import unit_frames, window_sync                # noqa: E402
from dci.press_cover.viz import _overlay_gaps, _zone_polygon             # noqa: E402

ROLE_STYLE = {   # colour, legend label
    "presser": ("#C2452D", "Presser"),
    "cover_behind": ("#0E7C86", "Cover behind"),
    "runner_tracker": ("#2B6CB0", "Runner tracker"),
    "lane_blocker": ("#6B46C1", "Lane blocker"),
    "holder": ("#1C5145", "Holding"),
}
ATT, ATT_EDGE, DEF, DEF_EDGE, BALL, ZONE = "#C9CFCA", "#7E8880", "#8FB8AA", "#3F6F60", "#93362B", "#E8A33D"
GOOD, BAD, MIXED, IDLE = "#3C8D5A", "#D1342F", "#E8A33D", "#D5D9D6"
BLOCK_STYLE = {"low_block": "#1F5FA8", "medium_block": "#4A90D9", "high_block": "#9EC5F0"}


def score_window(match_id, window_id, cfg):
    """Pipeline objects for one window plus its per-frame and window scores."""
    pm = preprocess_match(match_id, cfg)
    pf, windows = detect_presses(pm, cfg)
    win = windows[windows.window_id == window_id]
    if win.empty:
        raise SystemExit(f"{window_id} not found; {len(windows)} windows in match {match_id}")
    roles, role_frames = assign_roles(pm, pf, win, cfg)
    members, sync = window_sync(pm, roles, cfg, role_frames)
    stab_frames, _, _ = window_stability(pm, roles, cfg, role_frames)
    # Same frame bookkeeping as pipeline.run_match.
    frames = stab_frames.merge(unit_frames(members), on=["window_id", "frame_id"], how="left")
    frames["E_sync"] = frames.E_sync.astype("boolean").fillna(False).astype(bool)
    frames["I_unit"] = frames.I_unit.astype("boolean")
    if roles.n_coverers.iloc[0] == 0:
        frames["E_sync"], frames["I_unit"] = False, pd.NA
    frames["E_scored"] = frames.E_stab.astype(bool) & frames.E_sync
    metrics = apply_eligibility(shared_frame_rates(frames, sync)).iloc[0]
    return pm, roles.iloc[0], role_frames, members, frames.set_index("frame_id"), metrics


def match_info(match_id, window):
    """Team names and competition from matches.csv, when available."""
    path = data_root() / "matches.csv"
    if not path.exists():
        return str(int(window.defending_team_id)), str(int(window.attacking_team_id)), ""
    m = pd.read_csv(path)
    r = m[m.match_id.astype(str) == str(match_id)].iloc[0]
    names = {r.home_team_id: r.home_team_short_name, r.away_team_id: r.away_team_short_name}
    comp = f"{r.competition_edition_name}, {r.competition_round_name}"
    return names[int(window.defending_team_id)], names[int(window.attacking_team_id)], comp


def match_clock(match_id, frame_ids):
    """'mm:ss' match clock per frame from the tracking timestamp."""
    t = pd.read_parquet(data_root() / str(match_id) / "tracking.parquet",
                        columns=["frame_id", "period_id", "timestamp"])
    t = t[t.frame_id.isin(frame_ids)].drop_duplicates("frame_id").set_index("frame_id")
    out = {}
    for f, r in t.iterrows():
        s = r.timestamp.total_seconds() + (45 * 60 if r.period_id == 2 else 0)
        out[f] = f"{int(s // 60)}:{int(s % 60):02d}"
    return out


def block_context(block_run, match_id, w, frames):
    """Per frame: phase of the eligible block window covering it (or None) and SkillCorner's label."""
    b = pd.read_parquet(Path(block_run) / "block" / "coordination_rates.parquet",
                        columns=["match_id", "period_id", "def_team", "first_frame", "last_frame", "phase"])
    b = b[(b.match_id.astype(str) == str(match_id)) & (b.period_id == w.period_id)
          & (b.def_team.astype(int) == int(w.defending_team_id))]
    block_phase = {}
    for f in frames:
        hit = b[(b.first_frame <= f) & (b.last_frame >= f)]
        block_phase[f] = hit.phase.mode().iloc[0] if len(hit) else None
    ph = phase_intervals(data_root() / str(match_id))
    ph = ph[ph.period == w.period_id]
    sc_phase = {f: phase_at(ph, f, w.defending_team_id)[2] for f in frames}
    return block_phase, sc_phase


def render(window_id, cfg, out_dir, pad=15, speed=0.5, hold=1.5, block_run=None):
    match_id = window_id.split("_")[0]
    pm, w, role_frames, members, fm, metrics = score_window(match_id, window_id, cfg)
    A = pm.arrays
    def_name, att_name, comp = match_info(match_id, w)

    seg = pm.frames.set_index("frame_id").segment_id
    shown = [f for f in range(w.start_frame - pad, w.end_frame + pad + 1)
             if f in A.frame_index and seg.get(f) == seg[w.start_frame]]
    clock = match_clock(match_id, shown)
    win_frames = list(range(w.start_frame, w.end_frame + 1))
    block_phase, sc_phase = (block_context(block_run, match_id, w, shown) if block_run
                             else (None, None))

    active = (role_frames[role_frames.is_presser].groupby("frame_id").player_id
              .agg(set).to_dict())
    first_press = role_frames[role_frames.is_presser].groupby("player_id").frame_id.min()
    start_y = [A.y[A.frame_index[int(f)], A.player_index[p]] for p, f in first_press.items()]
    cover_kind = dict(zip(w.coverer_ids, w.coverer_types))
    line_by_frame = {f: g for f, g in pm.backline.groupby("frame_id")}

    # Running counts over scored frames.
    scored = fm.E_scored.reindex(win_frames).fillna(False).astype(bool)
    in_sync = scored & fm.I_unit.reindex(win_frames).fillna(False).astype(bool)
    stable = scored & fm.S.reindex(win_frames).eq(1.0)

    def status(f):
        if f not in fm.index or not bool(fm.at[f, "E_scored"]):
            return None
        return bool(in_sync[f]), bool(stable[f])

    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_axes([0.01, 0.15, 0.66, 0.74])
    tl = fig.add_axes([0.07, 0.07, 0.57, 0.07] if block_phase else [0.07, 0.085, 0.57, 0.035])
    px = 0.70   # right-hand panel

    dyn = []

    def draw(f):
        ax.clear(); tl.clear()
        i = A.frame_index[f]
        inside = w.start_frame <= f <= w.end_frame
        pressers = active.get(f, set()) if inside else set()
        draw_pitch(ax, cfg.pitch_length_m, cfg.pitch_width_m)
        ax.text(-cfg.pitch_length_m / 2 - 1, 0, "goal defended", rotation=90, ha="right",
                va="center", fontsize=9, color="#8A938C")

        fr = pm.frames.set_index("frame_id").loc[f]
        on = ~np.isnan(A.x[i])
        line = line_by_frame.get(f)
        line_ids = set() if line is None else set(line.player_id)
        is_line = np.isin(A.player_ids, list(line_ids))
        att = on & (A.team_ids == w.attacking_team_id)
        dfd = on & (A.team_ids == w.defending_team_id) & ~is_line
        ax.scatter(A.x[i, att], A.y[i, att], s=110, c=ATT, ec=ATT_EDGE, lw=1, zorder=3)
        ax.scatter(A.x[i, dfd], A.y[i, dfd], s=110, c=DEF, ec=DEF_EDGE, lw=1, zorder=3)

        cid = fr.carrier_id
        if isinstance(cid, str) and cid in A.player_index:
            c = A.player_index[cid]
            zx, zy = _zone_polygon(A.x[i, c], A.y[i, c], cfg)
            ax.fill(zx, zy, color=ZONE, alpha=.20, zorder=2)
            ax.plot(zx, zy, color=ZONE, lw=1, zorder=2)
            ax.scatter(A.x[i, c], A.y[i, c], s=200, c=ATT, ec="black", lw=1.8, zorder=4)

        if inside and pressers:
            _overlay_gaps(ax, pm, w, f, cfg, pressers, start_y)
        if inside:
            for r in members[(members.frame_id == f) & members.role.ne("presser")].itertuples():
                if not np.isfinite(r.target_x):
                    continue
                col = ROLE_STYLE[r.role][0]
                j = A.player_index[r.player_id]
                ax.plot([A.x[i, j], r.target_x], [A.y[i, j], r.target_y], ls=":", color=col, lw=1.4, zorder=4)
                ax.scatter(r.target_x, r.target_y, s=110, marker="X",
                           c=col if (r.on_task and r.valid) else "white", ec=col, lw=1.6, zorder=6)

        for p in line_ids:
            j = A.player_index[p]
            if np.isnan(A.x[i, j]):
                continue
            kind = ("presser" if p in pressers else cover_kind.get(p, "holder")) if inside else "holder"
            col, label = ROLE_STYLE[kind]
            pos = line.set_index("player_id").at[p, "position"]
            ax.scatter(A.x[i, j], A.y[i, j], s=260, c=col, ec="black", lw=2.2 if kind == "presser" else 1.2, zorder=5)
            if A.velocity_valid[i, j]:
                ax.annotate("", (A.x[i, j] + A.vx[i, j], A.y[i, j] + A.vy[i, j]), (A.x[i, j], A.y[i, j]),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8), zorder=5)
            ax.text(A.x[i, j], A.y[i, j] + 2.4, pos + ("" if not inside else f" · {label}"),
                    fontsize=9.5, ha="center", va="bottom", color=col, fontweight="bold", zorder=7,
                    bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=.75))
        ax.scatter(fr.ball_xn, fr.ball_yn, s=60, c=BALL, ec="white", lw=1.2, zorder=8)

        # Header.
        for t in dyn:
            t.remove()
        dyn.clear()
        dyn.append(fig.text(0.02, 0.965, f"{def_name} defending vs {att_name}", fontsize=16, fontweight="bold", va="top"))
        sub = f"{comp}  ·  {clock.get(f, '')}  ·  playback {speed:g}× speed"
        if block_phase:
            sub += (f"  ·  block window: {block_phase[f] or 'none'}"
                    f"  ·  SkillCorner phase: {sc_phase[f] or 'none'}")
        dyn.append(fig.text(0.02, 0.925, sub, fontsize=10, color="#555", va="top"))
        if inside:
            st = status(f)
            k = win_frames.index(f) + 1
            n_s = int(scored.loc[:f].sum())
            chip = lambda ok, txt: (txt + (" ✓" if ok else " ✗"), GOOD if ok else BAD)
            if st is None:
                chips = [("frame not scored", "#888")]
            else:
                chips = [chip(st[0], "Unit in sync"), chip(st[1], "Back line stable")]
            y0 = 0.87
            for txt, col in chips:
                dyn.append(fig.text(px, y0, txt, fontsize=13, fontweight="bold", color="white", va="top",
                             bbox=dict(boxstyle="round,pad=.35", fc=col, ec="none")))
                y0 -= 0.065
            run = (f"Press frame {k} of {len(win_frames)}\n"
                   f"So far: in sync {int(in_sync.loc[:f].sum())}/{n_s} · stable {int(stable.loc[:f].sum())}/{n_s}")
            dyn.append(fig.text(px, 0.73, run, fontsize=10.5, color="#333", va="top", linespacing=1.5))
        else:
            phase = "before the press" if f < w.start_frame else "after the press"
            dyn.append(fig.text(px, 0.87, phase, fontsize=13, fontweight="bold", color="white", va="top",
                     bbox=dict(boxstyle="round,pad=.35", fc="#888", ec="none")))
        if f >= w.end_frame:
            dyn.append(fig.text(px, 0.645, f"Window DCI = {metrics.DCI_window:.2f}", fontsize=15,
                                fontweight="bold", va="top", color="#111"))
            dyn.append(fig.text(px, 0.598, f"√(sync {metrics.SR_norm:.2f} × stability {metrics.StabRate_window:.2f})",
                                fontsize=10, va="top", color="#555"))

        # Timeline: one cell per window frame.
        for k, g in enumerate(win_frames):
            st = status(g)
            col = IDLE if st is None else GOOD if all(st) else BAD if not any(st) else MIXED
            tl.add_patch(plt.Rectangle((k, 0), .9, 1, fc=col if g <= f else IDLE,
                                       alpha=1 if g <= f else .55, ec="none"))
        y_low = -0.3
        if block_phase:
            # Second row: is this window frame also in an eligible block window, and which phase.
            for k, g in enumerate(win_frames):
                col = BLOCK_STYLE.get(block_phase.get(g), IDLE)
                tl.add_patch(plt.Rectangle((k, -1.4), .9, 1, fc=col, ec="none"))
            tl.text(-0.5, -0.9, "block\nwindow", ha="right", va="center", fontsize=8.5, color="#555")
            y_low = -1.7
        if inside:
            tl.plot([win_frames.index(f) + .45] * 2, [y_low + 0.05, 1.25], color="black", lw=2)
        tl.set_xlim(-0.2, len(win_frames)); tl.set_ylim(y_low, 1.3); tl.axis("off")
        tl.text(-0.5, 0.5, "press\nwindow", ha="right", va="center", fontsize=8.5, color="#555")
        return []

    handles = [Line2D([], [], marker="o", ls="", ms=11, mfc=ROLE_STYLE[k][0], mec="black", label=ROLE_STYLE[k][1])
               for k in ROLE_STYLE]
    handles += [
        Line2D([], [], marker="o", ls="", ms=8, mfc=DEF, mec=DEF_EDGE, label=f"{def_name} (other)"),
        Line2D([], [], marker="o", ls="", ms=8, mfc=ATT, mec=ATT_EDGE, label=att_name),
        Line2D([], [], marker="X", ls="", ms=9, mfc="#555", mec="#555", label="Cover target (filled = on task)"),
        Line2D([], [], color=GOOD, lw=4, label="Gap covered"),
        Line2D([], [], color=BAD, lw=4, label="Gap exposed"),
        Line2D([], [], marker="o", ls="", ms=11, mfc="none", mec=BAD, mew=2, label="Free attacker"),
        Line2D([], [], marker="s", ls="", ms=10, mfc=ZONE, alpha=.5, mec="none", label="Pressure zone"),
    ]
    tl_keys = [Line2D([], [], marker="s", ls="", ms=9, mfc=c, mec="none", label=l) for c, l in
               ((GOOD, "in sync + stable"), (MIXED, "one of the two"), (BAD, "neither"), (IDLE, "not scored"))]
    if block_phase:
        tl_keys += [Line2D([], [], marker="s", ls="", ms=9, mfc=c, mec="none", label=f"block: {p.split('_')[0]}")
                    for p, c in BLOCK_STYLE.items()]
    fig.legend(handles=handles, loc="upper left", ncol=2, fontsize=9.5, frameon=False,
               bbox_to_anchor=(px - 0.01, 0.55), columnspacing=1.2, labelspacing=0.9)
    fig.legend(handles=tl_keys, loc="lower center", ncol=len(tl_keys), fontsize=9, frameon=False,
               bbox_to_anchor=(0.355, 0.005 if block_phase else 0.015), columnspacing=1.0, handletextpad=0.3)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = 10 * speed
    seq = shown + [shown[-1]] * int(round(hold * fps))
    gif = out_dir / f"press_cover_{window_id}.gif"
    FuncAnimation(fig, draw, frames=seq, blit=False).save(gif, writer=PillowWriter(fps=fps), dpi=100)
    key = win_frames[len(win_frames) * 2 // 3]
    draw(key)
    png = out_dir / f"press_cover_{window_id}_key.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return gif, png, metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", required=True, nargs="+", help="window id(s), e.g. 2012163_0023")
    ap.add_argument("--pad", type=int, default=15, help="frames shown either side of the window")
    ap.add_argument("--speed", type=float, default=0.5, help="playback speed (1 = real time)")
    ap.add_argument("--out", default=str(ROOT / "local" / "press_cover_anim"))
    ap.add_argument("--block-run", default=None,
                    help="run directory with block/coordination_rates.parquet; overlays block windows")
    args = ap.parse_args()
    cfg = load_config()
    for wid in args.window:
        gif, png, m = render(wid, cfg, args.out, pad=args.pad, speed=args.speed,
                             block_run=args.block_run)
        print(f"{wid}: SR {m.SR_window:.3f}  SR_norm {m.SR_norm:.3f}  StabRate {m.StabRate_window:.3f}  "
              f"DCI {m.DCI_window:.3f}  scored {int(m.n_scored_frames)}\n  {gif}\n  {png}")


if __name__ == "__main__":
    main()
