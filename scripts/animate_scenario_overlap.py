"""Lean animation of a press-cover window that overlaps an eligible block window.

    python3 scripts/animate_scenario_overlap.py --block-run local/databricks_runs/all-20261028T201413Z \
        --window 2031867_0002 1988086_0130

A stripped-down companion to animate_press_cover.py (same scoring and context helpers):
presser in orange, the rest of the back line in one colour, the pressure zone, velocity
arrows, and the pitch tinted by block phase while the frame sits in an eligible block
window.  The bar underneath shows only window membership: press window and block window.
Writes overlap_<window>.gif and a key-frame PNG (default local/scenario_overlap/lean/).
"""
import argparse
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from animate_press_cover import (ATT, ATT_EDGE, BALL, BLOCK_STYLE, DEF, DEF_EDGE, IDLE, ZONE,  # noqa: E402
                                 block_context, match_clock, match_info, score_window)
from dci.press_cover.config import load_config                           # noqa: E402
from dci.press_cover.viz import _zone_polygon                            # noqa: E402
from dci.viz import draw_pitch                                           # noqa: E402

PRESSER, BACKLINE = "#E06A1B", "#1C5145"


def render(window_id, cfg, block_run, out_dir, pad=15, speed=0.5, hold=1.5):
    match_id = window_id.split("_")[0]
    pm, w, role_frames, _, _, metrics = score_window(match_id, window_id, cfg)
    A = pm.arrays
    def_name, att_name, comp = match_info(match_id, w)

    seg = pm.frames.set_index("frame_id").segment_id
    shown = [f for f in range(w.start_frame - pad, w.end_frame + pad + 1)
             if f in A.frame_index and seg.get(f) == seg[w.start_frame]]
    clock = match_clock(match_id, shown)
    block_phase, _ = block_context(block_run, match_id, w, shown)
    active = (role_frames[role_frames.is_presser].groupby("frame_id").player_id
              .agg(set).to_dict())
    line_by_frame = {f: set(g.player_id) for f, g in pm.backline.groupby("frame_id")}
    frames = pm.frames.set_index("frame_id")
    L, W = cfg.pitch_length_m, cfg.pitch_width_m

    fig = plt.figure(figsize=(9.6, 8.2))
    ax = fig.add_axes([0.02, 0.17, 0.96, 0.70])
    tl = fig.add_axes([0.1, 0.05, 0.86, 0.09])
    fig.text(0.03, 0.965, f"{def_name} defending vs {att_name}", fontsize=16, fontweight="bold", va="top")
    sub = fig.text(0.03, 0.925, "", fontsize=10.5, color="#555", va="top")

    def draw(f):
        ax.clear(); tl.clear()
        i = A.frame_index[f]
        inside = w.start_frame <= f <= w.end_frame
        pressers = active.get(f, set()) if inside else set()
        draw_pitch(ax, L, W)
        phase = block_phase.get(f)
        if phase:
            ax.add_patch(plt.Rectangle((-L / 2, -W / 2), L, W, fc=BLOCK_STYLE[phase], alpha=.12, ec="none", zorder=0.5))

        on = ~np.isnan(A.x[i])
        is_line = np.isin(A.player_ids, list(line_by_frame.get(f, ())))
        att = on & (A.team_ids == w.attacking_team_id)
        dfd = on & (A.team_ids == w.defending_team_id) & ~is_line
        ax.scatter(A.x[i, att], A.y[i, att], s=110, c=ATT, ec=ATT_EDGE, lw=1, zorder=3)
        ax.scatter(A.x[i, dfd], A.y[i, dfd], s=110, c=DEF, ec=DEF_EDGE, lw=1, zorder=3)

        cid = frames.at[f, "carrier_id"]
        if isinstance(cid, str) and cid in A.player_index:
            c = A.player_index[cid]
            zx, zy = _zone_polygon(A.x[i, c], A.y[i, c], cfg)
            ax.fill(zx, zy, color=ZONE, alpha=.20, zorder=2)
            ax.plot(zx, zy, color=ZONE, lw=1, zorder=2)

        for j in np.flatnonzero(on & is_line):
            col = PRESSER if A.player_ids[j] in pressers else BACKLINE
            ax.scatter(A.x[i, j], A.y[i, j], s=240, c=col, ec="black", lw=1.2, zorder=5)
            if A.velocity_valid[i, j]:
                ax.annotate("", (A.x[i, j] + A.vx[i, j], A.y[i, j] + A.vy[i, j]), (A.x[i, j], A.y[i, j]),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8), zorder=5)
        ax.scatter(frames.at[f, "ball_xn"], frames.at[f, "ball_yn"], s=60, c=BALL, ec="white", lw=1.2, zorder=8)
        sub.set_text(f"{comp}  ·  {clock.get(f, '')}  ·  window DCI {metrics.DCI_window:.2f}")

        # Window bar: one cell per shown frame; named spans instead of a legend.
        rows = [(1.2, "press", lambda g: "press window" if w.start_frame <= g <= w.end_frame else None,
                 lambda lab: PRESSER),
                (0.0, "block", lambda g: block_phase.get(g), lambda lab: BLOCK_STYLE[lab])]
        for y, name, label_of, colour in rows:
            k = 0
            for lab, run in groupby(shown, key=label_of):
                n = len(list(run))
                tl.add_patch(plt.Rectangle((k, y), n, 0.9, fc=colour(lab) if lab else IDLE, ec="white", lw=1.5))
                if lab and n >= 6:
                    text = lab if name == "press" else lab.replace("_", " ")
                    tl.text(k + n / 2, y + 0.45, text, ha="center", va="center", fontsize=9,
                            color="white" if lab != "high_block" else "#1b1b1b", fontweight="bold")
                k += n
            tl.text(-0.8, y + 0.45, name, ha="right", va="center", fontsize=10, color="#555")
        x = shown.index(f) + 0.5
        tl.plot([x, x], [-0.15, 2.25], color="black", lw=2)
        tl.set_xlim(0, len(shown)); tl.set_ylim(-0.2, 2.3); tl.axis("off")
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = 10 * speed
    seq = shown + [shown[-1]] * int(round(hold * fps))
    gif = out_dir / f"overlap_{window_id}.gif"
    FuncAnimation(fig, draw, frames=seq, blit=False).save(gif, writer=PillowWriter(fps=fps), dpi=100)
    draw(w.start_frame + (w.end_frame - w.start_frame) * 2 // 3)
    png = out_dir / f"overlap_{window_id}_key.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return gif, png, metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", required=True, nargs="+", help="press window id(s), e.g. 2031867_0002")
    ap.add_argument("--block-run", required=True, help="run directory with block/coordination_rates.parquet")
    ap.add_argument("--pad", type=int, default=15, help="frames shown either side of the window")
    ap.add_argument("--speed", type=float, default=0.5, help="playback speed (1 = real time)")
    ap.add_argument("--out", default=str(ROOT / "local" / "scenario_overlap" / "lean"))
    args = ap.parse_args()
    cfg = load_config()
    for wid in args.window:
        gif, png, m = render(wid, cfg, args.block_run, args.out, pad=args.pad, speed=args.speed)
        print(f"{wid}: DCI {m.DCI_window:.3f}\n  {gif}\n  {png}")


if __name__ == "__main__":
    main()
