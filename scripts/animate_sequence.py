"""Animate a frame interval of one match with sync and stability rates.

    python3 scripts/animate_sequence.py --match 1037122 --start 27878 --end 28378 --team 2331
    python3 scripts/animate_sequence.py --match 1037122 --start 27878 --end 27960   # team inferred

Writes a self-contained HTML file (default docs/figures/) and prints the
per-window eligibility and rate table.  The HTML embeds local tracking data:
keep it local.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dci.coordination_animate import (build_sequence_animation,   # noqa: E402
                                      prepare_sequence)
from dci.paths import data_root                                    # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", required=True, help="match id (directory name)")
    ap.add_argument("--start", type=int, required=True, help="first frame_id")
    ap.add_argument("--end", type=int, required=True, help="last frame_id")
    ap.add_argument("--team", type=float, default=None,
                    help="team id to follow; default: most frequent defender in the interval")
    ap.add_argument("--n", type=int, default=4, help="back-line size (default 4)")
    ap.add_argument("--out", default=None, help="output html path")
    args = ap.parse_args()

    seq = prepare_sequence(data_root() / args.match, args.start, args.end,
                           def_team_id=args.team, n=args.n)
    team = seq["def_team"]
    team_label = str(int(team)) if float(team).is_integer() else str(team)
    out = Path(args.out) if args.out else (
        ROOT / "docs" / "figures" / f"coord_{args.match}_{team_label}_{args.start}_{args.end}.html")
    path, n_frames = build_sequence_animation(seq, out)

    w = seq["windows"]
    if len(w):
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(w[["first_frame", "last_frame", "phase", "eligible", "reason",
                     "sync_rate_unit", "stab_rate_unit"]].round(3).to_string(index=False))
        print(f"\n{int(w.eligible.sum())} of {len(w)} windows eligible")
    else:
        print("interval shorter than one 50-frame window: no rates scored")
    print(f"{n_frames} frames ({n_frames / 10:.1f}s) -> {path}")


if __name__ == "__main__":
    main()
