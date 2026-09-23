"""Build Phase 4/5 coordination rates (sync rate, stability rate) for a set
of matches and write per-window tables to parquet, ready for the Phase 6
DCI regression.

    python3 scripts/build_coordination_rates.py              # seeded 10-match sample
    python3 scripts/build_coordination_rates.py --all         # every match
    python3 scripts/build_coordination_rates.py --matches 1001995 1001996
"""
import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dci.paths import data_root, match_dirs                                # noqa: E402
from dci.sync import build_match_sync, window_sync_rate                   # noqa: E402
from dci.tension import build_match_tension, window_stability_rate        # noqa: E402
from dci.windows import build_match_windows, line_with_velocity           # noqa: E402

ELIGIBLE_SCREENS = ("full_length", "defending_team_coverage",
                    "primary_phase_coverage", "all_velocity_valid",
                    "persistent_core_four")


def eligible_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Structural + velocity screens defining an analysis-ready Phase 3 window."""
    keep = (windows.full_length
           & windows.defending_team_coverage
           & windows.primary_phase_coverage
           & windows.all_velocity_valid
           & windows.persistent_core_four
           & ~windows.post_red_card_def & ~windows.post_red_card_opp)
    return windows[keep].reset_index(drop=True)


def build_one(match_dir: Path) -> pd.DataFrame:
    """Return one match's eligible windows joined with sync and stability rates."""
    prepared = line_with_velocity(match_dir)
    _, line, line_vel = prepared
    windows = eligible_windows(build_match_windows(
        match_dir, phase_aligned=True, prepared=prepared))
    if windows.empty:
        return windows

    sync_flags = build_match_sync(line_vel=line_vel)
    tension_flags = build_match_tension(match_dir, line, windows)

    w = window_sync_rate(windows, sync_flags)
    w = window_stability_rate(w, tension_flags)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="build every match")
    ap.add_argument("--matches", nargs="+", help="specific match ids")
    ap.add_argument("--out", default=None, help="output parquet path")
    args = ap.parse_args()

    if args.matches:
        ms = [data_root() / m for m in args.matches]
    elif args.all:
        ms = match_dirs()
    else:
        ms = random.Random(42).sample(match_dirs(), 10)

    tables = []
    for i, match_dir in enumerate(ms, 1):
        print(f"[{i}/{len(ms)}] {match_dir.name}", file=sys.stderr)
        table = build_one(match_dir)
        if not table.empty:
            tables.append(table)

    if not tables:
        raise RuntimeError("none of the selected matches produced eligible windows")
    rates = pd.concat(tables, ignore_index=True)
    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[1] / "data" / "coordination_rates.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    rates.to_parquet(out, index=False)

    scored_sync = rates[rates.sync_eligible]
    scored_stab = rates[rates.n_stab_eligible_unit.gt(0)]
    print(f"\n{len(rates):,} windows from {rates.match_id.nunique()} matches -> {out}")
    print(f"sync_rate_unit:  scored {len(scored_sync):,} "
         f"({len(scored_sync) / len(rates):.1%}), "
         f"median {scored_sync.sync_rate_unit.median():.3f}")
    print(f"stab_rate_unit:  scored {len(scored_stab):,} "
         f"({len(scored_stab) / len(rates):.1%}), "
         f"median {scored_stab.stab_rate_unit.median():.3f}")


if __name__ == "__main__":
    main()
