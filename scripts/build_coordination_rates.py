"""Build Phase 4/5 coordination rates (sync rate, stability rate) and the
Phase 6 DCI for a set of matches.  Writes the per-window table and a
team-match table (pooled rates and DCI_pooled) beside it as parquet.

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
from dci.coordination import add_coordination_rate, team_match_dci     # noqa: E402
from dci.coordination_eligibility import eligible_windows                 # noqa: E402
from dci.paths import data_root, match_dirs                                # noqa: E402
from dci.preparation import prepare_match                                  # noqa: E402
from dci.sync import build_match_sync, window_sync_rate                   # noqa: E402
from dci.tension import build_match_tension, window_stability_rate        # noqa: E402
from dci.windows import build_match_windows                                # noqa: E402


def build_one(match_dir: Path) -> pd.DataFrame:
    """Return one match's eligible windows joined with sync and stability rates."""
    prepared = prepare_match(match_dir)
    line, line_vel = prepared.line, prepared.line_velocity
    windows = eligible_windows(build_match_windows(
        match_dir, phase_aligned=True, prepared=prepared))
    if windows.empty:
        return windows

    sync_flags = build_match_sync(line_vel=line_vel)
    tension_flags = build_match_tension(match_dir, line, windows)

    w = window_sync_rate(windows, sync_flags)
    w = window_stability_rate(w, tension_flags)
    return add_coordination_rate(w)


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
    team_out = out.with_name(f"{out.stem}_team_match{out.suffix}")
    team_match_dci(rates).to_parquet(team_out, index=False)

    print(f"\n{len(rates):,} windows from {rates.match_id.nunique()} matches -> {out}")
    print(f"team-match DCI -> {team_out}")
    for col in ("sync_rate_unit", "stab_rate_unit", "DCI_window", "DCI_window_smoothed"):
        print(f"{col:<20} median {rates[col].median():.3f}, "
              f"zero in {rates[col].eq(0).sum():,} windows")


if __name__ == "__main__":
    main()
