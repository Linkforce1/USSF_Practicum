"""Build press-and-cover sync and stability tables and write them to parquet.

    python3 scripts/build_press_cover.py --matches 1728546
    python3 scripts/build_press_cover.py --all --workers 6

Outputs go to the config's output_dir (default data/press_cover/, gitignored).
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dci.press_cover.config import load_config                           # noqa: E402
from dci.press_cover.pipeline import read_table, run_match, write_match  # noqa: E402
from dci.press_cover.preprocess import list_matches                      # noqa: E402


def build_one(args):
    """Run and write one match; return (match_id, n_windows or error)."""
    match_id, config = args
    cfg = load_config(config)
    try:
        tables = run_match(match_id, cfg)
        write_match(tables, match_id, cfg.output_dir)
        return match_id, len(tables["press_windows"])
    except Exception as e:                       # keep going; report at the end
        return match_id, f"ERROR {e!r}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--matches", nargs="+")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--config", default=None)
    a = ap.parse_args()

    matches = list_matches() if a.all else a.matches
    jobs = [(m, a.config) for m in matches]
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(build_one, jobs))
    errors = [(m, r) for m, r in results if isinstance(r, str)]
    print(f"{len(results) - len(errors)} matches built, "
          f"{sum(r for _, r in results if not isinstance(r, str))} press windows")
    for m, r in errors:
        print(f"  {m}: {r}")

    cfg = load_config(a.config)
    # This legacy builder does not create a split manifest. The read is only
    # for its immediate post-build console summary; analysis reads are strict.
    s = read_table("team_match_summary", cfg.output_dir, validate=False)
    if len(s):
        n_windows = s.n_windows.sum()
        n_cover = n_windows - s.n_press_without_cover.sum()
        print(f"pooled over written matches: SR {s.n_sync_frames.sum() / s.n_eligible_sync_frames.sum():.3f}, "
              f"StabRate {s.n_stable_frames.sum() / s.n_eligible_stab_frames.sum():.3f}, "
              f"cover_recognition {n_cover / n_windows:.3f} ({n_cover}/{n_windows}), "
              f"press_without_cover {s.n_press_without_cover.sum() / n_windows:.3f}")


if __name__ == "__main__":
    main()
