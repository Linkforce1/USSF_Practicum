"""Convert the SkillCorner CSV dataset to parquet, one file per table per match.

31.4 GB of CSV becomes ~2 GB of parquet carrying the same rows, which is the
difference between an upload you can do and one you cannot. Three things get it
there:

  * `speed`, `ball_state` and `d` are empty in every match (data_dictionary.md
    section 3), so they are dropped rather than stored as 31 GB of nothing
  * coordinates are stored to 2 decimal places, so float32 holds them exactly and
    float64 was spending half its bytes on zeros
  * zstd, because tracking data repeats itself enormously

Originals are never touched. Re-running skips matches already converted, so an
interrupted run resumes.

    python3 scripts/to_parquet.py                      # <repo>/sporting -> <repo>/sporting_parquet
    python3 scripts/to_parquet.py --out /tmp/pq        # elsewhere
    python3 scripts/to_parquet.py --matches 1001995 1001997
    python3 scripts/to_parquet.py --force              # reconvert everything
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dci.paths import data_root, match_dirs          # noqa: E402

# empty in every match -- see docs/data_dictionary.md
DEAD_COLS = ("speed", "ball_state", "d")
FLOAT32_COLS = ("x", "y", "z")
TABLES = ("tracking", "player_possessions", "off_ball_runs", "passing_options")


def convert_table(src: Path, dst: Path) -> tuple:
    """One CSV -> one parquet. Returns (bytes in, bytes out)."""
    df = pd.read_csv(src, low_memory=False)
    df = df.drop(columns=[c for c in DEAD_COLS if c in df.columns])
    for c in FLOAT32_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in ("player_name", "team_name", "team_shortname"):
        if c in df.columns:
            df[c] = df[c].astype("category")
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dst, compression="zstd", index=False)
    return src.stat().st_size, dst.stat().st_size


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=None, help="dataset root (default: $DCI_DATA_ROOT or <repo>/sporting)")
    ap.add_argument("--out", default=None, help="output root (default: <src>_parquet)")
    ap.add_argument("--matches", nargs="*", default=None, help="only these match ids")
    ap.add_argument("--force", action="store_true", help="reconvert files that already exist")
    a = ap.parse_args()

    src_root = Path(a.src) if a.src else data_root()
    out_root = Path(a.out) if a.out else src_root.parent / f"{src_root.name}_parquet"
    dirs = match_dirs(src_root)
    if a.matches:
        want = set(a.matches)
        dirs = [d for d in dirs if d.name in want]
    if not dirs:
        sys.exit(f"no match directories under {src_root}")

    print(f"{src_root}  ->  {out_root}")
    print(f"{len(dirs)} matches\n")
    t0, tot_in, tot_out, done, skipped = time.time(), 0, 0, 0, 0

    for i, d in enumerate(dirs, 1):
        for name in TABLES:
            csv = d / f"{name}.csv"
            if not csv.exists():
                continue
            pq = out_root / d.name / f"{name}.parquet"
            if pq.exists() and not a.force:
                skipped += 1
                continue
            a_, b_ = convert_table(csv, pq)
            tot_in += a_
            tot_out += b_
            done += 1
        if i % 10 == 0 or i == len(dirs):
            el = time.time() - t0
            rate = el / i
            print(f"  {i:3d}/{len(dirs)}  {el:5.0f}s elapsed, "
                  f"~{rate * (len(dirs) - i):4.0f}s left"
                  + (f"   {tot_in/1e9:.1f} GB -> {tot_out/1e9:.2f} GB "
                     f"({tot_out/tot_in:.1%})" if tot_in else ""))

    print(f"\nconverted {done} files, skipped {skipped} already present")
    if tot_in:
        print(f"{tot_in/1e9:.1f} GB -> {tot_out/1e9:.2f} GB   ({tot_out/tot_in:.1%})")
    print(f"\nupload with:\n  databricks fs cp -r {out_root} "
          f"dbfs:/Volumes/workspace/default/ussf_tracking_data")


if __name__ == "__main__":
    main()
