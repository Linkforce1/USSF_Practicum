"""Day 1: frame-clock audit of off_ball_runs and player_possessions against
tracking, over every match.  Writes data/split_audits/frame_clock.csv.

Resumable: matches already in the output are skipped.  Delete (or move) the
output to force a full rerun.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dci.paths import match_dirs
from dci.threats import frame_clock_audit

DEFAULT_OUT = ROOT / "data" / "split_audits" / "frame_clock.csv"


def main(out=DEFAULT_OUT, dirs=None):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)   # works on a clean checkout
    done = (set(pd.read_csv(out, dtype={"match_id": str}).match_id)
            if out.exists() else set())
    for i, m in enumerate(match_dirs() if dirs is None else dirs):
        if m.name in done:
            continue
        frame_clock_audit(m).to_csv(out, mode="a", header=not out.exists(),
                                    index=False)
        print(i, m.name, flush=True)
    return out


if __name__ == "__main__":
    main()
