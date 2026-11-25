"""Build the cached panel for the disruption mechanism checks.

Examples
--------
python scripts/build_disruption_mechanism.py --matches 2030074 2031867
python scripts/build_disruption_mechanism.py --all --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from dci import disruption_mechanism as dm  # noqa: E402
from dci.paths import data_root  # noqa: E402

RUN_ID = os.environ.get("DCI_RUN_ID", "all-20261028T201413Z")
DEFAULT_RUN = REPO_ROOT / "local" / "databricks_runs" / RUN_ID
DEFAULT_RATES = DEFAULT_RUN / "block" / "coordination_rates.parquet"
DEFAULT_OUT = DEFAULT_RUN / "block" / "disruption_mechanism"
DEFAULT_REFERENCE_DIR = REPO_ROOT / "data" / "block_stability_calibration"


def parse_args():
    parser = argparse.ArgumentParser()
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--matches", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rates", type=Path, default=DEFAULT_RATES)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def _job(args):
    match_dir, windows, reference, seed = args
    return Path(match_dir).name, dm.build_match(match_dir, windows, reference, seed)


def main():
    args = parse_args()
    rates = pd.read_parquet(args.rates)
    rates["match_id"] = rates.match_id.astype(str)
    available = sorted(rates.match_id.unique())
    selected = ([str(m) for m in args.matches] if args.matches
                else available if args.all else available[:10])
    references = {
        league: pd.read_parquet(args.reference_dir / f"block_stability_reference_{league}.parquet")
        for league in ("nwsl", "wsl")
    }
    jobs = []
    for match_id in selected:
        windows = rates[rates.match_id.eq(match_id)]
        league = str(windows.league.iloc[0]).lower()
        jobs.append((str(data_root() / match_id), windows, references[league], args.seed))

    anchored, matched, panels = [], [], []
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(_job, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), start=1):
            match_id, (a, m, p) = future.result()
            if not a.empty:
                anchored.append(a)
            if not m.empty:
                # Pair ids are local to a match; make them global and stable.
                m = m.assign(local_pair_id=m.pair_id, pair_uid=match_id + ":" + m.pair_id.astype(str))
                matched.append(m)
                if not p.empty:
                    p = p.assign(pair_uid=match_id + ":" + p.pair_id.astype(str))
                    panels.append(p)
            print(f"{done}/{len(jobs)} matches  {time.time() - started:.0f}s", flush=True)

    anchored = pd.concat(anchored, ignore_index=True)
    matched = pd.concat(matched, ignore_index=True)
    panel = pd.concat(panels, ignore_index=True)
    order = sorted(matched.pair_uid.unique())
    pair_index = {uid: index for index, uid in enumerate(order)}
    matched["pair_id"] = matched.pair_uid.map(pair_index)
    panel["pair_id"] = panel.pair_uid.map(pair_index)
    matched = matched.sort_values(["pair_id", "event_group"]).reset_index(drop=True)
    panel = panel.sort_values(["pair_id", "event_group", "relative_second"]).reset_index(drop=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for column in anchored.columns:  # mixed-type provider columns break parquet
        if anchored[column].dtype == object:
            anchored[column] = anchored[column].astype(str)
    for column in matched.columns:
        if matched[column].dtype == object:
            matched[column] = matched[column].astype(str)
    anchored.to_parquet(args.out / "anchored_passes.parquet", index=False)
    matched.to_parquet(args.out / "matched_events.parquet", index=False)
    panel.to_parquet(args.out / "mechanism_panel.parquet", index=False)

    line_breaks = anchored[anchored.line_break]
    manifest = {
        "status": "complete",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(time.time() - started, 1),
        "selected_match_count": len(selected),
        "anchored_pass_count": int(len(anchored)),
        "anchored_line_break_count": int(len(line_breaks)),
        "anchored_back_line_break_count": int(line_breaks.back_line_break.sum()),
        "anchored_first_line_only_count": int(line_breaks.first_line_only.sum()),
        "matched_pair_count": int(matched.pair_id.nunique()),
        "matched_match_count": int(matched.match_id.nunique()),
        "matched_team_count": int(matched.def_team.nunique()),
        "panel_rows": int(len(panel)),
        "anchor": "pass release (player-possession frame_end)",
        "matching": {"exact": list(dm.MATCH_EXACT), "features": list(dm.MATCH_FEATURES),
                     "scales": list(dm.MATCH_SCALES), "max_distance": dm.MATCH_MAX_DISTANCE},
        "active_thresholds": list(dm.ACTIVE_THRESHOLDS),
        "primary_active_threshold": dm.PRIMARY_ACTIVE_THRESHOLD,
        "min_scoreable_pairs": dm.MIN_SCOREABLE_PAIRS,
        "min_baseline_seconds": dm.MIN_BASELINE_SECONDS,
        "seed": args.seed,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "matching"}, indent=2))


if __name__ == "__main__":
    main()
