"""Build exact-window open-play xT outcomes for the Phase 9 block analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from dci.threat import (DEFAULT_XT_PATH, add_possession_xt,  # noqa: E402
                        window_threat_table)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        default=os.environ.get("DCI_RUN_ID", "all-20261028T201413Z"),
        help="Databricks output run under local/databricks_runs",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("DCI_DATA_ROOT", REPO / "sporting-refresh")),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output parquet; defaults to the run's block directory",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build(run_id: str, data_root: Path, output: Path | None = None) -> Path:
    run_dir = REPO / "local" / "databricks_runs" / run_id
    block_dir = run_dir / "block"
    source_path = block_dir / "coordination_rates.parquet"
    output_path = output or block_dir / "window_threat.parquet"
    manifest_path = output_path.with_name(f"{output_path.stem}_manifest.json")

    windows = pd.read_parquet(source_path)
    windows["match_id"] = windows["match_id"].astype("string")
    matches = pd.read_csv(
        data_root / "matches.csv",
        usecols=["match_id", "pitch_length", "pitch_width"],
    )
    matches["match_id"] = matches["match_id"].astype("string")
    metadata = matches.set_index("match_id")

    possession_parts = []
    missing_event_files = []
    for match_id in sorted(windows["match_id"].unique()):
        event_path = data_root / str(match_id) / "player_possessions.csv"
        if not event_path.exists():
            missing_event_files.append(str(match_id))
            continue
        if match_id not in metadata.index:
            raise ValueError(f"match {match_id} has no pitch metadata")
        meta = metadata.loc[match_id]
        possessions = pd.read_csv(event_path)
        possessions["match_id"] = possessions["match_id"].astype("string")
        enriched = add_possession_xt(
            possessions,
            float(meta.pitch_length),
            float(meta.pitch_width),
        )
        possession_parts.append(enriched)

    if not possession_parts:
        raise ValueError("no player-possession files were available for the DCI windows")
    possessions = pd.concat(possession_parts, ignore_index=True)
    table, links = window_threat_table(windows, possessions)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output_path, index=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "source_windows": str(source_path),
        "source_data_root": str(data_root.resolve()),
        "matrix": str(DEFAULT_XT_PATH),
        "matrix_sha256": _sha256(DEFAULT_XT_PATH),
        "output": str(output_path),
        "rows": int(len(table)),
        "matches": int(table["match_id"].nunique()),
        "defending_team_matches": int(
            table[["match_id", "def_team"]].drop_duplicates().shape[0]
        ),
        "linked_action_rows": int(len(links)),
        "windows_with_observed_action": int(table["has_observed_action"].sum()),
        "windows_with_eligible_xt_action": int(table["has_eligible_xt_action"].sum()),
        "windows_with_shot": int(table["has_shot"].sum()),
        "missing_player_possession_matches": missing_event_files,
        "rules": {
            "action_time": "frame_end inside inclusive window bounds",
            "opponent": "possession team_id differs from window def_team",
            "primary_actions": "successful open-play passes and open-play shots",
            "empty_window_sums": 0.0,
            "overlapping_windows": "action is retained in every containing window",
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return output_path


if __name__ == "__main__":
    args = _arguments()
    build(args.run_id, args.data_root, args.output)
