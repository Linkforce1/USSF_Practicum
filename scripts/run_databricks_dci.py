"""Run reproducible DCI builds against data stored in a Databricks Volume.

Use ``--mode smoke`` first. It scores one held-out WSL match and one held-out
NWSL match. Only after those outputs are compared with a local run should
``--mode all`` be launched.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import scipy


def repository_root() -> Path:
    """Find the checkout when Databricks executes a script without ``__file__``."""
    starts = []
    script_file = globals().get("__file__")
    if script_file:
        starts.append(Path(script_file).resolve().parent)
    starts.append(Path.cwd().resolve())
    starts.extend(Path(entry).resolve() for entry in sys.path if entry)

    seen = set()
    for start in starts:
        for candidate in (start, *start.parents):
            if candidate in seen:
                continue
            seen.add(candidate)
            if ((candidate / "scripts" / "run_databricks_dci.py").is_file()
                    and (candidate / "src" / "dci").is_dir()):
                return candidate
    raise RuntimeError(
        "could not locate the repository root from the script, working directory, or sys.path")


ROOT = repository_root()
DEFAULT_VOLUME_ROOT = Path("/Volumes/workspace/default/ussf_dci_project")
SMOKE_MATCHES = ("1728546", "2008095")  # held-out WSL, held-out NWSL
REQUIRED_CALIBRATION_FILES = (
    "calibration_manifest.json",
    "block_stability_reference_wsl.parquet",
    "block_stability_reference_nwsl.parquet",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def git_revision() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            text=True, capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _has_table(match_dir: Path, stem: str) -> bool:
    return any((match_dir / f"{stem}.{suffix}").is_file()
               for suffix in ("parquet", "csv"))


def _missing_required_tables(data_root: Path, match_id: str) -> list[str]:
    match_dir = data_root / match_id
    return [stem for stem in ("tracking", "lineup", "player_possessions")
            if not _has_table(match_dir, stem)]


def preflight(volume_root: Path, mode: str, *, require_volume: bool = True) -> dict:
    """Validate uploaded inputs and return the exact match inventory."""
    if require_volume and not str(volume_root).startswith("/Volumes/"):
        raise ValueError("Databricks volume root must start with /Volumes/")
    data_root = volume_root / "input" / "sporting-refresh"
    reference_dir = volume_root / "calibration" / "block_stability_calibration"
    if not data_root.is_dir():
        raise FileNotFoundError(f"missing input directory: {data_root}")
    if not (data_root / "matches.csv").is_file():
        raise FileNotFoundError(f"missing match metadata: {data_root / 'matches.csv'}")
    missing_reference = [name for name in REQUIRED_CALIBRATION_FILES
                         if not (reference_dir / name).is_file()]
    if missing_reference:
        raise FileNotFoundError(f"missing calibration files: {missing_reference}")

    calibration = json.loads((reference_dir / "calibration_manifest.json").read_text())
    if calibration.get("status") != "complete":
        raise ValueError("block calibration manifest is not complete")
    calibration_ids = {
        str(match_id)
        for details in calibration["leagues"].values()
        for match_id in details["calibration_match_ids"]
    }
    analysis_ids = {
        str(match_id)
        for details in calibration["leagues"].values()
        for match_id in details["validation_match_ids"]
    }
    expected = calibration_ids | analysis_ids
    if calibration_ids & analysis_ids:
        raise ValueError("calibration and held-out analysis matches overlap")
    available = sorted(path.name for path in data_root.iterdir() if path.is_dir())
    missing_matches = sorted(expected - set(available))
    if missing_matches:
        raise FileNotFoundError(
            f"{len(missing_matches)} expected matches are missing; first: {missing_matches[:8]}")

    if not set(SMOKE_MATCHES).issubset(analysis_ids):
        raise ValueError("smoke matches must be held-out analysis matches")
    incomplete = {
        match_id: missing
        for match_id in sorted(analysis_ids)
        if (missing := _missing_required_tables(data_root, match_id))
    }
    if any(match_id in incomplete for match_id in SMOKE_MATCHES):
        raise FileNotFoundError(
            f"smoke match inputs are incomplete: "
            f"{ {mid: incomplete[mid] for mid in SMOKE_MATCHES if mid in incomplete} }")
    scorable_analysis_ids = sorted(analysis_ids - set(incomplete))
    selected = list(SMOKE_MATCHES) if mode == "smoke" else scorable_analysis_ids

    return {
        "data_root": str(data_root),
        "reference_dir": str(reference_dir),
        "available_match_count": len(available),
        "expected_match_count": len(expected),
        "calibration_match_count": len(calibration_ids),
        "analysis_match_count": len(analysis_ids),
        "scorable_analysis_match_count": len(scorable_analysis_ids),
        "incomplete_analysis_matches": incomplete,
        "unexpected_match_ids": sorted(set(available) - expected),
        "selected_match_ids": selected,
        "selection_role": "held_out_analysis",
        "calibration_version": calibration["reference_version"],
    }


def run_command(command: list[str], env: dict[str, str]) -> None:
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("smoke", "all"), default="smoke")
    parser.add_argument("--volume-root", type=Path, default=DEFAULT_VOLUME_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    volume_root = args.volume_root
    inventory = preflight(volume_root, args.mode)
    print(json.dumps(inventory, indent=2))
    if args.preflight_only:
        print("Databricks input preflight passed.")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = args.run_id or f"{args.mode}-{stamp}"
    run_dir = volume_root / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    manifest_path = run_dir / "databricks_run_manifest.json"
    manifest = {
        "schema_version": 1,
        "status": "building",
        "mode": args.mode,
        "run_id": run_id,
        "started_at_utc": utc_now(),
        "completed_at_utc": None,
        "git_revision": git_revision(),
        "workers": args.workers,
        "volume_root": str(volume_root),
        "inventory": inventory,
        "python": sys.version,
        "libraries": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "scipy": scipy.__version__,
        },
        "error": None,
    }
    write_json(manifest_path, manifest)

    env = os.environ.copy()
    env["DCI_DATA_ROOT"] = inventory["data_root"]
    python = sys.executable
    press_command = [
        python, str(ROOT / "scripts" / "build_press_cover_split.py"),
        "--workers", str(args.workers),
        "--output-root", str(run_dir / "press_cover"),
    ]
    block_command = [
        python, str(ROOT / "scripts" / "build_coordination_rates.py"),
        "--workers", str(args.workers),
        "--reference-dir", inventory["reference_dir"],
        "--out", str(run_dir / "block" / "coordination_rates.parquet"),
    ]
    selected = inventory["selected_match_ids"]
    press_command.extend(["--matches", *selected])
    block_command.extend(["--matches", *selected])

    try:
        run_command(press_command, env)
        run_command(block_command, env)
        manifest.update(status="complete", completed_at_utc=utc_now())
    except Exception as exc:
        manifest.update(status="failed", completed_at_utc=utc_now(), error=repr(exc))
        raise
    finally:
        write_json(manifest_path, manifest)

    print(f"\nDatabricks {args.mode} run complete: {run_dir}")


if __name__ == "__main__":
    main()
