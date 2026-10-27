"""Build cached press-cover outputs for a reproducible match split.

Examples:
    python scripts/build_press_cover_split.py --split development --workers 6
    python scripts/build_press_cover_split.py --split validation --workers 6
    python scripts/build_press_cover_split.py --split all --workers 6

Development contains 10 matches selected from the sorted match list by one
``random.Random(seed)`` stream.  Validation contains the next 30 selections
from that stream after development is removed.  The default seed is 42.

Each split has an isolated output directory beneath
``data/press_cover_splits`` and a manifest recording its exact match ids and
configuration hash.  Rebuilding a match replaces its tables; if a successful
rebuild produces an empty table, any stale file for that match is removed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.press_cover.config import DEFAULT_CONFIG, load_config  # noqa: E402
from dci.press_cover.pipeline import TABLES, run_match, write_match  # noqa: E402
from dci.press_cover.preprocess import list_matches  # noqa: E402


SPLIT_SIZES = {"development": 10, "validation": 30}


def select_matches(split: str, seed: int = 42) -> tuple[list[str], dict]:
    """Return the requested deterministic split and its selection metadata."""
    available = sorted(map(str, list_matches()))
    required = SPLIT_SIZES["development"] + SPLIT_SIZES["validation"]
    if len(available) < required:
        raise ValueError(f"need at least {required} matches; found {len(available)}")

    rng = random.Random(seed)
    development = rng.sample(available, SPLIT_SIZES["development"])
    development_set = set(development)
    remaining = [match_id for match_id in available if match_id not in development_set]
    validation = rng.sample(remaining, SPLIT_SIZES["validation"])

    if not development_set.isdisjoint(validation):
        raise AssertionError("development and validation splits overlap")

    selected = {
        "development": development,
        "validation": validation,
        "all": available,
    }[split]
    metadata = {
        "available_match_count": len(available),
        "selection_method": "sorted match ids; one random.Random(seed) stream",
        "development_match_ids": development,
        "validation_match_ids": validation,
    }
    return selected, metadata


def split_directory(output_root: Path, split: str, seed: int) -> Path:
    """Keep each cache isolated so unrelated or stale matches cannot leak in."""
    if split == "all":
        return output_root / "all_matches"
    return output_root / f"{split}_seed{seed}"


def prune_unselected_files(output_dir: Path, selected: set[str]) -> None:
    """Remove generated match files that do not belong to this manifest."""
    for name in TABLES:
        table_dir = output_dir / name
        if not table_dir.exists():
            continue
        for path in table_dir.glob("*.parquet"):
            if path.stem not in selected:
                path.unlink()


def _remove_stale_empty_files(tables: dict, match_id: str, output_dir: Path) -> None:
    """Remove old files only after this match has rebuilt successfully."""
    for name in TABLES:
        table = tables.get(name)
        if table is None or table.empty:
            path = output_dir / name / f"{match_id}.parquet"
            path.unlink(missing_ok=True)


def build_one(job) -> dict:
    """Build and cache one match, returning counts rather than large tables."""
    match_id, config_path, output_dir_text = job
    output_dir = Path(output_dir_text)
    try:
        cfg = load_config(config_path)
        tables = run_match(match_id, cfg)
        write_match(tables, match_id, output_dir)
        _remove_stale_empty_files(tables, match_id, output_dir)

        windows = tables["press_windows"]
        metrics = tables["window_metrics"]
        eligible = metrics[metrics.eligible] if not metrics.empty else metrics
        return {
            "match_id": str(match_id),
            "ok": True,
            "error": None,
            "n_windows": len(windows),
            "n_press_without_cover": (
                int(windows.press_without_cover.sum()) if not windows.empty else 0
            ),
            "n_eligible_windows": len(eligible),
            "n_scored_frames": (
                int(eligible.n_scored_frames.sum()) if not eligible.empty else 0
            ),
            "n_sync_frames": (
                int(eligible.n_sync_frames.sum()) if not eligible.empty else 0
            ),
            "n_stable_frames": (
                int(eligible.n_stable_frames.sum()) if not eligible.empty else 0
            ),
            "n_joint_frames": (
                int(eligible.n_joint_frames.sum()) if not eligible.empty else 0
            ),
            "sr_norm_weighted": (
                float((eligible.SR_norm * eligible.n_scored_frames).sum())
                if not eligible.empty else 0.0
            ),
        }
    except Exception as exc:
        return {
            "match_id": str(match_id),
            "ok": False,
            "error": repr(exc),
        }


def config_digest(config_path: Path) -> str:
    """Hash the configuration so a cache can be tied to its definitions."""
    return hashlib.sha256(config_path.read_bytes()).hexdigest()


def pipeline_digest() -> str:
    """Hash press-cover source files so stale caches can be detected."""
    digest = hashlib.sha256()
    package = ROOT / "src" / "dci" / "press_cover"
    for path in sorted(package.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_manifest(output_dir: Path, payload: dict) -> None:
    """Atomically write the split manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "manifest.json"
    temporary = output_dir / "manifest.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(target)


def rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else np.nan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--split",
        required=True,
        choices=("development", "validation", "all"),
        help="match set to build",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--output-root",
        default="data/press_cover_splits",
        help="repository-relative or absolute cache root",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    output_root = Path(args.output_root).expanduser()
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    output_dir = split_directory(output_root, args.split, args.seed)

    config_path = Path(args.config).expanduser() if args.config else DEFAULT_CONFIG
    config_path = config_path.resolve()
    selected, selection = select_matches(args.split, args.seed)

    manifest = {
        "schema_version": 1,
        "status": "building",
        "split": args.split,
        "seed": args.seed if args.split != "all" else None,
        "match_count": len(selected),
        "match_ids": selected,
        "config_path": str(config_path),
        "config_sha256": config_digest(config_path),
        "pipeline_sha256": pipeline_digest(),
        **selection,
    }
    write_manifest(output_dir, manifest)
    prune_unselected_files(output_dir, set(selected))

    jobs = [(match_id, str(config_path), str(output_dir)) for match_id in selected]
    results = []
    completed_windows = 0
    completed_errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(build_one, job): job[0] for job in jobs}
        with tqdm(
            total=len(jobs),
            desc=f"build {args.split}",
            unit="match",
            dynamic_ncols=True,
        ) as progress:
            for future in as_completed(futures):
                match_id = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "match_id": str(match_id),
                        "ok": False,
                        "error": f"worker failure: {exc!r}",
                    }
                results.append(result)
                if result["ok"]:
                    completed_windows += result["n_windows"]
                else:
                    completed_errors += 1
                progress.set_postfix(
                    windows=f"{completed_windows:,}",
                    errors=completed_errors,
                    last=str(match_id),
                    refresh=False,
                )
                progress.update()

    errors = [result for result in results if not result["ok"]]
    complete = [result for result in results if result["ok"]]
    manifest.update(
        status="failed" if errors else "complete",
        completed_match_count=len(complete),
        errors=[{"match_id": r["match_id"], "error": r["error"]} for r in errors],
    )
    write_manifest(output_dir, manifest)

    n_windows = sum(r["n_windows"] for r in complete)
    n_eligible = sum(r["n_eligible_windows"] for r in complete)
    n_scored = sum(r["n_scored_frames"] for r in complete)
    n_without_cover = sum(r["n_press_without_cover"] for r in complete)
    n_sync = sum(r["n_sync_frames"] for r in complete)
    n_stable = sum(r["n_stable_frames"] for r in complete)
    n_joint = sum(r["n_joint_frames"] for r in complete)
    sr_norm_pooled = rate(sum(r["sr_norm_weighted"] for r in complete), n_scored)
    stab_pooled = rate(n_stable, n_scored)

    print(
        f"{len(complete)}/{len(selected)} {args.split} matches built, "
        f"{n_windows:,} press windows, {n_eligible:,} eligible windows"
    )
    print(
        f"pooled over this split: SR {rate(n_sync, n_scored):.3f}, "
        f"SR_norm {sr_norm_pooled:.3f}, StabRate {stab_pooled:.3f}, "
        f"DCI {np.sqrt(sr_norm_pooled * stab_pooled):.3f}, "
        f"JointRate {rate(n_joint, n_scored):.3f}, "
        f"cover_recognition {rate(n_windows - n_without_cover, n_windows):.3f}"
    )
    print(f"cache: {output_dir}")

    if errors:
        for result in errors:
            print(f"  {result['match_id']}: {result['error']}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
