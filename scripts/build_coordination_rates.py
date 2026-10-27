"""Build Phase 4/5 coordination rates (sync rate, stability rate) and the
Phase 6 DCI for a set of matches. Writes the per-window table and a unique-
frame team-match table beside it as parquet.

    python3 scripts/build_coordination_rates.py              # seeded 10-match sample
    python3 scripts/build_coordination_rates.py --all         # every match
    python3 scripts/build_coordination_rates.py --matches 1001995 1001996
"""
import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dci.block_manifest import (BLOCK_FPS, BLOCK_MANIFEST_SCHEMA_VERSION,  # noqa: E402
                                BLOCK_OUTPUT_VERSION, manifest_path,
                                output_record, run_fingerprint, utc_now,
                                write_manifest)
from dci.coordination import (add_coordination_rate, team_match_dci,  # noqa: E402
                              team_match_dci_unique)
from dci.coordination_eligibility import eligible_windows                 # noqa: E402
from dci.paths import data_root, match_dirs                                # noqa: E402
from dci.preparation import prepare_match                                  # noqa: E402
from dci.sync import build_match_sync, window_sync_rate                   # noqa: E402
from dci.tension import build_match_tension, window_stability_rate        # noqa: E402
from dci.windows import build_match_windows                                # noqa: E402

DEFAULT_REFERENCE_DIR = Path(__file__).resolve().parents[1] / "data" / "block_stability_calibration"


class BlockMatchError(RuntimeError):
    """Identify the match that failed inside a parallel block build."""

    def __init__(self, match_id: str, cause: Exception):
        self.match_id = str(match_id)
        super().__init__(f"block build failed for match {match_id}: {cause}")


def build_one_outputs(match_dir: Path, stability_reference: pd.DataFrame | None = None
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one match's window rates and unique-frame team-match rates."""
    prepared = prepare_match(match_dir)
    line, line_vel = prepared.line, prepared.line_velocity
    windows = eligible_windows(build_match_windows(
        match_dir, phase_aligned=True, prepared=prepared))
    if windows.empty:
        return windows, pd.DataFrame()

    sync_flags = build_match_sync(line_vel=line_vel)
    tension_flags = build_match_tension(
        match_dir, line, windows, resting=stability_reference)

    w = window_sync_rate(windows, sync_flags)
    w = window_stability_rate(w, tension_flags)
    rates = add_coordination_rate(w)
    team = team_match_dci_unique(windows, sync_flags, tension_flags)

    # Preserve the old overlapping-window result as an explicitly labelled
    # diagnostic while DCI_team_match is the primary match score.
    rolling = team_match_dci(rates)[
        ["match_id", "def_team", "sync_rate_unit_pooled",
         "stab_rate_unit_pooled", "DCI_pooled"]].rename(columns={
             "sync_rate_unit_pooled": "sync_rate_rolling_weighted",
             "stab_rate_unit_pooled": "stab_rate_rolling_weighted",
             "DCI_pooled": "DCI_rolling_weighted",
         })
    team = team.merge(rolling, on=["match_id", "def_team"], validate="one_to_one")
    return rates, team


def build_one(match_dir: Path, stability_reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compatibility wrapper returning only the window-level table."""
    return build_one_outputs(match_dir, stability_reference)[0]


def _score_one(job) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Process-pool entry point for one independent match."""
    match_dir_text, stability_reference = job
    match_dir = Path(match_dir_text)
    rates, team_rates = build_one_outputs(match_dir, stability_reference)
    return match_dir.name, rates, team_rates


def score_matches(jobs: list[tuple[Path, pd.DataFrame | None]], workers: int):
    """Yield completed match outputs, optionally across several local processes."""
    if workers == 1:
        for match_dir, reference in jobs:
            try:
                yield _score_one((str(match_dir), reference))
            except Exception as exc:
                raise BlockMatchError(match_dir.name, exc) from exc
        return

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_score_one, (str(match_dir), reference)): match_dir.name
            for match_dir, reference in jobs
        }
        for future in as_completed(futures):
            match_id = futures[future]
            try:
                yield future.result()
            except Exception as exc:
                raise BlockMatchError(match_id, exc) from exc


def load_frozen_references(reference_dir: Path) -> tuple[dict, dict[str, pd.DataFrame], dict[str, str]]:
    """Load a completed calibration manifest, its tables, and match-to-league map."""
    manifest_path = reference_dir / "calibration_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"missing {manifest_path}; run scripts/build_block_stability_reference.py first")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError(f"calibration manifest is not complete: {manifest.get('status')}")
    if not manifest.get("reference_version"):
        raise ValueError("calibration manifest has no reference_version")

    references, match_league = {}, {}
    for league, details in manifest["leagues"].items():
        path = reference_dir / details["reference_file"]
        actual_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_digest != details.get("reference_sha256"):
            raise ValueError(f"reference hash mismatch for {path}")
        references[league] = pd.read_parquet(path)
        for key in ("calibration_match_ids", "validation_match_ids"):
            for match_id in details[key]:
                if str(match_id) in match_league:
                    raise ValueError(f"match {match_id} appears in more than one league")
                match_league[str(match_id)] = league
    return manifest, references, match_league


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="build every match")
    ap.add_argument("--matches", nargs="+", help="specific match ids")
    ap.add_argument("--out", default=None, help="output parquet path")
    ap.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR,
                    help="directory containing frozen league reference tables")
    ap.add_argument("--include-calibration", action="store_true",
                    help="score calibration matches too (exclude them from outcome validation)")
    ap.add_argument("--self-calibrate", action="store_true",
                    help="legacy diagnostic mode: learn spacing from each scored match")
    ap.add_argument("--workers", type=int, default=1,
                    help="matches to process concurrently (default: 1)")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be at least 1")

    manifest = references = match_league = None
    calibration_ids: set[str] = set()
    if not args.self_calibrate:
        manifest, references, match_league = load_frozen_references(args.reference_dir)
        calibration_ids = {
            str(match_id)
            for details in manifest["leagues"].values()
            for match_id in details["calibration_match_ids"]
        }

    available = match_dirs()
    if args.matches:
        ms = [data_root() / str(m) for m in args.matches]
        blocked = [p.name for p in ms if p.name in calibration_ids]
        if blocked and not args.include_calibration:
            raise ValueError(
                "requested calibration matches cannot enter outcome output without "
                f"--include-calibration: {blocked}")
    else:
        candidates = available if args.include_calibration else [
            p for p in available if p.name not in calibration_ids]
        ms = candidates if args.all else random.Random(42).sample(candidates, 10)

    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[1] / "data" / "coordination_rates.parquet")
    out = out.resolve()
    team_out = out.with_name(f"{out.stem}_team_match{out.suffix}")
    run_manifest_path = manifest_path(out)
    reference_dir = None if args.self_calibrate else args.reference_dir.resolve()
    fingerprint = run_fingerprint(reference_dir)
    selection_mode = "explicit" if args.matches else "all" if args.all else "seeded_sample"
    run_manifest = {
        "schema_version": BLOCK_MANIFEST_SCHEMA_VERSION,
        "output_version": BLOCK_OUTPUT_VERSION,
        "status": "building",
        "started_at_utc": utc_now(),
        "completed_at_utc": None,
        "command": [str(arg) for arg in sys.argv],
        "selection": {
            "mode": selection_mode,
            "seed": 42 if selection_mode == "seeded_sample" else None,
            "selected_match_count": len(ms),
            "selected_match_ids": [path.name for path in ms],
            "include_calibration": bool(args.include_calibration),
            "excluded_calibration_match_ids": (
                [] if args.include_calibration else sorted(calibration_ids)),
            "selected_calibration_match_ids": sorted(
                path.name for path in ms if path.name in calibration_ids),
        },
        "method": {
            "fps": BLOCK_FPS,
            "workers": args.workers,
            "window_dci": "geometric_mean",
            "team_match_dci": "geometric_mean",
            "team_match_aggregation": "unique_frame_pair",
            "rolling_window_score_role": "diagnostic_only",
        },
        "stability_reference": {
            "mode": "same_match_diagnostic" if args.self_calibrate else "frozen",
            "directory": str(reference_dir) if reference_dir is not None else None,
            "version": manifest.get("reference_version") if manifest is not None else None,
            "calibration_manifest_sha256": (
                hashlib.sha256((reference_dir / "calibration_manifest.json").read_bytes()).hexdigest()
                if reference_dir is not None else None),
            "league_reference_sha256": (
                {league: details["reference_sha256"]
                 for league, details in manifest["leagues"].items()}
                if manifest is not None else {}),
        },
        "fingerprint": fingerprint,
        "outputs": {},
        "result": {},
        "error": None,
    }
    write_manifest(run_manifest_path, run_manifest)

    tables, team_tables = [], []
    output_match_ids, empty_match_ids = [], []
    current_match_id = None
    try:
        jobs = []
        league_by_match = {}
        for match_dir in ms:
            league = match_league.get(match_dir.name) if match_league is not None else None
            if references is not None and league is None:
                raise ValueError(f"match {match_dir.name} is absent from calibration manifest")
            reference = references[league] if references is not None else None
            jobs.append((match_dir, reference))
            league_by_match[match_dir.name] = league

        completed = score_matches(jobs, args.workers)
        with tqdm(total=len(jobs), desc="block DCI", unit="match", dynamic_ncols=True) as progress:
            for match_id, table, team_table in completed:
                current_match_id = match_id
                league = league_by_match[match_id]
                match_dir = data_root() / match_id
                progress.set_postfix(last=match_id, refresh=False)
                progress.update()
                if not table.empty:
                    frozen = references is not None
                    table["league"] = league
                    table["stability_reference_mode"] = (
                        "frozen" if frozen else "same_match_diagnostic")
                    table["stability_reference_sha256"] = (
                        manifest["leagues"][league]["reference_sha256"] if frozen else None)
                    table["stability_reference_version"] = (
                        manifest["reference_version"] if frozen else None)
                    table["calibration_match"] = match_dir.name in calibration_ids
                    tables.append(table)
                    team_table["league"] = league
                    team_table["stability_reference_mode"] = (
                        "frozen" if frozen else "same_match_diagnostic")
                    team_table["stability_reference_sha256"] = (
                        manifest["leagues"][league]["reference_sha256"] if frozen else None)
                    team_table["stability_reference_version"] = (
                        manifest["reference_version"] if frozen else None)
                    team_table["calibration_match"] = match_dir.name in calibration_ids
                    team_tables.append(team_table)
                    output_match_ids.append(match_dir.name)
                else:
                    empty_match_ids.append(match_dir.name)

        if not tables:
            raise RuntimeError("none of the selected matches produced eligible windows")
        rates = pd.concat(tables, ignore_index=True)
        team_rates = pd.concat(team_tables, ignore_index=True)
        rate_sort = [column for column in ("match_id", "def_team", "period_id",
                                            "first_frame", "last_frame")
                     if column in rates]
        team_sort = [column for column in ("match_id", "def_team") if column in team_rates]
        rates = rates.sort_values(rate_sort, kind="mergesort").reset_index(drop=True)
        team_rates = team_rates.sort_values(team_sort, kind="mergesort").reset_index(drop=True)
        output_match_ids.sort()
        empty_match_ids.sort()
        out.parent.mkdir(parents=True, exist_ok=True)
        window_tmp = out.with_suffix(out.suffix + ".tmp")
        team_tmp = team_out.with_suffix(team_out.suffix + ".tmp")
        rates.to_parquet(window_tmp, index=False)
        team_rates.to_parquet(team_tmp, index=False)
        window_tmp.replace(out)
        team_tmp.replace(team_out)

        final_fingerprint = run_fingerprint(reference_dir)
        if final_fingerprint["combined_sha256"] != fingerprint["combined_sha256"]:
            raise RuntimeError("pipeline or reference inputs changed during the block build")
        run_manifest.update(
            status="complete",
            completed_at_utc=utc_now(),
            outputs={
                "window_rates": output_record(
                    out, len(rates), rates.match_id.astype(str).nunique()),
                "team_match_rates": output_record(
                    team_out, len(team_rates), team_rates.match_id.astype(str).nunique()),
            },
            result={
                "output_match_count": len(output_match_ids),
                "output_match_ids": output_match_ids,
                "calibration_match_ids_in_output": sorted(
                    set(output_match_ids) & calibration_ids),
                "empty_match_count": len(empty_match_ids),
                "empty_match_ids": empty_match_ids,
                "failed_match_id": None,
            },
        )
        write_manifest(run_manifest_path, run_manifest)
    except Exception as exc:
        failed_match_id = getattr(exc, "match_id", current_match_id)
        run_manifest.update(
            status="failed",
            completed_at_utc=utc_now(),
            result={
                "output_match_count": len(output_match_ids),
                "output_match_ids": output_match_ids,
                "calibration_match_ids_in_output": sorted(
                    set(output_match_ids) & calibration_ids),
                "empty_match_count": len(empty_match_ids),
                "empty_match_ids": empty_match_ids,
                "failed_match_id": failed_match_id,
            },
            error=repr(exc),
        )
        write_manifest(run_manifest_path, run_manifest)
        raise

    print(f"\n{len(rates):,} windows from {rates.match_id.nunique()} matches -> {out}")
    print(f"team-match DCI -> {team_out}")
    print(f"run manifest -> {run_manifest_path}")
    for col in ("sync_rate_unit", "stab_rate_unit", "DCI_window", "DCI_window_smoothed"):
        print(f"{col:<20} median {rates[col].median():.3f}, "
              f"zero in {rates[col].eq(0).sum():,} windows")


if __name__ == "__main__":
    main()
