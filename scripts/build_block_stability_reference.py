"""Build frozen, league-specific block-stability calibration tables.

The selected matches establish expected adjacent-pair spacing. They are saved
in a manifest and must be kept out of ordinary outcome validation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.coordination_eligibility import spatial_reference_windows  # noqa: E402
from dci.paths import data_root  # noqa: E402
from dci.preparation import prepare_match  # noqa: E402
from dci.tension import (PRIMARY_BLOCK_PHASES, label_block_phase,  # noqa: E402
                         mark_eligible, pair_distances)
from dci.windows import build_match_windows  # noqa: E402


LEAGUE_PATTERNS = {
    "wsl": "Women`s Super League",
    "nwsl": "NWSL",
}
REFERENCE_VERSION = "block-stability-v1"
MIN_CELL_MATCHES = 2
MIN_CELL_FRAMES = 500


def league_matches(metadata: pd.DataFrame, league: str) -> pd.DataFrame:
    """Return match metadata for one supported league."""
    pattern = LEAGUE_PATTERNS[league]
    out = metadata[metadata.competition_edition_name.str.contains(
        pattern, case=False, na=False, regex=False)].copy()
    if out.empty:
        raise ValueError(f"no matches found for {league}")
    return out


def select_calibration_matches(matches: pd.DataFrame, fraction: float,
                               min_team_matches: int, seed: int) -> list[str]:
    """Select a deterministic sample with minimum representation for every team."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between zero and one")
    rows = matches[["match_id", "home_team_id", "away_team_id"]].copy()
    rows["match_id"] = rows.match_id.astype(str)
    teams = sorted(set(rows.home_team_id) | set(rows.away_team_id))
    available = pd.concat([rows.home_team_id, rows.away_team_id]).value_counts()
    short = available[available < min_team_matches]
    if len(short):
        raise ValueError(f"teams lack {min_team_matches} available matches: {short.to_dict()}")

    target = max(math.ceil(len(rows) * fraction),
                 math.ceil(len(teams) * min_team_matches / 2))
    rng = random.Random(seed)
    tie_break = {mid: rng.random() for mid in rows.match_id}
    counts = {team: 0 for team in teams}
    selected: list[str] = []
    remaining = rows.set_index("match_id")

    while min(counts.values()) < min_team_matches:
        candidates = []
        for mid, row in remaining.iterrows():
            participants = (row.home_team_id, row.away_team_id)
            deficient = sum(counts[t] < min_team_matches for t in participants)
            need = sum(max(min_team_matches - counts[t], 0) for t in participants)
            candidates.append((deficient, need, tie_break[mid], mid, participants))
        _, _, _, chosen, participants = max(candidates)
        selected.append(chosen)
        for team in participants:
            counts[team] += 1
        remaining = remaining.drop(chosen)

    extras = list(remaining.index)
    rng.shuffle(extras)
    selected.extend(extras[:max(0, target - len(selected))])
    return sorted(selected)


def calibration_pair_frames(match_id: str, root: str) -> pd.DataFrame:
    """Return unique eligible primary-block pair-frames for one match."""
    match_dir = Path(root) / str(match_id)
    prepared = prepare_match(match_dir)
    windows = spatial_reference_windows(build_match_windows(
        match_dir, phase_aligned=True, prepared=prepared)).reset_index(drop=True)
    if windows.empty:
        return pd.DataFrame(columns=["match_id", "def_team", "phase", "pair", "d"])
    pairs = mark_eligible(pair_distances(prepared.line), windows)
    pairs = label_block_phase(pairs, match_dir)
    pairs = pairs[pairs.eligible & pairs.phase.isin(PRIMARY_BLOCK_PHASES)]
    cols = ["match_id", "period_id", "frame_id", "def_team", "phase", "pair", "d"]
    return pairs[cols].drop_duplicates(
        ["match_id", "period_id", "frame_id", "def_team", "pair"])


def robust_scale(values: pd.Series) -> float:
    """MAD-based scale, with sample standard deviation as a rare fallback."""
    values = values.dropna().astype(float)
    if values.empty:
        return np.nan
    median = values.median()
    scale = 1.4826 * (values - median).abs().median()
    if not np.isfinite(scale) or scale <= 0:
        scale = values.std(ddof=1)
    return float(scale)


def build_reference(frames: pd.DataFrame, league: str, metadata: pd.DataFrame,
                    seed: int, fraction: float) -> pd.DataFrame:
    """Create team references plus phase/pair league fallbacks."""
    keys = ["def_team", "phase", "pair"]
    cell = (frames.groupby(keys).agg(
        L=("d", "median"), n_frames=("d", "size"),
        n_matches=("match_id", "nunique")).reset_index())
    frames = frames.merge(cell[keys + ["L"]].rename(columns={"L": "team_L"}),
                          on=keys, validate="many_to_one")
    frames["within_team_residual"] = frames.d - frames.team_L

    common_scale = (frames.groupby(["phase", "pair"]).within_team_residual
                    .apply(robust_scale).rename("sigma_within").reset_index())
    league_rows = (frames.groupby(["phase", "pair"]).agg(
        L=("d", "median"), n_frames=("d", "size"),
        n_matches=("match_id", "nunique")).reset_index())
    total_scale = (frames.groupby(["phase", "pair"]).d
                   .apply(robust_scale).rename("sigma").reset_index())
    league_rows = league_rows.merge(total_scale, on=["phase", "pair"])
    league_rows["reference_level"] = "league"
    league_rows["def_team"] = np.nan
    league_rows["team_name"] = pd.NA

    team_rows = cell.merge(common_scale, on=["phase", "pair"])
    team_rows = team_rows[(team_rows.n_matches >= MIN_CELL_MATCHES)
                          & (team_rows.n_frames >= MIN_CELL_FRAMES)].copy()
    team_rows["sigma"] = team_rows.pop("sigma_within")
    team_rows["reference_level"] = "team"
    names = pd.concat([
        metadata[["home_team_id", "home_team_name"]].rename(
            columns={"home_team_id": "def_team", "home_team_name": "team_name"}),
        metadata[["away_team_id", "away_team_name"]].rename(
            columns={"away_team_id": "def_team", "away_team_name": "team_name"}),
    ]).drop_duplicates("def_team")
    team_rows = team_rows.merge(names, on="def_team", how="left", validate="many_to_one")

    out = pd.concat([team_rows, league_rows], ignore_index=True, sort=False)
    out.insert(0, "league", league)
    out.insert(0, "reference_version", REFERENCE_VERSION)
    out["competition_edition_id"] = int(metadata.competition_edition_id.iloc[0])
    out["calibration_seed"] = seed
    out["calibration_fraction"] = fraction
    out["expected_spacing_m"] = out.L
    out["tolerance_scale_m"] = out.sigma
    cols = ["reference_version", "league", "competition_edition_id",
            "reference_level", "def_team",
            "team_name", "phase", "pair", "expected_spacing_m",
            "tolerance_scale_m", "L", "sigma", "n_frames", "n_matches",
            "calibration_seed", "calibration_fraction"]
    out = out[cols].sort_values(
        ["reference_level", "def_team", "phase", "pair"], na_position="first")
    if out[["L", "sigma"]].isna().any(axis=None) or (out.sigma <= 0).any():
        raise ValueError(f"{league} reference contains invalid center or tolerance")
    return out.reset_index(drop=True)


def digest(paths: list[Path]) -> str:
    value = hashlib.sha256()
    for path in paths:
        value.update(path.name.encode())
        value.update(path.read_bytes())
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--min-team-matches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "data" / "block_stability_calibration")
    args = parser.parse_args()

    root = data_root()
    metadata_path = root / "matches.csv"
    metadata = pd.read_csv(metadata_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "building",
        "reference_version": REFERENCE_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "fraction": args.fraction,
        "min_team_matches": args.min_team_matches,
        "min_cell_matches": MIN_CELL_MATCHES,
        "min_cell_frames": MIN_CELL_FRAMES,
        "source_digest": digest([Path(__file__), ROOT / "src" / "dci" / "tension.py",
                                  ROOT / "src" / "dci" / "windows.py"]),
        "leagues": {},
    }

    try:
        for offset, league in enumerate(LEAGUE_PATTERNS):
            league_meta = league_matches(metadata, league)
            selected = select_calibration_matches(
                league_meta, args.fraction, args.min_team_matches, args.seed + offset)
            print(f"{league.upper()}: {len(selected)} calibration matches", flush=True)
            tables = []
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(calibration_pair_frames, mid, str(root)): mid
                           for mid in selected}
                for i, future in enumerate(as_completed(futures), 1):
                    mid = futures[future]
                    table = future.result()
                    tables.append(table)
                    print(f"  [{i}/{len(selected)}] {mid}: {len(table):,} pair-frames",
                          flush=True)
            frames = pd.concat(tables, ignore_index=True)
            reference = build_reference(
                frames, league, league_meta, args.seed + offset, args.fraction)
            output = args.output_dir / f"block_stability_reference_{league}.parquet"
            reference.to_parquet(output, index=False)
            reference_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
            all_ids = set(league_meta.match_id.astype(str))
            selected_set = set(selected)
            manifest["leagues"][league] = {
                "competition_edition_name": league_meta.competition_edition_name.iloc[0],
                "competition_edition_id": int(league_meta.competition_edition_id.iloc[0]),
                "n_available_matches": len(league_meta),
                "n_calibration_matches": len(selected),
                "n_validation_matches": len(all_ids - selected_set),
                "calibration_match_ids": selected,
                "validation_match_ids": sorted(all_ids - selected_set),
                "n_pair_frames": len(frames),
                "n_reference_rows": len(reference),
                "reference_file": output.name,
                "reference_sha256": reference_sha256,
            }
            print(f"  wrote {len(reference)} reference rows -> {output}", flush=True)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = repr(exc)
        raise
    finally:
        target = args.output_dir / "calibration_manifest.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(target)


if __name__ == "__main__":
    main()
