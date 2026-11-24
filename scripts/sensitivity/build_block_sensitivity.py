"""Block-defense DCI sensitivity to the sync heading tolerance and the stability tolerance.

For every held-out match in the frozen calibration manifest, rebuild the production
block pipeline once (same windows, eligibility screens and frozen references), then
re-score the pair-frames on a grid of

  * heading tolerance (degrees): a pair of moving defenders is in sync when the angle
    between their velocities is at most this value (production: 30 degrees);
  * stability tolerance tau: a pair-frame is stable when |T| < tau, where
    T = (distance - L) / sigma against the frozen reference (production: 1.0).

Only these two values change. Window definitions, eligibility, the activity threshold,
the speed-ratio threshold and the references are fixed, so every grid point scores the
same windows and pair-frames.  Sync depends only on the angle and stability only on tau,
so the script stores counts per value and the analysis notebook combines any pair.

Outputs (never touches production files):
  <out>/window_counts.parquet      one row per eligible window
  <out>/team_match_counts.parquet  one row per defending team-match (unique pair-frames)
  <out>/manifest.json              grid, inputs, hashes, timing, baseline check

The baseline cell (30 degrees, tau 1.0) must reproduce the production run exactly;
the manifest records the comparison and the run is marked failed if it does not.

    DCI_DATA_ROOT=$PWD/sporting python scripts/sensitivity/build_block_sensitivity.py --workers 8
    ... --matches <id> <id> --out <dir>   # quick test; baseline check limited to those matches
"""
from __future__ import annotations

import argparse
import os
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dci.coordination import _unique_pair_rows  # noqa: E402
from dci.coordination_eligibility import eligible_windows  # noqa: E402
from dci.paths import data_root  # noqa: E402
from dci.preparation import prepare_match  # noqa: E402
from dci.sync import TAU_SPEED, MIN_SPEED, sync_flags, velocity_pairs  # noqa: E402
from dci.tension import build_match_tension, stability_flags  # noqa: E402
from dci.windows import build_match_windows, persistent_core_pair_mask, rows_by_window  # noqa: E402

RUN_ID = os.environ.get("DCI_RUN_ID", "all-20261028T201413Z")
RUN_BLOCK_DIR = ROOT / "local" / "databricks_runs" / RUN_ID / "block"
REFERENCE_DIR = ROOT / "data" / "block_stability_calibration"
DEFAULT_OUT = RUN_BLOCK_DIR / "sensitivity"

ANGLES_DEG = (15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
TAUS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
BASELINE_ANGLE, BASELINE_TAU = 30, 1.0

KEYS = ["match_id", "def_team"]
WINDOW_KEYS = ["match_id", "def_team", "period_id", "first_frame", "last_frame"]


def sync_col(angle: int) -> str:
    return f"in_sync_a{angle}"


def stab_col(tau: float) -> str:
    return f"stable_t{tau:g}"


def tau_dir(angle: float) -> float:
    """Cosine threshold exactly as dci.sync computes its default."""
    return float(np.cos(np.radians(float(angle))))


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_references(reference_dir: Path):
    """Verified frozen references and the held-out match -> league map."""
    manifest = json.loads((reference_dir / "calibration_manifest.json").read_text())
    if manifest.get("status") != "complete":
        raise ValueError("calibration manifest is not complete")
    references, league_of = {}, {}
    for league, details in manifest["leagues"].items():
        path = reference_dir / details["reference_file"]
        if sha256(path) != details["reference_sha256"]:
            raise ValueError(f"reference hash mismatch: {path}")
        references[league] = pd.read_parquet(path)
        for match_id in details["validation_match_ids"]:
            league_of[str(match_id)] = league
    return manifest, references, league_of


def score_match(job) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Window-level and team-match counts for every grid value in one match."""
    match_dir, league, reference = job
    match_dir = Path(match_dir)
    prepared = prepare_match(match_dir)
    windows = eligible_windows(build_match_windows(
        match_dir, phase_aligned=True, prepared=prepared)).reset_index(drop=True)
    if windows.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Sync: one pair table, re-flagged at each angle with the library rule.
    pairs = velocity_pairs(prepared.line_velocity)
    sync = None
    for angle in ANGLES_DEG:
        flags = sync_flags(pairs, v0=MIN_SPEED, tau_dir=tau_dir(angle), tau_speed=TAU_SPEED)
        if sync is None:
            sync = flags[["match_id", "period_id", "def_team", "frame_id", "pair_slot",
                          "player_id_a", "player_id_b", "eligible"]].copy()
            sync["in_sync"] = flags.in_sync      # placeholder, replaced below
        sync[sync_col(angle)] = flags.in_sync.to_numpy()
    sync["in_sync"] = sync[sync_col(BASELINE_ANGLE)]

    # Stability: frozen-reference tension once, re-flagged at each tau.
    tension = build_match_tension(match_dir, prepared.line, windows, resting=reference)
    stab = tension[["match_id", "period_id", "def_team", "frame_id", "pair",
                    "player_id_a", "player_id_b", "eligible"]].copy()
    for tau in TAUS:
        stab[stab_col(tau)] = stability_flags(tension, tau=tau).stable.to_numpy()
    stab["stable"] = stab[stab_col(BASELINE_TAU)]

    sync_cols = [sync_col(a) for a in ANGLES_DEG]
    stab_cols = [stab_col(t) for t in TAUS]

    # Window level: same expansion and core-four mask as window_sync_rate /
    # window_stability_rate; counts summed over the three adjacent pairs.
    def window_counts(flags, value_cols, eligible_name):
        rows = rows_by_window(windows, flags)
        rows = rows[persistent_core_pair_mask(windows, rows)]
        counts = rows.groupby("_w")[["eligible", *value_cols]].sum()
        return counts.rename(columns={"eligible": eligible_name})

    out = windows[["window_id", *WINDOW_KEYS, "phase"]].copy()
    out = out.join(window_counts(sync, sync_cols, "n_sync_eligible"))
    out = out.join(window_counts(stab, stab_cols, "n_stab_eligible"))
    count_cols = ["n_sync_eligible", *sync_cols, "n_stab_eligible", *stab_cols]
    out[count_cols] = out[count_cols].fillna(0).astype(np.int64)
    out["league"] = league

    # Team-match level: unique pair-frames across overlapping windows, as in
    # dci.coordination.team_match_dci_unique.
    def team_counts(flags, value_cols, eligible_name):
        rows = _unique_pair_rows(windows, flags)
        rows = rows[rows.eligible]
        counts = rows.groupby(KEYS)[value_cols].sum()
        counts[eligible_name] = rows.groupby(KEYS).size()
        return counts

    team = team_counts(sync, sync_cols, "n_sync_eligible").join(
        team_counts(stab, stab_cols, "n_stab_eligible"), how="outer")
    team = team.fillna(0).astype(np.int64).reset_index()
    team["n_windows"] = team.set_index(KEYS).index.map(windows.groupby(KEYS).size()).astype(int)
    team["league"] = league
    return out, team


def rate(k, n):
    return np.where(n > 0, k / np.where(n > 0, n, 1), np.nan)


def baseline_check(window_counts: pd.DataFrame, team_counts: pd.DataFrame) -> dict:
    """Compare the 30 degree / tau 1.0 cell with the production run."""
    prod_w = pd.read_parquet(RUN_BLOCK_DIR / "coordination_rates.parquet",
                             columns=[*WINDOW_KEYS, "sync_rate_unit", "stab_rate_unit",
                                      "DCI_window"])
    prod_t = pd.read_parquet(RUN_BLOCK_DIR / "coordination_rates_team_match.parquet",
                             columns=[*KEYS, "DCI_team_match"])
    for df in (prod_w, prod_t, window_counts, team_counts):
        df["match_id"] = df.match_id.astype(str)
        df["def_team"] = pd.to_numeric(df.def_team).astype(np.int64)
    scored = set(window_counts.match_id) | set(team_counts.match_id)
    prod_w = prod_w[prod_w.match_id.isin(scored)]
    prod_t = prod_t[prod_t.match_id.isin(scored)]

    w = window_counts.assign(
        sync=rate(window_counts[sync_col(BASELINE_ANGLE)], window_counts.n_sync_eligible),
        stab=rate(window_counts[stab_col(BASELINE_TAU)], window_counts.n_stab_eligible))
    w["dci"] = np.sqrt(w.sync * w.stab)
    m = prod_w.merge(w, on=WINDOW_KEYS, how="outer", indicator=True)
    both = m["_merge"].eq("both")

    t = team_counts.assign(
        sync=rate(team_counts[sync_col(BASELINE_ANGLE)], team_counts.n_sync_eligible),
        stab=rate(team_counts[stab_col(BASELINE_TAU)], team_counts.n_stab_eligible))
    t["dci"] = np.sqrt(t.sync * t.stab)
    mt = prod_t.merge(t, on=KEYS, how="outer", indicator=True)
    both_t = mt["_merge"].eq("both")

    result = {
        "windows_production": int(len(prod_w)),
        "windows_rebuilt": int(len(window_counts)),
        "windows_unmatched": int((~both).sum()),
        "max_abs_diff_sync_rate_unit": float((m.sync - m.sync_rate_unit)[both].abs().max()),
        "max_abs_diff_stab_rate_unit": float((m.stab - m.stab_rate_unit)[both].abs().max()),
        "max_abs_diff_DCI_window": float((m.dci - m.DCI_window)[both].abs().max()),
        "team_matches_production": int(len(prod_t)),
        "team_matches_rebuilt": int(len(team_counts)),
        "team_matches_unmatched": int((~both_t).sum()),
        "max_abs_diff_DCI_team_match": float((mt.dci - mt.DCI_team_match)[both_t].abs().max()),
    }
    tol = 1e-9
    result["passed"] = bool(
        result["windows_unmatched"] == 0 and result["team_matches_unmatched"] == 0
        and max(result["max_abs_diff_sync_rate_unit"], result["max_abs_diff_stab_rate_unit"],
                result["max_abs_diff_DCI_window"], result["max_abs_diff_DCI_team_match"]) <= tol)
    result["tolerance"] = tol
    return result


def git_revision() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--matches", nargs="+", help="explicit held-out match ids (test runs)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    manifest_cal, references, league_of = load_references(REFERENCE_DIR)
    root = data_root()
    held_out = sorted(m for m in league_of
                      if any((root / m / f"player_possessions.{s}").exists()
                             for s in ("csv", "parquet")))
    if args.matches:
        unknown = sorted(set(map(str, args.matches)) - set(held_out))
        if unknown:
            raise ValueError(f"not scorable held-out matches: {unknown}")
        selected = sorted(map(str, args.matches))
    else:
        selected = held_out

    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "status": "building",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed_at_utc": None,
        "git_revision": git_revision(),
        "source_run_id": RUN_ID,
        "data_root": str(root),
        "selection": "explicit" if args.matches else "all_scorable_held_out",
        "match_count": len(selected),
        "grid": {
            "heading_tolerance_deg": list(ANGLES_DEG),
            "stability_tau": list(TAUS),
            "baseline": {"heading_tolerance_deg": BASELINE_ANGLE, "stability_tau": BASELINE_TAU},
        },
        "fixed": {"activity_threshold_mps": MIN_SPEED, "speed_ratio_threshold": TAU_SPEED,
                  "windows": "production rolling 50/10 frames and eligibility screens",
                  "references": "frozen block-stability references"},
        "references": {
            "version": manifest_cal["reference_version"],
            "calibration_manifest_sha256": sha256(REFERENCE_DIR / "calibration_manifest.json"),
            "league_reference_sha256": {lg: d["reference_sha256"]
                                        for lg, d in manifest_cal["leagues"].items()},
        },
        "script_sha256": sha256(Path(__file__)),
        "workers": args.workers,
        "outputs": {},
        "baseline_check": None,
        "errors": [],
    }
    write_json(out / "manifest.json", manifest)

    t0 = time.time()
    jobs = [(str(root / m), league_of[m], references[league_of[m]]) for m in selected]
    windows, teams, errors = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(score_match, job): Path(job[0]).name for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            match_id = futures[future]
            try:
                w, t = future.result()
                if not w.empty:
                    windows.append(w)
                    teams.append(t)
            except Exception as exc:  # recorded, run marked failed
                errors.append({"match_id": match_id, "error": repr(exc)})
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} matches, {time.time() - t0:.0f} s", flush=True)

    window_counts = pd.concat(windows, ignore_index=True).sort_values(WINDOW_KEYS, kind="mergesort")
    team_counts = pd.concat(teams, ignore_index=True).sort_values(KEYS, kind="mergesort")
    for df in (window_counts, team_counts):
        df["match_id"] = df.match_id.astype(str)
        df["def_team"] = pd.to_numeric(df.def_team).astype(np.int64)
    window_path, team_path = out / "window_counts.parquet", out / "team_match_counts.parquet"
    window_counts.to_parquet(window_path, index=False)
    team_counts.to_parquet(team_path, index=False)

    check = baseline_check(window_counts.copy(), team_counts.copy())
    manifest.update(
        status="failed" if errors or (check is not None and not check["passed"]) else "complete",
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        runtime_seconds=round(time.time() - t0, 1),
        errors=errors,
        baseline_check=check,
        outputs={
            "window_counts": {"file": window_path.name, "rows": len(window_counts),
                              "sha256": sha256(window_path)},
            "team_match_counts": {"file": team_path.name, "rows": len(team_counts),
                                  "sha256": sha256(team_path)},
        },
    )
    write_json(out / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("status", "runtime_seconds", "baseline_check")},
                     indent=2))
    if manifest["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
