"""Block-defense DCI for back-three, back-four and back-five units, tied to xT.

A supporting analysis, independent of the production build.  Production always scores
the 4 deepest outfielders.  Here each rolling block window is assigned the formation
SkillCorner gives the defending phase (first digit of ``defensive_structure``), and the
back line is the N deepest outfielders for that formation (N = 3, 4 or 5).  Sync and
stability rules and thresholds are unchanged (30 degrees, tau 1.0).

Differences from production, all deliberate:
  * formation: a window belongs to group N when the labelled back-line size is N on
    >= 80 % of its frames; windows with no label, or a mixed label, are in no group;
  * persistent core: the "persistent core four" screen becomes a persistent core of N
    (dci.windows.CORE_LINE_SIZE is overridden here; src/ is not modified);
  * stability references: league-level only, for every group including the back four.
    L = median pair distance and sigma = 1.4826 x MAD per league x N x block phase x
    pair, fit on the 61 calibration matches using only windows labelled with that
    formation.  A cell needs >= 2 matches and >= 500 pair-frames; pair-frames in
    thinner cells have no reference.  Windows left with no stability pair-frame are
    excluded and counted.

The script also re-scores every eligible N = 4 window with the production references
and compares it with the production run, to confirm that the override path reproduces
the production pipeline.

Outputs: local/databricks_runs/<run>/block/formations/
  references.parquet     league x N x phase x pair cells (kept and too-thin)
  windows.parquet        one row per eligible window per formation group (+ xT)
  team_match.parquet     one row per defending team-match per formation group (+ xT)
  funnel.parquet         window funnel per formation group
  labels.parquet         position labels of line players per formation group
  manifest.json

    DCI_DATA_ROOT=$PWD/sporting python scripts/formations/build_block_formations.py --workers 8
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import dci.windows as dci_windows  # noqa: E402
from dci.adjacency import defensive_line  # noqa: E402
from dci.coordination import add_coordination_rate, team_match_dci_unique  # noqa: E402
from dci.coordination_eligibility import (COORDINATION_SCREENS,  # noqa: E402
                                          SPATIAL_REFERENCE_SCREENS, screen_mask)
from dci.phases import defending_intervals, phase_intervals  # noqa: E402
from dci.preparation import VELOCITY_COLUMNS, prepare_match  # noqa: E402
from dci.sync import build_match_sync, window_sync_rate  # noqa: E402
from dci.tension import (PRIMARY_BLOCK_PHASES, build_match_tension,  # noqa: E402
                         label_block_phase, mark_eligible, pair_distances,
                         window_stability_rate)
from dci.threat import add_possession_xt, load_xt_matrix, window_threat_table  # noqa: E402
from dci.tracking import read_table  # noqa: E402
from dci.windows import build_match_windows, window_frames  # noqa: E402

RUN_ID = os.environ.get("DCI_RUN_ID", "all-20261028T201413Z")
BLOCK_DIR = ROOT / "local" / "databricks_runs" / RUN_ID / "block"
OUT_DIR = BLOCK_DIR / "formations"
REFERENCE_DIR = ROOT / "data" / "block_stability_calibration"
LINE_SIZES = (3, 4, 5)
MIN_FORMATION_SHARE = 0.80
MIN_CELL_MATCHES = 2
MIN_CELL_FRAMES = 500
DEFENDER_LABELS = {"LB", "LCB", "CB", "RCB", "RB", "LWB", "RWB"}
KEYS = ["match_id", "def_team"]
WINDOW_KEYS = ["match_id", "def_team", "period_id", "first_frame", "last_frame"]

_spec = importlib.util.spec_from_file_location(
    "block_reference", ROOT / "scripts" / "build_block_stability_reference.py")
_reference_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_reference_module)
robust_scale = _reference_module.robust_scale


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- windows

def line_for(prepared, n: int):
    """The prepared match with its line rebuilt as the n deepest outfielders."""
    line = defensive_line(prepared.normalized_tracking, prepared.defending_frames,
                          prepared.goalkeepers, n=n)
    line["match_id"] = prepared.match_dir.name
    line_velocity = line.merge(prepared.velocity[list(VELOCITY_COLUMNS)],
                               on=["match_id", "frame_id", "player_id"], how="left",
                               validate="one_to_one")
    return dataclasses.replace(prepared, line=line, line_velocity=line_velocity)


def formation_columns(windows: pd.DataFrame, phases: pd.DataFrame) -> pd.DataFrame:
    """Modal labelled back-line size per window and its share of the window's frames."""
    out = windows.reset_index(drop=True).copy()
    phases = phases.copy()
    first = phases.structure.astype("string").str[0]
    phases["back_n"] = pd.to_numeric(first.where(first.str.isdigit()), errors="coerce")
    wf = window_frames(out)
    parts = []
    for (match, period, def_team), group in wf.groupby(["match_id", "period_id", "def_team"],
                                                       sort=False):
        sub = phases[phases.period.eq(period)]
        sub = defending_intervals(sub, def_team)
        if sub.empty:
            continue
        iv = pd.IntervalIndex.from_arrays(sub.fs.to_numpy(), sub.fe.to_numpy(), closed="both")
        idx = iv.get_indexer(group.frame_id.to_numpy())
        hit = idx >= 0
        values = sub.back_n.to_numpy()[idx[hit]]
        ok = ~np.isnan(values)
        parts.append(pd.DataFrame({"_w": group._w.to_numpy()[hit][ok],
                                   "back_n": values[ok].astype(int)}))
    labels = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["_w", "back_n"])
    counts = labels.groupby(["_w", "back_n"]).size().rename("n").reset_index()
    counts = counts.sort_values(["_w", "n", "back_n"], ascending=[True, False, True])
    modal = counts.drop_duplicates("_w").set_index("_w")
    out["formation_back_n"] = modal.back_n.reindex(out.index)
    out["formation_share"] = (modal.n.reindex(out.index).fillna(0) / out.n_frames).astype(float)
    out["formation_labelled_share"] = (
        labels.groupby("_w").size().reindex(out.index).fillna(0) / out.n_frames).astype(float)
    return out


def formation_windows(match_dir: Path, prepared, n: int, phases: pd.DataFrame):
    """All candidate windows for line size n, with formation and screen columns."""
    dci_windows.CORE_LINE_SIZE = n           # persistent core of n (read at call time)
    prepared_n = line_for(prepared, n)
    windows = build_match_windows(match_dir, phase_aligned=True, prepared=prepared_n)
    windows = formation_columns(windows, phases)
    windows["in_group"] = (windows.formation_back_n.eq(n)
                           & windows.formation_share.ge(MIN_FORMATION_SHARE))
    return prepared_n, windows


# ------------------------------------------------------------------------ calibration

def calibration_frames(job) -> list[pd.DataFrame]:
    """Unique primary-block pair-frames from formation-labelled windows, per n."""
    match_id, root, league = job
    match_dir = Path(root) / str(match_id)
    prepared = prepare_match(match_dir)
    phases = phase_intervals(match_dir)
    out = []
    for n in LINE_SIZES:
        prepared_n, windows = formation_windows(match_dir, prepared, n, phases)
        windows = windows[windows.in_group & screen_mask(windows, SPATIAL_REFERENCE_SCREENS)]
        windows = windows.reset_index(drop=True)
        if windows.empty:
            continue
        pairs = mark_eligible(pair_distances(prepared_n.line), windows)
        pairs = label_block_phase(pairs, match_dir)
        pairs = pairs[pairs.eligible & pairs.phase.isin(PRIMARY_BLOCK_PHASES)]
        cols = ["match_id", "period_id", "frame_id", "def_team", "phase", "pair", "d"]
        out.append(pairs[cols].drop_duplicates(
            ["match_id", "period_id", "frame_id", "def_team", "pair"]).assign(n=n, league=league))
    return out


def build_references(frames: pd.DataFrame) -> pd.DataFrame:
    """League-level reference cells per n x phase x pair, flagged when too thin."""
    cells = (frames.groupby(["league", "n", "phase", "pair"])
             .agg(L=("d", "median"), sigma=("d", robust_scale),
                  n_frames=("d", "size"), n_matches=("match_id", "nunique"))
             .reset_index())
    cells["kept"] = cells.n_matches.ge(MIN_CELL_MATCHES) & cells.n_frames.ge(MIN_CELL_FRAMES)
    cells["reference_level"] = "league"
    cells["def_team"] = np.nan
    return cells


# ---------------------------------------------------------------------------- scoring

def score_group(match_dir, prepared_n, windows, reference):
    """Sync, stability and DCI on eligible windows; drop windows with no stability frame."""
    eligible = windows[windows.in_group & screen_mask(windows, COORDINATION_SCREENS)]
    eligible = eligible.reset_index(drop=True)
    empty = (pd.DataFrame(), pd.DataFrame(), 0)
    if eligible.empty or reference.empty:
        return (*empty[:2], len(eligible))
    sync = build_match_sync(line_vel=prepared_n.line_velocity)
    tension = build_match_tension(match_dir, prepared_n.line, eligible, resting=reference)
    rates = window_stability_rate(window_sync_rate(eligible, sync), tension)
    keep = rates.n_stab_eligible_unit.gt(0) & rates.n_sync_eligible_unit.gt(0)
    dropped = int((~keep).sum())
    if not keep.any():
        return (*empty[:2], dropped)
    rates = add_coordination_rate(rates[keep].reset_index(drop=True))
    team = team_match_dci_unique(eligible[keep.to_numpy()].reset_index(drop=True), sync, tension)
    return rates, team, dropped


def window_xt(rates, team, possessions, league):
    """Phase 9 window xT and unique-action team-match xT for one group in one match."""
    w = rates.assign(league=league)
    table, links = window_threat_table(w, possessions)
    rates = rates.merge(table[["match_id", "def_team", "window_id", "xt_net_conceded",
                               "n_xt_actions", "has_eligible_xt_action"]],
                        on=["match_id", "def_team", "window_id"], how="left", validate="one_to_one")
    if links.empty:
        team = team.assign(n_eligible_xt_actions=0, xt_net_total=0.0)
    else:
        actions = links.drop_duplicates(["match_id", "def_team", "_possession_row"]).copy()
        actions["_eligible"] = actions.xt_action_eligible.astype(bool)
        actions["_delta"] = actions.xt_delta.where(actions._eligible)
        summary = actions.groupby(KEYS, as_index=False).agg(
            n_eligible_xt_actions=("_eligible", "sum"), xt_net_total=("_delta", "sum"))
        summary["match_id"] = summary.match_id.astype(str)
        team = team.assign(match_id=team.match_id.astype(str)).merge(
            summary, on=KEYS, how="left", validate="one_to_one")
        team["n_eligible_xt_actions"] = team.n_eligible_xt_actions.fillna(0).astype(int)
        team["xt_net_total"] = team.xt_net_total.fillna(0.0)
    minutes = team.eligible_defensive_minutes.where(team.eligible_defensive_minutes > 0)
    team["net_xt_per_90"] = 90 * team.xt_net_total / minutes
    team["net_xt_per_100_eligible_actions"] = (
        100 * team.xt_net_total
        / team.n_eligible_xt_actions.where(team.n_eligible_xt_actions > 0))
    return rates, team


def score_match(job):
    """Every formation group for one held-out match, plus the production re-check."""
    match_id, root, league, references, production_reference, pitch = job
    match_dir = Path(root) / str(match_id)
    prepared = prepare_match(match_dir)
    phases = phase_intervals(match_dir)
    possessions = read_table(match_dir, "player_possessions")
    possessions["match_id"] = possessions["match_id"].astype(str)
    possessions = add_possession_xt(possessions, pitch[0], pitch[1], model=load_xt_matrix())
    positions = (read_table(match_dir, "tracking", ("player_id", "position"))
                 .assign(player_id=lambda d: d.player_id.astype(str))
                 .drop_duplicates("player_id").set_index("player_id").position)

    window_parts, team_parts, funnel_rows, label_rows = [], [], [], []
    check = pd.DataFrame()
    for n in LINE_SIZES:
        prepared_n, windows = formation_windows(match_dir, prepared, n, phases)

        alive = np.ones(len(windows), bool)
        row = {"match_id": str(match_id), "league": league, "n": n,
               "candidates": len(windows),
               "formation_labelled_ge80": int(windows.formation_labelled_share.ge(0.8).sum()),
               "in_group": int(windows.in_group.sum())}
        alive &= windows.in_group.to_numpy()
        for screen in COORDINATION_SCREENS:
            alive &= windows[screen.column].eq(screen.expected).to_numpy()
            row[f"after_{screen.name}"] = int(alive.sum())

        reference = references.get((league, n), pd.DataFrame())
        rates, team, dropped = score_group(match_dir, prepared_n, windows, reference)
        row["dropped_no_stability_reference"] = dropped
        row["scored"] = len(rates)
        funnel_rows.append(row)

        if n == 4:  # production references on all eligible N = 4 windows (re-check)
            dci_windows.CORE_LINE_SIZE = 4
            all4 = windows[screen_mask(windows, COORDINATION_SCREENS)].reset_index(drop=True)
            if len(all4):
                sync = build_match_sync(line_vel=prepared_n.line_velocity)
                tension = build_match_tension(match_dir, prepared_n.line, all4,
                                              resting=production_reference)
                r = add_coordination_rate(window_stability_rate(window_sync_rate(all4, sync),
                                                                tension))
                check = r[[*WINDOW_KEYS, "DCI_window"]].rename(
                    columns={"DCI_window": "DCI_window_rebuilt"})

        if rates.empty:
            continue
        cores = rates.persistent_core_player_ids.str.split("|").explode()
        label_rows.append(pd.Series(Counter(positions.reindex(cores).fillna("unlabelled")))
                          .rename("n_player_windows").rename_axis("position").reset_index()
                          .assign(n=n, league=league, match_id=str(match_id)))
        rates["core_defender_label_share"] = (
            cores.map(lambda p: positions.get(p) in DEFENDER_LABELS)
            .groupby(level=0).mean().to_numpy())
        rates, team = window_xt(rates, team, possessions, league)
        keep_cols = ["window_id", *WINDOW_KEYS, "segment_id", "window_in_segment", "phase",
                     "formation_back_n", "formation_share", "sync_rate_unit", "stab_rate_unit",
                     "n_sync_eligible_unit", "n_in_sync_unit", "n_stab_eligible_unit",
                     "n_stable_unit", "DCI_window", "DCI_window_smoothed",
                     "core_defender_label_share", "xt_net_conceded", "n_xt_actions",
                     "has_eligible_xt_action"]
        window_parts.append(rates[keep_cols].assign(n=n, league=league))
        team_parts.append(team.assign(n=n, league=league))

    cat = lambda parts: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return (cat(window_parts), cat(team_parts), pd.DataFrame(funnel_rows), cat(label_rows),
            check.assign(match_id=str(match_id)) if len(check) else check)


# ------------------------------------------------------------------------------- main

def run_pool(fn, jobs, workers, label):
    results, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, job): job[0] for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if i % 10 == 0 or i == len(jobs):
                print(f"{label}: {i}/{len(jobs)} matches, {time.time() - t0:.0f} s", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--matches", nargs="+", help="explicit held-out ids (test runs)")
    parser.add_argument("--calibration-limit", type=int, default=None,
                        help="use only the first k calibration matches per league (test runs)")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    t0 = time.time()

    root = Path(os.environ.get("DCI_DATA_ROOT", ROOT / "sporting-refresh"))
    calibration = json.loads((REFERENCE_DIR / "calibration_manifest.json").read_text())
    league_of, calibration_ids = {}, {}
    production_refs = {}
    for league, details in calibration["leagues"].items():
        path = REFERENCE_DIR / details["reference_file"]
        if sha256(path) != details["reference_sha256"]:
            raise ValueError(f"reference hash mismatch: {path}")
        production_refs[league] = pd.read_parquet(path)
        ids = sorted(map(str, details["calibration_match_ids"]))
        calibration_ids[league] = ids[:args.calibration_limit] if args.calibration_limit else ids
        for m in details["validation_match_ids"]:
            league_of[str(m)] = league
    has_events = lambda m: (root / m / "player_possessions.csv").exists()
    held_out = sorted(m for m in league_of if has_events(m))
    selected = sorted(map(str, args.matches)) if args.matches else held_out
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    # 1. League-only references from formation-labelled calibration windows.
    cal_jobs = [(m, str(root), lg) for lg, ids in calibration_ids.items() for m in ids]
    frames = pd.concat([f for parts in run_pool(calibration_frames, cal_jobs, args.workers,
                                                "calibration") for f in parts],
                       ignore_index=True)
    cells = build_references(frames)
    cells.to_parquet(out / "references.parquet", index=False)
    references = {(lg, n): g[g.kept] for (lg, n), g in cells.groupby(["league", "n"])}

    # 2. Score every formation group on the held-out matches.
    meta = pd.read_csv(root / "matches.csv", usecols=["match_id", "pitch_length", "pitch_width"])
    meta = meta.assign(match_id=meta.match_id.astype(str)).set_index("match_id")
    jobs = [(m, str(root), league_of[m], references, production_refs[league_of[m]],
             (float(meta.loc[m].pitch_length), float(meta.loc[m].pitch_width)))
            for m in selected]
    results = run_pool(score_match, jobs, args.workers, "held-out")
    windows = pd.concat([r[0] for r in results if len(r[0])], ignore_index=True)
    teams = pd.concat([r[1] for r in results if len(r[1])], ignore_index=True)
    funnel = pd.concat([r[2] for r in results], ignore_index=True)
    labels = pd.concat([r[3] for r in results if len(r[3])], ignore_index=True)
    rebuilt = pd.concat([r[4] for r in results if len(r[4])], ignore_index=True)
    for df in (windows, teams, rebuilt):
        df["match_id"] = df.match_id.astype(str)
        df["def_team"] = pd.to_numeric(df.def_team).astype(np.int64)
    windows.to_parquet(out / "windows.parquet", index=False)
    teams.to_parquet(out / "team_match.parquet", index=False)
    funnel.to_parquet(out / "funnel.parquet", index=False)
    labels.to_parquet(out / "labels.parquet", index=False)

    # 3. Re-check: N = 4, production references, all eligible windows == production run.
    production = pd.read_parquet(BLOCK_DIR / "coordination_rates.parquet",
                                 columns=[*WINDOW_KEYS, "DCI_window"])
    production["match_id"] = production.match_id.astype(str)
    production["def_team"] = pd.to_numeric(production.def_team).astype(np.int64)
    production = production[production.match_id.isin(selected)]
    joined = production.merge(rebuilt, on=WINDOW_KEYS, how="outer", indicator=True)
    both = joined["_merge"].eq("both")
    check = {
        "windows_production": int(len(production)), "windows_rebuilt": int(len(rebuilt)),
        "windows_unmatched": int((~both).sum()),
        "max_abs_diff_DCI_window": float((joined.DCI_window - joined.DCI_window_rebuilt)[both]
                                         .abs().max()) if both.any() else None,
    }
    check["passed"] = bool(check["windows_unmatched"] == 0
                           and check["max_abs_diff_DCI_window"] is not None
                           and check["max_abs_diff_DCI_window"] < 1e-9)

    manifest = {
        "status": "complete" if check["passed"] else "failed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_id": RUN_ID, "data_root": str(root),
        "selection": "explicit" if args.matches else "all_scorable_held_out",
        "held_out_matches": len(selected),
        "calibration_matches": {lg: len(ids) for lg, ids in calibration_ids.items()},
        "method": {
            "line": "n deepest outfielders, n from SkillCorner defensive_structure first digit",
            "line_sizes": list(LINE_SIZES), "min_formation_share": MIN_FORMATION_SHARE,
            "persistent_core": "core of n (dci.windows.CORE_LINE_SIZE overridden)",
            "references": "league x n x phase x pair only; median distance, 1.4826 x MAD",
            "min_cell_matches": MIN_CELL_MATCHES, "min_cell_frames": MIN_CELL_FRAMES,
            "sync_heading_deg": 30, "stability_tau": 1.0,
            "xt": "Phase 9 open-play net xT conceded during window; team-match unique actions",
        },
        "rows": {"windows": len(windows), "team_matches": len(teams),
                 "reference_cells": len(cells), "reference_cells_kept": int(cells.kept.sum())},
        "production_recheck": check,
        "script_sha256": sha256(Path(__file__)),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("status", "rows", "production_recheck",
                                                "runtime_seconds")}, indent=2))
    if not check["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
