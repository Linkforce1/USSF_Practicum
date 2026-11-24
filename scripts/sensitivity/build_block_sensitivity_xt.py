"""How block DCI vs xT associations change with the two sensitivity thresholds.

Midterm question: varying the sync heading tolerance changes block DCI, but does it
also change the results against the outcome metric?  This script re-runs the Phase 9
xT associations (notebooks/analysis/block_dci_vs_threat_analysis.ipynb) for every cell
of the sensitivity grid built by build_block_sensitivity.py.

Outcome (xT only, unchanged from Phase 9):
  * window level: net open-play xT conceded during the 5 s window (opponent successful
    passes and shots whose frame_end falls in the window), Spearman with window DCI
    within each block phase, match-cluster bootstrap (2,000 resamples);
  * team-match level: unique linked actions per defending team-match, net xT per 100
    eligible actions and per 90 eligible block minutes, Spearman with team-match DCI,
    team-cluster bootstrap (2,000 resamples).

The windows, actions and exposure minutes are identical in every grid cell, so the
outcomes are computed once and only DCI changes.  One-parameter-at-a-time cells get
bootstrap intervals; the full grid gets point estimates.  The baseline cell (30 degrees,
tau 1.0) must reproduce the Phase 9 estimates; the manifest records the check.

Inputs: production run (block/), its window_threat.parquet (built here if missing via
scripts/build_window_threat.py), block/sensitivity/ counts, sporting/ event files.
Outputs: block/sensitivity/xt/*.csv, team_match_xt.parquet, manifest.json.

    DCI_DATA_ROOT=$PWD/sporting python scripts/sensitivity/build_block_sensitivity_xt.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dci.threat import actions_in_dci_windows, add_possession_xt, load_xt_matrix  # noqa: E402
from dci.threat_analysis import correlation_table  # noqa: E402

RUN_ID = os.environ.get("DCI_RUN_ID", "all-20261028T201413Z")
BLOCK_DIR = ROOT / "local" / "databricks_runs" / RUN_ID / "block"
SENS_DIR = BLOCK_DIR / "sensitivity"
OUT_DIR = SENS_DIR / "xt"
THREAT_PATH = BLOCK_DIR / "window_threat.parquet"
N_BOOT = 2000
WINDOW_SEED = 49          # Phase 9: correlation_table(..., seed=49) per phase
TEAM_SEED = 109           # Phase 9: team-match correlation_table(..., seed=109)
WINDOW_OUTCOME = "xt_net_conceded"
TEAM_OUTCOMES = ["net_xt_per_100_eligible_actions", "net_xt_per_90"]
PHASES = ["high_block", "medium_block", "low_block"]
KEYS = ["match_id", "def_team"]
WINDOW_KEYS = ["match_id", "def_team", "period_id", "first_frame", "last_frame"]

# Phase 9 estimates read from its saved figures (direction-aligned sign flipped back,
# i.e. raw Spearman rho of DCI with xT conceded), rounded to three decimals.
PHASE9_RAW_RHO = {
    ("window", "high_block"): 0.107, ("window", "medium_block"): 0.049,
    ("window", "low_block"): 0.099,
    ("team", "net_xt_per_100_eligible_actions"): 0.011, ("team", "net_xt_per_90"): 0.020,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_window_threat(data_root: Path) -> None:
    """Build the Phase 9 window outcome table with the existing builder if absent."""
    if THREAT_PATH.exists():
        return
    spec = importlib.util.spec_from_file_location(
        "build_window_threat", ROOT / "scripts" / "build_window_threat.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build(RUN_ID, data_root)


def team_match_xt(data_root: Path, windows: pd.DataFrame, team: pd.DataFrame) -> pd.DataFrame:
    """Phase 9 team-match net xT: unique opponent actions linked to any eligible window."""
    matches = pd.read_csv(data_root / "matches.csv",
                          usecols=["match_id", "pitch_length", "pitch_width"])
    meta = matches.assign(match_id=matches.match_id.astype(str)).set_index("match_id")
    matrix = load_xt_matrix()
    parts = []
    for match_id, match_windows in windows.groupby("match_id", sort=False):
        possessions = pd.read_csv(data_root / str(match_id) / "player_possessions.csv",
                                  low_memory=False)
        possessions["match_id"] = possessions["match_id"].astype(str)
        enriched = add_possession_xt(possessions, float(meta.loc[match_id].pitch_length),
                                     float(meta.loc[match_id].pitch_width), model=matrix)
        links = actions_in_dci_windows(match_windows, enriched)
        actions = links.drop_duplicates(["match_id", "def_team", "_possession_row"]).copy()
        actions["_eligible_xt"] = actions.xt_action_eligible.astype(bool)
        actions["_xt_delta"] = actions.xt_delta.where(actions._eligible_xt)
        parts.append(actions.groupby(KEYS, as_index=False).agg(
            n_eligible_xt_actions=("_eligible_xt", "sum"),
            xt_net_total=("_xt_delta", "sum")))
    summary = pd.concat(parts, ignore_index=True)
    summary["match_id"] = summary.match_id.astype(str)
    summary["def_team"] = pd.to_numeric(summary.def_team).astype(np.int64)
    out = team[[*KEYS, "league", "eligible_defensive_minutes"]].merge(
        summary, on=KEYS, how="left", validate="one_to_one")
    out["n_eligible_xt_actions"] = out.n_eligible_xt_actions.fillna(0).astype(int)
    out["xt_net_total"] = out.xt_net_total.fillna(0.0)
    actions_denom = out.n_eligible_xt_actions.where(out.n_eligible_xt_actions > 0)
    minutes = out.eligible_defensive_minutes.where(out.eligible_defensive_minutes > 0)
    out["net_xt_per_100_eligible_actions"] = 100 * out.xt_net_total / actions_denom
    out["net_xt_per_90"] = 90 * out.xt_net_total / minutes
    return out


def dci(df: pd.DataFrame, angle: int, tau: float) -> pd.Series:
    sr = df[f"in_sync_a{angle}"] / df.n_sync_eligible.where(df.n_sync_eligible > 0)
    st = df[f"stable_t{tau:g}"] / df.n_stab_eligible.where(df.n_stab_eligible > 0)
    return np.sqrt(sr * st)


def main() -> None:
    t0 = time.time()
    data_root = Path(os.environ.get("DCI_DATA_ROOT", ROOT / "sporting-refresh"))
    sens = json.loads((SENS_DIR / "manifest.json").read_text())
    if sens["status"] != "complete" or not sens["baseline_check"]["passed"]:
        raise ValueError("sensitivity counts are not complete and verified")
    angles = sens["grid"]["heading_tolerance_deg"]
    taus = sens["grid"]["stability_tau"]
    a0 = sens["grid"]["baseline"]["heading_tolerance_deg"]
    t_0 = sens["grid"]["baseline"]["stability_tau"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ensure_window_threat(data_root)
    threat = pd.read_parquet(THREAT_PATH)
    counts = pd.read_parquet(SENS_DIR / "window_counts.parquet")
    team_counts = pd.read_parquet(SENS_DIR / "team_match_counts.parquet")
    for df in (threat, counts, team_counts):
        df["match_id"] = df.match_id.astype(str)
        df["def_team"] = pd.to_numeric(df.def_team).astype(np.int64)

    windows = counts.merge(threat[[*WINDOW_KEYS, WINDOW_OUTCOME, "DCI_window"]],
                           on=WINDOW_KEYS, how="inner", validate="one_to_one")
    if len(windows) != len(counts) or len(windows) != len(threat):
        raise ValueError("sensitivity windows and threat windows do not align")
    baseline_gap = float((dci(windows, a0, t_0) - windows.DCI_window).abs().max())

    production_team = pd.read_parquet(BLOCK_DIR / "coordination_rates_team_match.parquet")
    production_team["match_id"] = production_team.match_id.astype(str)
    production_team["def_team"] = pd.to_numeric(production_team.def_team).astype(np.int64)
    production_windows = pd.read_parquet(BLOCK_DIR / "coordination_rates.parquet",
                                         columns=["window_id", *WINDOW_KEYS])
    production_windows["match_id"] = production_windows.match_id.astype(str)
    production_windows["def_team"] = pd.to_numeric(production_windows.def_team).astype(np.int64)
    production_windows = production_windows.assign(DCI_window=0.0, DCI_window_smoothed=0.0)
    team = team_match_xt(data_root, production_windows, production_team)
    team = team.merge(team_counts.drop(columns="league"), on=KEYS, how="inner",
                      validate="one_to_one")
    if len(team) != len(production_team):
        raise ValueError("team-match tables do not align")
    team.to_parquet(OUT_DIR / "team_match_xt.parquet", index=False)

    # One parameter at a time, with bootstrap intervals (Phase 9 settings).
    oat = [(a, t_0, "heading") for a in angles] + [(a0, t, "tau") for t in taus if t != t_0]
    window_rows, team_rows = [], []
    for angle, tau, lever in oat:
        cell = windows.assign(DCI=dci(windows, angle, tau))
        for phase in PHASES:
            table = correlation_table(cell[cell.phase.eq(phase)], [WINDOW_OUTCOME], dci="DCI",
                                      n_boot=N_BOOT, seed=WINDOW_SEED)
            row = table[table.group.eq("Combined")].iloc[0].to_dict()
            window_rows.append({"lever": lever, "heading_deg": angle, "tau": tau,
                                "phase": phase, **row})
        tcell = team.assign(DCI=dci(team, angle, tau))
        table = correlation_table(tcell, TEAM_OUTCOMES, dci="DCI", cluster="def_team",
                                  group="league", n_boot=N_BOOT, seed=TEAM_SEED,
                                  skip_invalid=True)
        for row in table[table.group.eq("Combined")].to_dict("records"):
            team_rows.append({"lever": lever, "heading_deg": angle, "tau": tau, **row})
    oat_window = pd.DataFrame(window_rows)
    oat_team = pd.DataFrame(team_rows).rename(columns={"n_windows": "n_team_matches",
                                                       "n_matches": "n_teams"})
    oat_window.to_csv(OUT_DIR / "oat_window_correlations.csv", index=False)
    oat_team.to_csv(OUT_DIR / "oat_team_match_correlations.csv", index=False)

    # Full grid, point estimates only.
    grid_rows = []
    for angle in angles:
        for tau in taus:
            w = dci(windows, angle, tau)
            row = {"heading_deg": angle, "tau": tau}
            for phase in PHASES:
                part = windows.phase.eq(phase)
                row[f"window_rho_{phase}"] = spearmanr(w[part], windows.loc[part, WINDOW_OUTCOME]).statistic
            t = dci(team, angle, tau)
            for outcome in TEAM_OUTCOMES:
                ok = team[outcome].notna()
                row[f"team_rho_{outcome}"] = spearmanr(t[ok], team.loc[ok, outcome]).statistic
            grid_rows.append(row)
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(OUT_DIR / "grid_correlations.csv", index=False)

    base_w = oat_window[(oat_window.heading_deg == a0) & (oat_window.tau == t_0)].set_index("phase")
    base_t = oat_team[(oat_team.heading_deg == a0) & (oat_team.tau == t_0)].set_index("outcome")
    observed = {("window", p): round(float(base_w.loc[p, "spearman_rho"]), 3) for p in PHASES}
    observed |= {("team", o): round(float(base_t.loc[o, "spearman_rho"]), 3) for o in TEAM_OUTCOMES}
    check = {
        "baseline_window_dci_max_abs_diff": baseline_gap,
        "rho_vs_phase9": {f"{k[0]}:{k[1]}": {"phase9": PHASE9_RAW_RHO[k], "rebuilt": observed[k]}
                          for k in PHASE9_RAW_RHO},
    }
    check["passed"] = bool(baseline_gap < 1e-9 and all(
        abs(observed[k] - PHASE9_RAW_RHO[k]) <= 0.0015 for k in PHASE9_RAW_RHO))

    manifest = {
        "status": "complete" if check["passed"] else "failed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_id": RUN_ID,
        "data_root": str(data_root),
        "inputs": {
            "window_threat_sha256": sha256(THREAT_PATH),
            "sensitivity_window_counts_sha256": sha256(SENS_DIR / "window_counts.parquet"),
            "sensitivity_team_match_counts_sha256": sha256(SENS_DIR / "team_match_counts.parquet"),
        },
        "outcomes": {"window": WINDOW_OUTCOME, "team_match": TEAM_OUTCOMES},
        "bootstrap": {"n_boot": N_BOOT, "window_cluster": "match_id", "window_seed": WINDOW_SEED,
                      "team_cluster": "def_team", "team_seed": TEAM_SEED},
        "grid": sens["grid"],
        "rows": {"windows": len(windows), "team_matches": len(team)},
        "baseline_check": check,
        "script_sha256": sha256(Path(__file__)),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("status", "rows", "baseline_check",
                                                "runtime_seconds")}, indent=2))
    if not check["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
