"""Run the press-and-cover pipeline for one match and write its output tables.

Tables (parquet, one file per match under output_dir/<table>/<match_id>.parquet):
  press_windows       window timing, teams, and roles
  window_metrics      SR_window, SR_norm, presser_on_task_rate, StabRate_window + counts
  frame_metrics       per window frame: E_sync, I_unit, E_stab, S, n_exposed
  member_frames       per unit member and frame: target, C_target, OnTask, valid
  exposures           per exposed gap and frame: gap edges, width, attacker
  team_match_summary  per team: windows, press_without_cover, pooled SR / SR_norm / StabRate
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .detection import detect_presses
from .preprocess import preprocess_match
from .roles import assign_roles
from .stability import window_stability
from .sync import unit_frames, window_sync

TABLES = ("press_windows", "window_metrics", "frame_metrics", "member_frames",
          "exposures", "team_match_summary")

WINDOW_COLS = ["match_id", "period_id", "window_id", "start_frame", "end_frame", "n_frames",
               "n_press_frames", "defending_team_id", "attacking_team_id", "presser_ids",
               "presser_fallback", "coverer_ids", "coverer_types", "coverer_refs", "holder_ids",
               "n_pressers", "n_coverers", "press_without_cover"]


def team_match_summary(windows: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """Per team per match counts and frame-weighted pooled rates.

    Pooled SR and StabRate sum numerators and denominators across windows.
    SR_norm has no frame numerator, so its pooled value is the mean of window
    SR_norm weighted by eligible sync frames.
    """
    d = windows[["match_id", "window_id", "defending_team_id", "press_without_cover"]].merge(
        metrics, on="window_id")
    d["sr_norm_w"] = d.SR_norm.fillna(0) * d.n_eligible_sync_frames
    g = d.groupby(["match_id", "defending_team_id"])
    out = g.agg(n_windows=("window_id", "size"),
                n_press_without_cover=("press_without_cover", "sum"),
                n_sync_frames=("n_sync_frames", "sum"),
                n_eligible_sync_frames=("n_eligible_sync_frames", "sum"),
                sr_norm_w=("sr_norm_w", "sum"),
                n_stable_frames=("n_stable_frames", "sum"),
                n_eligible_stab_frames=("n_eligible_stab_frames", "sum")).reset_index()
    out["press_without_cover_share"] = out.n_press_without_cover / out.n_windows
    with np.errstate(invalid="ignore", divide="ignore"):
        out["SR_pooled"] = out.n_sync_frames / out.n_eligible_sync_frames
        out["SR_norm_pooled"] = out.sr_norm_w / out.n_eligible_sync_frames
        out["StabRate_pooled"] = out.n_stable_frames / out.n_eligible_stab_frames
    return out.drop(columns="sr_norm_w")


def run_match(match_id, cfg, root=None) -> dict:
    """All output tables for one match (empty tables when it has no press windows)."""
    pm = preprocess_match(match_id, cfg, root)
    pf, windows = detect_presses(pm, cfg)
    if windows.empty:
        return {t: pd.DataFrame() for t in TABLES}
    roles, _ = assign_roles(pm, pf, windows, cfg)
    members, sync = window_sync(pm, roles, cfg)
    stab_frames, exposures, stab = window_stability(pm, roles, cfg)

    metrics = sync.merge(stab, on="window_id")
    frames = stab_frames.merge(unit_frames(members), on=["window_id", "frame_id"], how="left")
    frames["E_sync"] = frames.E_sync.astype("boolean").fillna(False)
    frames["I_unit"] = frames.I_unit.astype("boolean")
    no_cover = frames.window_id.isin(set(roles.loc[roles.n_coverers == 0, "window_id"]))
    frames.loc[no_cover, "E_sync"] = False
    frames.loc[no_cover, "I_unit"] = pd.NA
    return {
        "press_windows": roles[WINDOW_COLS],
        "window_metrics": metrics,
        "frame_metrics": frames,
        "member_frames": members,
        "exposures": exposures,
        "team_match_summary": team_match_summary(roles, metrics),
    }


def write_match(tables: dict, match_id, output_dir) -> None:
    """Write each non-empty table to output_dir/<table>/<match_id>.parquet."""
    for name, df in tables.items():
        if df is None or df.empty:
            continue
        d = Path(output_dir) / name
        d.mkdir(parents=True, exist_ok=True)
        df.assign(match_id=str(match_id)).to_parquet(d / f"{match_id}.parquet", index=False)


def read_table(name: str, output_dir) -> pd.DataFrame:
    """Concatenate one output table across all written matches."""
    files = sorted((Path(output_dir) / name).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()
