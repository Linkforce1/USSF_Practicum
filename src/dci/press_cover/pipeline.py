"""Run the press-and-cover pipeline for one match and write its output tables.

Tables (parquet, one file per match under output_dir/<table>/<match_id>.parquet):
  press_windows       window timing, teams, and roles
  window_metrics      SR_window, StabRate_window, DCI_window, component counts, eligibility
  frame_metrics       per window frame: E_sync, I_unit, E_stab, S, n_exposed, E_scored
  member_frames       per unit member and frame: target, target-error rate, OnTask, valid
  exposures           per exposed gap and frame: gap edges, width, attacker, scored
  team_match_summary  per team: cover recognition, pooled SR / SR_norm / StabRate / DCI

Sync and stability are scored over the same eligible windows (as in the
holding-shape pipeline, dci.coordination_eligibility), so they can be combined:
a window is eligible when it has at least one coverer and at least one
scoreable frame for both sync and stability.  Ineligible windows keep their
frame-level tables for debugging but have NA rates and are left out of pooling.

Within a window both rates use the same frames: E_scored = E_sync and E_stab,
matching the holding-shape outcome where both rates always score identical
frames.  Sync defines the window set; stability is counted only on E_scored.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .detection import detect_presses
from .preprocess import preprocess_match
from .roles import assign_roles
from .stability import window_stability
from .sync import sr_norm, unit_frames, window_sync

TABLES = ("press_windows", "window_metrics", "frame_metrics", "member_frames",
          "exposures", "team_match_summary")

WINDOW_COLS = ["match_id", "period_id", "window_id", "start_frame", "end_frame", "n_frames",
               "n_press_frames", "defending_team_id", "attacking_team_id", "presser_ids",
               "presser_fallback", "coverer_ids", "coverer_types", "coverer_refs", "holder_ids",
               "n_pressers", "n_coverers", "n_active_press_frames", "press_without_cover"]


ELIGIBILITY_SCREENS = (
    ("no coverer", lambda m: m.n_coverers > 0),
    ("no scoreable sync frame", lambda m: m.n_eligible_sync_frames > 0),
    ("no scoreable stability frame", lambda m: m.n_eligible_stab_frames > 0),
)
RATE_COLS = ("SR_window", "SR_norm", "StabRate_window", "DCI_window")


def apply_eligibility(metrics: pd.DataFrame) -> pd.DataFrame:
    """Flag the shared sync/stability window set and blank rates outside it."""
    m = metrics.copy()
    failed = pd.DataFrame({name: ~rule(m) for name, rule in ELIGIBILITY_SCREENS}, index=m.index)
    m["eligible"] = ~failed.any(axis=1)
    m["ineligible_reason"] = failed.apply(lambda r: ", ".join(r.index[r.to_numpy()]), axis=1)
    m.loc[~m.eligible, list(RATE_COLS)] = np.nan
    check_components(m)
    return m


def check_components(metrics: pd.DataFrame) -> None:
    """Raise unless every eligible window has valid component and joint rates."""
    e = metrics.loc[metrics.eligible, ["SR_window", "StabRate_window", "DCI_window"]]
    if e.isna().any(axis=None):
        raise ValueError("an eligible window lacks a component or DCI rate")
    el = metrics[metrics.eligible]
    if not el.n_eligible_sync_frames.eq(el.n_eligible_stab_frames).all():
        raise ValueError("sync and stability must score the same frames in eligible windows")
    if not e.apply(lambda s: s.between(0.0, 1.0)).all(axis=None):
        raise ValueError("component and DCI rates must lie in [0, 1]")
    eligible = metrics.loc[metrics.eligible]
    if not (eligible.n_joint_frames <= eligible.n_sync_frames).all():
        raise ValueError("joint frames cannot exceed sync frames")
    if not (eligible.n_joint_frames <= eligible.n_stable_frames).all():
        raise ValueError("joint frames cannot exceed stable frames")


def team_match_summary(windows: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """Per team per match counts and frame-weighted pooled rates.

    Cover recognition and press_without_cover are complementary shares of all
    press windows.  Pooled SR, SR_norm, StabRate and DCI use eligible windows
    only.  The frame rates sum their numerators and shared denominator;
    SR_norm has no frame numerator, so it is the mean of window SR_norm
    weighted by eligible sync frames.
    """
    d = windows[["match_id", "window_id", "defending_team_id", "press_without_cover"]].merge(
        metrics, on="window_id")
    d["cover_recognized"] = ~d.press_without_cover.astype(bool)
    e = d.eligible
    for c in ("n_sync_frames", "n_eligible_sync_frames", "n_stable_frames",
              "n_eligible_stab_frames", "n_joint_frames"):
        d[c] = d[c].where(e, 0)
    d["n_scored_frames"] = d.n_eligible_sync_frames
    d["sr_norm_w"] = d.SR_norm.fillna(0) * d.n_eligible_sync_frames
    g = d.groupby(["match_id", "defending_team_id"])
    out = g.agg(n_windows=("window_id", "size"),
                n_press_without_cover=("press_without_cover", "sum"),
                n_cover_recognized_windows=("cover_recognized", "sum"),
                n_eligible_windows=("eligible", "sum"),
                n_sync_frames=("n_sync_frames", "sum"),
                n_eligible_sync_frames=("n_eligible_sync_frames", "sum"),
                sr_norm_w=("sr_norm_w", "sum"),
                n_stable_frames=("n_stable_frames", "sum"),
                n_eligible_stab_frames=("n_eligible_stab_frames", "sum"),
                n_joint_frames=("n_joint_frames", "sum"),
                n_scored_frames=("n_scored_frames", "sum")).reset_index()
    out["press_without_cover_share"] = out.n_press_without_cover / out.n_windows
    out["cover_recognition_rate"] = out.n_cover_recognized_windows / out.n_windows
    with np.errstate(invalid="ignore", divide="ignore"):
        out["SR_pooled"] = out.n_sync_frames / out.n_eligible_sync_frames
        out["SR_norm_pooled"] = out.sr_norm_w / out.n_eligible_sync_frames
        out["StabRate_pooled"] = out.n_stable_frames / out.n_eligible_stab_frames
        out["DCI_pooled"] = out.n_joint_frames / out.n_scored_frames
    return out.drop(columns="sr_norm_w")


def shared_frame_rates(frames: pd.DataFrame, sync: pd.DataFrame) -> pd.DataFrame:
    """SR, StabRate and joint DCI per window on shared frames (E_scored)."""
    f = frames.assign(_insync=frames.E_scored & frames.I_unit.fillna(False).astype(bool),
                      _stable=frames.E_scored & frames.S.eq(1.0))
    f["_joint"] = f._insync & f._stable
    c = (f.groupby("window_id")
          .agg(n_scored=("E_scored", "sum"), n_sync_frames=("_insync", "sum"),
               n_stable_frames=("_stable", "sum"), n_joint_frames=("_joint", "sum"))
          .reset_index())
    c = c.astype({"n_scored": int, "n_sync_frames": int, "n_stable_frames": int,
                  "n_joint_frames": int})
    c["n_eligible_sync_frames"] = c.n_scored.where(
        c.window_id.map(sync.set_index("window_id").n_coverers) > 0, 0)
    c["n_eligible_stab_frames"] = c.n_scored
    c["n_scored_frames"] = c.n_scored
    with np.errstate(invalid="ignore", divide="ignore"):
        c["SR_window"] = c.n_sync_frames / c.n_eligible_sync_frames.where(c.n_eligible_sync_frames > 0)
        c["StabRate_window"] = c.n_stable_frames / c.n_scored.where(c.n_scored > 0)
        c["DCI_window"] = c.n_joint_frames / c.n_scored.where(c.n_scored > 0)
    out = sync.drop(columns=["n_eligible_sync_frames", "n_sync_frames", "SR_window", "SR_norm"])
    out = out.merge(c.drop(columns="n_scored"), on="window_id", how="left")
    out["SR_norm"] = [sr_norm(sr, n) for sr, n in zip(out.SR_window, out.n_unit)]
    return out


def run_match(match_id, cfg, root=None) -> dict:
    """All output tables for one match (empty tables when it has no press windows)."""
    pm = preprocess_match(match_id, cfg, root)
    pf, windows = detect_presses(pm, cfg)
    if windows.empty:
        return {t: pd.DataFrame() for t in TABLES}
    roles, role_frames = assign_roles(pm, pf, windows, cfg)
    members, sync = window_sync(pm, roles, cfg, role_frames)
    stab_frames, exposures, _ = window_stability(pm, roles, cfg, role_frames)

    frames = stab_frames.merge(unit_frames(members), on=["window_id", "frame_id"], how="left")
    frames["E_sync"] = frames.E_sync.astype("boolean").fillna(False).astype(bool)
    frames["I_unit"] = frames.I_unit.astype("boolean")
    no_cover = frames.window_id.isin(set(roles.loc[roles.n_coverers == 0, "window_id"]))
    frames.loc[no_cover, "E_sync"] = False
    frames.loc[no_cover, "I_unit"] = pd.NA
    frames["E_scored"] = frames.E_stab.astype(bool) & frames.E_sync
    if len(exposures):
        scored = frames.set_index(["window_id", "frame_id"]).E_scored
        exposures["scored"] = scored.reindex(
            pd.MultiIndex.from_frame(exposures[["window_id", "frame_id"]])).to_numpy()

    metrics = apply_eligibility(shared_frame_rates(frames, sync))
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
