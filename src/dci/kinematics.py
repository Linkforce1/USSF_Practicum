"""Phase 2 -- frame-level kinematics.

Turns positions into velocity.

Synchronization Rate compares how two defenders are MOVING, so the direction of
these vectors is the signal. Two things will silently corrupt them:

  1. `frame_id` is not contiguous. Velocity must therefore be
     computed within contiguous runs and left undefined at their edges.

  2. Velocity is computed on the RAW `x`, `y`. Rotate the finished velocity VECTOR instead, with
     rotate_velocity(), and only where a consumer needs the defending team's
     frame of reference.

A player who leaves the pitch has null coordinates and is dropped by
load_tracking, so their own series gains a gap too -- runs are per player, not
per match.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

FPS = 10                     # confirmed: timestamp step 0.1 s
DT = 1.0 / FPS

MAX_PLAUSIBLE_SPEED = 12.0

SMOOTH_WINDOW = 5            # frames; 5 = 0.5 s
POLYORDER = 2                # must be < SMOOTH_WINDOW, or savgol raises
RUN_KEYS = ("match_id", "player_id", "period_id")


def frame_runs(tr: pd.DataFrame) -> pd.DataFrame:
    """Label each row with the contiguous frame run it belongs to.

    A run is a maximal stretch where `frame_id` increases by exactly 1 for one
    player within one period of one match. Everything else in this module works
    inside a run and never across a run boundary.

    """
    keys = ["match_id", "player_id", "period_id"]
    d = tr.sort_values(keys + ["frame_id"])
    brk = d.frame_id.diff() != 1
    for c in keys:
        brk |= d[c] != d[c].shift()
    d["run_id"] = brk.cumsum()
    d["run_frames"] = d.groupby("run_id").frame_id.transform('size')

    return d
    

def player_velocity(tr: pd.DataFrame, fps: int = FPS,
                    smooth_window: int = SMOOTH_WINDOW,
                    polyorder: int = POLYORDER) -> pd.DataFrame:
    """Per-frame velocity for every player, computed inside contiguous runs.

    Savitzky-Golay with deriv=1: it smooths and differentiates in one symmetric
    pass, so the velocity is not shifted in time.
    
    Runs shorter than the window get NaN, never 0 -- a zero reads downstream as a
    stationary player, which is a different claim from "we don't know".
    """
    d = frame_runs(tr)
    parts = []
    for _, g in d.groupby("run_id", sort=False):
        g = g.sort_values("frame_id").copy()
        if len(g) < smooth_window:
            g["vx"] = np.nan
            g["vy"] = np.nan
        else:
            dt = 1.0 / fps
            vx = savgol_filter(g.x.to_numpy(float), smooth_window, polyorder,
                               deriv=1, delta=dt)
            vy = savgol_filter(g.y.to_numpy(float), smooth_window, polyorder,
                               deriv=1, delta=dt)
            g["vx"], g["vy"] = vx, vy
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out["speed"] = np.hypot(out.vx, out.vy)
    return out


def rotate_velocity(vel: pd.DataFrame, rot: pd.DataFrame) -> pd.DataFrame:
    """Express velocity in the defending team's frame of reference.
    """
    out = vel.merge(rot[["frame_id", "attack_sign"]], on="frame_id", how="left")
    out["vxn"] = out.vx * out.attack_sign
    out["vyn"] = out.vy * out.attack_sign
    return out
    

def frame_flags(tr: pd.DataFrame) -> pd.DataFrame:
    """One row per frame with the frame-level eligibility flags Phase 3 screens on.
    """
    d = frame_runs(tr)
    return (d.groupby(["match_id", "frame_id"], as_index=False)
             .agg(period_id=("period_id", "first"),
                  n_tracked=("player_id", "nunique"),
                  possession_known=("ball_owning_team_id",
                                    lambda s: bool(s.notna().all())),
                  in_run=("run_frames", lambda s: bool((s > 1).any()))))


def speed_qc(vel: pd.DataFrame, max_speed: float = MAX_PLAUSIBLE_SPEED) -> pd.DataFrame:
    """Diagnostics for the Phase 2 audit notebook. 
    """
    rows = []
    for match, g in vel.groupby("match_id"):
        s_ = g.speed
        rows.append({
            "match_id": match,
            "frames": len(g),
            "median_speed": s_.median(),
            "p99_speed": s_.quantile(0.99),
            "max_speed": s_.max(),
            "share_above": float((s_ > max_speed).mean()),
            "share_nan": float(s_.isna().mean()),
            "runs": g.run_id.nunique() if "run_id" in g.columns else np.nan,
            "median_run_frames": (g.run_frames.median()
                                  if "run_frames" in g.columns else np.nan),
        })
    return pd.DataFrame(rows).sort_values("match_id").reset_index(drop=True)
