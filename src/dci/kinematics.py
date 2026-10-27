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
SMOOTH_WINDOW = 5
POLYORDER = 2

MAX_PLAUSIBLE_SPEED = 12.0
GLITCH_MIN_PLAYERS = 3        # simultaneous raw jumpers that make a whole-frame glitch
RUN_KEYS = ("match_id", "player_id", "period_id")


def frame_runs(tr: pd.DataFrame) -> pd.DataFrame:
    """Label contiguous player-frame runs within each match and period."""
    keys = list(RUN_KEYS)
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
    if fps <= 0:
        raise ValueError("fps must be positive")
    if smooth_window < 3 or smooth_window % 2 == 0:
        raise ValueError("smooth_window must be an odd integer >= 3")
    if polyorder < 0 or polyorder >= smooth_window:
        raise ValueError("polyorder must be non-negative and less than smooth_window")
    d = frame_runs(tr)
    if d.empty:
        return d.assign(vx=pd.Series(dtype=float), vy=pd.Series(dtype=float),
                        speed=pd.Series(dtype=float))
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


def velocity_quality(vel: pd.DataFrame, max_speed: float = MAX_PLAUSIBLE_SPEED,
                     smooth_window: int = SMOOTH_WINDOW, fps: int = FPS,
                     glitch_min: int = GLITCH_MIN_PLAYERS) -> pd.DataFrame:
    """Flag raw jumps, whole-frame glitches, and implausible filtered speeds."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    if smooth_window < 3 or smooth_window % 2 == 0:
        raise ValueError("smooth_window must be an odd integer >= 3")
    half = smooth_window // 2
    offsets = range(-half, half)            # a jump at f flags f-half .. f+half-1
    v = vel.sort_values(["run_id", "frame_id"]).copy()
    same = v.run_id.eq(v.run_id.shift())
    v["raw_step_speed"] = np.hypot(v.x.diff(), v.y.diff()).where(same) * fps
    v["raw_jump"] = (v.raw_step_speed > max_speed).to_numpy(bool)

    g = v.groupby("run_id", sort=False).raw_jump
    near = np.zeros(len(v), bool)
    for d in offsets:
        near |= g.shift(d, fill_value=False).to_numpy(bool)
    v["near_individual_jump"] = near

    keys = [c for c in ("match_id", "period_id", "frame_id") if c in v.columns]
    per = v[v.raw_jump].groupby(keys).player_id.nunique()
    glitch = per[per >= glitch_min].reset_index()[keys]
    frame_key = pd.MultiIndex.from_frame(v[keys])
    v["frame_glitch"] = frame_key.isin(pd.MultiIndex.from_frame(glitch))
    spread = pd.concat([glitch.assign(frame_id=glitch.frame_id + d) for d in offsets],
                       ignore_index=True)
    v["near_frame_glitch"] = frame_key.isin(pd.MultiIndex.from_frame(spread))

    v["implausible_filtered_speed"] = (v.speed > max_speed).to_numpy(bool)
    v["velocity_anomaly"] = (v.near_individual_jump | v.near_frame_glitch
                             | v.implausible_filtered_speed)
    v["velocity_valid"] = v.speed.notna() & ~v.velocity_anomaly
    return v


def rotate_velocity(vel: pd.DataFrame, rot: pd.DataFrame) -> pd.DataFrame:
    """Rotate velocity into the defending team's frame of reference."""
    if "match_id" in vel.columns and "match_id" in rot.columns:
        keys = ["match_id", "frame_id"]
    elif "match_id" in vel.columns and vel.match_id.nunique() > 1:
        raise ValueError("rot needs a match_id column when vel spans "
                         "more than one match")
    else:
        keys = ["frame_id"]
    out = vel.merge(rot[keys + ["attack_sign"]], on=keys, how="left",
                    validate="many_to_one")
    out["vxn"] = out.vx * out.attack_sign
    out["vyn"] = out.vy * out.attack_sign
    return out


def frame_flags(tr: pd.DataFrame) -> pd.DataFrame:
    """Summarize tracking, possession, and velocity availability by frame."""
    d = frame_runs(tr)
    return (d.groupby(["match_id", "frame_id"], as_index=False)
             .agg(period_id=("period_id", "first"),
                  n_tracked=("player_id", "nunique"),
                  possession_known=("ball_owning_team_id",
                                    lambda s: bool(s.notna().all())),
                  n_with_velocity=("run_frames",
                                   lambda s: int((s >= SMOOTH_WINDOW).sum()))))


def speed_qc(vel: pd.DataFrame, max_speed: float = MAX_PLAUSIBLE_SPEED) -> pd.DataFrame:
    """Summarize speed distribution, missingness, and run lengths by match."""
    rows = []
    for match, g in vel.groupby("match_id"):
        s_ = g.speed
        valid = int(s_.notna().sum())
        rows.append({
            "match_id": match,
            "frames": g.frame_id.nunique(),
            "player_rows": len(g),
            "median_speed": s_.median(),
            "p99_speed": s_.quantile(0.99),
            "max_speed": s_.max(),
            "share_above": (float((s_ > max_speed).sum() / valid)
                            if valid else np.nan),
            "share_nan": float(s_.isna().mean()),
            "runs": g.run_id.nunique() if "run_id" in g.columns else np.nan,
            "median_run_frames": (g.drop_duplicates("run_id").run_frames.median()
                                  if "run_frames" in g.columns else np.nan),
        })
    return pd.DataFrame(rows).sort_values("match_id").reset_index(drop=True)
