"""Phase 4: temporal synchronization rate between adjacent defenders.

For each adjacent pair of defenders, every frame with valid velocity is
scored. Jointly stationary defenders are coordinated, a mixed moving/still
pair is not coordinated, and two moving defenders are coordinated when their
headings and speeds are close enough. SR_ij is the share of valid frames that
are in sync; SR_unit pools valid pair-frames over the three adjacent pairs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import all_pairs
from .windows import (line_with_velocity, persistent_core_pair_mask,
                      rows_by_window)

MIN_SPEED = 1.0                    # v0: activity threshold, m/s
DIR_THRESHOLD_DEG = 30.0           # tau_dir as a heading difference
SPEED_THRESHOLD = 0.5              # tau_speed: slower defender's share of the faster one's speed
MIN_PAIR_FRAMES = 10               # diagnostic: 1 s of joint movement at 10 FPS
MIN_SYNC_PAIRS = 2                 # diagnostic: pairs clearing MIN_PAIR_FRAMES

TAU_DIR = float(np.cos(np.radians(DIR_THRESHOLD_DEG)))
TAU_SPEED = SPEED_THRESHOLD


def velocity_pairs(line_vel: pd.DataFrame) -> pd.DataFrame:
    """Pair consecutive line slots and carry each player's velocity."""
    required = {"vxn", "vyn", "speed"}
    missing = required - set(line_vel.columns)
    if missing:
        raise ValueError(f"line_vel is missing required columns: {sorted(missing)}")
    return all_pairs(line_vel, sorted(required)).query("adjacent").reset_index(drop=True)


def sync_flags(pairs: pd.DataFrame, v0: float = MIN_SPEED,
               tau_dir: float = TAU_DIR, tau_speed: float = TAU_SPEED) -> pd.DataFrame:
    """Classify valid pair-frames as stationary, mixed, or moving together."""
    if v0 < 0:
        raise ValueError("v0 must be non-negative")
    if not -1 <= tau_dir <= 1:
        raise ValueError("tau_dir must be between -1 and 1")
    if not 0 <= tau_speed <= 1:
        raise ValueError("tau_speed must be between 0 and 1")
    out = pairs.copy()
    out["active_a"] = out.speed_a.gt(v0)
    out["active_b"] = out.speed_b.gt(v0)
    out["eligible"] = (out.speed_a.notna() & out.speed_b.notna()
                       & out.vxn_a.notna() & out.vxn_b.notna()
                       & out.vyn_a.notna() & out.vyn_b.notna())
    out["both_active"] = out.eligible & out.active_a & out.active_b
    out["both_stationary"] = out.eligible & ~out.active_a & ~out.active_b
    out["mixed_activity"] = out.eligible & out.active_a.ne(out.active_b)

    dot = out.vxn_a * out.vxn_b + out.vyn_a * out.vyn_b
    out["dir_coherence"] = (dot / (out.speed_a * out.speed_b)).clip(-1.0, 1.0)
    out["speed_coherence"] = (np.minimum(out.speed_a, out.speed_b)
                              / np.maximum(out.speed_a, out.speed_b))

    moving_sync = (out.both_active & out.dir_coherence.ge(tau_dir)
                   & out.speed_coherence.ge(tau_speed))
    out["synchronized"] = out.both_stationary | moving_sync
    out["in_sync"] = out.eligible & out.synchronized
    return out


def pair_sync_rate(flags: pd.DataFrame,
                   group=("match_id", "period_id", "def_team", "pair_slot")) -> pd.DataFrame:
    """SR_ij aggregated over an arbitrary grouping (e.g. per match, or per window)."""
    g = flags.groupby(list(group))
    out = g.agg(n_eligible=("eligible", "sum"), n_in_sync=("in_sync", "sum")).reset_index()
    out["sync_rate"] = out.n_in_sync / out.n_eligible.replace(0, np.nan)
    return out


def window_sync_rate(windows: pd.DataFrame, flags: pd.DataFrame,
                     min_pair_frames: int = MIN_PAIR_FRAMES,
                     min_sync_pairs: int = MIN_SYNC_PAIRS) -> pd.DataFrame:
    """Attach per-window SR_ij (each adjacent pair) and unit-level SR_unit.

    Every window with valid pair velocities receives a synchronization rate.
    `min_pair_frames` and `min_sync_pairs` now describe movement coverage only;
    they do not exclude stationary defensive windows from scoring.
    """
    if min_pair_frames <= 0:
        raise ValueError("min_pair_frames must be positive")
    if not 1 <= min_sync_pairs <= 3:
        raise ValueError("min_sync_pairs must be between 1 and 3")
    out = windows.reset_index(drop=True)
    r = rows_by_window(out, flags)
    r = r[persistent_core_pair_mask(out, r)]

    per_pair = (r.groupby(["_w", "pair_slot"])
                 .agg(n_eligible=("eligible", "sum"),
                      n_both_active=("both_active", "sum"),
                      n_in_sync=("in_sync", "sum"))
                 .reset_index())
    per_pair["sync_rate"] = per_pair.n_in_sync / per_pair.n_eligible.replace(0, np.nan)

    wide_rate = per_pair.pivot(index="_w", columns="pair_slot", values="sync_rate")
    wide_elig = per_pair.pivot(index="_w", columns="pair_slot", values="n_eligible")
    wide_active = per_pair.pivot(index="_w", columns="pair_slot", values="n_both_active")
    for c in wide_rate.columns:
        out[f"sync_rate_{c}"] = wide_rate[c].reindex(out.index)
        out[f"n_eligible_{c}"] = wide_elig[c].reindex(out.index).fillna(0).astype(int)

    n_pairs_active = (wide_active.ge(min_pair_frames).sum(axis=1)
                      .reindex(out.index).fillna(0).astype(int))
    out["n_pairs_active"] = n_pairs_active
    out["movement_sufficient"] = out.n_pairs_active.ge(min_sync_pairs)

    unit = r.groupby("_w").agg(
        n_eligible=("eligible", "sum"),
        n_both_active=("both_active", "sum"),
        n_both_stationary=("both_stationary", "sum"),
        n_mixed_activity=("mixed_activity", "sum"),
        n_in_sync=("in_sync", "sum"),
    )
    out["n_sync_eligible_unit"] = unit.n_eligible.reindex(out.index).fillna(0).astype(int)
    out["n_both_active_unit"] = unit.n_both_active.reindex(out.index).fillna(0).astype(int)
    out["n_both_stationary_unit"] = (unit.n_both_stationary.reindex(out.index)
                                     .fillna(0).astype(int))
    out["n_mixed_activity_unit"] = (unit.n_mixed_activity.reindex(out.index)
                                    .fillna(0).astype(int))
    out["n_in_sync_unit"] = unit.n_in_sync.reindex(out.index).fillna(0).astype(int)
    out["sync_eligible"] = out.n_sync_eligible_unit.gt(0)
    out["sync_activity_share"] = (
        out.n_both_active_unit / out.n_sync_eligible_unit.replace(0, np.nan))
    out["sync_rate_unit"] = np.where(
        out.sync_eligible,
        out.n_in_sync_unit / out.n_sync_eligible_unit.replace(0, np.nan),
        np.nan)
    return out


def build_match_sync(match_dir=None, n: int = 4, v0: float = MIN_SPEED,
                     tau_dir: float = TAU_DIR, tau_speed: float = TAU_SPEED,
                     line_vel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return frame-level sync flags for every adjacent pair in one match."""
    if line_vel is None:
        if match_dir is None:
            raise ValueError("match_dir is required when line_vel is not supplied")
        _, _, line_vel = line_with_velocity(match_dir, n=n)
    pairs = velocity_pairs(line_vel)
    return sync_flags(pairs, v0=v0, tau_dir=tau_dir, tau_speed=tau_speed)
