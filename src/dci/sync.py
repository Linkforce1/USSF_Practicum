"""Phase 4: temporal synchronization rate between adjacent defenders.

Implements the sync-rate definition from the research proposal: for each
adjacent pair of defenders, a frame is *eligible* if both are moving above
a minimum-speed threshold, and *in sync* if their headings and speeds are
close enough. SR_ij is the share of eligible frames that are in sync;
SR_unit sums that over the three adjacent pairs in the back four.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .adjacency import frame_keys
from .windows import line_with_velocity, rows_by_window, window_frames

MIN_SPEED = 1.0                    # v0: activity threshold, m/s
DIR_THRESHOLD_DEG = 30.0           # tau_dir as a heading difference
SPEED_THRESHOLD = 0.5              # tau_speed: slower defender's share of the faster one's speed
MIN_PAIR_FRAMES = 1                # eligible frames a pair needs within a window to be scored
MIN_SYNC_PAIRS = 2                 # of the 3 adjacent pairs, how many must clear MIN_PAIR_FRAMES

TAU_DIR = float(np.cos(np.radians(DIR_THRESHOLD_DEG)))
TAU_SPEED = SPEED_THRESHOLD


def velocity_pairs(line_vel: pd.DataFrame) -> pd.DataFrame:
    """Pair consecutive line slots and carry each player's velocity."""
    keys = frame_keys(line_vel)
    ren = {c: c + "_a" for c in ("player_id", "vxn", "vyn", "speed", "slot")}
    cols = keys + [c for c in ren if c in line_vel.columns]
    a = line_vel[cols].rename(columns=ren)
    b = line_vel[cols].rename(columns={k: v.replace("_a", "_b") for k, v in ren.items()})
    b["slot_a"] = b.slot_b - 1

    p = a.merge(
        b[keys + ["slot_a", "slot_b", "player_id_b", "vxn_b", "vyn_b", "speed_b"]],
        on=keys + ["slot_a"], how="inner")
    p["pair_slot"] = p.slot_a.astype(str) + "-" + p.slot_b.astype(str)
    return p


def sync_flags(pairs: pd.DataFrame, v0: float = MIN_SPEED,
               tau_dir: float = TAU_DIR, tau_speed: float = TAU_SPEED) -> pd.DataFrame:
    """Add activity (A), eligibility (E), coherence, and in-sync (I) columns."""
    out = pairs.copy()
    out["active_a"] = out.speed_a.gt(v0)
    out["active_b"] = out.speed_b.gt(v0)
    out["eligible"] = (out.active_a & out.active_b
                       & out.speed_a.notna() & out.speed_b.notna())

    dot = out.vxn_a * out.vxn_b + out.vyn_a * out.vyn_b
    out["dir_coherence"] = dot / (out.speed_a * out.speed_b)
    out["speed_coherence"] = (np.minimum(out.speed_a, out.speed_b)
                              / np.maximum(out.speed_a, out.speed_b))

    out["synchronized"] = (out.dir_coherence.ge(tau_dir)
                           & out.speed_coherence.ge(tau_speed))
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

    A window is sync_eligible only if at least `min_sync_pairs` of its three
    adjacent pairs clear `min_pair_frames` eligible (active) frames, per the
    proposal's "sufficient movement" screen. Windows without adequate
    movement are ineligible rather than scored 0.
    """
    out = windows.reset_index(drop=True)
    r = rows_by_window(out, flags)

    per_pair = (r.groupby(["_w", "pair_slot"])
                 .agg(n_eligible=("eligible", "sum"), n_in_sync=("in_sync", "sum"))
                 .reset_index())
    per_pair["sync_rate"] = per_pair.n_in_sync / per_pair.n_eligible.replace(0, np.nan)

    wide_rate = per_pair.pivot(index="_w", columns="pair_slot", values="sync_rate")
    wide_elig = per_pair.pivot(index="_w", columns="pair_slot", values="n_eligible")
    for c in wide_rate.columns:
        out[f"sync_rate_{c}"] = wide_rate[c].reindex(out.index)
        out[f"n_eligible_{c}"] = wide_elig[c].reindex(out.index).fillna(0).astype(int)

    n_pairs_active = (wide_elig.ge(min_pair_frames).sum(axis=1)
                      .reindex(out.index).fillna(0).astype(int))
    out["n_pairs_active"] = n_pairs_active
    out["sync_eligible"] = out.n_pairs_active.ge(min_sync_pairs)

    unit = (r.groupby("_w").agg(n_eligible=("eligible", "sum"), n_in_sync=("in_sync", "sum")))
    out["n_eligible_unit"] = unit.n_eligible.reindex(out.index).fillna(0).astype(int)
    out["n_in_sync_unit"] = unit.n_in_sync.reindex(out.index).fillna(0).astype(int)
    out["sync_rate_unit"] = np.where(
        out.sync_eligible, out.n_in_sync_unit / out.n_eligible_unit.replace(0, np.nan), np.nan)
    return out


def build_match_sync(match_dir, n: int = 4, v0: float = MIN_SPEED,
                     tau_dir: float = TAU_DIR, tau_speed: float = TAU_SPEED) -> pd.DataFrame:
    """Return frame-level sync flags for every adjacent pair in one match."""
    _, _, line_vel = line_with_velocity(match_dir, n=n)
    pairs = velocity_pairs(line_vel)
    return sync_flags(pairs, v0=v0, tau_dir=tau_dir, tau_speed=tau_speed)
