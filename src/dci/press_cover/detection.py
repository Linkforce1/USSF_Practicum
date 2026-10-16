"""Detect back-line presses with the Andrienko directional pressure zone.

The zone follows the databallpy implementation: with theta the angle between
(carrier -> goal the carrier attacks) and (carrier -> defender),
z = (1 + cos theta) / 2, so the zone reaches d_front toward the goal and
d_back behind the carrier.  Andrienko et al. write (1 - cos theta) because
they measure the angle from the opposite direction.

A defender is pressing when inside the zone and moving toward the carrier at
>= approach_speed_min (their own velocity along defender -> carrier).  The
shrinking-gap closing speed, which also counts the carrier running at a
retreating defender, is kept as a diagnostic column only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocess import PressMatch


def zone_length(theta, d_front: float, d_back: float):
    """Pressure-zone reach at angle theta from the carrier's goal direction."""
    z = (1.0 + np.cos(theta)) / 2.0
    return d_back + (d_front - d_back) * (z ** 3 + 0.3 * z) / 1.3


def press_frames(pm: PressMatch, cfg) -> pd.DataFrame:
    """Per back-line defender and eligible frame: zone membership, approach speed, press flag."""
    pc = cfg.press_detection
    A = pm.arrays
    f = pm.frames[pm.frames.backline_ok & pm.frames.carrier_id.notna()]
    d = pm.backline.merge(f[["frame_id", "period_id", "segment_id", "def_team",
                             "att_team", "carrier_id"]], on="frame_id")

    fi = d.frame_id.map(A.frame_index).to_numpy()
    di = d.player_id.map(A.player_index).to_numpy()
    ci = d.carrier_id.map(A.player_index).to_numpy()

    rx, ry = A.x[fi, di] - A.x[fi, ci], A.y[fi, di] - A.y[fi, ci]
    dist = np.hypot(rx, ry)
    # The carrier attacks the defending team's goal at (-L/2, 0).
    gx, gy = -cfg.pitch_length_m / 2 - A.x[fi, ci], -A.y[fi, ci]
    cos_t = (rx * gx + ry * gy) / np.maximum(dist * np.hypot(gx, gy), 1e-9)
    theta = np.arccos(np.clip(cos_t, -1.0, 1.0))
    reach = zone_length(theta, pc.d_front_m, pc.d_back_m)

    # Approach speed = the defender's own velocity along defender -> carrier.
    approach = -(rx * A.vx[fi, di] + ry * A.vy[fi, di]) / np.maximum(dist, 1e-9)
    def_ok = A.velocity_valid[fi, di]
    # Diagnostic: closing speed = -d|r|/dt = -(r . (v_i - v_c)) / |r|.
    rvx, rvy = A.vx[fi, di] - A.vx[fi, ci], A.vy[fi, di] - A.vy[fi, ci]
    closing = -(rx * rvx + ry * rvy) / np.maximum(dist, 1e-9)
    both_ok = def_ok & A.velocity_valid[fi, ci]

    d["dist"], d["theta"], d["zone_reach"] = dist, theta, reach
    d["in_zone"] = dist < reach
    d["approach_speed"] = np.where(def_ok, approach, np.nan)
    d["closing_speed"] = np.where(both_ok, closing, np.nan)
    d["press"] = d.in_zone & def_ok & (approach >= pc.approach_speed_min_mps)
    return d


def press_windows(pf: pd.DataFrame, cfg, match_id) -> pd.DataFrame:
    """Merge pressing frames into windows within one unbroken segment."""
    pc = cfg.press_detection
    fr = (pf[pf.press].groupby("frame_id")
          .agg(period_id=("period_id", "first"), segment_id=("segment_id", "first"),
               def_team=("def_team", "first"), att_team=("att_team", "first"))
          .reset_index().sort_values("frame_id"))
    if fr.empty:
        return pd.DataFrame(columns=["match_id", "window_id", "period_id", "segment_id",
                                     "start_frame", "end_frame", "n_frames",
                                     "n_press_frames", "defending_team_id",
                                     "attacking_team_id"])
    gap = fr.frame_id.diff() - 1
    new = (gap > pc.max_gap_frames) | (fr.segment_id != fr.segment_id.shift())
    fr["seq"] = new.cumsum()
    w = (fr.groupby("seq")
         .agg(period_id=("period_id", "first"), segment_id=("segment_id", "first"),
              start_frame=("frame_id", "min"), end_frame=("frame_id", "max"),
              n_press_frames=("frame_id", "size"),
              defending_team_id=("def_team", "first"),
              attacking_team_id=("att_team", "first"))
         .reset_index(drop=True))
    w["n_frames"] = w.end_frame - w.start_frame + 1
    w = w[w.n_frames >= pc.min_window_frames].reset_index(drop=True)
    w.insert(0, "match_id", str(match_id))
    w.insert(1, "window_id", [f"{match_id}_{i:04d}" for i in range(len(w))])
    return w


def detect_presses(pm: PressMatch, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Press frames for every back-line defender and the resulting windows."""
    pf = press_frames(pm, cfg)
    return pf, press_windows(pf, cfg, pm.match_id)
