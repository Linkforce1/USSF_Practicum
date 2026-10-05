"""Temporal sync: were the presser(s) and all coverers moving toward their targets together?

Unit U = pressers + coverers (holders excluded).  Per frame each member gets a
role target; a member is on task if already within `arrived_radius` of it, or
moving at >= `min_speed` with direction cosine to it > `coherence_threshold`.
SR_window is the share of eligible frames on which every member is on task.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .geometry import closest_on_segment, diagonal_cover_point, goal_side_point
from .preprocess import PressMatch


def _carrier_xy(pm: PressMatch, frames: np.ndarray, fi: np.ndarray):
    """Carrier position per frame; NaN on frames without a carrier."""
    A = pm.arrays
    carrier = pm.frames.set_index("frame_id").carrier_id.reindex(frames).to_numpy()
    ci = np.array([A.player_index.get(c, -1) if isinstance(c, str) else -1 for c in carrier])
    cx = np.where(ci >= 0, A.x[fi, np.maximum(ci, 0)], np.nan)
    cy = np.where(ci >= 0, A.y[fi, np.maximum(ci, 0)], np.nan)
    return cx, cy


def role_targets(pm: PressMatch, frames, fi, role: str, ref, px, py, cfg):
    """Target (x, y) per frame for one unit member; NaN where it is undefined."""
    A, rc = pm.arrays, cfg.roles
    cx, cy = _carrier_xy(pm, frames, fi)
    if role == "presser":
        return cx, cy
    k = A.player_index.get(ref)
    if k is None:
        return np.full(len(frames), np.nan), np.full(len(frames), np.nan)
    kx, ky = A.x[fi, k], A.y[fi, k]
    if role == "runner_tracker":
        return goal_side_point(kx, ky, rc.runner_ideal_offset_m, cfg.pitch_length_m)
    if role == "cover_behind":
        return diagonal_cover_point(kx, ky, px, py, rc.cover_offset_m, rc.cover_angle_deg,
                                    cfg.pitch_length_m)
    if role == "lane_blocker":
        return closest_on_segment(cx, cy, kx, ky, px, py)
    raise ValueError(f"unknown role {role}")


def on_task(px, py, vx, vy, speed, vel_ok, gx, gy, cfg):
    """OnTask indicator, direction cosine to target, and whether the frame is scoreable."""
    sc = cfg.sync
    dx, dy = gx - px, gy - py
    dist = np.hypot(dx, dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_t = (vx * dx + vy * dy) / (speed * dist)
    arrived = dist < sc.arrived_radius_m
    moving = vel_ok & (speed >= sc.min_speed_mps) & (cos_t > sc.coherence_threshold)
    valid = np.isfinite(dist) & (arrived | vel_ok)
    return arrived | moving, cos_t, dist, valid


def sr_norm(sr: float, n_unit: int) -> float:
    """Per-member normalised sync, SR ** (1 / n_unit); NA stays NA."""
    return sr ** (1.0 / n_unit) if np.isfinite(sr) and n_unit > 0 else np.nan


def window_sync(pm: PressMatch, roles: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-member frame metrics and per-window sync rates."""
    A = pm.arrays
    member_rows, win_rows = [], []
    for w in roles.itertuples():
        frames = np.arange(w.start_frame, w.end_frame + 1)
        fi = np.array([A.frame_index[f] for f in frames])
        members = [(p, "presser", None) for p in w.presser_ids]
        members += list(zip(w.coverer_ids, w.coverer_types, w.coverer_refs))
        flags, valids = [], []
        for p, role, ref in members:
            j = A.player_index[p]
            px, py = A.x[fi, j], A.y[fi, j]
            gx, gy = role_targets(pm, frames, fi, role, ref, px, py, cfg)
            ok, cos_t, dist, valid = on_task(px, py, A.vx[fi, j], A.vy[fi, j], A.speed[fi, j],
                                             A.velocity_valid[fi, j], gx, gy, cfg)
            flags.append(ok & valid)
            valids.append(valid)
            member_rows.append(pd.DataFrame({
                "window_id": w.window_id, "frame_id": frames, "player_id": p, "role": role,
                "target_x": gx, "target_y": gy, "dist_to_target": dist,
                "c_target": cos_t, "on_task": ok, "valid": valid}))

        n_unit = len(members)
        E = np.logical_and.reduce(valids) if members else np.zeros(len(frames), bool)
        I = np.logical_and.reduce(flags) if members else np.zeros(len(frames), bool)
        n_e = int(E.sum())
        sr = (I & E).sum() / n_e if (n_e and w.n_coverers > 0) else np.nan

        np_ = len(w.presser_ids)
        p_valid = np.concatenate(valids[:np_]) if np_ else np.array([], bool)
        p_ok = np.concatenate(flags[:np_]) if np_ else np.array([], bool)
        win_rows.append({
            "window_id": w.window_id, "n_unit": n_unit, "n_coverers": w.n_coverers,
            "n_eligible_sync_frames": n_e if w.n_coverers > 0 else 0,
            "n_sync_frames": int((I & E).sum()) if w.n_coverers > 0 else 0,
            "SR_window": sr, "SR_norm": sr_norm(sr, n_unit),
            "presser_on_task_rate": p_ok.sum() / p_valid.sum() if p_valid.sum() else np.nan,
        })
    members = pd.concat(member_rows, ignore_index=True) if member_rows else pd.DataFrame()
    return members, pd.DataFrame(win_rows)


def unit_frames(members: pd.DataFrame) -> pd.DataFrame:
    """Frame-level E(t) and I_unit(t) from the per-member table."""
    m = members.assign(ok=members.on_task & members.valid)
    return (m.groupby(["window_id", "frame_id"])
             .agg(E_sync=("valid", "all"), I_unit=("ok", "all")).reset_index())
