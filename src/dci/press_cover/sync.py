"""Temporal sync: were active pressers supported by on-task coverers?

Presser detection already establishes that the active presser is approaching
the carrier.  Coverers are judged with role-specific geometry: lane blockers
must occupy the passing lane, while runner trackers and cover-behind defenders
must maintain or reduce their error from a moving target position.  SR_window
is the share of eligible frames on which every member is on task.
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


def dynamic_role_targets(pm: PressMatch, frames, fi, role: str, refs, px, py, cfg):
    """Per-frame targets for a cover role whose reference may change."""
    refs = np.asarray(refs, object)
    gx, gy = np.full(len(frames), np.nan), np.full(len(frames), np.nan)
    for ref in pd.unique(refs):
        if not isinstance(ref, str):
            continue
        use = refs == ref
        tx, ty = role_targets(pm, frames, fi, role, ref, px, py, cfg)
        gx[use], gy[use] = tx[use], ty[use]
    return gx, gy


def target_error_rate(dist, frames, fps: float, reference=None):
    """Metres/second error change within contiguous runs of the same reference."""
    dist, frames = np.asarray(dist, float), np.asarray(frames, int)
    out = np.full(len(dist), np.nan)
    good = np.isfinite(dist)
    continues = good[1:] & good[:-1] & (np.diff(frames) == 1)
    if reference is not None:
        reference = np.asarray(reference, object)
        continues &= reference[1:] == reference[:-1]
    starts = np.flatnonzero(good & np.r_[True, ~continues])
    for start in starts:
        end = start + 1
        while end < len(dist) and continues[end - 1]:
            end += 1
        if end - start >= 2:
            out[start:end] = np.gradient(dist[start:end], 1.0 / fps)
    return out


def moving_role_on_task(dist, error_rate, tolerance_m: float, cfg):
    """On task when a moving-target error is acceptable or being corrected."""
    sc = cfg.sync
    finite = np.isfinite(dist)
    rate_ok = np.isfinite(error_rate)
    near = finite & (dist <= tolerance_m)
    maintaining = near & (~rate_ok | (error_rate <= sc.max_error_growth_mps))
    recovering = finite & ~near & rate_ok & (error_rate <= -sc.recovery_speed_min_mps)
    valid = finite & (near | rate_ok)
    return maintaining | recovering, valid


def sr_norm(sr: float, n_unit: int) -> float:
    """Per-member normalised sync, SR ** (1 / n_unit); NA stays NA."""
    return sr ** (1.0 / n_unit) if np.isfinite(sr) and n_unit > 0 else np.nan


def window_sync(pm: PressMatch, roles: pd.DataFrame, cfg,
                role_frames: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-member frame metrics and per-window sync rates.

    When ``role_frames`` is supplied, presser status is frame-specific.  A
    window-level coverer switches to presser only on their actual press frames,
    and frames without both an active presser and a coverer are not scoreable.
    The fallback without ``role_frames`` retains the legacy fixed-window
    behavior for external callers.
    """
    A = pm.arrays
    member_rows, win_rows = [], []
    if role_frames is not None and len(role_frames):
        active_rows = role_frames[role_frames.is_presser]
        active_lookup = {(wid, int(f)): set(g.player_id)
                         for (wid, f), g in active_rows.groupby(["window_id", "frame_id"])}
        frame_role_lookup = {(wid, p): g.set_index("frame_id")
                             for (wid, p), g in role_frames.groupby(["window_id", "player_id"])}
    else:
        active_lookup, frame_role_lookup = None, {}

    for w in roles.itertuples():
        frames = np.arange(w.start_frame, w.end_frame + 1)
        fi = np.array([A.frame_index[f] for f in frames])
        cover = dict(zip(w.coverer_ids, zip(w.coverer_types, w.coverer_refs)))
        players = sorted(set(w.presser_ids) | set(w.coverer_ids))
        active_at = ({int(f): active_lookup.get((w.window_id, int(f)), set()) for f in frames}
                     if active_lookup is not None else
                     {int(f): set(w.presser_ids) for f in frames})
        has_active = np.array([bool(active_at[int(f)]) for f in frames])
        window_parts = []

        for p in players:
            j = A.player_index[p]
            px, py = A.x[fi, j], A.y[fi, j]
            pressing = np.array([p in active_at[int(f)] for f in frames])
            covering = has_active & ~pressing & (p in cover)
            included = pressing | covering
            if not included.any():
                continue

            gx = np.full(len(frames), np.nan)
            gy = np.full(len(frames), np.nan)
            error_rate = np.full(len(frames), np.nan)
            ok = np.zeros(len(frames), bool)
            valid = np.zeros(len(frames), bool)
            role = np.full(len(frames), "", dtype=object)
            if pressing.any():
                tx, ty = role_targets(pm, frames, fi, "presser", None, px, py, cfg)
                gx[pressing], gy[pressing], role[pressing] = tx[pressing], ty[pressing], "presser"
                # These rows already passed press detection for this frame.
                ok[pressing] = True
                valid[pressing] = np.isfinite(tx[pressing]) & np.isfinite(ty[pressing])
            if covering.any():
                kind, window_ref = cover[p]
                ref_col = {"runner_tracker": "runner_ref", "lane_blocker": "lane_ref",
                           "cover_behind": "cover_ref"}[kind]
                player_frames = frame_role_lookup.get((w.window_id, p))
                if player_frames is None or ref_col not in player_frames:
                    refs = np.full(len(frames), window_ref, object)
                else:
                    refs = player_frames[ref_col].reindex(frames).to_numpy(object)
                tx, ty = dynamic_role_targets(pm, frames, fi, kind, refs, px, py, cfg)
                gx[covering], gy[covering], role[covering] = tx[covering], ty[covering], kind
                dist_all = np.hypot(tx - px, ty - py)
                if kind == "lane_blocker":
                    cover_ok = dist_all <= cfg.sync.lane_position_tolerance_m
                    cover_valid = np.isfinite(dist_all)
                else:
                    rate_all = target_error_rate(dist_all, frames, cfg.fps, refs)
                    tolerance = (cfg.sync.runner_position_tolerance_m
                                 if kind == "runner_tracker"
                                 else cfg.sync.cover_position_tolerance_m)
                    cover_ok, cover_valid = moving_role_on_task(
                        dist_all, rate_all, tolerance, cfg)
                    error_rate[covering] = rate_all[covering]
                ok[covering], valid[covering] = cover_ok[covering], cover_valid[covering]

            dist = np.hypot(gx - px, gy - py)
            part = pd.DataFrame({
                "window_id": w.window_id, "frame_id": frames[included], "player_id": p,
                "role": role[included], "target_x": gx[included], "target_y": gy[included],
                "dist_to_target": dist[included], "target_error_rate": error_rate[included],
                "on_task": ok[included], "valid": valid[included]})
            member_rows.append(part)
            window_parts.append(part)

        m = pd.concat(window_parts, ignore_index=True) if window_parts else pd.DataFrame()
        scored = pd.DataFrame(index=frames)
        if len(m):
            m = m.assign(ok=m.on_task & m.valid,
                         is_presser=m.role.eq("presser"),
                         is_coverer=~m.role.eq("presser"))
            grouped = m.groupby("frame_id").agg(
                valid=("valid", "all"), in_sync=("ok", "all"),
                has_presser=("is_presser", "any"), has_coverer=("is_coverer", "any"),
                n_unit_frame=("player_id", "size"))
            scored = scored.join(grouped)
        for c in ("valid", "in_sync", "has_presser", "has_coverer"):
            scored[c] = scored[c].fillna(False).astype(bool) if c in scored else False
        scored["n_unit_frame"] = (scored["n_unit_frame"].fillna(0).astype(int)
                                  if "n_unit_frame" in scored else 0)
        E = scored.valid & scored.has_presser & scored.has_coverer
        I = scored.in_sync
        n_e = int(E.sum())
        n_sync = int((I & E).sum())
        sr = n_sync / n_e if n_e else np.nan
        sizes = scored.loc[E, "n_unit_frame"]
        n_unit = int(sizes.mode().iloc[0]) if len(sizes) else len(players)

        presser_rows = m[m.role.eq("presser")] if len(m) else m
        p_valid = int(presser_rows.valid.sum()) if len(presser_rows) else 0
        p_ok = int((presser_rows.on_task & presser_rows.valid).sum()) if len(presser_rows) else 0
        win_rows.append({
            "window_id": w.window_id, "n_unit": n_unit, "n_coverers": w.n_coverers,
            "n_eligible_sync_frames": n_e, "n_sync_frames": n_sync,
            "SR_window": sr, "SR_norm": sr_norm(sr, n_unit),
            "presser_on_task_rate": p_ok / p_valid if p_valid else np.nan,
        })
    members = pd.concat(member_rows, ignore_index=True) if member_rows else pd.DataFrame()
    return members, pd.DataFrame(win_rows)


def unit_frames(members: pd.DataFrame) -> pd.DataFrame:
    """Frame-level E(t), I_unit(t) and unit size from the per-member table."""
    m = members.assign(ok=members.on_task & members.valid,
                       is_presser=members.role.eq("presser"),
                       is_coverer=~members.role.eq("presser"))
    return (m.groupby(["window_id", "frame_id"])
             .agg(_valid=("valid", "all"), I_unit=("ok", "all"),
                  _has_presser=("is_presser", "any"),
                  _has_coverer=("is_coverer", "any"),
                  n_unit_frame=("player_id", "size"))
             .assign(E_sync=lambda x: x._valid & x._has_presser & x._has_coverer)
             .drop(columns=["_valid", "_has_presser", "_has_coverer"])
             .reset_index())
