"""Spatial stability: while the press is on, did the remaining back line leave an
attacker unmarked in a gap?

Per frame: remaining defenders R (back four minus that frame's active pressers) sorted by y define
interior gaps and two edge gaps.  An attacker (not the carrier) inside a gap's
lateral span and the depth band around R is exposed unless claimed: the
remaining back-liner closest to the attacker's 2 m goal-side point is within
8 m of the attacker.  The legacy all-outfielder claimant pool remains
available by configuration.  A frame is stable when no gap is exposed; gap
width alone never makes a frame unstable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .geometry import goal_side_point
from .preprocess import PressMatch


def gaps(r_y, cfg, presser_start_y=()):
    """(left, right, left_id, right_id) lateral spans between and outside sorted r_y.

    Edge gaps run to the touchlines, or in "presser_start" mode only on sides
    where a presser started beyond the outermost remaining defender, out to
    that presser's starting y.
    """
    ys = np.sort(np.asarray(r_y, float))
    out = [(ys[i], ys[i + 1], i, i + 1) for i in range(len(ys) - 1)]
    half_w = cfg.pitch_width_m / 2
    if cfg.stability.edge_gap_mode == "touchline":
        out += [(-half_w, ys[0], None, 0), (ys[-1], half_w, len(ys) - 1, None)]
    else:
        lo = [y for y in presser_start_y if y < ys[0]]
        hi = [y for y in presser_start_y if y > ys[-1]]
        if lo:
            out.append((min(lo), ys[0], None, 0))
        if hi:
            out.append((ys[-1], max(hi), len(ys) - 1, None))
    return out


def claims(att_xy, def_xy, cfg):
    """Claiming defender index (or -1) and distance for each attacker.

    Many-to-one: each attacker's claimant is the defender closest to their
    goal-side claim point.  One-to-one (default): maximize the number of valid
    claims, then minimize total distance to the goal-side claim points.  A
    defender claims at most one attacker per frame, and attackers may remain
    unmatched.  Either way a claim is valid only within claim_max_dist of the
    attacker.
    """
    sc = cfg.stability
    if len(att_xy) == 0 or len(def_xy) == 0:
        return np.full(len(att_xy), -1), np.full(len(att_xy), np.inf)
    cx, cy = goal_side_point(att_xy[:, 0], att_xy[:, 1], sc.claim_offset_m, cfg.pitch_length_m)
    to_claim = np.hypot(def_xy[None, :, 0] - cx[:, None], def_xy[None, :, 1] - cy[:, None])
    to_att = np.hypot(def_xy[None, :, 0] - att_xy[:, None, 0], def_xy[None, :, 1] - att_xy[:, None, 1])
    if sc.one_to_one_claims:
        valid = to_att <= sc.claim_max_dist_m
        # Add one dummy column per attacker so leaving an attacker unclaimed is
        # always possible. One dummy costs more than all valid-distance costs
        # combined, making claim count primary and distance the tie-breaker.
        max_valid_cost = to_claim[valid].max() if valid.any() else 0.0
        unmatched_cost = len(att_xy) * (max_valid_cost + 1.0) + 1.0
        cost = np.full((len(att_xy), len(def_xy) + len(att_xy)), unmatched_cost)
        cost[:, :len(def_xy)] = np.where(valid, to_claim, 2.0 * unmatched_cost)
        rows, cols = linear_sum_assignment(cost)
        j = np.full(len(att_xy), -1)
        matched = cols < len(def_xy)
        j[rows[matched]] = cols[matched]
    else:
        j = to_claim.argmin(axis=1)
    d = np.where(j >= 0, to_att[np.arange(len(att_xy)), np.maximum(j, 0)], np.inf)
    claimed = d <= sc.claim_max_dist_m
    return np.where(claimed, j, -1), d


def claimant_indices(A, frame_index: int, defending_team_id, active_pressers,
                     remaining_backline_idx, cfg) -> np.ndarray:
    """Player-array indices eligible to claim an attacker on one frame.

    The default pool is the non-pressing remainder of the fixed back four,
    matching the unit whose stability is being evaluated.  ``all_outfielders``
    retains the previous behavior for sensitivity analysis and reproducibility.
    """
    mode = getattr(cfg.stability, "claimant_pool", "all_outfielders")
    if mode == "remaining_backline":
        return np.asarray(remaining_backline_idx, dtype=int)
    if mode == "all_outfielders":
        on = ~np.isnan(A.x[frame_index])
        presser_mask = np.isin(A.player_ids, list(active_pressers))
        return np.flatnonzero(on & (A.team_ids == defending_team_id) & ~A.is_gk
                              & ~presser_mask)
    raise ValueError(
        "stability.claimant_pool must be 'remaining_backline' or 'all_outfielders'"
    )


def frame_stability(r_xy, att_xy, def_xy, cfg, presser_start_y=()):
    """Stability of one frame.

    r_xy: remaining back-liners (n, 2); att_xy: candidate attackers, carrier
    already removed (m, 2); def_xy: configured claimant pool (k, 2).
    Returns (stable, exposures, spans, order): each exposure is
    (gap_index, attacker_index, distance from the nearest claimant), spans
    come from `gaps`, and order sorts r_xy by y.
    """
    sc = cfg.stability
    r_xy, att_xy, def_xy = (np.asarray(a, float).reshape(-1, 2) for a in (r_xy, att_xy, def_xy))
    line_x = r_xy[:, 0].mean()
    order = np.argsort(r_xy[:, 1])
    spans = gaps(r_xy[order, 1], cfg, presser_start_y)
    in_band = (att_xy[:, 0] >= line_x - sc.depth_behind_m) & (att_xy[:, 0] <= line_x + sc.depth_front_m)
    # Claims are resolved only among attackers the stability rule evaluates.
    # With one-to-one matching, an attacker outside every evaluated gap must
    # not consume a defender and create a false exposure inside a gap.
    in_gap = np.zeros(len(att_xy), dtype=bool)
    for lo, hi, _, _ in spans:
        in_gap |= (att_xy[:, 1] > lo) & (att_xy[:, 1] < hi)
    claimed_by, dist = np.full(len(att_xy), -1), np.full(len(att_xy), np.inf)
    evaluated = np.flatnonzero(in_band & in_gap)
    claimed_by[evaluated], dist[evaluated] = claims(att_xy[evaluated], def_xy, cfg)
    exposures = []
    for g, (lo, hi, _, _) in enumerate(spans):
        inside = np.flatnonzero(in_band & (att_xy[:, 1] > lo) & (att_xy[:, 1] < hi))
        for k in inside:
            if claimed_by[k] < 0:
                exposures.append((g, int(k), dist[k]))
    return not exposures, exposures, spans, order


def window_stability(pm: PressMatch, roles: pd.DataFrame, cfg,
                     role_frames: pd.DataFrame | None = None
                     ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Frame stability, exposure log, and per-window StabRate.

    ``role_frames`` makes presser removal frame-specific.  The fallback without
    it retains the legacy fixed-window behavior for external callers.
    """
    A = pm.arrays
    fr = pm.frames.set_index("frame_id")
    line_by_frame = {f: g for f, g in pm.backline.groupby("frame_id")}
    if role_frames is not None and len(role_frames):
        active_rows = role_frames[role_frames.is_presser]
        active_lookup = {(wid, int(f)): set(g.player_id)
                         for (wid, f), g in active_rows.groupby(["window_id", "frame_id"])}
        first_press = active_rows.groupby(["window_id", "player_id"]).frame_id.min().to_dict()
    else:
        active_lookup, first_press = None, {}
    frame_rows, exp_rows, win_rows = [], [], []
    for w in roles.itertuples():
        n_e = n_s = 0
        for t in range(w.start_frame, w.end_frame + 1):
            i = A.frame_index[t]
            pressers = (active_lookup.get((w.window_id, int(t)), set())
                        if active_lookup is not None else set(w.presser_ids))
            start_y = []
            for p in pressers:
                f0 = int(first_press.get((w.window_id, p), w.start_frame))
                y = A.y[A.frame_index[f0], A.player_index[p]]
                if np.isfinite(y):
                    start_y.append(y)
            line = line_by_frame.get(t)
            rest = [] if line is None else [p for p in line.player_id if p not in pressers]
            r_idx = np.array([A.player_index[p] for p in rest], int)
            r_xy = np.column_stack([A.x[i, r_idx], A.y[i, r_idx]]) if len(r_idx) else np.empty((0, 2))
            eligible = bool(pressers) and len(r_idx) > 0 and np.isfinite(r_xy).all()
            row = {"window_id": w.window_id, "frame_id": t, "E_stab": eligible,
                   "S": np.nan, "n_exposed": 0, "n_active_pressers": len(pressers)}
            if eligible:
                on = ~np.isnan(A.x[i])
                carrier = fr.at[t, "carrier_id"]
                c = A.player_index.get(carrier, -1) if isinstance(carrier, str) else -1
                att = np.flatnonzero(on & (A.team_ids == w.attacking_team_id) & ~A.is_gk)
                att = att[att != c]
                dfd = claimant_indices(
                    A, i, w.defending_team_id, pressers, r_idx, cfg)
                stable, exposures, spans, order = frame_stability(
                    r_xy, np.column_stack([A.x[i, att], A.y[i, att]]),
                    np.column_stack([A.x[i, dfd], A.y[i, dfd]]), cfg, start_y)
                ids = np.array(rest)[order]
                for g, k, d in exposures:
                    lo_id, hi_id = spans[g][2], spans[g][3]
                    exp_rows.append({
                        "window_id": w.window_id, "frame_id": t,
                        "gap_left_id": "edge" if lo_id is None else ids[lo_id],
                        "gap_right_id": "edge" if hi_id is None else ids[hi_id],
                        "gap_width": spans[g][1] - spans[g][0],
                        "attacker_id": A.player_ids[att[k]],
                        "nearest_claim_dist": d})
                n_e += 1
                n_s += stable
                row.update(S=float(stable), n_exposed=len(exposures))
            frame_rows.append(row)
        win_rows.append({"window_id": w.window_id, "n_eligible_stab_frames": n_e,
                         "n_stable_frames": n_s,
                         "StabRate_window": n_s / n_e if n_e else np.nan})
    return pd.DataFrame(frame_rows), pd.DataFrame(exp_rows), pd.DataFrame(win_rows)
