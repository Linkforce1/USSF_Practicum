"""Assign each back-line defender one fixed role per press window.

Roles: presser, coverer (runner_tracker > lane_blocker > cover_behind), holder.
A coverer type holds when its condition is met on a strict majority of the
window's back-line-valid frames.  Each coverer also gets a reference player
(the runner, receiver, or presser they cover) used to build per-frame targets.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import data_root
from ..tracking import read_table
from . import schema
from .geometry import goal_side_point, segment_projection
from .preprocess import PressMatch

COVER_PRIORITY = ("runner_tracker", "lane_blocker", "cover_behind")


def _expand(events: pd.DataFrame, cols: dict) -> pd.DataFrame:
    """One row per frame of each event span, keeping the renamed columns."""
    e = events.dropna(subset=["frame_start", "frame_end"] + list(cols))
    if e.empty:
        return pd.DataFrame(columns=["frame_id", *cols.values()])
    start = e.frame_start.to_numpy(np.int64)
    n = e.frame_end.to_numpy(np.int64) - start + 1
    keep = n > 0
    e, start, n = e[keep], start[keep], n[keep]
    off = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    out = {"frame_id": np.repeat(start, n) + off}
    for src, dst in cols.items():
        v = e[src]
        if src.endswith("id"):
            v = v.astype(np.int64).astype(str)
        out[dst] = np.repeat(v.to_numpy(), n)
    return pd.DataFrame(out)


def load_role_events(match_id, cfg, root=None) -> dict:
    """Active off-ball runs and passing options per frame."""
    d = Path(root or data_root()) / str(match_id)
    runs = read_table(d, schema.OFF_BALL_RUNS, schema.RUN_COLS)
    runs = runs[runs.event_subtype.isin(cfg.roles.runner_subtypes)]
    opts = read_table(d, schema.PASSING_OPTIONS, schema.PASSING_OPTION_COLS)
    return {
        "runs": _expand(runs, {"player_id": "runner_id"}),
        "options": _expand(opts, {"player_id": "receiver_id",
                                  "player_in_possession_id": "possessor_id"}),
    }


def _by_frame(df: pd.DataFrame, frames: set) -> dict:
    """Group an expanded event table into {frame_id: DataFrame}."""
    sub = df[df.frame_id.isin(frames)]
    return {f: g for f, g in sub.groupby("frame_id")}


def assign_roles(pm: PressMatch, pf: pd.DataFrame, windows: pd.DataFrame, cfg,
                 events: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Window role table and per-frame role-condition table."""
    rc, sc = cfg.roles, cfg.stability
    A = pm.arrays
    events = events if events is not None else load_role_events(pm.match_id, cfg)
    fr = pm.frames.set_index("frame_id")
    line_by_frame = {f: g for f, g in pm.backline.groupby("frame_id")}
    all_frames = {f for w in windows.itertuples() for f in range(w.start_frame, w.end_frame + 1)}
    runs_at, opts_at = _by_frame(events["runs"], all_frames), _by_frame(events["options"], all_frames)
    press_counts = pf[pf.press].groupby(["frame_id", "player_id"]).size()
    in_zone = set(map(tuple, pf.loc[pf.in_zone, ["frame_id", "player_id"]].to_numpy()))

    win_rows, frame_rows = [], []
    for w in windows.itertuples():
        wp = pf[(pf.frame_id >= w.start_frame) & (pf.frame_id <= w.end_frame)]
        n_press = wp[wp.press].groupby("player_id").size()
        pressers = sorted(n_press[n_press >= cfg.press_detection.min_presser_frames].index)
        presser_fallback = False
        if not pressers and len(n_press):
            pressers, presser_fallback = [n_press.idxmax()], True

        hits = defaultdict(Counter)        # player -> role type -> frames
        refs = defaultdict(Counter)        # (player, role type) -> reference id -> frames
        members, n_valid = Counter(), 0
        for t in range(w.start_frame, w.end_frame + 1):
            line = line_by_frame.get(t)
            if line is None:
                continue
            n_valid += 1
            i = A.frame_index[t]
            members.update(line.player_id)
            slot = dict(zip(line.player_id, line.slot))
            px = {p: A.x[i, A.player_index[p]] for p in line.player_id}
            py = {p: A.y[i, A.player_index[p]] for p in line.player_id}
            on = ~np.isnan(A.x[i])
            defenders = np.flatnonzero(on & (A.team_ids == w.defending_team_id) & ~A.is_gk)
            carrier = fr.at[t, "carrier_id"]
            c = A.player_index.get(carrier) if isinstance(carrier, str) else None

            # Runner markers: defender closest to the 2 m goal-side point of each active run.
            marker = {}
            runs = runs_at.get(t)
            if runs is not None and len(defenders):
                for k in set(runs.runner_id) & set(A.player_index):
                    j = A.player_index[k]
                    if not on[j] or A.team_ids[j] != w.attacking_team_id:
                        continue
                    ix, iy = goal_side_point(A.x[i, j], A.y[i, j], rc.runner_ideal_offset_m,
                                             cfg.pitch_length_m)
                    dd = np.hypot(A.x[i, defenders] - ix, A.y[i, defenders] - iy)
                    m = defenders[np.argmin(dd)]
                    if np.hypot(A.x[i, m] - A.x[i, j], A.y[i, m] - A.y[i, j]) <= rc.runner_max_dist_m:
                        marker.setdefault(A.player_ids[m], []).append(k)

            # Lane receivers: passing options for this carrier, else attackers in the depth band.
            receivers = []
            if c is not None:
                rest = [p for p in line.player_id if p not in pressers] or list(line.player_id)
                line_x = np.mean([px[p] for p in rest])
                opts = opts_at.get(t)
                if opts is not None and (opts.possessor_id == carrier).any():
                    cand = [A.player_index[k] for k in opts.loc[opts.possessor_id == carrier, "receiver_id"]
                            if k in A.player_index and k != carrier]
                else:
                    cand = list(np.flatnonzero(on & (A.team_ids == w.attacking_team_id) & ~A.is_gk))
                    cand = [j for j in cand if j != c]
                receivers = [j for j in cand if on[j]
                             and line_x - sc.depth_behind_m <= A.x[i, j] <= line_x + sc.depth_front_m]

            for p in line.player_id:
                row = {"window_id": w.window_id, "frame_id": t, "player_id": p,
                       "presses": int(press_counts.get((t, p), 0))}
                if p in pressers:
                    frame_rows.append(row | {"runner_tracker": False, "lane_blocker": False,
                                             "cover_behind": False})
                    continue
                # 1. runner-tracker
                rt = p in marker
                if rt:
                    near = min(marker[p], key=lambda k: np.hypot(
                        A.x[i, A.player_index[k]] - px[p], A.y[i, A.player_index[k]] - py[p]))
                    refs[(p, "runner_tracker")][near] += 1
                # 2. lane-blocker; a defender inside the carrier's pressure zone sits
                # "between" the carrier and every receiver, so they cannot qualify.
                lb = False
                for j in ([] if (t, p) in in_zone else receivers):
                    s, dist = segment_projection(A.x[i, c], A.y[i, c], A.x[i, j], A.y[i, j], px[p], py[p])
                    if 0 < s < 1 and dist <= rc.lane_max_dist_m:
                        lb = True
                        refs[(p, "lane_blocker")][A.player_ids[j]] += 1
                        break
                # 3. cover-behind: adjacent, goal-side of, and within the band of a presser
                cb = False
                for q in pressers:
                    if q in slot and abs(slot[q] - slot[p]) == 1 and px[p] < px[q]:
                        d = np.hypot(px[p] - px[q], py[p] - py[q])
                        if rc.cover_min_dist_m <= d <= rc.cover_max_dist_m:
                            cb = True
                            refs[(p, "cover_behind")][q] += 1
                            break
                for name, hit in zip(COVER_PRIORITY, (rt, lb, cb)):
                    hits[p][name] += hit
                frame_rows.append(row | {"runner_tracker": rt, "lane_blocker": lb, "cover_behind": cb})

        line_ids = [p for p, _ in members.most_common(cfg.backline.size)]
        coverers, holders = {}, []
        for p in line_ids:
            if p in pressers:
                continue
            kind = next((k for k in COVER_PRIORITY if hits[p][k] > n_valid / 2), None)
            if kind is None:
                holders.append(p)
            else:
                coverers[p] = (kind, refs[(p, kind)].most_common(1)[0][0])
        win_rows.append({
            "window_id": w.window_id, "n_backline_frames": n_valid,
            "backline_ids": line_ids, "n_backline_players": len(members),
            "presser_ids": list(pressers), "presser_fallback": presser_fallback,
            "coverer_ids": list(coverers), "coverer_types": [v[0] for v in coverers.values()],
            "coverer_refs": [v[1] for v in coverers.values()],
            "holder_ids": holders, "n_pressers": len(pressers), "n_coverers": len(coverers),
            "press_without_cover": len(coverers) == 0,
        })
    roles = windows.merge(pd.DataFrame(win_rows), on="window_id", how="left")
    return roles, pd.DataFrame(frame_rows)
