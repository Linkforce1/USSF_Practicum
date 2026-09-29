"""Steps 1-2 of the contextual split-threat layer: which attackers threaten
the defensive line, frame by frame, and where each defender's goal-side
target sits.

* Runners come from SkillCorner ``off_ball_runs`` (one row per event-frame),
  kept as *relevant* only when tracking shows them within
  ``RUNNER_MAX_DEPTH_FROM_LINE`` of the line's depth and moving toward the
  defending goal faster than ``RUNNER_MIN_GOALWARD_SPEED``.
* The carrier is taken per frame from ``player_possessions`` -- never from the
  run event's ``player_in_possession_id``, which is only the carrier at the
  run's start.  Frames covered by no possession are ball-in-flight / loose.
  A carrier is relevant only within ``CARRIER_MAX_DIST_TO_LINE`` of the
  nearest line defender.
* Every threat gets a goal-side target: its position projected
  ``PROJECTION_HORIZON_S`` ahead, then ``GOAL_SIDE_OFFSET`` metres toward the
  defending goal centre (clamped to the goal centre when closer than that).

Targets are stored at the frame they are computed (the reaction frame ``s``);
the ``t = s + REACTION_DELAY_FRAMES`` lag is applied downstream, so assignment
and scoring read the same target.

Coordinates are the pipeline's normalised frame: defending team attacks +x,
own goal at ``x = -PITCH_HALF_LENGTH``.  Nothing here filters rows away --
relevance is a column with a ``reason`` for every non-relevant row.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import split_config as C
from .adjacency import defensive_line
from .kinematics import player_velocity, rotate_velocity, velocity_quality
from .tracking import (attack_direction, defending_team, frame_rotation,
                       goalkeeper_ids, load_tracking, normalise_direction,
                       read_table)

KEYS = ["match_id", "period_id", "frame_id"]
RUN_COLS = ("event_id", "frame_start", "frame_end", "period", "player_id",
            "team_id", "event_subtype", "phase_index")
POSS_COLS = ("event_id", "frame_start", "frame_end", "period", "player_id",
             "team_id")


# --------------------------------------------------------------------------
# Event expansion
# --------------------------------------------------------------------------
def _pid(s: pd.Series) -> pd.Series:
    """Event player ids -> the tracking string form ('161698')."""
    return pd.to_numeric(s, errors="coerce").astype("Int64").astype(str)


def expand_intervals(ev: pd.DataFrame, cols: list) -> pd.DataFrame:
    """One row per frame from frame_start through frame_end inclusive."""
    ev = ev.copy()
    for c in ("frame_start", "frame_end", "period"):
        ev[c] = pd.to_numeric(ev[c], errors="coerce")
    ev = ev.dropna(subset=["frame_start", "frame_end", "period"])
    ev = ev[ev.frame_end >= ev.frame_start].reset_index(drop=True)
    fs = ev.frame_start.to_numpy(np.int64)
    n = ev.frame_end.to_numpy(np.int64) - fs + 1
    offsets = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    out = ev.loc[np.repeat(ev.index.to_numpy(), n), cols].reset_index(drop=True)
    out["frame_id"] = np.repeat(fs, n) + offsets
    out["period_id"] = np.repeat(ev.period.to_numpy(np.int64), n)
    return out


def run_frames(match_dir) -> pd.DataFrame:
    """Off-ball runs expanded to one row per event-frame."""
    match_dir = Path(match_dir)
    r = read_table(match_dir, "off_ball_runs", RUN_COLS)
    if r.empty:
        return pd.DataFrame(columns=KEYS + ["run_event_id", "runner_id",
                                           "run_team_id", "run_subtype"])
    r = r.rename(columns={"event_id": "run_event_id", "team_id": "run_team_id",
                          "event_subtype": "run_subtype"})
    r["runner_id"] = _pid(r.player_id)
    out = expand_intervals(r, ["run_event_id", "runner_id", "run_team_id",
                               "run_subtype"])
    out["match_id"] = match_dir.name
    return out


def carrier_frames(match_dir) -> pd.DataFrame:
    """Per-frame ball carrier from player_possessions.

    Frames claimed by two different possessions are ambiguous and dropped,
    so they read as 'no carrier' (never a split frame).
    """
    match_dir = Path(match_dir)
    p = read_table(match_dir, "player_possessions", POSS_COLS)
    cols = KEYS + ["carrier_id", "carrier_team_id", "possession_event_id"]
    if p.empty:
        return pd.DataFrame(columns=cols)
    p = p.rename(columns={"event_id": "possession_event_id",
                          "team_id": "carrier_team_id"})
    p["carrier_id"] = _pid(p.player_id)
    out = expand_intervals(p, ["carrier_id", "carrier_team_id",
                               "possession_event_id"])
    out["match_id"] = match_dir.name
    n = out.groupby(["period_id", "frame_id"]).carrier_id.transform("nunique")
    out = out[n.eq(1)].drop_duplicates(["period_id", "frame_id"])
    return out[cols].reset_index(drop=True)


def frame_clock_audit(match_dir) -> pd.DataFrame:
    """Share of event frame_start/frame_end present in tracking (same period)."""
    match_dir = Path(match_dir)
    tr = read_table(match_dir, "tracking", ("frame_id", "period_id"))
    tr = tr.apply(pd.to_numeric, errors="coerce").dropna().astype(np.int64)
    tf = pd.MultiIndex.from_frame(tr.drop_duplicates()[["period_id", "frame_id"]])
    frames_any = set(tr.frame_id.unique())
    rows = []
    for name in ("off_ball_runs", "player_possessions"):
        raw = read_table(match_dir, name, ("frame_start", "frame_end", "period"))
        ev = raw.apply(pd.to_numeric, errors="coerce")
        # Malformed rows (missing or non-numeric frame/period) stay in the
        # denominator and count as NOT found -- never silently dropped.
        malformed = ev[["frame_start", "frame_end", "period"]].isna().any(axis=1)
        row = {"match_id": match_dir.name, "table": name, "n_events": len(ev),
               "n_malformed": int(malformed.sum())}
        good = ev[~malformed].astype(np.int64)
        for end in ("frame_start", "frame_end"):
            hit_any = pd.Series(False, index=ev.index)
            hit_per = pd.Series(False, index=ev.index)
            hit_any[good.index] = good[end].isin(frames_any).to_numpy()
            hit_per[good.index] = pd.MultiIndex.from_arrays(
                [good.period, good[end]]).isin(tf)
            row[f"{end}_in_tracking"] = float(hit_any.mean()) if len(ev) else np.nan
            row[f"{end}_same_period"] = float(hit_per.mean()) if len(ev) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def goal_side_target(x, y, vx, vy, horizon=C.PROJECTION_HORIZON_S,
                     offset=C.GOAL_SIDE_OFFSET,
                     goal=(-C.PITCH_HALF_LENGTH, C.GOAL_Y)):
    """Goal-side target z_k: project the threat forward, step toward goal.

    Returns (zx, zy); NaN wherever position or velocity is missing.  If the
    projected threat is within ``offset`` of the goal centre the target is the
    goal centre itself, so it never lands behind the goal line.
    """
    x, y, vx, vy = (np.asarray(a, float) for a in (x, y, vx, vy))
    px, py = x + horizon * vx, y + horizon * vy
    dx, dy = goal[0] - px, goal[1] - py
    d = np.hypot(dx, dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        zx = px + offset * dx / d
        zy = py + offset * dy / d
    near = d <= offset
    zx = np.where(near, goal[0], zx)
    zy = np.where(near, goal[1], zy)
    return zx, zy


# --------------------------------------------------------------------------
# Match preparation (same functions and order as windows.line_with_velocity,
# but keeps every player's velocity -- attackers are needed here)
# --------------------------------------------------------------------------
def prepare_match(match_dir, n: int = 4):
    """Return (state, line): all players' normalised position + velocity per
    defending frame, and the detected back line."""
    match_dir = Path(match_dir)
    name = match_dir.name
    tr = load_tracking(match_dir)
    gks = goalkeeper_ids(tr, match_dir)
    dirs = attack_direction(tr, gks)
    def_frames = defending_team(tr, match_dir)
    rot = frame_rotation(dirs, def_frames)
    trn = normalise_direction(tr, rot)
    line = defensive_line(trn, def_frames, gks, n=n)
    line["match_id"] = name
    vel = rotate_velocity(velocity_quality(player_velocity(tr)),
                          rot.assign(match_id=name))
    state = trn.merge(def_frames, on=["frame_id", "period_id"], how="inner")
    state = state.merge(
        vel[["match_id", "frame_id", "player_id", "vxn", "vyn", "speed",
             "velocity_valid"]],
        on=["match_id", "frame_id", "player_id"], how="left")
    state["velocity_valid"] = state.velocity_valid.astype("boolean").fillna(False).astype(bool)
    keep = KEYS + ["def_team", "player_id", "team_id", "xn", "yn", "vxn",
                   "vyn", "speed", "velocity_valid"]
    return state[keep], line


# --------------------------------------------------------------------------
# Threat table
# --------------------------------------------------------------------------
def _nearest_line_distance(rows: pd.DataFrame, line: pd.DataFrame) -> pd.Series:
    """Distance from each row's (xn, yn) to the nearest line defender."""
    r = rows[KEYS + ["xn", "yn"]].reset_index().rename(columns={"index": "_r"})
    m = r.merge(line[KEYS + ["xn", "yn"]].rename(columns={"xn": "lx", "yn": "ly"}),
                on=KEYS, how="inner")
    m["d"] = np.hypot(m.xn - m.lx, m.yn - m.ly)
    return m.groupby("_r").d.min().reindex(rows.index)


def threat_frames(state: pd.DataFrame, line: pd.DataFrame,
                  runs: pd.DataFrame, carriers: pd.DataFrame) -> pd.DataFrame:
    """One row per (frame, threat), carriers and runners, with relevance.

    ``reason`` is '' for relevant rows, otherwise the first failed check.
    """
    ctx = state[KEYS + ["def_team"]].drop_duplicates(KEYS)
    ctx = ctx.merge(carriers[KEYS + ["carrier_id", "carrier_team_id"]],
                    on=KEYS, how="left")
    ctx["ball_in_flight"] = ctx.carrier_id.isna()

    att = state[state.team_id.astype(float) != state.def_team.astype(float)]
    att = att[KEYS + ["player_id", "xn", "yn", "vxn", "vyn", "velocity_valid"]]

    # Carrier rows: every frame with a carrier.
    car = ctx[ctx.carrier_id.notna()].copy()
    car["threat_id"] = car.carrier_id
    car["threat_type"] = "carrier"
    car["threat_team_id"] = car.carrier_team_id

    # Runner rows: every run event-frame inside a defending frame.
    run = runs.merge(ctx, on=KEYS, how="inner")
    run["threat_id"] = run.runner_id
    run["threat_type"] = "runner"
    run["threat_team_id"] = run.run_team_id
    # A runner who has received the ball is the carrier, not a second threat.
    run = run[run.runner_id != run.carrier_id]

    # One runner can sit in several overlapping run events on the same frame.
    # Keep ONE threat row but every event id and subtype (pipe-joined, sorted),
    # so validation can join each event's SkillCorner attributes later.
    base = KEYS + ["def_team", "threat_id", "threat_type", "threat_team_id",
                   "carrier_id", "ball_in_flight"]
    join = lambda s: "|".join(sorted(pd.unique(s.dropna().astype(str))))
    run = (run.groupby(KEYS + ["threat_id"], sort=False, dropna=False)
              .agg(**{c: (c, "first") for c in base if c not in KEYS + ["threat_id"]},
                   run_event_ids=("run_event_id", join),
                   run_subtypes=("run_subtype", join),
                   n_run_events=("run_event_id", "size"))
              .reset_index())
    car["run_event_ids"] = pd.NA
    car["run_subtypes"] = pd.NA
    car["n_run_events"] = 0
    cols = base + ["run_event_ids", "run_subtypes", "n_run_events"]
    th = pd.concat([car[cols], run[cols]], ignore_index=True)

    th = th.merge(att.rename(columns={"player_id": "threat_id"}),
                  on=KEYS + ["threat_id"], how="left")
    th["velocity_valid"] = th.velocity_valid.astype("boolean").fillna(False).astype(bool)

    ls = line.groupby(KEYS).agg(line_depth=("xn", "mean"),
                                line_n=("player_id", "size")).reset_index()
    th = th.merge(ls, on=KEYS, how="left")
    th["depth_to_line"] = th.xn - th.line_depth
    th["goalward_speed"] = -th.vxn
    th["dist_to_line"] = _nearest_line_distance(th, line)

    th["target_x"], th["target_y"] = goal_side_target(th.xn, th.yn, th.vxn, th.vyn)
    th["target_valid"] = (th.velocity_valid & np.isfinite(th.target_x)
                          & np.isfinite(th.target_y))

    is_run = th.threat_type.eq("runner")
    attacking = th.threat_team_id.astype(float) != th.def_team.astype(float)
    tracked = th.xn.notna() & th.yn.notna()
    has_line = th.line_depth.notna()
    checks = [
        (~attacking, "threat is on the defending team"),
        (~tracked, "threat not tracked"),
        (~has_line, "no detected line"),
        (is_run & ~th.velocity_valid, "runner velocity invalid"),
        (is_run & (th.depth_to_line.abs() > C.RUNNER_MAX_DEPTH_FROM_LINE),
         "runner too far from line depth"),
        (is_run & ~(th.goalward_speed > C.RUNNER_MIN_GOALWARD_SPEED),
         "runner not moving goalward"),
        (~is_run & ~(th.dist_to_line <= C.CARRIER_MAX_DIST_TO_LINE),
         "carrier too far from line"),
    ]
    th["reason"] = np.select([c.to_numpy(bool) for c, _ in checks],
                             [r for _, r in checks], default="")
    th["relevant"] = th.reason.eq("")
    return th


def build_match_threats(match_dir, prepared=None) -> pd.DataFrame:
    """Threat table for one match (see :func:`threat_frames`)."""
    match_dir = Path(match_dir)
    state, line = prepare_match(match_dir) if prepared is None else prepared
    return threat_frames(state, line, run_frames(match_dir),
                         carrier_frames(match_dir))


# --------------------------------------------------------------------------
# Match-partitioned Parquet I/O (shared by assignment.py and split.py)
# --------------------------------------------------------------------------
def write_match_partition(df: pd.DataFrame, root, match_id) -> Path:
    """Write one match to <root>/match_id=<id>/part-0.parquet (overwrites)."""
    path = Path(root) / f"match_id={match_id}"
    path.mkdir(parents=True, exist_ok=True)
    out = path / "part-0.parquet"
    df.drop(columns=["match_id"], errors="ignore").to_parquet(out, index=False)
    return out


def read_match_partitions(root, match_ids=None) -> pd.DataFrame:
    """Read selected matches (all when ``match_ids`` is None)."""
    root = Path(root)
    ids = ([p.name.split("=", 1)[1] for p in sorted(root.glob("match_id=*"))]
           if match_ids is None else [str(m) for m in match_ids])
    parts = []
    for m in ids:
        f = root / f"match_id={m}" / "part-0.parquet"
        if f.exists():
            parts.append(pd.read_parquet(f).assign(match_id=m))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
