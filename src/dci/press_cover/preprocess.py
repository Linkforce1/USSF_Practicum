"""Load one match into the per-frame structures used by press detection.

Coordinates are normalised so the defending team on each frame defends the
goal at x = -pitch_length/2 (it attacks +x); "goal-side" is toward -x.
Velocities reuse dci.kinematics (Savitzky-Golay within contiguous runs).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import data_root, match_dirs
from ..preparation import prepare_match
from ..tracking import all_goalkeepers, load_ball, read_table
from . import schema

BACK_FIVE_LABELS = {"LWB", "RWB", "CB"}


def list_matches(root=None) -> list:
    """Match ids under the data root that have tracking and possession events."""
    return [d.name for d in match_dirs(root)
            if any((d / f"{schema.POSSESSIONS}.{ext}").exists() for ext in ("csv", "parquet"))]


def load_match(match_id, root=None) -> dict:
    """Raw event tables for one match; missing tables come back empty with a warning."""
    d = Path(root or data_root()) / str(match_id)
    out = {}
    for name, cols in ((schema.POSSESSIONS, schema.POSSESSION_COLS),
                       (schema.OFF_BALL_RUNS, schema.RUN_COLS),
                       (schema.PASSING_OPTIONS, schema.PASSING_OPTION_COLS)):
        df = read_table(d, name, cols)
        if df.empty:
            print(f"warning: {match_id} has no {name} rows")
        out[name] = df
    return out


@dataclass
class FrameArrays:
    """Dense (frame, player) arrays for fast per-frame geometry."""

    frame_ids: np.ndarray        # (F,)
    player_ids: np.ndarray       # (P,) str
    team_ids: np.ndarray         # (P,) float
    is_gk: np.ndarray            # (P,) bool
    x: np.ndarray                # (F, P) normalised, NaN when not on pitch
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    speed: np.ndarray
    velocity_valid: np.ndarray   # (F, P) bool

    def __post_init__(self):
        self.frame_index = {int(f): i for i, f in enumerate(self.frame_ids)}
        self.player_index = {p: j for j, p in enumerate(self.player_ids)}


@dataclass
class PressMatch:
    """Preprocessed match: frame table, back line, carrier, and dense arrays."""

    match_id: str
    frames: pd.DataFrame         # one row per frame with a known defending team
    backline: pd.DataFrame       # frame_id, player_id, position, slot (ascending yn)
    arrays: FrameArrays
    directions: pd.DataFrame     # per team/period attack_sign, maps back to raw coordinates


def _segments(frames: pd.DataFrame) -> pd.Series:
    """Number unbroken stretches: no frame jump, period change, or possession change."""
    brk = (frames.frame_id.diff() != 1) | (frames.period_id != frames.period_id.shift())
    brk |= frames.def_team != frames.def_team.shift()
    return brk.cumsum().astype(np.int64)


def _possession_carriers(possessions: pd.DataFrame) -> pd.DataFrame:
    """Expand possession events to one carrier row per frame."""
    p = possessions.dropna(subset=["frame_start", "frame_end", "player_id"])
    if p.empty:
        return pd.DataFrame(columns=["frame_id", "carrier_id", "carrier_team"])
    start = p.frame_start.to_numpy(np.int64)
    lengths = p.frame_end.to_numpy(np.int64) - start + 1
    keep = lengths > 0
    start, lengths, p = start[keep], lengths[keep], p[keep]
    offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return pd.DataFrame({
        "frame_id": np.repeat(start, lengths) + offsets,
        "carrier_id": np.repeat(p.player_id.astype(np.int64).astype(str).to_numpy(), lengths),
        "carrier_team": np.repeat(p.team_id.astype(float).to_numpy(), lengths),
    }).drop_duplicates("frame_id")


def _backline(state: pd.DataFrame, labels: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label-based back line per frame and the reason a frame is skipped."""
    d = state[(state.team_id == state.def_team) & state.position.isin(set(labels) | BACK_FIVE_LABELS)]
    target = sorted(labels)
    per = d.groupby("frame_id").position.agg(lambda s: sorted(s))
    reason = per.map(lambda s: "ok" if s == target
                     else "back_five" if BACK_FIVE_LABELS & set(s)
                     else "duplicate_label" if len(set(s)) < len(s)
                     else "missing_label")
    ok = reason.index[reason == "ok"]
    line = d[d.frame_id.isin(ok) & d.position.isin(labels)]
    line = line.sort_values(["frame_id", "yn", "player_id"], kind="mergesort").copy()
    line["slot"] = line.groupby("frame_id").cumcount()
    return (line[["frame_id", "player_id", "position", "slot"]].reset_index(drop=True),
            reason.rename("backline_reason").reset_index())


def _nearest_attacker(frames: pd.DataFrame, state: pd.DataFrame, max_dist: float) -> pd.DataFrame:
    """Attacking player nearest the ball when within max_dist (carrier fallback)."""
    a = state[state.team_id != state.def_team].merge(
        frames[["frame_id", "ball_xn", "ball_yn"]], on="frame_id")
    a = a[~a.is_gk]
    a["d"] = np.hypot(a.xn - a.ball_xn, a.yn - a.ball_yn)
    a = a.sort_values(["frame_id", "d"]).drop_duplicates("frame_id")
    a = a[a.d <= max_dist]
    return a[["frame_id", "player_id"]].rename(columns={"player_id": "fallback_id"})


def _arrays(state: pd.DataFrame, frame_ids: np.ndarray, gks: set) -> FrameArrays:
    """Pivot the long player-state table into dense (frame, player) arrays."""
    players = np.array(sorted(state.player_id.unique()))
    team_of = state.drop_duplicates("player_id").set_index("player_id").team_id
    fi = pd.Index(frame_ids).get_indexer(state.frame_id)
    pi = pd.Index(players).get_indexer(state.player_id)
    shape = (len(frame_ids), len(players))

    def dense(col, fill=np.nan, dtype=float):
        out = np.full(shape, fill, dtype=dtype)
        out[fi, pi] = state[col].to_numpy(dtype)
        return out

    return FrameArrays(
        frame_ids=frame_ids, player_ids=players,
        team_ids=team_of.reindex(players).to_numpy(float),
        is_gk=np.isin(players, list(gks)),
        x=dense("xn"), y=dense("yn"), vx=dense("vxn"), vy=dense("vyn"),
        speed=dense("speed"), velocity_valid=dense("velocity_valid", False, bool),
    )


def preprocess_match(match_id, cfg, root=None) -> PressMatch:
    """Load, normalise, and annotate one match for press detection."""
    match_dir = Path(root or data_root()) / str(match_id)
    prepared = prepare_match(
        match_dir,
        n=cfg.backline.size,
        fps=cfg.fps,
        smooth_window=cfg.preprocess.smoothing_window_frames,
    )
    gks = all_goalkeepers(prepared.goalkeepers)

    state = prepared.player_state()
    pos = read_table(match_dir, schema.TRACKING, schema.TRACKING_POSITION_COLS)
    pos = pos.assign(player_id=pos.player_id.astype(str)).drop_duplicates("player_id")
    state = state.merge(pos, on="player_id", how="left")
    state["is_gk"] = state.player_id.isin(gks)

    frames = prepared.defending_frames.sort_values("frame_id").reset_index(drop=True)
    teams = pd.unique(prepared.tracking.team_id.dropna())
    frames["att_team"] = frames.def_team.map({teams[0]: teams[1], teams[1]: teams[0]})
    frames = frames.merge(prepared.rotation, on="frame_id", how="left")
    frames["segment_id"] = _segments(frames)

    ball = load_ball(match_dir).merge(prepared.rotation, on="frame_id")
    ball["ball_xn"], ball["ball_yn"] = ball.ball_x * ball.attack_sign, ball.ball_y * ball.attack_sign
    frames = frames.merge(ball[["frame_id", "ball_xn", "ball_yn"]], on="frame_id", how="left")

    # Carrier: possession events first, nearest attacker within range as fallback.
    events = read_table(match_dir, schema.POSSESSIONS, schema.POSSESSION_COLS)
    poss = _possession_carriers(events)
    frames = frames.merge(poss, on="frame_id", how="left")
    team_mismatch = frames.carrier_id.notna() & (frames.carrier_team != frames.att_team)
    frames.loc[team_mismatch, "carrier_id"] = np.nan
    on_pitch = state.dropna(subset=["xn", "yn"])
    fb = _nearest_attacker(frames, on_pitch, cfg.preprocess.carrier_fallback_max_dist_m)
    frames = frames.merge(fb, on="frame_id", how="left")
    frames["carrier_source"] = np.where(frames.carrier_id.notna(), "possession",
                                        np.where(frames.fallback_id.notna(), "fallback", "none"))
    frames.loc[team_mismatch, "carrier_source"] = np.where(
        frames.loc[team_mismatch, "fallback_id"].notna(), "fallback", "team_mismatch")
    frames["carrier_id"] = frames.carrier_id.fillna(frames.fallback_id)
    present = set(on_pitch.player_id)
    frames.loc[~frames.carrier_id.isin(present), "carrier_id"] = np.nan
    frames = frames.drop(columns=["carrier_team", "fallback_id"])

    backline, reason = _backline(on_pitch, cfg.backline.labels)
    frames = frames.merge(reason, on="frame_id", how="left")
    frames["backline_reason"] = frames.backline_reason.fillna("missing_label")
    frames["backline_ok"] = frames.backline_reason.eq("ok")

    frames["match_id"] = str(match_id)
    arrays = _arrays(on_pitch, frames.frame_id.to_numpy(np.int64), gks)
    return PressMatch(match_id=str(match_id), frames=frames, backline=backline,
                      arrays=arrays, directions=prepared.directions)


def preprocess_summary(pm: PressMatch) -> dict:
    """Checkpoint figures: carrier coverage and back-line skips."""
    f = pm.frames
    out = {"match_id": pm.match_id, "n_frames": len(f),
           "carrier_known_share": float(f.carrier_id.notna().mean())}
    for src, share in f.carrier_source.value_counts(normalize=True).items():
        out[f"carrier_{src}_share"] = float(share)
    out["backline_ok_share"] = float(f.backline_ok.mean())
    for r, n in f.backline_reason.value_counts().items():
        out[f"skip_{r}_frames" if r != "ok" else "backline_ok_frames"] = int(n)
    out["eligible_share"] = float((f.backline_ok & f.carrier_id.notna()).mean())
    return out
