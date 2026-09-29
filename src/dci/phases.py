"""Construct and query defensive-phase intervals.
Phases are keyed by index, period, team, and phase type."""
from pathlib import Path

import numpy as np
import pandas as pd

PHASE_COLS = ("frame_start", "frame_end", "phase_index", "period", "team_id",
              "team_out_of_possession_phase_type", "team_in_possession_phase_type",
              "defensive_structure", "n_defensive_lines", "organised_defense")

PHASE_KEY = ["phase_index", "period", "team_id", "team_out_of_possession_phase_type"]


def _modal(s):
    """Return the deterministic modal non-null value."""
    s = s.dropna()
    return s.mode().iloc[0] if len(s) else None


def phase_intervals(match_dir) -> pd.DataFrame:
    """Aggregate possession rows into keyed phase intervals for one match."""
    from .tracking import read_table
    match_dir = Path(match_dir)
    pp = read_table(match_dir, "player_possessions", PHASE_COLS)
    pp = pp.dropna(subset=["frame_start", "frame_end", "phase_index"])

    agg = {"fs": ("frame_start", "min"), "fe": ("frame_end", "max")}
    for out, col in (("in_phase", "team_in_possession_phase_type"),
                     ("structure", "defensive_structure"),
                     ("n_lines", "n_defensive_lines"),
                     ("organised", "organised_defense")):
        if col in pp.columns:
            agg[out] = (col, _modal)

    ph = (pp.groupby(PHASE_KEY, dropna=False).agg(**agg).reset_index()
            .rename(columns={"team_id": "att_team",
                             "team_out_of_possession_phase_type": "phase"}))
    ph["match_id"] = match_dir.name
    ph["fs"] = ph.fs.astype(np.int64)
    ph["fe"] = ph.fe.astype(np.int64)
    if "structure" in ph.columns:
        ph["structure"] = ph.structure.map(
            lambda v: None if pd.isna(v) else str(int(v)) if isinstance(v, float) else str(v))
    return ph.sort_values(["fs", "fe", "att_team"]).reset_index(drop=True)


def _non_overlapping(sub: pd.DataFrame) -> pd.DataFrame:
    """Remove overlapping intervals so they can form an IntervalIndex."""
    sub = sub.sort_values(["fs", "fe"])
    keep, last = np.ones(len(sub), bool), -1
    for i, (a, b) in enumerate(zip(sub.fs.values, sub.fe.values)):
        if a <= last:
            keep[i] = False
        else:
            last = b
    return sub[keep]


def defending_intervals(ph: pd.DataFrame, def_team) -> pd.DataFrame:
    """Return non-overlapping intervals in which a team is defending."""
    return _non_overlapping(ph[ph.att_team != def_team])


def phase_at(ph: pd.DataFrame, frame_id: int, def_team=None):
    """Return the phase interval containing a frame, optionally for one defender."""
    sub = ph if def_team is None else ph[ph.att_team != def_team]
    hit = sub[(sub.fs <= frame_id) & (sub.fe >= frame_id)].sort_values("fs")
    if not len(hit):
        return None, None, None
    r = hit.iloc[0]
    return int(r.fs), int(r.fe), r.phase
