"""Defensive-phase intervals -- constructed in exactly ONE place.

`phase_index` is not a unique key: 2,604 of 83,705 phases (3.11%, across all 213
matches) carry more than one team or phase type, so grouping on it alone and
taking the first label mislabels windows. The key is
(phase_index, period, team_id, phase_type).

This module exists because that defect was first fixed only inside the Phase 1
notebook, while `animate.possession_span` kept its own `phase_index`-only copy --
so the animation utility silently retained the bug the notebook had repaired.
Every consumer now calls in here.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PHASE_COLS = ("frame_start", "frame_end", "phase_index", "period", "team_id",
              "team_out_of_possession_phase_type", "team_in_possession_phase_type",
              "defensive_structure", "n_defensive_lines", "organised_defense")

PHASE_KEY = ["phase_index", "period", "team_id", "team_out_of_possession_phase_type"]


def _modal(s):
    """Most common non-null value, deterministic (mode() returns sorted values)."""
    s = s.dropna()
    return s.mode().iloc[0] if len(s) else None


def phase_intervals(match_dir) -> pd.DataFrame:
    """Phase spans for one match, keyed by possessing team AND phase type.

    Columns: match_id, phase_index, period, att_team, phase, in_phase, fs, fe,
    structure, n_lines, organised. `att_team` is the team IN possession, so the
    DEFENDING team is the other one -- filter with `ph.att_team != def_team`.
    `structure` / `n_lines` are the modal `defensive_structure` /
    `n_defensive_lines` in the phase (both ~45% populated; None where absent) and
    exist so an audit can sample back-three and back-four phases separately.
    """
    match_dir = Path(match_dir)
    pp = pd.read_csv(match_dir / "player_possessions.csv", low_memory=False,
                     usecols=lambda c: c in PHASE_COLS)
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
        # read as a float ('442' -> 442.0); a formation is a label, not a number
        ph["structure"] = ph.structure.map(
            lambda v: None if pd.isna(v) else str(int(v)) if isinstance(v, float) else str(v))
    return ph.sort_values(["fs", "fe", "att_team"]).reset_index(drop=True)


def _non_overlapping(sub: pd.DataFrame) -> pd.DataFrame:
    """Drop intervals that start inside a kept one, so IntervalIndex is usable."""
    sub = sub.sort_values(["fs", "fe"])
    keep, last = np.ones(len(sub), bool), -1
    for i, (a, b) in enumerate(zip(sub.fs.values, sub.fe.values)):
        if a <= last:
            keep[i] = False
        else:
            last = b
    return sub[keep]


def defending_intervals(ph: pd.DataFrame, def_team) -> pd.DataFrame:
    """The phases in which `def_team` is the team OUT of possession, de-overlapped."""
    return _non_overlapping(ph[ph.att_team != def_team])


def label_blocks(st: pd.DataFrame, ph: pd.DataFrame) -> pd.DataFrame:
    """Label each stability window with the phase it sits in.

    Adds `phase`, `structure`, `n_lines` and `within_one_phase` -- the last is
    True only when the window's first AND last frame fall in the same phase
    interval. A window with no interval covering its first frame gets phase None:
    those are unlabelled, NOT unlabelled-and-contained, which is the distinction
    the 57.3% figure originally blurred.
    """
    out = []
    for dt, grp in st.groupby("def_team"):
        sub = defending_intervals(ph, dt)
        g = grp.copy()
        if not len(sub):
            g["phase"] = None
            g["structure"] = None
            g["n_lines"] = None
            g["within_one_phase"] = False
            out.append(g)
            continue
        iv = pd.IntervalIndex.from_arrays(sub.fs.values, sub.fe.values, closed="both")
        i0 = iv.get_indexer(g.first_frame.values)
        i1 = iv.get_indexer(g.first_frame.values + g.n_frames.values - 1)
        hit = i0 >= 0
        safe = np.clip(i0, 0, None)
        for col, src in (("phase", "phase"), ("structure", "structure"),
                         ("n_lines", "n_lines")):
            vals = sub[src].values[safe] if src in sub.columns else None
            g[col] = np.where(hit, vals, None) if vals is not None else None
        g["within_one_phase"] = hit & (i0 == i1)
        out.append(g)
    return pd.concat(out)


def containment_summary(blocks: pd.DataFrame) -> dict:
    """Honest denominators for phase containment.

    `within_of_labelled` is the number quoted as 57.3%; it conditions on a window
    having received a phase label at all. `within_overall` is the share of ALL
    windows that are both labelled and contained, which is the figure Phase 3's
    eligibility funnel actually needs.
    """
    n = len(blocks)
    lab = blocks.phase.notna()
    return {"windows": n,
            "labelled": int(lab.sum()),
            "frac_labelled": float(lab.mean()) if n else float("nan"),
            "within_of_labelled": float(blocks.loc[lab, "within_one_phase"].mean())
                                  if lab.any() else float("nan"),
            "within_overall": float((lab & blocks.within_one_phase).mean())
                              if n else float("nan")}


def phase_at(ph: pd.DataFrame, frame_id: int, def_team=None):
    """The phase interval containing `frame_id` -> (fs, fe, phase).

    With `def_team` given, only phases where that team is defending are eligible,
    which is the correct restriction: both teams have a phase covering any given
    frame. Returns (None, None, None) when nothing covers the frame.
    """
    sub = ph if def_team is None else ph[ph.att_team != def_team]
    hit = sub[(sub.fs <= frame_id) & (sub.fe >= frame_id)].sort_values("fs")
    if not len(hit):
        return None, None, None
    r = hit.iloc[0]
    return int(r.fs), int(r.fe), r.phase
