"""Detect the deepest N defending outfielders and their adjacent pairs per frame.
Coordinates are expected in the defending team's normalized frame."""
from pathlib import Path

import numpy as np
import pandas as pd

from .tracking import (load_tracking, normalise_direction, defending_team,
                       goalkeeper_ids, all_goalkeepers, attack_direction,
                       frame_rotation)

FRAME_KEYS = ("match_id", "period_id", "def_team", "frame_id")


def frame_keys(df: pd.DataFrame) -> list:
    """Return frame identifiers present in a table."""
    return [c for c in FRAME_KEYS if c in df.columns]


def defending_outfielders(tr_norm: pd.DataFrame, def_frames: pd.DataFrame,
                         gks: dict) -> pd.DataFrame:
    """Return defending outfielders with depth rank 0 as the deepest."""
    d = tr_norm.merge(def_frames, on=["frame_id", "period_id"], how="inner")
    d = d[d.team_id == d.def_team]

    d = d[~d.player_id.isin(all_goalkeepers(gks))]

    keys = frame_keys(d)
    d = d.sort_values(keys + ["xn", "player_id"])
    d["depth_rank"] = d.groupby(keys, sort=False).cumcount()
    return d


def defensive_line(tr_norm: pd.DataFrame, def_frames: pd.DataFrame,
                   gks: dict, n: int = 4) -> pd.DataFrame:
    """Select the N deepest defenders and assign their lateral line slots."""
    d = defending_outfielders(tr_norm, def_frames, gks)
    keys = frame_keys(d)
    line = d[d.depth_rank < n].copy()

    line = line.sort_values(keys + ["yn", "player_id"], kind="mergesort")
    line["slot"] = line.groupby(keys, sort=False).cumcount()

    keep = line.groupby(keys).slot.transform("size") == n
    return line[keep].reset_index(drop=True)


def adjacent_pairs(line: pd.DataFrame) -> pd.DataFrame:
    """Pair consecutive line slots and calculate their separation."""
    keys = frame_keys(line)
    ren = {c: c + "_a" for c in ("player_id", "xn", "yn", "slot", "depth_rank")}
    cols = keys + [c for c in ren if c in line.columns]
    a = line[cols].rename(columns=ren)
    b = line[cols].rename(columns={k: v.replace("_a", "_b") for k, v in ren.items()})
    b["slot_a"] = b.slot_b - 1

    p = a.merge(b[keys + ["slot_a", "slot_b", "player_id_b", "xn_b", "yn_b"]],
                on=keys + ["slot_a"], how="inner")
    p["pair_slot"] = p.slot_a.astype(str) + "-" + p.slot_b.astype(str)
    p["sep"] = np.hypot(p.xn_a - p.xn_b, p.yn_a - p.yn_b)
    return p[keys + ["pair_slot", "player_id_a", "player_id_b",
                     "xn_a", "yn_a", "xn_b", "yn_b", "sep"]]


def detect(match_dir, n: int = 4):
    """Load one match and return its line, adjacent pairs, and plot context."""
    tr = load_tracking(match_dir)
    gks = goalkeeper_ids(tr, match_dir)
    dirs = attack_direction(tr, gks)
    dfm = defending_team(tr, match_dir)
    trn = normalise_direction(tr, frame_rotation(dirs, dfm))
    line = defensive_line(trn, dfm, gks, n=n)
    line["match_id"] = Path(match_dir).name
    pairs = adjacent_pairs(line)
    return line, pairs, {"tracking": trn, "gks": gks, "dirs": dirs, "def_frames": dfm}


def membership_stability(line: pd.DataFrame, window_frames: int = 50) -> pd.DataFrame:
    """Summarize whether line membership stays fixed in full-length windows."""
    keys = [c for c in ("match_id", "period_id", "def_team") if c in line.columns]
    key = (line.sort_values(keys + ["frame_id", "slot"])
               .groupby(keys + ["frame_id"], sort=True)
               .player_id.apply(frozenset).reset_index(name="members"))
    key = key.sort_values(keys + ["frame_id"])

    brk = key.frame_id.diff() != 1
    for c in keys:
        brk |= key[c] != key[c].shift()
    key["run"] = brk.cumsum()
    key["blk"] = key.groupby("run").cumcount() // window_frames

    out = (key.groupby(["run", "blk"])
              .agg(n_frames=("members", "size"),
                   n_distinct=("members", "nunique"),
                   first_frame=("frame_id", "first"),
                   **{c: (c, "first") for c in keys})
              .reset_index())
    out["stable"] = out.n_distinct == 1
    return out[out.n_frames == window_frames]
