"""Deep-N adjacency detection.

The defensive line is not classified, it is located. Per frame we take the N
deepest outfield players of the DEFENDING team and order them across the pitch;
adjacency falls out of that ordering. No position label or formation enters the
selection, which is what lets it cope with a team listed as a back four that
defends as a three -- Akshay's note. (Labels are used in one place only, to help
identify goalkeepers for exclusion, alongside a geometric test that does not need
them -- see tracking.goalkeeper_ids.)

Definitions, in the normalised frame produced by tracking.normalise_direction:
  deeper      = smaller xn (own goal sits at -xn)
  right->left = increasing yn (viewed in the team's attacking direction)

Frame keys: `frame_id` is unique only WITHIN a match. Anything that groups or
joins frames therefore keys on every identifier present -- match_id, period_id,
def_team, frame_id -- so that concatenating two matches cannot silently pair a
defender with an opponent from the other match.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .tracking import (load_tracking, normalise_direction, defending_team,
                       goalkeeper_ids, all_goalkeepers, attack_direction,
                       frame_rotation)

# every identifier that, together, names one frame of one match
FRAME_KEYS = ("match_id", "period_id", "def_team", "frame_id")


def frame_keys(df: pd.DataFrame) -> list:
    """Those of FRAME_KEYS actually present on `df`, in canonical order."""
    return [c for c in FRAME_KEYS if c in df.columns]


def defending_outfielders(tr_norm: pd.DataFrame, def_frames: pd.DataFrame,
                         gks: dict) -> pd.DataFrame:
    """EVERY tracked outfielder of the defending team, depth-ranked per frame.

    depth_rank 0 is the deepest. Separated out from defensive_line so that an
    audit can ask about the players the line rule just missed -- the depth gap
    between the last selected player and the first excluded one is what makes a
    frame ambiguous -- without re-deriving the selection.

    `player_id` is the sort tie-break, so two players on an identical xn always
    rank the same way between runs.
    """
    d = tr_norm.merge(def_frames, on=["frame_id", "period_id"], how="inner")
    d = d[d.team_id == d.def_team]

    # exclude every goalkeeper the match used, not just the starter
    d = d[~d.player_id.isin(all_goalkeepers(gks))]

    keys = frame_keys(d)
    d = d.sort_values(keys + ["xn", "player_id"], kind="mergesort")
    d["depth_rank"] = d.groupby(keys, sort=False).cumcount()
    return d


def defensive_line(tr_norm: pd.DataFrame, def_frames: pd.DataFrame,
                   gks: dict, n: int = 4) -> pd.DataFrame:
    """The N deepest outfielders of the defending team, per frame, ordered by yn.

    Returns long form, one row per (frame, line slot):
      match_id, frame_id, period_id, def_team, player_id, xn, yn, depth_rank, slot
    where depth_rank 0 is the deepest player and slot 0 is the defending team's
    rightmost selected player (viewed in its attacking direction).
    """
    d = defending_outfielders(tr_norm, def_frames, gks)
    keys = frame_keys(d)
    line = d[d.depth_rank < n].copy()

    # order the selected group across the pitch; player_id breaks exact yn ties
    line = line.sort_values(keys + ["yn", "player_id"], kind="mergesort")
    line["slot"] = line.groupby(keys, sort=False).cumcount()

    # frames where fewer than n outfielders were tracked are not a line
    keep = line.groupby(keys).slot.transform("size") == n
    return line[keep].reset_index(drop=True)


def adjacent_pairs(line: pd.DataFrame) -> pd.DataFrame:
    """Consecutive slots in the ordered line -> adjacent pairs.

    One row per (frame, pair): slot_a/slot_b, the two player ids, and their
    separation in metres. match_id is carried through and joined on.

    Joining on `frame_id` and `slot` alone was a defect: two matches share frame
    ids, so a concatenated frame produced cross-match pairs (12 rows where 6 were
    expected in the synthetic check) and the output dropped match_id, which made
    the corruption invisible downstream.
    """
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
    """Convenience: load a match and return (line, pairs, context).

    context carries the pieces the notebook needs for validation and plotting.
    """
    tr = load_tracking(match_dir)
    gks = goalkeeper_ids(tr, match_dir)
    dirs = attack_direction(tr, gks)
    dfm = defending_team(tr)
    trn = normalise_direction(tr, frame_rotation(dirs, dfm))
    line = defensive_line(trn, dfm, gks, n=n)
    line["match_id"] = Path(match_dir).name
    pairs = adjacent_pairs(line)
    return line, pairs, {"tracking": trn, "gks": gks, "dirs": dirs, "def_frames": dfm}


def membership_stability(line: pd.DataFrame, window_frames: int = 50) -> pd.DataFrame:
    """How often the same N players hold the line across a window.

    A run must break on a change of MATCH, PERIOD or DEFENDING TEAM as well as on
    a frame-id gap. Breaking only on frame gaps lets a window span a turnover and
    compare one team's back four against the opposition's, counting an
    unavoidable change as instability -- which understated 5s stability as 37.6%.
    """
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
