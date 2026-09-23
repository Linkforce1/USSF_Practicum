"""Build the pair-frame substrate the coordination metrics are computed from.

One row per defending-line player pair per frame. Velocities are carried in
three reference frames: absolute (rotated into the defending team's
direction), relative to the line centroid, and relative to the defending
outfield centroid. Nothing here screens frames -- eligibility is recorded as
columns so any screen can be undone downstream.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .adjacency import defending_outfielders, defensive_line, frame_keys
from .kinematics import player_velocity, rotate_velocity, velocity_quality
from .tracking import (attack_direction, defending_team, frame_rotation,
                       goalkeeper_ids, load_tracking, normalise_direction)

VARIANTS = ("abs", "rel_line", "rel_team")
REFERENCES = ("line", "team")
VEL_COLS = ("vxn", "vyn", "speed", "velocity_valid", "velocity_anomaly")
JOIN_COLS = ("match_id", "frame_id", "player_id")

BIN_WIDTH = 0.05
MAX_SEP = 60.0


def centroid_velocity(vel: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Return the mean velocity of a player set per frame."""
    keys = frame_keys(vel)
    g = vel.groupby(keys, sort=False)
    out = g.agg(**{f"c{prefix}_vxn": ("vxn", "mean"),
                   f"c{prefix}_vyn": ("vyn", "mean"),
                   f"n_{prefix}": ("player_id", "size"),
                   f"n_{prefix}_velocity": ("vxn", "count")})
    return out.reset_index()


def member_frames(line_vel: pd.DataFrame, team_vel: pd.DataFrame) -> pd.DataFrame:
    """Add centroid-relative velocities to each defensive-line member."""
    keys = frame_keys(line_vel)
    out = line_vel.copy()
    for ref, src in (("line", line_vel), ("team", team_vel)):
        out = out.merge(centroid_velocity(src, ref), on=keys, how="left",
                        validate="many_to_one")
    out["vxn_abs"], out["vyn_abs"] = out.vxn, out.vyn
    for ref in REFERENCES:
        out[f"vxn_rel_{ref}"] = out.vxn - out[f"c{ref}_vxn"]
        out[f"vyn_rel_{ref}"] = out.vyn - out[f"c{ref}_vyn"]
    for variant in VARIANTS:
        out[f"speed_{variant}"] = np.hypot(out[f"vxn_{variant}"],
                                           out[f"vyn_{variant}"])
    return out


def all_pairs(members: pd.DataFrame, value_cols=()) -> pd.DataFrame:
    """Pair every two line slots within a frame, keeping slot_a < slot_b."""
    keys = frame_keys(members)
    carry = ["slot", "player_id", *value_cols]
    cols = keys + carry
    a = members[cols].rename(columns={c: f"{c}_a" for c in carry})
    b = members[cols].rename(columns={c: f"{c}_b" for c in carry})
    p = a.merge(b, on=keys, how="inner")
    p = p[p.slot_a < p.slot_b].reset_index(drop=True)
    p["pair_slot"] = p.slot_a.astype(str) + "-" + p.slot_b.astype(str)
    p["adjacent"] = (p.slot_b - p.slot_a).eq(1)
    return p


def _agreement(p: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Add directional and speed agreement for one velocity reference frame."""
    sa, sb = p[f"speed_{variant}_a"], p[f"speed_{variant}_b"]
    dot = (p[f"vxn_{variant}_a"] * p[f"vxn_{variant}_b"]
           + p[f"vyn_{variant}_a"] * p[f"vyn_{variant}_b"])
    denom = (sa * sb).replace(0.0, np.nan)
    p[f"cos_{variant}"] = (dot / denom).clip(-1.0, 1.0)
    fast = np.maximum(sa, sb).replace(0.0, np.nan)
    p[f"min_speed_{variant}"] = np.minimum(sa, sb)
    p[f"ratio_{variant}"] = p[f"min_speed_{variant}"] / fast
    return p


def pair_frames(members: pd.DataFrame) -> pd.DataFrame:
    """Build the pair-frame table: agreement, separation, quality columns."""
    value_cols = ["xn", "yn", "velocity_valid", "velocity_anomaly"]
    for variant in VARIANTS:
        value_cols += [f"vxn_{variant}", f"vyn_{variant}", f"speed_{variant}"]
    p = all_pairs(members, value_cols)

    p["sep"] = np.hypot(p.xn_a - p.xn_b, p.yn_a - p.yn_b)
    p["sep_depth"] = p.xn_a - p.xn_b
    p["sep_lateral"] = (p.yn_b - p.yn_a).abs()
    for variant in VARIANTS:
        p = _agreement(p, variant)
    p["pair_velocity_valid"] = (p.velocity_valid_a.eq(True)
                                & p.velocity_valid_b.eq(True))
    p["pair_velocity_anomaly"] = (p.velocity_anomaly_a.eq(True)
                                  | p.velocity_anomaly_b.eq(True))
    drop = [f"{axis}_rel_{ref}_{side}"
            for axis in ("vxn", "vyn") for ref in REFERENCES
            for side in ("a", "b")]
    return p.drop(columns=drop)


def build_match_pair_frames(match_dir, n: int = 4) -> pd.DataFrame:
    """Build the pair-frame substrate for one match."""
    match_dir = Path(match_dir)
    tr = load_tracking(match_dir)
    gks = goalkeeper_ids(tr, match_dir)
    dirs = attack_direction(tr, gks)
    def_frames = defending_team(tr, match_dir)
    rot = frame_rotation(dirs, def_frames)
    tr_norm = normalise_direction(tr, rot)

    line = defensive_line(tr_norm, def_frames, gks, n=n)
    outfield = defending_outfielders(tr_norm, def_frames, gks)
    line["match_id"] = outfield["match_id"] = match_dir.name

    quality = velocity_quality(player_velocity(tr))
    vel = rotate_velocity(quality, rot.assign(match_id=match_dir.name))
    vel = vel[list(JOIN_COLS) + list(VEL_COLS)]
    join = list(JOIN_COLS)
    line_vel = line.merge(vel, on=join, how="left", validate="one_to_one")
    team_vel = outfield.merge(vel, on=join, how="left", validate="one_to_one")
    return pair_frames(member_frames(line_vel, team_vel))


def spacing_histogram(pf: pd.DataFrame, bin_width: float = BIN_WIDTH,
                      max_sep: float = MAX_SEP,
                      keys=("match_id", "def_team", "pair_slot")) -> pd.DataFrame:
    """Bin pair separations so quantiles pool exactly across matches."""
    keys = list(keys)
    top = int(round(max_sep / bin_width)) - 1
    binned = np.floor(pf.sep / bin_width).clip(0, top)
    d = pf[keys].assign(sep_bin=binned.astype("int32"))
    out = d.value_counts(keys + ["sep_bin"]).rename("n").reset_index()
    out["sep_mid"] = (out.sep_bin + 0.5) * bin_width
    return out.sort_values(keys + ["sep_bin"]).reset_index(drop=True)


def _weighted_quantile(mid: np.ndarray, cum: np.ndarray, n: int,
                       q: float) -> float:
    """Return the binned quantile: first bin whose cumulative count passes q."""
    return float(mid[np.searchsorted(cum, q * n, side="left")])


def pooled_spacing(hist: pd.DataFrame,
                   keys=("def_team", "pair_slot")) -> pd.DataFrame:
    """Return resting length and dispersion per group from binned counts."""
    keys = list(keys)
    rows = []
    for name, g in hist.groupby(keys, sort=True):
        g = g.groupby("sep_bin", as_index=False).agg(n=("n", "sum"),
                                                     sep_mid=("sep_mid", "first"))
        g = g.sort_values("sep_bin")
        mid, counts = g.sep_mid.to_numpy(float), g.n.to_numpy(float)
        n = counts.sum()
        cum = counts.cumsum()
        mean = float((mid * counts).sum() / n)
        var = float((counts * (mid - mean) ** 2).sum() / n)
        row = dict(zip(keys, name if isinstance(name, tuple) else (name,)))
        row.update({
            "n_pair_frames": int(n),
            "L": _weighted_quantile(mid, cum, n, 0.50),
            "p10": _weighted_quantile(mid, cum, n, 0.10),
            "p25": _weighted_quantile(mid, cum, n, 0.25),
            "p75": _weighted_quantile(mid, cum, n, 0.75),
            "p90": _weighted_quantile(mid, cum, n, 0.90),
            "mean": mean,
            "sd": var ** 0.5,
        })
        row["iqr"] = row["p75"] - row["p25"]
        rows.append(row)
    return pd.DataFrame(rows)
