"""Phase 5: spatial stability (tension) rate between adjacent defenders.

Implements the spatial-tension definition from the research proposal:
each of the 3 adjacent-pair distances among the back four (the same pairs as
sync rate: LB-LCB, LCB-RCB, RCB-RB) has a "resting
length" (its median distance over eligible, settled-defensive frames).
Tension is the pair's deviation from that resting length, normalized by
its own typical variability. StabRate is the share of eligible frames
where a pair stays within a tolerance of its resting length; the unit rate
pools eligible pair-frames over the three adjacent slot pairs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .coordination_eligibility import spatial_reference_windows
from .metrics import all_pairs
from .phases import defending_intervals, phase_intervals
from .windows import persistent_core_pair_mask, window_frames

TENSION_TOLERANCE = 1.0    # tau: stability tolerance, in std-normalized units
PRIMARY_BLOCK_PHASES = ("low_block", "medium_block", "high_block")

# Compatibility alias; the policy itself lives in coordination_eligibility.
eligible_windows = spatial_reference_windows


def pair_distances(line: pd.DataFrame) -> pd.DataFrame:
    """Compute the 3 adjacent-pair distances among the back-four line players."""
    required = {"xn", "yn"}
    missing = required - set(line.columns)
    if missing:
        raise ValueError(f"line is missing required columns: {sorted(missing)}")
    p = all_pairs(line, sorted(required)).query("adjacent").reset_index(drop=True)
    p["pair"] = p.pair_slot
    p["d"] = np.hypot(p.xn_a - p.xn_b, p.yn_a - p.yn_b)
    return p


def mark_eligible(pairs: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Flag pair-frames that fall inside a structurally eligible window."""
    elig = spatial_reference_windows(windows).reset_index(drop=True)
    keys = ["match_id", "period_id", "def_team", "frame_id"]
    identity = keys + ["player_id_a", "player_id_b"]
    matched = pairs.merge(window_frames(elig), on=keys, how="inner")
    matched = matched[persistent_core_pair_mask(elig, matched)]
    eligible_pairs = matched[identity].drop_duplicates().assign(eligible=True)
    out = pairs.merge(eligible_pairs, on=identity, how="left")
    out["eligible"] = out.eligible.eq(True)
    return out


def label_block_phase(pairs: pd.DataFrame, match_dir) -> pd.DataFrame:
    """Attach the primary defensive phase applying to each pair-frame."""
    out = pairs.copy()
    out["phase"] = pd.Series(pd.NA, index=out.index, dtype="object")
    phases = phase_intervals(match_dir)
    for (period, def_team), index in out.groupby(
            ["period_id", "def_team"], sort=False).groups.items():
        sub = phases[phases.period.eq(period)] if "period" in phases else phases
        sub = defending_intervals(sub, def_team)
        if sub.empty:
            continue
        intervals = pd.IntervalIndex.from_arrays(
            sub.fs.to_numpy(), sub.fe.to_numpy(), closed="both")
        locations = intervals.get_indexer(out.loc[index, "frame_id"].to_numpy())
        hit = locations >= 0
        if hit.any():
            out.loc[np.asarray(index)[hit], "phase"] = sub.phase.to_numpy()[locations[hit]]
    return out


def frozen_tension(pairs_elig: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Score pair-frames using team references with league-level fallbacks."""
    required = {"reference_level", "phase", "pair", "L", "sigma"}
    missing = required - set(reference.columns)
    if missing:
        raise ValueError(f"frozen stability reference is missing: {sorted(missing)}")
    if "phase" not in pairs_elig:
        raise ValueError("pair frames must be labelled with phase before frozen scoring")

    team = reference[reference.reference_level.eq("team")].copy()
    league = reference[reference.reference_level.eq("league")].copy()
    if league.empty:
        raise ValueError("frozen stability reference has no league fallback rows")
    if team.duplicated(["def_team", "phase", "pair"]).any():
        raise ValueError("duplicate team rows in frozen stability reference")
    if league.duplicated(["phase", "pair"]).any():
        raise ValueError("duplicate league rows in frozen stability reference")

    team_cols = ["def_team", "phase", "pair", "L", "sigma"]
    league_cols = ["phase", "pair", "L", "sigma"]
    out = pairs_elig.merge(
        team[team_cols].rename(columns={"L": "L_team", "sigma": "sigma_team"}),
        on=["def_team", "phase", "pair"], how="left", validate="many_to_one")
    out = out.merge(
        league[league_cols].rename(columns={"L": "L_league", "sigma": "sigma_league"}),
        on=["phase", "pair"], how="left", validate="many_to_one")
    out["L"] = out.L_team.fillna(out.L_league)
    out["sigma"] = out.sigma_team.fillna(out.sigma_league)
    out["reference_level"] = np.where(out.L_team.notna(), "team", "league")
    out["T"] = (out.d - out.L) / out.sigma
    out["reference_valid"] = (out.L.notna() & out.sigma.notna()
                              & np.isfinite(out.sigma) & out.sigma.gt(0))
    return out.drop(columns=["L_team", "sigma_team", "L_league", "sigma_league"])


def resting_length(pairs_elig: pd.DataFrame,
                   group=("match_id", "def_team", "pair")) -> pd.DataFrame:
    """L_ij and sigma_ij: median distance and its std over eligible frames."""
    e = pairs_elig[pairs_elig.eligible]
    g = e.groupby(list(group)).d
    return g.agg(L="median", sigma="std", n_eligible="size").reset_index()


def tension(pairs_elig: pd.DataFrame, resting: pd.DataFrame,
           group=("match_id", "def_team", "pair")) -> pd.DataFrame:
    """T_ij(t): deviation from resting length, normalized by sigma_ij."""
    out = pairs_elig.merge(resting[list(group) + ["L", "sigma"]], on=list(group), how="left")
    out["T"] = (out.d - out.L) / out.sigma
    out["reference_valid"] = (out.L.notna() & out.sigma.notna()
                              & np.isfinite(out.sigma) & out.sigma.gt(0))
    return out


def stability_flags(pairs_t: pd.DataFrame, tau: float = TENSION_TOLERANCE) -> pd.DataFrame:
    """S_ij(t): whether a pair is within tolerance of its resting length."""
    out = pairs_t.copy()
    if tau <= 0:
        raise ValueError("tau must be positive")
    if "reference_valid" not in out:
        out["reference_valid"] = out["T"].notna()
    out["eligible"] = out.eligible & out.reference_valid
    out["stable"] = out.eligible & out["T"].abs().lt(tau)
    return out


def pair_stability_rate(flags: pd.DataFrame,
                        group=("match_id", "def_team", "pair")) -> pd.DataFrame:
    """StabRate_ij aggregated over an arbitrary grouping."""
    g = flags.groupby(list(group))
    out = g.agg(n_eligible=("eligible", "sum"), n_stable=("stable", "sum")).reset_index()
    out["stab_rate"] = out.n_stable / out.n_eligible.replace(0, np.nan)
    return out


def window_stability_rate(windows: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Attach per-window StabRate_ij (each of the 3 adjacent pairs) and StabRate_unit."""
    out = windows.reset_index(drop=True)
    keys = ["match_id", "period_id", "def_team", "frame_id"]
    wf = window_frames(out)
    r = wf.merge(flags, on=keys, how="inner")
    r = r[persistent_core_pair_mask(out, r)]

    per_pair = (r.groupby(["_w", "pair"])
                 .agg(n_eligible=("eligible", "sum"), n_stable=("stable", "sum"))
                 .reset_index())
    per_pair["stab_rate"] = per_pair.n_stable / per_pair.n_eligible.replace(0, np.nan)

    wide = per_pair.pivot(index="_w", columns="pair", values="stab_rate")
    for c in wide.columns:
        out[f"stab_rate_{c}"] = wide[c].reindex(out.index)

    unit = r.groupby("_w").agg(n_eligible=("eligible", "sum"), n_stable=("stable", "sum"))
    out["n_stab_eligible_unit"] = unit.n_eligible.reindex(out.index).fillna(0).astype(int)
    out["n_stable_unit"] = unit.n_stable.reindex(out.index).fillna(0).astype(int)
    out["stab_rate_unit"] = np.where(
        out.n_stab_eligible_unit.gt(0),
        out.n_stable_unit / out.n_stab_eligible_unit.replace(0, np.nan), np.nan)
    return out


def build_match_tension(match_dir, line: pd.DataFrame, windows: pd.DataFrame,
                        tau: float = TENSION_TOLERANCE,
                        resting: pd.DataFrame | None = None,
                        group=("match_id", "def_team", "pair")) -> pd.DataFrame:
    """Return frame-level tension/stability flags for every pair in one match.

    Takes the already-built `line` (positions, from adjacency.defensive_line
    or windows.line_with_velocity) and `windows` (from
    windows.build_match_windows) tables so the tracking load and line
    detection aren't repeated for a match already processed by Phase 3/4.
    """
    pairs = mark_eligible(pair_distances(line), windows)
    if resting is not None and "reference_level" in resting:
        pairs = label_block_phase(pairs, match_dir)
        return stability_flags(frozen_tension(pairs, resting), tau=tau)
    reference = resting if resting is not None else resting_length(pairs, group=group)
    return stability_flags(tension(pairs, reference, group=group), tau=tau)
