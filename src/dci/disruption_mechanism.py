"""Mechanism checks for the block-DCI disruption analysis.

The first disruption notebook showed that one-second DCI falls more after a
line-breaking pass than after a matched ordinary pass.  This module tests what
that gap represents.

* Movement onset.  Defender speed and stationary share are scored on the same
  event-time axis.  Synchronization is recomputed from co-active frames only,
  so two stationary defenders no longer count as synchronized.
* Shape change.  Unstable pair-frames are split into compressed (separation
  below the reference range) and stretched (above it).
* Back-line relevance.  Line-break subtypes from the provider flags are kept
  on every pair so back-line and first-line-only breaks can be contrasted.

Matching uses pre-pass characteristics only.  Post-pass speed is part of the
defensive response and is treated as a diagnostic outcome, never adjusted for.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .disruption_recovery import (BASELINE_SECONDS, FPS, MIN_SECOND_SHARE,
                                  POST_SECONDS, RELATIVE_SECONDS,
                                  _canonical_second_eligible,
                                  _exclude_near_line_breaks, _reference_lookup,
                                  _truthy, anchor_passes_to_blocks,
                                  load_successful_passes)
from .sync import MIN_SPEED, TAU_DIR, TAU_SPEED

# Pre-specified rules (agreed 2026-11-11).
ACTIVE_THRESHOLDS = (3, 5, 8)        # co-active frames per pair, out of 10
PRIMARY_ACTIVE_THRESHOLD = 5
MIN_SCOREABLE_PAIRS = 2              # of the 3 neighbouring pairs
MIN_BASELINE_SECONDS = 4             # valid seconds in -5..-1
IMMEDIATE_SECONDS = (0, 1)
MIN_POST_SECONDS = 3                 # valid seconds in 0..5 for max decline
PRESERVED_SHARE = 0.50

# The baseline bins (-5..-1 s, trailing one second) span these frame offsets.
PRE_PASS_FIRST_OFFSET = BASELINE_SECONDS[0] * FPS - FPS + 1    # -59
PRE_PASS_LAST_OFFSET = BASELINE_SECONDS[-1] * FPS              # -10

MATCH_FEATURES = (
    "x_end", "y_end", "pass_distance", "anchor_phase_age_frames",
    "anchor_DCI_window", "pre_speed", "pre_stationary_share",
)
MATCH_SCALES = (15.0, 15.0, 15.0, 100.0, 0.10, 0.5, 0.15)
MATCH_EXACT = ("match_id", "period_id", "def_team", "anchor_phase", "game_state_match")
MATCH_MAX_DISTANCE = 3.0
NEUTRAL_SECONDS = 10                 # controls this far from any line break

SUMMARY_KEYS = ["pair_id", "event_key", "event_group", "def_team"]


# ---------------------------------------------------------------------------
# Event preparation
# ---------------------------------------------------------------------------
def add_line_break_subtypes(events: pd.DataFrame) -> pd.DataFrame:
    """Flag back-line, first-line-only, and last-line breaks."""
    out = events.copy()
    for column in ("first_line_break", "second_last_line_break", "last_line_break"):
        out[f"{column}_flag"] = _truthy(out[column]) if column in out else False
    out["back_line_break"] = out.second_last_line_break_flag | out.last_line_break_flag
    out["first_line_only"] = out.first_line_break_flag & ~out.back_line_break
    return out


def player_tables(state: pd.DataFrame, def_team: float) -> dict[str, pd.DataFrame]:
    """Frame-indexed state for every player of one defending team."""
    team = state[pd.to_numeric(state.team_id, errors="coerce").eq(float(def_team))]
    return {
        str(player): group.drop_duplicates("frame_id").set_index("frame_id").sort_index()
        for player, group in team.groupby(team.player_id.astype(str))
    }


def _core_ids(event) -> list[str]:
    return [p for p in str(event.anchor_persistent_core_player_ids).split("|") if p]


def add_pre_pass_movement(anchored: pd.DataFrame, tables: dict) -> pd.DataFrame:
    """Mean speed and stationary share of the frozen four over -5..-1 s."""
    out = anchored.copy()
    speeds, stationary = [], []
    for event in out.itertuples(index=False):
        ids = _core_ids(event)
        team_tables = tables.get(float(event.def_team), {})
        frames = np.arange(event.event_frame + PRE_PASS_FIRST_OFFSET,
                           event.event_frame + PRE_PASS_LAST_OFFSET + 1)
        values = []
        for player in ids:
            table = team_tables.get(player)
            if table is None:
                continue
            part = table.reindex(frames)
            ok = part.velocity_valid.eq(True) & part.speed.notna()
            values.append(part.speed[ok].to_numpy(float))
        values = np.concatenate(values) if values else np.array([])
        enough = len(ids) == 4 and len(values) >= MIN_SECOND_SHARE * 4 * len(frames)
        speeds.append(values.mean() if enough else np.nan)
        stationary.append((values <= MIN_SPEED).mean() if enough else np.nan)
    out["pre_speed"] = speeds
    out["pre_stationary_share"] = stationary
    return out


def match_controls(
    anchored: pd.DataFrame,
    *,
    seed: int | list[int] = 42,
    features=MATCH_FEATURES,
    scales=MATCH_SCALES,
    max_distance: float = MATCH_MAX_DISTANCE,
) -> pd.DataFrame:
    """Greedy 1:1 matching on pre-pass context, exact within match context.

    Same rule as the first analysis plus pre-pass speed and stationary share.
    Each control is used once and must be more than ten seconds from any line
    break by the same attacking team.
    """
    if anchored.empty:
        return pd.DataFrame()
    work = anchored[_exclude_near_line_breaks(anchored, NEUTRAL_SECONDS * FPS)
                    | anchored.line_break].copy()
    for column in features:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    scales = np.asarray(scales, float)
    rng = np.random.default_rng(seed)
    rows, pair_id = [], 0
    for _, group in work.groupby(list(MATCH_EXACT), dropna=False, sort=True):
        treated = group[group.line_break].dropna(subset=list(features))
        controls = group[~group.line_break].dropna(subset=list(features))
        if treated.empty or controls.empty:
            continue
        tree = cKDTree(controls[list(features)].to_numpy(float) / scales)
        k = min(25, len(controls))
        used: set[int] = set()
        for position in rng.permutation(len(treated)):
            event = treated.iloc[position]
            distances, indices = tree.query(
                event[list(features)].to_numpy(float) / scales, k=k)
            for distance, index in zip(np.atleast_1d(distances), np.atleast_1d(indices)):
                index = int(index)
                if index in used or not np.isfinite(distance) or distance > max_distance:
                    continue
                used.add(index)
                control = controls.iloc[index]
                for label, record in (("line_break", event), ("matched_pass", control)):
                    row = record.to_dict()
                    row.update(pair_id=pair_id, event_group=label,
                               match_distance=float(distance))
                    # Subtypes describe the pair, i.e. the line break.
                    for flag in ("back_line_break", "first_line_only",
                                 "last_line_break_flag"):
                        row[f"pair_{flag}"] = bool(event[flag])
                    rows.append(row)
                pair_id += 1
                break
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["pair_id", "event_group"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Event-time scoring
# ---------------------------------------------------------------------------
def _frozen_order(event, tables: dict) -> list[str]:
    ids = _core_ids(event)
    if len(ids) != 4 or any(p not in tables for p in ids):
        return []
    medians = {}
    for player in ids:
        part = tables[player].loc[int(event.anchor_first_frame):int(event.anchor_last_frame)]
        value = part.yn.median()
        if not np.isfinite(value):
            return []
        medians[player] = value
    return sorted(medians, key=lambda p: medians[p])


def score_pair_second(a: pd.DataFrame, b: pd.DataFrame, L: float, sigma: float) -> dict:
    """Counts for one neighbouring pair within one one-second bin."""
    velocity_ok = (
        a[["vxn", "vyn", "speed"]].notna().all(axis=1)
        & b[["vxn", "vyn", "speed"]].notna().all(axis=1)
        & a.velocity_valid.eq(True) & b.velocity_valid.eq(True)
    )
    active_a, active_b = a.speed.gt(MIN_SPEED), b.speed.gt(MIN_SPEED)
    both_active = velocity_ok & active_a & active_b
    both_stationary = velocity_ok & ~active_a & ~active_b
    denominator = (a.speed * b.speed).replace(0.0, np.nan)
    direction = ((a.vxn * b.vxn + a.vyn * b.vyn) / denominator).clip(-1, 1)
    speed_ratio = (np.minimum(a.speed, b.speed)
                   / np.maximum(a.speed, b.speed).replace(0, np.nan))
    active_sync = both_active & direction.ge(TAU_DIR) & speed_ratio.ge(TAU_SPEED)

    position_ok = a[["xn", "yn"]].notna().all(axis=1) & b[["xn", "yn"]].notna().all(axis=1)
    reference_ok = bool(np.isfinite(L) and np.isfinite(sigma) and sigma > 0)
    eligible = position_ok & reference_ok
    tension = (np.hypot(a.xn - b.xn, a.yn - b.yn) - L) / sigma if reference_ok else np.nan
    if reference_ok:
        stable = eligible & tension.abs().lt(1.0)
        compressed = eligible & tension.le(-1.0)
        stretched = eligible & tension.ge(1.0)
    else:
        stable = compressed = stretched = eligible & False
    return {
        "sync_eligible": int(velocity_ok.sum()),
        "sync_count": int((velocity_ok & (both_stationary | active_sync)).sum()),
        "both_stationary": int(both_stationary.sum()),
        "coactive": int(both_active.sum()),
        "coactive_sync": int(active_sync.sum()),
        "stability_eligible": int(eligible.sum()),
        "stable": int(stable.sum()),
        "compressed": int(compressed.sum()),
        "stretched": int(stretched.sum()),
    }


def score_mechanism_panel(event, tables: dict, canonical_windows: pd.DataFrame,
                          reference: pd.DataFrame) -> pd.DataFrame:
    """Score original and mechanism-check series for one matched pass."""
    order = _frozen_order(event, tables)
    if len(order) != 4:
        return pd.DataFrame()
    references = [
        _reference_lookup(reference, float(event.def_team), str(event.anchor_phase), pair)
        for pair in ("0-1", "1-2", "2-3")
    ]
    reference_levels = {level for _, _, level in references}
    minimum_frames = int(np.ceil(FPS * MIN_SECOND_SHARE))
    minimum_pair_frames = int(np.ceil(3 * FPS * MIN_SECOND_SHARE))
    rows = []
    for second in RELATIVE_SECONDS:
        last_frame = int(event.event_frame + second * FPS)
        first_frame = last_frame - FPS + 1
        frames = np.arange(first_frame, last_frame + 1, dtype=np.int64)
        possession_continues = last_frame <= int(event.phase_end_frame)
        base = {
            "pair_id": int(event.pair_id), "event_key": event.event_key,
            "event_group": event.event_group, "match_id": str(event.match_id),
            "period_id": int(event.period_id), "def_team": float(event.def_team),
            "relative_second": int(second),
            "possession_continues": bool(possession_continues),
            "canonical_block_eligible": _canonical_second_eligible(
                canonical_windows, int(event.period_id), float(event.def_team),
                first_frame, last_frame),
            "reference_level": ("team" if reference_levels == {"team"}
                                else "missing" if "missing" in reference_levels
                                else "league"),
        }
        if not possession_continues:
            rows.append({**base, "scoreable": False, "score_failure": "possession_ended"})
            continue
        arrays = [tables[player].reindex(frames) for player in order]
        presence = [int(t[["xn", "yn"]].notna().all(axis=1).sum()) for t in arrays]
        if min(presence) < minimum_frames:
            rows.append({**base, "scoreable": False, "score_failure": "core_tracking_missing"})
            continue

        speeds = np.concatenate([
            t.speed[t.velocity_valid.eq(True) & t.speed.notna()].to_numpy(float)
            for t in arrays
        ])
        pairs = [score_pair_second(arrays[s], arrays[s + 1], *references[s][:2])
                 for s in range(3)]
        total = {key: sum(p[key] for p in pairs) for key in pairs[0]}
        stability_ok = total["stability_eligible"] >= minimum_pair_frames
        scoreable = total["sync_eligible"] >= minimum_pair_frames and stability_ok
        sync_rate = (total["sync_count"] / total["sync_eligible"]
                     if total["sync_eligible"] else np.nan)
        stability_rate = (total["stable"] / total["stability_eligible"]
                          if stability_ok else np.nan)
        row = {
            **base,
            "scoreable": bool(scoreable),
            "score_failure": "" if scoreable else "insufficient_pair_frames",
            "speed_mean": speeds.mean() if len(speeds) else np.nan,
            "stationary_share": (speeds <= MIN_SPEED).mean() if len(speeds) else np.nan,
            **{f"n_{key}": value for key, value in total.items()},
            "sync_rate": sync_rate if scoreable else np.nan,
            "stability_rate": stability_rate,
            "DCI_1s": np.sqrt(sync_rate * stability_rate) if scoreable else np.nan,
            "compressed_rate": (total["compressed"] / total["stability_eligible"]
                                if stability_ok else np.nan),
            "stretched_rate": (total["stretched"] / total["stability_eligible"]
                               if stability_ok else np.nan),
        }
        for k in ACTIVE_THRESHOLDS:
            ok = [p for p in pairs if p["coactive"] >= k]
            row[f"n_active_pairs_{k}"] = len(ok)
            if len(ok) >= MIN_SCOREABLE_PAIRS:
                sync_k = sum(p["coactive_sync"] for p in ok) / sum(p["coactive"] for p in ok)
            else:
                sync_k = np.nan
            row[f"sync_active_{k}"] = sync_k
            row[f"DCI_active_{k}"] = (np.sqrt(sync_k * stability_rate)
                                      if np.isfinite(sync_k) and stability_ok else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def build_match(match_dir, windows: pd.DataFrame, reference: pd.DataFrame,
                seed: int = 42):
    """Anchor, describe, match, and score every pass in one match."""
    from .preparation import prepare_match  # heavy import kept local to workers

    match_dir = Path(match_dir)
    passes = load_successful_passes(match_dir)
    anchored = anchor_passes_to_blocks(passes, windows)
    if anchored.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    anchored = add_line_break_subtypes(anchored)
    state = prepare_match(match_dir).player_state()
    tables = {float(team): player_tables(state, team)
              for team in anchored.def_team.dropna().unique()}
    anchored = add_pre_pass_movement(anchored, tables)
    matched = match_controls(anchored, seed=[seed, int(match_dir.name)])
    if matched.empty:
        return anchored, matched, pd.DataFrame()
    panels = [
        score_mechanism_panel(event, tables[float(event.def_team)], windows, reference)
        for event in matched.itertuples(index=False)
    ]
    panels = [p for p in panels if not p.empty]
    panel = pd.concat(panels, ignore_index=True) if panels else pd.DataFrame()
    return anchored, matched, panel


# ---------------------------------------------------------------------------
# Summaries and inference
# ---------------------------------------------------------------------------
def series_summary(panel: pd.DataFrame, value: str) -> pd.DataFrame:
    """Per-event baseline, immediate change, maximum decline, mean change."""
    wide = (panel.set_index(SUMMARY_KEYS + ["relative_second"])[value]
            .unstack("relative_second")
            .reindex(columns=list(RELATIVE_SECONDS)))
    base = wide[list(BASELINE_SECONDS)]
    baseline = base.median(axis=1).where(base.notna().sum(axis=1) >= MIN_BASELINE_SECONDS)
    immediate = wide[list(IMMEDIATE_SECONDS)].mean(axis=1) - baseline
    post = wide[list(POST_SECONDS)]
    enough_post = post.notna().sum(axis=1) >= MIN_POST_SECONDS
    return pd.DataFrame({
        "baseline": baseline,
        "immediate_change": immediate,
        "maximum_decline": (baseline - post.min(axis=1)).where(enough_post),
        "mean_change_0_5": (post.mean(axis=1) - baseline).where(enough_post),
    })


def _paired(summary: pd.DataFrame, column: str) -> pd.DataFrame:
    wide = (summary[column].reset_index()
            .set_index(["pair_id", "def_team", "event_group"])[column]
            .unstack("event_group"))
    for group in ("line_break", "matched_pass"):
        if group not in wide:
            wide[group] = np.nan
    return wide


def complete_pairs(summary: pd.DataFrame, column: str) -> set:
    wide = _paired(summary, column).dropna(subset=["line_break", "matched_pass"])
    return set(wide.index.get_level_values("pair_id"))


def team_differences(summary: pd.DataFrame, column: str, pairs=None) -> pd.Series:
    """Equal-weight team means of (line break - matched pass)."""
    wide = _paired(summary, column).dropna(subset=["line_break", "matched_pass"])
    if pairs is not None:
        wide = wide[wide.index.get_level_values("pair_id").isin(pairs)]
    difference = wide.line_break.astype(float) - wide.matched_pass.astype(float)
    return difference.groupby(level="def_team").mean()


def bootstrap_mean(values: np.ndarray, n_boot: int = 2000, seed: int = 42):
    values = np.asarray(values, float)
    if not len(values):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def paired_effect(summary: pd.DataFrame, column: str, pairs=None,
                  n_boot: int = 2000, seed: int = 42) -> dict:
    """Team-weighted paired contrast with a team-bootstrap interval."""
    teams = team_differences(summary, column, pairs)
    wide = _paired(summary, column).dropna(subset=["line_break", "matched_pass"])
    if pairs is not None:
        wide = wide[wide.index.get_level_values("pair_id").isin(pairs)]
    estimate, low, high = bootstrap_mean(teams.to_numpy(), n_boot, seed)
    return {"estimate": estimate, "ci_low": low, "ci_high": high,
            "n_pairs": int(len(wide)), "n_teams": int(len(teams))}


def classify(ci_low: float, ci_high: float, retained_share: float) -> str:
    """Pre-specified reading of an alternative-definition effect."""
    if not (np.isfinite(ci_low) and np.isfinite(ci_high)):
        return "Not estimable"
    if ci_low <= 0 <= ci_high:
        return "Inconclusive"
    return "Preserved" if retained_share >= PRESERVED_SHARE else "Attenuated"


def compare_definitions(original: pd.DataFrame, alternative: pd.DataFrame,
                        column: str, pairs=None, seed: int = 42) -> dict:
    """Original vs alternative effect on the common set of complete pairs."""
    common = complete_pairs(original, column) & complete_pairs(alternative, column)
    if pairs is not None:
        common &= set(pairs)
    first = paired_effect(original, column, common, seed=seed)
    second = paired_effect(alternative, column, common, seed=seed)
    retained = (second["estimate"] / first["estimate"]
                if np.isfinite(first["estimate"]) and first["estimate"] != 0 else np.nan)
    return {
        "n_pairs": first["n_pairs"], "n_teams": first["n_teams"],
        "original": first["estimate"], "original_low": first["ci_low"],
        "original_high": first["ci_high"],
        "alternative": second["estimate"], "alternative_low": second["ci_low"],
        "alternative_high": second["ci_high"],
        "retained_share": retained,
        "reading": classify(second["ci_low"], second["ci_high"], retained),
    }


def subset_contrast(summary: pd.DataFrame, column: str, pairs_a, pairs_b,
                    n_boot: int = 2000, seed: int = 42) -> dict:
    """(Subset A gap) - (subset B gap), resampling teams present in both."""
    a = team_differences(summary, column, pairs_a)
    b = team_differences(summary, column, pairs_b)
    teams = a.index.intersection(b.index)
    a, b = a.loc[teams].to_numpy(float), b.loc[teams].to_numpy(float)
    if not len(teams):
        return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n_teams": 0}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(teams), size=(n_boot, len(teams)))
    boot = a[draws].mean(axis=1) - b[draws].mean(axis=1)
    return {"estimate": float(a.mean() - b.mean()),
            "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)),
            "subset_a_gap": float(a.mean()), "subset_b_gap": float(b.mean()),
            "n_teams": int(len(teams))}


def event_curve(panel: pd.DataFrame, summary: pd.DataFrame, value: str, pairs,
                n_boot: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Team-weighted change-from-baseline curve, interval, and events at risk."""
    work = panel[panel.pair_id.isin(pairs)].merge(
        summary["baseline"].reset_index(), on=SUMMARY_KEYS, how="left")
    work["change"] = work[value] - work.baseline
    work = work[work.baseline.notna()]
    at_risk = work.groupby(["event_group", "relative_second"]).change.count()
    team = work.groupby(["def_team", "event_group", "relative_second"]).change.mean()
    rows = []
    for (group, second), part in team.groupby(level=["event_group", "relative_second"]):
        estimate, low, high = bootstrap_mean(part.dropna().to_numpy(), n_boot, seed)
        rows.append({"event_group": group, "relative_second": int(second),
                     "estimate": estimate, "ci_low": low, "ci_high": high,
                     "n_events": int(at_risk.get((group, second), 0))})
    return pd.DataFrame(rows)
