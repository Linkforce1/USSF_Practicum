"""Event-aligned block-DCI disruption and recovery analysis.

The primary block metric is built from five-second rolling windows.  That is
appropriate for estimating a stable level, but it smooths the response to a
single event.  This module constructs a trailing one-second diagnostic around
successful line-breaking passes while preserving the production definitions
of synchronization and spatial stability.

The last eligible pre-event block window supplies the defending team, block
phase, and persistent four-player core.  Those four players and their lateral
order are frozen for the event horizon.  The diagnostic continues to score
them after the event even when the moment no longer passes the canonical block
eligibility screens; loss of canonical eligibility is retained as an outcome.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .coordination import coordination_rate
from .paths import data_root
from .preparation import prepare_match
from .sync import MIN_SPEED, TAU_DIR, TAU_SPEED
from .tracking import read_table


FPS = 10
RELATIVE_SECONDS = tuple(range(-5, 11))
BASELINE_SECONDS = tuple(range(-5, 0))
POST_SECONDS = tuple(range(0, 6))
RECOVERY_TOLERANCE = 0.05
MIN_SECOND_SHARE = 0.80

EVENT_COLUMNS = (
    "event_id", "match_id", "period", "team_id", "frame_start", "frame_end",
    "phase_index", "game_state", "x_start", "y_start", "x_end", "y_end",
    "pass_distance", "end_type", "pass_outcome", "first_line_break",
    "second_last_line_break", "last_line_break", "furthest_line_break",
    "first_player_possession_in_team_possession",
)


def _truthy(series: pd.Series) -> pd.Series:
    """Interpret SkillCorner boolean fields consistently across CSV/Parquet."""
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})


def load_successful_passes(match_dir: str | Path) -> pd.DataFrame:
    """Return completed successful passes with line-break and phase metadata."""
    match_dir = Path(match_dir)
    events = read_table(match_dir, "player_possessions", EVENT_COLUMNS)
    if events.empty:
        return events
    required = {"period", "team_id", "frame_end", "end_type", "pass_outcome"}
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"player possessions missing required columns: {sorted(missing)}")

    events = events.copy()
    passes = (
        events.end_type.astype(str).str.lower().eq("pass")
        & events.pass_outcome.astype(str).str.lower().eq("successful")
    )
    events = events.loc[passes].copy()
    for column in ("first_line_break", "second_last_line_break", "last_line_break"):
        if column not in events:
            events[column] = False
    events["line_break"] = events[
        ["first_line_break", "second_last_line_break", "last_line_break"]
    ].apply(_truthy).any(axis=1)
    events["match_id"] = match_dir.name
    events["period_id"] = pd.to_numeric(events.period, errors="coerce")
    events["event_frame"] = pd.to_numeric(events.frame_end, errors="coerce")
    events["att_team"] = pd.to_numeric(events.team_id, errors="coerce")

    # Follow the entire attacking-team possession, not only the current event
    # phase: a line break often causes build-up to become creation while the
    # same team keeps the ball.  The provider's first-possession flag supplies
    # a stable boundary across those phase changes.
    all_possessions = read_table(
        match_dir, "player_possessions",
        ("event_id", "period", "team_id", "frame_start", "frame_end",
         "first_player_possession_in_team_possession"),
    ).rename(columns={"period": "period_id", "team_id": "att_team"})
    for column in ("period_id", "att_team", "frame_start", "frame_end"):
        all_possessions[column] = pd.to_numeric(
            all_possessions[column], errors="coerce")
    all_possessions = all_possessions.dropna(
        subset=["period_id", "att_team", "frame_start", "frame_end"]
    ).sort_values(["period_id", "frame_start", "frame_end", "event_id"], kind="mergesort")
    first = _truthy(all_possessions.first_player_possession_in_team_possession)
    period_changed = all_possessions.period_id.ne(all_possessions.period_id.shift())
    team_changed = all_possessions.att_team.ne(all_possessions.att_team.shift())
    all_possessions["_team_possession"] = (first | period_changed | team_changed).cumsum()
    possession_end = all_possessions.groupby("_team_possession").frame_end.transform("max")
    possession_map = all_possessions[["event_id"]].assign(
        phase_end_frame=possession_end.to_numpy())
    events = events.merge(possession_map, on="event_id", how="left", validate="many_to_one")

    events["phase_end_frame"] = events.phase_end_frame.fillna(events.event_frame + 10 * FPS)
    events = events.dropna(subset=["period_id", "event_frame", "att_team"])
    events[["period_id", "event_frame", "phase_end_frame"]] = events[
        ["period_id", "event_frame", "phase_end_frame"]].astype(np.int64)
    events["event_source_row"] = np.arange(len(events), dtype=np.int64)
    events["event_key"] = (
        events.match_id.astype(str) + ":" + events.period_id.astype(str) + ":"
        + events.event_frame.astype(str) + ":" + events.event_source_row.astype(str)
    )
    return events.reset_index(drop=True)


def _opponent_map(windows: pd.DataFrame) -> dict[float, float]:
    teams = sorted(pd.to_numeric(windows.def_team, errors="coerce").dropna().unique())
    if len(teams) != 2:
        raise ValueError(f"expected two defending teams, found {teams}")
    return {float(teams[0]): float(teams[1]), float(teams[1]): float(teams[0])}


def anchor_passes_to_blocks(
    passes: pd.DataFrame,
    windows: pd.DataFrame,
    *,
    baseline_end_offset_frames: int = FPS,
    endpoint_tolerance_frames: int = FPS - 1,
) -> pd.DataFrame:
    """Attach the latest eligible pre-event block window to each pass.

    The anchor window must finish at or before one second before pass
    completion.  Because production windows advance every second, the nearest
    endpoint is allowed to be at most nine frames earlier than that target.
    """
    if passes.empty or windows.empty:
        return pd.DataFrame()
    out = passes.copy()
    opponents = _opponent_map(windows)
    out["def_team"] = pd.to_numeric(out.att_team, errors="coerce").map(opponents)
    out["anchor_target"] = out.event_frame - baseline_end_offset_frames

    window_columns = [
        "window_id", "period_id", "def_team", "first_frame", "last_frame",
        "phase", "phase_age_frames", "persistent_core_player_ids", "league",
        "DCI_window",
    ]
    window_columns = [column for column in window_columns if column in windows]
    anchored = []
    for (period, team), group in out.groupby(["period_id", "def_team"], sort=False):
        candidates = windows[
            windows.period_id.eq(period) & windows.def_team.eq(team)
        ][window_columns].sort_values("last_frame")
        if candidates.empty:
            continue
        ends = candidates.last_frame.to_numpy(np.int64)
        target = group.anchor_target.to_numpy(np.int64)
        positions = np.searchsorted(ends, target, side="right") - 1
        hit = positions >= 0
        if not hit.any():
            continue
        matched = group.iloc[np.flatnonzero(hit)].copy()
        selected = candidates.iloc[positions[hit]].reset_index(drop=True)
        gap = matched.anchor_target.to_numpy() - selected.last_frame.to_numpy()
        keep = gap <= endpoint_tolerance_frames
        if not keep.any():
            continue
        matched = matched.iloc[np.flatnonzero(keep)].reset_index(drop=True)
        selected = selected.iloc[np.flatnonzero(keep)].reset_index(drop=True)
        for column in selected:
            if column in {"period_id", "def_team"}:
                continue
            matched[f"anchor_{column}"] = selected[column].to_numpy()
        matched["anchor_gap_frames"] = gap[keep]
        anchored.append(matched)
    if not anchored:
        return pd.DataFrame()
    result = pd.concat(anchored, ignore_index=True)
    result["game_state_match"] = result.get("game_state", pd.Series(index=result.index)).fillna("unknown")
    return result


def _exclude_near_line_breaks(events: pd.DataFrame, frames: int = 10 * FPS) -> pd.Series:
    """Controls cannot occur within ``frames`` of a line break in the phase."""
    keep = pd.Series(True, index=events.index)
    for _, group in events.groupby(["match_id", "period_id", "att_team"], sort=False):
        line_frames = np.sort(group.loc[group.line_break, "event_frame"].to_numpy(np.int64))
        if not len(line_frames):
            continue
        control = group.loc[~group.line_break, "event_frame"].to_numpy(np.int64)
        positions = np.searchsorted(line_frames, control)
        left = np.where(positions > 0, line_frames[np.maximum(positions - 1, 0)], -10**12)
        right = np.where(positions < len(line_frames),
                         line_frames[np.minimum(positions, len(line_frames) - 1)], 10**12)
        distance = np.minimum(np.abs(control - left), np.abs(control - right))
        keep.loc[group.index[~group.line_break]] = distance > frames
    return keep


def match_line_break_controls(
    anchored: pd.DataFrame,
    *,
    seed: int = 42,
    max_distance: float = 3.0,
) -> pd.DataFrame:
    """Greedily match each line break to a distinct ordinary successful pass.

    Matching is exact within match, defending team, period, block phase, and
    score state.  Nearest-neighbour distance uses pass endpoint, pass distance,
    and block age on fixed football-interpretable scales.  Controls occurring
    within ten seconds of any line break are excluded.
    """
    if anchored.empty:
        return anchored
    work = anchored.copy()
    work = work[_exclude_near_line_breaks(work) | work.line_break].copy()
    numeric_defaults = {
        "x_end": 0.0, "y_end": 0.0, "pass_distance": np.nan,
        "anchor_phase_age_frames": 0.0, "anchor_DCI_window": np.nan,
    }
    for column, default in numeric_defaults.items():
        if column not in work:
            work[column] = default
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work["pass_distance"] = work.pass_distance.fillna(
        np.hypot(
            pd.to_numeric(work.get("x_end"), errors="coerce")
            - pd.to_numeric(work.get("x_start"), errors="coerce"),
            pd.to_numeric(work.get("y_end"), errors="coerce")
            - pd.to_numeric(work.get("y_start"), errors="coerce"),
        )
    )
    features = [
        "x_end", "y_end", "pass_distance", "anchor_phase_age_frames",
        "anchor_DCI_window",
    ]
    scales = np.array([15.0, 15.0, 15.0, 100.0, 0.10])
    exact = ["match_id", "period_id", "def_team", "anchor_phase", "game_state_match"]
    rng = np.random.default_rng(seed)
    rows = []
    pair_id = 0
    for _, group in work.groupby(exact, dropna=False, sort=False):
        treated = group[group.line_break].copy()
        controls = group[~group.line_break].dropna(subset=features).copy()
        treated = treated.dropna(subset=features)
        if treated.empty or controls.empty:
            continue
        control_values = controls[features].to_numpy(float) / scales
        tree = cKDTree(control_values)
        order = rng.permutation(len(treated))
        used: set[int] = set()
        k = min(25, len(controls))
        for position in order:
            event = treated.iloc[position]
            distances, indices = tree.query(
                event[features].to_numpy(float) / scales, k=k)
            distances = np.atleast_1d(distances)
            indices = np.atleast_1d(indices)
            selected = None
            selected_distance = None
            for distance, index in zip(distances, indices):
                index = int(index)
                if index not in used and np.isfinite(distance) and distance <= max_distance:
                    selected, selected_distance = index, float(distance)
                    break
            if selected is None:
                continue
            used.add(selected)
            control = controls.iloc[selected]
            for label, record in (("line_break", event), ("matched_pass", control)):
                row = record.to_dict()
                row.update(pair_id=pair_id, event_group=label,
                           match_distance=selected_distance)
                rows.append(row)
            pair_id += 1
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["pair_id", "event_group"]).reset_index(drop=True)


def _reference_lookup(reference: pd.DataFrame, def_team: float, phase: str, pair: str):
    team = reference[
        reference.reference_level.eq("team")
        & pd.to_numeric(reference.def_team, errors="coerce").eq(float(def_team))
        & reference.phase.eq(phase) & reference.pair.eq(pair)
    ]
    selected = team if len(team) else reference[
        reference.reference_level.eq("league")
        & reference.phase.eq(phase) & reference.pair.eq(pair)
    ]
    if selected.empty:
        return np.nan, np.nan, "missing"
    row = selected.iloc[0]
    return float(row.L), float(row.sigma), str(row.reference_level)


def _frozen_core_order(
    event: pd.Series,
    state: pd.DataFrame,
) -> list[str]:
    ids = str(event.anchor_persistent_core_player_ids).split("|")
    ids = [player for player in ids if player]
    if len(ids) != 4:
        return []
    baseline = state[
        state.player_id.astype(str).isin(ids)
        & state.frame_id.between(int(event.anchor_first_frame), int(event.anchor_last_frame))
        & pd.to_numeric(state.team_id, errors="coerce").eq(float(event.def_team))
    ]
    medians = baseline.groupby(baseline.player_id.astype(str)).yn.median()
    if len(medians) != 4:
        return []
    return medians.sort_values(kind="mergesort").index.astype(str).tolist()


def _canonical_second_eligible(
    windows: pd.DataFrame,
    period_id: int,
    def_team: float,
    first_frame: int,
    last_frame: int,
) -> bool:
    part = windows[
        windows.period_id.eq(period_id) & windows.def_team.eq(def_team)
    ]
    if part.empty:
        return False
    return bool((part.first_frame.le(first_frame) & part.last_frame.ge(last_frame)).any())


def score_event_panel(
    event: pd.Series,
    state: pd.DataFrame,
    canonical_windows: pd.DataFrame,
    reference: pd.DataFrame,
    *,
    relative_seconds=RELATIVE_SECONDS,
) -> pd.DataFrame:
    """Score a frozen-core trailing one-second DCI panel for one pass."""
    order = _frozen_core_order(event, state)
    if len(order) != 4:
        return pd.DataFrame()
    player_tables = {
        player: state[
            state.player_id.astype(str).eq(player)
            & pd.to_numeric(state.team_id, errors="coerce").eq(float(event.def_team))
        ].drop_duplicates("frame_id").set_index("frame_id")
        for player in order
    }
    references = {
        pair: _reference_lookup(reference, float(event.def_team),
                                str(event.anchor_phase), pair)
        for pair in ("0-1", "1-2", "2-3")
    }
    rows = []
    for second in relative_seconds:
        last_frame = int(event.event_frame + second * FPS)
        first_frame = last_frame - FPS + 1
        frames = np.arange(first_frame, last_frame + 1, dtype=np.int64)
        possession_continues = last_frame <= int(event.phase_end_frame)
        canonical = _canonical_second_eligible(
            canonical_windows, int(event.period_id), float(event.def_team),
            first_frame, last_frame)
        base = {
            "pair_id": int(event.pair_id),
            "event_key": event.event_key,
            "event_group": event.event_group,
            "match_id": str(event.match_id),
            "period_id": int(event.period_id),
            "def_team": float(event.def_team),
            "league": event.get("anchor_league", event.get("league", None)),
            "phase": event.anchor_phase,
            "relative_second": int(second),
            "first_frame": first_frame,
            "last_frame": last_frame,
            "possession_continues": bool(possession_continues),
            "canonical_block_eligible": bool(canonical),
            "core_player_ids": "|".join(order),
        }
        if not possession_continues:
            rows.append({**base, "scoreable": False, "score_failure": "possession_ended"})
            continue

        arrays = {}
        presence = []
        velocity_presence = []
        for player in order:
            table = player_tables[player].reindex(frames)
            arrays[player] = table
            presence.append(table[["xn", "yn"]].notna().all(axis=1).sum())
            velocity_presence.append(
                (table[["vxn", "vyn", "speed"]].notna().all(axis=1)
                 & table.velocity_valid.eq(True)).sum())
        if min(presence, default=0) < int(np.ceil(FPS * MIN_SECOND_SHARE)):
            rows.append({
                **base, "scoreable": False, "score_failure": "core_tracking_missing",
                "min_player_frames": min(presence, default=0),
                "min_velocity_frames": min(velocity_presence, default=0),
            })
            continue

        sync_eligible = sync_count = stability_eligible = stable_count = 0
        reference_levels = []
        for slot in range(3):
            a, b = arrays[order[slot]], arrays[order[slot + 1]]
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
            speed_ratio = np.minimum(a.speed, b.speed) / np.maximum(a.speed, b.speed).replace(0, np.nan)
            synchronized = both_stationary | (
                both_active & direction.ge(TAU_DIR) & speed_ratio.ge(TAU_SPEED))
            sync_eligible += int(velocity_ok.sum())
            sync_count += int((velocity_ok & synchronized).sum())

            pair = f"{slot}-{slot + 1}"
            L, sigma, level = references[pair]
            reference_levels.append(level)
            position_ok = (
                a[["xn", "yn"]].notna().all(axis=1)
                & b[["xn", "yn"]].notna().all(axis=1)
            )
            reference_ok = np.isfinite(L) and np.isfinite(sigma) and sigma > 0
            eligible = position_ok & reference_ok
            distance = np.hypot(a.xn - b.xn, a.yn - b.yn)
            stable = eligible & ((distance - L) / sigma).abs().lt(1.0)
            stability_eligible += int(eligible.sum())
            stable_count += int(stable.sum())

        minimum_pair_frames = int(np.ceil(3 * FPS * MIN_SECOND_SHARE))
        scoreable = (
            sync_eligible >= minimum_pair_frames
            and stability_eligible >= minimum_pair_frames
        )
        sync_rate = sync_count / sync_eligible if sync_eligible else np.nan
        stability_rate = stable_count / stability_eligible if stability_eligible else np.nan
        dci = np.sqrt(sync_rate * stability_rate) if scoreable else np.nan
        rows.append({
            **base,
            "scoreable": bool(scoreable),
            "score_failure": "" if scoreable else "insufficient_pair_frames",
            "min_player_frames": min(presence),
            "min_velocity_frames": min(velocity_presence),
            "n_sync_eligible": sync_eligible,
            "n_in_sync": sync_count,
            "sync_rate": sync_rate,
            "n_stability_eligible": stability_eligible,
            "n_stable": stable_count,
            "stability_rate": stability_rate,
            "DCI_1s": dci,
            "reference_level": (
                "team" if all(level == "team" for level in reference_levels)
                else "league" if all(level in {"team", "league"} for level in reference_levels)
                else "missing"
            ),
        })
    return pd.DataFrame(rows)


def _score_match(args) -> pd.DataFrame:
    match_dir, events, windows, reference = args
    prepared = prepare_match(Path(match_dir))
    state = prepared.player_state()
    panels = [
        score_event_panel(row, state, windows, reference)
        for _, row in events.iterrows()
    ]
    panels = [panel for panel in panels if not panel.empty]
    return pd.concat(panels, ignore_index=True) if panels else pd.DataFrame()


def build_dynamic_panel(
    matched_events: pd.DataFrame,
    canonical_windows: pd.DataFrame,
    references: dict[str, pd.DataFrame],
    *,
    root: str | Path | None = None,
    workers: int = 1,
) -> pd.DataFrame:
    """Build the event-aligned panel for every matched pass."""
    if workers < 1:
        raise ValueError("workers must be positive")
    root = Path(root) if root is not None else data_root()
    jobs = []
    for match_id, events in matched_events.groupby("match_id", sort=True):
        windows = canonical_windows[canonical_windows.match_id.astype(str).eq(str(match_id))]
        league = str(windows.league.iloc[0]).lower()
        if league not in references:
            raise ValueError(f"missing stability reference for league {league}")
        jobs.append((str(root / str(match_id)), events.copy(), windows.copy(), references[league]))

    panels = []
    if workers == 1:
        for job in jobs:
            panel = _score_match(job)
            if not panel.empty:
                panels.append(panel)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_score_match, job): Path(job[0]).name for job in jobs}
            for future in as_completed(futures):
                match_id = futures[future]
                try:
                    panel = future.result()
                except Exception as exc:
                    raise RuntimeError(f"dynamic DCI failed for match {match_id}: {exc}") from exc
                if not panel.empty:
                    panels.append(panel)
    if not panels:
        return pd.DataFrame()
    return pd.concat(panels, ignore_index=True).sort_values(
        ["pair_id", "event_group", "relative_second"]
    ).reset_index(drop=True)


def summarize_events(panel: pd.DataFrame) -> pd.DataFrame:
    """Return one disruption/recovery summary row per matched pass."""
    rows = []
    keys = ["pair_id", "event_key", "event_group", "match_id", "def_team", "league", "phase"]
    for name, group in panel.groupby(keys, dropna=False, sort=False):
        group = group.sort_values("relative_second")
        baseline_values = group.loc[
            group.relative_second.isin(BASELINE_SECONDS), "DCI_1s"
        ].dropna()
        baseline_sync = group.loc[
            group.relative_second.isin(BASELINE_SECONDS), "sync_rate"
        ].dropna()
        baseline_stability = group.loc[
            group.relative_second.isin(BASELINE_SECONDS), "stability_rate"
        ].dropna()
        baseline = baseline_values.median() if len(baseline_values) >= 4 else np.nan
        immediate = group[group.relative_second.isin((0, 1))].DCI_1s.dropna()
        post = group[group.relative_second.isin(POST_SECONDS)].dropna(subset=["DCI_1s"])
        max_decline = baseline - post.DCI_1s.min() if np.isfinite(baseline) and len(post) >= 3 else np.nan
        meaningful = bool(np.isfinite(max_decline) and max_decline >= RECOVERY_TOLERANCE)
        recovery_time = np.nan
        recovered_5s = np.nan
        if meaningful:
            nadir_index = post.DCI_1s.idxmin()
            nadir_second = int(group.loc[nadir_index, "relative_second"])
            after = group[
                group.relative_second.ge(nadir_second)
                & group.relative_second.le(max(RELATIVE_SECONDS))
                & group.DCI_1s.notna()
            ]
            recovered = after[after.DCI_1s.ge(baseline - RECOVERY_TOLERANCE)]
            if len(recovered):
                recovery_time = float(recovered.relative_second.iloc[0])
                recovered_5s = float(recovery_time <= 5)
            else:
                at_five = group[group.relative_second.eq(5)]
                # A possession ending or the frozen unit becoming unscoreable
                # before five seconds censors this outcome.  It is not coded
                # as a failed recovery.
                observed_through_five = bool(
                    len(at_five)
                    and at_five.possession_continues.iloc[0]
                    and at_five.scoreable.iloc[0]
                )
                recovered_5s = 0.0 if observed_through_five else np.nan
        within_five = group[
            group.relative_second.isin(POST_SECONDS) & group.possession_continues
        ]
        rows.append({
            **dict(zip(keys, name if isinstance(name, tuple) else (name,))),
            "n_baseline_seconds": len(baseline_values),
            "baseline_dci": baseline,
            "baseline_sync": baseline_sync.median() if len(baseline_sync) >= 4 else np.nan,
            "baseline_stability": (
                baseline_stability.median() if len(baseline_stability) >= 4 else np.nan),
            "immediate_dci_change": (
                immediate.mean() - baseline if len(immediate) and np.isfinite(baseline) else np.nan),
            "maximum_dci_decline": max_decline,
            "meaningful_disruption": meaningful,
            "recovery_second": recovery_time,
            "recovered_within_5s": recovered_5s,
            "canonical_eligibility_loss_5s": (
                float((~within_five.canonical_block_eligible).any())
                if len(within_five) else np.nan),
            "dynamic_score_loss_5s": (
                float((~within_five.scoreable).any()) if len(within_five) else np.nan),
            "possession_ended_within_5s": float(
                (~group[group.relative_second.isin(POST_SECONDS)].possession_continues).any()),
        })
    return pd.DataFrame(rows)


def paired_team_bootstrap(
    event_summary: pd.DataFrame,
    metric: str,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Equal-team-weight paired contrast with a team bootstrap interval."""
    wide = event_summary.pivot_table(
        index=["pair_id", "def_team"], columns="event_group", values=metric,
        aggfunc="first",
    ).dropna(subset=["line_break", "matched_pass"])
    if wide.empty:
        return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "n_pairs": 0, "n_teams": 0}
    wide["difference"] = (
        pd.to_numeric(wide.line_break, errors="coerce").astype(float)
        - pd.to_numeric(wide.matched_pass, errors="coerce").astype(float)
    )
    team = wide.groupby(level="def_team").difference.mean()
    rng = np.random.default_rng(seed)
    values = team.to_numpy(float)
    boot = np.array([
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(n_boot)
    ])
    return {
        "estimate": float(values.mean()),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "n_pairs": int(len(wide)),
        "n_teams": int(len(team)),
    }


def team_bootstrap_curve(
    panel: pd.DataFrame,
    value: str,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Equal-team-weight event curve and team-bootstrap interval."""
    work = panel.copy()
    baseline = (
        work[work.relative_second.isin(BASELINE_SECONDS)]
        .groupby(["event_key", "event_group"])[value].median().rename("baseline")
    )
    work = work.merge(baseline, on=["event_key", "event_group"], how="left")
    work["change"] = work[value] - work.baseline
    event = (work.groupby(
        ["def_team", "event_group", "relative_second"], as_index=False
    ).change.mean())
    rng = np.random.default_rng(seed)
    rows = []
    for (group, second), part in event.groupby(["event_group", "relative_second"]):
        values = part.change.dropna().to_numpy(float)
        if not len(values):
            continue
        boot = np.array([
            rng.choice(values, size=len(values), replace=True).mean()
            for _ in range(n_boot)
        ])
        rows.append({
            "event_group": group,
            "relative_second": int(second),
            "estimate": float(values.mean()),
            "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)),
            "n_teams": int(len(values)),
        })
    return pd.DataFrame(rows)

