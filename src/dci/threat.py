"""Spatial expected-threat values for SkillCorner player possessions.

The packaged DataBallPy grid is a location-value surface on a 106 x 68 metre
pitch, indexed as ``grid[x_index, y_index]`` with the attacking team moving
towards positive x.  SkillCorner ``player_possessions`` coordinates use the
same attacking convention, but retain each match's actual pitch dimensions.
Consequently coordinates are scaled to 106 x 68 before lookup and are *not*
rotated using the defending-team tracking convention.

This module only creates possession-level values.  Joining them to DCI windows
and aggregating window outcomes belongs to the next Phase 9 increment.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


MODEL_PITCH_LENGTH = 106.0
MODEL_PITCH_WIDTH = 68.0
MODEL_SHAPE = (264, 196)
DEFAULT_XT_PATH = (
    Path(__file__).resolve().parents[2]
    / "local"
    / "xt_matrix"
    / "databallpy_0.8.1_open_play_xT.npy"
)

POSSESSION_COLUMNS = {
    "x_start",
    "y_start",
    "x_end",
    "y_end",
    "team_in_possession_phase_type",
    "end_type",
    "pass_outcome",
}

WINDOW_COLUMNS = {
    "window_id",
    "match_id",
    "period_id",
    "first_frame",
    "last_frame",
    "def_team",
    "DCI_window",
    "DCI_window_smoothed",
}

ENRICHED_POSSESSION_COLUMNS = {
    "match_id",
    "period",
    "team_id",
    "frame_end",
    "xt_start",
    "xt_end",
    "xt_coordinate_clipped_start",
    "xt_coordinate_clipped_end",
    "xt_action_eligible",
    "xt_delta",
    "shot_location_xt",
    "xt_action_status",
}

WINDOW_OUTPUT_COLUMNS = (
    "window_id",
    "match_id",
    "period_id",
    "segment_id",
    "window_in_segment",
    "first_frame",
    "last_frame",
    "def_team",
    "phase",
    "league",
    "DCI_window",
    "DCI_window_smoothed",
)


def load_xt_matrix(path: str | Path | None = None) -> np.ndarray:
    """Load and validate the unrotated open-play xT matrix.

    The rotated ``xt_attacking_left.npy`` asset is intentionally not the
    default: it is for tracking coordinates normalized around the defending
    team, whereas player-possession coordinates already attack towards +x.
    """
    model_path = DEFAULT_XT_PATH if path is None else Path(path)
    grid = np.load(model_path)
    if grid.shape != MODEL_SHAPE:
        raise ValueError(
            f"xT matrix must have shape {MODEL_SHAPE}, got {grid.shape}"
        )
    if not np.isfinite(grid).all() or (grid < 0).any():
        raise ValueError("xT matrix must contain finite, non-negative values")
    return grid


def _as_broadcast_arrays(*values: object) -> tuple[np.ndarray, ...]:
    arrays = [np.asarray(value, dtype=float) for value in values]
    try:
        return tuple(np.broadcast_arrays(*arrays))
    except ValueError as exc:
        raise ValueError("coordinates and pitch dimensions are not broadcastable") from exc


def scale_coordinates(
    x: float | Iterable[float] | np.ndarray,
    y: float | Iterable[float] | np.ndarray,
    pitch_length: float | Iterable[float] | np.ndarray,
    pitch_width: float | Iterable[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale centred match coordinates to the model's 106 x 68 metre pitch."""
    x_arr, y_arr, length, width = _as_broadcast_arrays(
        x, y, pitch_length, pitch_width
    )
    bad_dimensions = (
        ~np.isfinite(length)
        | ~np.isfinite(width)
        | (length <= 0)
        | (width <= 0)
    )
    if bad_dimensions.any():
        raise ValueError("pitch dimensions must be finite and strictly positive")
    return (
        x_arr * MODEL_PITCH_LENGTH / length,
        y_arr * MODEL_PITCH_WIDTH / width,
    )


def predict_xt(
    x: float | Iterable[float] | np.ndarray,
    y: float | Iterable[float] | np.ndarray,
    pitch_length: float | Iterable[float] | np.ndarray,
    pitch_width: float | Iterable[float] | np.ndarray,
    *,
    model: np.ndarray | None = None,
    return_clipped: bool = False,
) -> np.ndarray | float | tuple[np.ndarray | float, np.ndarray | bool]:
    """Return xT at one or more centred match coordinates.

    Coordinates outside the recorded pitch occur for a small number of event
    rows.  They are clipped to the model boundary and reported through the
    optional clipping flag.  Missing coordinates return ``NaN`` and are not
    marked as clipped.
    """
    grid = load_xt_matrix() if model is None else np.asarray(model, dtype=float)
    if grid.ndim != 2 or not grid.size:
        raise ValueError("model must be a non-empty two-dimensional array")
    if not np.isfinite(grid).all() or (grid < 0).any():
        raise ValueError("model must contain finite, non-negative values")

    scalar = all(np.asarray(value).ndim == 0 for value in (x, y, pitch_length, pitch_width))
    xs, ys = scale_coordinates(x, y, pitch_length, pitch_width)
    valid = np.isfinite(xs) & np.isfinite(ys)
    half_length = MODEL_PITCH_LENGTH / 2
    half_width = MODEL_PITCH_WIDTH / 2
    clipped = valid & (
        (xs < -half_length)
        | (xs > half_length)
        | (ys < -half_width)
        | (ys > half_width)
    )

    xs_safe = np.clip(np.where(valid, xs, 0.0), -half_length, half_length)
    ys_safe = np.clip(np.where(valid, ys, 0.0), -half_width, half_width)
    nx, ny = grid.shape
    x_index = np.clip(
        ((xs_safe + half_length) * nx / MODEL_PITCH_LENGTH).astype(int),
        0,
        nx - 1,
    )
    y_index = np.clip(
        ((ys_safe + half_width) * ny / MODEL_PITCH_WIDTH).astype(int),
        0,
        ny - 1,
    )
    values = np.full(xs.shape, np.nan, dtype=float)
    values[valid] = grid[x_index[valid], y_index[valid]]

    value_result: np.ndarray | float = float(values) if scalar else values
    clipped_result: np.ndarray | bool = bool(clipped) if scalar else clipped
    if return_clipped:
        return value_result, clipped_result
    return value_result


def add_possession_xt(
    possessions: pd.DataFrame,
    pitch_length: float,
    pitch_width: float,
    *,
    model: np.ndarray | None = None,
) -> pd.DataFrame:
    """Add spatial xT fields and auditable action-eligibility rules.

    Primary ``xt_delta`` values are emitted only for open-play successful
    passes and shots with complete start/end coordinates.  A player-possession
    row can include movement before its terminal pass or shot, so this delta
    values the full on-ball movement recorded by that row.

    Unsuccessful/offside passes and possession losses do not receive credit for
    an end location.  Their raw lookup remains available in ``xt_end`` for data
    auditing, but ``xt_delta`` is missing.  A later sensitivity analysis may
    explicitly assign ``-xt_start`` to possession losses without changing this
    primary definition.
    """
    missing = POSSESSION_COLUMNS.difference(possessions.columns)
    if missing:
        raise ValueError(f"player possessions missing required columns: {sorted(missing)}")

    out = possessions.copy()
    xt_start, clipped_start = predict_xt(
        out["x_start"].to_numpy(),
        out["y_start"].to_numpy(),
        pitch_length,
        pitch_width,
        model=model,
        return_clipped=True,
    )
    xt_end, clipped_end = predict_xt(
        out["x_end"].to_numpy(),
        out["y_end"].to_numpy(),
        pitch_length,
        pitch_width,
        model=model,
        return_clipped=True,
    )
    out["xt_start"] = xt_start
    out["xt_end"] = xt_end
    out["xt_coordinate_clipped_start"] = clipped_start
    out["xt_coordinate_clipped_end"] = clipped_end
    out["xt_raw_delta"] = out["xt_end"] - out["xt_start"]

    phase = out["team_in_possession_phase_type"].astype("string").str.lower()
    end_type = out["end_type"].astype("string").str.lower()
    pass_outcome = out["pass_outcome"].astype("string").str.lower()
    complete_coordinates = out[["xt_start", "xt_end"]].notna().all(axis=1)
    open_play = phase.notna() & phase.ne("set_play")
    successful_pass = end_type.eq("pass") & pass_outcome.eq("successful")
    shot = end_type.eq("shot")
    eligible = open_play & complete_coordinates & (successful_pass | shot)

    out["xt_open_play"] = open_play
    out["xt_action_eligible"] = eligible
    out["xt_delta"] = out["xt_raw_delta"].where(eligible)
    out["shot_location_xt"] = out["xt_end"].where(open_play & shot)

    reason = pd.Series("excluded_action_type", index=out.index, dtype="string")
    reason.loc[eligible & successful_pass] = "eligible_successful_pass"
    reason.loc[eligible & shot] = "eligible_shot"
    reason.loc[~open_play & phase.eq("set_play")] = "set_play"
    reason.loc[phase.isna()] = "missing_phase"
    reason.loc[open_play & end_type.eq("pass") & pass_outcome.eq("unsuccessful")] = (
        "unsuccessful_pass"
    )
    reason.loc[open_play & end_type.eq("pass") & pass_outcome.eq("offside")] = (
        "offside_pass"
    )
    reason.loc[open_play & end_type.eq("possession_loss")] = "possession_loss"
    reason.loc[open_play & end_type.eq("clearance")] = "clearance"
    reason.loc[open_play & end_type.eq("foul_suffered")] = "foul_suffered"
    reason.loc[open_play & end_type.eq("unknown")] = "unknown_end_type"
    reason.loc[~complete_coordinates] = "missing_coordinates"
    out["xt_action_status"] = reason
    return out


def actions_in_dci_windows(
    windows: pd.DataFrame,
    possessions: pd.DataFrame,
) -> pd.DataFrame:
    """Return opponent possession endpoints contained in each exact DCI window.

    An action is realized at ``frame_end`` and is linked when that recorded
    frame lies in the inclusive interval ``[first_frame, last_frame]``.  The
    join uses match and period as well as frame, and keeps only rows belonging
    to the opponent of ``def_team``.  Because the DCI windows overlap, one
    action may intentionally appear in as many as five windows.

    The private ``_window_row`` key identifies the source row even if a caller's
    ``window_id`` values are not globally unique.  Empty results retain a
    stable schema so the aggregation can still preserve every window.
    """
    missing_windows = WINDOW_COLUMNS.difference(windows.columns)
    if missing_windows:
        raise ValueError(f"DCI windows missing required columns: {sorted(missing_windows)}")
    missing_possessions = ENRICHED_POSSESSION_COLUMNS.difference(possessions.columns)
    if missing_possessions:
        raise ValueError(
            "enriched possessions missing required columns: "
            f"{sorted(missing_possessions)}"
        )

    w = windows.reset_index(drop=True).copy()
    w["_window_row"] = np.arange(len(w), dtype=np.int64)
    p = possessions.reset_index(drop=True).copy()
    p["_possession_row"] = np.arange(len(p), dtype=np.int64)
    w["_match_key"] = w["match_id"].astype("string")
    p["_match_key"] = p["match_id"].astype("string")
    w["_def_team_key"] = pd.to_numeric(w["def_team"], errors="coerce")
    p["_att_team_key"] = pd.to_numeric(p["team_id"], errors="coerce")
    if w["_def_team_key"].isna().any() or p["_att_team_key"].isna().any():
        raise ValueError("def_team and possession team_id must be numeric team identifiers")

    link_parts: list[pd.DataFrame] = []
    group_keys = ["_match_key", "period_id", "_def_team_key"]
    for (match_key, period_id, def_team), wg in w.groupby(group_keys, sort=False):
        pg = p[
            p["_match_key"].eq(match_key)
            & p["period"].eq(period_id)
            & p["_att_team_key"].ne(def_team)
            & p["frame_end"].notna()
        ].sort_values("frame_end")
        if pg.empty:
            continue

        event_frames = pg["frame_end"].to_numpy()
        event_rows = pg["_possession_row"].to_numpy(dtype=np.int64)
        for window_row, first_frame, last_frame in wg[
            ["_window_row", "first_frame", "last_frame"]
        ].itertuples(index=False, name=None):
            left = np.searchsorted(event_frames, first_frame, side="left")
            right = np.searchsorted(event_frames, last_frame, side="right")
            if right > left:
                link_parts.append(
                    pd.DataFrame({
                        "_window_row": np.repeat(window_row, right - left),
                        "_possession_row": event_rows[left:right],
                    })
                )

    optional_window_fields = [column for column in ("phase", "league") if column in w]
    output_columns = [
        "_window_row",
        "_possession_row",
        "window_id",
        "match_id",
        "period_id",
        "def_team",
        "first_frame",
        "last_frame",
        *optional_window_fields,
        *[column for column in possessions.columns if column not in {"match_id"}],
    ]
    if not link_parts:
        return pd.DataFrame(columns=output_columns)

    links = pd.concat(link_parts, ignore_index=True)
    window_fields = w[[
        "_window_row",
        "window_id",
        "match_id",
        "period_id",
        "def_team",
        "first_frame",
        "last_frame",
        *optional_window_fields,
    ]]
    possession_fields = p.drop(columns=["_match_key", "_att_team_key"])
    linked = links.merge(window_fields, on="_window_row", validate="many_to_one")
    linked = linked.merge(
        possession_fields,
        on="_possession_row",
        validate="many_to_one",
        suffixes=("", "_possession"),
    )
    if "match_id_possession" in linked:
        mismatch = linked["match_id"].astype("string").ne(
            linked["match_id_possession"].astype("string")
        )
        if mismatch.any():
            raise ValueError("window/action join crossed match boundaries")
        linked = linked.drop(columns="match_id_possession")
    return linked


def window_threat_table(
    windows: pd.DataFrame,
    possessions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one threat-outcome row per eligible DCI window.

    Returns ``(window_table, action_links)``.  Sum outcomes are zero for windows
    with no eligible xT action; location maxima remain missing because no threat
    location was observed.  ``action_links`` is retained as a transparent audit
    trail and intentionally contains repeated actions for overlapping windows.
    """
    links = actions_in_dci_windows(windows, possessions)
    selected = [column for column in WINDOW_OUTPUT_COLUMNS if column in windows.columns]
    out = windows.reset_index(drop=True)[selected].copy()
    out["_window_row"] = np.arange(len(out), dtype=np.int64)

    integer_defaults = {
        "n_opp_possessions": 0,
        "n_xt_actions": 0,
        "n_shots": 0,
        "n_xt_clipped_actions": 0,
        "n_xt_missing_coordinate_actions": 0,
    }
    float_defaults = {
        "xt_net_conceded": 0.0,
        "xt_max_gain_conceded": np.nan,
        "shot_location_xt": np.nan,
    }
    for column, default in {**integer_defaults, **float_defaults}.items():
        out[column] = default

    if not links.empty:
        links = links.copy()
        links["_clipped_action"] = (
            links["xt_coordinate_clipped_start"]
            | links["xt_coordinate_clipped_end"]
        )
        links["_missing_coordinate_action"] = links["xt_action_status"].eq(
            "missing_coordinates"
        )
        all_counts = links.groupby("_window_row").agg(
            n_opp_possessions=("_possession_row", "size"),
            n_xt_clipped_actions=("_clipped_action", "sum"),
            n_xt_missing_coordinate_actions=("_missing_coordinate_action", "sum"),
        )
        eligible = links[links["xt_action_eligible"]].copy()
        if eligible.empty:
            threat = pd.DataFrame(index=pd.Index([], name="_window_row"))
        else:
            eligible["_shot"] = eligible["xt_action_status"].eq("eligible_shot")
            threat = eligible.groupby("_window_row").agg(
                n_xt_actions=("_possession_row", "size"),
                xt_net_conceded=("xt_delta", "sum"),
                xt_max_gain_conceded=("xt_delta", "max"),
                n_shots=("_shot", "sum"),
                shot_location_xt=("shot_location_xt", "max"),
            )
        summary = all_counts.join(threat, how="left")
        for column in integer_defaults:
            if column in summary:
                summary[column] = summary[column].fillna(0).astype(np.int64)
        for column in ("xt_net_conceded",):
            if column in summary:
                summary[column] = summary[column].fillna(0.0)

        out = out.set_index("_window_row")
        for column in summary:
            out.loc[summary.index, column] = summary[column]
        out = out.reset_index()

    for column in integer_defaults:
        out[column] = out[column].fillna(0).astype(np.int64)
    out["has_observed_action"] = out["n_opp_possessions"].gt(0)
    out["has_eligible_xt_action"] = out["n_xt_actions"].gt(0)
    out["has_shot"] = out["n_shots"].gt(0)
    out = out.drop(columns="_window_row")

    if len(out) != len(windows):
        raise AssertionError("window threat aggregation changed the number of windows")
    if out.duplicated(subset=["match_id", "def_team", "window_id"]).any():
        raise ValueError("window threat output is not unique by match/team/window")
    return out, links
