"""Phase 6: the Defensive Coordination Index (DCI) from the sync and stability
components.

DCI_window is the equal-weight geometric mean of SR_unit (Phase 4) and
StabRate_unit (Phase 5).  The same combination is used by every scenario; only
the component rates are scenario specific.  The geometric mean is
non-compensatory: a window cannot score well by being strong on one component
and absent on the other, and a zero on either component gives a zero DCI.
DCI_window_smoothed applies (k + 0.5) / (n + 1) to the component frame counts
first, so a single zero count does not force DCI to zero. Block team-match DCI
deduplicates the underlying frame-pair observations before pooling each
component and taking the same geometric mean.

Both components are scored over the same eligible window set
(:mod:`dci.coordination_eligibility`), so each eligible window must carry both;
a missing component is treated as a pipeline error, not imputed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .windows import persistent_core_pair_mask, rows_by_window, window_frames

COMPONENTS = ("sync_rate_unit", "stab_rate_unit")
# (numerator, denominator) frame counts behind each component rate.
COMPONENT_COUNTS = {
    "sync_rate_unit": ("n_in_sync_unit", "n_sync_eligible_unit"),
    "stab_rate_unit": ("n_stable_unit", "n_stab_eligible_unit"),
}


def check_components(rates: pd.DataFrame, components=COMPONENTS) -> None:
    """Raise if any window is missing a component or has one outside [0, 1]."""
    missing = [c for c in components if c not in rates]
    if missing:
        raise KeyError(f"missing component columns: {missing}")
    values = rates[list(components)]
    n_null = values.isna().any(axis=1).sum()
    if n_null:
        raise ValueError(f"{n_null} window(s) lack a component rate; both are "
                         "scored over the shared eligible set, so this is a "
                         "pipeline error")
    if not values.apply(lambda s: s.between(0.0, 1.0)).all(axis=None):
        raise ValueError("component rates must lie in [0, 1]")


def coordination_rate(rates: pd.DataFrame, components=COMPONENTS,
                      weights=None) -> pd.Series:
    """Weighted geometric mean of the component rates (equal weights by default)."""
    check_components(rates, components)
    w = np.ones(len(components)) if weights is None else np.asarray(weights, float)
    if len(w) != len(components) or (w < 0).any() or w.sum() == 0:
        raise ValueError("weights must be non-negative, non-zero, one per component")
    w = w / w.sum()
    values = rates[list(components)].to_numpy(float)
    with np.errstate(divide="ignore"):
        combined = np.exp(np.log(values) @ w)
    return pd.Series(combined, index=rates.index, name="DCI_window")


def smoothed_rates(rates: pd.DataFrame, counts=COMPONENT_COUNTS) -> pd.DataFrame:
    """Component rates from (k + 0.5) / (n + 1) on their frame counts."""
    return pd.DataFrame({c: (rates[k] + 0.5) / (rates[n] + 1) for c, (k, n) in counts.items()},
                        index=rates.index)


def add_coordination_rate(rates: pd.DataFrame) -> pd.DataFrame:
    """Return `rates` with `DCI_window` and `DCI_window_smoothed` attached."""
    out = rates.copy()
    out["DCI_window"] = coordination_rate(out)
    out["DCI_window_smoothed"] = coordination_rate(smoothed_rates(out))
    return out


def team_match_dci(rates: pd.DataFrame, keys=("match_id", "def_team"),
                   counts=COMPONENT_COUNTS) -> pd.DataFrame:
    """Legacy rolling-window-weighted component rates per team and match.

    Each component pools its frame counts over the team's eligible windows;
    overlapping block frames are therefore repeated. Retained as a diagnostic;
    use :func:`team_match_dci_unique` for the primary block team-match score.
    """
    cols = [c for pair in counts.values() for c in pair]
    out = rates.groupby(list(keys))[cols].sum()
    out["n_windows"] = rates.groupby(list(keys)).size()
    pooled = pd.DataFrame({f"{c}_pooled": out[k] / out[n].where(out[n] > 0)
                           for c, (k, n) in counts.items()})
    out = out.join(pooled)
    names = tuple(pooled.columns)
    out["DCI_pooled"] = np.nan
    ok = out[list(names)].notna().all(axis=1)
    if ok.any():
        out.loc[ok, "DCI_pooled"] = coordination_rate(out[ok], components=names).to_numpy()
    return out.reset_index()


def _unique_pair_rows(windows: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Return the union of scoreable pair-frames across overlapping windows."""
    rows = rows_by_window(windows.reset_index(drop=True), flags)
    rows = rows[persistent_core_pair_mask(windows.reset_index(drop=True), rows)]
    identity = ["match_id", "period_id", "def_team", "frame_id",
                "player_id_a", "player_id_b"]
    value_cols = [c for c in ("eligible", "in_sync", "stable") if c in rows]
    if rows.duplicated(identity).any():
        consistency = rows.groupby(identity)[value_cols].nunique(dropna=False)
        if consistency.gt(1).any(axis=None):
            raise ValueError("overlapping windows disagree on a pair-frame score")
    return rows.drop_duplicates(identity).reset_index(drop=True)


def _unique_frame_counts(rows: pd.DataFrame, keys: tuple[str, ...],
                         name: str) -> pd.DataFrame:
    """Count distinct eligible match-period frames for each team."""
    frames = rows.loc[rows.eligible, list(keys) + ["period_id", "frame_id"]]
    return (frames.drop_duplicates().groupby(list(keys)).size()
            .rename(name).reset_index())


def team_match_dci_unique(windows: pd.DataFrame, sync_flags: pd.DataFrame,
                          stability_flags: pd.DataFrame,
                          keys=("match_id", "def_team"), fps: float = 10.0) -> pd.DataFrame:
    """Block team-match DCI from unique frame-pair observations.

    Rolling windows still define which defensive moments are eligible, but a
    pair-frame appearing in several overlapping windows contributes only once.
    Synchronization and stability are pooled separately, then combined with the
    same geometric mean used for DCI_window.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    keys = tuple(keys)
    if windows.empty:
        return pd.DataFrame(columns=[*keys, "DCI_team_match"])

    sync = _unique_pair_rows(windows, sync_flags)
    stability = _unique_pair_rows(windows, stability_flags)
    sync_eligible = sync[sync.eligible]
    stability_eligible = stability[stability.eligible]

    sync_counts = (sync_eligible.groupby(list(keys)).agg(
        n_sync_eligible_pair_frames=("eligible", "size"),
        n_in_sync_pair_frames=("in_sync", "sum")).reset_index())
    stability_counts = (stability_eligible.groupby(list(keys)).agg(
        n_stab_eligible_pair_frames=("eligible", "size"),
        n_stable_pair_frames=("stable", "sum")).reset_index())

    coverage = window_frames(windows.reset_index(drop=True))
    coverage = coverage.drop_duplicates([*keys, "period_id", "frame_id"])
    out = (coverage.groupby(list(keys)).agg(
        n_unique_frames=("frame_id", "size"),
        n_windows=("_w", "nunique")).reset_index())
    # `_w` is only unique within the combined window table. Count windows from
    # the source table to remain correct when callers pass several matches.
    window_counts = windows.groupby(list(keys)).size().rename("n_windows").reset_index()
    out = out.drop(columns="n_windows").merge(window_counts, on=list(keys), validate="one_to_one")
    out = out.merge(sync_counts, on=list(keys), how="left", validate="one_to_one")
    out = out.merge(stability_counts, on=list(keys), how="left", validate="one_to_one")
    out = out.merge(_unique_frame_counts(sync, keys, "n_unique_sync_frames"),
                    on=list(keys), how="left", validate="one_to_one")
    out = out.merge(_unique_frame_counts(stability, keys, "n_unique_stab_frames"),
                    on=list(keys), how="left", validate="one_to_one")

    count_cols = ["n_sync_eligible_pair_frames", "n_in_sync_pair_frames",
                  "n_stab_eligible_pair_frames", "n_stable_pair_frames",
                  "n_unique_sync_frames", "n_unique_stab_frames"]
    out[count_cols] = out[count_cols].fillna(0).astype(int)
    out["sync_rate_team_match"] = (
        out.n_in_sync_pair_frames
        / out.n_sync_eligible_pair_frames.where(out.n_sync_eligible_pair_frames > 0))
    out["stab_rate_team_match"] = (
        out.n_stable_pair_frames
        / out.n_stab_eligible_pair_frames.where(out.n_stab_eligible_pair_frames > 0))
    out["eligible_defensive_minutes"] = out.n_unique_frames / fps / 60.0
    out["aggregation_method"] = "unique_frame_pair"
    out["DCI_team_match"] = np.nan
    ok = out[["sync_rate_team_match", "stab_rate_team_match"]].notna().all(axis=1)
    if ok.any():
        out.loc[ok, "DCI_team_match"] = coordination_rate(
            out.loc[ok], components=("sync_rate_team_match", "stab_rate_team_match")
        ).to_numpy()
    return out
