"""Phase 6: the Defensive Coordination Index (DCI) from the sync and stability
components.

DCI_window is the equal-weight geometric mean of SR_unit (Phase 4) and
StabRate_unit (Phase 5).  The same combination is used by every scenario; only
the component rates are scenario specific.  The geometric mean is
non-compensatory: a window cannot score well by being strong on one component
and absent on the other, and a zero on either component gives a zero DCI.
DCI_window_smoothed applies (k + 0.5) / (n + 1) to the component frame counts
first, so a single zero count does not force DCI to zero.  Team-match DCI_pooled
is the geometric mean of the pooled component rates.

Both components are scored over the same eligible window set
(:mod:`dci.coordination_eligibility`), so each eligible window must carry both;
a missing component is treated as a pipeline error, not imputed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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
    """Pooled component rates and DCI_pooled per team and match.

    Each component pools its frame counts over the team's eligible windows;
    DCI_pooled is the geometric mean of the pooled rates.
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
