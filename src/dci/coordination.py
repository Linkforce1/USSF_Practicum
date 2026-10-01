"""Phase 6: combined coordination rate from the sync and stability components.

CoordRate_unit is the geometric mean of SR_unit (Phase 4) and StabRate_unit
(Phase 5). The geometric mean is non-compensatory: a window cannot score well
by being strong on one component and absent on the other, and a zero on
either component gives a zero combined rate.

Both components are scored over the same eligible window set
(:mod:`dci.coordination_eligibility`), so each eligible window must carry both;
a missing component is treated as a pipeline error, not imputed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COMPONENTS = ("sync_rate_unit", "stab_rate_unit")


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
    return pd.Series(combined, index=rates.index, name="coord_rate_unit")


def add_coordination_rate(rates: pd.DataFrame) -> pd.DataFrame:
    """Return `rates` with a `coord_rate_unit` column attached."""
    out = rates.copy()
    out["coord_rate_unit"] = coordination_rate(out)
    return out
