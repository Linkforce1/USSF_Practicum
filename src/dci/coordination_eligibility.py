"""Single eligibility definition shared by the sync-rate and stability-rate
metrics.  Both are scored over exactly the windows that pass these screens,
so a later combined coordination score is always computed on the same set.

The screens mirror the Phase 3 funnel (:func:`dci.windows.funnel`) and the
Phase 4 / ``build_coordination_rates`` filters.
"""
from __future__ import annotations

import pandas as pd

# (label, column, required value)
SCREENS = (
    ("not a full-length window", "full_length", True),
    ("defending-team coverage < 80%", "defending_team_coverage", True),
    ("primary-phase coverage < 80%", "primary_phase_coverage", True),
    ("invalid velocity", "all_velocity_valid", True),
    ("post red card (defending team)", "post_red_card_def", False),
    ("post red card (opponent)", "post_red_card_opp", False),
    ("core four not persistent", "persistent_core_four", True),
)


def eligibility_mask(windows: pd.DataFrame) -> pd.Series:
    """Boolean Series, True where a window passes every screen (NaN fails)."""
    keep = pd.Series(True, index=windows.index)
    for _, col, value in SCREENS:
        keep &= windows[col].eq(value)
    return keep


def eligible_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Analysis-ready windows for both sync rate and stability rate."""
    return windows[eligibility_mask(windows)].reset_index(drop=True)


def failed_screens(windows: pd.DataFrame) -> pd.Series:
    """Comma-separated labels of every screen a window fails ("" if eligible)."""
    if windows.empty:
        return pd.Series(dtype=object, index=windows.index)
    failed = pd.DataFrame({label: ~windows[col].eq(value)
                           for label, col, value in SCREENS})
    return failed.apply(lambda r: ", ".join(r.index[r.to_numpy()]), axis=1)
