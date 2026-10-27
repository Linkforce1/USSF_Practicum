"""Single eligibility definition shared by the sync-rate and stability-rate
metrics.  Both are scored over exactly the windows that pass these screens,
so a later combined coordination score is always computed on the same set.

The screens mirror the Phase 3 funnel (:func:`dci.windows.funnel`) and the
Phase 4 / ``build_coordination_rates`` filters.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class EligibilityScreen:
    """One reusable window-eligibility rule and its reporting labels."""

    name: str
    failure: str
    column: str
    expected: bool


COORDINATION_SCREENS = (
    EligibilityScreen("full_length", "not a full-length window",
                      "full_length", True),
    EligibilityScreen("defending_team_share", "defending-team coverage < 80%",
                      "defending_team_coverage", True),
    EligibilityScreen("primary_phase_share", "primary-phase coverage < 80%",
                      "primary_phase_coverage", True),
    EligibilityScreen("all_velocity_valid", "invalid velocity",
                      "all_velocity_valid", True),
    EligibilityScreen("no_red_card_def", "post red card (defending team)",
                      "post_red_card_def", False),
    EligibilityScreen("no_red_card_opp", "post red card (opponent)",
                      "post_red_card_opp", False),
    EligibilityScreen("persistent_core_four", "core four not persistent",
                      "persistent_core_four", True),
)

# Resting-length estimation only needs positions.  It deliberately omits the
# velocity screen but shares every other rule with the coordination policy.
SPATIAL_REFERENCE_SCREENS = tuple(
    screen for screen in COORDINATION_SCREENS
    if screen.column != "all_velocity_valid"
)

# Backwards-compatible tuple shape for callers that imported SCREENS directly.
SCREENS = tuple(
    (screen.failure, screen.column, screen.expected)
    for screen in COORDINATION_SCREENS
)


def screen_mask(windows: pd.DataFrame, screens=COORDINATION_SCREENS) -> pd.Series:
    """Boolean Series for an explicit collection of eligibility screens."""
    keep = pd.Series(True, index=windows.index)
    for screen in screens:
        keep &= windows[screen.column].eq(screen.expected)
    return keep


def eligibility_mask(windows: pd.DataFrame) -> pd.Series:
    """Boolean Series, True where a window passes every screen (NaN fails)."""
    return screen_mask(windows)


def eligible_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Analysis-ready windows for both sync rate and stability rate."""
    return windows[eligibility_mask(windows)].reset_index(drop=True)


def spatial_reference_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Settled defensive windows usable to estimate spatial references."""
    return windows.loc[screen_mask(windows, SPATIAL_REFERENCE_SCREENS)]


def funnel_screens() -> list[tuple[str, str, bool]]:
    """Return the coordination policy in the format consumed by ``funnel``."""
    return [(screen.name, screen.column, screen.expected)
            for screen in COORDINATION_SCREENS]


def failed_screens(windows: pd.DataFrame) -> pd.Series:
    """Comma-separated labels of every screen a window fails ("" if eligible)."""
    if windows.empty:
        return pd.Series(dtype=object, index=windows.index)
    failed = pd.DataFrame({
        screen.failure: ~windows[screen.column].eq(screen.expected)
        for screen in COORDINATION_SCREENS
    })
    return failed.apply(lambda r: ", ".join(r.index[r.to_numpy()]), axis=1)
