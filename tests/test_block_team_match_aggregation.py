"""Synthetic regression tests for unique-frame block team-match DCI."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.coordination import team_match_dci_unique  # noqa: E402


def _inputs():
    # Frame 2 appears in both windows but must contribute only once.
    windows = pd.DataFrame({
        "match_id": ["m", "m"],
        "period_id": [1, 1],
        "def_team": [10, 10],
        "first_frame": [1, 2],
        "last_frame": [2, 3],
        "persistent_core_player_ids": ["a|b|c|d", "a|b|c|d"],
    })
    base = {
        "match_id": ["m"] * 3,
        "period_id": [1] * 3,
        "def_team": [10] * 3,
        "frame_id": [1, 2, 3],
        "player_id_a": ["a"] * 3,
        "player_id_b": ["b"] * 3,
        "eligible": [True] * 3,
    }
    sync = pd.DataFrame({**base, "in_sync": [True, False, True]})
    stability = pd.DataFrame({**base, "stable": [True, True, False]})
    return windows, sync, stability


def test_overlapping_frame_is_counted_once():
    result = team_match_dci_unique(*_inputs()).iloc[0]

    assert result.n_windows == 2
    assert result.n_unique_frames == 3
    assert result.n_sync_eligible_pair_frames == 3
    assert result.n_stab_eligible_pair_frames == 3
    assert result.n_in_sync_pair_frames == 2
    assert result.n_stable_pair_frames == 2
    assert np.isclose(result.sync_rate_team_match, 2 / 3)
    assert np.isclose(result.stab_rate_team_match, 2 / 3)
    assert np.isclose(result.DCI_team_match, 2 / 3)
    assert result.aggregation_method == "unique_frame_pair"


def test_result_does_not_change_when_window_is_repeated():
    windows, sync, stability = _inputs()
    repeated = pd.concat([windows, windows.iloc[[0]]], ignore_index=True)

    original = team_match_dci_unique(windows, sync, stability).iloc[0]
    duplicate = team_match_dci_unique(repeated, sync, stability).iloc[0]

    assert duplicate.n_windows == 3
    assert duplicate.n_unique_frames == original.n_unique_frames
    assert duplicate.n_sync_eligible_pair_frames == original.n_sync_eligible_pair_frames
    assert duplicate.n_stab_eligible_pair_frames == original.n_stab_eligible_pair_frames
    assert duplicate.DCI_team_match == original.DCI_team_match


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
