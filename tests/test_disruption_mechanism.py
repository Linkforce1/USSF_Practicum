"""Tests for the disruption mechanism checks."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dci.disruption_mechanism import (classify, compare_definitions,  # noqa: E402
                                      score_mechanism_panel, score_pair_second,
                                      series_summary, subset_contrast)


def _player(n, x=0.0, y=0.0, vx=0.0, vy=0.0):
    speed = float(np.hypot(vx, vy))
    return pd.DataFrame({"xn": [x] * n, "yn": [y] * n, "vxn": [vx] * n,
                         "vyn": [vy] * n, "speed": [speed] * n,
                         "velocity_valid": [True] * n})


def test_stationary_pair_is_synced_originally_but_not_coactive():
    counts = score_pair_second(_player(10), _player(10, y=10.0), 10.0, 1.0)
    assert counts["sync_count"] == 10 and counts["sync_eligible"] == 10
    assert counts["coactive"] == 0 and counts["coactive_sync"] == 0


def test_moving_together_is_coactive_sync():
    counts = score_pair_second(_player(10, vx=2.0), _player(10, y=10.0, vx=2.0), 10.0, 1.0)
    assert counts["coactive"] == 10 and counts["coactive_sync"] == 10


def test_unstable_frames_split_into_compressed_and_stretched():
    close = score_pair_second(_player(10), _player(10, y=7.0), 10.0, 1.0)
    far = score_pair_second(_player(10), _player(10, y=13.0), 10.0, 1.0)
    assert close["compressed"] == 10 and close["stretched"] == 0 and close["stable"] == 0
    assert far["stretched"] == 10 and far["compressed"] == 0


def _tables(moving_from_frame=None):
    tables = {}
    for player, y in zip("1234", (0.0, 10.0, 20.0, 30.0)):
        frames = np.arange(1, 301)
        vx = np.where(frames >= (moving_from_frame or 10**9), 2.0, 0.0)
        tables[player] = pd.DataFrame({
            "xn": 0.0, "yn": y, "vxn": vx, "vyn": 0.0, "speed": np.abs(vx),
            "velocity_valid": True}, index=pd.Index(frames, name="frame_id"))
    return tables


def _event():
    return pd.Series({
        "pair_id": 0, "event_key": "e", "event_group": "line_break",
        "match_id": "1", "period_id": 1, "def_team": 10.0,
        "anchor_phase": "medium_block", "anchor_first_frame": 41,
        "anchor_last_frame": 90, "anchor_persistent_core_player_ids": "1|2|3|4",
        "event_frame": 100, "phase_end_frame": 250,
    })


REFERENCE = pd.DataFrame({
    "reference_level": ["team"] * 3, "def_team": [10.0] * 3,
    "phase": ["medium_block"] * 3, "pair": ["0-1", "1-2", "2-3"],
    "L": [10.0] * 3, "sigma": [1.0] * 3,
})
WINDOWS = pd.DataFrame({"period_id": [1], "def_team": [10.0],
                        "first_frame": [1], "last_frame": [300]})


def test_active_only_sync_is_missing_while_unit_is_stationary():
    panel = score_mechanism_panel(_event(), _tables(moving_from_frame=101),
                                  WINDOWS, REFERENCE).set_index("relative_second")
    assert np.allclose(panel.loc[-5:0, "DCI_1s"], 1.0)
    assert panel.loc[-5:0, "sync_active_5"].isna().all()
    assert np.allclose(panel.loc[1:, "sync_active_5"], 1.0)
    assert np.allclose(panel.loc[1:, "speed_mean"], 2.0)
    assert np.allclose(panel.loc[-5:0, "stationary_share"], 1.0)


def test_active_threshold_needs_two_of_three_pairs():
    tables = _tables(moving_from_frame=101)
    # Only player 1 moves in second +1 for the 3- and 5-frame checks below:
    for player in "234":
        tables[player].loc[101:110, ["vxn", "speed"]] = 0.0
    panel = score_mechanism_panel(_event(), tables, WINDOWS, REFERENCE)
    row = panel.set_index("relative_second").loc[1]
    assert row.n_active_pairs_3 == 0 and np.isnan(row.sync_active_3)


def test_series_summary_rules():
    seconds = np.arange(-5, 11)
    values = np.ones(len(seconds))
    values[seconds == 1] = 0.6
    values[seconds == -5] = np.nan
    panel = pd.DataFrame({"pair_id": 0, "event_key": "e", "event_group": "line_break",
                          "def_team": 10.0, "relative_second": seconds, "v": values})
    row = series_summary(panel, "v").iloc[0]
    assert row.baseline == 1.0
    assert np.isclose(row.immediate_change, -0.2)
    assert np.isclose(row.maximum_decline, 0.4)
    values[seconds == -4] = np.nan  # only three baseline seconds left
    assert np.isnan(series_summary(panel.assign(v=values), "v").iloc[0].baseline)


def _summary(gaps_by_team):
    rows = []
    pair = 0
    for team, gaps in gaps_by_team.items():
        for gap in gaps:
            for group, value in (("line_break", gap), ("matched_pass", 0.0)):
                rows.append({"pair_id": pair, "event_key": f"{pair}{group}",
                             "event_group": group, "def_team": team,
                             "immediate_change": value})
            pair += 1
    return pd.DataFrame(rows).set_index(["pair_id", "event_key", "event_group", "def_team"])


def test_classification_rules():
    assert classify(-0.2, 0.1, 0.9) == "Inconclusive"
    assert classify(-0.2, -0.1, 0.6) == "Preserved"
    assert classify(-0.2, -0.1, 0.3) == "Attenuated"


def test_compare_definitions_uses_common_pairs():
    original = _summary({1.0: [-0.2, -0.2], 2.0: [-0.2, -0.2]})
    alternative = original.copy()
    alternative["immediate_change"] = alternative.immediate_change / 2
    alternative.iloc[0, 0] = np.nan  # pair 0 drops out of the common sample
    result = compare_definitions(original, alternative, "immediate_change")
    assert result["n_pairs"] == 3
    assert np.isclose(result["retained_share"], 0.5)
    assert result["reading"] == "Preserved"


def test_subset_contrast_is_difference_of_team_gaps():
    summary = _summary({1.0: [-0.3, -0.1], 2.0: [-0.3, -0.1]})
    result = subset_contrast(summary, "immediate_change", {0, 2}, {1, 3})
    assert np.isclose(result["estimate"], -0.2)
    assert result["n_teams"] == 2
