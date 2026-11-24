"""Regression tests for the disruption-and-recovery analysis helpers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dci.disruption_recovery import (anchor_passes_to_blocks,  # noqa: E402
                                     score_event_panel,
                                     summarize_events)


def test_pass_anchor_uses_latest_pre_event_window():
    passes = pd.DataFrame({
        "match_id": ["1"], "period_id": [1], "att_team": [20.0],
        "event_frame": [120], "event_key": ["1:1:120:0"],
        "line_break": [True], "phase_end_frame": [200],
    })
    windows = pd.DataFrame({
        "window_id": [1, 2, 3], "period_id": [1, 1, 1],
        "def_team": [10.0, 10.0, 20.0],
        "first_frame": [51, 61, 51], "last_frame": [100, 110, 100],
        "phase": ["medium_block", "medium_block", "medium_block"],
        "phase_age_frames": [30, 40, 30],
        "persistent_core_player_ids": ["1|2|3|4", "1|2|3|4", "5|6|7|8"],
        "league": ["nwsl", "nwsl", "nwsl"],
    })
    anchored = anchor_passes_to_blocks(passes, windows)
    assert len(anchored) == 1
    assert anchored.anchor_window_id.iloc[0] == 2
    assert anchored.anchor_last_frame.iloc[0] == 110
    assert anchored.def_team.iloc[0] == 10.0


def _constant_state() -> pd.DataFrame:
    rows = []
    for frame in range(1, 201):
        for player, y in zip(("1", "2", "3", "4"), (0.0, 10.0, 20.0, 30.0)):
            rows.append({
                "frame_id": frame, "player_id": player, "team_id": 10.0,
                "xn": 0.0, "yn": y, "vxn": 0.0, "vyn": 0.0, "speed": 0.0,
                "velocity_valid": True,
            })
    return pd.DataFrame(rows)


def test_frozen_core_panel_scores_stationary_stable_unit_as_one():
    event = pd.Series({
        "pair_id": 0, "event_key": "1:1:100:0", "event_group": "line_break",
        "match_id": "1", "period_id": 1, "def_team": 10.0,
        "anchor_league": "nwsl", "anchor_phase": "medium_block",
        "anchor_first_frame": 41, "anchor_last_frame": 90,
        "anchor_persistent_core_player_ids": "1|2|3|4",
        "event_frame": 100, "phase_end_frame": 200,
    })
    windows = pd.DataFrame({
        "period_id": [1], "def_team": [10.0],
        "first_frame": [1], "last_frame": [200],
    })
    reference = pd.DataFrame({
        "reference_level": ["team"] * 3,
        "def_team": [10.0] * 3,
        "phase": ["medium_block"] * 3,
        "pair": ["0-1", "1-2", "2-3"],
        "L": [10.0] * 3, "sigma": [1.0] * 3,
    })
    panel = score_event_panel(event, _constant_state(), windows, reference)
    assert len(panel) == 16
    assert panel.scoreable.all()
    assert np.allclose(panel.sync_rate, 1.0)
    assert np.allclose(panel.stability_rate, 1.0)
    assert np.allclose(panel.DCI_1s, 1.0)
    assert panel.canonical_block_eligible.all()


def test_event_summary_uses_four_baseline_seconds_and_post_nadir():
    seconds = np.arange(-5, 11)
    dci = np.ones(len(seconds), dtype=float)
    dci[seconds == 1] = 0.7
    panel = pd.DataFrame({
        "pair_id": 0, "event_key": "e", "event_group": "line_break",
        "match_id": "1", "def_team": 10.0, "league": "nwsl",
        "phase": "medium_block", "relative_second": seconds,
        "DCI_1s": dci, "sync_rate": dci, "stability_rate": dci,
        "possession_continues": True, "canonical_block_eligible": True,
        "scoreable": True,
    })
    summary = summarize_events(panel).iloc[0]
    assert summary.baseline_dci == 1.0
    assert np.isclose(summary.maximum_dci_decline, 0.3)
    assert summary.meaningful_disruption
    assert summary.recovery_second == 2.0
    assert summary.recovered_within_5s == 1.0


def test_recovery_is_censored_when_possession_ends_before_five_seconds():
    seconds = np.arange(-5, 11)
    continues = seconds <= 2
    dci = np.where(continues, 1.0, np.nan)
    dci[seconds == 1] = 0.6
    dci[seconds == 2] = 0.7
    panel = pd.DataFrame({
        "pair_id": 0, "event_key": "e", "event_group": "line_break",
        "match_id": "1", "def_team": 10.0, "league": "nwsl",
        "phase": "medium_block", "relative_second": seconds,
        "DCI_1s": dci, "sync_rate": dci, "stability_rate": dci,
        "possession_continues": continues,
        "canonical_block_eligible": continues, "scoreable": continues,
    })
    summary = summarize_events(panel).iloc[0]
    assert summary.meaningful_disruption
    assert np.isnan(summary.recovered_within_5s)

