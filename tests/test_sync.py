"""Synthetic tests for temporal synchronization rate."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.sync import (MIN_PAIR_FRAMES, sync_flags, velocity_pairs,
                      window_sync_rate)


def _line(frames, velocities):
    rows = []
    for frame in frames:
        for slot, (vx, vy) in enumerate(velocities(frame)):
            rows.append({
                "match_id": "m1", "period_id": 1, "def_team": 20,
                "frame_id": frame, "player_id": f"p{slot}", "slot": slot,
                "vxn": vx, "vyn": vy, "speed": float(np.hypot(vx, vy)),
            })
    return pd.DataFrame(rows)


def _window(first=0, last=49):
    return pd.DataFrame([{
        "window_id": 1, "match_id": "m1", "period_id": 1,
        "def_team": 20, "first_frame": first, "last_frame": last,
        "n_frames": last - first + 1, "full_length": last - first + 1 == 50,
        "persistent_core_player_ids": "p0|p1|p2|p3",
    }])


def test_velocity_pairs_uses_the_three_adjacent_pairs():
    line = _line([0], lambda _: [(2.0, 0.0)] * 4)
    pairs = velocity_pairs(line)
    assert sorted(pairs.pair_slot) == ["0-1", "1-2", "2-3"]
    assert len(pairs) == 3


def test_sync_flag_requires_direction_and_speed_agreement():
    line = _line([0], lambda _: [(2.0, 0.0), (2.0, 0.0),
                                      (0.0, 2.0), (0.0, 0.5)])
    flags = sync_flags(velocity_pairs(line)).set_index("pair_slot")
    assert flags.loc["0-1", "in_sync"]
    assert not flags.loc["1-2", "in_sync"]
    assert flags.loc["2-3", "eligible"]
    assert flags.loc["2-3", "mixed_activity"]
    assert not flags.loc["2-3", "in_sync"]


def test_stationary_window_is_scored_but_movement_coverage_is_recorded():
    def velocities(frame):
        speed = 2.0 if frame < MIN_PAIR_FRAMES - 1 else 0.0
        return [(speed, 0.0)] * 4

    flags = sync_flags(velocity_pairs(_line(range(50), velocities)))
    scored = window_sync_rate(_window(), flags).iloc[0]
    assert scored.n_pairs_active == 0
    assert not scored.movement_sufficient
    assert scored.sync_eligible
    assert scored.sync_rate_unit == 1.0
    assert scored.sync_activity_share == (3 * (MIN_PAIR_FRAMES - 1)) / 150


def test_mixed_activity_is_scored_as_not_synchronized():
    line = _line(range(50), lambda _: [(2.0, 0.0), (0.0, 0.0),
                                          (0.0, 0.0), (0.0, 0.0)])
    scored = window_sync_rate(
        _window(), sync_flags(velocity_pairs(line))).iloc[0]
    assert scored.sync_eligible
    assert scored.n_mixed_activity_unit == 50
    assert scored.sync_rate_unit == 2 / 3


def test_fully_synchronized_window_scores_one():
    line = _line(range(50), lambda _: [(2.0, 0.0)] * 4)
    scored = window_sync_rate(
        _window(), sync_flags(velocity_pairs(line))).iloc[0]
    assert scored.sync_eligible
    assert scored.n_sync_eligible_unit == 150
    assert scored.sync_rate_unit == 1.0


def test_temporary_noncore_player_is_excluded_from_sync_rate():
    line = _line([0], lambda _: [(2.0, 0.0)] * 4)
    line.loc[line.slot.eq(3), "player_id"] = "p4"
    scored = window_sync_rate(
        _window(0, 0), sync_flags(velocity_pairs(line))).iloc[0]
    assert scored.n_sync_eligible_unit == 2
