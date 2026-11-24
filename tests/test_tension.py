"""Synthetic tests for spatial stability rate."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.tension import (mark_eligible, pair_distances, resting_length,
                         stability_flags, tension, window_stability_rate)


def _line(frames, spacing=10.0):
    rows = []
    for frame in frames:
        for slot in range(4):
            rows.append({
                "match_id": "m1", "period_id": 1, "def_team": 20,
                "frame_id": frame, "player_id": f"p{slot}", "slot": slot,
                "xn": -35.0, "yn": slot * spacing,
            })
    return pd.DataFrame(rows)


def _window():
    return pd.DataFrame([{
        "window_id": 1, "match_id": "m1", "period_id": 1,
        "def_team": 20, "first_frame": 0, "last_frame": 49,
        "n_frames": 50, "full_length": True, "phase_primary": True,
        "within_one_phase": True, "same_four_all_frames": True,
        "defending_team_coverage": True, "primary_phase_coverage": True,
        "persistent_core_four": True,
        "persistent_core_player_ids": "p0|p1|p2|p3",
        "post_red_card_def": False, "post_red_card_opp": False,
    }])


def test_pair_distances_uses_three_adjacent_pairs():
    pairs = pair_distances(_line([0]))
    assert sorted(pairs.pair) == ["0-1", "1-2", "2-3"]
    assert pairs.set_index("pair").loc["2-3", "d"] == 10.0


def test_zero_variance_reference_is_not_scored_as_instability():
    pairs = mark_eligible(pair_distances(_line(range(50))), _window())
    reference = resting_length(pairs)
    flags = stability_flags(tension(pairs, reference))
    assert not flags.reference_valid.any()
    assert not flags.eligible.any()
    assert not flags.stable.any()
    scored = window_stability_rate(_window(), flags).iloc[0]
    assert scored.n_stab_eligible_unit == 0
    assert np.isnan(scored.stab_rate_unit)


def test_persistent_core_replaces_strict_membership_screen():
    window = _window()
    window["same_four_all_frames"] = False
    flags = mark_eligible(pair_distances(_line([0])), window)
    assert flags.eligible.all()


def test_temporary_noncore_player_is_not_stability_eligible():
    line = _line([0])
    line.loc[line.slot.eq(3), "player_id"] = "p4"
    flags = mark_eligible(pair_distances(line), _window())
    assert flags.eligible.sum() == 2
    assert not flags.loc[
        flags.player_id_a.eq("p4") | flags.player_id_b.eq("p4"), "eligible"
    ].any()


def test_window_rate_reapplies_core_filter_for_overlapping_windows():
    line = _line([0])
    line.loc[line.slot.eq(3), "player_id"] = "p4"
    flags = pair_distances(line)
    flags["eligible"] = True
    flags["stable"] = True
    scored = window_stability_rate(_window(), flags).iloc[0]
    assert scored.n_stab_eligible_unit == 2


def test_external_reference_can_score_held_out_rows():
    pairs = pd.DataFrame({
        "match_id": ["m1", "m1"], "def_team": [20, 20],
        "pair": ["0-1", "0-1"], "d": [11.0, 13.0],
        "eligible": [True, True],
    })
    reference = pd.DataFrame({
        "match_id": ["m1"], "def_team": [20], "pair": ["0-1"],
        "L": [10.0], "sigma": [2.0],
    })
    flags = stability_flags(tension(pairs, reference))
    assert list(flags.stable) == [True, False]
