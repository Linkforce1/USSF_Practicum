"""Synthetic tests for the pair-frame substrate. No tracking data required."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dci.metrics import (all_pairs, build_match_pair_frames, member_frames,
                         pair_frames, pooled_spacing, spacing_histogram)

KEYS = ["match_id", "period_id", "def_team", "frame_id"]
LINE_Y = (-20.0, -7.0, 7.0, 20.0)


def members(velocities, frame_id=1, xn=(-40.0, -41.0, -41.0, -40.0),
            valid=(True, True, True, True), match_id="m1"):
    """Build one frame of four line members with the given velocities."""
    rows = []
    for slot, ((vx, vy), y, x, ok) in enumerate(
            zip(velocities, LINE_Y, xn, valid)):
        rows.append({"match_id": match_id, "period_id": 1, "def_team": 10,
                     "frame_id": frame_id, "player_id": 100 + slot,
                     "slot": slot, "xn": x, "yn": y,
                     "vxn": vx, "vyn": vy,
                     "speed": float(np.hypot(vx, vy)),
                     "velocity_valid": ok, "velocity_anomaly": not ok})
    return pd.DataFrame(rows)


def extras(velocities, frame_id=1, match_id="m1"):
    """Build non-line defending outfielders for the team centroid."""
    rows = []
    for i, (vx, vy) in enumerate(velocities):
        rows.append({"match_id": match_id, "period_id": 1, "def_team": 10,
                     "frame_id": frame_id, "player_id": 200 + i,
                     "slot": np.nan, "xn": 0.0, "yn": 0.0,
                     "vxn": vx, "vyn": vy,
                     "speed": float(np.hypot(vx, vy)),
                     "velocity_valid": True, "velocity_anomaly": False})
    return pd.DataFrame(rows)


def built(line, team=None):
    """Run the substrate over one synthetic frame set."""
    team = line if team is None else pd.concat([line, team], ignore_index=True)
    return pair_frames(member_frames(line, team))


def test_six_pairs_three_adjacent():
    p = built(members([(1.0, 0.0)] * 4))
    assert len(p) == 6
    assert p.adjacent.sum() == 3
    assert (p.slot_a < p.slot_b).all()
    assert sorted(p.pair_slot) == ["0-1", "0-2", "0-3", "1-2", "1-3", "2-3"]
    assert sorted(p.loc[p.adjacent, "pair_slot"]) == ["0-1", "1-2", "2-3"]


def test_pair_frame_key_is_unique():
    line = pd.concat([members([(1.0, 0.0)] * 4, frame_id=f) for f in (1, 2, 3)],
                     ignore_index=True)
    p = built(line)
    assert len(p) == 18
    assert not p.duplicated(KEYS + ["pair_slot"]).any()


def test_identical_velocity_is_fully_agreed_in_absolute_frame():
    p = built(members([(2.0, 1.0)] * 4))
    assert p.cos_abs.to_numpy() == pytest.approx(1.0)
    assert p.ratio_abs.to_numpy() == pytest.approx(1.0)
    assert p.min_speed_abs.to_numpy() == pytest.approx(float(np.hypot(2.0, 1.0)))


def test_opposite_and_orthogonal_directions():
    line = members([(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (1.0, 0.0)])
    p = built(line).set_index("pair_slot")
    assert p.loc["0-1", "cos_abs"] == pytest.approx(-1.0)
    assert p.loc["0-2", "cos_abs"] == pytest.approx(0.0)
    assert p.loc["0-3", "cos_abs"] == pytest.approx(1.0)
    assert p.loc["0-1", "ratio_abs"] == pytest.approx(1.0)


def test_speed_ratio_is_slower_over_faster():
    p = built(members([(1.0, 0.0), (4.0, 0.0), (1.0, 0.0), (1.0, 0.0)]))
    p = p.set_index("pair_slot")
    assert p.loc["0-1", "ratio_abs"] == pytest.approx(0.25)
    assert p.loc["0-1", "min_speed_abs"] == pytest.approx(1.0)


def test_a_stationary_defender_has_no_direction_but_zero_speed_agreement():
    p = built(members([(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (1.0, 0.0)]))
    p = p.set_index("pair_slot")
    assert np.isnan(p.loc["0-1", "cos_abs"])
    assert p.loc["0-1", "ratio_abs"] == pytest.approx(0.0)
    assert p.loc["1-2", "cos_abs"] == pytest.approx(1.0)


def test_two_stationary_defenders_give_nan_on_both_agreements():
    p = built(members([(0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (1.0, 0.0)]))
    p = p.set_index("pair_slot")
    assert np.isnan(p.loc["0-1", "cos_abs"])
    assert np.isnan(p.loc["0-1", "ratio_abs"])


def test_line_centroid_removal_cancels_a_collective_shift():
    p = built(members([(1.5, -0.5)] * 4))
    assert p.speed_rel_line_a.abs().max() == pytest.approx(0.0)
    assert p.cos_rel_line.isna().all()
    assert p.cos_abs.to_numpy() == pytest.approx(1.0)


def test_team_centroid_keeps_a_collective_line_shift_visible():
    line = members([(1.0, 0.0)] * 4)
    p = built(line, extras([(0.0, 0.0)] * 6))
    assert p.speed_rel_team_a.to_numpy() == pytest.approx(0.6)
    assert p.cos_rel_team.to_numpy() == pytest.approx(1.0)
    assert p.speed_rel_line_a.to_numpy() == pytest.approx(0.0)


def test_relative_frames_disagree_by_construction():
    line = members([(2.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)])
    p = built(line, extras([(0.0, 0.0)] * 6)).set_index("pair_slot")
    assert p.loc["0-1", "cos_rel_line"] == pytest.approx(-1.0)
    assert p.loc["0-1", "cos_rel_team"] == pytest.approx(-1.0)
    assert p.loc["1-2", "cos_rel_line"] == pytest.approx(1.0)


def test_separation_geometry():
    p = built(members([(1.0, 0.0)] * 4)).set_index("pair_slot")
    assert p.loc["0-1", "sep"] == pytest.approx(float(np.hypot(1.0, 13.0)))
    assert p.loc["0-1", "sep_lateral"] == pytest.approx(13.0)
    assert p.loc["0-1", "sep_depth"] == pytest.approx(1.0)
    assert (p.sep_lateral >= 0).all()


def test_quality_flags_propagate_to_the_pair():
    line = members([(1.0, 0.0)] * 4, valid=(True, False, True, True))
    p = built(line).set_index("pair_slot")
    assert not p.loc["0-1", "pair_velocity_valid"]
    assert p.loc["0-1", "pair_velocity_anomaly"]
    assert p.loc["0-2", "pair_velocity_valid"]


def test_centroid_counts_record_missing_velocity():
    line = members([(1.0, 0.0)] * 4)
    line.loc[line.slot == 3, ["vxn", "vyn", "speed"]] = np.nan
    m = member_frames(line, line)
    assert m.n_line.eq(4).all()
    assert m.n_line_velocity.eq(3).all()
    assert m.cline_vxn.eq(1.0).all()


def test_pairs_carry_requested_value_columns_only():
    line = members([(1.0, 0.0)] * 4)
    p = all_pairs(line, ["xn"])
    assert {"xn_a", "xn_b", "player_id_a", "slot_b"} <= set(p.columns)
    assert "yn_a" not in p.columns


def test_binned_spacing_recovers_the_exact_quantiles():
    rng = np.random.default_rng(42)
    sep = rng.normal(12.0, 2.5, 20_000).clip(0.1, 59.0)
    pf = pd.DataFrame({"match_id": "m1", "def_team": 10,
                       "pair_slot": "0-1", "sep": sep})
    pooled = pooled_spacing(spacing_histogram(pf)).iloc[0]
    assert pooled.n_pair_frames == len(sep)
    assert pooled.L == pytest.approx(np.median(sep), abs=0.05)
    assert pooled.p10 == pytest.approx(np.quantile(sep, 0.10), abs=0.05)
    assert pooled.p90 == pytest.approx(np.quantile(sep, 0.90), abs=0.05)
    assert pooled.sd == pytest.approx(sep.std(), abs=0.02)


def test_spacing_histograms_pool_across_matches():
    rng = np.random.default_rng(7)
    frames = []
    for match in ("m1", "m2", "m3"):
        frames.append(pd.DataFrame({
            "match_id": match, "def_team": 10, "pair_slot": "0-1",
            "sep": rng.normal(12.0, 2.5, 5_000).clip(0.1, 59.0)}))
    pf = pd.concat(frames, ignore_index=True)
    hist = spacing_histogram(pf)
    assert hist.match_id.nunique() == 3
    pooled = pooled_spacing(hist)
    assert len(pooled) == 1
    assert pooled.iloc[0].n_pair_frames == 15_000
    assert pooled.iloc[0].L == pytest.approx(np.median(pf.sep), abs=0.05)


def test_pair_slots_split_by_group_keys():
    line = pd.concat([members([(1.0, 0.0)] * 4),
                      members([(1.0, 0.0)] * 4, match_id="m2")],
                     ignore_index=True)
    p = built(line)
    pooled = pooled_spacing(spacing_histogram(p), keys=("match_id", "pair_slot"))
    assert len(pooled) == 12
    assert set(pooled.match_id) == {"m1", "m2"}
