"""Spec tests for Phase 3 windows (`src/dci/windows.py`).

Written against the contract, before the implementation: they FAIL until
windows.py is filled in. Synthetic only -- line tables built by hand with a
known answer; no match data is read.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.windows import (MAX_REPLACEMENT_RUN_FRAMES,             # noqa: E402
                         MIN_CORE_FRAME_SHARE, MIN_DEFENDING_TEAM_SHARE,
                         MIN_PRIMARY_PHASE_SHARE, PRIOR_PHASE_FRAMES,
                         WINDOW_FRAMES, WINDOW_STRIDE_FRAMES,
                         candidate_windows, funnel, membership_columns,
                         phase_columns, phase_coverage_columns,
                         rolling_windows, press_diagnostics, red_card_columns,
                         residual_col, velocity_columns)

W = WINDOW_FRAMES
PLAYERS = ("a", "b", "c", "d")


# --------------------------------------------------------------------------- #
# synthetic builders                                                          #
# --------------------------------------------------------------------------- #

def _line(frames, match="m1", period=1, def_team="D", members=None, xn=None,
          vxn=0.0):
    """Line rows. members(frame) -> 4 player ids; xn(frame, player) -> metres."""
    members = members or (lambda f: PLAYERS)
    rows = []
    for f in frames:
        for slot, p in enumerate(members(f)):
            rows.append({"match_id": match, "period_id": period,
                         "def_team": def_team, "frame_id": int(f),
                         "player_id": p, "slot": slot,
                         "xn": -30.0 if xn is None else float(xn(f, p)),
                         "yn": -15.0 + 10.0 * slot,
                         "vxn": vxn(f, p) if callable(vxn) else vxn})
    return pd.DataFrame(rows)


def _vel(line, invalid=(), missing=()):
    """line joined to velocity_quality columns. invalid/missing: (frame, player)."""
    v = line.copy()
    v["speed"] = 1.0
    v["velocity_anomaly"] = False
    v["velocity_valid"] = True
    for f, p in invalid:
        m = (v.frame_id == f) & (v.player_id == p)
        v.loc[m, ["velocity_anomaly", "velocity_valid"]] = [True, False]
    for f, p in missing:
        m = (v.frame_id == f) & (v.player_id == p)
        v.loc[m, "speed"] = np.nan
        v.loc[m, "velocity_valid"] = False
    return v


def _phases(*intervals, match="m1", att_team="A"):
    """intervals: (fs, fe, phase) for the team ATTACKING against def_team D."""
    return pd.DataFrame([{"match_id": match, "phase_index": i, "period": 1,
                          "att_team": att_team, "phase": ph, "fs": fs, "fe": fe,
                          "organised": True, "structure": "442", "n_lines": 3}
                         for i, (fs, fe, ph) in enumerate(intervals)])


def _frames(frames, match="m1", period=1):
    return pd.DataFrame({"match_id": match, "period_id": period,
                         "frame_id": list(frames)})


def _one(df):
    assert len(df) == 1, f"expected one window, got {len(df)}"
    return df.iloc[0]


# --------------------------------------------------------------------------- #
# candidate_windows                                                           #
# --------------------------------------------------------------------------- #

def test_contiguous_frames_cut_into_full_windows_and_a_kept_tail():
    w = candidate_windows(_line(range(2 * W + 20)))
    assert len(w) == 3
    assert list(w.full_length) == [True, True, False]
    assert list(w.n_frames) == [W, W, 20]
    assert list(w.first_frame) == [0, W, 2 * W]
    assert list(w.last_frame) == [W - 1, 2 * W - 1, 2 * W + 19]


def test_windows_never_cross_a_frame_gap():
    w = candidate_windows(_line(list(range(0, 30)) + list(range(40, 40 + W))))
    assert w.segment_id.nunique() == 2
    assert list(w.first_frame) == [0, 40]
    assert list(w.full_length) == [False, True]


def test_windows_break_on_defending_team_change():
    line = pd.concat([_line(range(0, 30), def_team="D"),
                      _line(range(30, 30 + W), def_team="E")], ignore_index=True)
    w = candidate_windows(line)
    assert len(w) == 2
    assert set(w.def_team) == {"D", "E"}
    assert w.loc[w.def_team == "E", "first_frame"].item() == 30


def test_windows_break_on_period_change():
    line = pd.concat([_line(range(0, 30), period=1),
                      _line(range(30, 30 + W), period=2)], ignore_index=True)
    w = candidate_windows(line)
    assert len(w) == 2 and w.segment_id.nunique() == 2


def test_matches_with_repeated_frame_ids_stay_apart():
    line = pd.concat([_line(range(W), match="m1"), _line(range(W), match="m2")],
                     ignore_index=True)
    w = candidate_windows(line)
    assert len(w) == 2
    keys = ["match_id", "period_id", "def_team", "first_frame"]
    assert not w.duplicated(subset=keys).any()
    assert w.window_id.is_unique


def test_every_frame_belongs_to_exactly_one_window():
    """Recorded, not applied: no frame is lost to the cutting."""
    frames = list(range(0, 73)) + list(range(90, 190))
    w = candidate_windows(_line(frames))
    assert w.n_frames.sum() == len(frames)


def test_rolling_windows_use_50_frames_and_10_frame_stride():
    frames = _frames(range(100))
    defenders = frames[["period_id", "frame_id"]].assign(def_team="D")
    w = rolling_windows(frames, defenders)
    assert list(w.first_frame) == list(range(0, 51, WINDOW_STRIDE_FRAMES))
    assert list(w.last_frame) == list(range(W - 1, 100, WINDOW_STRIDE_FRAMES))
    assert w.n_frames.eq(WINDOW_FRAMES).all() and w.full_length.all()


def test_rolling_defending_team_share_uses_full_window_denominator():
    frames = _frames(range(W))
    defenders = frames[["period_id", "frame_id"]].copy()
    defenders["def_team"] = np.where(defenders.frame_id < 40, "D", "E")
    r = _one(rolling_windows(frames, defenders))
    assert r.def_team == "D"
    assert r.defending_team_share == MIN_DEFENDING_TEAM_SHARE
    assert r.defending_team_coverage


def test_unknown_possession_reduces_defending_team_coverage():
    frames = _frames(range(W))
    defenders = frames.loc[frames.frame_id < 39, ["period_id", "frame_id"]]
    defenders = defenders.assign(def_team="D")
    r = _one(rolling_windows(frames, defenders))
    assert r.defending_team_share == 39 / W
    assert not r.defending_team_coverage


# --------------------------------------------------------------------------- #
# phase_columns                                                               #
# --------------------------------------------------------------------------- #

def test_window_inside_one_phase_gets_its_label():
    line = _line(range(100, 100 + W))
    w = phase_columns(candidate_windows(line), _phases((0, 500, "medium_block")),
                      _frames(range(0, 600)))
    r = _one(w)
    assert r.within_one_phase and r.phase == "medium_block"
    assert r.phase_class == "primary" and r.phase_primary and not r.phase_secondary


def test_window_straddling_a_phase_boundary_is_not_within_one_phase():
    line = _line(range(100, 100 + W))
    ph = _phases((0, 120, "medium_block"), (121, 500, "low_block"))
    r = _one(phase_columns(candidate_windows(line), ph, _frames(range(0, 600))))
    assert not r.within_one_phase


def test_uncovered_window_is_unlabelled_not_primary():
    line = _line(range(100, 100 + W))
    r = _one(phase_columns(candidate_windows(line), _phases((400, 500, "low_block")),
                           _frames(range(0, 600))))
    assert r.phase_class == "unlabelled"
    assert not r.phase_primary and not r.within_one_phase


def test_phase_classes():
    expected = {"low_block": "primary", "high_block": "primary",
                "defending_direct": "secondary", "disruption": "secondary",
                "chaotic": "ineligible", "defending_set_play": "ineligible",
                "defending_transition": "ineligible",
                "defending_quick_break": "ineligible"}
    for label, cls in expected.items():
        line = _line(range(100, 100 + W))
        r = _one(phase_columns(candidate_windows(line), _phases((0, 500, label)),
                               _frames(range(0, 600))))
        assert r.phase_class == cls, label
        assert r.phase_primary == (cls == "primary"), label
        assert r.phase_secondary == (cls == "secondary"), label


def test_only_intervals_where_the_other_team_attacks_apply():
    """An interval in which D itself is in possession says nothing about D
    defending."""
    line = _line(range(100, 100 + W))
    ph = _phases((0, 500, "low_block"), att_team="D")
    r = _one(phase_columns(candidate_windows(line), ph, _frames(range(0, 600))))
    assert r.phase_class == "unlabelled"


def test_phase_age_counts_frames_since_phase_start():
    ph = _phases((100, 900, "low_block"))
    mf = _frames(range(0, 1000))
    old = _one(phase_columns(candidate_windows(_line(range(100 + PRIOR_PHASE_FRAMES,
                                                          100 + PRIOR_PHASE_FRAMES + W))),
                             ph, mf))
    assert old.phase_age_frames == PRIOR_PHASE_FRAMES and old.prior_phase_5s
    young = _one(phase_columns(candidate_windows(_line(range(120, 120 + W))), ph, mf))
    assert young.phase_age_frames == 20 and not young.prior_phase_5s


def test_phase_age_is_cut_by_a_tracking_gap():
    """Frames 130-139 are absent from tracking: only 140-149 precede the window."""
    ph = _phases((0, 900, "low_block"))
    mf = _frames(list(range(0, 130)) + list(range(140, 1000)))
    r = _one(phase_columns(candidate_windows(_line(range(150, 150 + W))), ph, mf))
    assert r.phase_age_frames == 10 and not r.prior_phase_5s


def test_phase_age_ignores_missing_possession_inside_tracking():
    """The line (which needs a known possessor) has a hole at 130-139, but
    tracking is continuous, so the phase age still runs from the phase start."""
    ph = _phases((0, 900, "low_block"))
    line = _line(list(range(150, 150 + W)))
    r = _one(phase_columns(candidate_windows(line), ph, _frames(range(0, 1000))))
    assert r.phase_age_frames == 150 and r.prior_phase_5s


def test_phase_age_is_cut_by_the_period_start():
    ph = _phases((0, 900, "low_block"))
    mf = pd.concat([_frames(range(0, 120), period=1),
                    _frames(range(120, 1000), period=2)], ignore_index=True)
    line = _line(range(130, 130 + W), period=2)
    r = _one(phase_columns(candidate_windows(line), ph, mf))
    assert r.phase_age_frames == 10 and not r.prior_phase_5s


def test_recorded_context_is_carried_not_screened():
    line = _line(range(100, 100 + W))
    ph = _phases((0, 500, "low_block"))
    ph["organised"] = np.nan
    r = _one(phase_columns(candidate_windows(line), ph, _frames(range(0, 600))))
    assert pd.isna(r.organised) and r.structure == "442"
    assert r.phase_primary      # a missing organised_defense does not fail anything


def test_primary_phase_coverage_passes_at_exactly_eighty_percent():
    frames = _frames(range(W))
    defenders = frames[["period_id", "frame_id"]].assign(def_team="D")
    windows = rolling_windows(frames, defenders)
    phases = _phases((10, W - 1, "low_block"))
    r = _one(phase_coverage_columns(
        phase_columns(windows, phases, frames), phases))
    assert r.primary_phase_share == MIN_PRIMARY_PHASE_SHARE
    assert r.primary_phase_coverage
    assert r.dominant_primary_phase == "low_block"


def test_primary_phase_coverage_fails_below_eighty_percent():
    frames = _frames(range(W))
    defenders = frames[["period_id", "frame_id"]].assign(def_team="D")
    windows = rolling_windows(frames, defenders)
    phases = _phases((11, W - 1, "low_block"))
    r = _one(phase_coverage_columns(
        phase_columns(windows, phases, frames), phases))
    assert r.primary_phase_share == 39 / W
    assert not r.primary_phase_coverage


# --------------------------------------------------------------------------- #
# membership_columns                                                          #
# --------------------------------------------------------------------------- #

def test_stable_membership():
    line = _line(range(W))
    r = _one(membership_columns(candidate_windows(line), line))
    assert r.same_four_all_frames
    assert r.persistent_core_four
    assert r.min_core_frame_share == 1.0
    assert r.longest_replacement_run_frames == 0
    assert r.persistent_core_player_ids == "a|b|c|d"
    assert r.n_distinct_member_sets == 1 and r.n_membership_changes == 0
    assert pd.isna(r.first_change_frame)


def test_one_substitution_into_the_line():
    line = _line(range(W), members=lambda f: PLAYERS if f < 20 else ("a", "b", "c", "e"))
    r = _one(membership_columns(candidate_windows(line), line))
    assert not r.same_four_all_frames
    assert r.n_distinct_member_sets == 2 and r.n_membership_changes == 1
    assert r.first_change_frame == 20
    assert not r.persistent_core_four


def test_brief_line_detector_replacement_keeps_persistent_core_eligible():
    alt = ("a", "b", "c", "e")
    start = W - MAX_REPLACEMENT_RUN_FRAMES
    line = _line(range(W), members=lambda f: alt if f >= start else PLAYERS)
    r = _one(membership_columns(candidate_windows(line), line))
    assert not r.same_four_all_frames
    assert r.persistent_core_four
    assert r.min_core_frame_share == MIN_CORE_FRAME_SHARE
    assert r.longest_replacement_run_frames == MAX_REPLACEMENT_RUN_FRAMES
    assert r.n_noncore_player_frames == MAX_REPLACEMENT_RUN_FRAMES


def test_long_replacement_run_fails_persistent_core():
    alt = ("a", "b", "c", "e")
    line = _line(range(W), members=lambda f: alt if f >= W - 11 else PLAYERS)
    r = _one(membership_columns(candidate_windows(line), line))
    assert not r.persistent_core_four
    assert r.min_core_frame_share < MIN_CORE_FRAME_SHARE
    assert r.longest_replacement_run_frames == 11


def test_swap_out_and_back_counts_two_changes_two_sets():
    alt = ("a", "b", "c", "e")
    line = _line(range(W), members=lambda f: alt if 20 <= f < 30 else PLAYERS)
    r = _one(membership_columns(candidate_windows(line), line))
    assert r.n_distinct_member_sets == 2 and r.n_membership_changes == 2
    assert r.first_change_frame == 20


def test_slot_reordering_is_not_a_membership_change():
    """Membership is a SET: two players crossing over changes slots, not members."""
    line = _line(range(W), members=lambda f: PLAYERS if f < 25 else ("b", "a", "c", "d"))
    r = _one(membership_columns(candidate_windows(line), line))
    assert r.same_four_all_frames and r.n_membership_changes == 0


# --------------------------------------------------------------------------- #
# velocity_columns                                                            #
# --------------------------------------------------------------------------- #

def test_all_valid_velocity():
    line = _line(range(W))
    r = _one(velocity_columns(candidate_windows(line), _vel(line)))
    assert r.all_velocity_valid
    assert (r.n_invalid_rows, r.n_anomaly_rows, r.n_missing_rows) == (0, 0, 0)


def test_one_anomalous_row_fails_the_window():
    line = _line(range(W))
    r = _one(velocity_columns(candidate_windows(line), _vel(line, invalid=[(10, "b")])))
    assert not r.all_velocity_valid
    assert (r.n_invalid_rows, r.n_anomaly_rows, r.n_missing_rows) == (1, 1, 0)


def test_missing_velocity_is_invalid_but_not_anomalous():
    line = _line(range(W))
    r = _one(velocity_columns(candidate_windows(line), _vel(line, missing=[(3, "a")])))
    assert not r.all_velocity_valid
    assert (r.n_invalid_rows, r.n_anomaly_rows, r.n_missing_rows) == (1, 0, 1)


# --------------------------------------------------------------------------- #
# red_card_columns                                                            #
# --------------------------------------------------------------------------- #

def _rc(onset_team=None, onset=None, frames=range(2 * W)):
    rows = [{"match_id": "m1", "team_id": t, "frame_id": f,
             "post_red_card": t == onset_team and f >= onset}
            for t in ("D", "A") for f in frames]
    return pd.DataFrame(rows)


def test_defending_team_red_card():
    w = candidate_windows(_line(range(2 * W)))
    out = red_card_columns(w, _rc("D", W)).sort_values("first_frame")
    assert list(out.post_red_card_def) == [False, True]
    assert not out.post_red_card_opp.any()


def test_attacking_team_red_card():
    w = candidate_windows(_line(range(2 * W)))
    out = red_card_columns(w, _rc("A", W)).sort_values("first_frame")
    assert list(out.post_red_card_opp) == [False, True]
    assert not out.post_red_card_def.any()


def test_onset_inside_a_window_flags_it():
    w = candidate_windows(_line(range(W)))
    r = _one(red_card_columns(w, _rc("D", W - 1, frames=range(W))))
    assert r.post_red_card_def


# --------------------------------------------------------------------------- #
# press_diagnostics                                                           #
# --------------------------------------------------------------------------- #

def test_flat_line_has_no_residual():
    line = _line(range(W))
    r = _one(press_diagnostics(candidate_windows(line), _vel(line)))
    assert r.depth_spread_max == 0 and r.max_residual == 0
    for L in (3.0, 5.0, 8.0):
        assert r[residual_col("frames", L)] == 0
        assert r[residual_col("longest", L)] == 0
        assert pd.isna(r[residual_col("mean_vxn", L)])


def test_one_defender_stepping_out():
    """d is 6 m ahead of the other three on frames 20-29, moving upfield at 3 m/s."""
    step = lambda f, p: -24.0 if (p == "d" and 20 <= f < 30) else -30.0   # noqa: E731
    vx = lambda f, p: 3.0 if (p == "d" and 20 <= f < 30) else 0.0         # noqa: E731
    line = _line(range(W), xn=step, vxn=vx)
    r = _one(press_diagnostics(candidate_windows(line), _vel(line)))
    assert abs(r.max_residual - 6.0) < 1e-9
    assert abs(r.depth_spread_max - 6.0) < 1e-9
    assert r[residual_col("frames", 5.0)] == 10
    assert r[residual_col("longest", 5.0)] == 10
    assert abs(r[residual_col("mean_vxn", 5.0)] - 3.0) < 1e-9
    assert r[residual_col("frames", 8.0)] == 0


def test_longest_run_is_the_longest_contiguous_stretch():
    ahead = lambda f, p: (  # noqa: E731
        -24.0 if p == "d" and (10 <= f < 14 or 30 <= f < 37) else -30.0
    )
    line = _line(range(W), xn=ahead)
    r = _one(press_diagnostics(candidate_windows(line), _vel(line)))
    assert r[residual_col("frames", 5.0)] == 11
    assert r[residual_col("longest", 5.0)] == 7


def test_a_defender_dropping_deeper_is_not_a_press_residual():
    deep = lambda f, p: -36.0 if p == "a" else -30.0   # noqa: E731
    line = _line(range(W), xn=deep)
    r = _one(press_diagnostics(candidate_windows(line), _vel(line)))
    assert r.depth_spread_max == 6.0
    assert r[residual_col("frames", 3.0)] == 0     # others are only +2 m ahead


def test_no_press_screen_exists_yet():
    line = _line(range(W))
    out = press_diagnostics(candidate_windows(line), _vel(line))
    assert not any("press" in c and ("inelig" in c or "screen" in c) for c in out.columns)
    assert not funnel(_screened(1)).screen.str.contains("press").any()


# --------------------------------------------------------------------------- #
# funnel                                                                      #
# --------------------------------------------------------------------------- #

def _screened(n=10):
    w = pd.DataFrame({
        "full_length": [True] * n,
        "defending_team_coverage": [True] * n,
        "primary_phase_coverage": [True] * n,
        "all_velocity_valid": [True] * n,
        "post_red_card_def": [False] * n,
        "post_red_card_opp": [False] * n,
        "same_four_all_frames": [True] * n,
        "persistent_core_four": [True] * n,
    })
    return w


def test_funnel_marginal_and_cumulative_counts():
    w = _screened(10)
    w.loc[[0, 1], "full_length"] = False
    w.loc[[1, 2, 3], "persistent_core_four"] = False          # 1 overlaps
    w.loc[[4], "post_red_card_opp"] = True
    f = funnel(w).set_index("screen")
    assert f.loc["candidates", "survivors"] == 10
    assert f.loc["full_length", "fail_marginal"] == 0.2
    assert f.loc["full_length", "survivors"] == 8
    assert f.loc["no_red_card_opp", "survivors"] == 7
    assert f.loc["persistent_core_four", "fail_marginal"] == 0.3
    assert f.loc["persistent_core_four", "survivors"] == 5
    assert f.loc["persistent_core_four", "survivors_share"] == 0.5


def test_funnel_order_is_fixed_and_survivors_never_increase():
    f = funnel(_screened(10))
    assert list(f.screen) == [
        "candidates", "full_length", "defending_team_share",
        "primary_phase_share", "all_velocity_valid",
        "no_red_card_def", "no_red_card_opp", "persistent_core_four",
    ]
    assert f.survivors.is_monotonic_decreasing


def test_funnel_does_not_delete_windows():
    w = _screened(10)
    w.loc[0, "full_length"] = False
    before = w.copy()
    funnel(w)
    pd.testing.assert_frame_equal(w, before)
