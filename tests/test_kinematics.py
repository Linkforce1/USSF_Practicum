"""Spec tests for Phase 2 kinematics.

These are written against the contract in `src/dci/kinematics.py` and they FAIL
until it is implemented -- that is the point. They are the specification, not a
report on it.

Everything here is synthetic: tracks with a known answer, built by hand. No match
data is read, so the whole file runs in under a second and a failure always means
the code is wrong rather than the corpus being odd.

Deliberately NOT pinned: the smoothing window and the polynomial order. Most
assertions are on interior frames, where any reasonable filter agrees.

What IS pinned is the behaviour every choice has to satisfy: correct units, no
velocity across a frame gap, an estimate rather than a zero at run edges, and no
time shift.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.kinematics import (DT, FPS, MAX_PLAUSIBLE_SPEED, POLYORDER,   # noqa: E402
                            SMOOTH_WINDOW, frame_runs, player_velocity,
                            rotate_velocity, frame_flags, speed_qc,
                            velocity_quality)

EDGE = SMOOTH_WINDOW + 2       # frames near a run edge that no test asserts on
TOL = 1e-6


# --------------------------------------------------------------------------- #
# synthetic tracks                                                            #
# --------------------------------------------------------------------------- #

def _track(x, y, frames=None, player="p1", period=1, match="m1", team=10.0,
           owner=10.0):
    """One player's track. x and y are arrays of metres, one per frame."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    f = np.arange(len(x)) if frames is None else np.asarray(frames, int)
    return pd.DataFrame({"match_id": match, "player_id": player,
                         "period_id": period, "frame_id": f,
                         "x": x, "y": y, "team_id": team,
                         "ball_owning_team_id": owner})


def _straight(n=200, vx=5.0, vy=0.0, frames=None, **kw):
    """Constant velocity in metres per second, sampled at FPS."""
    t = (np.arange(n) if frames is None else np.asarray(frames, float)) * DT
    return _track(vx * t, vy * t, frames=frames, **kw)


def _interior(df, col="vx"):
    """Values clear of both run edges, where every differencing scheme agrees."""
    d = df.sort_values("frame_id")
    return d[col].to_numpy()[EDGE:-EDGE]


# --------------------------------------------------------------------------- #
# frame_runs                                                                  #
# --------------------------------------------------------------------------- #

def test_runs_split_on_a_frame_gap():
    """~6% of frame steps are gaps of 20-1,800 frames: the dead-ball periods."""
    tr = _straight(frames=list(range(0, 10)) + list(range(30, 40)), n=20)
    out = frame_runs(tr)
    assert out.run_id.nunique() == 2
    assert sorted(out.groupby("run_id").size()) == [10, 10]
    assert set(out.run_frames) == {10}


def test_runs_do_not_split_on_contiguous_frames():
    out = frame_runs(_straight(n=50))
    assert out.run_id.nunique() == 1
    assert (out.run_frames == 50).all()


def test_runs_are_per_player_not_per_match():
    """A substitute's gap must not chop up a team-mate who never left the pitch."""
    a = _straight(n=40, player="on_all_match")
    b = _straight(frames=list(range(0, 10)) + list(range(30, 40)), n=20,
                  player="substitute")
    out = frame_runs(pd.concat([a, b], ignore_index=True))
    assert out[out.player_id == "on_all_match"].run_id.nunique() == 1
    assert out[out.player_id == "substitute"].run_id.nunique() == 2
    # and the two players never share a run
    assert (out.groupby("run_id").player_id.nunique() == 1).all()


def test_runs_split_between_periods():
    """Teams change ends at half time; a run must not span the break."""
    p1 = _track(np.arange(20.0), np.zeros(20), frames=np.arange(20), period=1)
    p2 = _track(np.arange(20.0), np.zeros(20), frames=np.arange(20, 40), period=2)
    out = frame_runs(pd.concat([p1, p2], ignore_index=True))
    assert out.run_id.nunique() == 2
    assert (out.groupby("run_id").period_id.nunique() == 1).all()


def test_runs_are_independent_of_input_row_order():
    tr = _straight(n=60)
    a = frame_runs(tr).sort_values("frame_id").run_frames.to_numpy()
    b = frame_runs(tr.sample(frac=1, random_state=0)).sort_values("frame_id") \
        .run_frames.to_numpy()
    assert np.array_equal(a, b)


# --------------------------------------------------------------------------- #
# player_velocity -- units and correctness                                    #
# --------------------------------------------------------------------------- #

def test_polyorder_fits_in_the_window():
    """savgol raises if the polynomial order is not below the window length."""
    assert POLYORDER < SMOOTH_WINDOW


def test_units_are_metres_per_second():
    """One metre per FRAME at 10 FPS is ten metres per SECOND. Guards the /dt."""
    tr = _track(np.arange(100.0), np.zeros(100))
    v = player_velocity(tr)
    assert np.allclose(_interior(v, "vx"), float(FPS), atol=1e-3)


def test_constant_velocity_is_recovered_exactly():
    v = player_velocity(_straight(n=200, vx=5.0, vy=0.0))
    assert np.allclose(_interior(v, "vx"), 5.0, atol=1e-3)
    assert np.allclose(_interior(v, "vy"), 0.0, atol=1e-3)
    assert np.allclose(_interior(v, "speed"), 5.0, atol=1e-3)


def test_speed_combines_both_components():
    v = player_velocity(_straight(n=200, vx=3.0, vy=4.0))
    assert np.allclose(_interior(v, "speed"), 5.0, atol=1e-3)


def test_a_stationary_player_has_zero_speed():
    v = player_velocity(_track(np.full(100, 12.5), np.full(100, -7.25)))
    assert np.allclose(_interior(v, "speed"), 0.0, atol=1e-6)


def test_direction_is_signed_not_absolute():
    """SR compares directions, so a player running the other way must come back
    negative, never as a magnitude."""
    v = player_velocity(_straight(n=200, vx=-6.0))
    assert np.allclose(_interior(v, "vx"), -6.0, atol=1e-3)


# --------------------------------------------------------------------------- #
# player_velocity -- the two traps                                            #
# --------------------------------------------------------------------------- #

def test_no_velocity_is_computed_across_a_frame_gap():
    """THE Phase 2 defect. Frames 0-9 then 30-39, 80 m apart: filtering the whole
    column at once invents a 230 m/s sprint across the gap. Nothing may cross it."""
    frames = list(range(0, 10)) + list(range(30, 40))
    x = list(np.arange(10) * 0.5) + list(80 + np.arange(10) * 0.5)
    v = player_velocity(_track(x, np.zeros(20), frames=frames))
    assert v.speed.max(skipna=True) < MAX_PLAUSIBLE_SPEED, "differenced across a gap"
    assert np.isclose(v.speed.max(skipna=True), 5.0, atol=1e-3)
    assert v.run_id.nunique() == 2


def test_run_edges_carry_the_filters_own_estimate():
    """Run edges have no full window either side, so the filter extrapolates from
    the frames it does have. Those estimates are KEPT rather than nulled -- two
    frames per dead-ball boundary is a lot of a match to throw away. They must be
    finite, and on a constant-velocity track they must be right, which is what
    proves the extrapolation is per-run and not reaching into the next run."""
    frames = list(range(0, 30)) + list(range(60, 90))
    v = player_velocity(_straight(frames=frames, n=60, vx=5.0)).sort_values("frame_id")
    assert v.vx.notna().all(), "run edges were nulled"
    assert np.allclose(v.vx.to_numpy(), 5.0, atol=1e-3)
    assert v.run_id.nunique() == 2


def test_a_long_run_loses_no_frames():
    v = player_velocity(_straight(n=300))
    assert v.vx.isna().sum() == 0


def test_runs_too_short_to_filter_are_unknown_not_zero():
    """Below the window length there is nothing to fit. NaN, never 0 -- a zero
    reads downstream as 'stationary', which is a different claim from 'we do not
    know'."""
    frames = list(range(0, 3)) + list(range(40, 90))
    v = player_velocity(_straight(frames=frames, n=53, vx=5.0))
    short = v[v.run_frames < SMOOTH_WINDOW]
    assert len(short) == 3
    assert short.vx.isna().all()
    assert (v.vx.fillna(0) == 0).sum() == v.vx.isna().sum(), "a real 0 where NaN belongs"


def test_velocity_is_not_shifted_in_time():
    """A trailing moving average lags the signal, which quietly biases every
    synchronisation measure and looks fine in a plot. Sine track, known answer:
    the best alignment must be at lag 0 or 1 frame, not 3 or 5."""
    n, period_s, amp = 400, 3.0, 4.0
    t = np.arange(n) * DT
    w = 2 * np.pi / period_s
    v = player_velocity(_track(amp * np.sin(w * t), np.zeros(n))).sort_values("frame_id")

    got = v.vx.to_numpy()
    true = amp * w * np.cos(w * t)
    m = np.isfinite(got)
    m[:EDGE + 6] = False
    m[-(EDGE + 6):] = False

    best_c, best_lag = -2.0, None
    for lag in range(-6, 7):
        c = np.corrcoef(got[m], np.roll(true, lag)[m])[0, 1]
        if c > best_c:
            best_c, best_lag = c, lag
    assert abs(best_lag) <= 1, f"velocity lags the true signal by {best_lag} frames"
    assert best_c > 0.98


def test_smoothing_does_not_flatten_a_real_sprint():
    """Over-smoothing hides the accelerations SR is meant to see."""
    n, period_s, amp = 400, 3.0, 4.0
    t = np.arange(n) * DT
    w = 2 * np.pi / period_s
    v = player_velocity(_track(amp * np.sin(w * t), np.zeros(n)))
    peak_true = amp * w
    peak_got = np.nanmax(np.abs(_interior(v, "vx")))
    assert peak_got > 0.85 * peak_true, f"amplitude attenuated to {peak_got/peak_true:.0%}"


def test_velocity_is_computed_on_raw_coordinates():
    """Two players, identical motion, rotated 180 degrees from each other -- which
    is what the xn/yn convention does to opposing teams. Both must come back with
    the same SPEED; only the signs differ. A function that quietly normalised
    first would make one of them teleport."""
    a = _straight(n=200, vx=5.0, player="a")
    b = _straight(n=200, vx=-5.0, player="b")
    v = player_velocity(pd.concat([a, b], ignore_index=True))
    sa = _interior(v[v.player_id == "a"], "speed")
    sb = _interior(v[v.player_id == "b"], "speed")
    assert np.allclose(sa, 5.0, atol=1e-3) and np.allclose(sb, 5.0, atol=1e-3)


# --------------------------------------------------------------------------- #
# rotate_velocity                                                             #
# --------------------------------------------------------------------------- #

def _vel_frame(vx, vy, frames):
    return pd.DataFrame({"match_id": "m1", "player_id": "p1", "period_id": 1,
                         "frame_id": frames, "vx": vx, "vy": vy,
                         "speed": np.hypot(vx, vy)})


def test_rotation_negates_both_components():
    """Switching ends is a 180-degree rotation. Flipping x alone would mirror left
    and right and corrupt every lateral comparison."""
    v = _vel_frame([3.0, 3.0], [4.0, 4.0], [1, 2])
    rot = pd.DataFrame({"frame_id": [1, 2], "attack_sign": [1, -1]})
    out = rotate_velocity(v, rot).sort_values("frame_id")
    assert np.allclose(out.vxn.to_numpy(), [3.0, -3.0])
    assert np.allclose(out.vyn.to_numpy(), [4.0, -4.0])


def test_rotation_preserves_speed():
    v = _vel_frame([3.0, -1.5], [4.0, 2.0], [1, 2])
    rot = pd.DataFrame({"frame_id": [1, 2], "attack_sign": [-1, -1]})
    out = rotate_velocity(v, rot)
    assert np.allclose(np.hypot(out.vxn, out.vyn), out.speed)


def test_rotation_sign_is_per_frame_not_per_player():
    """The sign belongs to whichever team is defending in that frame, so it can
    change between consecutive frames of one player's run."""
    v = _vel_frame([2.0] * 4, [0.0] * 4, [1, 2, 3, 4])
    rot = pd.DataFrame({"frame_id": [1, 2, 3, 4], "attack_sign": [1, 1, -1, -1]})
    out = rotate_velocity(v, rot).sort_values("frame_id")
    assert np.allclose(out.vxn.to_numpy(), [2.0, 2.0, -2.0, -2.0])


def test_rotation_joins_on_match_and_frame():
    """Frame IDs repeat across matches. A frame-only join turned two rows into
    four with conflicting signs."""
    v = pd.concat([_vel_frame([2.0], [1.0], [1]).assign(match_id="m1"),
                   _vel_frame([2.0], [1.0], [1]).assign(match_id="m2")],
                  ignore_index=True)
    rot = pd.DataFrame({"match_id": ["m1", "m2"], "frame_id": [1, 1],
                        "attack_sign": [1, -1]})
    out = rotate_velocity(v, rot).set_index("match_id")
    assert len(out) == 2
    assert out.loc["m1", "vxn"] == 2.0 and out.loc["m2", "vxn"] == -2.0


def test_rotation_refuses_multi_match_without_match_key():
    v = pd.concat([_vel_frame([2.0], [1.0], [1]).assign(match_id="m1"),
                   _vel_frame([2.0], [1.0], [1]).assign(match_id="m2")],
                  ignore_index=True)
    rot = pd.DataFrame({"frame_id": [1], "attack_sign": [1]})
    try:
        rotate_velocity(v, rot)
    except ValueError:
        return
    raise AssertionError("multi-match rotation without match_id did not raise")


def test_rotation_rejects_duplicate_rotation_rows():
    v = _vel_frame([2.0], [1.0], [1])
    rot = pd.DataFrame({"match_id": ["m1", "m1"], "frame_id": [1, 1],
                        "attack_sign": [1, -1]})
    try:
        rotate_velocity(v, rot)
    except pd.errors.MergeError:
        return
    raise AssertionError("duplicate rotation rows were merged silently")


# --------------------------------------------------------------------------- #
# frame_flags                                                                 #
# --------------------------------------------------------------------------- #

def test_frame_flags_are_one_row_per_frame():
    tr = pd.concat([_straight(n=30, player=f"p{i}") for i in range(4)],
                   ignore_index=True)
    ff = frame_flags(tr)
    assert len(ff) == 30
    assert not ff.duplicated(subset=["match_id", "frame_id"]).any()
    assert (ff.n_tracked == 4).all()


def test_possession_known_marks_null_owner_frames():
    """ball_owning_team_id is populated on 62-73% of frames; null means neither
    team has clear possession, and those frames have no defending team."""
    tr = _straight(n=10)
    tr.loc[tr.frame_id.isin([3, 4, 5]), "ball_owning_team_id"] = np.nan
    ff = frame_flags(tr).sort_values("frame_id")
    assert list(ff.possession_known) == [True] * 3 + [False] * 3 + [True] * 4


def test_flags_are_recorded_not_applied():
    """Standing architectural rule: eligibility is a column, never a deletion, so
    any screen can be undone without recomputing."""
    tr = _straight(n=20)
    tr.loc[tr.frame_id < 5, "ball_owning_team_id"] = np.nan
    assert len(frame_flags(tr)) == 20


def test_no_red_card_column_is_invented():
    """No card EVENTS exist in the local data (game_interruption_* covers
    throw-ins, free kicks, corners, goal kicks and goals only). Sending-offs are
    inferred from on-pitch counts in dci.eligibility, a Phase 3 module, so the
    Phase 2 frame flags must not carry a red-card column."""
    ff = frame_flags(_straight(n=10))
    assert not any("red" in c.lower() or "card" in c.lower() for c in ff.columns)


def test_n_with_velocity_ignores_runs_shorter_than_the_window():
    """A two-frame run gets NaN velocity, so it must not count as available."""
    tr = pd.concat([_straight(n=2, player="short"),
                    _straight(n=2, player="long")], ignore_index=True)
    ff = frame_flags(tr)
    assert (ff.n_with_velocity == 0).all()
    tr = pd.concat([_straight(n=SMOOTH_WINDOW, player="a"),
                    _straight(n=2, player="b")], ignore_index=True)
    ff = frame_flags(tr).set_index("frame_id")
    assert ff.loc[0, "n_with_velocity"] == 1
    assert "in_run" not in ff.columns


# --------------------------------------------------------------------------- #
# speed_qc                                                                    #
# --------------------------------------------------------------------------- #

def test_speed_qc_reports_implausible_speeds_without_clipping():
    """Clipping hides the bug that produced the value. Report it instead."""
    v = player_velocity(_straight(n=200, vx=5.0))
    v.loc[v.index[100], "speed"] = 400.0
    before = v.speed.max()
    qc = speed_qc(v)
    assert float(qc.share_above.iloc[0]) > 0
    assert v.speed.max() == before, "speed_qc mutated its input"


def test_speed_qc_is_clean_on_a_good_track():
    qc = speed_qc(player_velocity(_straight(n=300, vx=6.0)))
    assert float(qc.share_above.iloc[0]) == 0.0
    assert abs(float(qc.max_speed.iloc[0]) - 6.0) < 0.1


def test_speed_qc_counts_frames_runs_and_valid_rows_correctly():
    """frames = unique frames, not player rows; median run length is per run;
    share_above divides by rows that HAVE a velocity."""
    tr = pd.concat([_straight(n=100, player="a"),                    # 1 run of 100
                    _straight(n=20, player="b",
                              frames=list(range(10)) + list(range(50, 60))),
                    _straight(n=2, player="c")],                     # NaN velocity
                   ignore_index=True)
    v = player_velocity(tr)
    v.loc[(v.player_id == "a") & (v.frame_id == 50), "speed"] = 400.0
    qc = speed_qc(v).iloc[0]
    assert qc.frames == 100
    assert qc.player_rows == 122
    assert qc.median_run_frames == 10          # runs of 100, 10, 10, 2
    assert qc.share_above == 1 / 120           # 2 NaN rows excluded
    assert qc.share_nan == 2 / 122


# --------------------------------------------------------------------------- #
# empty input                                                                 #
# --------------------------------------------------------------------------- #

def test_player_velocity_empty_input_returns_shaped_frame():
    empty = _straight(n=5).iloc[0:0]
    out = player_velocity(empty)
    assert out.empty
    assert {"vx", "vy", "speed", "run_id", "run_frames"} <= set(out.columns)


# --------------------------------------------------------------------------- #
# velocity_quality                                                            #
# --------------------------------------------------------------------------- #

def test_edge_overshoot_is_anomalous_without_a_jump():
    """Match 892578, player 22820, frame 27770: the first frame of a run. No raw
    step exceeds 12 m/s (the largest is 11.85), but the filter's edge estimate is
    12.19 m/s. The jump flags alone missed it."""
    x = [18.14, 19.30, 19.98, 20.41, 20.71] + [20.71 + 0.3 * i for i in range(1, 16)]
    y = [-2.01, -2.25, -2.46, -2.63, -2.73] + [-2.73] * 15
    q = velocity_quality(player_velocity(_track(x, y))).sort_values("frame_id")
    first = q.iloc[0]
    assert first.speed > MAX_PLAUSIBLE_SPEED
    assert not q.raw_jump.any() and not q.near_individual_jump.any()
    assert not q.frame_glitch.any()
    assert first.implausible_filtered_speed
    assert first.velocity_anomaly and not first.velocity_valid
    assert q.iloc[EDGE:-EDGE].velocity_valid.all()


def test_position_jump_flags_the_exact_interior_span():
    """A jump on step 29 -> 30 is inside the 5-frame windows centred on 28..31."""
    tr = _straight(n=60, vx=2.0)
    tr.loc[tr.frame_id >= 30, "x"] += 25.0
    q = velocity_quality(player_velocity(tr)).set_index("frame_id")
    assert q.raw_jump.sum() == 1 and q.loc[30, "raw_jump"]
    half = SMOOTH_WINDOW // 2
    assert set(q.index[q.near_individual_jump]) == set(range(30 - half, 30 + half))
    assert not q.frame_glitch.any() and not q.near_frame_glitch.any()
    assert q.loc[list(range(28, 32)), "velocity_anomaly"].all()
    assert q.loc[[10, 50], "velocity_valid"].all()


def _glitch_match(jumpers, n_players=4, match="m1", frame=30):
    parts = []
    for i in range(n_players):
        t = _straight(n=60, vx=2.0, vy=0.1 * i, player=f"p{i}", match=match)
        if i < jumpers:
            t.loc[t.frame_id >= frame, "x"] += 25.0
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def test_frame_glitch_propagates_to_players_who_did_not_jump():
    q = velocity_quality(player_velocity(_glitch_match(jumpers=3)))
    calm = q[q.player_id == "p3"].set_index("frame_id")
    assert not calm.raw_jump.any() and not calm.near_individual_jump.any()
    assert calm.loc[30, "frame_glitch"]
    assert set(calm.index[calm.near_frame_glitch]) == {28, 29, 30, 31}
    assert not calm.loc[[28, 29, 30, 31], "velocity_valid"].any()
    assert calm.loc[[27, 32], "velocity_valid"].all()


def test_two_simultaneous_jumpers_are_not_a_frame_glitch():
    """An identity swap moves two players at once; that is not a frame failure."""
    q = velocity_quality(player_velocity(_glitch_match(jumpers=2)))
    assert not q.frame_glitch.any()
    assert q[q.player_id == "p3"].velocity_valid.iloc[EDGE:-EDGE].all()


def test_frame_glitch_stays_inside_its_match():
    tr = pd.concat([_glitch_match(jumpers=3, match="m1"),
                    _glitch_match(jumpers=0, match="m2")], ignore_index=True)
    q = velocity_quality(player_velocity(tr))
    assert q[q.match_id == "m1"].near_frame_glitch.any()
    assert not q[q.match_id == "m2"].near_frame_glitch.any()


def test_frame_glitch_stays_inside_its_period():
    p1 = _glitch_match(jumpers=3)
    p2 = _glitch_match(jumpers=0)
    p2["period_id"] = 2
    q = velocity_quality(player_velocity(pd.concat([p1, p2], ignore_index=True)))
    assert q[q.period_id == 1].near_frame_glitch.any()
    assert not q[q.period_id == 2].near_frame_glitch.any()


def test_unknown_velocity_is_invalid_but_not_anomalous():
    q = velocity_quality(player_velocity(_straight(n=2)))
    assert q.speed.isna().all()
    assert not q.velocity_anomaly.any() and not q.velocity_valid.any()


def test_velocity_quality_records_and_never_deletes():
    v = player_velocity(_straight(n=40))
    v.loc[v.index[20], "speed"] = 400.0
    before = v.copy()
    q = velocity_quality(v)
    assert len(q) == len(v)
    pd.testing.assert_frame_equal(v, before)          # input untouched
    assert q.speed.max() == 400.0                     # not clipped


def test_velocity_quality_empty_input():
    q = velocity_quality(player_velocity(_straight(n=5).iloc[0:0]))
    assert q.empty
    assert {"raw_jump", "near_individual_jump", "frame_glitch", "near_frame_glitch",
            "implausible_filtered_speed", "velocity_anomaly",
            "velocity_valid"} <= set(q.columns)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"PASS  {name}")
            except NotImplementedError:
                fails += 1; print(f"TODO  {name}")
            except AssertionError as e:
                fails += 1; print(f"FAIL  {name}: {e}")
            except Exception as e:
                fails += 1; print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{fails} not yet passing")
    sys.exit(1 if fails else 0)
