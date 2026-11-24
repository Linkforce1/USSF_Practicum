"""Spec tests for the red-card exclusion rule in `src/dci/eligibility.py`.

Synthetic only. Two teams of 11; team "A" loses players on chosen frames.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.eligibility import (RED_CARD_MIN_FRAMES as MIN,       # noqa: E402
                             RED_CARD_MAX_RECOVERY as REC,
                             red_card_flags, red_card_onsets, team_counts)


def _match(n_a, frames=None, match="m1", period_break=None):
    """Tracking where team A has n_a[i] players in frame i; team B always 11."""
    n_a = np.asarray(n_a, int)
    f = np.arange(len(n_a)) if frames is None else np.asarray(frames, int)
    per = np.ones(len(f), int) if period_break is None else np.where(f < period_break, 1, 2)
    rows = []
    for fid, p, k in zip(f, per, n_a):
        for team, size in (("A", k), ("B", 11)):
            for j in range(size):
                rows.append((match, fid, p, f"{team}{j}", team))
    return pd.DataFrame(rows, columns=["match_id", "frame_id", "period_id",
                                       "player_id", "team_id"])


def _onset(tr, **kw):
    on = red_card_onsets(tr, **kw)
    return None if on.empty else int(on.onset_frame.iloc[0])


def test_sustained_drop_is_flagged_to_the_end():
    tr = _match([11] * 1000 + [10] * 700)
    assert _onset(tr) == 1000
    fl = red_card_flags(tr)
    a = fl[fl.team_id == "A"].set_index("frame_id")
    assert not a.loc[:999, "post_red_card"].any()
    assert a.loc[1000:, "post_red_card"].all()


def test_just_short_of_the_threshold_is_not_flagged():
    tr = _match([11] * 100 + [10] * (MIN - 1) + [11] * 100)
    assert _onset(tr) is None


def test_exactly_the_threshold_is_flagged():
    tr = _match([11] * 100 + [10] * MIN)
    assert _onset(tr) == 100


def test_nine_counts_as_short():
    tr = _match([11] * 50 + [9] * MIN)
    assert _onset(tr) == 50


def test_brief_recoveries_do_not_break_the_stretch():
    """825791 pattern, plus tracker ghosts back at 11."""
    n = [11] * 100 + ([10] * 150 + [11] * 3) * 5          # 750 short, 3-frame recoveries
    tr = _match(n)
    assert _onset(tr) == 100


def test_recovery_frames_do_not_count_toward_the_threshold():
    n = [11] * 10 + ([10] * 100 + [11] * REC) * 5 + [11] * 500   # 500 short frames
    assert _onset(_match(n)) is None


def test_long_recovery_splits_the_stretch():
    n = [11] * 10 + [10] * 400 + [11] * (REC + 1) + [10] * 400
    assert _onset(_match(n)) is None
    assert _onset(_match(n), max_recovery=REC + 1) == 10


def test_substitution_blips_never_accumulate():
    """Real teams show ~200-300 isolated 1-5 frame drops per match."""
    rng = np.random.default_rng(0)
    n = np.full(40000, 11)
    n[rng.choice(40000, 300, replace=False)] = 10
    assert _onset(_match(n)) is None


def test_observed_frames_not_frame_span():
    """A dead-ball gap with no rows neither counts nor breaks the stretch."""
    frames = list(range(0, 400)) + list(range(5000, 5300))
    n = [11] * 100 + [10] * 600
    assert _onset(_match(n, frames=frames)) == 100
    # 250 + 300 observed short frames across the gap is NOT enough
    n2 = [11] * 150 + [10] * 550
    assert _onset(_match(n2, frames=frames)) is None


def test_exclusion_carries_into_the_next_period():
    tr = _match([11] * 100 + [10] * 900, period_break=500)
    fl = red_card_flags(tr)
    a = fl[fl.team_id == "A"]
    assert a[a.period_id == 2].post_red_card.all()
    assert red_card_onsets(tr).onset_period.iloc[0] == 1


def test_only_the_short_team_is_flagged():
    fl = red_card_flags(_match([11] * 100 + [10] * 700))
    assert not fl[fl.team_id == "B"].post_red_card.any()


def test_flags_are_recorded_not_applied():
    tr = _match([11] * 100 + [10] * 700)
    fl = red_card_flags(tr)
    assert len(fl) == len(team_counts(tr)) == 2 * 800


def test_matches_are_kept_apart():
    """frame_id repeats across matches; a drop in m1 must not flag m2."""
    tr = pd.concat([_match([11] * 100 + [10] * 700, match="m1"),
                    _match([11] * 800, match="m2")], ignore_index=True)
    fl = red_card_flags(tr)
    assert fl[fl.match_id == "m1"].post_red_card.any()
    assert not fl[fl.match_id == "m2"].post_red_card.any()
    assert len(red_card_onsets(tr)) == 1


def test_temporary_minute_short_is_not_called_a_red_card():
    tr = _match([11] * 100 + [10] * MIN + [11] * 3000)
    assert red_card_onsets(tr).empty


def test_long_elapsed_recovery_breaks_even_if_few_frames_are_observed():
    # One short blip, then only 42 observed healthy frames spread across 1463
    # frame ids, then a terminal sending-off. The onset is the terminal spell,
    # not the early blip (the real 1069221 failure mode).
    frames = (list(range(100)) + [100]
              + list(range(101, 143)) + list(range(1564, 2164)))
    n = [11] * 100 + [10] + [11] * 42 + [10] * 600
    assert _onset(_match(n, frames=frames)) == 1564


def test_diagnostic_share_after_onset():
    on = red_card_onsets(_match([11] * 100 + [10] * 600 + [11] * 3))
    assert abs(on.share_short_after_onset.iloc[0] - 600 / 603) < 1e-9


def test_no_team_short_returns_empty_frame_with_columns():
    on = red_card_onsets(_match([11] * 50))
    assert on.empty and "onset_frame" in on.columns


def test_flags_raise_no_warnings_with_or_without_an_onset():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fl = red_card_flags(_match([11] * 100 + [10] * 700))
        none = red_card_flags(_match([11] * 50))           # no onset anywhere
    assert not fl[fl.team_id == "B"].post_red_card.any()
    assert not none.post_red_card.any() and none.post_red_card.dtype == bool
