"""Regression tests for the Phase 1 line-detection pipeline.

Each test pins a defect found in the 2026-09-12 / 2026-09-13 audits. Run from the
repo root:

    python3 -m pytest tests/ -q

The tests are synthetic, build their inputs in memory, and require no match data.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.adjacency import adjacent_pairs                                  # noqa: E402
from dci.tracking import geometric_gk_candidates, defending_team          # noqa: E402
from dci.phases import phase_at, phase_intervals                             # noqa: E402

def test_event_phase_overrides_spurious_tracking_possession_flip():
    """A continuous event possession remains authoritative between its events."""
    tracking = pd.DataFrame([
        {"frame_id": frame, "period_id": 1, "team_id": team,
         "ball_owning_team_id": "B" if frame < 4 else "A"}
        for frame in range(10) for team in ("A", "B")
    ])
    events = pd.DataFrame([
        {"frame_start": 2, "frame_end": 3, "period": 1,
         "phase_index": 7, "team_id": "B"},
        {"frame_start": 6, "frame_end": 7, "period": 1,
         "phase_index": 7, "team_id": "B"},
    ])
    with tempfile.TemporaryDirectory() as t:
        match_dir = Path(t)
        events.to_csv(match_dir / "player_possessions.csv", index=False)

        defenders = defending_team(
            tracking, match_dir).set_index("frame_id").def_team
        assert defenders.loc[2:7].eq("A").all()
        assert defenders.loc[8:9].eq("B").all()

# --------------------------------------------------------------------------- #
# goalkeepers                                                                 #
# --------------------------------------------------------------------------- #


def _synthetic_team_period(keeper_spans, outfield_x, n_frames=600, sign=1):
    """A toy (team, period) block: keepers parked on their line, outfielders ahead.

    `keeper_spans` is a list of (player_id, first_frame, last_frame, x).
    """
    rows = []
    for f in range(n_frames):
        for i, x in enumerate(outfield_x):
            rows.append({"frame_id": f, "player_id": f"out{i}",
                         "x": sign * x + 0.01 * (f % 7), "y": 0.0})
        for pid, f0, f1, x in keeper_spans:
            if f0 <= f <= f1:
                rows.append({"frame_id": f, "player_id": pid,
                             "x": sign * x + 0.01 * (f % 5), "y": 0.0})
    return pd.DataFrame(rows)


def test_geometric_keeper_test_finds_a_substitute_with_no_label():
    """SYNTHETIC. Two keepers over disjoint frame spans; both must be found, in
    both pitch orientations. This is the rule the 894227 match only illustrates."""
    for sign in (1, -1):
        g = _synthetic_team_period(
            keeper_spans=[("gk_start", 0, 399, -45.0), ("gk_sub", 400, 599, -44.0)],
            outfield_x=[-20, -18, -17, -15, -8, -6, -2, 3, 6, 11], sign=sign)
        assert geometric_gk_candidates(g) == {"gk_start", "gk_sub"}, f"sign {sign}"


def test_geometric_keeper_test_does_not_flag_the_deepest_outfielder():
    """SYNTHETIC. With no keeper on the pitch someone is still the deepest player
    in every frame, but only by a metre or two. That must not be called a keeper."""
    g = _synthetic_team_period(keeper_spans=[],
                               outfield_x=[-20, -18.5, -17, -15, -8, -6, -2, 3, 6, 9])
    assert geometric_gk_candidates(g) == set()


def test_keeper_margin_threshold_sits_in_an_empty_band():
    """SYNTHETIC. A sweeper 8 m clear of the back line is still not a keeper; a
    keeper 20 m clear is. The real corpus separation is 15.7 m vs nothing."""
    sweeper = _synthetic_team_period(
        keeper_spans=[("deep_sweeper", 0, 599, -28.0)],
        outfield_x=[-20, -18, -17, -15, -8, -6, -2, 3, 6, 9])
    assert geometric_gk_candidates(sweeper) == set()
    keeper = _synthetic_team_period(
        keeper_spans=[("real_keeper", 0, 599, -40.0)],
        outfield_x=[-20, -18, -17, -15, -8, -6, -2, 3, 6, 9])
    assert geometric_gk_candidates(keeper) == {"real_keeper"}


def test_geometric_keeper_test_ignores_a_brief_appearance():
    """SYNTHETIC. A handful of frames must not be enough to name a keeper."""
    g = _synthetic_team_period(
        keeper_spans=[("gk", 0, 30, -45.0)],
        outfield_x=[-20, -18, -17, -15, -8, -6, -2, 3, 6, 11], n_frames=600)
    assert "gk" not in geometric_gk_candidates(g)


# --------------------------------------------------------------------------- #
# frame identity across matches                                               #
# --------------------------------------------------------------------------- #

def _synthetic_line(match_id, frame_id=100, def_team=7, n=4):
    return pd.DataFrame({
        "match_id": match_id, "period_id": 1, "def_team": def_team,
        "frame_id": frame_id, "slot": range(n), "depth_rank": range(n),
        "player_id": [f"{match_id}_p{i}" for i in range(n)],
        "xn": [-30.0] * n, "yn": np.linspace(-20, 20, n)})


def test_adjacent_pairs_do_not_cross_matches():
    """SYNTHETIC. Defect (2026-09-13): adjacent_pairs joined on frame_id and slot
    only and then dropped match_id, so two matches sharing a frame id produced 12
    pairs instead of 6, some pairing a defender with an opponent from the other
    match."""
    line = pd.concat([_synthetic_line("A"), _synthetic_line("B")], ignore_index=True)
    p = adjacent_pairs(line)
    assert len(p) == 6, f"expected 6 pairs, got {len(p)}"
    assert "match_id" in p.columns
    same = p.player_id_a.str.split("_").str[0] == p.player_id_b.str.split("_").str[0]
    assert same.all(), "a pair spans two matches"
    assert (p.player_id_a.str.split("_").str[0] == p.match_id).all()


def test_adjacent_pairs_do_not_cross_defending_teams():
    """SYNTHETIC. The same frame id can appear for both teams across a turnover."""
    line = pd.concat([_synthetic_line("A", def_team=7), _synthetic_line("A", def_team=9)],
                     ignore_index=True)
    p = adjacent_pairs(line)
    assert len(p) == 6 and set(p.def_team) == {7, 9}


# --------------------------------------------------------------------------- #
# phase construction                                                          #
# --------------------------------------------------------------------------- #

def _synthetic_match_dir(tmp: Path) -> Path:
    """A match directory with only the phase columns player_possessions needs.

    phase_index 1 is deliberately shared by BOTH teams -- the 3.11% case that
    grouping on phase_index alone mislabels.
    """
    rows = [
        # phase_index, period, team_id, out-of-poss type, frame_start, frame_end
        (1, 1, 10, "high_block",   100, 200),
        (1, 1, 20, "low_block",    300, 400),
        (2, 1, 10, "medium_block", 500, 600),
    ]
    pp = pd.DataFrame(rows, columns=["phase_index", "period", "team_id",
                                     "team_out_of_possession_phase_type",
                                     "frame_start", "frame_end"])
    pp["team_in_possession_phase_type"] = "build_up"
    pp["defensive_structure"] = 442
    pp["n_defensive_lines"] = 3
    pp["organised_defense"] = True
    pp["team_shortname"] = pp.team_id.map({10: "AAA", 20: "BBB"})
    d = tmp / "match_synth"
    d.mkdir(parents=True, exist_ok=True)
    pp.to_csv(d / "player_possessions.csv", index=False)
    return d


def test_phase_index_alone_is_not_the_key():
    """SYNTHETIC. One phase_index carrying two teams must yield two intervals."""
    with tempfile.TemporaryDirectory() as t:
        ph = phase_intervals(_synthetic_match_dir(Path(t)))
        assert len(ph) == 3
        one = ph[ph.phase_index == 1]
        assert len(one) == 2 and set(one.phase) == {"high_block", "low_block"}
        assert set(one.att_team) == {10, 20}
        assert set(ph.structure) == {"442"}, "formation must stay a label, not a float"


def test_phase_at_picks_the_interval_where_this_team_defends():
    """SYNTHETIC. Team 20 defends when team 10 has the ball, and vice versa."""
    with tempfile.TemporaryDirectory() as t:
        ph = phase_intervals(_synthetic_match_dir(Path(t)))
        assert phase_at(ph, 150, def_team=20) == (100, 200, "high_block")
        assert phase_at(ph, 150, def_team=10) == (None, None, None)
        assert phase_at(ph, 350, def_team=10) == (300, 400, "low_block")
        assert phase_at(ph, 999, def_team=10) == (None, None, None)
