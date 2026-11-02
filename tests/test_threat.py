"""Tests for possession-level spatial expected threat."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.threat import (MODEL_SHAPE, actions_in_dci_windows,            # noqa: E402
                        add_possession_xt, load_xt_matrix, predict_xt,
                        scale_coordinates, window_threat_table)


def _linear_x_model(nx=4, ny=2):
    """A deterministic surface whose value is its x-cell index."""
    return np.repeat(np.arange(nx, dtype=float)[:, None], ny, axis=1)


def _possessions():
    return pd.DataFrame({
        "x_start": [-40.0, -40.0, 10.0, -20.0, -30.0, np.nan],
        "y_start": [0.0] * 6,
        "x_end": [40.0, 40.0, 30.0, 20.0, 30.0, 20.0],
        "y_end": [0.0] * 6,
        "team_in_possession_phase_type": [
            "create", "create", "finish", "set_play", "build_up", "create"
        ],
        "end_type": ["pass", "pass", "shot", "pass", "possession_loss", "pass"],
        "pass_outcome": ["successful", "unsuccessful", np.nan, "successful", np.nan,
                         "successful"],
    })


def test_packaged_matrix_is_the_expected_unrotated_surface():
    model = load_xt_matrix()
    assert model.shape == MODEL_SHAPE
    own_goal = predict_xt(-52.0, 0.0, 106.0, 68.0, model=model)
    attacking_goal = predict_xt(52.0, 0.0, 106.0, 68.0, model=model)
    assert attacking_goal > own_goal


def test_coordinates_scale_to_model_pitch_dimensions():
    x, y = scale_coordinates([0.0, 106.0], [0.0, 68.0], 212.0, 136.0)
    assert np.allclose(x, [0.0, 53.0])
    assert np.allclose(y, [0.0, 34.0])


def test_lookup_scales_indexes_and_reports_clipping():
    model = _linear_x_model()
    values, clipped = predict_xt(
        [-106.0, 0.0, 106.0, np.nan],
        [0.0, 0.0, 0.0, 0.0],
        106.0,
        68.0,
        model=model,
        return_clipped=True,
    )
    assert np.allclose(values[:3], [0.0, 2.0, 3.0])
    assert np.isnan(values[3])
    assert clipped.tolist() == [True, False, True, False]


def test_bad_pitch_dimensions_fail_explicitly():
    with pytest.raises(ValueError, match="pitch dimensions"):
        predict_xt(0.0, 0.0, 0.0, 68.0, model=_linear_x_model())


def test_successful_open_play_pass_gets_signed_delta():
    source = _possessions()
    out = add_possession_xt(source, 106.0, 68.0, model=_linear_x_model())
    assert out.loc[0, "xt_delta"] == 3.0
    assert out.loc[0, "xt_action_status"] == "eligible_successful_pass"
    assert "xt_start" not in source, "input frame was mutated"


def test_unsuccessful_pass_never_receives_end_location_credit():
    out = add_possession_xt(_possessions(), 106.0, 68.0, model=_linear_x_model())
    assert out.loc[1, "xt_raw_delta"] == 3.0  # retained only for auditing
    assert np.isnan(out.loc[1, "xt_delta"])
    assert not out.loc[1, "xt_action_eligible"]
    assert out.loc[1, "xt_action_status"] == "unsuccessful_pass"


def test_open_play_shot_keeps_spatial_delta_and_location_value():
    out = add_possession_xt(_possessions(), 106.0, 68.0, model=_linear_x_model())
    assert out.loc[2, "xt_delta"] == 1.0
    assert out.loc[2, "shot_location_xt"] == out.loc[2, "xt_end"]
    assert out.loc[2, "xt_action_status"] == "eligible_shot"


def test_set_plays_losses_and_missing_coordinates_are_excluded():
    out = add_possession_xt(_possessions(), 106.0, 68.0, model=_linear_x_model())
    assert out.loc[3, "xt_action_status"] == "set_play"
    assert out.loc[4, "xt_action_status"] == "possession_loss"
    assert out.loc[5, "xt_action_status"] == "missing_coordinates"
    assert out.loc[[3, 4, 5], "xt_delta"].isna().all()


def test_missing_required_columns_fail_with_names():
    with pytest.raises(ValueError, match="pass_outcome"):
        add_possession_xt(_possessions().drop(columns="pass_outcome"), 106.0, 68.0,
                          model=_linear_x_model())


def _windows():
    return pd.DataFrame({
        "window_id": ["w0", "w1", "w2"],
        "match_id": ["m1"] * 3,
        "period_id": [1] * 3,
        "segment_id": [0] * 3,
        "window_in_segment": [0, 1, 2],
        "first_frame": [0, 10, 60],
        "last_frame": [49, 59, 109],
        "def_team": [20] * 3,
        "phase": ["low_block"] * 3,
        "league": ["wsl"] * 3,
        "DCI_window": [0.2, 0.3, 0.4],
        "DCI_window_smoothed": [0.21, 0.31, 0.41],
    })


def _enriched_actions():
    actions = pd.DataFrame({
        "match_id": ["m1", "m1", "m1", "m1"],
        "period": [1, 1, 1, 1],
        "team_id": [10, 10, 20, 10],
        "frame_end": [20, 55, 20, 200],
        "x_start": [-40.0, 0.0, -40.0, -40.0],
        "y_start": [0.0] * 4,
        "x_end": [40.0, 30.0, 40.0, 40.0],
        "y_end": [0.0] * 4,
        "team_in_possession_phase_type": ["create"] * 4,
        "end_type": ["pass", "shot", "pass", "pass"],
        "pass_outcome": ["successful", np.nan, "successful", "successful"],
    })
    return add_possession_xt(actions, 106.0, 68.0, model=_linear_x_model())


def test_exact_window_join_uses_opponent_endpoint_and_retains_overlap():
    links = actions_in_dci_windows(_windows(), _enriched_actions())
    assert links.groupby("window_id").size().to_dict() == {"w0": 1, "w1": 2}
    assert links["team_id"].eq(10).all(), "defending team's own actions leaked in"
    repeated = links.loc[links.frame_end.eq(20), "window_id"].tolist()
    assert repeated == ["w0", "w1"]


def test_window_table_preserves_empty_windows_and_zero_sum_contract():
    table, links = window_threat_table(_windows(), _enriched_actions())
    assert len(table) == 3 and len(links) == 3
    w0 = table.set_index("window_id").loc["w0"]
    w1 = table.set_index("window_id").loc["w1"]
    w2 = table.set_index("window_id").loc["w2"]
    assert w0.n_opp_possessions == 1 and w0.n_xt_actions == 1
    assert w1.n_opp_possessions == 2 and w1.n_xt_actions == 2 and w1.has_shot
    assert w1.xt_max_gain_conceded == links.loc[links.window_id.eq("w1"), "xt_delta"].max()
    assert w2.n_opp_possessions == 0 and w2.xt_net_conceded == 0.0
    assert not w2.has_observed_action and not w2.has_eligible_xt_action
    assert np.isnan(w2.xt_max_gain_conceded) and np.isnan(w2.shot_location_xt)


def test_window_table_uses_only_eligible_actions_in_threat_sums():
    actions = _enriched_actions()
    actions.loc[0, "xt_action_eligible"] = False
    actions.loc[0, "xt_delta"] = np.nan
    actions.loc[0, "xt_action_status"] = "unsuccessful_pass"
    table, _ = window_threat_table(_windows(), actions)
    w0 = table.set_index("window_id").loc["w0"]
    assert w0.n_opp_possessions == 1
    assert w0.n_xt_actions == 0 and w0.xt_net_conceded == 0.0
