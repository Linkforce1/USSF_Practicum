"""Regression tests for press-cover joint DCI aggregation."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.press_cover.pipeline import (  # noqa: E402
    apply_eligibility,
    shared_frame_rates,
    team_match_summary,
)


def _window_metrics(stable=(1.0, 1.0, 0.0, 1.0)):
    # Sync and stability each pass on 3/4 frames, but overlap on only 2/4.
    # The sync table's n_unit (3) comes from sync-scoreable frames; on the
    # shared frames the most common unit size is 2.
    frames = pd.DataFrame({
        "window_id": ["m_0000"] * 4,
        "E_scored": [True] * 4,
        "I_unit": [True, True, True, False],
        "n_unit_frame": [2, 2, 3, 2],
        "S": list(stable),
    })
    sync = pd.DataFrame({
        "window_id": ["m_0000"],
        "n_unit": [3],
        "n_coverers": [2],
        "n_eligible_sync_frames": [4],
        "n_sync_frames": [3],
        "SR_window": [0.75],
        "SR_norm": [0.75 ** (1 / 3)],
        "presser_on_task_rate": [1.0],
    })
    return apply_eligibility(shared_frame_rates(frames, sync))


def test_n_unit_uses_shared_frames():
    metrics = _window_metrics().iloc[0]

    assert metrics.n_unit == 2
    assert np.isclose(metrics.SR_norm, 0.75 ** 0.5)


def test_window_dci_is_geometric_mean_of_window_rates():
    metrics = _window_metrics().iloc[0]

    assert metrics.eligible
    assert np.isclose(metrics.DCI_window,
                      np.sqrt(metrics.SR_norm * metrics.StabRate_window))


def test_joint_rate_is_kept_as_diagnostic():
    metrics = _window_metrics().iloc[0]

    assert metrics.n_joint_frames == 2
    assert metrics.n_scored_frames == 4
    assert metrics.JointRate_window == 0.5


def test_smoothed_dci_uses_smoothed_counts():
    metrics = _window_metrics().iloc[0]
    sr_norm_s, stab_s = (3.5 / 5) ** 0.5, 3.5 / 5

    assert np.isclose(metrics.DCI_window_smoothed, np.sqrt(sr_norm_s * stab_s))


def test_smoothing_lifts_a_zero_component():
    metrics = _window_metrics(stable=(0.0, 0.0, 0.0, 0.0)).iloc[0]

    assert metrics.StabRate_window == 0.0
    assert metrics.DCI_window == 0.0
    assert metrics.DCI_window_smoothed > 0.0


def test_team_match_dci_is_geometric_mean_of_pooled_rates():
    metrics = _window_metrics()
    windows = pd.DataFrame({
        "match_id": ["m"],
        "window_id": ["m_0000"],
        "defending_team_id": [1.0],
        "press_without_cover": [False],
    })

    summary = team_match_summary(windows, metrics).iloc[0]

    assert np.isclose(summary.DCI_pooled,
                      np.sqrt(summary.SR_norm_pooled * summary.StabRate_pooled))
    assert summary.JointRate_pooled == 0.5


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
