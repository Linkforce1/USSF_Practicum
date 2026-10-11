"""Regression tests for press-cover joint DCI aggregation."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.press_cover.pipeline import (  # noqa: E402
    apply_eligibility,
    shared_frame_rates,
    team_match_summary,
)


def _window_metrics():
    # Sync and stability each pass on 3/4 frames, but overlap on only 2/4.
    frames = pd.DataFrame({
        "window_id": ["m_0000"] * 4,
        "E_scored": [True] * 4,
        "I_unit": [True, True, True, False],
        "S": [1.0, 1.0, 0.0, 1.0],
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


def test_window_dci_uses_observed_joint_frames():
    metrics = _window_metrics().iloc[0]

    assert metrics.eligible
    assert metrics.n_sync_frames == 3
    assert metrics.n_stable_frames == 3
    assert metrics.n_joint_frames == 2
    assert metrics.n_scored_frames == 4
    assert metrics.DCI_window == 0.5
    assert metrics.DCI_window != metrics.SR_window * metrics.StabRate_window


def test_team_match_dci_pools_joint_counts():
    metrics = _window_metrics()
    windows = pd.DataFrame({
        "match_id": ["m"],
        "window_id": ["m_0000"],
        "defending_team_id": [1.0],
        "press_without_cover": [False],
    })

    summary = team_match_summary(windows, metrics).iloc[0]

    assert summary.n_joint_frames == 2
    assert summary.n_scored_frames == 4
    assert summary.DCI_pooled == 0.5


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS  {test.__name__}")
