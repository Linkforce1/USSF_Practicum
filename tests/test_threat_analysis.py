"""Tests for Phase 9 window-level statistical helpers."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dci.threat_analysis import (add_nonoverlap_cohort,                 # noqa: E402
                                 assert_nonoverlap_cohorts,
                                 cluster_rank_bootstrap_spearman,
                                 cohort_correlation_table,
                                 correlation_table, dci_decile_table)


def _analysis_table():
    rows = []
    for match in range(8):
        for window in range(20):
            dci = (window + match / 10) / 20
            rows.append({
                "match_id": f"m{match}",
                "def_team": match % 2,
                "period_id": 1,
                "segment_id": 0,
                "window_in_segment": window,
                "first_frame": window * 10,
                "last_frame": window * 10 + 49,
                "league": "wsl" if match < 4 else "nwsl",
                "DCI_window": dci,
                "DCI_window_smoothed": dci * 0.98 + 0.01,
                "xt_net_conceded": 1 - dci,
                "xt_max_gain_conceded": 1 - dci / 2,
            })
    return pd.DataFrame(rows)


def test_cluster_bootstrap_is_deterministic_and_contains_strong_negative_result():
    df = _analysis_table()
    first = cluster_rank_bootstrap_spearman(
        df, "DCI_window", "xt_net_conceded", n_boot=200, seed=4
    )
    second = cluster_rank_bootstrap_spearman(
        df, "DCI_window", "xt_net_conceded", n_boot=200, seed=4
    )
    assert first == second
    assert first[1] < -0.95


def test_correlation_table_reports_combined_and_leagues():
    result = correlation_table(
        _analysis_table(), outcomes=["xt_net_conceded"], n_boot=100
    )
    assert set(result.group) == {"Combined", "WSL", "NWSL"}
    assert (result.spearman_rho < -0.99).all()
    assert (result.n_matches > 1).all()


def test_correlation_table_can_omit_constant_subgroups():
    df = _analysis_table()
    df.loc[df.league.eq("wsl"), "constant_in_wsl"] = 0.0
    df.loc[df.league.eq("nwsl"), "constant_in_wsl"] = df.loc[
        df.league.eq("nwsl"), "DCI_window"
    ]
    result = correlation_table(
        df, outcomes=["constant_in_wsl"], n_boot=100, skip_invalid=True
    )
    assert set(result.group) == {"Combined", "NWSL"}


def test_five_cohorts_are_nonoverlapping_and_all_reported():
    df = add_nonoverlap_cohort(_analysis_table())
    assert set(df.nonoverlap_cohort) == set(range(5))
    assert_nonoverlap_cohorts(df)
    result = cohort_correlation_table(df, outcomes=["xt_net_conceded"])
    assert set(result.cohort) == set(range(5))
    assert len(result) == 15  # combined + two leagues, five cohorts each


def test_deciles_cover_every_row_and_are_within_group():
    df = _analysis_table()
    result = dci_decile_table(df, outcomes=["xt_net_conceded"])
    assert set(result.dci_decile) == set(range(1, 11))
    assert result.n_windows.sum() == len(df)
    for _, group in result.groupby("group"):
        assert np.all(np.diff(group.dci_mean) > 0)
