"""Statistical helpers for Phase 9 window-level DCI outcome validation."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PRIMARY_OUTCOMES = (
    "xt_net_conceded",
    "xt_max_gain_conceded",
)


def _valid_pairs(df: pd.DataFrame, x: str, y: str, cluster: str) -> pd.DataFrame:
    missing = {x, y, cluster}.difference(df.columns)
    if missing:
        raise ValueError(f"analysis table missing columns: {sorted(missing)}")
    out = df[[x, y, cluster]].dropna().copy()
    if len(out) < 3:
        raise ValueError(f"at least three complete {x}/{y} pairs are required")
    if out[x].nunique() < 2 or out[y].nunique() < 2:
        raise ValueError(f"{x} and {y} must each vary")
    return out


def cluster_rank_bootstrap_spearman(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    cluster: str = "match_id",
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """Cluster-bootstrap interval for a Spearman rank association.

    Matches are sampled with replacement while every window inside a selected
    match remains together.  For speed and a stable estimand, midranks are
    computed once in the observed sample and the bootstrap applies cluster
    multiplicities to their Pearson correlation.  This preserves all within-
    match dependence, including overlapping windows, without pretending the
    windows are independent observations.
    """
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    data = _valid_pairs(df, x, y, cluster)
    data["_x_rank"] = data[x].rank(method="average")
    data["_y_rank"] = data[y].rank(method="average")
    data["_x2"] = data["_x_rank"] ** 2
    data["_y2"] = data["_y_rank"] ** 2
    data["_xy"] = data["_x_rank"] * data["_y_rank"]
    stats = (
        data.groupby(cluster, sort=False)
        .agg(
            n=("_x_rank", "size"),
            sx=("_x_rank", "sum"),
            sy=("_y_rank", "sum"),
            sx2=("_x2", "sum"),
            sy2=("_y2", "sum"),
            sxy=("_xy", "sum"),
        )
        .to_numpy(dtype=float)
    )
    n_clusters = len(stats)
    if n_clusters < 2:
        raise ValueError("cluster bootstrap requires at least two clusters")

    rng = np.random.default_rng(seed)
    results = np.full(n_boot, np.nan)
    for iteration in range(n_boot):
        totals = stats[rng.integers(0, n_clusters, n_clusters)].sum(axis=0)
        n, sx, sy, sx2, sy2, sxy = totals
        covariance = sxy - sx * sy / n
        variance_x = sx2 - sx * sx / n
        variance_y = sy2 - sy * sy / n
        denominator = np.sqrt(variance_x * variance_y)
        if denominator > 0:
            results[iteration] = covariance / denominator
    if np.isfinite(results).sum() < max(10, n_boot // 2):
        raise ValueError("too few finite bootstrap correlations")
    return tuple(np.nanpercentile(results, [2.5, 97.5]))


def correlation_table(
    df: pd.DataFrame,
    outcomes: Iterable[str] = PRIMARY_OUTCOMES,
    *,
    dci: str = "DCI_window",
    group: str = "league",
    cluster: str = "match_id",
    n_boot: int = 2000,
    seed: int = 0,
    include_combined: bool = True,
    skip_invalid: bool = False,
) -> pd.DataFrame:
    """Spearman effect sizes with match-cluster bootstrap intervals.

    When ``skip_invalid`` is true, group/outcome combinations with fewer than
    three complete observations or a constant variable are omitted rather than
    assigned a misleading zero correlation.
    """
    groups: list[tuple[str, pd.DataFrame]] = []
    if include_combined:
        groups.append(("Combined", df))
    if group:
        groups.extend((str(name).upper(), part) for name, part in df.groupby(group))

    rows = []
    for group_name, part in groups:
        for index, outcome in enumerate(outcomes):
            complete = part[[dci, outcome, cluster]].dropna()
            invalid = (
                len(complete) < 3
                or complete[dci].nunique() < 2
                or complete[outcome].nunique() < 2
                or complete[cluster].nunique() < 2
            )
            if invalid and skip_invalid:
                continue
            rho = spearmanr(complete[dci], complete[outcome]).statistic
            lo, hi = cluster_rank_bootstrap_spearman(
                complete,
                dci,
                outcome,
                cluster=cluster,
                n_boot=n_boot,
                seed=seed + index,
            )
            rows.append({
                "group": group_name,
                "dci": dci,
                "outcome": outcome,
                "n_windows": len(complete),
                "n_matches": complete[cluster].nunique(),
                "spearman_rho": rho,
                "ci_low": lo,
                "ci_high": hi,
            })
    return pd.DataFrame(rows)


def add_nonoverlap_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Label the five disjoint stride cohorts within each tracking segment."""
    if "window_in_segment" not in df:
        raise ValueError("window_in_segment is required for overlap cohorts")
    out = df.copy()
    out["nonoverlap_cohort"] = (
        pd.to_numeric(out["window_in_segment"], errors="raise").astype(np.int64) % 5
    )
    return out


def assert_nonoverlap_cohorts(df: pd.DataFrame) -> None:
    """Raise when two windows overlap inside a claimed disjoint cohort."""
    required = {
        "match_id",
        "def_team",
        "period_id",
        "segment_id",
        "first_frame",
        "last_frame",
        "nonoverlap_cohort",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"cohort table missing columns: {sorted(missing)}")
    keys = [
        "match_id",
        "def_team",
        "period_id",
        "segment_id",
        "nonoverlap_cohort",
    ]
    ordered = df.sort_values(keys + ["first_frame"])
    previous_last = ordered.groupby(keys, sort=False)["last_frame"].shift()
    if (ordered["first_frame"] <= previous_last).fillna(False).any():
        raise ValueError("non-overlap cohort contains overlapping windows")


def cohort_correlation_table(
    df: pd.DataFrame,
    outcomes: Iterable[str] = PRIMARY_OUTCOMES,
    *,
    dci: str = "DCI_window",
    group: str = "league",
) -> pd.DataFrame:
    """Spearman correlations in each of five non-overlapping window cohorts."""
    cohort_df = add_nonoverlap_cohort(df)
    assert_nonoverlap_cohorts(cohort_df)
    rows = []
    group_parts = [("Combined", cohort_df)]
    if group:
        group_parts.extend(
            (str(name).upper(), part) for name, part in cohort_df.groupby(group)
        )
    for group_name, part in group_parts:
        for cohort, cohort_part in part.groupby("nonoverlap_cohort"):
            for outcome in outcomes:
                complete = cohort_part[[dci, outcome]].dropna()
                rows.append({
                    "group": group_name,
                    "dci": dci,
                    "outcome": outcome,
                    "cohort": int(cohort),
                    "n_windows": len(complete),
                    "spearman_rho": spearmanr(
                        complete[dci], complete[outcome]
                    ).statistic,
                })
    return pd.DataFrame(rows)


def dci_decile_table(
    df: pd.DataFrame,
    outcomes: Iterable[str] = PRIMARY_OUTCOMES,
    *,
    dci: str = "DCI_window",
    group: str = "league",
) -> pd.DataFrame:
    """Outcome means by within-group DCI decile for diagnostic plots."""
    parts = []
    for group_name, part in df.groupby(group):
        work = part.copy()
        work["dci_decile"] = pd.qcut(
            work[dci].rank(method="first"), 10, labels=False
        ) + 1
        summary = work.groupby("dci_decile").agg(
            n_windows=(dci, "size"),
            dci_mean=(dci, "mean"),
            **{f"{outcome}_mean": (outcome, "mean") for outcome in outcomes},
        ).reset_index()
        summary.insert(0, "group", str(group_name).upper())
        parts.append(summary)
    return pd.concat(parts, ignore_index=True)
