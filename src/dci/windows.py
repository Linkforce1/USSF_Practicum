"""Build Phase 3 candidate windows and eligibility counts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .adjacency import defensive_line
from .eligibility import red_card_flags
from .kinematics import player_velocity, rotate_velocity, velocity_quality
from .phases import defending_intervals, phase_intervals
from .tracking import (attack_direction, defending_team, frame_rotation,
                       goalkeeper_ids, load_tracking, normalise_direction)

WINDOW_FRAMES = 50
PRIOR_PHASE_FRAMES = 50


def residual_col(stat: str, level: float) -> str:
    """Return a press-diagnostic column name."""
    return f"{stat}_resid_ge_{level:g}m"


def candidate_windows(line: pd.DataFrame,
                      window_frames: int = WINDOW_FRAMES,
                      extra_segment_keys=()) -> pd.DataFrame:
    """Cut consecutive line frames into non-overlapping windows."""
    if window_frames <= 0:
        raise ValueError("window_frames must be positive")

    segment_keys = ["match_id", "period_id", "def_team", *extra_segment_keys]
    frame_keys = segment_keys + ["frame_id"]
    key = (
        line[frame_keys]
        .drop_duplicates()
        .sort_values(frame_keys)
        .reset_index(drop=True)
    )

    brk = key.frame_id.diff().ne(1)
    for column in segment_keys:
        brk |= key[column].ne(key[column].shift())

    key["segment_id"] = brk.cumsum()
    key["window_in_segment"] = (
        key.groupby("segment_id").cumcount() // window_frames
    )

    windows = (
        key.groupby(
            segment_keys + ["segment_id", "window_in_segment"],
            as_index=False,
        )
        .agg(
            first_frame=("frame_id", "min"),
            last_frame=("frame_id", "max"),
            n_frames=("frame_id", "size"),
        )
    )
    windows.insert(0, "window_id", np.arange(1, len(windows) + 1))
    windows["full_length"] = windows.n_frames.eq(window_frames)

    return windows


def phase_aligned_windows(line: pd.DataFrame, ph: pd.DataFrame,
                          window_frames: int = WINDOW_FRAMES) -> pd.DataFrame:
    """Cut windows within labelled low, medium, and high blocks."""
    parts = []
    primary = {"low_block", "medium_block", "high_block"}

    for (match, def_team), group in line.groupby(
            ["match_id", "def_team"], sort=False):
        intervals = ph[ph.match_id.eq(match)] if "match_id" in ph else ph
        intervals = defending_intervals(intervals, def_team)
        intervals = intervals[intervals.phase.isin(primary)]

        for interval in intervals.itertuples():
            inside = group.frame_id.between(interval.fs, interval.fe)
            if "period" in intervals:
                inside &= group.period_id.eq(interval.period)
            part = group[inside].copy()
            if not part.empty:
                part["phase_index"] = interval.phase_index
                parts.append(part)

    if not parts:
        empty = line.iloc[:0].copy()
        empty["phase_index"] = pd.Series(dtype="int64")
        return candidate_windows(empty, window_frames, ["phase_index"])

    aligned = pd.concat(parts, ignore_index=True)
    return candidate_windows(aligned, window_frames, ["phase_index"])


def _window_frames(windows: pd.DataFrame) -> pd.DataFrame:
    """Expand windows to one row per frame."""
    n = (windows.last_frame - windows.first_frame + 1).to_numpy(np.int64)
    starts = np.repeat(np.cumsum(n) - n, n)
    return pd.DataFrame({
        "_w": np.repeat(windows.index.to_numpy(), n),
        "match_id": np.repeat(windows.match_id.to_numpy(), n),
        "period_id": np.repeat(windows.period_id.to_numpy(), n),
        "def_team": np.repeat(windows.def_team.to_numpy(), n),
        "frame_id": (np.repeat(windows.first_frame.to_numpy(np.int64), n)
                     + np.arange(n.sum()) - starts),
    })


def _rows_by_window(windows: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Attach window row labels to frame-level rows."""
    keys = ["match_id", "period_id", "def_team", "frame_id"]
    return _window_frames(windows).merge(rows, on=keys, how="inner")


def _phase_class(label: pd.Series) -> np.ndarray:
    primary = ("low_block", "medium_block", "high_block")
    secondary = ("defending_direct", "disruption")
    ineligible = ("defending_set_play", "defending_transition",
                  "defending_quick_break", "chaotic")
    return np.select(
        [label.isna(), label.isin(primary), label.isin(secondary),
         label.isin(ineligible)],
        ["unlabelled", "primary", "secondary", "ineligible"], default="other")


def phase_columns(windows: pd.DataFrame, ph: pd.DataFrame,
                  match_frames: pd.DataFrame,
                  prior_frames: int = PRIOR_PHASE_FRAMES) -> pd.DataFrame:
    """Add phase context and prior-phase eligibility columns."""
    context = ["organised", "structure", "n_lines"]
    added = ["phase", "phase_class", "phase_primary", "phase_secondary",
             "within_one_phase", "phase_fs", "phase_age_frames",
             "prior_phase_5s", *context]
    out = windows.drop(columns=added, errors="ignore").reset_index(drop=True)
    ctx = [c for c in context if c in ph.columns]
    ph = ph[ph.att_team.notna()]

    parts = []
    for (m, dt), g in out.groupby(["match_id", "def_team"], sort=False):
        sub = ph[ph.match_id == m] if "match_id" in ph.columns else ph
        sub = defending_intervals(sub, dt)
        if sub.empty:
            continue
        iv = pd.IntervalIndex.from_arrays(sub.fs.to_numpy(), sub.fe.to_numpy(),
                                          closed="both")
        i0 = iv.get_indexer(g.first_frame.to_numpy())
        i1 = iv.get_indexer(g.last_frame.to_numpy())
        hit = i0 >= 0
        s = sub.iloc[i0[hit]]
        parts.append(pd.DataFrame(
            {"phase": s.phase.to_numpy(), "phase_fs": s.fs.to_numpy(float),
             "within_one_phase": i1[hit] == i0[hit],
             **{c: s[c].to_numpy() for c in ctx}},
            index=g.index[hit]))
    lab = (pd.concat(parts) if parts else
           pd.DataFrame(columns=["phase", "phase_fs", "within_one_phase", *ctx]))
    out = out.join(lab)
    for c in context:
        if c not in out.columns:
            out[c] = None
    out["phase_fs"] = out.phase_fs.astype(float)
    out["within_one_phase"] = out.within_one_phase.eq(True)
    out["phase_class"] = _phase_class(out.phase)
    out["phase_primary"] = out.phase_class.eq("primary")
    out["phase_secondary"] = out.phase_class.eq("secondary")

    mf = (match_frames[["match_id", "period_id", "frame_id"]].drop_duplicates()
          .sort_values(["match_id", "period_id", "frame_id"]))
    brk = (mf.frame_id.diff().ne(1) | mf.match_id.ne(mf.match_id.shift())
           | mf.period_id.ne(mf.period_id.shift()))
    mf["_run_start"] = mf.frame_id.groupby(brk.cumsum()).transform("min")
    out = out.merge(mf.rename(columns={"frame_id": "first_frame"}),
                    on=["match_id", "period_id", "first_frame"], how="left")
    start = np.maximum(out._run_start.astype(float), out.phase_fs)
    out["phase_age_frames"] = out.first_frame - start
    out["prior_phase_5s"] = out.phase_age_frames.ge(prior_frames)
    return out.drop(columns="_run_start")


def membership_columns(windows: pd.DataFrame, line: pd.DataFrame) -> pd.DataFrame:
    """Add defensive-line membership stability columns."""
    out = windows.reset_index(drop=True)
    keys = ["match_id", "period_id", "def_team", "frame_id"]
    sets = (line.sort_values(keys + ["player_id"])
                .assign(player_id=lambda d: d.player_id.astype(str))
                .groupby(keys, sort=False).player_id.agg("|".join)
                .rename("_set").reset_index())
    f = _rows_by_window(out, sets).sort_values(["_w", "frame_id"])
    changed = f._set.ne(f._set.shift()) & f._w.eq(f._w.shift())
    g = f.assign(_chg=changed).groupby("_w")
    out["n_distinct_member_sets"] = (
        g._set.nunique().reindex(out.index).fillna(0).astype(int)
    )
    out["n_membership_changes"] = g._chg.sum().reindex(out.index).fillna(0).astype(int)
    out["first_change_frame"] = (f[changed].groupby("_w").frame_id.min()
                                 .reindex(out.index).astype(float))
    out["same_four_all_frames"] = out.n_distinct_member_sets.eq(1)
    return out


def velocity_columns(windows: pd.DataFrame, line_vel: pd.DataFrame) -> pd.DataFrame:
    """Add window-level velocity quality columns."""
    out = windows.reset_index(drop=True)
    r = _rows_by_window(out, line_vel)
    missing = r.speed.isna() | r.velocity_valid.isna()
    r = r.assign(_missing=missing,
                 _invalid=missing | ~r.velocity_valid.eq(True),
                 _anomaly=r.velocity_anomaly.eq(True))
    g = r.groupby("_w")
    for col, src in (("n_invalid_rows", "_invalid"), ("n_anomaly_rows", "_anomaly"),
                     ("n_missing_rows", "_missing")):
        out[col] = g[src].sum().reindex(out.index).fillna(0).astype(int)
    out["all_velocity_valid"] = out.n_invalid_rows.eq(0)
    return out


def red_card_columns(windows: pd.DataFrame, rc: pd.DataFrame) -> pd.DataFrame:
    """Add defending-team and opponent red-card flags."""
    out = windows.reset_index(drop=True)
    flagged = rc.loc[rc.post_red_card.eq(True), ["match_id", "team_id", "frame_id"]]
    wf = _window_frames(out).drop(columns="period_id")
    hits = wf.merge(flagged, on=["match_id", "frame_id"], how="inner")
    is_def = hits.team_id.eq(hits.def_team)
    out["post_red_card_def"] = out.index.isin(hits.loc[is_def, "_w"])
    out["post_red_card_opp"] = out.index.isin(hits.loc[~is_def, "_w"])
    return out


def _longest_run(hit: pd.Series, w: pd.Series) -> pd.Series:
    """Return the longest consecutive True run per window."""
    run = (hit.ne(hit.shift()) | w.ne(w.shift())).cumsum()
    sizes = pd.DataFrame({"_w": w, "run": run})[hit.to_numpy()]
    return sizes.groupby(["_w", "run"]).size().groupby("_w").max()


def press_diagnostics(windows: pd.DataFrame, line_vel: pd.DataFrame,
                      levels=(3.0, 5.0, 8.0)) -> pd.DataFrame:
    """Add depth-spread and forward-residual diagnostics."""
    out = windows.reset_index(drop=True)
    keys = ["match_id", "period_id", "def_team", "frame_id"]
    r = _rows_by_window(out, line_vel[keys + ["xn", "vxn"]])
    by_frame = r.groupby(["_w", "frame_id"]).xn
    k, total = by_frame.transform("size"), by_frame.transform("sum")
    r["resid"] = r.xn - (total - r.xn) / (k - 1)

    fr = (r.groupby(["_w", "frame_id"])
           .agg(xmax=("xn", "max"), xmin=("xn", "min"), rmax=("resid", "max"))
           .reset_index().sort_values(["_w", "frame_id"]))
    fr["spread"] = fr.xmax - fr.xmin
    sp = fr.groupby("_w").spread
    out["depth_spread_median"] = sp.median().reindex(out.index)
    out["depth_spread_p95"] = sp.quantile(0.95).reindex(out.index)
    out["depth_spread_max"] = sp.max().reindex(out.index)
    out["max_residual"] = (fr.groupby("_w").rmax.max().clip(lower=0)
                           .reindex(out.index).fillna(0.0))

    for level in levels:
        hit = fr.rmax.ge(level)
        out[residual_col("frames", level)] = (
            hit.groupby(fr._w).sum().reindex(out.index).fillna(0).astype(int)
        )
        out[residual_col("longest", level)] = (
            _longest_run(hit, fr._w).reindex(out.index).fillna(0).astype(int)
        )
        out[residual_col("mean_vxn", level)] = (
            r[r.resid.ge(level)].groupby("_w").vxn.mean().reindex(out.index)
        )
    return out


def build_match_windows(match_dir, n: int = 4,
                        phase_aligned: bool = True) -> pd.DataFrame:
    """Build the Phase 3 window table for one match."""
    match_dir = Path(match_dir)
    tr = load_tracking(match_dir)
    gks = goalkeeper_ids(tr, match_dir)
    dirs = attack_direction(tr, gks)
    def_frames = defending_team(tr)
    rot = frame_rotation(dirs, def_frames)
    line = defensive_line(normalise_direction(tr, rot), def_frames, gks, n=n)
    line["match_id"] = match_dir.name

    quality = velocity_quality(player_velocity(tr))
    vel = rotate_velocity(quality, rot.assign(match_id=match_dir.name))
    line_vel = line.merge(
        vel[["match_id", "frame_id", "player_id", "speed", "velocity_valid",
             "velocity_anomaly", "vxn"]],
        on=["match_id", "frame_id", "player_id"], how="left")

    phases = phase_intervals(match_dir)
    w = (phase_aligned_windows(line, phases) if phase_aligned
         else candidate_windows(line))
    w = phase_columns(w, phases,
                      tr[["match_id", "period_id", "frame_id"]])
    if phase_aligned and len(w):
        assert w.phase_primary.all() and w.within_one_phase.all()
    w = membership_columns(w, line)
    w = velocity_columns(w, line_vel)
    w = red_card_columns(w, red_card_flags(tr))
    return press_diagnostics(w, line_vel)


def funnel(windows: pd.DataFrame, screens=None) -> pd.DataFrame:
    """Return marginal failures and cumulative survivors by screen."""
    if screens is None:
        screens = [
            ("full_length",          "full_length",          True),
            ("all_velocity_valid",   "all_velocity_valid",   True),
            ("no_red_card_def",      "post_red_card_def",    False),
            ("no_red_card_opp",      "post_red_card_opp",    False),
            ("same_four_all_frames", "same_four_all_frames", True),
        ]
    n = len(windows)
    share = (lambda k: k / n) if n else (lambda k: np.nan)
    rows = [{"screen": "candidates", "column": None, "fail_marginal": np.nan,
             "survivors": n, "survivors_share": share(n)}]
    alive = np.ones(n, bool)
    for name, col, value in screens:
        passed = windows[col].eq(value).to_numpy()   # NaN fails
        alive &= passed
        rows.append({"screen": name, "column": col,
                     "fail_marginal": share(int((~passed).sum())),
                     "survivors": int(alive.sum()),
                     "survivors_share": share(int(alive.sum()))})
    return pd.DataFrame(rows)
