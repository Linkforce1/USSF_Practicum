"""Build Phase 3 candidate windows and eligibility counts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .adjacency import defensive_line
from .eligibility import red_card_flags
from .kinematics import player_velocity, rotate_velocity, velocity_quality
from .phases import defending_intervals, phase_intervals
from .tracking import (DEFENDING_TEAM_METHOD, attack_direction, defending_team,
                       frame_rotation, goalkeeper_ids, load_tracking,
                       normalise_direction)

WINDOW_FRAMES = 50
WINDOW_STRIDE_FRAMES = 10
PRIOR_PHASE_FRAMES = 50
CORE_LINE_SIZE = 4
MIN_CORE_FRAME_SHARE = 0.80
MAX_REPLACEMENT_RUN_FRAMES = 10
MIN_DEFENDING_TEAM_SHARE = 0.80
MIN_PRIMARY_PHASE_SHARE = 0.80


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


def rolling_windows(match_frames: pd.DataFrame, def_frames: pd.DataFrame,
                    window_frames: int = WINDOW_FRAMES,
                    stride_frames: int = WINDOW_STRIDE_FRAMES) -> pd.DataFrame:
    """Build full-length rolling windows and assign their modal defender.

    Windows restart at period boundaries and tracking gaps.  The defending
    team's share uses the full requested window as its denominator, so frames
    without a known possessor reduce coverage rather than disappearing.
    """
    if window_frames <= 0:
        raise ValueError("window_frames must be positive")
    if stride_frames <= 0:
        raise ValueError("stride_frames must be positive")

    keys = ["match_id", "period_id", "frame_id"]
    frames = (match_frames[keys].drop_duplicates().sort_values(keys)
              .reset_index(drop=True))
    brk = (frames.frame_id.diff().ne(1)
           | frames.match_id.ne(frames.match_id.shift())
           | frames.period_id.ne(frames.period_id.shift()))
    frames["segment_id"] = brk.cumsum()

    rows = []
    for segment_id, group in frames.groupby("segment_id", sort=False):
        values = group.frame_id.to_numpy(np.int64)
        for position in range(0, len(values) - window_frames + 1, stride_frames):
            rows.append({
                "match_id": group.match_id.iloc[0],
                "period_id": group.period_id.iloc[0],
                "segment_id": segment_id,
                "window_in_segment": position // stride_frames,
                "first_frame": values[position],
                "last_frame": values[position + window_frames - 1],
                "n_frames": window_frames,
                "full_length": True,
            })

    columns = ["match_id", "period_id", "segment_id", "window_in_segment",
               "first_frame", "last_frame", "n_frames", "full_length"]
    out = pd.DataFrame(rows, columns=columns)
    out.insert(0, "window_id", np.arange(1, len(out) + 1))
    if out.empty:
        out["def_team"] = pd.Series(dtype=def_frames.def_team.dtype)
        out["defending_team_share"] = pd.Series(dtype=float)
        out["defending_team_coverage"] = pd.Series(dtype=bool)
        return out

    n = out.n_frames.to_numpy(np.int64)
    starts = np.repeat(np.cumsum(n) - n, n)
    expanded = pd.DataFrame({
        "_w": np.repeat(out.index.to_numpy(), n),
        "match_id": np.repeat(out.match_id.to_numpy(), n),
        "period_id": np.repeat(out.period_id.to_numpy(), n),
        "frame_id": (np.repeat(out.first_frame.to_numpy(np.int64), n)
                     + np.arange(n.sum()) - starts),
    })
    join = ["period_id", "frame_id"]
    if "match_id" in def_frames:
        join.insert(0, "match_id")
    elif out.match_id.nunique() > 1:
        raise ValueError("def_frames needs match_id when building multiple matches")
    labelled = expanded.merge(
        def_frames[join + ["def_team"]].drop_duplicates(),
        on=join, how="inner")
    counts = (labelled.groupby(["_w", "def_team"], as_index=False)
              .frame_id.nunique().rename(columns={"frame_id": "_def_frames"}))
    counts["_team_sort"] = counts.def_team.astype(str)
    modal = (counts.sort_values(["_w", "_def_frames", "_team_sort"],
                                ascending=[True, False, True])
             .drop_duplicates("_w").set_index("_w"))
    out["def_team"] = modal.def_team.reindex(out.index)
    out["defending_team_share"] = (
        modal._def_frames.reindex(out.index).fillna(0) / out.n_frames
    )
    out["defending_team_coverage"] = out.defending_team_share.ge(
        MIN_DEFENDING_TEAM_SHARE)
    out = out.dropna(subset=["def_team"]).copy()
    out["def_team"] = out.def_team.astype(def_frames.def_team.dtype)
    return out.reset_index(drop=True)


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


def window_frames(windows: pd.DataFrame) -> pd.DataFrame:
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


def rows_by_window(windows: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Attach window row labels to frame-level rows."""
    keys = ["match_id", "period_id", "def_team", "frame_id"]
    return window_frames(windows).merge(rows, on=keys, how="inner")


# Backwards-compatible private names for the Phase 3 implementation and any
# local notebooks written before these helpers became part of the public API.
_window_frames = window_frames
_rows_by_window = rows_by_window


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


def phase_coverage_columns(
        windows: pd.DataFrame, ph: pd.DataFrame,
        min_primary_share: float = MIN_PRIMARY_PHASE_SHARE,
) -> pd.DataFrame:
    """Add frame-weighted primary defensive-phase coverage to each window."""
    if not 0 < min_primary_share <= 1:
        raise ValueError("min_primary_share must be in (0, 1]")

    added = ["primary_phase_frames", "primary_phase_share",
             "primary_phase_coverage", "dominant_primary_phase"]
    out = windows.drop(columns=added, errors="ignore").reset_index(drop=True)
    wf = window_frames(out)
    labelled = []
    primary = {"low_block", "medium_block", "high_block"}

    for (match, period, def_team), group in wf.groupby(
            ["match_id", "period_id", "def_team"], sort=False):
        sub = ph[ph.match_id.eq(match)] if "match_id" in ph else ph
        if "period" in sub:
            sub = sub[sub.period.eq(period)]
        sub = defending_intervals(sub, def_team)
        if sub.empty:
            continue
        intervals = pd.IntervalIndex.from_arrays(
            sub.fs.to_numpy(), sub.fe.to_numpy(), closed="both")
        index = intervals.get_indexer(group.frame_id.to_numpy())
        hit = index >= 0
        if not hit.any():
            continue
        labelled.append(pd.DataFrame({
            "_w": group._w.to_numpy()[hit],
            "phase": sub.phase.to_numpy()[index[hit]],
        }))

    labels = (pd.concat(labelled, ignore_index=True) if labelled else
              pd.DataFrame(columns=["_w", "phase"]))
    labels["_primary"] = labels.phase.isin(primary)
    counts = labels.groupby("_w")._primary.sum()
    out["primary_phase_frames"] = (
        counts.reindex(out.index).fillna(0).astype(int))
    out["primary_phase_share"] = (
        out.primary_phase_frames / out.n_frames.replace(0, np.nan)
    ).fillna(0.0)
    out["primary_phase_coverage"] = out.primary_phase_share.ge(
        min_primary_share)

    phase_counts = (labels[labels._primary]
                    .groupby(["_w", "phase"]).size().rename("_frames")
                    .reset_index().sort_values(
                        ["_w", "_frames", "phase"],
                        ascending=[True, False, True]))
    dominant = phase_counts.drop_duplicates("_w").set_index("_w").phase
    out["dominant_primary_phase"] = dominant.reindex(out.index)
    use_dominant = out.dominant_primary_phase.notna()
    out.loc[use_dominant, "phase"] = out.loc[
        use_dominant, "dominant_primary_phase"]
    out["phase_class"] = _phase_class(out.phase)
    out["phase_primary"] = out.phase_class.eq("primary")
    out["phase_secondary"] = out.phase_class.eq("secondary")
    return out


def _longest_run(hit: pd.Series, w: pd.Series) -> pd.Series:
    """Return the longest consecutive True run per window."""
    run = (hit.ne(hit.shift()) | w.ne(w.shift())).cumsum()
    sizes = pd.DataFrame({"_w": w, "run": run})[hit.to_numpy()]
    return sizes.groupby(["_w", "run"]).size().groupby("_w").max()


def membership_columns(
        windows: pd.DataFrame, line: pd.DataFrame,
        min_core_frame_share: float = MIN_CORE_FRAME_SHARE,
        max_replacement_run_frames: int = MAX_REPLACEMENT_RUN_FRAMES,
) -> pd.DataFrame:
    """Add strict and persistent-core line-membership diagnostics.

    The persistent core is the four players detected in the line on the most
    frames in a window.  It remains eligible when every core player appears on
    at least ``min_core_frame_share`` of frames and any uninterrupted run with
    a non-core replacement lasts no more than ``max_replacement_run_frames``.
    ``same_four_all_frames`` is retained as the original strict diagnostic.
    """
    if not 0 < min_core_frame_share <= 1:
        raise ValueError("min_core_frame_share must be in (0, 1]")
    if max_replacement_run_frames < 0:
        raise ValueError("max_replacement_run_frames must be non-negative")

    out = windows.reset_index(drop=True)
    keys = ["match_id", "period_id", "def_team", "frame_id"]
    members = (line[keys + ["player_id"]].drop_duplicates()
               .assign(player_id=lambda d: d.player_id.astype(str)))
    sets = (members.sort_values(keys + ["player_id"])
                .groupby(keys, sort=False).player_id.agg("|".join)
                .rename("_set").reset_index())
    f = rows_by_window(out, sets).sort_values(["_w", "frame_id"])
    changed = f._set.ne(f._set.shift()) & f._w.eq(f._w.shift())
    g = f.assign(_chg=changed).groupby("_w")
    out["n_distinct_member_sets"] = (
        g._set.nunique().reindex(out.index).fillna(0).astype(int)
    )
    out["n_membership_changes"] = g._chg.sum().reindex(out.index).fillna(0).astype(int)
    out["first_change_frame"] = (f[changed].groupby("_w").frame_id.min()
                                 .reindex(out.index).astype(float))
    out["same_four_all_frames"] = out.n_distinct_member_sets.eq(1)

    wm = rows_by_window(out, members)
    presence = (wm.groupby(["_w", "player_id"], as_index=False)
                  .frame_id.nunique().rename(columns={"frame_id": "_present"})
                  .sort_values(["_w", "_present", "player_id"],
                               ascending=[True, False, True]))
    presence["_rank"] = presence.groupby("_w").cumcount() + 1
    core = presence[presence._rank.le(CORE_LINE_SIZE)].copy()

    core_summary = core.groupby("_w").agg(
        n_core_members=("player_id", "size"),
        persistent_core_player_ids=("player_id", lambda x: "|".join(sorted(x))),
        _min_core_frames=("_present", "min"),
    )
    out["n_core_members"] = (core_summary.n_core_members.reindex(out.index)
                              .fillna(0).astype(int))
    out["persistent_core_player_ids"] = (
        core_summary.persistent_core_player_ids.reindex(out.index)
    )
    out["min_core_frame_share"] = (
        core_summary._min_core_frames.reindex(out.index).fillna(0)
        / out.n_frames.replace(0, np.nan)
    ).fillna(0.0)

    core_keys = core[["_w", "player_id"]].assign(_is_core=True)
    marked = wm.merge(core_keys, on=["_w", "player_id"], how="left")
    marked["_is_core"] = marked._is_core.eq(True)
    out["n_noncore_player_frames"] = (
        (~marked._is_core).groupby(marked._w).sum()
        .reindex(out.index).fillna(0).astype(int)
    )
    noncore_frame = (~marked.groupby(["_w", "frame_id"])._is_core.all()
                     ).rename("_has_noncore").reset_index()
    noncore_frame = noncore_frame.sort_values(["_w", "frame_id"])
    out["longest_replacement_run_frames"] = (
        _longest_run(noncore_frame._has_noncore, noncore_frame._w)
        .reindex(out.index).fillna(0).astype(int)
    )
    out["persistent_core_four"] = (
        out.n_core_members.eq(CORE_LINE_SIZE)
        & out.min_core_frame_share.ge(min_core_frame_share)
        & out.longest_replacement_run_frames.le(max_replacement_run_frames)
    )
    return out


def persistent_core_pair_mask(windows: pd.DataFrame,
                              pair_rows: pd.DataFrame) -> np.ndarray:
    """Identify pair rows whose two players belong to the window's core four.

    ``pair_rows`` must already have a ``_w`` column produced by
    :func:`rows_by_window` or :func:`window_frames`.
    """
    required = {"_w", "player_id_a", "player_id_b"}
    missing = required - set(pair_rows.columns)
    if missing:
        raise ValueError(f"pair_rows is missing required columns: {sorted(missing)}")
    if "persistent_core_player_ids" not in windows:
        raise ValueError("windows is missing persistent_core_player_ids")

    ids = windows.persistent_core_player_ids.fillna("").str.split("|")
    core = pd.DataFrame({
        "_w": np.repeat(np.arange(len(windows)), ids.str.len()),
        "player_id": ids.explode(ignore_index=True),
    })
    core = core[core.player_id.ne("")]
    core_index = pd.MultiIndex.from_frame(core[["_w", "player_id"]])
    a_index = pd.MultiIndex.from_arrays(
        [pair_rows._w, pair_rows.player_id_a.astype(str)])
    b_index = pd.MultiIndex.from_arrays(
        [pair_rows._w, pair_rows.player_id_b.astype(str)])
    return a_index.isin(core_index) & b_index.isin(core_index)


def velocity_columns(windows: pd.DataFrame, line_vel: pd.DataFrame) -> pd.DataFrame:
    """Add window-level velocity quality columns."""
    out = windows.reset_index(drop=True)
    r = rows_by_window(out, line_vel)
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
    wf = window_frames(out).drop(columns="period_id")
    hits = wf.merge(flagged, on=["match_id", "frame_id"], how="inner")
    is_def = hits.team_id.eq(hits.def_team)
    out["post_red_card_def"] = out.index.isin(hits.loc[is_def, "_w"])
    out["post_red_card_opp"] = out.index.isin(hits.loc[~is_def, "_w"])
    return out


def press_diagnostics(windows: pd.DataFrame, line_vel: pd.DataFrame,
                      levels=(3.0, 5.0, 8.0)) -> pd.DataFrame:
    """Add depth-spread and forward-residual diagnostics."""
    out = windows.reset_index(drop=True)
    keys = ["match_id", "period_id", "def_team", "frame_id"]
    r = rows_by_window(out, line_vel[keys + ["xn", "vxn"]])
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


def line_with_velocity(match_dir, n: int = 4):
    """Return tracking, detected line positions, and line velocities.

    This is the shared Phase 2/3 preparation boundary used by the window,
    synchronization, and stability pipelines.  Keeping it public prevents
    downstream metrics from independently rebuilding the defensive line.
    """
    match_dir = Path(match_dir)
    tr = load_tracking(match_dir)
    gks = goalkeeper_ids(tr, match_dir)
    dirs = attack_direction(tr, gks)
    def_frames = defending_team(tr, match_dir)
    rot = frame_rotation(dirs, def_frames)
    line = defensive_line(normalise_direction(tr, rot), def_frames, gks, n=n)
    line["match_id"] = match_dir.name

    quality = velocity_quality(player_velocity(tr))
    vel = rotate_velocity(quality, rot.assign(match_id=match_dir.name))
    line_vel = line.merge(
        vel[["match_id", "frame_id", "player_id", "speed", "velocity_valid",
             "velocity_anomaly", "vxn", "vyn"]],
        on=["match_id", "frame_id", "player_id"], how="left")
    return tr, line, line_vel


def build_match_windows(match_dir, n: int = 4, phase_aligned: bool = True,
                        prepared=None) -> pd.DataFrame:
    """Build the Phase 3 window table for one match.

    The analysis path (``phase_aligned=True``) now uses 50-frame rolling
    windows with a 10-frame stride.  The argument name is retained for API
    compatibility; ``False`` still returns the legacy non-overlapping
    possession-segment candidates used by the audit notebook.

    ``prepared`` may be the ``(tracking, line, line_vel)`` tuple returned by
    :func:`line_with_velocity`.  The coordination-rate builder uses this to
    load and process each match once; callers that omit it retain the original
    one-call API.
    """
    match_dir = Path(match_dir)
    tr, line, line_vel = (line_with_velocity(match_dir, n=n)
                          if prepared is None else prepared)

    phases = phase_intervals(match_dir)
    if phase_aligned:
        match_frames = tr[["match_id", "period_id", "frame_id"]]
        w = rolling_windows(match_frames, defending_team(tr, match_dir))
    else:
        w = candidate_windows(line)
        w["defending_team_share"] = 1.0
        w["defending_team_coverage"] = True
    w = phase_columns(w, phases,
                      tr[["match_id", "period_id", "frame_id"]])
    w = phase_coverage_columns(w, phases)
    w = membership_columns(w, line)
    w = velocity_columns(w, line_vel)
    w = red_card_columns(w, red_card_flags(tr))
    # Persist the label-generation version so stale pre-reconciliation caches
    # are automatically rejected by downstream notebooks.
    w["defending_team_method"] = DEFENDING_TEAM_METHOD
    return press_diagnostics(w, line_vel)


def funnel(windows: pd.DataFrame, screens=None) -> pd.DataFrame:
    """Return marginal failures and cumulative survivors by screen."""
    if screens is None:
        screens = [
            ("full_length",          "full_length",          True),
            ("defending_team_share", "defending_team_coverage", True),
            ("primary_phase_share",  "primary_phase_coverage", True),
            ("all_velocity_valid",   "all_velocity_valid",   True),
            ("no_red_card_def",      "post_red_card_def",    False),
            ("no_red_card_opp",      "post_red_card_opp",    False),
            ("persistent_core_four", "persistent_core_four", True),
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
