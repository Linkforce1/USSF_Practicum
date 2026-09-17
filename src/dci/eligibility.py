"""Calculate Phase 3 eligibility flags without deleting observations.
Sustained terminal understrength is inferred from tracking because card events are unavailable."""
from __future__ import annotations

import numpy as np
import pandas as pd

FULL_TEAM = 11
RED_CARD_MAX_COUNT = 10        # "falls to <= 10"
RED_CARD_MIN_FRAMES = 600      # 60 s at 10 FPS, counted in observed short frames
RED_CARD_MAX_RECOVERY = 50     # 5 s back at >= 11 is treated as noise

ONSET_COLS = ["match_id", "team_id", "onset_frame", "onset_period",
              "short_frames", "last_short_frame", "share_short_after_onset"]


def team_counts(tr: pd.DataFrame) -> pd.DataFrame:
    """Count distinct on-pitch players by match, team, and observed frame."""
    keys = [c for c in ("match_id", "team_id", "frame_id") if c in tr.columns]
    out = (tr.dropna(subset=["team_id"])
             .groupby(keys, sort=True)
             .agg(period_id=("period_id", "first"),
                  n_on_pitch=("player_id", "nunique"))
             .reset_index())
    if "match_id" not in out.columns:
        out.insert(0, "match_id", None)
    return out


def _terminal_sustained(n: np.ndarray, frame_id: np.ndarray, max_count: int,
                        min_frames: int, max_recovery: int):
    """Short-frame positions for the qualifying terminal understrength spell."""
    idx = np.flatnonzero(n <= max_count)
    if len(idx) < min_frames:
        return None

    observed_recovery = np.diff(idx) - 1
    elapsed_recovery = frame_id[idx[1:]] - frame_id[idx[:-1]] - 1
    # No-row gaps are neutral; observed recoveries must also be short in elapsed time.
    breaks = np.flatnonzero(
        (observed_recovery > max_recovery)
        | ((observed_recovery > 0) & (elapsed_recovery > max_recovery))
    ) + 1
    terminal = np.split(idx, breaks)[-1]

    trailing_observed = len(n) - 1 - terminal[-1]
    trailing_elapsed = frame_id[-1] - frame_id[terminal[-1]]
    if (trailing_observed > max_recovery
            or (trailing_observed > 0 and trailing_elapsed > max_recovery)):
        return None
    return terminal if len(terminal) >= min_frames else None


def red_card_onsets(tr: pd.DataFrame, max_count: int = RED_CARD_MAX_COUNT,
                    min_frames: int = RED_CARD_MIN_FRAMES,
                    max_recovery: int = RED_CARD_MAX_RECOVERY) -> pd.DataFrame:
    """Find terminal spells with at least `min_frames` at `max_count` players or fewer."""
    tc = team_counts(tr)
    rows = []
    for (m, t), g in tc.groupby(["match_id", "team_id"], sort=True, dropna=False):
        n = g.n_on_pitch.to_numpy()
        f = g.frame_id.to_numpy()
        seg = _terminal_sustained(n, f, max_count, min_frames, max_recovery)
        if seg is None:
            continue
        rows.append({"match_id": m, "team_id": t,
                     "onset_frame": int(f[seg[0]]),
                     "onset_period": g.period_id.iloc[seg[0]],
                     "short_frames": len(seg),
                     "last_short_frame": int(f[seg[-1]]),
                     "share_short_after_onset": float((n[seg[0]:] <= max_count).mean())})
    return pd.DataFrame(rows, columns=ONSET_COLS)


def red_card_flags(tr: pd.DataFrame, **rule) -> pd.DataFrame:
    """Add a post-onset flag to every observed team-frame."""
    tc = team_counts(tr)
    on = red_card_onsets(tr, **rule)[["match_id", "team_id", "onset_frame"]]
    out = tc.merge(on, on=["match_id", "team_id"], how="left", validate="many_to_one")
    # Infinity avoids invalid comparisons for teams without an onset.
    onset = out.onset_frame.astype(float).fillna(np.inf)
    out["post_red_card"] = out.frame_id >= onset
    return out.drop(columns="onset_frame")
