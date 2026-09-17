"""Validate the red-card exclusion rule (dci.eligibility) on real matches.

There are no card events in the local data, so validation is by plausibility:

  1. every onset should stay short to the end of the match
     (share_short_after_onset ~ 1.0); a player off for treatment would not
  2. no other team should come close: margin = RED_CARD_MIN_FRAMES minus the
     team's TOTAL short frames (a bound no recovery tolerance can exceed)
  3. the onset should not move much across recovery tolerances

    python3 scripts/validate_red_card.py            # the seeded 10-match sample
    python3 scripts/validate_red_card.py --all      # all matches
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dci.paths import match_dirs                                       # noqa: E402
from dci.tracking import load_tracking                                 # noqa: E402
from dci.eligibility import (RED_CARD_MAX_COUNT, RED_CARD_MIN_FRAMES,  # noqa: E402
                             red_card_onsets, team_counts)

TOLERANCES = (0, 10, 50, 100, 300)


def longest_run(n):
    s = np.r_[0, (n <= RED_CARD_MAX_COUNT).astype(int), 0]
    d = np.diff(s)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return int((ends - starts).max()) if len(starts) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    ms = match_dirs() if args.all else random.Random(42).sample(match_dirs(), 10)

    teams, onsets = [], []
    for md in ms:
        tr = load_tracking(md)
        for (m, t), g in team_counts(tr).groupby(["match_id", "team_id"]):
            n = g.n_on_pitch.to_numpy()
            teams.append({"match_id": m, "team_id": t,
                          "short_frames_total": int((n <= RED_CARD_MAX_COUNT).sum()),
                          "longest_contiguous": longest_run(n)})
        for tol in TOLERANCES:
            onsets.append(red_card_onsets(tr, max_recovery=tol).assign(max_recovery=tol))

    teams = pd.DataFrame(teams)
    on = pd.concat([o for o in onsets if len(o)], ignore_index=True)
    flagged = set(zip(on.match_id, on.team_id))
    teams["flagged"] = [(m, t) in flagged for m, t in zip(teams.match_id, teams.team_id)]
    clean = teams[~teams.flagged]

    pd.set_option("display.width", 160)
    print(f"{len(ms)} matches, {len(teams)} team-matches\n")
    print("ONSETS by recovery tolerance")
    print(on.pivot_table(index=["match_id", "team_id"], columns="max_recovery",
                         values="onset_frame").to_string(), "\n")
    print(on[on.max_recovery == 50].drop(columns="max_recovery").to_string(index=False), "\n")
    print("UNFLAGGED TEAMS (all tolerances)")
    print(f"  max short frames in a whole match: {clean.short_frames_total.max()}"
          f"  -> margin to {RED_CARD_MIN_FRAMES}: {RED_CARD_MIN_FRAMES - clean.short_frames_total.max()}")
    print(f"  max contiguous short run:          {clean.longest_contiguous.max()}")


if __name__ == "__main__":
    main()
