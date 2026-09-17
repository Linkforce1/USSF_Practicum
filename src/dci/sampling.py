"""Build frame diagnostics and stratified visual-audit samples for line detection."""
from pathlib import Path

import numpy as np
import pandas as pd

from .adjacency import defending_outfielders, defensive_line, detect, frame_keys
from .phases import phase_intervals, defending_intervals
from .tracking import load_ball, position_map

AUDIT_PHASES = ("high_block", "medium_block", "low_block", "defending_transition",
                "defending_set_play", "chaotic")


def frame_diagnostics(match_dir, n: int = 4, pack=None, churn_pad: int = 25) -> pd.DataFrame:
    """Calculate geometry, phase, ambiguity, and churn diagnostics per line frame."""
    match_dir = Path(match_dir)
    line, ctx = pack if pack is not None else detect(match_dir, n=n)[0::2]
    trn, dfm, gks = ctx["tracking"], ctx["def_frames"], ctx["gks"]
    keys = frame_keys(line)

    outf = defending_outfielders(trn, dfm, gks)
    shallowest = (outf[outf.depth_rank == n - 1].set_index("frame_id").xn)
    next_out = (outf[outf.depth_rank == n].set_index("frame_id").xn)

    g = (line.groupby(keys, as_index=False)
             .agg(span=("yn", lambda s: s.max() - s.min()),
                  centre=("yn", "mean"),
                  depth_spread=("xn", lambda s: s.max() - s.min()),
                  mean_xn=("xn", "mean"),
                  max_xn=("xn", "max")))
    g["gap_next"] = (next_out.reindex(g.frame_id).values
                     - shallowest.reindex(g.frame_id).values)

    ball = load_ball(match_dir)
    sg = trn[["frame_id", "attack_sign"]].drop_duplicates("frame_id")
    b = sg.merge(ball, on="frame_id", how="left")
    b["ball_xn"] = b.ball_x * b.attack_sign
    g = g.merge(b[["frame_id", "ball_xn"]], on="frame_id", how="left")
    g["ball_ahead_all"] = g.ball_xn > g.max_xn

    mem = (line.sort_values(keys + ["slot"]).groupby(keys, sort=True)
               .player_id.apply(frozenset).reset_index(name="members")
               .sort_values(["def_team", "frame_id"]))
    churn = []
    for dt, sub in mem.groupby("def_team"):
        f = sub.frame_id.values
        codes = pd.factorize(sub.members)[0]
        lo = np.searchsorted(f, f - churn_pad, side="left")
        hi = np.searchsorted(f, f + churn_pad, side="right")
        churn.append(pd.DataFrame({
            "def_team": dt, "frame_id": f,
            "churn": [len(set(codes[a:b])) for a, b in zip(lo, hi)]}))
    g = g.merge(pd.concat(churn), on=["def_team", "frame_id"], how="left")

    ph = phase_intervals(match_dir)
    parts = []
    for dt, sub in g.groupby("def_team"):
        iv_src = defending_intervals(ph, dt)
        s = sub.copy()
        if len(iv_src):
            iv = pd.IntervalIndex.from_arrays(iv_src.fs.values, iv_src.fe.values,
                                              closed="both")
            i = iv.get_indexer(s.frame_id.values)
            hit = i >= 0
            safe = np.clip(i, 0, None)
            s["phase"] = np.where(hit, iv_src.phase.values[safe], None)
            s["structure"] = np.where(hit, iv_src.structure.values[safe], None)
        else:
            s["phase"] = None
            s["structure"] = None
        parts.append(s)
    out = pd.concat(parts, ignore_index=True)
    out["back_n"] = out.structure.map(
        lambda v: int(str(v)[0]) if pd.notna(v) and str(v)[:1].isdigit() else np.nan)
    return out.sort_values(["period_id", "frame_id"]).reset_index(drop=True)


def audit_sample(diag: pd.DataFrame, per_phase: int = 1, n_ambiguous: int = 3,
                 n_churn: int = 2, per_formation: int = 1,
                 phases=AUDIT_PHASES, seed: int = 0) -> pd.DataFrame:
    """Sample frames across phases, formations, churn, and ambiguous depth gaps."""
    rng = np.random.default_rng(seed)
    picks = []
    start = [0]          # rotated between strata so one match cannot supply them all

    def _spread(pool, k, reason):
        """Draw rows across matches using the configured random generator."""
        if not len(pool) or k <= 0:
            return
        by_match = {m: s for m, s in pool.groupby("match_id")}
        order = sorted(by_match)
        taken, i = 0, start[0] % len(order)
        start[0] += 1
        while taken < k and order:
            m = order[i % len(order)]
            s = by_match[m]
            if len(s):
                r = s.iloc[int(rng.integers(len(s)))].to_dict()
                r["reason"] = reason
                picks.append(r)
                by_match[m] = s[s.frame_id != r["frame_id"]]
                taken += 1
            else:
                order.remove(m)
                continue
            i += 1

    stable = diag[diag.churn == 1]
    for ph in phases:
        _spread(stable[stable.phase == ph], per_phase, f"phase:{ph}")
    for bn in sorted(diag.back_n.dropna().unique()):
        _spread(stable[stable.back_n == bn], per_formation, f"back{int(bn)}")

    hard = (diag.dropna(subset=["gap_next"])
                .sort_values(["match_id", "gap_next"], kind="mergesort")
                .groupby("match_id", group_keys=False)
                .head(max(n_ambiguous, 3)))
    _spread(hard, n_ambiguous, "ambiguous:smallest depth gap")
    _spread(diag[diag.churn >= 3], n_churn, "personnel churn")

    out = pd.DataFrame(picks)
    if not len(out):
        return out
    out = out.drop_duplicates(subset=["match_id", "frame_id"], keep="first")
    out["title"] = [f"{r.match_id} f{r.frame_id} — {r.phase or 'no phase'}"
                    f"{'' if pd.isna(r.back_n) else ' · ' + str(r.structure)}"
                    f" · gap {r.gap_next:.2f} m" for r in out.itertuples()]
    return out.reset_index(drop=True)


def pack_for_plots(match_dir, n: int = 4, pack=None) -> dict:
    """Package tracking, line, ball, and positions for plotting one match."""
    match_dir = Path(match_dir)
    line, ctx = pack if pack is not None else detect(match_dir, n=n)[0::2]
    return {"trn": ctx["tracking"], "line": line, "ball": load_ball(match_dir),
            "pos": position_map(match_dir).set_index("player_id").position.to_dict()}
