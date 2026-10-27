"""Prepare and render defensive-line coordination animations.

Typical use::

    result = render_match_animation(853452, 5698, 5747, def_team_id=2331)

Rates are scored on 50-frame windows with a 10-frame stride (0-49, 10-59, ...)
cut from the requested interval, using the same functions and the same eligibility
screens (:mod:`dci.coordination_eligibility`) as the research pipeline. Stability
uses the match-wide resting lengths so windows are scored against the same
reference the dataset uses.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .coordination_eligibility import (eligibility_mask, eligible_windows,
                                       failed_screens)
from .eligibility import red_card_flags
from .paths import data_root
from .phases import phase_intervals
from .preparation import prepare_match
from .sync import build_match_sync, window_sync_rate
from .tension import (mark_eligible, pair_distances, resting_length,
                      stability_flags, tension, window_stability_rate)
from .tracking import (DEFENDING_TEAM_METHOD, defending_team, load_ball,
                       position_map, read_table)
from .windows import (WINDOW_FRAMES, build_match_windows,
                      membership_columns, persistent_core_pair_mask,
                      phase_columns, phase_coverage_columns, rolling_windows,
                      velocity_columns, window_frames, red_card_columns)

_REQUIRED_WINDOW_COLUMNS = {
    "defending_team_share", "primary_phase_share", "persistent_core_four",
    "persistent_core_player_ids", "defending_team_method",
}
_WINDOW_CACHE = Path(__file__).resolve().parents[2] / "data" / "phase_windows"
_DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "figures"
PITCH_L, PITCH_W = 105.0, 68.0


@dataclass(frozen=True)
class AnimationResult:
    """Rendered animation plus the tables used to audit it."""

    sequence: dict
    path: Path
    displayed_frames: int

    @property
    def windows(self) -> pd.DataFrame:
        return self.sequence["windows"]

    def summary(self) -> pd.Series:
        """Compact notebook-friendly summary of the rendered interval."""
        windows = self.windows
        return pd.Series({
            "match_id": self.sequence["match_dir"].name,
            "frames": f'{self.sequence["f0"]}\N{EN DASH}{self.sequence["f1"]}',
            "followed_team_id": self.sequence["def_team"],
            "windows": len(windows),
            "eligible_windows": int(windows.eligible.sum()),
            "sync_rate_median": windows.sync_rate_unit.median(),
            "stab_rate_median": windows.stab_rate_unit.median(),
        })

    def window_table(self) -> pd.DataFrame:
        """Display columns for window eligibility and both rates."""
        columns = ["first_frame", "last_frame", "phase", "eligible", "reason",
                   "sync_rate_unit", "stab_rate_unit"]
        return self.windows[columns].round(3)


def show(path, height=700):
    """Display a rendered animation in a sandboxed notebook iframe."""
    import html as html_module

    from IPython.display import HTML

    document = Path(path).read_text()
    return HTML(
        f'<iframe srcdoc="{html_module.escape(document, quote=True)}" width="100%" '
        f'height="{height}" style="border:1px solid #D4D9D1;border-radius:3px" '
        f'loading="lazy"></iframe>'
    )


def team_names(match_dir):
    """Map team IDs to short names from event data."""
    possessions = read_table(
        match_dir, "player_possessions", ("team_id", "team_shortname"))
    possessions = possessions.dropna()
    return possessions.groupby("team_id").team_shortname.first().to_dict()


def fixed_team_line_with_velocity(match_dir, def_team, n=4, tracking=None):
    """Build one selected team's backline on every available match frame.

    This animation-specific path deliberately ignores frame-level
    ``ball_owning_team_id``.  It is useful when a provider ownership label
    flickers during an otherwise continuous attacking phase.  The research
    pipeline keeps using :func:`dci.tracking.defending_team` unchanged.
    """
    prepared = prepare_match(
        match_dir, n=n, def_team=def_team, tracking=tracking)
    return (prepared.tracking, prepared.normalized_tracking, prepared.line,
            prepared.line_velocity)


def _match_windows(match_dir, prepared, n):
    """Whole-match Phase 3 windows, reusing the notebooks' parquet cache."""
    path = _WINDOW_CACHE / f"{Path(match_dir).name}.parquet"
    if n == 4 and path.exists():
        table = pd.read_parquet(path)
        if (_REQUIRED_WINDOW_COLUMNS.issubset(table.columns)
                and table.defending_team_method.eq(DEFENDING_TEAM_METHOD).all()):
            return table
    return build_match_windows(match_dir, n=n, phase_aligned=True, prepared=prepared)


def _same_team(series, team):
    return series.astype(str).eq(str(team))


def prepare_sequence(match_dir, frame_start, frame_end, def_team_id=None, n=4):
    """Score every 50-frame window (10-frame stride) in a frame interval.

    ``def_team_id=None`` follows the team that defends most often in the
    interval; otherwise the given team is followed throughout.  Returns a dict
    consumed by :func:`build_sequence_animation`; ``seq["windows"]`` is the
    per-window audit table (eligibility, failed screens, both rates).
    """
    match_dir = Path(match_dir)
    if not match_dir.exists():
        raise FileNotFoundError(f"Match directory not found: {match_dir}")
    frame_start, frame_end = int(frame_start), int(frame_end)
    if frame_end < frame_start:
        raise ValueError("frame_end must be greater than or equal to frame_start")

    prepared = prepare_match(match_dir, n=n)
    tracking, line, line_vel = prepared.coordination_inputs()
    frame_rows = (tracking.loc[tracking.frame_id.between(frame_start, frame_end),
                               ["match_id", "period_id", "frame_id"]]
                  .drop_duplicates())
    if frame_rows.empty:
        raise ValueError("No tracking frames exist in the requested interval")
    periods = frame_rows.period_id.unique()
    if len(periods) != 1:
        raise ValueError("The requested interval crosses a period boundary")

    def_frames = defending_team(tracking, match_dir)
    scope = def_frames[def_frames.period_id.eq(periods[0])
                       & def_frames.frame_id.between(frame_start, frame_end)]
    if def_team_id is None:
        if scope.empty:
            raise ValueError("No defending-team labels exist in the requested interval")
        team = scope.def_team.value_counts().index[0]
    else:
        team = next((t for t in tracking.team_id.dropna().unique()
                     if float(t) == float(def_team_id)), None)
        if team is None:
            raise ValueError(f"Team {def_team_id} is not present in match {match_dir.name}")

    # Scoring inputs: all from the research pipeline's labelled line.
    match_windows = eligible_windows(_match_windows(match_dir, prepared, n))
    pairs = pair_distances(line)
    resting = resting_length(mark_eligible(pairs, match_windows))
    sync_all = build_match_sync(line_vel=line_vel)

    windows = rolling_windows(frame_rows, def_frames)
    if not windows.empty:
        phases = phase_intervals(match_dir)
        mf = tracking[["match_id", "period_id", "frame_id"]]
        windows = phase_columns(windows, phases, mf)
        windows = phase_coverage_columns(windows, phases)
        windows = membership_columns(windows, line)
        windows = velocity_columns(windows, line_vel)
        windows = red_card_columns(windows, red_card_flags(tracking))

    if windows.empty:
        table = pd.DataFrame(columns=["window_id", "first_frame", "last_frame",
                                      "eligible", "reason", "phase",
                                      "sync_rate_unit", "n_in_sync_unit",
                                      "n_sync_eligible_unit", "stab_rate_unit",
                                      "n_stable_unit", "n_stab_eligible_unit"])
        elig = windows
        stab_flags = pairs.iloc[:0].assign(eligible=False, stable=False)
    else:
        followed = _same_team(windows.def_team, team)
        passes = eligibility_mask(windows) & followed
        reason = failed_screens(windows)
        reason = reason.mask(~followed, "followed team not defending")
        elig = windows[passes].reset_index(drop=True)

        rates = ["sync_rate_unit", "n_in_sync_unit", "n_sync_eligible_unit",
                 "stab_rate_unit", "n_stable_unit", "n_stab_eligible_unit"]
        if elig.empty:
            stab_flags = pairs.iloc[:0].assign(eligible=False, stable=False)
            scored = pd.DataFrame(columns=["window_id"] + rates)
        else:
            stab_flags = stability_flags(tension(mark_eligible(pairs, elig), resting))
            scored = window_stability_rate(window_sync_rate(elig, sync_all), stab_flags)
        table = windows[["window_id", "first_frame", "last_frame", "phase"]].copy()
        table["eligible"] = passes.to_numpy()
        table["reason"] = reason.to_numpy()
        table = table.merge(scored[["window_id"] + rates], on="window_id", how="left")

    # Per-frame pair states, gated by the SAME eligible windows for both metrics.
    sync_state = _gate_sync(sync_all, elig, team)
    stab_state = stab_flags[stab_flags.eligible & _same_team(stab_flags.def_team, team)]
    stab_state = stab_state.drop_duplicates(["frame_id", "pair"])

    tr, trn, fixed_line, _ = fixed_team_line_with_velocity(
        match_dir, team, n=n, tracking=tracking)
    return {"match_dir": match_dir, "def_team": team, "n": n,
            "f0": frame_start, "f1": frame_end,
            "trn": trn, "line": fixed_line, "windows": table.reset_index(drop=True),
            "sync_state": sync_state, "stab_state": stab_state}


def _gate_sync(sync_all, elig, team):
    """Adjacent-pair sync states on frames covered by an eligible window."""
    cols = ["frame_id", "pair_slot", "in_sync"]
    if elig.empty:
        return pd.DataFrame(columns=cols)
    sf = sync_all[_same_team(sync_all.def_team, team)]
    keys = ["match_id", "period_id", "def_team", "frame_id"]
    m = sf.merge(window_frames(elig), on=keys, how="inner")
    m = m[persistent_core_pair_mask(elig, m) & m.eligible]
    return m.drop_duplicates(["frame_id", "pair_slot"])[cols]


def _int(x):
    return 0 if pd.isna(x) else int(x)


def _num(x, digits=3):
    return None if pd.isna(x) else round(float(x), digits)


def build_sequence_animation(seq, out_path, as_played=True):
    """Write the self-contained HTML animation for a prepared sequence.

    Pitch connectors switch between a sync view (3 adjacent pairs) and a
    stability view (same 3 adjacent pairs, dashed); the selected rate is shown for the
    window containing the current frame, and windows that fail an eligibility screen
    appear greyed out in the strip under the pitch.
    """
    match_dir, team, n = seq["match_dir"], seq["def_team"], seq["n"]
    trn, line, wins = seq["trn"], seq["line"], seq["windows"]
    fs, fe = seq["f0"], seq["f1"]

    ball = load_ball(match_dir)
    pos = position_map(match_dir).set_index("player_id").position.to_dict()

    scope = line[line.frame_id.between(fs, fe) & line.def_team.eq(team)]
    frames = sorted(scope.frame_id.unique())
    if not frames:
        raise ValueError(f"no detected line for team {team} between frames {fs} and {fe}")

    sync_by_frame = {f: dict(zip(g.pair_slot, g.in_sync))
                     for f, g in seq["sync_state"].groupby("frame_id")}
    stab_by_frame = {f: dict(zip(g.pair, g.stable))
                     for f, g in seq["stab_state"].groupby("frame_id")}

    ln = line[line.frame_id.isin(frames)]
    tr = trn[trn.frame_id.isin(frames)]
    bl = ball[ball.frame_id.isin(frames)].set_index("frame_id")
    sign = tr[["frame_id", "attack_sign"]].drop_duplicates("frame_id").set_index("frame_id").attack_sign
    line_sets = {f: g.sort_values("slot") for f, g in ln.groupby("frame_id")}

    starts = wins.first_frame.to_numpy() if len(wins) else np.array([], dtype=int)
    ends = wins.last_frame.to_numpy() if len(wins) else np.array([], dtype=int)
    ok = wins.eligible.to_numpy(dtype=bool) if len(wins) else np.array([], dtype=bool)

    payload = []
    for f in frames:
        s = 1.0 if as_played else float(sign.get(f, 1))
        ff = tr[tr.frame_id == f]
        lset = line_sets[f]
        lids, slots = list(lset.player_id), list(lset.slot)
        players = [{
            "id": r.player_id,
            "x": round(float(r.x if as_played else r.xn), 2),
            "y": round(-float(r.y if as_played else r.yn), 2),   # SVG y points down
            "d": int(r.team_id == team),
            "l": lids.index(r.player_id) if r.player_id in lids else -1,
            "p": pos.get(r.player_id, ""),
        } for r in ff.itertuples()]
        sync_pairs, stab_pairs = sync_by_frame.get(f, {}), stab_by_frame.get(f, {})
        sync = [bool(sync_pairs[f"{a}-{b}"]) if f"{a}-{b}" in sync_pairs else None
                for a, b in zip(slots, slots[1:])]
        stab = [bool(stab_pairs[f"{a}-{b}"]) if f"{a}-{b}" in stab_pairs else None
                for a, b in zip(slots, slots[1:])]
        b = bl.loc[f] if f in bl.index else None
        # a newly entered eligible window takes over at once; an eligible
        # window keeps its rate until its own 50 frames are over, even if the
        # windows starting after it are ineligible
        inside = (starts <= f) & (f <= ends)
        pick = np.flatnonzero(inside & ok)
        if not len(pick):
            pick = np.flatnonzero(inside)
        done = int(pick[-1]) if len(pick) else -1
        payload.append({
            "f": int(f), "pl": players, "sync": sync, "stab": stab,
            "w": done if done >= 0 else None,
            "b": [round(float(b.ball_x) * s, 2), round(-float(b.ball_y) * s, 2)]
                 if b is not None and np.isfinite(b.ball_x) else None,
        })

    win_payload = [{
        "f0": int(r.first_frame), "f1": int(r.last_frame),
        "ok": bool(r.eligible),
        "phase": r.phase if isinstance(r.phase, str) else "",
        "sr": _num(r.sync_rate_unit), "ns": _int(r.n_in_sync_unit),
        "nse": _int(r.n_sync_eligible_unit),
        "st": _num(r.stab_rate_unit), "nt": _int(r.n_stable_unit),
        "nte": _int(r.n_stab_eligible_unit),
    } for r in wins.itertuples()]

    names = team_names(match_dir)
    meta = {"match_id": match_dir.name, "n": n, "f0": int(frames[0]), "f1": int(frames[-1]),
            "window": WINDOW_FRAMES,
            "defending": names.get(team, str(team)),
            "pitch": [PITCH_L, PITCH_W]}
    html = (_WINDOW_TEMPLATE.replace("__META__", json.dumps(meta))
            .replace("__WINDOWS__", json.dumps(win_payload, separators=(",", ":")))
            .replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path, len(payload)


def render_match_animation(match_id, frame_start, frame_end, *,
                           def_team_id=None, n=4, out_path=None,
                           output_name=None, as_played=True) -> AnimationResult:
    """Prepare, score, and render one match interval in a single call.

    This is the high-level API used by both ``animation.ipynb`` and
    ``scripts/animate_sequence.py``. ``match_id`` is resolved beneath the
    configured :func:`dci.paths.data_root`.
    """
    if out_path is not None and output_name is not None:
        raise ValueError("supply either out_path or output_name, not both")

    match_id = str(match_id)
    sequence = prepare_sequence(
        data_root() / match_id,
        frame_start,
        frame_end,
        def_team_id=def_team_id,
        n=n,
    )
    team = sequence["def_team"]
    team_number = float(team)
    team_label = str(int(team_number)) if team_number.is_integer() else str(team)
    filename = (output_name or
                f"coord_{match_id}_{team_label}_{int(frame_start)}_{int(frame_end)}.html")
    destination = (Path(out_path) if out_path is not None
                   else _DEFAULT_OUTPUT_DIR / filename)
    path, displayed_frames = build_sequence_animation(
        sequence, destination, as_played=as_played)
    return AnimationResult(sequence, path, displayed_frames)


_WINDOW_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DCI — coordination audit</title>
<style>
 :root{--ink:#15191A;--soft:#4A544F;--faint:#78837C;--rule:#D4D9D1;
       --ground:#F1F3EF;--pitchfill:#F7F9F5;--pitchline:#C3CBC4;
       --def:#8FB8AA;--defedge:#3F6F60;--line:#1C5145;
       --att:#CDD3CE;--attedge:#9AA49C;--ball:#93362B;
       --insync:#2E7D46;--outsync:#B23A2E;--unknownpair:#A9B0AA;}
 *{box-sizing:border-box}
 body{margin:0;background:var(--ground);color:var(--ink);
      font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif}
 .wrap{max-width:1120px;margin:0 auto;padding:20px 16px 40px}
 header{display:flex;flex-wrap:wrap;gap:8px 22px;align-items:baseline;
        border-bottom:1px solid var(--rule);padding-bottom:12px;margin-bottom:16px}
 h1{font-size:16px;margin:0;letter-spacing:-.01em}
 .kv{font:12.5px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--soft)}
 .kv b{color:var(--ink);font-weight:600}
 .note{color:var(--faint);font-size:12.5px}
 .stage{position:relative}
 svg{width:100%;height:auto;display:block;background:var(--pitchfill);
     border:1px solid var(--rule);border-radius:3px}
 .readout{position:absolute;top:10px;right:10px;background:rgba(255,255,255,.92);
          border:1px solid var(--rule);border-radius:3px;padding:8px 12px;
          font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--soft);
          text-align:right;pointer-events:none}
 .readout b{display:block;font-size:19px;color:var(--ink);font-family:inherit}
 .controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-top:14px}
 button{font:600 13px/1 inherit;padding:9px 16px;border:1px solid var(--defedge);
        background:var(--line);color:#fff;border-radius:3px;cursor:pointer}
 button.sec{background:transparent;color:var(--line)}
 button:disabled{opacity:.4;cursor:default}
 button:focus-visible{outline:2px solid var(--insync);outline-offset:2px}
 input[type=range]{flex:1 1 260px;min-width:200px;accent-color:var(--line)}
 label{font-size:12.5px;color:var(--soft)}
 select{font:13px inherit;padding:6px 8px;border:1px solid var(--rule);border-radius:3px;background:#fff}
 .legend{display:flex;flex-wrap:wrap;gap:16px;margin-top:14px;font-size:12.5px;color:var(--soft)}
 .legend i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px}
 .legend i.bar{border-radius:2px;height:3px;width:16px;vertical-align:1px}
 .hint{margin-top:10px;font-size:12px;color:var(--faint)}
 .end{color:var(--ball);font-weight:600}
 .readout .off{color:var(--faint)}
 .readout .row{display:flex;justify-content:space-between;gap:14px;align-items:baseline}
 .readout .row b{display:inline;font-size:17px}
 .seg{display:inline-flex;border:1px solid var(--defedge);border-radius:3px;overflow:hidden}
 .seg button{border:0;border-radius:0;background:transparent;color:var(--line);padding:9px 14px}
 .seg button.on{background:var(--line);color:#fff}
 .strip{display:flex;gap:2px;margin-top:14px;align-items:stretch}
 .box{flex:1 1 0;min-width:3px;height:22px;border-radius:2px;background:var(--insync);
      cursor:pointer;opacity:.85}
 .box.off{background:repeating-linear-gradient(45deg,#CDD2CC,#CDD2CC 3px,#E4E7E2 3px,#E4E7E2 6px);
          opacity:1}
 .box.cur{outline:2px solid var(--ink);outline-offset:1px;opacity:1}
 .legend.dash i.bar{-webkit-mask:repeating-linear-gradient(90deg,#000 0 4px,transparent 4px 6px);
                    mask:repeating-linear-gradient(90deg,#000 0 4px,transparent 4px 6px)}
 .stripnote{margin-top:6px;font-size:12px;color:var(--faint)}
</style></head><body>
<div class="wrap">
 <header>
  <h1>Coordination audit</h1>
  <span class="kv">match <b id="mid"></b></span>
  <span class="kv">frame <b id="fid"></b> <span id="frange"></span></span>
  <span class="kv">defending <b id="dteam"></b></span>
  <span class="note" id="note"></span>
 </header>

 <div class="stage">
  <svg id="pitch" viewBox="-58 -38 116 76" role="img" aria-label="Pitch animation"></svg>
  <div class="readout" id="readout"></div>
 </div>

 <div class="strip" id="strip" aria-label="Scored windows"></div>
 <div class="stripnote" id="stripnote"></div>

 <div class="controls">
  <button id="play">Play</button>
  <button id="reset" class="sec">Reset</button>
  <button id="step-" class="sec">&#8592; Frame</button>
  <button id="step+" class="sec">Frame &#8594;</button>
  <input type="range" id="slider" min="0" value="0" step="1" aria-label="Frame">
  <span class="seg" role="group" aria-label="Pitch view">
    <button id="v-sync" class="on">Sync view</button>
    <button id="v-stab">Stability view</button></span>
  <label>Speed <select id="speed">
    <option value="2">0.5&times;</option><option value="1" selected>1&times;</option>
    <option value="0.5">2&times;</option><option value="0.25">4&times;</option></select></label>
 </div>

 <div class="legend">
  <span><i style="background:var(--att);border:1px solid var(--attedge)"></i>attacking</span>
  <span><i style="background:var(--def);border:1px solid var(--defedge)"></i>defending</span>
  <span><i class="bar" style="background:var(--insync)"></i><span class="lg-on">pair in sync</span></span>
  <span><i class="bar" style="background:var(--outsync)"></i><span class="lg-off">pair out of sync</span></span>
  <span><i class="bar" style="background:var(--unknownpair)"></i>not scored (ineligible)</span>
  <span><i style="background:var(--ball)"></i>ball</span>
  <span id="status"></span>
 </div>
 <p class="hint">Pitch shown as played (raw tracking orientation).
  The rate shown is for the latest eligible 50-frame window containing the current frame (windows overlap, stepping 10 frames; a new eligible window takes over as soon as it starts and keeps its rate until its 50 frames end);
  greyed boxes are ineligible windows &mdash; click a box to jump to it.
  Sync view draws the 3 adjacent pairs as solid lines; stability view draws the same 3 pairs as dashed lines.
  Arrow keys step one frame, space toggles play, R resets. Playback stops at the end &mdash; it does not loop.</p>
</div>

<script>
const META = __META__, DATA = __DATA__, WINS = __WINDOWS__;
const NS = "http://www.w3.org/2000/svg";
const svg = document.getElementById("pitch");
const [PL, PW] = META.pitch, H = PL/2, W = PW/2;

function el(tag, attrs){const e=document.createElementNS(NS,tag);
  for(const k in attrs) e.setAttribute(k, attrs[k]); return e;}

// static pitch
(function(){
  const g = el("g",{});
  g.appendChild(el("rect",{x:-H,y:-W,width:PL,height:PW,fill:"none",stroke:"var(--pitchline)","stroke-width":.35}));
  g.appendChild(el("line",{x1:0,y1:-W,x2:0,y2:W,stroke:"var(--pitchline)","stroke-width":.35}));
  g.appendChild(el("circle",{cx:0,cy:0,r:9.15,fill:"none",stroke:"var(--pitchline)","stroke-width":.35}));
  [-1,1].forEach(s=>{
    g.appendChild(el("rect",{x:s<0?-H:H-16.5,y:-20.15,width:16.5,height:40.3,fill:"none",stroke:"var(--pitchline)","stroke-width":.35}));
    g.appendChild(el("rect",{x:s<0?-H:H-5.5,y:-9.16,width:5.5,height:18.32,fill:"none",stroke:"var(--pitchline)","stroke-width":.35}));
  });
  svg.appendChild(g);
})();

const layer = el("g",{}); svg.appendChild(layer);
const slider=document.getElementById("slider"), playBtn=document.getElementById("play"),
      speedSel=document.getElementById("speed"), status=document.getElementById("status");
slider.max = DATA.length-1;
document.getElementById("mid").textContent = META.match_id;
document.getElementById("note").textContent = META.note || "";
document.getElementById("dteam").textContent = META.defending || "";
document.getElementById("frange").textContent = "(" + META.f0 + "–" + META.f1 + ", " + DATA.length + " frames)";

let i = 0, timer = null, view = "sync";

const strip = document.getElementById("strip");
WINS.forEach((W,j)=>{
  const d = document.createElement("div");
  d.className = "box" + (W.ok ? "" : " off");
  d.title = "frames " + W.f0 + "-" + W.f1 + (W.ok
    ? " | SR " + pct(W.sr) + " | StabRate " + pct(W.st) : " | ineligible");
  d.onclick = ()=>{ const k = DATA.findIndex(fr=>fr.f >= W.f1); stop(); status.textContent = "";
    i = k < 0 ? DATA.length-1 : k; render(i); };
  strip.appendChild(d);
});
document.getElementById("stripnote").textContent = WINS.length
  ? WINS.filter(W=>W.ok).length + " of " + WINS.length + " windows eligible (each box = one "
    + META.window + "-frame window, stepping 10 frames)"
  : "Interval is shorter than one " + META.window + "-frame window: no rates scored.";

function setView(v){
  view = v;
  document.querySelector(".legend").classList.toggle("dash", v==="stab");
  document.getElementById("v-sync").classList.toggle("on", v==="sync");
  document.getElementById("v-stab").classList.toggle("on", v==="stab");
  document.querySelector(".lg-on").textContent = v==="sync" ? "pair in sync" : "pair stable";
  document.querySelector(".lg-off").textContent = v==="sync" ? "pair out of sync" : "pair unstable";
  render(i);
}
document.getElementById("v-sync").onclick = ()=>setView("sync");
document.getElementById("v-stab").onclick = ()=>setView("stab");

function render(k){
  const fr = DATA[k];
  document.getElementById("fid").textContent = fr.f;
  while(layer.firstChild) layer.removeChild(layer.firstChild);

  const lin = fr.pl.filter(p=>p.l>=0).sort((a,b)=>a.l-b.l);
  const col = st => st === true ? "var(--insync)" : st === false ? "var(--outsync)" : "var(--unknownpair)";
  if(view === "sync"){
    for(let s=0; s<lin.length-1; s++){
      const a = lin[s], b = lin[s+1];
      layer.appendChild(el("line",{x1:a.x,y1:a.y,x2:b.x,y2:b.y,stroke:col(fr.sync[s]),
        "stroke-width":.9,"stroke-linecap":"round"}));
    }
  } else {
    for(let s=0; s<lin.length-1; s++){
      const a = lin[s], b = lin[s+1];
      layer.appendChild(el("line",{x1:a.x,y1:a.y,x2:b.x,y2:b.y,stroke:col(fr.stab[s]),
        "stroke-width":.9,"stroke-linecap":"butt","stroke-dasharray":"1.6 1.1"}));
    }
  }
  fr.pl.forEach(p=>{
    const onLine = p.l>=0;
    layer.appendChild(el("circle",{cx:p.x,cy:p.y,r:onLine?1.9:1.35,
      fill: onLine?"var(--line)":(p.d?"var(--def)":"var(--att)"),
      stroke: onLine?"#0C2B24":(p.d?"var(--defedge)":"var(--attedge)"),"stroke-width":.22}));
    if(onLine){
      const t = el("text",{x:p.x,y:p.y-2.9,"text-anchor":"middle",
        fill:"var(--line)","font-size":"2.1","font-weight":"700",
        "font-family":"ui-monospace,Menlo,monospace"});
      t.textContent = p.l + (p.p? " "+p.p : "");
      layer.appendChild(t);
    }
  });
  if(fr.b){
    layer.appendChild(el("circle",{cx:fr.b[0],cy:fr.b[1],r:1.15,fill:"var(--ball)",
      stroke:"#fff","stroke-width":.28}));
  }
  slider.value = k;
  showWindow(fr.w);
}

function pct(v){ return v === null ? "n/a" : (v*100).toFixed(1) + "%"; }
function showWindow(w){
  const ro = document.getElementById("readout");
  document.querySelectorAll(".box").forEach((b,j)=>b.classList.toggle("cur", j===w));
  if(w === null){
    ro.innerHTML = '<span class="off">no scored window<br>at this frame</span>';
    return;
  }
  const W = WINS[w], hdr = "window " + W.f0 + "&ndash;" + W.f1 + (W.phase ? " &middot; " + W.phase : "");
  if(!W.ok){
    ro.innerHTML = '<span class="off">' + hdr + '<br><b class="off">ineligible</b></span>';
    return;
  }
  ro.innerHTML = hdr + (view === "sync"
    ? '<div class="row">SR_unit<span><b>' + pct(W.sr) + '</b> ' + W.ns + '/' + W.nse + '</span></div>'
    : '<div class="row">StabRate_unit<span><b>' + pct(W.st) + '</b> ' + W.nt + '/' + W.nte + '</span></div>');
}

function stop(){ if(timer){clearInterval(timer); timer=null;} playBtn.textContent="Play"; }
function play(){
  if(i >= DATA.length-1) return;           // finished: do not restart, do not loop
  stop(); playBtn.textContent="Pause";
  const ms = 100 * parseFloat(speedSel.value);
  timer = setInterval(()=>{
    if(i >= DATA.length-1){ stop(); status.innerHTML='<span class="end">end of sequence</span>'; return; }
    render(++i);
  }, ms);
}
playBtn.onclick = ()=>{ timer ? stop() : play(); };
function reset(){ stop(); status.textContent=""; i=0; render(i); }
document.getElementById("reset").onclick = reset;
speedSel.onchange = ()=>{ if(timer){ stop(); play(); } };
slider.oninput = ()=>{ stop(); status.textContent=""; i=+slider.value; render(i); };
document.getElementById("step-").onclick = ()=>{ stop(); i=Math.max(0,i-1); render(i); };
document.getElementById("step+").onclick = ()=>{ stop(); i=Math.min(DATA.length-1,i+1); render(i); };
document.addEventListener("keydown", e=>{
  if(e.key==="ArrowLeft"){ stop(); i=Math.max(0,i-1); render(i); e.preventDefault(); }
  else if(e.key==="ArrowRight"){ stop(); i=Math.min(DATA.length-1,i+1); render(i); e.preventDefault(); }
  else if(e.key==="r" || e.key==="R"){ reset(); }
  else if(e.code==="Space"){ timer?stop():play(); e.preventDefault(); }
});
render(0);
</script>
</body></html>
"""
