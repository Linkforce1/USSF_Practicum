"""Overlay Phase 4/5 coordination metrics (sync, and later stability) onto the
positional animations from :mod:`dci.animate`. Kept separate from that module
so each metric's audit view can grow independently without animate.py having
to know about sync/tension internals.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .adjacency import defensive_line, detect
from .animate import PITCH_L, PITCH_W, team_names
from .kinematics import player_velocity, rotate_velocity, velocity_quality
from .sync import build_match_sync
from .tracking import (attack_direction, frame_rotation, goalkeeper_ids,
                       load_ball, load_tracking, normalise_direction,
                       position_map)
from .windows import line_with_velocity


def fixed_team_line_with_velocity(match_dir, def_team, n=4, tracking=None):
    """Build one selected team's backline on every available match frame.

    This animation-specific path deliberately ignores frame-level
    ``ball_owning_team_id``.  It is useful when a provider ownership label
    flickers during an otherwise continuous attacking phase.  The research
    pipeline keeps using :func:`dci.tracking.defending_team` unchanged.
    """
    match_dir = Path(match_dir)
    tr = load_tracking(match_dir) if tracking is None else tracking
    teams = tr.team_id.dropna().unique()
    try:
        requested = float(def_team)
        matches = [team for team in teams if float(team) == requested]
    except (TypeError, ValueError):
        matches = [team for team in teams if str(team) == str(def_team)]
    if not matches:
        raise ValueError(f"Team {def_team} is not present in match {match_dir.name}")
    def_team = matches[0]

    fixed_frames = tr[["frame_id", "period_id"]].drop_duplicates().copy()
    fixed_frames["def_team"] = def_team
    gks = goalkeeper_ids(tr, match_dir)
    dirs = attack_direction(tr, gks)
    rot = frame_rotation(dirs, fixed_frames)
    trn = normalise_direction(tr, rot)
    line = defensive_line(trn, fixed_frames, gks, n=n)
    line["match_id"] = match_dir.name

    quality = velocity_quality(player_velocity(tr))
    vel = rotate_velocity(quality, rot.assign(match_id=match_dir.name))
    line_vel = line.merge(
        vel[["match_id", "frame_id", "player_id", "speed",
             "velocity_valid", "velocity_anomaly", "vxn", "vyn"]],
        on=["match_id", "frame_id", "player_id"], how="left",
    )
    return tr, trn, line, line_vel


def build_window_sync_animation(match_dir, window, out_path, n=4,
                                sync_flags=None, fixed_team=False):
    """Render one eligible Phase 3/4 window with the backline connector colored
    per adjacent pair by its frame-level `in_sync` state, and a static readout
    of the window's `sync_rate_unit`.

    ``window`` is a row (Series or dict) from :func:`dci.sync.window_sync_rate`
    output -- it must carry ``def_team``, ``first_frame``, ``last_frame``, and
    the ``sync_rate_unit``/``n_sync_eligible_unit``/``n_in_sync_unit`` columns.
    With ``fixed_team=True``, ``def_team`` is followed throughout the interval
    even when the provider's frame-level possession label changes.
    Unlike :func:`dci.animate.build_animation`, the frame range is exactly the
    window (no padding, no possession context) since the point is to audit
    one scored unit, not the surrounding play.
    """
    match_dir = Path(match_dir)
    def_team = window["def_team"]
    if fixed_team:
        _, trn, line, line_vel = fixed_team_line_with_velocity(
            match_dir, def_team, n=n)
    else:
        line, ctx = detect(match_dir, n=n)[0::2]
        trn = ctx["tracking"]
        line_vel = None
    ball = load_ball(match_dir)
    pos = position_map(match_dir).set_index("player_id").position.to_dict()

    fs, fe = int(window["first_frame"]), int(window["last_frame"])
    scope = line[(line.frame_id >= fs) & (line.frame_id <= fe)
                & (line.def_team == def_team)]
    frames = sorted(scope.frame_id.unique())
    if not frames:
        raise ValueError(f"no detected line for def_team {def_team} "
                         f"between frames {fs} and {fe}")

    if sync_flags is None:
        if line_vel is None:
            _, _, line_vel = line_with_velocity(match_dir, n=n)
        sync_flags = build_match_sync(line_vel=line_vel)
    sf = sync_flags[(sync_flags.def_team == def_team)
                    & (sync_flags.frame_id >= fs) & (sync_flags.frame_id <= fe)]
    sync_by_frame = {
        f: dict(zip(g.pair_slot, g.in_sync)) for f, g in sf.groupby("frame_id")
    }

    ln = line[line.frame_id.isin(frames)]
    tr = trn[trn.frame_id.isin(frames)]
    bl = ball[ball.frame_id.isin(frames)].set_index("frame_id")
    sign = tr[["frame_id", "attack_sign"]].drop_duplicates("frame_id").set_index("frame_id").attack_sign

    line_sets = {f: g.sort_values("slot") for f, g in ln.groupby("frame_id")}
    payload = []
    for f in frames:
        s = float(sign.get(f, 1))
        ff = tr[tr.frame_id == f]
        lset = line_sets[f]
        lids = list(lset.player_id)
        slots = list(lset.slot)
        players = [{
            "id": r.player_id,
            "x": round(float(r.xn), 2),
            "y": round(float(r.yn), 2),
            "d": int(r.team_id == def_team),
            "l": lids.index(r.player_id) if r.player_id in lids else -1,
            "p": pos.get(r.player_id, ""),
        } for r in ff.itertuples()]
        pairs = sync_by_frame.get(f, {})
        seg = [bool(pairs[f"{a}-{b}"]) if f"{a}-{b}" in pairs else None
              for a, b in zip(slots, slots[1:])]
        b = bl.loc[f] if f in bl.index else None
        payload.append({
            "f": int(f),
            "pl": players,
            "sync": seg,
            "b": [round(float(b.ball_x) * s, 2), round(float(b.ball_y) * s, 2)] if b is not None
                 and np.isfinite(b.ball_x) else None,
        })

    names = team_names(match_dir)
    readout = {
        "sync_rate_unit": (None if pd.isna(window.get("sync_rate_unit"))
                          else round(float(window["sync_rate_unit"]), 3)),
        "n_in_sync": int(window.get("n_in_sync_unit", 0) or 0),
        "n_eligible": int(window.get("n_sync_eligible_unit", 0) or 0),
        "phase": window.get("phase") or "",
    }
    meta = {"match_id": match_dir.name, "n": n,
            "note": f"{readout['phase'] or 'phase unknown'} · window "
                   f"{fs}-{fe} · sync audit",
            "f0": fs, "f1": fe,
            "defending": names.get(def_team, str(def_team)),
            "pitch": [PITCH_L, PITCH_W], "readout": readout}
    html = _WINDOW_TEMPLATE.replace("__META__", json.dumps(meta)) \
                           .replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path, len(payload)


_WINDOW_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DCI — window sync audit</title>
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
</style></head><body>
<div class="wrap">
 <header>
  <h1>Window sync audit</h1>
  <span class="kv">match <b id="mid"></b></span>
  <span class="kv">frame <b id="fid"></b> <span id="frange"></span></span>
  <span class="kv">defending <b id="dteam"></b></span>
  <span class="note" id="note"></span>
 </header>

 <div class="stage">
  <svg id="pitch" viewBox="-58 -38 116 76" role="img" aria-label="Pitch animation"></svg>
  <div class="readout" id="readout"></div>
 </div>

 <div class="controls">
  <button id="play">Play</button>
  <button id="reset" class="sec">Reset</button>
  <button id="step-" class="sec">&#8592; Frame</button>
  <button id="step+" class="sec">Frame &#8594;</button>
  <input type="range" id="slider" min="0" value="0" step="1" aria-label="Frame">
  <label>Speed <select id="speed">
    <option value="2">0.5&times;</option><option value="1" selected>1&times;</option>
    <option value="0.5">2&times;</option><option value="0.25">4&times;</option></select></label>
 </div>

 <div class="legend">
  <span><i style="background:var(--att);border:1px solid var(--attedge)"></i>attacking</span>
  <span><i style="background:var(--def);border:1px solid var(--defedge)"></i>defending</span>
  <span><i class="bar" style="background:var(--insync)"></i>pair in sync</span>
  <span><i class="bar" style="background:var(--outsync)"></i>pair out of sync</span>
  <span><i style="background:var(--ball)"></i>ball</span>
  <span id="status"></span>
 </div>
 <p class="hint">Own goal is always on the <strong>left</strong>; the defending team attacks right.
  The readout is this window's scored SR_unit -- it does not change frame to frame.
  Arrow keys step one frame, space toggles play. Playback stops at the end &mdash; it does not loop.</p>
</div>

<script>
const META = __META__, DATA = __DATA__;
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

(function(){
  const r = META.readout || {};
  const pct = (r.sync_rate_unit === null || r.sync_rate_unit === undefined)
    ? "n/a" : (r.sync_rate_unit * 100).toFixed(1) + "%";
  document.getElementById("readout").innerHTML =
    "SR_unit<b>" + pct + "</b>" + (r.n_eligible ? (r.n_in_sync + " / " + r.n_eligible + " pair-frames") : "");
})();

let i = 0, timer = null;

function render(k){
  const fr = DATA[k];
  document.getElementById("fid").textContent = fr.f;
  while(layer.firstChild) layer.removeChild(layer.firstChild);

  const lin = fr.pl.filter(p=>p.l>=0).sort((a,b)=>a.l-b.l);
  for(let s=0; s<lin.length-1; s++){
    const a = lin[s], b = lin[s+1];
    const state = fr.sync ? fr.sync[s] : null;
    const color = state === true ? "var(--insync)" : state === false ? "var(--outsync)" : "var(--unknownpair)";
    layer.appendChild(el("line",{x1:a.x,y1:a.y,x2:b.x,y2:b.y,stroke:color,
      "stroke-width":.9,"stroke-linecap":"round"}));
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
document.getElementById("reset").onclick = ()=>{
  stop(); status.textContent=""; i=0; render(i);
};
speedSel.onchange = ()=>{ if(timer){ stop(); play(); } };
slider.oninput = ()=>{ stop(); status.textContent=""; i=+slider.value; render(i); };
document.getElementById("step-").onclick = ()=>{ stop(); i=Math.max(0,i-1); render(i); };
document.getElementById("step+").onclick = ()=>{ stop(); i=Math.min(DATA.length-1,i+1); render(i); };
document.addEventListener("keydown", e=>{
  if(e.key==="ArrowLeft"){ stop(); i=Math.max(0,i-1); render(i); e.preventDefault(); }
  else if(e.key==="ArrowRight"){ stop(); i=Math.min(DATA.length-1,i+1); render(i); e.preventDefault(); }
  else if(e.code==="Space"){ timer?stop():play(); e.preventDefault(); }
});
render(0);
</script>
</body></html>
"""
