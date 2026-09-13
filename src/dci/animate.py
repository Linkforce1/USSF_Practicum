"""Self-contained HTML animation of a possession, for auditing line detection.

Writes a single .html file with the frame data embedded. Opens in any browser,
no server and no network. Deliberately NOT published anywhere -- the practicum
rules forbid putting the SkillCorner dataset on a hosted page. Generated files
land in docs/figures/ and are git-ignored for the same reason.

Everything is drawn in the normalised frame: the defending team's own goal is
always on the LEFT and they attack to the right, so the detected line should sit
goal-side of the ball in every frame.

Phase spans come from dci.phases -- this module used to build its own from
`phase_index` alone and so kept a bug the notebook had already fixed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .adjacency import detect
from .phases import phase_intervals, phase_at
from .tracking import load_ball, position_map

PITCH_L, PITCH_W = 105.0, 68.0


def possession_span(match_dir, frame_id, def_team=None):
    """The phase interval containing `frame_id`, plus its label.

    `def_team` restricts to phases where that team is out of possession; without
    it the first covering phase wins, which may be the wrong team's. Falls back to
    a +/-5 s window around the frame when no phase covers it.
    """
    fs, fe, phase = phase_at(phase_intervals(match_dir), frame_id, def_team=def_team)
    if fs is None:
        return int(frame_id) - 50, int(frame_id) + 50, None
    return fs, fe, phase


def build_animation(match_dir, frame_start, frame_end, out_path,
                    n=4, pad=0, title_note="", lock_team=None, pack=None):
    """Render frames [frame_start, frame_end] of one match to an HTML player.

    `lock_team` restricts output to frames where that team is the DEFENDING side.
    Without it, a possession change mid-window swaps which team is highlighted and
    flips the pitch end-for-end, which makes the clip useless for auditing.

    `pack` is an optional pre-computed (line, ctx) from detect(), so a caller that
    already ran detection does not pay for it twice.
    """
    match_dir = Path(match_dir)
    line, ctx = pack if pack is not None else detect(match_dir, n=n)[0::2]
    trn, ball = ctx["tracking"], load_ball(match_dir)
    pos = position_map(match_dir).set_index("player_id").position.to_dict()

    lo, hi = frame_start - pad, frame_end + pad
    scope = line[(line.frame_id >= lo) & (line.frame_id <= hi)]
    if lock_team is not None:
        scope = scope[scope.def_team == lock_team]
    frames = sorted(scope.frame_id.unique())
    if not frames:
        raise ValueError(f"no detected line between frames {lo} and {hi}")

    ln = line[line.frame_id.isin(frames)]
    tr = trn[trn.frame_id.isin(frames)]
    bl = ball[ball.frame_id.isin(frames)].set_index("frame_id")

    # defending team + its rotation sign, per frame
    dteam = ln.groupby("frame_id").def_team.first()
    sign = tr[["frame_id", "attack_sign"]].drop_duplicates("frame_id").set_index("frame_id").attack_sign

    line_sets = {f: g.sort_values("slot") for f, g in ln.groupby("frame_id")}
    payload = []
    for f in frames:
        dt = dteam.loc[f]
        s = float(sign.get(f, 1))
        ff = tr[tr.frame_id == f]
        lset = line_sets[f]
        lids = list(lset.player_id)
        players = [{
            "id": r.player_id,
            "x": round(float(r.xn), 2),
            "y": round(float(r.yn), 2),
            "d": int(r.team_id == dt),
            "l": lids.index(r.player_id) if r.player_id in lids else -1,
            "p": pos.get(r.player_id, ""),
        } for r in ff.itertuples()]
        b = bl.loc[f] if f in bl.index else None
        payload.append({
            "f": int(f),
            "pl": players,
            "b": [round(float(b.ball_x) * s, 2), round(float(b.ball_y) * s, 2)] if b is not None
                 and np.isfinite(b.ball_x) else None,
        })

    names = _team_names(match_dir)
    dt0 = dteam.iloc[0]
    meta = {"match_id": match_dir.name, "n": n, "note": title_note,
            "f0": int(frames[0]), "f1": int(frames[-1]),
            "defending": names.get(dt0, str(dt0)),
            "pitch": [PITCH_L, PITCH_W]}
    html = _TEMPLATE.replace("__META__", json.dumps(meta)) \
                    .replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path, len(payload)


def show(path, height=700):
    """Render a generated animation inline in a notebook cell.

    The document is handed to an iframe via srcdoc so its CSS and script stay
    sandboxed from the notebook page -- injecting it with display(HTML(...))
    instead would leak the :root variables and collide on element ids.

    WARNING: the embedded frame data lands in the notebook's saved output, a few
    hundred KB of raw tracking per cell. That must not be committed, so the
    notebook writes the file and links it instead of calling this by default.
    """
    from IPython.display import HTML          # imported lazily: not needed offline
    import html as _html
    doc = Path(path).read_text()
    return HTML(
        f'<iframe srcdoc="{_html.escape(doc, quote=True)}" width="100%" '
        f'height="{height}" style="border:1px solid #D4D9D1;border-radius:3px" '
        f'loading="lazy"></iframe>'
    )


def animate_and_show(match_dir, frame_id, out_path=None, n=4, pad=100, height=700):
    """Generate the possession animation for `frame_id` and display it inline.

    Embeds raw tracking in the notebook output -- clear it before committing.
    """
    path, n_frames = animate_frame(match_dir, frame_id, out_path, n=n, pad=pad)
    print(f"{n_frames} frames ({n_frames/10:.1f}s) -> {path}")
    return show(path, height=height)


def _team_names(match_dir):
    """team_id -> short name, from the event tables."""
    pp = pd.read_csv(Path(match_dir) / "player_possessions.csv", low_memory=False,
                     usecols=["team_id", "team_shortname"]).dropna()
    return pp.groupby("team_id").team_shortname.first().to_dict()


def animate_frame(match_dir, frame_id, out_path=None, n=4, pad=0, lock_team=True):
    """Animate the possession containing `frame_id`, held to one defending team.

    Detection runs FIRST so the defending team is known before the phase interval
    is chosen -- both teams have a phase covering any frame, and the one that
    matters is the one where this team is defending.
    """
    match_dir = Path(match_dir)
    if out_path is None:
        out_path = Path("../docs/figures") / f"possession_{match_dir.name}_f{frame_id}.html"
    line, _, ctx = detect(match_dir, n=n)
    at = line[line.frame_id == frame_id]
    team = at.def_team.iloc[0] if (lock_team and len(at)) else None
    fs, fe, phase = possession_span(match_dir, frame_id, def_team=team)
    note = f"{phase or 'phase unknown'} · anchored on frame {frame_id}"
    return build_animation(match_dir, fs, fe, out_path, n=n, pad=pad,
                           title_note=note, lock_team=team, pack=(line, ctx))


_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DCI — possession audit</title>
<style>
 :root{--ink:#15191A;--soft:#4A544F;--faint:#78837C;--rule:#D4D9D1;
       --ground:#F1F3EF;--pitchfill:#F7F9F5;--pitchline:#C3CBC4;
       --def:#8FB8AA;--defedge:#3F6F60;--line:#1C5145;--link:#A2661A;
       --att:#CDD3CE;--attedge:#9AA49C;--ball:#93362B;}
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
 svg{width:100%;height:auto;display:block;background:var(--pitchfill);
     border:1px solid var(--rule);border-radius:3px}
 .controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-top:14px}
 button{font:600 13px/1 inherit;padding:9px 16px;border:1px solid var(--defedge);
        background:var(--line);color:#fff;border-radius:3px;cursor:pointer}
 button.sec{background:transparent;color:var(--line)}
 button:disabled{opacity:.4;cursor:default}
 button:focus-visible{outline:2px solid var(--link);outline-offset:2px}
 input[type=range]{flex:1 1 260px;min-width:200px;accent-color:var(--line)}
 label{font-size:12.5px;color:var(--soft)}
 select{font:13px inherit;padding:6px 8px;border:1px solid var(--rule);border-radius:3px;background:#fff}
 .legend{display:flex;flex-wrap:wrap;gap:16px;margin-top:14px;font-size:12.5px;color:var(--soft)}
 .legend i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px}
 .hint{margin-top:10px;font-size:12px;color:var(--faint)}
 .end{color:var(--ball);font-weight:600}
</style></head><body>
<div class="wrap">
 <header>
  <h1>Possession audit — defensive line detection</h1>
  <span class="kv">match <b id="mid"></b></span>
  <span class="kv">frame <b id="fid"></b> <span id="frange"></span></span>
  <span class="kv">N = <b id="nval"></b></span>
  <span class="kv">defending <b id="dteam"></b></span>
  <span class="note" id="note"></span>
 </header>

 <svg id="pitch" viewBox="-58 -38 116 76" role="img" aria-label="Pitch animation"></svg>

 <div class="controls">
  <button id="play">Play</button>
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
  <span><i style="background:var(--line)"></i>detected line (slot &middot; position)</span>
  <span><i style="background:var(--ball)"></i>ball</span>
  <span id="status"></span>
 </div>
 <p class="hint">Own goal is always on the <strong>left</strong>; the defending team attacks right.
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
document.getElementById("nval").textContent = META.n;
document.getElementById("note").textContent = META.note || "";
document.getElementById("dteam").textContent = META.defending || "";
document.getElementById("frange").textContent = "(" + META.f0 + "–" + META.f1 + ", " + DATA.length + " frames)";

let i = 0, timer = null;

function render(k){
  const fr = DATA[k];
  document.getElementById("fid").textContent = fr.f;
  while(layer.firstChild) layer.removeChild(layer.firstChild);

  const lin = fr.pl.filter(p=>p.l>=0).sort((a,b)=>a.l-b.l);
  if(lin.length>1){
    let d = "M " + lin.map(p=>p.x+" "+p.y).join(" L ");
    layer.appendChild(el("path",{d:d,fill:"none",stroke:"var(--link)","stroke-width":.7,
      "stroke-linecap":"round","stroke-linejoin":"round"}));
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
    if(i >= DATA.length-1){ stop(); status.innerHTML='<span class="end">end of possession</span>'; return; }
    render(++i);
  }, ms);
}
playBtn.onclick = ()=>{ timer ? stop() : play(); };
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
