"""
G064 - Milestone 12: the live dashboard.

A tiny web server (Python's built-in http.server, no extra installs) that runs as a thread inside
scale_live.py. Two addresses:
    /          the dashboard page (HTML + JavaScript below)
    /status    a JSON snapshot of the live run, built on request by scale_live.snapshot()
The page asks for /status once a second and redraws: both agents' latest decisions, every replica,
request rate, p95 latency, CPU, and how ADRS is moving each agent's reward weights.

Normally started by scale_live.py. To look at the page without Docker (made-up data):
    python dashboard.py test          # then open http://localhost:8050
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from config import CONFIG

PORT = CONFIG["ports"]["dashboard"]


# ---------- BLOCK 1: the server ----------
def start_server(get_snapshot, port=None, on_post=None, host="127.0.0.1"):
    # get_snapshot: a function returning a dict; called for every /status request
    # on_post(path, data): called for POST requests, e.g. the node agents' logs on /log (Milestone 14)
    # host "0.0.0.0" = reachable from other laptops (4-laptop cluster), "127.0.0.1" = this computer only
    port = port or PORT

    class Handler(BaseHTTPRequestHandler):           # library class: we only fill in do_GET
        def do_GET(self):
            if self.path.startswith("/status"):
                body = json.dumps(get_snapshot()).encode()
                kind = "application/json"
            elif self.path in ("/", "/index.html"):
                body, kind = PAGE.encode(), "text/html; charset=utf-8"
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if on_post is None:
                self.send_response(404)
                self.end_headers()
                return
            try:
                data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                on_post(self.path, data)
                self.send_response(200)
            except Exception:                        # a bad log line must never stop the dashboard
                self.send_response(400)
            self.end_headers()

        def log_message(self, *args):                # keep the terminal quiet
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


# ---------- BLOCK 2: the page ----------
PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>G064 live cluster</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f6f5f1;--card:#fff;--ink:#1d1d1b;--mute:#6b6a65;--line:#e4e2db;--a1:#2f6fd6;--a2:#c2562b;
--ok:#2e8b57;--warn:#d9a21b;--bad:#c8372d;--off:#d8d6cf}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{display:flex;align-items:baseline;gap:16px;padding:16px 24px 8px;flex-wrap:wrap}
h1{font-size:18px;margin:0;font-weight:650}.sub{color:var(--mute)}
.pill{padding:2px 10px;border-radius:99px;font-size:12px;font-weight:600;background:var(--off)}
.pill.running{background:#dff1e6;color:var(--ok)}.pill.finished{background:#e6ecf8;color:var(--a1)}
main{display:grid;grid-template-columns:repeat(12,1fr);gap:14px;padding:8px 24px 24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.card h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute);margin:0 0 10px;font-weight:600}
.k{grid-column:span 2}.kv{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums}.kl{color:var(--mute);font-size:12px}
.span12{grid-column:span 12}.span8{grid-column:span 8}.span6{grid-column:span 6}.span4{grid-column:span 4}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin-top:6px}
.bar>i{display:block;height:100%;background:var(--a1)}
.pools{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.pool{border:1px solid var(--line);border-radius:8px;padding:10px}.pool b{font-size:13px}
.reps{display:flex;gap:6px;margin-top:8px}.rep{flex:1;border-radius:6px;padding:6px;font-size:11px;
color:#fff;min-height:44px}.rep.active{background:var(--ok)}.rep.starting{background:var(--warn)}
.rep.draining{background:#8a8a84}.rep.failed{background:var(--bad)}
.rep.stopped{background:transparent;color:var(--mute);border:1px dashed var(--off)}
table{width:100%;border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums}
th{text-align:left;color:var(--mute);font-weight:500;border-bottom:1px solid var(--line);padding:4px 6px}
td{padding:4px 6px;border-bottom:1px solid #f0efe9}
.y{color:var(--ok);font-weight:600}.n{color:var(--bad);font-weight:600}.m{color:var(--mute)}
svg{width:100%;height:150px;display:block}.legend{font-size:12px;color:var(--mute);margin-top:4px}
.legend span{display:inline-block;width:10px;height:3px;margin:0 4px 2px 10px;vertical-align:middle}
.agent{display:flex;gap:8px;align-items:center;margin-bottom:8px}.dot{width:10px;height:10px;border-radius:50%}
.wrow{display:flex;justify-content:space-between;margin:2px 0}
@media(max-width:1000px){.k{grid-column:span 4}.span8,.span6,.span4{grid-column:span 12}.pools{grid-template-columns:repeat(2,1fr)}}
</style></head><body>
<header><h1>G064 · live cluster</h1><span id="label" class="sub">waiting for a run…</span>
<span id="state" class="pill">idle</span><span id="clock" class="sub"></span></header>
<main>
<div class="card k"><div class="kl">requests / s now</div><div class="kv" id="k_rate">–</div><div class="kl" id="k_fc"></div></div>
<div class="card k"><div class="kl">p95 latency (last 10 s)</div><div class="kv" id="k_p95">–</div><div class="kl">goal ≤ 1.0 s</div></div>
<div class="card k"><div class="kl">mean latency (run)</div><div class="kv" id="k_mean">–</div><div class="kl" id="k_done"></div></div>
<div class="card k"><div class="kl">dropped + errors</div><div class="kv" id="k_drop">–</div><div class="kl" id="k_dropp"></div></div>
<div class="card k"><div class="kl">CPU-seconds used</div><div class="kv" id="k_cpu">–</div><div class="kl" id="k_cput"></div></div>
<div class="card k"><div class="kl">run progress</div><div class="kv" id="k_prog">–</div><div class="bar"><i id="k_bar" style="width:0"></i></div></div>

<div class="card span12" id="nodes_card" style="display:none"><h2>Laptops (node agents · logs arrive every 5 s)</h2>
<table><thead><tr><th>laptop</th><th>address</th><th>mode</th><th>last log</th><th>replica</th><th>up</th><th>tasks running / waiting</th><th>completed</th><th>dropped</th></tr></thead><tbody id="nodes_rows"></tbody></table></div>
<div class="card span12"><h2>Cluster: replicas per pool (scaling agent decides how many)</h2><div class="pools" id="pools"></div></div>

<div class="card span4"><h2>Request rate</h2><svg id="c_rate"></svg>
<div class="legend"><span style="background:var(--a1)"></span>actual<span style="background:var(--mute)"></span>forecast (Auto-SARIMA)</div></div>
<div class="card span4"><h2>p95 latency, seconds</h2><svg id="c_p95"></svg>
<div class="legend"><span style="background:var(--a2)"></span>p95 (10 s)<span style="background:var(--bad)"></span>goal</div></div>
<div class="card span4"><h2>Running replicas</h2><svg id="c_rep"></svg>
<div class="legend"><span style="background:var(--ok)"></span>replicas (of 8)</div></div>

<div class="card span6"><div class="agent"><i class="dot" style="background:var(--a1)"></i><h2 style="margin:0">Agent 1 · dispatch (every request)</h2></div>
<div class="sub" id="a1name"></div>
<table><thead><tr><th>t (s)</th><th>job</th><th>work</th><th>sent to</th><th>replica</th><th>its best server?</th><th>pool full?</th></tr></thead><tbody id="dec"></tbody></table></div>
<div class="card span6"><div class="agent"><i class="dot" style="background:var(--a2)"></i><h2 style="margin:0">Agent 2 · scaling (every 5 s)</h2></div>
<div class="sub" id="a2name"></div>
<table><thead><tr><th>t (s)</th><th>rate now / forecast</th><th id="sh"></th></tr></thead><tbody id="sdec"></tbody></table></div>

<div class="card span6"><h2>ADRS · dispatch agent (one live episode = 15 s)</h2><div id="adrs_d"></div><svg id="w_d" style="height:110px"></svg><div class="legend" id="lg_d"></div></div>
<div class="card span6"><h2>ADRS · scaling agent</h2><div id="adrs_s"></div><svg id="w_s" style="height:110px"></svg><div class="legend" id="lg_s"></div></div>
<div class="card span12" id="learn_card" style="display:none"><h2>Continual learning (background, low priority)</h2>
<div id="learn_head" style="margin-bottom:8px"></div>
<table><thead><tr><th>cycle started</th><th>live runs used</th><th>pair score before</th><th>scaling phase</th><th>dispatch phase</th><th>after</th><th>took</th></tr></thead><tbody id="learn_rows"></tbody></table>
<div class="sub" id="learn_swaps" style="margin-top:8px"></div></div>
</main>
<script>
const $=id=>document.getElementById(id);
const COLORS=["var(--a1)","var(--a2)","var(--ok)","#7a5bd6"];
function fmt(x,d=2){return (x===null||x===undefined||isNaN(x))?"–":(+x).toFixed(d)}
function line(svg,series,opts={}){ // series: [{pts:[[x,y]..], color, dash}]
  const W=svg.clientWidth||400,H=svg.clientHeight||150,p=24;let xs=[],ys=[];
  series.forEach(s=>s.pts.forEach(([x,y])=>{if(y!==null&&!isNaN(y)){xs.push(x);ys.push(y)}}));
  if(opts.ymin!==undefined)ys.push(opts.ymin);if(opts.ymax!==undefined)ys.push(opts.ymax);
  if(!xs.length){svg.innerHTML="";return}
  const x0=Math.min(...xs),x1=Math.max(...xs,x0+1),y0=Math.min(...ys),y1=Math.max(...ys,y0+1e-6);
  const X=x=>p+(x-x0)/(x1-x0)*(W-p-6),Y=y=>H-16-(y-y0)/(y1-y0)*(H-26);
  let g=`<line x1="${p}" y1="${H-16}" x2="${W-6}" y2="${H-16}" stroke="#e4e2db"/>`;
  [y0,(y0+y1)/2,y1].forEach(v=>g+=`<text x="2" y="${Y(v)+4}" font-size="10" fill="#6b6a65">${fmt(v,v<10?1:0)}</text>`);
  g+=`<text x="${W-6}" y="${H-2}" font-size="10" fill="#6b6a65" text-anchor="end">${fmt(x1,0)} s</text>`;
  series.forEach(s=>{const d=s.pts.filter(([x,y])=>y!==null&&!isNaN(y)).map(([x,y],i)=>(i?"L":"M")+X(x).toFixed(1)+","+Y(y).toFixed(1)).join("");
    g+=`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w||2}" ${s.dash?'stroke-dasharray="4 3"':''}/>`});
  svg.innerHTML=g}
function adrsBlock(a,hist,agent,el,svg,lg){
  if(!a){$(el).innerHTML='<div class="m">no live episode yet</div>';return}
  const last=a.last||{};let h='<table><thead><tr><th>objective</th><th>goal</th><th>last episode</th><th></th><th>weight</th></tr></thead><tbody>';
  Object.entries(a.objectives).forEach(([n,o])=>{const v=last.observed?last.observed[o.metric]:null;
    const met=v===null||v===undefined?null:(o.kind==="min"?v<=o.goal:v>=o.goal);
    const pct=o.metric.endsWith("rate");
    h+=`<tr><td>${n}</td><td>≤ ${pct?fmt(100*o.goal,1)+"%":fmt(o.goal,2)}</td><td>${v===null||v===undefined?"–":(pct?fmt(100*v,1)+"%":fmt(v,2))}</td>
    <td>${met===null?"":met?'<span class="y">met</span>':'<span class="n">missed</span>'}</td><td><b>${fmt(a.weights[n],2)}</b> <span class="m">(start ${fmt(o.w0,2)})</span></td></tr>`});
  const o=last.observed||{};
  $(el).innerHTML=h+"</tbody></table>"+(o.collapsed?'<div class="n">collapse: weights reset after 3 healthy episodes in a row</div>':"");
  const H=hist.filter(e=>e.agent===agent),names=Object.keys(a.objectives);
  line($(svg),names.map((n,i)=>({pts:H.map(e=>[e.t,e.weights[n]/a.objectives[n].w0]),color:COLORS[i]})),{ymin:0});
  $(lg).innerHTML="weight ÷ its start value:"+names.map((n,i)=>`<span style="background:${COLORS[i]}"></span>${n}`).join("")}
async function tick(){
  let s;try{s=await (await fetch("/status",{cache:"no-store"})).json()}catch(e){$("state").textContent="no connection";return}
  $("state").textContent=s.state;$("state").className="pill "+s.state;
  if(s.label){$("label").textContent=`${s.dispatch} (dispatch)  +  ${s.scaler} (scaling)`;
    $("a1name").textContent=s.dispatch;$("a2name").textContent=s.scaler}
  const t=s.totals||{},ser=s.series||[],last=ser[ser.length-1]||{};
  $("clock").textContent=s.t!==undefined?`t = ${fmt(s.t,0)} s`:"";
  $("k_rate").textContent=fmt(last.rate,1);$("k_fc").textContent=last.forecast?`forecast ${fmt(last.forecast,1)}`:"";
  if(s.cap){const c=s.cap;$("k_fc").innerHTML+=c.active?` · <span class="n">capped at ${fmt(c.max_rate,0)} (trace wanted ${fmt(c.wanted,1)})</span>`:` · cap ${fmt(c.max_rate,0)}`}
  $("k_p95").textContent=last.p95!==undefined&&last.p95!==null?fmt(last.p95,2)+" s":"–";
  $("k_p95").style.color=last.p95>1?"var(--bad)":"";
  $("k_mean").textContent=t.mean_latency!==undefined?fmt(t.mean_latency,3)+" s":"–";
  $("k_done").textContent=t.done!==undefined?`${t.done} of ${t.sent} answered`:"";
  $("k_drop").textContent=t.failed!==undefined?t.failed:"–";$("k_dropp").textContent=t.done?fmt(100*t.failed/t.done,1)+"% of answered"+(t.shed!==undefined?` · ${t.shed} shed early`:""):"";
  $("k_cpu").textContent=t.cpu_seconds!==undefined?fmt(t.cpu_seconds,0):"–";$("k_cput").textContent=t.done?fmt(t.cpu_seconds/Math.max(1,t.sent),3)+" per request":"";
  const prog=s.duration?Math.min(1,s.t/s.duration):0;$("k_prog").textContent=s.duration?Math.round(100*prog)+"%":(s.learning?"live":"–");$("k_bar").style.width=(s.duration?100*prog:100)+"%";
  if(s.nodes){$("nodes_card").style.display="";let h="";
    Object.entries(s.nodes).forEach(([n,v])=>{const reps=Object.entries(v.replicas);const age=v.last_log_s;
      const live=age!==null&&age<15;
      reps.forEach(([r,w],i)=>{h+=`<tr>${i?'<td></td><td></td><td></td><td></td>':`<td><b>${n}</b></td><td class="m">${v.host}</td><td>${v.mode}</td>
        <td>${age===null?'<span class="n">no log yet</span>':live?`<span class="y">${fmt(age,0)} s ago</span>`:`<span class="n">${fmt(age,0)} s ago</span>`}</td>`}
        <td>${r}</td><td>${w.up?(w.answering===false?'<span class="n">not answering</span>':'<span class="y">up</span>'):'<span class="m">stopped</span>'}</td>
        <td>${w.up?(w.tasks??"–")+" / "+(w.waiting??"–"):""}</td><td>${w.completed??""}</td><td>${w.dropped??""}</td></tr>`})});
    $("nodes_rows").innerHTML=h}
  if(s.learning){const L=s.learning;$("learn_card").style.display="";
    $("learn_head").innerHTML=`model version <b>${L.version}</b> · dispatch <b>${L.dispatch}</b> · scaling <b>${L.scaler}</b> · ${L.segments} live segments saved · `+
      (L.off?'<span class="m">learning is off for this run</span>':L.running?'<span class="y">learning cycle running…</span>':L.waiting_for>0?`first cycle after ${L.waiting_for} more segment(s)`:`next cycle in ${fmt(L.next_in/60,1)} min`);
    const ph=x=>!x?"–":x.skipped?'<span class="m">skipped</span>':(x.accepted?'<span class="y">accepted</span> ':'<span class="m">rejected</span> ')+fmt(x.score,3);
    $("learn_rows").innerHTML=L.log.slice().reverse().map(e=>`<tr><td>${e.started}</td><td>${e.live_runs}</td><td>${fmt(e.score_before,3)}</td><td>${ph(e.scaling)}</td><td>${ph(e.dispatch)}</td><td><b>${fmt(e.score_after,3)}</b>${e.changed&&e.changed.length?' → v'+e.version_after:''}</td><td>${e.minutes} min</td></tr>`).join("")||'<tr><td colspan="7" class="m">no cycle finished yet</td></tr>';
    $("learn_swaps").innerHTML=L.swaps.length?"swapped in live: "+L.swaps.map(w=>`t=${fmt(w.t,0)} s → v${w.version} (${w.changed.join(", ")})`).join(" · "):"no model swapped in yet"}
  // pools
  let ph="";(s.pools||[]).forEach(p=>{const reps=Object.entries(s.replicas).filter(([r,v])=>v.pool===p);
    const inf=reps.reduce((a,[r,v])=>a+v.inflight,0),slots=reps.filter(([r,v])=>v.status==="active").reduce((a,[r,v])=>a+v.slots,0)||1;
    ph+=`<div class="pool"><b>${p}</b> <span class="m">${inf} in flight / ${slots} slots</span>${s.gate&&s.gate.shedding[p]?' <span class="n">shedding</span>':''}<div class="bar"><i style="width:${Math.min(100,100*inf/slots/2)}%;background:${inf>slots?'var(--bad)':'var(--a1)'}"></i></div><div class="reps">`+
    reps.map(([r,v])=>`<div class="rep ${v.status}"><b>${r}</b><br>${v.status}${v.status==="active"?" · "+v.inflight:""}</div>`).join("")+"</div></div>"});
  $("pools").innerHTML=ph;
  line($("c_rate"),[{pts:ser.map(e=>[e.t,e.rate]),color:"var(--a1)"},{pts:ser.map(e=>[e.t,e.forecast]),color:"var(--mute)",dash:1}],{ymin:0});
  line($("c_p95"),[{pts:ser.map(e=>[e.t,e.p95]),color:"var(--a2)"},{pts:ser.map(e=>[e.t,1.0]),color:"var(--bad)",dash:1,w:1}],{ymin:0});
  line($("c_rep"),[{pts:ser.map(e=>[e.t,e.replicas]),color:"var(--ok)"}],{ymin:0,ymax:8});
  $("dec").innerHTML=(s.decisions||[]).map(d=>`<tr><td>${fmt(d.t,1)}</td><td>${d.kind}</td><td>${d.work}</td><td><b>${d.pool}</b></td><td class="m">${d.replica}</td>
    <td>${d.best?'<span class="y">yes</span>':'<span class="m">no ('+d.best_server+')</span>'}</td><td>${d.overload?'<span class="n">full</span>':'<span class="m">free</span>'}</td></tr>`).join("");
  $("sh").textContent=(s.pools||[]).map(p=>p).join("  ·  ")+"  (load → replicas wanted)";
  $("sdec").innerHTML=(s.scaler_decisions||[]).map(d=>`<tr><td>${fmt(d.t,1)}</td><td>${fmt(d.rate_now,1)} / ${fmt(d.rate_fc,1)}</td><td>`+
    (s.pools||[]).map(p=>`${fmt(d.util[p],2)}→<b>${d.want[p]}</b>${d.want[p]!==d.replicas[p]?(d.want[p]>d.replicas[p]?' <span class="y">▲</span>':' <span class="n">▼</span>'):''}`).join(" · ")+"</td></tr>").join("");
  const A=s.adrs||{},H=s.adrs_history||[];
  adrsBlock(A.dispatch,H,"dispatch","adrs_d","w_d","lg_d");adrsBlock(A.scaler,H,"scaler","adrs_s","w_s","lg_s")}
setInterval(tick,1000);tick();
</script></body></html>"""


# ---------- BLOCK 3: made-up data, to check the page without Docker ----------
def fake_feed():
    import math
    import random
    import time
    import adrs as A
    pools = ["cpu-1", "gpu-1", "storage-1", "io-1"]
    t0, rng = time.time(), random.Random(1)
    ad = {"dispatch": A.new_adrs(A.DISPATCH_OBJECTIVES), "scaler": A.new_adrs(A.SCALER_OBJECTIVES)}
    state = {"series": [], "hist": [], "last_adrs": t0, "dec": [], "sdec": []}

    def snapshot():
        t = time.time() - t0
        rate = 18 + 6 * math.sin(t / 20) + rng.uniform(-1, 1)
        p95 = max(0.2, 0.5 + 0.8 * math.sin(t / 15) + rng.uniform(-.1, .1))
        reps = {}
        for p in pools:
            base = p.split("-")[0]
            second = "active" if math.sin(t / 12 + len(p)) > 0 else "stopped"
            reps[p] = {"pool": p, "status": "active", "inflight": rng.randint(0, 5), "slots": 2}
            reps[f"{base}-2"] = {"pool": p, "status": second, "inflight": rng.randint(0, 3) if second == "active" else 0,
                                 "slots": 2}
        state["series"].append({"t": t, "rate": rate, "forecast": rate + rng.uniform(-2, 2), "p95": p95,
                                "replicas": sum(v["status"] == "active" for v in reps.values())})
        kind = rng.choice(["web", "analytics", "ml", "backup", "stream"])
        pool = rng.choice(pools)
        state["dec"].insert(0, {"t": t, "kind": kind, "work": rng.randint(20, 200), "pool": pool,
                                "replica": pool, "best": rng.random() < .6, "best_server": "gpu-1",
                                "overload": rng.random() < .2})
        if time.time() - state["last_adrs"] > 5:
            state["last_adrs"] = time.time()
            obs = {"p95_latency": p95, "drop_rate": rng.choice([0, 0, .01]), "overload_rate": rng.uniform(.05, .4),
                   "cpu_per_task": rng.uniform(.3, .5)}
            for k, a in ad.items():
                A.update(a, obs)
                state["hist"].append({"t": t, "agent": k, "observed": obs, "weights": dict(a["w"])})
            state["sdec"].insert(0, {"t": t, "rate_now": rate, "rate_fc": rate + 1,
                                     "util": {p: rng.uniform(.2, 1.4) for p in pools},
                                     "replicas": {p: 1 for p in pools}, "want": {p: rng.choice([1, 2]) for p in pools}})
        last = {k: next((h for h in reversed(state["hist"]) if h["agent"] == k), None) for k in ad}
        return {"state": "running", "label": "demo", "dispatch": "dqn_adrs_s2", "scaler": "rl_joint", "t": t,
                "duration": 120, "pools": pools, "replicas": reps, "series": state["series"][-240:],
                "decisions": state["dec"][:12], "scaler_decisions": state["sdec"][:8],
                "adrs": {k: {"weights": a["w"], "objectives": a["objectives"], "last": last[k]} for k, a in ad.items()},
                "adrs_history": state["hist"],
                "totals": {"sent": int(t * 18), "done": int(t * 17.5), "failed": int(t / 30), "mean_latency": 0.21,
                           "cpu_seconds": t * 9}}
    return snapshot


if __name__ == "__main__":
    import sys
    import time
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        start_server(fake_feed())
        print(f"Dashboard with made-up data: http://localhost:{PORT}   (Ctrl+C to stop)")
        while True:
            time.sleep(1)
    print(__doc__)
