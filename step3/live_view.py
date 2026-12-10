"""
Live "panel to screen" view for the subscriber (solar_live_sub.py --live-port N).

A tiny web server (Python standard library only) runs inside the subscriber:
  GET  /        the dashboard page
  GET  /events  one Server-Sent Event per 1 s tick (farm power, flagged panels by
                class and by farm zone, latest minute rollup + forecasts, latency so far)
  POST /ack     the page reports "tick <seq> is on the screen" (+ whether the page
                was hidden at any time between receiving and painting it)

Measuring time to screen without trusting the browser's clock: the page sends
the ack right after the browser has painted the tick (two animation frames
after updating the page). The subscriber stamps the ack with ITS OWN clock, the
same clock as t_sample (time the panels were sampled; one machine on the
cluster, or same-node publishers). So
    screen_ms = t_ack(subscriber clock) - t_sample
is the time from panel sample to "seen on screen" PLUS the ack's trip back.
It is an upper bound (conservative): the true time to screen is lower by the
one-way return time of the ack.

Hidden pages: browsers stop painting (and stop animation frames) in a hidden or
minimised tab, so ticks that arrive then are painted only when the page is shown
again. Those acks carry hidden=true and are reported separately: they measure
when someone looked, not how fast the system is.

v2 (3 Dec): redesigned page (pipeline strip, budget bars, interactive charts with
hover, clickable fault classes filtering a 10 x 10 farm-zone map, rollup table,
data table, light/dark), hidden flag in the ack, screen statistics in the feed.
"""
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LIVE_ZONES = 100          # farm map: 10 x 10 zones, each 1 % of the panels


class LiveFeed:
    def __init__(self, port, title="Solar farm live view"):
        self.port, self.title = port, title
        self.clients = []                  # one queue per open page
        self.lock = threading.Lock()
        self.t_sample = {}                 # seq -> t_sample_ns
        self.acks = {}                     # seq -> (first t_ack_ns, hidden)
        self.last_screen_ms = None         # last ack from a VISIBLE page
        self.last_screen_seq = None
        self.vis_ms = []                   # screen ms of visible acks
        self.n_hidden = 0
        feed = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):     # quiet
                pass

            def do_GET(self):
                if self.path == "/" or self.path.startswith("/index"):
                    body = PAGE.replace("{{TITLE}}", feed.title).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/events":
                    q = queue.Queue(maxsize=50)
                    with feed.lock:
                        feed.clients.append(q)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()
                    try:
                        while True:
                            try:
                                msg = q.get(timeout=10)
                                self.wfile.write(b"data: " + msg + b"\n\n")
                            except queue.Empty:
                                self.wfile.write(b": ping\n\n")    # keep the connection open
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        with feed.lock:
                            if q in feed.clients:
                                feed.clients.remove(q)
                elif self.path.startswith("/favicon"):
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_error(404)

            def do_POST(self):
                t = time.time_ns()                  # stamp first, before parsing
                if self.path != "/ack":
                    self.send_error(404)
                    return
                n = int(self.headers.get("Content-Length", 0) or 0)
                try:
                    d = json.loads(self.rfile.read(n) or b"{}")
                    feed.ack(int(d.get("seq")), t, bool(d.get("hidden", False)))
                except Exception:
                    pass
                self.send_response(204)
                self.end_headers()

        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), H)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def ack(self, seq, t_ns, hidden=False):
        with self.lock:
            if seq in self.t_sample and seq not in self.acks:
                self.acks[seq] = (t_ns, hidden)
                ms = (t_ns - self.t_sample[seq]) / 1e6
                if hidden:
                    self.n_hidden += 1
                else:
                    self.vis_ms.append(ms)
                    self.last_screen_ms, self.last_screen_seq = ms, seq

    def publish(self, seq, t_sample_ns, rec):
        with self.lock:
            self.t_sample[seq] = t_sample_ns
            v = sorted(self.vis_ms)
            rec = dict(rec, title=self.title, last_screen_ms=self.last_screen_ms,
                       last_screen_seq=self.last_screen_seq, clients=len(self.clients),
                       screen_n=len(v), screen_hidden=self.n_hidden,
                       screen_within=sum(1 for x in v if x <= 1000),
                       screen_p50=v[len(v) // 2] if v else None)
            msg = json.dumps(rec).encode()
            for q in list(self.clients):
                try:
                    q.put_nowait(msg)
                except queue.Full:                   # a stalled page must not stall the subscriber
                    pass

    def screen_ms(self):
        """{seq: screen_ms} for every tick a page acknowledged (visible or hidden)."""
        with self.lock:
            return {s: (t - self.t_sample[s]) / 1e6 for s, (t, _) in self.acks.items()}

    def screen_hidden(self):
        """set of seqs whose ack came from a page that was hidden at some point."""
        with self.lock:
            return {s for s, (_, h) in self.acks.items() if h}

    def close(self):
        self.httpd.shutdown()


PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light"><head><meta charset="utf-8"><title>{{TITLE}}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{
 color-scheme:light;
 --page:#f4f6f9; --surface:#ffffff; --ink:#191919; --ink2:#5f6672; --hair:#e7e7e7; --axis:#c2c2c2;
 --ring:rgba(11,11,11,.08); --s1:#257de0; --s2:#f47230; --good:#0aac23; --goodtxt:#006c10;
 --crit:#dc3c3d; --warn:#fbb315; --track:#eef1f5; --shadow:0 1px 2px rgba(16,24,40,.06),0 1px 3px rgba(16,24,40,.08);
 --seq0:#eef4fc; --seq1:#cce3fd; --seq2:#9dc8f7; --seq3:#6aabf1; --seq4:#338ced; --seq5:#2370cd; --seq6:#1757ac; --seq7:#0e3d7e;
}
:root[data-theme="dark"]{
 color-scheme:dark;
 --page:#0b0b0b; --surface:#191919; --ink:#efefef; --ink2:#9c9c9c; --hair:#303030; --axis:#474747;
 --ring:rgba(255,255,255,.10); --s1:#338ced; --s2:#e76624; --good:#0aac23; --goodtxt:#53c556;
 --crit:#dc3c3d; --warn:#fbb315; --track:#262626; --shadow:none;
 --seq0:#1d2633; --seq1:#0e3d7e; --seq2:#0f4a96; --seq3:#1757ac; --seq4:#2370cd; --seq5:#338ced; --seq6:#6aabf1; --seq7:#b6d5f8;
}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.4 system-ui,-apple-system,"Segoe UI",Arial,sans-serif}
.wrap{max-width:1500px;margin:0 auto;padding:18px 22px 30px}
header{display:flex;align-items:flex-start;gap:16px;flex-wrap:wrap}
h1{font-size:22px;margin:0;font-weight:650;letter-spacing:-.2px}
.sub{color:var(--ink2);font-size:13px;margin-top:3px}
.spacer{flex:1}
.pill{display:inline-flex;align-items:center;gap:7px;padding:5px 11px;border-radius:999px;background:var(--surface);
 box-shadow:var(--shadow);border:1px solid var(--ring);font-size:13px;color:var(--ink2);white-space:nowrap}
.dot{width:9px;height:9px;border-radius:50%;background:var(--axis)}
.live .dot{background:var(--good);animation:pulse 1.6s infinite}
.lost .dot{background:var(--crit)}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(10,172,35,.45)}70%{box-shadow:0 0 0 9px rgba(10,172,35,0)}100%{box-shadow:0 0 0 0 rgba(10,172,35,0)}}
.ctrl{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.seg{display:inline-flex;background:var(--surface);border:1px solid var(--ring);border-radius:8px;overflow:hidden;box-shadow:var(--shadow)}
.seg button,.btn{border:0;background:transparent;color:var(--ink2);padding:6px 11px;font:inherit;font-size:13px;cursor:pointer}
.seg button.on{background:var(--s1);color:#fff}
.btn{background:var(--surface);border:1px solid var(--ring);border-radius:8px;box-shadow:var(--shadow)}
.btn:hover,.seg button:hover:not(.on){background:var(--track)}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:12px;box-shadow:var(--shadow);padding:14px 16px}
.k{font-size:12.5px;color:var(--ink2);font-weight:550}
.big{font-size:30px;font-weight:650;letter-spacing:-.5px;margin-top:2px;white-space:nowrap}
.unit{font-size:15px;font-weight:500;color:var(--ink2);margin-left:3px}
.note{font-size:12.5px;color:var(--ink2)}
.grid5{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin-top:14px}
.grid2{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px;margin-top:12px}
.grid23{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr);gap:12px;margin-top:12px}
@media (max-width:1100px){.grid5{grid-template-columns:repeat(2,minmax(0,1fr))}.grid2,.grid23{grid-template-columns:1fr}}
.budget{height:8px;border-radius:999px;background:var(--track);margin:9px 0 5px;position:relative;overflow:hidden}
.budget i{position:absolute;left:0;top:0;bottom:0;border-radius:999px;background:var(--good);transition:width .35s ease}
.ok{color:var(--goodtxt)} .bad{color:var(--crit)}
.badge{display:inline-flex;align-items:center;gap:5px;font-size:12.5px;font-weight:600}
.pipe{margin-top:14px;padding:14px 16px}
.stages{display:grid;grid-template-columns:1fr 40px 1fr 40px 1fr 40px 1fr;align-items:center}
.stage{border:1px solid var(--ring);border-radius:10px;padding:9px 12px;background:var(--page);min-height:64px}
.stage b{display:block;font-size:13.5px}
.stage span{font-size:12px;color:var(--ink2)}
.stage.hot{animation:flash .55s ease-out}
@keyframes flash{0%{border-color:var(--s1);box-shadow:0 0 0 3px rgba(37,125,224,.25)}100%{border-color:var(--ring);box-shadow:none}}
.arrow{height:2px;background:var(--axis);position:relative;margin:0 6px}
.arrow:after{content:"";position:absolute;right:-1px;top:-4px;border:5px solid transparent;border-left:7px solid var(--axis)}
.arrow .pkt{position:absolute;top:-4px;left:0;width:10px;height:10px;border-radius:50%;background:var(--s1);opacity:0}
.arrow .pkt.go{animation:travel .5s linear}
@keyframes travel{0%{left:0;opacity:1}100%{left:calc(100% - 10px);opacity:1}}
.spans{display:grid;grid-template-columns:5fr 2fr;gap:10px;margin-top:9px;font-size:12.5px;color:var(--ink2)}
.span{border-top:2px solid var(--axis);padding-top:4px;text-align:center}
.span.a{border-color:var(--s1)} .span.b{border-color:var(--s2)}
.span strong{color:var(--ink)}
.chead{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.chead .k{font-size:13.5px;color:var(--ink);font-weight:600}
.legend{display:flex;gap:14px;font-size:12.5px;color:var(--ink2);margin-left:auto}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
canvas{display:block;width:100%;height:230px;margin-top:8px;cursor:crosshair}
.tip{position:fixed;pointer-events:none;z-index:10;background:var(--surface);color:var(--ink);border:1px solid var(--ring);
 box-shadow:0 4px 16px rgba(0,0,0,.14);border-radius:8px;padding:7px 10px;font-size:12.5px;display:none;white-space:nowrap}
.tip .t{color:var(--ink2);font-size:12px;margin-bottom:2px}
.bars{margin-top:8px}
.bar{display:grid;grid-template-columns:110px 1fr 64px;gap:10px;align-items:center;padding:5px 6px;border-radius:7px;cursor:pointer}
.bar:hover{background:var(--track)}
.bar.sel{background:var(--track);outline:2px solid var(--s1)}
.bar.dim{opacity:.45}
.bar .nm{font-size:13px}
.bar .tr{height:12px;background:var(--track);border-radius:4px;overflow:hidden}
.bar .tr i{display:block;height:100%;background:var(--s1);border-radius:0 4px 4px 0;transition:width .35s ease}
.bar .vl{text-align:right;font-variant-numeric:tabular-nums;font-size:13px}
.mapwrap{display:flex;gap:16px;align-items:flex-start;margin-top:8px;flex-wrap:wrap}
.map{display:grid;grid-template-columns:repeat(10,1fr);gap:3px;width:min(100%,340px);aspect-ratio:1}
.cell{border-radius:4px;background:var(--seq0);transition:background-color .35s ease;cursor:pointer}
.cell:hover{outline:2px solid var(--ink);outline-offset:-1px}
.scale{display:flex;flex-direction:column;gap:6px;font-size:12.5px;color:var(--ink2);min-width:150px}
.ramp{height:10px;border-radius:5px;background:linear-gradient(90deg,var(--seq0),var(--seq2),var(--seq4),var(--seq6),var(--seq7))}
.rampl{display:flex;justify-content:space-between;font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:6px 8px;border-bottom:1px solid var(--hair);text-align:right;font-variant-numeric:tabular-nums}
th{color:var(--ink2);font-weight:550;font-size:12.5px}
th:first-child,td:first-child{text-align:left}
.hiddenwarn{display:none;margin-top:10px;padding:8px 12px;border-radius:8px;background:rgba(251,179,21,.14);border:1px solid rgba(251,179,21,.5);font-size:13px}
footer{margin-top:16px;color:var(--ink2);font-size:12.5px;line-height:1.5}
</style></head><body><div class="wrap">

<header>
 <div><h1 id="title">{{TITLE}}</h1>
  <div class="sub" id="subt">GPU analytics on every 1 s tick · RTI Connext DDS · waiting for the first tick</div></div>
 <div class="spacer"></div>
 <div class="ctrl">
  <span class="pill" id="pill"><span class="dot"></span><span id="status">connecting …</span></span>
  <span class="seg" id="win"><button data-w="60">60 s</button><button data-w="180" class="on">3 min</button><button data-w="300">5 min</button></span>
  <button class="btn" id="theme" title="switch light / dark">Dark mode</button>
 </div>
</header>

<div class="hiddenwarn" id="hw">This page was hidden for a while: ticks that arrived then were drawn only when it came back.
 They are counted separately (“hidden”) and kept out of the screen-time results.</div>

<div class="card pipe">
 <div class="k">What happens every second</div>
 <div class="stages" style="margin-top:8px">
  <div class="stage" id="st0"><b>Solar panels</b><span id="st0s">sampled every 1 s</span></div>
  <div class="arrow"><div class="pkt" id="p0"></div></div>
  <div class="stage" id="st1"><b>RTI Connext DDS</b><span>brokerless publish / subscribe</span></div>
  <div class="arrow"><div class="pkt" id="p1"></div></div>
  <div class="stage" id="st2"><b>GPU analytics</b><span>features · anomaly model · rollups</span></div>
  <div class="arrow"><div class="pkt" id="p2" style="background:var(--s2)"></div></div>
  <div class="stage" id="st3"><b>This screen</b><span>drawn, then confirmed back</span></div>
 </div>
 <div class="spans">
  <div class="span a">sample → results ready: <strong id="spA">–</strong></div>
  <div class="span b">results → on screen: <strong id="spB">–</strong></div>
 </div>
</div>

<div class="grid5">
 <div class="card"><div class="k">Farm power now</div><div class="big" id="kw">–</div><div class="note" id="kwn">sum of all panels this second</div></div>
 <div class="card"><div class="k">Panels flagged as faulty</div><div class="big" id="flag">–</div><div class="note" id="flagn">&nbsp;</div></div>
 <div class="card"><div class="k">Sample → results ready</div><div class="big" id="e2e">–</div>
  <div class="budget"><i id="e2eb" style="width:0"></i></div><div class="note" id="e2en">share of the 1 s budget</div></div>
 <div class="card"><div class="k">Sample → on this screen</div><div class="big" id="scr">–</div>
  <div class="budget"><i id="scrb" data-base="var(--s2)" style="width:0;background:var(--s2)"></i></div><div class="note" id="scrn">includes the confirmation's trip back</div></div>
 <div class="card"><div class="k">Within the 1 s target</div><div class="big" id="ont">–</div><div class="note" id="ontn">results · on screen</div></div>
</div>

<div class="grid2">
 <div class="card"><div class="chead"><span class="k">Farm power</span><span class="note">one point per second · hover for values</span></div>
  <canvas id="cpow"></canvas></div>
 <div class="card"><div class="chead"><span class="k">Latency per tick</span>
  <span class="legend"><span><i style="background:var(--s1)"></i>sample → results</span><span><i style="background:var(--s2)"></i>sample → screen</span></span></div>
  <canvas id="clat"></canvas><div class="note" id="lat_note">&nbsp;</div></div>
</div>

<div class="grid23">
 <div class="card"><div class="chead"><span class="k">Flagged panels by fault class</span><span class="note">this second · click a class to map it</span></div>
  <div class="bars" id="bars"></div></div>
 <div class="card"><div class="chead"><span class="k">Where the faults are</span><span class="note" id="mapnote">farm split into 100 zones · all fault classes</span></div>
  <div class="mapwrap"><div class="map" id="map"></div>
   <div class="scale"><div>flagged panels per zone</div><div class="ramp"></div><div class="rampl"><span>0</span><span id="mapmax">–</span></div>
    <div id="mapsel" style="margin-top:6px"></div>
    <div class="note" style="margin-top:6px">Hover a zone for its panels and fault mix.</div></div></div></div>
</div>

<div class="grid2">
 <div class="card"><div class="chead"><span class="k">Per-minute rollup</span><span class="note">closed at each simulated minute</span></div>
  <table id="roll"><thead><tr><th>minute</th><th>mean farm power</th><th>energy in the minute</th><th>forecast +1 / +15 / +60 min</th></tr></thead>
  <tbody><tr><td colspan="4" class="note" style="text-align:left">waiting for the first full minute …</td></tr></tbody></table>
  <div class="note" style="margin-top:6px">Forecasts start once 60 minutes of history exist (longer runs).</div></div>
 <div class="card"><div class="chead"><span class="k">Last 8 ticks (data table)</span></div>
  <table id="tbl"><thead><tr><th>tick</th><th>sim. time</th><th>farm kW</th><th>flagged</th><th>results ms</th><th>screen ms</th></tr></thead><tbody></tbody></table></div>
</div>

<footer>
 <b>How the screen time is measured.</b> After the browser has drawn a tick, this page sends a confirmation to the subscriber,
 which stamps it with the same clock that stamped the panel sample. Screen time = confirmation arrival − sample time, so it is an
 upper bound that includes the confirmation's trip back (here through the SSH tunnel). Results ready = sample → analytics finished.
 Browsers stop drawing in hidden or minimised tabs; ticks drawn after such a pause are marked “hidden” and kept out of the results.
</footer>
</div>
<div class="tip" id="tip"></div>

<script>
const $=id=>document.getElementById(id);
const CLASSES=["shading","open_circuit","bypass_diode","soiling","degradation","stuck_sensor","noisy_sensor","dropout"];
const NICE={shading:"shading",open_circuit:"open circuit",bypass_diode:"bypass diode",soiling:"soiling",degradation:"degradation",
 stuck_sensor:"stuck sensor",noisy_sensor:"noisy sensor",dropout:"dropout"};
let W=180, H=[], selClass=null, lastRec=null, panels=0, runKey=null, nRes=0, nResOk=0, hidEpoch=0;
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmt=(v,d=0)=>v==null||isNaN(v)?"–":Number(v).toLocaleString(undefined,{maximumFractionDigits:d,minimumFractionDigits:d});

document.querySelectorAll('#win button').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('#win button').forEach(x=>x.classList.toggle('on',x===b));W=+b.dataset.w;drawAll();});
$('theme').onclick=()=>{const r=document.documentElement;r.dataset.theme=r.dataset.theme==='dark'?'light':'dark';
 $('theme').textContent=r.dataset.theme==='dark'?'Light mode':'Dark mode';drawAll();
 if(lastRec)renderMap(lastRec);};
document.addEventListener('visibilitychange',()=>{if(document.hidden)hidEpoch++;});

/* ---------- faults: bars + map ---------- */
const bars=$('bars');
CLASSES.forEach(c=>{const d=document.createElement('div');d.className='bar';d.dataset.c=c;
 d.innerHTML=`<span class="nm">${NICE[c]}</span><span class="tr"><i style="width:0"></i></span><span class="vl">0</span>`;
 d.onclick=()=>{selClass=selClass===c?null:c;updateSel();if(lastRec)renderMap(lastRec);};bars.appendChild(d);});
function updateSel(){bars.querySelectorAll('.bar').forEach(b=>{b.classList.toggle('sel',b.dataset.c===selClass);
 b.classList.toggle('dim',!!selClass&&b.dataset.c!==selClass);});
 $('mapnote').textContent='farm split into 100 zones · '+(selClass?NICE[selClass]+' only':'all fault classes');
 $('mapsel').innerHTML=selClass?`<span class="btn" style="padding:3px 9px;cursor:pointer" id="clr">✕ show all classes</span>`:'';
 const cl=$('clr');if(cl)cl.onclick=()=>{selClass=null;updateSel();if(lastRec)renderMap(lastRec);};}
const map=$('map');
for(let i=0;i<100;i++){const c=document.createElement('div');c.className='cell';map.appendChild(c);
 c.onmousemove=e=>zoneTip(e,i);c.onmouseleave=hideTip;}
function zoneCounts(r){const z=(r.zones&&r.zones.per_class)||{};const out=new Array(100).fill(0);
 Object.entries(z).forEach(([k,arr])=>{if(!selClass||k===selClass)arr.forEach((v,i)=>out[i]+=v);});return out;}
function renderMap(r){const v=zoneCounts(r),mx=Math.max(1,...v);$('mapmax').textContent=fmt(mx);
 const steps=['--seq0','--seq1','--seq2','--seq3','--seq4','--seq5','--seq6','--seq7'].map(css);
 map.querySelectorAll('.cell').forEach((c,i)=>{const t=v[i]/mx;c.style.backgroundColor=v[i]===0?steps[0]:steps[1+Math.min(6,Math.floor(t*6.999))];});}
function zoneTip(e,i){if(!lastRec)return;const per=lastRec.zones&&lastRec.zones.per_class||{};const zp=Math.ceil(panels/100);
 const mix=Object.entries(per).map(([k,a])=>[k,a[i]]).filter(x=>x[1]>0).sort((a,b)=>b[1]-a[1]);
 const tot=mix.reduce((s,x)=>s+x[1],0);
 showTip(e,`Zone ${i+1} · panels ${fmt(i*zp)}–${fmt(Math.min(panels,(i+1)*zp)-1)}`,
  `<b>${fmt(tot)}</b> flagged (${fmt(100*tot/Math.max(1,zp),2)} %)`+(mix.length?'<br>'+mix.slice(0,4).map(x=>`${NICE[x[0]]||x[0]}: ${fmt(x[1])}`).join('<br>'):''));}

/* ---------- tooltip ---------- */
const tip=$('tip');
function showTip(e,t,h){tip.innerHTML=`<div class="t">${t}</div>${h}`;tip.style.display='block';
 const x=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8),y=Math.min(e.clientY+14,innerHeight-tip.offsetHeight-8);
 tip.style.left=x+'px';tip.style.top=y+'px';}
function hideTip(){tip.style.display='none';}

/* ---------- charts (canvas, crisp on any screen) ---------- */
function niceTicks(lo,hi,n=4){if(hi<=lo)hi=lo+1;const span=hi-lo,raw=span/n,p=Math.pow(10,Math.floor(Math.log10(raw)));
 const st=[1,2,2.5,5,10].map(m=>m*p).find(s=>span/s<=n)||10*p;const a=Math.floor(lo/st)*st,b=Math.ceil(hi/st)*st,t=[];
 for(let v=a;v<=b+st/2;v+=st)t.push(+v.toFixed(10));return t;}
function setup(cv){const dpr=window.devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;
 if(cv.width!==Math.round(w*dpr)||cv.height!==Math.round(h*dpr)){cv.width=Math.round(w*dpr);cv.height=Math.round(h*dpr);}
 const x=cv.getContext('2d');x.setTransform(dpr,0,0,dpr,0,0);x.clearRect(0,0,w,h);return [x,w,h];}
function lineChart(cv,series,o){const [x,w,h]=setup(cv),R=14,T=10,B=26;let L=64;
 const pts=series.flatMap(s=>s.data.filter(p=>p.y!=null)); cv._geo=null;
 x.font='12px system-ui,Segoe UI,sans-serif';
 if(pts.length<2){x.fillStyle=css('--ink2');x.textAlign='left';x.textBaseline='middle';x.fillText('collecting data …',L+8,h/2);return;}
 const x1=Math.max(...pts.map(p=>p.x)),x0=x1-W+1;
 const vis=pts.filter(p=>p.x>=x0);
 let lo=Math.min(...vis.map(p=>p.y)),hi=Math.max(...vis.map(p=>p.y));
 if(o.zero)lo=0; const pad=(hi-lo)*0.12||Math.abs(hi)*0.02||1; if(!o.zero)lo-=pad; hi+=pad;
 const ticks=niceTicks(lo,hi); lo=ticks[0]; hi=ticks[ticks.length-1];
 L=Math.max(48,...ticks.map(t=>x.measureText(o.fmt(t)).width+16)); const pw=w-L-R,ph=h-T-B;
 const X=v=>L+(v-x0)/(W-1)*pw, Y=v=>T+ph-(v-lo)/(hi-lo)*ph;
 x.strokeStyle=css('--hair');x.lineWidth=1;x.fillStyle=css('--ink2');x.textAlign='right';x.textBaseline='middle';
 ticks.forEach(t=>{const y=Math.round(Y(t))+.5;x.beginPath();x.moveTo(L,y);x.lineTo(L+pw,y);x.stroke();x.fillText(o.fmt(t),L-8,y);});
 x.textAlign='center';x.textBaseline='top';
 const xs=W<=60?[0,15,30,45,59]:W<=180?[0,60,120,179]:[0,60,120,180,240,299];
 xs.forEach(a=>{x.fillText(a===0?'now':'−'+a+' s',X(x1-a),T+ph+7);});
 x.strokeStyle=css('--axis');x.beginPath();x.moveTo(L,T+ph+.5);x.lineTo(L+pw,T+ph+.5);x.stroke();
 if(o.budget!=null&&o.budget<=hi){const y=Y(o.budget);x.setLineDash([5,4]);x.strokeStyle=css('--crit');x.beginPath();x.moveTo(L,y);x.lineTo(L+pw,y);x.stroke();x.setLineDash([]);
  x.fillStyle=css('--crit');x.textAlign='left';x.textBaseline='bottom';x.fillText('1 s target',L+6,y-3);}
 series.forEach(s=>{const d=s.data.filter(p=>p.y!=null&&p.x>=x0);if(!d.length)return;
  if(s.fill){x.beginPath();d.forEach((p,i)=>i?x.lineTo(X(p.x),Y(p.y)):x.moveTo(X(p.x),Y(p.y)));
   x.lineTo(X(d[d.length-1].x),T+ph);x.lineTo(X(d[0].x),T+ph);x.closePath();x.globalAlpha=.10;x.fillStyle=css(s.color);x.fill();x.globalAlpha=1;}
  x.strokeStyle=css(s.color);x.lineWidth=2;x.lineJoin='round';x.beginPath();
  let prev=null;d.forEach(p=>{(prev!=null&&p.x===prev+1)?x.lineTo(X(p.x),Y(p.y)):x.moveTo(X(p.x),Y(p.y));prev=p.x;});x.stroke();
  const e=d[d.length-1];x.fillStyle=css(s.color);x.beginPath();x.arc(X(e.x),Y(e.y),4,0,7);x.fill();
  x.strokeStyle=css('--surface');x.lineWidth=2;x.stroke();});
 cv._geo={x0,x1,L,pw};
 if(cv._hx!=null){const v=Math.round(x0+(cv._hx-L)/pw*(W-1));if(v>=x0&&v<=x1){x.strokeStyle=css('--axis');x.lineWidth=1;
  x.beginPath();x.moveTo(Math.round(X(v))+.5,T);x.lineTo(Math.round(X(v))+.5,T+ph);x.stroke();
  series.forEach(s=>{const p=s.data.find(q=>q.x===v);if(p&&p.y!=null){x.fillStyle=css(s.color);x.beginPath();x.arc(X(v),Y(p.y),4.5,0,7);x.fill();
   x.strokeStyle=css('--surface');x.lineWidth=2;x.stroke();}});}}}
function hover(cv,tipf){cv.onmousemove=e=>{const r=cv.getBoundingClientRect();cv._hx=e.clientX-r.left;drawAll();const g=cv._geo;
  if(!g){hideTip();return;}const v=Math.round(g.x0+(cv._hx-g.L)/g.pw*(W-1));if(v<g.x0||v>g.x1){hideTip();return;}tipf(e,v);};
 cv.onmouseleave=()=>{cv._hx=null;hideTip();drawAll();};}
hover($('cpow'),(e,v)=>{const p=H.find(q=>q.seq===v);if(!p)return hideTip();
 showTip(e,`tick ${v} · ${p.tod}`,`farm power <b>${fmt(p.kw)} kW</b><br>${fmt(p.flag)} panels flagged`);});
hover($('clat'),(e,v)=>{const p=H.find(q=>q.seq===v);if(!p)return hideTip();
 showTip(e,`tick ${v} · ${p.tod}`,`<span style="color:var(--s1)">●</span> sample → results <b>${fmt(p.e2e,1)} ms</b><br>`+
  `<span style="color:var(--s2)">●</span> sample → screen <b>${p.scr==null?'–':fmt(p.scr,1)+' ms'}</b>`);});
function drawAll(){
 const pw=H.map(p=>({x:p.seq,y:p.kw})), lr=H.map(p=>({x:p.seq,y:p.e2e})), ls=H.map(p=>({x:p.seq,y:p.scr}));
 lineChart($('cpow'),[{data:pw,color:'--s1',fill:true}],{fmt:v=>Math.abs(v)>=1e4?fmt(v/1000,1)+' MW':fmt(v)+' kW'});
 const mx=Math.max(0,...lr.map(p=>p.y||0),...ls.map(p=>p.y||0));
 lineChart($('clat'),[{data:lr,color:'--s1'},{data:ls,color:'--s2'}],{zero:true,budget:1000,fmt:v=>fmt(v)+' ms'});
 $('lat_note').textContent=mx&&mx<1000?`Highest so far ${fmt(mx,1)} ms — the 1 s target is ${fmt(1000/mx,1)}× higher than this chart's tallest point.`:
  (mx>=1000?'The dashed red line marks the 1 s target.':' ');}
window.addEventListener('resize',drawAll);

/* ---------- live data ---------- */
function restart(id,cls){const s=$(id);s.classList.remove(cls);void s.offsetWidth;s.classList.add(cls);}
function pulse(){restart('p0','go');setTimeout(()=>restart('p1','go'),170);setTimeout(()=>restart('p2','go'),400);
 ['st0','st1','st2'].forEach((id,i)=>setTimeout(()=>restart(id,'hot'),i*190));setTimeout(()=>restart('st3','hot'),640);}
function setBudget(bar,lab,ms,what){if(ms==null)return;const pct=Math.min(100,ms/10);bar.style.width=Math.max(1.5,pct)+'%';
 bar.style.background=ms>1000?'var(--crit)':(bar.dataset.base||'');lab.innerHTML=(ms<=1000?'<span class="badge ok">✓</span> ':'<span class="badge bad">✕</span> ')+
  `${fmt(pct,1)} % of the 1 s budget${what?' · '+what:''}`;}
function tile(id,v,unit,d){$(id).innerHTML=v==null?'–':`${fmt(v,d)}<span class="unit">${unit}</span>`;}

function connect(){
 const es=new EventSource('/events');
 es.onopen=()=>{$('pill').className='pill live';$('status').textContent='live · one update per second';};
 es.onerror=()=>{$('pill').className='pill lost';$('status').textContent='no connection (run finished or between runs) · retrying';};
 es.onmessage=ev=>{const r=JSON.parse(ev.data),ep=hidEpoch,h0=document.hidden;
  const key=r.title+'|'+r.panels; if(key!==runKey||(lastRec&&r.seq<lastRec.seq)){H=[];nRes=0;nResOk=0;runKey=key;
   const tb=$('roll').tBodies[0];tb.innerHTML='<tr><td colspan="4" class="note" style="text-align:left">waiting for the first full minute …</td></tr>';}
  lastRec=r;panels=r.panels;
  $('title').textContent=r.title; document.title=r.title;
  $('subt').textContent=`${fmt(r.panels)} panels · simulated time ${r.tod} · tick ${r.seq} · ${r.clients} page${r.clients===1?'':'s'} watching`;
  $('st0s').textContent=`${fmt(r.panels)} panels, sampled every 1 s`;
  const mw=r.farm_kw>=1e4; tile('kw',mw?r.farm_kw/1000:r.farm_kw,mw?' MW':' kW',mw?1:0);
  $('kwn').textContent=`${fmt(r.farm_kw)} kW · simulated ${r.tod}`;
  tile('flag',r.n_flagged,'',0);$('flagn').textContent=`${fmt(100*r.n_flagged/Math.max(1,r.panels),2)} % of ${fmt(r.panels)} panels`;
  tile('e2e',r.e2e_ms,' ms',1);setBudget($('e2eb'),$('e2en'),r.e2e_ms,'this tick');
  if(r.last_screen_ms!=null){tile('scr',r.last_screen_ms,' ms',1);setBudget($('scrb'),$('scrn'),r.last_screen_ms,'tick '+r.last_screen_seq);}
  nRes++;if(r.e2e_ms<=1000)nResOk++;
  $('ont').innerHTML=`${fmt(100*nResOk/nRes,0)}<span class="unit">%</span>`+(r.screen_n?` · ${fmt(100*r.screen_within/r.screen_n,0)}<span class="unit">%</span>`:'');
  $('ontn').textContent=`results ${fmt(nResOk)}/${fmt(nRes)} ticks`+(r.screen_n?` · on screen ${fmt(r.screen_within)}/${fmt(r.screen_n)} (median ${fmt(r.screen_p50,0)} ms)`:' · on screen: waiting')
   +(r.screen_hidden?` · ${fmt(r.screen_hidden)} hidden`:'');
  $('hw').style.display=r.screen_hidden?'block':'none';
  $('spA').textContent=fmt(r.e2e_ms,1)+' ms';
  const prev=H.find(p=>p.seq===r.last_screen_seq);
  $('spB').textContent=(prev&&r.last_screen_ms!=null)?'+'+fmt(r.last_screen_ms-prev.e2e,1)+' ms':'–';
  if(prev&&r.last_screen_ms!=null)prev.scr=r.last_screen_ms;
  H.push({seq:r.seq,tod:r.tod,kw:r.farm_kw,flag:r.n_flagged,e2e:r.e2e_ms,scr:null});if(H.length>300)H.shift();
  const bc=r.by_class||{},mx=Math.max(1,...CLASSES.map(c=>bc[c]||0));
  bars.querySelectorAll('.bar').forEach(b=>{const v=bc[b.dataset.c]||0;b.querySelector('i').style.width=(100*v/mx)+'%';b.querySelector('.vl').textContent=fmt(v);});
  renderMap(r);
  if(r.minute_rollup){const m=r.minute_rollup,tb=$('roll').tBodies[0];if(tb.rows.length===1&&tb.rows[0].cells.length===1)tb.innerHTML='';
   const f=m.forecast_farm_kw?Object.values(m.forecast_farm_kw).map(v=>fmt(v)).join(' / ')+' kW':'–';
   const tr=tb.insertRow(0);[m.tod,fmt(m.farm_kw)+' kW',fmt(m.farm_kw/60,1)+' kWh',f].forEach(t=>tr.insertCell().textContent=t);
   while(tb.rows.length>6)tb.deleteRow(6);}
  const tb=$('tbl').tBodies[0];tb.innerHTML='';H.slice(-8).reverse().forEach(p=>{const tr=tb.insertRow();
   [p.seq,p.tod,fmt(p.kw),fmt(p.flag),fmt(p.e2e,1),p.scr==null?'–':fmt(p.scr,1)].forEach(t=>tr.insertCell().textContent=t);});
  drawAll();pulse();
  requestAnimationFrame(()=>requestAnimationFrame(()=>fetch('/ack',{method:'POST',
   body:JSON.stringify({seq:r.seq,hidden:h0||document.hidden||hidEpoch!==ep})}).catch(()=>{})));};
}
drawAll();connect();
</script></body></html>
"""
