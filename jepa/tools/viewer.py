"""Episode viewer: a self-contained HTML page that plays Push-T episodes push by push.

Requested 2026-11-21: static path plots are unreadable at contact. This page shows one moment
at a time: play / pause, step back and forward (buttons or arrow keys), a slider, speed.
Drawn from the TRUE states (crisp), with the agent's own 64x64 view (both channels) beside it.

write_episodes(path, episodes, title)
  episodes: list of dicts with
    states  (T+1, 7)   [pusher x, y, vx, vy, T x, T y, T angle]   (required)
    actions (T, 2)     relative moves (drawn as the pusher's target)  (optional)
    frames  (T+1, C, r, r) uint8 or float in [0, 1]; C = 3 (rgb) or 2 (masks)   the agent's view   (optional)
    goal    (7,)       goal state: drawn as a green outline (and a pale pusher)   (optional)
    plans   (T, H, 2)  imagined pusher positions of the chosen plan, per step   (optional)
    values  (T,)       e.g. the critic's value at each step   (optional)
    labels  (T,) str   any per-step note (e.g. "approach", "push")   (optional)
    name    str
"""
import base64, json
import numpy as np


def _enc(ep):
    out = {"name": ep.get("name", ""), "states": np.round(np.asarray(ep["states"], float), 3).tolist()}
    for k in ["actions", "goal", "values"]:
        if ep.get(k) is not None:
            out[k] = np.round(np.asarray(ep[k], float), 3).tolist()
    if ep.get("plans") is not None:
        out["plans"] = np.round(np.asarray(ep["plans"], float), 1).tolist()
    if ep.get("labels") is not None:
        out["labels"] = [str(x) for x in ep["labels"]]
    if ep.get("frames") is not None:
        f = np.asarray(ep["frames"])
        if f.dtype != np.uint8:
            f = np.round(np.clip(f, 0, 1) * 255).astype(np.uint8)
        out["res"] = int(f.shape[-1]); out["ch"] = int(f.shape[-3])
        out["frames"] = base64.b64encode(f.tobytes()).decode()
    return out


def write_episodes(path, episodes, title="Push-T episodes"):
    data = json.dumps([_enc(e) for e in episodes])
    html = _PAGE.replace("__TITLE__", title).replace("__DATA__", data)
    open(path, "w").write(html)
    return path


_PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --bg:#fafaf8; --fg:#222; --muted:#777; --panel:#fff; --line:#ddd; --tee:#6b7a8f; --pusher:#2f6fd6; --goal:#2e9e5b; --target:#d6452f; --plan:#e08a1e; }
@media (prefers-color-scheme: dark) { :root { --bg:#1b1c1e; --fg:#e8e8e8; --muted:#999; --panel:#26282b; --line:#3a3d41; --tee:#9aa8bb; } }
body { margin:0; padding:16px; background:var(--bg); color:var(--fg); font:14px/1.4 system-ui, sans-serif; }
h1 { font-size:17px; margin:0 0 10px; }
.row { display:flex; gap:16px; flex-wrap:wrap; align-items:flex-start; }
canvas { background:var(--panel); border:1px solid var(--line); border-radius:6px; max-width:100%; }
.ctl { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin:10px 0; }
button, select { font:inherit; padding:4px 10px; border-radius:6px; border:1px solid var(--line); background:var(--panel); color:var(--fg); cursor:pointer; }
input[type=range] { width:320px; max-width:100%; }
.info { font-variant-numeric: tabular-nums; color:var(--fg); }
.muted { color:var(--muted); font-size:12px; }
.legend span { margin-right:12px; }
</style></head><body>
<h1>__TITLE__</h1>
<div class="ctl">
  <select id="ep"></select>
  <button id="back" title="step back (left arrow)">&#9664;</button>
  <button id="play" title="play / pause (space)">Play</button>
  <button id="fwd" title="step forward (right arrow)">&#9654;</button>
  <input id="t" type="range" min="0" value="0">
  <select id="speed"><option value="1000">1 /s</option><option value="400" selected>2.5 /s</option><option value="150">7 /s</option></select>
</div>
<div class="row">
  <canvas id="world" width="512" height="512"></canvas>
  <div>
    <canvas id="view" width="256" height="256"></canvas>
    <div class="muted">what the agent sees (64 x 64)</div>
    <p class="info" id="info"></p>
    <canvas id="vals" width="256" height="90"></canvas>
    <div class="muted" id="valnote"></div>
  </div>
</div>
<p class="legend muted"><span style="color:var(--tee)">&#9632; T</span><span style="color:var(--pusher)">&#9679; pusher</span>
<span style="color:var(--goal)">&#9633; goal</span><span style="color:var(--target)">+ target of this move</span>
<span style="color:var(--plan)">&#183;&#183; imagined plan</span> &nbsp;faint lines: the path so far</p>
<script>
const EPS = __DATA__;
const BAR=[[-60,30],[60,30],[60,0],[-60,0]], STEM=[[-15,30],[-15,120],[15,120],[15,30]];
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const W = document.getElementById('world').getContext('2d'), V = document.getElementById('view').getContext('2d');
const G = document.getElementById('vals').getContext('2d');
const sel = document.getElementById('ep'), slider = document.getElementById('t'), info = document.getElementById('info');
let ep = 0, t = 0, timer = null, frames = null;
EPS.forEach((e, i) => { const o = document.createElement('option'); o.value = i; o.textContent = e.name || ('episode ' + i); sel.appendChild(o); });
function decode(e) { if (!e.frames) return null; const b = atob(e.frames), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a; }
function load(i) { ep = i; frames = decode(EPS[i]); slider.max = EPS[i].states.length - 1; t = 0; draw(); }
const Y = y => 512 - y;
function tee(ctx, s, fill, stroke) {
  const c = Math.cos(s[6]), si = Math.sin(s[6]);
  for (const poly of [BAR, STEM]) {
    ctx.beginPath();
    poly.forEach(([x, y], k) => { const X = s[4] + c * x - si * y, YY = s[5] + si * x + c * y; k ? ctx.lineTo(X, Y(YY)) : ctx.moveTo(X, Y(YY)); });
    ctx.closePath(); if (fill) { ctx.fillStyle = fill; ctx.fill(); } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.stroke(); }
  }
}
function draw() {
  const e = EPS[ep], S = e.states, s = S[t];
  slider.value = t;
  W.clearRect(0, 0, 512, 512);
  if (e.goal) { tee(W, e.goal, null, css('--goal')); W.globalAlpha = 0.25; W.beginPath(); W.arc(e.goal[0], Y(e.goal[1]), 15, 0, 7); W.fillStyle = css('--goal'); W.fill(); W.globalAlpha = 1; }
  W.globalAlpha = 0.35; W.lineWidth = 1;
  for (const [i, col] of [[0, css('--pusher')], [4, css('--tee')]]) { W.beginPath(); for (let k = 0; k <= t; k++) { k ? W.lineTo(S[k][i], Y(S[k][i + 1])) : W.moveTo(S[k][i], Y(S[k][i + 1])); } W.strokeStyle = col; W.stroke(); }
  W.globalAlpha = 1;
  tee(W, s, css('--tee'));
  W.beginPath(); W.arc(s[0], Y(s[1]), 15, 0, 7); W.fillStyle = css('--pusher'); W.fill();
  if (e.plans && t < e.plans.length) { W.fillStyle = css('--plan'); for (const p of e.plans[t]) { W.beginPath(); W.arc(p[0], Y(p[1]), 3, 0, 7); W.fill(); } }
  if (e.actions && t < e.actions.length) { const a = e.actions[t], x = s[0] + a[0], y = Y(s[1] + a[1]); W.strokeStyle = css('--target'); W.lineWidth = 2;
    W.beginPath(); W.moveTo(x - 7, y); W.lineTo(x + 7, y); W.moveTo(x, y - 7); W.lineTo(x, y + 7); W.stroke();
    W.setLineDash([4, 4]); W.beginPath(); W.moveTo(s[0], Y(s[1])); W.lineTo(x, y); W.stroke(); W.setLineDash([]); }
  // the agent's view
  V.clearRect(0, 0, 256, 256);
  if (frames) { const r = e.res, n = r * r, C = e.ch || 2, off = t * C * n, img = V.createImageData(r, r);
    for (let i = 0; i < n; i++) { const row = r - 1 - Math.floor(i / r), col = i % r, j = (row * r + col) * 4;
      if (C === 3) { img.data[j] = frames[off + i]; img.data[j + 1] = frames[off + n + i]; img.data[j + 2] = frames[off + 2 * n + i]; }
      else { const p = frames[off + i], q = frames[off + n + i];
        img.data[j] = 255 - 0.82 * p - 0.55 * q; img.data[j + 1] = 255 - 0.56 * p - 0.5 * q; img.data[j + 2] = 255 - 0.16 * p - 0.42 * q; }
      img.data[j + 3] = 255; }
    const tmp = document.createElement('canvas'); tmp.width = r; tmp.height = r; tmp.getContext('2d').putImageData(img, 0, 0);
    V.imageSmoothingEnabled = false; V.drawImage(tmp, 0, 0, 256, 256); }
  const moved = t > 0 ? Math.hypot(s[4] - S[t - 1][4], s[5] - S[t - 1][5]) : 0;
  info.innerHTML = `step <b>${t}</b> / ${S.length - 1}` + (e.labels && t < e.labels.length ? ` &middot; ${e.labels[t]}` : '') +
    `<br>pusher (${s[0].toFixed(0)}, ${s[1].toFixed(0)}) speed ${Math.hypot(s[2], s[3]).toFixed(0)} px/s` +
    `<br>T (${s[4].toFixed(0)}, ${s[5].toFixed(0)}) angle ${(s[6] * 180 / Math.PI % 360).toFixed(0)}&deg; &middot; moved ${moved.toFixed(1)} px in the last step` +
    (e.values && t < e.values.length ? `<br>value ${e.values[t].toFixed(2)}` : '');
  G.clearRect(0, 0, 256, 90);
  if (e.values) { const v = e.values, lo = Math.min(...v), hi = Math.max(...v) + 1e-9; G.strokeStyle = css('--fg'); G.lineWidth = 1; G.beginPath();
    v.forEach((x, k) => { const X = k / (v.length - 1) * 250 + 3, YY = 85 - (x - lo) / (hi - lo) * 80; k ? G.lineTo(X, YY) : G.moveTo(X, YY); }); G.stroke();
    G.fillStyle = css('--target'); G.fillRect(t / (v.length - 1) * 250 + 2, 0, 2, 90); document.getElementById('valnote').textContent = 'value over the episode (red: now)'; }
  else document.getElementById('valnote').textContent = '';
}
const step = d => { t = Math.max(0, Math.min(EPS[ep].states.length - 1, t + d)); draw(); };
function toggle() { if (timer) { clearInterval(timer); timer = null; play.textContent = 'Play'; return; }
  play.textContent = 'Pause'; timer = setInterval(() => { if (t >= EPS[ep].states.length - 1) { toggle(); return; } step(1); }, +document.getElementById('speed').value); }
const play = document.getElementById('play');
play.onclick = toggle; document.getElementById('back').onclick = () => step(-1); document.getElementById('fwd').onclick = () => step(1);
slider.oninput = () => { t = +slider.value; draw(); }; sel.onchange = () => load(+sel.value);
document.getElementById('speed').onchange = () => { if (timer) { toggle(); toggle(); } };
document.addEventListener('keydown', ev => { if (ev.key === 'ArrowRight') step(1); else if (ev.key === 'ArrowLeft') step(-1); else if (ev.key === ' ') { ev.preventDefault(); toggle(); } });
load(0);
</script></body></html>"""
