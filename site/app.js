"use strict";
// PerfLab results site. Data comes from data/results.json and data/traces/*.json,
// written by scripts/build_site.py from the benchmark receipts.

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.body).getPropertyValue(name).trim();
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const SVG = "http://www.w3.org/2000/svg";

function fmtUs(us) {
  if (us >= 1000) return (us / 1000).toFixed(us >= 100000 ? 0 : 2) + " ms";
  return us.toFixed(us >= 100 ? 0 : 1) + " µs";
}
const shortName = (n) => n.replace(/^aten::/, "");

// ---- shared tooltip -------------------------------------------------------
function showTip(el, html, x, y) {
  el.innerHTML = html;
  el.hidden = false;
  const r = el.getBoundingClientRect();
  let left = x + 14, top = y + 14;
  if (left + r.width > innerWidth - 8) left = x - r.width - 14;
  if (top + r.height > innerHeight - 8) top = y - r.height - 14;
  el.style.left = Math.max(8, left) + "px";
  el.style.top = Math.max(8, top) + "px";
}
const hideTip = (el) => { el.hidden = true; };

function receiptLinks(urls) {
  return urls.map((u, i) => `<a href="${esc(u)}">${urls.length > 1 ? `raw result ${i + 1}` : "raw result"}</a>`).join(" ");
}

// ---- headline tiles ---------------------------------------------------------
function renderTiles(data) {
  $("tiles").innerHTML = data.headline.map((h) => `
    <div class="tile"><div class="v">${esc(h.value)}</div>
    <div class="l">${esc(h.label)}</div>
    <div class="r">${receiptLinks(h.receipts)}</div></div>`).join("");
}

// ---- bar chart: matmul ladder -----------------------------------------------
function renderLadder(data) {
  const rows = data.ladder.rows, ikj = rows.find((r) => r.kernel === "ikj").gflops;
  const W = 760, left = 200, right = 120, top = 8, rowH = 34;
  const H = top + rows.length * rowH + 28, plotW = W - left - right;
  const xmax = Math.ceil(Math.max(...rows.map((r) => r.gflops)) / 100) * 100;
  const sx = (v) => left + (plotW * v) / xmax;
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Matmul GFLOP/s per optimization step");
  let s = "";
  for (let v = 0; v <= xmax; v += 100) {
    s += `<line class="grid" x1="${sx(v)}" x2="${sx(v)}" y1="${top}" y2="${top + rows.length * rowH}"/>`;
    s += `<text class="sec" x="${sx(v)}" y="${H - 6}" text-anchor="middle">${v}</text>`;
  }
  rows.forEach((r, i) => {
    const y = top + i * rowH, w = Math.max(0, sx(r.gflops) - sx(0)), h = rowH - 12, rr = Math.min(4, w, h / 2);
    const speed = r.kernel === "ikj" ? "baseline" : `${(r.gflops / ikj).toFixed(r.gflops / ikj < 10 ? 1 : 0)}x`;
    const val = r.gflops < 100 ? r.gflops.toFixed(1) : r.gflops.toFixed(0);
    const d = w < 0.5 ? "" : `M${sx(0)},${y + 6} h${w - rr} a${rr},${rr} 0 0 1 ${rr},${rr} v${h - 2 * rr} a${rr},${rr} 0 0 1 -${rr},${rr} h-${w - rr} z`;
    s += `<g class="row" data-i="${i}">
      <rect class="hit" x="0" y="${y}" width="${W}" height="${rowH}"/>
      <text x="${left - 12}" y="${y + 21}" text-anchor="end">${esc(r.label)}</text>
      <path class="bar${r.reference ? " ref" : ""}" d="${d}"/>
      <text x="${sx(r.gflops) + 8}" y="${y + 21}" font-weight="600">${val}<tspan class="sec"> ${speed}</tspan></text></g>`;
  });
  svg.innerHTML = s;
  $("ladder").appendChild(svg);
  const tip = $("chart-tip");
  svg.addEventListener("pointermove", (e) => {
    const g = e.target.closest(".row");
    if (!g) return hideTip(tip);
    const r = rows[+g.dataset.i];
    showTip(tip, `<div class="t">${esc(r.label)}</div><div>${r.gflops.toFixed(1)} GFLOP/s</div>
      <div class="k">${(r.gflops / ikj).toFixed(1)}x the i-k-j loop${r.reference ? " · reference library" : ""}</div>`, e.clientX, e.clientY);
  });
  svg.addEventListener("pointerleave", () => hideTip(tip));
  $("ladder-table").innerHTML = `<tr><th>Step</th><th class="n">GFLOP/s</th><th class="n">vs i-k-j</th></tr>` +
    rows.map((r) => `<tr><td>${esc(r.label)}</td><td class="n">${r.gflops.toFixed(1)}</td><td class="n">${(r.gflops / ikj).toFixed(1)}x</td></tr>`).join("");
  $("ladder-receipts").innerHTML = "Source: " + receiptLinks(data.ladder.receipts);
}

// ---- dot-range chart: memory-bound share per model -------------------------
const MODEL_NAMES = {
  resnet18: "ResNet-18", resnet50: "ResNet-50", mobilenet_v3_small: "MobileNetV3-S",
  efficientnet_b0: "EfficientNet-B0", convnext_tiny: "ConvNeXt-T", vit_b_16: "ViT-B/16",
  bert_base: "BERT-base", distilbert: "DistilBERT", gpt2: "GPT-2", t5_small: "T5-small",
};
function renderMemBound(data) {
  const rows = data.memory_bound.rows;
  const W = 760, left = 140, right = 60, top = 8, rowH = 30;
  const H = top + rows.length * rowH + 28, plotW = W - left - right;
  const sx = (v) => left + (plotW * v) / 100;
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Memory-bound share of operator time per model");
  let s = "";
  for (let v = 0; v <= 100; v += 20) {
    s += `<line class="grid" x1="${sx(v)}" x2="${sx(v)}" y1="${top}" y2="${top + rows.length * rowH}"/>`;
    s += `<text class="sec" x="${sx(v)}" y="${H - 6}" text-anchor="middle">${v}%</text>`;
  }
  rows.forEach((r, i) => {
    const y = top + i * rowH + rowH / 2, name = MODEL_NAMES[r.model] || r.model;
    const [tx, anchor] = r.max < 85 ? [sx(r.max) + 10, "start"] : [sx(r.min) - 10, "end"];
    s += `<g class="row" data-i="${i}">
      <rect class="hit" x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}"/>
      <text x="${left - 12}" y="${y + 4.5}" text-anchor="end">${esc(name)}</text>
      <line class="range" x1="${sx(r.min)}" x2="${sx(r.max)}" y1="${y}" y2="${y}"/>
      <circle class="dot" cx="${sx(r.median)}" cy="${y}" r="5"/>
      <text x="${tx}" y="${y + 4.5}" text-anchor="${anchor}" font-weight="600">${r.median.toFixed(0)}%</text></g>`;
  });
  svg.innerHTML = s;
  $("membound").appendChild(svg);
  const tip = $("chart-tip");
  svg.addEventListener("pointermove", (e) => {
    const g = e.target.closest(".row");
    if (!g) return hideTip(tip);
    const r = rows[+g.dataset.i];
    showTip(tip, `<div class="t">${esc(MODEL_NAMES[r.model] || r.model)}</div>
      <div>median ${r.median.toFixed(1)}% memory-bound</div><div class="k">range ${r.min.toFixed(1)}-${r.max.toFixed(1)}% over 6 configurations</div>`, e.clientX, e.clientY);
  });
  svg.addEventListener("pointerleave", () => hideTip(tip));
  $("mem-table").innerHTML = `<tr><th>Model</th><th class="n">Min</th><th class="n">Median</th><th class="n">Max</th></tr>` +
    rows.map((r) => `<tr><td>${esc(MODEL_NAMES[r.model] || r.model)}</td><td class="n">${r.min.toFixed(1)}%</td><td class="n">${r.median.toFixed(1)}%</td><td class="n">${r.max.toFixed(1)}%</td></tr>`).join("");
  $("mem-receipt").innerHTML = "Source: " + receiptLinks([data.memory_bound.receipt]);
}

// ---- trace timeline -----------------------------------------------------------
// A trace is {ops: [[ts, dur, depth, nameIdx, cls, intensity?, gflops?, gbs?, roof?]],
// names, gaps: [[start, dur]], span_us, idle_pct, ridge?}. cls: 0 other, 1 compute, 2 memory.
const ROW_H = 18, GAP_ROW = 16, AXIS_H = 22, MAX_ROWS = 14;

class Timeline {
  constructor(root) {
    this.root = root;
    this.glCanvas = $("tl-gl");
    this.cv = $("tl-2d");
    this.ctx = this.cv.getContext("2d");
    this.tip = $("tl-tip");
    this.gl = this.initGL();
    this.trace = null;
    this.bindEvents();
    new ResizeObserver(() => this.resize()).observe(root);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
  }

  initGL() {
    const gl = this.glCanvas.getContext("webgl2", { antialias: false, premultipliedAlpha: false });
    if (!gl) return null;
    const vs = `#version 300 es
      layout(location=0) in vec2 corner;
      layout(location=1) in vec4 op;   // ts, dur, depth, cls
      uniform float t0, pxPerUs, rowH, top;
      uniform vec2 res;
      out float vCls;
      void main() {
        float x = (op.x - t0) * pxPerUs;
        float w = max(op.y * pxPerUs, 1.0);
        float y = top + op.z * rowH;
        vec2 p = vec2(x + corner.x * w, y + corner.y * (rowH - 2.0));
        gl_Position = vec4(p.x / res.x * 2.0 - 1.0, 1.0 - p.y / res.y * 2.0, 0.0, 1.0);
        vCls = op.w;
      }`;
    const fs = `#version 300 es
      precision mediump float;
      in float vCls;
      uniform vec3 colors[3];
      out vec4 color;
      void main() { color = vec4(colors[int(vCls + 0.5)], 1.0); }`;
    const sh = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    try {
      const prog = gl.createProgram();
      gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs));
      gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
      this.prog = prog;
      this.vao = gl.createVertexArray();
      gl.bindVertexArray(this.vao);
      const quad = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quad);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      this.instBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.instBuf);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(1, 1);
      this.u = Object.fromEntries(["t0", "pxPerUs", "rowH", "top", "res", "colors"].map(
        (n) => [n, gl.getUniformLocation(prog, n === "colors" ? "colors[0]" : n)]));
      return gl;
    } catch (err) {
      console.warn("WebGL2 unavailable, using canvas 2D:", err);
      return null;
    }
  }

  load(trace) {
    this.trace = trace;
    const ops = trace.ops;
    this.rows = Math.min(MAX_ROWS, 1 + Math.max(0, ...ops.map((o) => o[2])));
    this.byDepth = Array.from({ length: this.rows }, () => []);
    for (const o of ops) if (o[2] < this.rows) this.byDepth[o[2]].push(o);
    this.end = Math.max(...ops.map((o) => o[0] + o[1]));
    this.root.style.height = Math.max(160, AXIS_H + GAP_ROW + 6 + this.rows * ROW_H + 12) + "px";
    if (this.gl) {
      const gl = this.gl, inst = new Float32Array(ops.length * 4);
      let n = 0;
      for (const o of ops) {
        if (o[2] >= this.rows) continue;
        inst.set([o[0], o[1], o[2], o[4]], n * 4);
        n++;
      }
      this.count = n;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.instBuf);
      gl.bufferData(gl.ARRAY_BUFFER, inst.subarray(0, n * 4), gl.STATIC_DRAW);
    }
    this.reset();
    this.renderStats();
  }

  reset() { this.t0 = 0; this.t1 = this.end * 1.002; this.draw(); }

  renderStats() {
    const t = this.trace;
    let classified = 0, mem = 0;
    for (const o of t.ops) if (o[4]) { classified += o[1]; if (o[4] === 2) mem += o[1]; }
    const parts = [`<b>${esc(t.label)}</b>`, `${t.ops.length.toLocaleString()} operators over ${fmtUs(t.span_us)}`,
      `idle <b>${t.idle_pct.toFixed(1)}%</b> of the main thread`];
    if (classified) parts.push(`memory-bound <b>${(100 * mem / classified).toFixed(1)}%</b> of classified operator time`);
    if (t.ridge) parts.push(`ridge ${t.ridge.toFixed(1)} FLOP/byte`);
    $("trace-stats").innerHTML = parts.join(" · ");
  }

  resize() {
    const dpr = devicePixelRatio || 1, r = this.root.getBoundingClientRect();
    this.w = r.width; this.h = r.height; this.dpr = dpr;
    for (const c of [this.glCanvas, this.cv]) { c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr); }
    this.draw();
  }

  get pxPerUs() { return this.w / (this.t1 - this.t0); }
  xToT(x) { return this.t0 + x / this.pxPerUs; }
  tToX(t) { return (t - this.t0) * this.pxPerUs; }

  colors() {
    const hex = (v) => { const n = parseInt(v.replace("#", ""), 16); return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255]; };
    return { other: css("--neutral"), compute: css("--series-1"), memory: css("--series-2"),
      rgb: [hex(css("--neutral")), hex(css("--series-1")), hex(css("--series-2"))] };
  }

  draw() {
    if (!this.trace || !this.w) return;
    if (this.raf) return;
    this.raf = requestAnimationFrame(() => { this.raf = 0; this.paint(); });
  }

  paint() {
    const { ctx, dpr, w, h } = this, col = this.colors();
    const opsTop = AXIS_H + GAP_ROW + 6;
    // Operators: WebGL instanced rectangles, or canvas 2D as a fallback.
    if (this.gl) {
      const gl = this.gl;
      gl.viewport(0, 0, this.glCanvas.width, this.glCanvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(this.prog);
      gl.bindVertexArray(this.vao);
      gl.uniform1f(this.u.t0, this.t0);
      gl.uniform1f(this.u.pxPerUs, this.pxPerUs);
      gl.uniform1f(this.u.rowH, ROW_H);
      gl.uniform1f(this.u.top, opsTop);
      gl.uniform2f(this.u.res, w, h);
      gl.uniform3fv(this.u.colors, col.rgb.flat());
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const lo = this.t0, hi = this.t1, ppu = this.pxPerUs;
    if (!this.gl) {
      const fill = [col.other, col.compute, col.memory];
      for (const row of this.byDepth) for (const o of row) {
        if (o[0] > hi || o[0] + o[1] < lo) continue;
        ctx.fillStyle = fill[o[4]];
        ctx.fillRect(this.tToX(o[0]), opsTop + o[2] * ROW_H, Math.max(o[1] * ppu, 1), ROW_H - 2);
      }
    }
    // Axis.
    ctx.fillStyle = css("--text-secondary");
    ctx.strokeStyle = css("--grid");
    ctx.font = "11px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    const span = hi - lo, step = niceStep(span / Math.max(2, w / 110));
    for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) {
      const x = Math.round(this.tToX(t)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, AXIS_H - 4); ctx.lineTo(x, h); ctx.globalAlpha = 0.5; ctx.stroke(); ctx.globalAlpha = 1;
      ctx.fillText(fmtUs(t), x + 4, AXIS_H / 2);
    }
    // Idle gaps: hatched strip above the operators, faint band through them.
    const gapColor = css("--gap");
    for (const [gs, gd] of this.trace.gaps) {
      if (gs > hi || gs + gd < lo) continue;
      const x = this.tToX(gs), gw = Math.max(gd * ppu, 2);
      ctx.save();
      ctx.beginPath(); ctx.rect(x, AXIS_H + 2, gw, GAP_ROW); ctx.clip();
      ctx.strokeStyle = gapColor; ctx.lineWidth = 1;
      for (let k = -GAP_ROW; k < gw + GAP_ROW; k += 5) { ctx.beginPath(); ctx.moveTo(x + k, AXIS_H + 2 + GAP_ROW); ctx.lineTo(x + k + GAP_ROW, AXIS_H + 2); ctx.stroke(); }
      ctx.restore();
      ctx.strokeStyle = gapColor; ctx.strokeRect(x + 0.5, AXIS_H + 2.5, gw - 1, GAP_ROW - 1);
      ctx.fillStyle = gapColor; ctx.globalAlpha = 0.06; ctx.fillRect(x, opsTop, gw, this.rows * ROW_H); ctx.globalAlpha = 1;
    }
    ctx.fillStyle = css("--text-secondary");
    ctx.fillText("idle", 4, AXIS_H + 2 + GAP_ROW / 2);
    // Labels on operators wide enough to hold one.
    ctx.font = "11px system-ui, sans-serif";
    const names = this.trace.names;
    for (const row of this.byDepth) for (const o of row) {
      const wpx = o[1] * ppu;
      if (wpx < 48 || o[0] > hi || o[0] + o[1] < lo) continue;
      const x0 = Math.max(this.tToX(o[0]), 0), x1 = Math.min(this.tToX(o[0] + o[1]), w);
      if (x1 - x0 < 48) continue;
      const label = fitText(ctx, shortName(names[o[3]]), x1 - x0 - 8);
      if (!label) continue;
      ctx.fillStyle = o[4] === 0 ? css("--text-primary") : "#ffffff";
      ctx.fillText(label, x0 + 4, opsTop + o[2] * ROW_H + (ROW_H - 2) / 2);
    }
  }

  hit(x, y) {
    const opsTop = AXIS_H + GAP_ROW + 6, t = this.xToT(x), slack = 3 / this.pxPerUs;
    if (y >= AXIS_H && y < AXIS_H + 2 + GAP_ROW) {
      const g = this.trace.gaps.find(([s, d]) => t >= s - slack && t <= s + d + slack);
      return g ? { gap: g } : null;
    }
    const depth = Math.floor((y - opsTop) / ROW_H);
    if (depth < 0 || depth >= this.rows) return null;
    const row = this.byDepth[depth];
    let lo = 0, hi = row.length - 1, idx = -1;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (row[m][0] <= t + slack) { idx = m; lo = m + 1; } else hi = m - 1; }
    for (let i = idx; i >= 0 && i > idx - 8; i--) {
      const o = row[i];
      if (t >= o[0] - slack && t <= o[0] + o[1] + slack) return { op: o };
    }
    return null;
  }

  tipHtml(h) {
    if (h.gap) return `<div class="t">Idle gap</div><div>${fmtUs(h.gap[1])} with no operator running</div><div class="k">at ${fmtUs(h.gap[0])}</div>`;
    const o = h.op, name = this.trace.names[o[3]];
    let s = `<div class="t">${esc(name)}</div><div>${fmtUs(o[1])}<span class="k"> at ${fmtUs(o[0])}</span></div>`;
    if (o[4]) {
      s += `<div><b>${o[4] === 2 ? "Memory-bound" : "Compute-bound"}</b>: ${o[5].toFixed(1)} FLOP/byte` +
        (this.trace.ridge ? ` (ridge ${this.trace.ridge.toFixed(1)})` : "") + `</div>` +
        `<div class="k">${o[6].toFixed(1)} GFLOP/s · ${o[7].toFixed(1)} GB/s · ${(100 * o[8]).toFixed(0)}% of its roofline</div>` +
        (o[8] > 1 ? `<div class="k">Above 100%: its data fits in cache, which is faster than the main-memory bandwidth the roofline assumes.</div>` : "");
    }
    return s;
  }

  bindEvents() {
    const el = this.root;
    let drag = null;
    el.addEventListener("wheel", (e) => {
      if (!this.trace) return;
      e.preventDefault();
      const x = e.offsetX, t = this.xToT(x), k = Math.exp(e.deltaY * 0.0015);
      const span = Math.min(this.end * 1.002, Math.max(2, (this.t1 - this.t0) * k));
      this.t0 = Math.max(0, t - (x / this.w) * span);
      this.t1 = this.t0 + span;
      this.draw();
    }, { passive: false });
    el.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, t0: this.t0, t1: this.t1 }; el.setPointerCapture(e.pointerId); hideTip(this.tip); });
    el.addEventListener("pointerup", () => { drag = null; });
    el.addEventListener("pointermove", (e) => {
      if (!this.trace) return;
      if (drag) {
        const dt = (e.clientX - drag.x) / this.pxPerUs, span = drag.t1 - drag.t0;
        this.t0 = Math.min(Math.max(0, drag.t0 - dt), Math.max(0, this.end * 1.002 - span));
        this.t1 = this.t0 + span;
        return this.draw();
      }
      const r = el.getBoundingClientRect(), h = this.hit(e.clientX - r.left, e.clientY - r.top);
      if (h) showTip(this.tip, this.tipHtml(h), e.clientX, e.clientY); else hideTip(this.tip);
    });
    el.addEventListener("pointerleave", () => hideTip(this.tip));
    el.addEventListener("dblclick", () => this.reset());
  }
}

function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
  return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
}
function fitText(ctx, s, maxW) {
  if (ctx.measureText(s).width <= maxW) return s;
  let lo = 0, hi = s.length;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (ctx.measureText(s.slice(0, m) + "…").width <= maxW) lo = m; else hi = m - 1; }
  return lo > 2 ? s.slice(0, lo) + "…" : "";
}

// ---- parse a user's own PyTorch profiler trace (in the browser) -------------
function parseChromeTrace(json, label) {
  const events = (Array.isArray(json) ? json : json.traceEvents || []).filter(
    (e) => e.ph === "X" && (e.cat === "cpu_op" || e.cat === "user_annotation") && e.dur >= 0);
  if (!events.length) throw new Error("no CPU operator events found (expected a PyTorch profiler trace)");
  const busy = new Map();
  for (const e of events) busy.set(e.tid, (busy.get(e.tid) || 0) + e.dur);
  const tid = [...busy.entries()].sort((a, b) => b[1] - a[1])[0][0];
  const evs = events.filter((e) => e.tid === tid).sort((a, b) => a.ts - b.ts || b.dur - a.dur);
  const t0 = evs[0].ts, names = new Map(), ops = [], stack = [], outer = [];
  for (const e of evs) {
    while (stack.length && e.ts >= stack[stack.length - 1].ts + stack[stack.length - 1].dur - 1e-3) stack.pop();
    const depth = stack.length;
    if (!names.has(e.name)) names.set(e.name, names.size);
    ops.push([e.ts - t0, e.dur, depth, names.get(e.name), 0]);
    // Outermost real operators, looking through annotations such as ProfilerStep#N.
    if (e.cat === "cpu_op" && !stack.some((s) => s.cat === "cpu_op")) outer.push(e);
    stack.push(e);
  }
  const gaps = [];
  let end = outer[0].ts + outer[0].dur, idle = 0;
  for (const e of outer.slice(1)) {
    if (e.ts > end) { idle += e.ts - end; if (e.ts - end >= 50) gaps.push([end - t0, e.ts - end]); }
    end = Math.max(end, e.ts + e.dur);
  }
  const span = end - outer[0].ts;
  gaps.sort((a, b) => b[1] - a[1]);
  return { label, ops, names: [...names.keys()], gaps, span_us: span, idle_pct: span ? (100 * idle) / span : 0 };
}

// ---- wiring ---------------------------------------------------------------
async function main() {
  const data = await (await fetch("data/results.json")).json();
  renderTiles(data);
  renderLadder(data);
  renderMemBound(data);
  const m = data.machine;
  $("foot").innerHTML = `Measured on ${esc(m.cpu)}, ${esc(m.cpus)} vCPUs, gcc ${esc(m.compiler)}: a shared cloud machine, ` +
    `so expect about 15% run-to-run noise. Built from commit <code>${esc(data.commit)}</code> by ` +
    `<code>scripts/build_site.py</code>, which reads every number from the CSVs in <code>benchmarks/</code>.`;

  const tl = new Timeline($("timeline"));
  const tabs = $("trace-tabs"), cache = new Map();
  const select = async (i) => {
    [...tabs.children].forEach((b, j) => b.setAttribute("aria-selected", String(j === i)));
    const t = data.traces[i];
    if (!cache.has(t.file)) cache.set(t.file, await (await fetch(t.file)).json());
    tl.load(cache.get(t.file));
  };
  data.traces.forEach((t, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.role = "tab"; b.textContent = t.label;
    b.addEventListener("click", () => select(i));
    tabs.appendChild(b);
  });
  if (data.traces.length) select(0);

  $("trace-file").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (!f) return;
    try {
      const trace = parseChromeTrace(JSON.parse(await f.text()), f.name);
      [...tabs.children].forEach((b) => b.setAttribute("aria-selected", "false"));
      tl.load(trace);
    } catch (err) {
      $("trace-stats").textContent = `Could not read ${f.name}: ${err.message}`;
    }
  });
}
main().catch((err) => { console.error(err); document.body.insertAdjacentHTML("afterbegin", `<p class="wrap">Failed to load results: ${esc(err.message)}</p>`); });
