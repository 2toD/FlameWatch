"use strict";
/* FlameWatch WebUI — no build step, no external dependencies. */

const $ = (sel) => document.querySelector(sel);
const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "style") node.style.cssText = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c != null) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
};
const fmt = (v, d = 3) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d).replace("-", "−"));
const signed = (v, d = 3) => (v >= 0 ? "+" : "−") + fmt(Math.abs(v), d);
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

const BRANCH_COLORS = { vitl: "#335b80", siglip: "#8a6a2e", detector: "#b4471f" };
const FIRE = "#c93a1c", SAFE = "#23614c", NEUTRAL = "#a39e94";
const BRANCH_NAMES = { vitl: "DINOv3", siglip: "SigLIP", detector: "YOLO" };

const state = {
  status: null,
  report: null,          // current report
  history: [],           // [{id, filename, label, thumb, report}]
  image: null,           // HTMLImageElement of current display image
  layers: {},            // key -> {meta, data: Uint8Array, canvasCache: {}}
  layerKey: "fusion",
  mode: "overlay",
  focus: null,           // highlighted spot index
  controller: null,      // owns the current analysis or history selection
  previewURL: null,      // owned blob URL, never an example URL
  examples: [],
  examplesLoad: null,    // shared request for the example list
  exFilter: "all",
};

/* ---------- colour maps ---------- */
function turbo(x) {
  const r = 0.13572138 + x * (4.6153926 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
  const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
  const b = 0.1066733 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
  return [clamp(r, 0, 1) * 255, clamp(g, 0, 1) * 255, clamp(b, 0, 1) * 255];
}
function fire(x) { // black-red-orange-yellow-white
  const stops = [[0, [20, 0, 40]], [0.3, [190, 20, 20]], [0.55, [255, 110, 0]], [0.8, [255, 215, 40]], [1, [255, 255, 230]]];
  for (let i = 1; i < stops.length; i++) {
    if (x <= stops[i][0]) {
      const [p0, c0] = stops[i - 1], [p1, c1] = stops[i], t = (x - p0) / (p1 - p0);
      return c0.map((c, j) => c + (c1[j] - c) * t);
    }
  }
  return stops[stops.length - 1][1];
}
const gray = (x) => [x * 255, x * 255, x * 255];
const CMAPS = { fire, turbo, gray };
const LUTS = {};
function lut(name) {
  if (!LUTS[name]) {
    const t = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) t.set(CMAPS[name](i / 255).map(Math.round), i * 3);
    LUTS[name] = t;
  }
  return LUTS[name];
}
const colorOf = (p, name = "fire") => { const c = CMAPS[name](clamp(p, 0, 1)); return `rgb(${c.map(Math.round).join(",")})`; };
const CELL_RAMP = [[0, [236, 232, 225]], [0.5, [238, 200, 184]], [0.8, [222, 120, 90]], [1, [201, 58, 28]]];
function cellColor(p) {
  for (let i = 1; i < CELL_RAMP.length; i++) {
    if (p <= CELL_RAMP[i][0]) {
      const [p0, c0] = CELL_RAMP[i - 1], [p1, c1] = CELL_RAMP[i], t = (p - p0) / (p1 - p0);
      return c0.map((c, j) => Math.round(c + (c1[j] - c) * t));
    }
  }
  return CELL_RAMP[CELL_RAMP.length - 1][1];
}
const cellStyle = (p) => `background:rgb(${cellColor(clamp(p, 0, 1))});color:${p > 0.92 ? "#fff" : "#1a1916"}`;

/* ---------- API ---------- */
async function checkedFetch(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) { /* not JSON */ }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res;
}

async function api(path, opts) {
  return (await checkedFetch(path, opts)).json();
}

function toast(msg, ms = 5000) {
  const t = $("#toast");
  t.textContent = msg; t.hidden = false;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => (t.hidden = true), ms);
}

/* ---------- status ---------- */
function deviceLabel(device = "") {
  const m = /^(\w+)\s*\((.*)\)$/.exec(device);
  if (!m) return device;
  return m[1] === "cpu" ? `CPU · ${m[2].replace(/\s*threads?$/, " 线程")}` : m[2];
}

async function pollStatus() {
  const pill = $("#status-pill");
  try {
    const s = await api("/api/status");
    state.status = s;
    if (s.state === "ready") {
      pill.className = "status status-ok"; pill.textContent = `就绪 · ${deviceLabel(s.device)}`;
      pill.title = `加载耗时 ${fmt(s.load_seconds, 1)} 秒，判火阈值 ${fmt(s.threshold, 4)}`;
    } else if (s.state === "error") {
      pill.className = "status status-err"; pill.textContent = "模型加载失败"; pill.title = s.error || "";
      toast(`模型加载失败：${s.error}`, 15000);
    } else {
      pill.className = "status status-wait"; pill.textContent = s.message || "模型加载中"; pill.title = "";
    }
    $("#open-examples").hidden = !s.examples;
    if (s.examples && !state.examples.length) loadExamples().then(renderExampleStrip, () => {});
    if (s.state !== "ready" && s.state !== "error") setTimeout(pollStatus, 1500);
  } catch (e) {
    pill.className = "status status-err"; pill.textContent = "服务不可达"; pill.title = "";
    setTimeout(pollStatus, 4000);
  }
}

/* ---------- analysis ---------- */
async function readAnalysis(path, body, signal) {
  const res = await checkedFetch(`${path}?stream=true`, { method: "POST", body, signal });
  if (!res.body) throw new Error("未收到分析数据流");
  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  const parts = []; // A final report can span many chunks; join it only once.
  let previewSeen = false;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (signal.aborted) throw signal.reason;
      const chunk = decoder.decode(value, { stream: !done });
      let start = 0, end;
      while ((end = chunk.indexOf("\n", start)) !== -1) {
        const tail = chunk.slice(start, end);
        let line = tail;
        if (parts.length) {
          parts.push(tail);
          line = parts.join("");
          parts.length = 0;
        }
        const event = JSON.parse(line);
        if (event.type === "error") throw new Error(event.detail || "推理中断");
        if (event.type === "preview" && !previewSeen) {
          showPreview(event);
          previewSeen = true;
        } else if (event.type === "result" && previewSeen && event.report) {
          return event.report;
        } else {
          throw new Error("分析事件格式或顺序不符");
        }
        start = end + 1;
      }
      if (done) throw new Error("数据流提前结束，未收到完整报告");
      if (start < chunk.length) parts.push(chunk.slice(start));
    }
  } finally {
    reader.cancel().catch(() => {}); // May already be aborted or errored.
    reader.releaseLock();
  }
}

function showPreview({ width, height, detections }) {
  if (!(Number.isInteger(width) && width > 0 && Number.isInteger(height) && height > 0 && Array.isArray(detections))) {
    throw new Error("候选框预览格式不符");
  }
  const svg = $("#preview-stage");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const image = $("#preview-source");
  image.setAttribute("width", width); image.setAttribute("height", height);
  $("#preview-boxes").replaceChildren(...detections.map(({ box }) => {
    if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) throw new Error("候选框坐标无效");
    const [x0, y0, x1, y1] = box;
    const rect = document.createElementNS(svg.namespaceURI, "rect");
    rect.setAttribute("x", x0); rect.setAttribute("y", y0);
    rect.setAttribute("width", x1 - x0); rect.setAttribute("height", y1 - y0);
    return rect;
  }));
  const msg = `${detections.length ? `检测到 ${detections.length} 个候选框` : "暂未检测到候选框"}，全图分析仍在进行。`;
  $("#preview-message").textContent = msg;
  $("#preview-state").hidden = false;
  $("#analysis-status").textContent = `初步预览，非最终判定。${msg}`;
}

function finishView() {
  state.controller = null;
  $("#loading-state").hidden = true;
  $("#preview-state").hidden = true;
  $("#preview-source").removeAttribute("href");
  $("#preview-boxes").replaceChildren();
  if (state.previewURL) URL.revokeObjectURL(state.previewURL);
  state.previewURL = null;
  $("#empty-state").hidden = !$("#result").hidden;
}

function cancelView() {
  if (!state.controller) return;
  state.controller.abort();
  finishView();
  $("#analysis-status").textContent = "已取消。";
}

async function openView(title, load, remember = false) {
  cancelView();
  const controller = new AbortController();
  state.controller = controller;
  const { signal } = controller;
  $("#empty-state").hidden = $("#result").hidden = true;
  $("#loading-state").hidden = false;
  $("#history .active")?.classList.remove("active");
  $("#analysis-status").textContent = $("#loading-title").textContent = title;
  try {
    const report = await load(signal);
    if (signal.aborted) return;
    const image = new Image();
    image.src = report.image;
    await image.decode();
    if (signal.aborted) return;
    show(report, image);
    if (remember) addHistory(report);
    renderHistory();
    $("#result").hidden = false;
    $("#analysis-status").textContent = `完整报告：${report.filename}，判定为${report.decision.fire ? "有火" : "安全"}。`;
  } catch (e) {
    if (!signal.aborted) {
      const msg = `无法完成分析或打开报告：${e.message}`;
      toast(msg);
      $("#analysis-status").textContent = msg;
    }
  } finally {
    if (!signal.aborted) finishView();
  }
}

function analyze(path, label, source, body) {
  if (state.status && state.status.state !== "ready") return toast("模型尚未就绪，请稍候");
  return openView(`正在分析 ${label}…`, (signal) => {
    const url = typeof source === "string" ? source : (state.previewURL = URL.createObjectURL(source));
    $("#preview-source").setAttribute("href", url);
    return readAnalysis(path, body, signal);
  }, true);
}

function analyzeFile(file) {
  if (!file) return;
  if (!/^image\//.test(file.type) && !/\.(jpe?g|png|webp|bmp)$/i.test(file.name)) return toast("请选择图片文件");
  const max = (state.status?.max_upload_mb || 40) * 1024 * 1024;
  if (file.size > max) return toast(`文件过大（上限 ${state.status?.max_upload_mb} MB）`);
  const form = new FormData();
  form.append("file", file, file.name || "pasted.png");
  return analyze("/api/analyze", file.name || "粘贴的图片", file, form);
}
function analyzeExample(name) {
  const path = `/api/examples/${encodeURIComponent(name)}`;
  return analyze(`${path}/analyze`, name, path);
}

/* ---------- history ---------- */
function addHistory(report) {
  const thumb = document.createElement("canvas");
  const img = state.image;
  thumb.width = 112; thumb.height = Math.max(1, Math.round(112 * img.height / img.width));
  thumb.getContext("2d").drawImage(img, 0, 0, thumb.width, thumb.height);
  const entry = { id: report.id, filename: report.filename, label: report.decision.label, thumb: thumb.toDataURL("image/jpeg", 0.7), report };
  state.history.unshift(entry);
  state.history = state.history.slice(0, 30);
}
function renderHistory() {
  const ul = $("#history");
  if (!state.history.length) return ul.replaceChildren(el("li", { class: "history-empty" }, "还没有分析记录"));
  ul.replaceChildren(...state.history.map((h) => el("li", {},
    el("button", { type: "button", class: `history-item${state.report?.id === h.id ? " active" : ""}`,
      onclick: () => openView(`正在打开 ${h.filename}`, () => h.report) },
      el("img", { src: h.thumb, alt: "" }),
      el("span", { class: "history-name", title: h.filename }, h.filename),
      el("span", { class: `label ${h.label ? "is-fire" : "is-safe"}` }, h.label ? "有火" : "安全")))));
}

/* ---------- show report ---------- */
function decodeLayer(b64) {
  const bin = atob(b64), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function show(report, image) {
  state.report = report;
  state.focus = null;
  state.layers = {};
  const H = report.heatmaps;
  if (H) for (const L of H.layers) state.layers[L.key] = { meta: L, data: decodeLayer(L.data), cache: {} };
  if (!state.layers[state.layerKey]) state.layerKey = Object.keys(state.layers)[0];
  state.image = image;
  renderVerdict(); renderScale(); buildLayerSelect(); renderStage(); renderLayerThumbs();
  renderWaterfall(); renderFeatures(); renderSpots(); renderViews(); renderTiming();
}

function renderVerdict() {
  const r = state.report, d = r.decision, v = $("#verdict");
  v.className = `verdict ${d.fire ? "is-fire" : "is-safe"}`;
  v.replaceChildren(
    el("p", { class: "eyebrow" }, "整图判定"),
    el("p", { class: "verdict-word" }, d.fire ? "有火" : "安全"),
    el("p", { class: "verdict-line" }, `融合分数 ${fmt(d.score)}，比阈值${d.margin >= 0 ? "高" : "低"} ${fmt(Math.abs(d.margin))}`),
    el("p", { class: "verdict-file" }, `${r.filename || "未命名图片"} · ${r.width} × ${r.height}`));
  const fact = (k, val, title = "") => el("div", { class: "fact", title }, el("dt", {}, k), el("dd", {}, val));
  const facts = [
    fact("融合分数", fmt(d.score, 4), "偏置加九路特征贡献"),
    fact("判火阈值", fmt(d.threshold, 4)),
    fact("距阈值", signed(d.margin, 4), "融合分数减阈值，非负即判为有火"),
    fact("判定置信度", `${fmt(d.confidence * 100, 1)}%`, "sigmoid(融合分数 − 阈值)，仅作参考"),
    fact("候选框", String(r.detections.length)),
    fact("耗时", `${fmt(r.timings_ms.total / 1000, 2)} s`, deviceLabel(r.device)),
  ];
  if (r.reference_label != null) {
    const same = r.reference_label === d.label;
    facts.push(fact("示例参考", `${r.reference_label ? "有火" : "安全"} · ${same ? "一致" : "不一致"}`, "冻结模型在参考 GPU 上的输出"));
  }
  $("#verdict-stats").replaceChildren(...facts);
}

function renderScale() {
  // Margin axis: score − threshold, clamped to ±10 for display; the label keeps the exact value.
  const d = state.report.decision, svg = $("#score-scale");
  const W = 440, L = 16, R = 16, y = 30, span = 10, side = d.fire ? "is-fire" : "is-safe";
  const X = (v) => L + (clamp(v, -span, span) + span) / (2 * span) * (W - L - R);
  const mx = X(d.margin), anchor = mx < L + 30 ? "start" : mx > W - R - 30 ? "end" : "middle";
  let s = `<line class="scale-safe" x1="${X(-span)}" x2="${X(0)}" y1="${y}" y2="${y}"/>` +
    `<line class="scale-fire" x1="${X(0)}" x2="${X(span)}" y1="${y}" y2="${y}"/>`;
  for (let t = -span; t <= span; t++) {
    const h = t === 0 ? 7 : t % 5 === 0 ? 4 : 2;
    s += `<line class="${t === 0 ? "scale-zero" : "scale-tick"}" x1="${X(t)}" x2="${X(t)}" y1="${y - h}" y2="${y + h}"/>`;
  }
  s += `<path class="${side}" d="M${mx - 5},${y - 14} L${mx + 5},${y - 14} L${mx},${y - 7} Z"/>`;
  s += `<text class="scale-value ${side}" x="${mx}" y="${y - 19}" text-anchor="${anchor}">${signed(d.margin, 2)}</text>`;
  s += `<text x="${X(-span)}" y="${y + 24}">安全</text>`;
  s += `<text x="${X(0)}" y="${y + 24}" text-anchor="middle">阈值</text>`;
  s += `<text x="${X(span)}" y="${y + 24}" text-anchor="end">有火</text>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${y + 30}`);
  svg.setAttribute("aria-label", `融合分数比阈值${d.margin >= 0 ? "高" : "低"} ${fmt(Math.abs(d.margin), 2)}`);
  svg.innerHTML = s;
}

/* ---------- main stage ---------- */
function buildLayerSelect() {
  const sel = $("#layer-select");
  sel.replaceChildren(...Object.values(state.layers).map((L) => el("option", { value: L.meta.key }, L.meta.name)));
  sel.value = state.layerKey;
  $("#layer-desc").textContent = state.layers[state.layerKey]?.meta.description || "";
}

function heatCanvas(key, cmap, floor) {
  const L = state.layers[key];
  const id = `${cmap}|${floor}`;
  if (L.cache[id]) return L.cache[id];
  const { width: w, height: h } = state.report.heatmaps;
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const ctx = c.getContext("2d"), img = ctx.createImageData(w, h), table = lut(cmap);
  for (let i = 0; i < w * h; i++) {
    const v = L.data[i], p = v / 255;
    img.data[i * 4] = table[v * 3]; img.data[i * 4 + 1] = table[v * 3 + 1]; img.data[i * 4 + 2] = table[v * 3 + 2];
    img.data[i * 4 + 3] = p < floor ? 0 : Math.round(255 * (0.35 + 0.65 * (p - floor) / Math.max(1e-6, 1 - floor)));
  }
  ctx.putImageData(img, 0, 0);
  L.cache = { [id]: c };
  return c;
}

function opts() {
  return {
    heat: $("#show-heat").checked, circles: $("#show-circles").checked, boxes: $("#show-boxes").checked,
    views: $("#views-select").value, opacity: +$("#opacity").value, floor: +$("#floor").value,
    cmap: $("#cmap-select").value, detTh: +$("#det-th").value,
  };
}

function detectionSpots(th) {
  // Detections arrive sorted by score; a weaker box centred inside a kept circle marks the same flame.
  const kept = [];
  for (const s of rawDetectionSpots(th)) if (!kept.some((k) => Math.hypot(k.x - s.x, k.y - s.y) < k.r)) kept.push(s);
  return kept;
}
function rawDetectionSpots(th) {
  return state.report.detections.filter((d) => d.score >= th).map((d) => {
    const [x0, y0, x1, y1] = d.box;
    return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, r: Math.max(0.6 * Math.max(x1 - x0, y1 - y0), 0.028 * Math.max(state.report.width, state.report.height)),
             source: "detector", confidence: d.score, det: d };
  });
}

function allSpots(th) {
  const det = detectionSpots(th);
  // A heat hotspot whose centre lies inside a detection circle repeats that detection: keep the detection only.
  const heat = (state.report.hotspots || []).filter((h) => !det.some((d) => Math.hypot(d.x - h.x, d.y - h.y) < Math.max(d.r, h.r)));
  return [...det, ...heat];
}

function draw(canvas, o, { heat = o.heat, annotations = true, darken = 0 } = {}) {
  const img = state.image, r = state.report;
  canvas.width = img.width; canvas.height = img.height;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0);
  if (darken) { ctx.fillStyle = `rgba(0,0,0,${darken})`; ctx.fillRect(0, 0, img.width, img.height); }
  const k = img.width / r.width, lw = Math.max(2, img.width / 450);
  if (heat && state.layers[state.layerKey]) {
    ctx.save(); ctx.globalAlpha = o.opacity; ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(heatCanvas(state.layerKey, o.cmap, o.floor), 0, 0, img.width, img.height);
    ctx.restore();
  }
  if (!annotations) return;
  if (o.views !== "none" && r.views) {
    const items = r.views[o.views];
    ctx.save(); ctx.font = `${Math.round(lw * 6)}px sans-serif`;
    items.forEach((v, i) => {
      const [x0, y0, x1, y1] = v.box.map((t) => t * k), p = sigmoid(v.lora);
      ctx.strokeStyle = colorOf(0.3 + 0.7 * p); ctx.lineWidth = lw; ctx.setLineDash([lw * 4, lw * 3]);
      const inset = (i % 4) * lw;  // keep overlapping borders distinguishable
      ctx.strokeRect(x0 + inset, y0 + inset, x1 - x0 - 2 * inset, y1 - y0 - 2 * inset);
      ctx.setLineDash([]); ctx.fillStyle = "rgba(0,0,0,.6)";
      const label = `${(p * 100).toFixed(0)}%`, tw = ctx.measureText(label).width;
      ctx.fillRect(x0 + inset + 2, y0 + inset + 2, tw + 8, lw * 8); ctx.fillStyle = "#fff";
      ctx.fillText(label, x0 + inset + 6, y0 + inset + lw * 6.5);
    });
    ctx.restore();
  }
  if (o.boxes) {
    ctx.save(); ctx.font = `${Math.round(lw * 6)}px sans-serif`;
    for (const d of r.detections) {
      const [x0, y0, x1, y1] = d.box.map((t) => t * k), on = d.score >= o.detTh;
      ctx.strokeStyle = on ? "#ff4d2e" : "rgba(200,200,200,.6)"; ctx.lineWidth = lw * (on ? 1 : 0.6);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      const label = `${d.score.toFixed(2)}`;
      ctx.fillStyle = on ? "#ff4d2e" : "rgba(60,60,60,.85)";
      ctx.fillRect(x0, Math.max(0, y0 - lw * 8), ctx.measureText(label).width + 8, lw * 8);
      ctx.fillStyle = "#fff"; ctx.fillText(label, x0 + 4, Math.max(lw * 6, y0 - lw * 2));
    }
    ctx.restore();
  }
  if (o.circles) {
    const spots = allSpots(o.detTh), weak = !r.decision.fire;
    spots.forEach((s, i) => {
      const x = s.x * k, y = s.y * k, rad = s.r * k, focused = state.focus === i;
      const color = s.source === "detector" ? "#ff4d2e" : "#ffc23d";
      ctx.save();
      ctx.globalAlpha = weak ? 0.55 : 1;
      ctx.lineWidth = lw * (focused ? 2.6 : 1.6) + 2; ctx.strokeStyle = "rgba(0,0,0,.65)";
      ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.stroke();
      ctx.lineWidth = lw * (focused ? 2.6 : 1.6); ctx.strokeStyle = color;
      if (s.source !== "detector") ctx.setLineDash([lw * 3, lw * 2]);
      ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, lw * 1.4, 0, Math.PI * 2); ctx.fill();
      const tag = String(i + 1), fs = Math.round(lw * 6.5);
      ctx.font = `bold ${fs}px sans-serif`;
      const tx = x + rad * 0.72, ty = y - rad * 0.72;
      ctx.beginPath(); ctx.arc(tx, ty, fs * 0.8, 0, Math.PI * 2); ctx.fillStyle = color; ctx.fill();
      ctx.fillStyle = "#111"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(tag, tx, ty + 1);
      ctx.restore();
    });
  }
}

function renderStage() {
  if (!state.report) return;
  const o = opts();
  $("#floor-val").textContent = o.floor.toFixed(2);
  $("#det-th-val").textContent = o.detTh.toFixed(2);
  $("#layer-desc").textContent = state.layers[state.layerKey]?.meta.description || "";
  const a = $("#canvas-a"), b = $("#canvas-b");
  const name = state.layers[state.layerKey]?.meta.name || "";
  $("#pane-b").hidden = state.mode !== "compare";
  if (state.mode === "overlay") { draw(a, o); $("#label-a").textContent = ""; }
  else if (state.mode === "original") { draw(a, o, { heat: false, annotations: false }); $("#label-a").textContent = "原图"; }
  else {
    draw(a, o, { heat: false }); $("#label-a").textContent = "原图 + 标注";
    draw(b, { ...o, opacity: 1, floor: 0 }, { heat: true, annotations: false, darken: 0.35 }); $("#label-b").textContent = name;
  }
  renderColorbar(o.cmap);
}

function renderColorbar(cmap) {
  const c = $("#colorbar"), ctx = c.getContext("2d");
  for (let x = 0; x < c.width; x++) { ctx.fillStyle = colorOf(x / (c.width - 1), cmap); ctx.fillRect(x, 0, 1, c.height); }
}

function layerValueAt(evt, canvas) {
  const rect = canvas.getBoundingClientRect(), L = state.layers[state.layerKey];
  if (!L) return null;
  const { width: w, height: h } = state.report.heatmaps;
  const fx = (evt.clientX - rect.left) / rect.width, fy = (evt.clientY - rect.top) / rect.height;
  if (fx < 0 || fy < 0 || fx >= 1 || fy >= 1) return null;
  const x = Math.floor(fx * w), y = Math.floor(fy * h);
  return { p: L.data[y * w + x] / 255, px: Math.round(fx * state.report.width), py: Math.round(fy * state.report.height) };
}

function attachHover(canvas) {
  const tip = $("#tooltip"), stage = $("#stage");
  canvas.addEventListener("mousemove", (e) => {
    const v = state.report && layerValueAt(e, canvas);
    if (!v) { tip.hidden = true; return; }
    const sr = stage.getBoundingClientRect();
    tip.hidden = false;
    tip.textContent = `(${v.px}, ${v.py})  ${state.layers[state.layerKey].meta.name}: ${(v.p * 100).toFixed(1)}%`;
    tip.style.left = `${e.clientX - sr.left + 14}px`; tip.style.top = `${e.clientY - sr.top + 14}px`;
  });
  canvas.addEventListener("mouseleave", () => (tip.hidden = true));
}

/* ---------- layer thumbnails ---------- */
function renderLayerThumbs() {
  const box = $("#layer-thumbs"), img = state.image;
  box.replaceChildren();
  for (const L of Object.values(state.layers)) {
    const c = document.createElement("canvas");
    c.width = 240; c.height = Math.round(240 * img.height / img.width);
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0, c.width, c.height);
    ctx.fillStyle = "rgba(0,0,0,.45)"; ctx.fillRect(0, 0, c.width, c.height);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(heatCanvas(L.meta.key, "fire", 0.05), 0, 0, c.width, c.height);
    const active = L.meta.key === state.layerKey;
    const card = el("button", { type: "button", class: `layer-thumb${active ? " active" : ""}`, title: L.meta.description, "aria-pressed": String(active),
      onclick: () => {
        state.layerKey = L.meta.key; $("#layer-select").value = L.meta.key; renderStage(); renderLayerThumbs();
        $("#layer-thumbs .active")?.focus();
      } },
      c, el("span", { class: "lt-name" }, el("span", {}, L.meta.name), el("span", { class: "num muted" }, `最高 ${(L.meta.max * 100).toFixed(0)}%`)));
    box.append(card);
  }
}

/* ---------- waterfall ---------- */
function renderWaterfall() {
  const r = state.report, d = r.decision, svg = $("#waterfall");
  const rows = [{ name: "偏置", from: 0, to: r.fusion.bias, color: NEUTRAL }];
  let acc = r.fusion.bias;
  for (const f of r.features) { rows.push({ name: f.name, from: acc, to: acc + f.contribution, color: BRANCH_COLORS[f.branch] }); acc += f.contribution; }
  rows.push({ name: "融合分数", from: 0, to: d.score, color: d.fire ? FIRE : SAFE, total: true });
  const vals = rows.flatMap((x) => [x.from, x.to]).concat([d.threshold, 0]);
  const lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * 0.06 || 1;
  const W = 600, left = 132, right = 60, rowH = 24, top = 24, yb = top + rows.length * rowH, H = yb + 20;
  const X = (v) => left + (v - (lo - pad)) / (hi - lo + 2 * pad) * (W - left - right);
  const tx = X(d.threshold), zx = X(0);
  let s = `<line class="wf-zero" x1="${zx}" x2="${zx}" y1="${top}" y2="${yb}"/>`;
  rows.forEach((row, i) => {
    const y = top + i * rowH, x0 = X(Math.min(row.from, row.to)), x1 = X(Math.max(row.from, row.to));
    const delta = row.total ? row.to : row.to - row.from;
    s += `<text x="${left - 12}" y="${y + 16}" text-anchor="end"${row.total ? ' class="wf-total"' : ""}>${row.name}</text>`;
    s += `<rect x="${x0}" y="${y + 6}" width="${Math.max(1.5, x1 - x0)}" height="${rowH - 12}" fill="${row.color}"/>`;
    s += `<text class="${row.total ? "wf-total" : "wf-delta"}" x="${x1 + 6}" y="${y + 16}">${row.total ? fmt(delta) : signed(delta)}</text>`;
    if (i < rows.length - 2) s += `<line class="wf-link" x1="${X(row.to)}" x2="${X(row.to)}" y1="${y + rowH - 6}" y2="${y + rowH + 6}"/>`;
  });
  s += `<line class="wf-thr" x1="${tx}" x2="${tx}" y1="${top - 8}" y2="${yb + 2}"/>`;
  s += `<text class="wf-thr-label" x="${tx}" y="${top - 12}" text-anchor="middle">阈值 ${fmt(d.threshold)}</text>`;
  s += `<text class="wf-delta" x="${zx}" y="${yb + 15}" text-anchor="middle">0</text>`;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = s;
}

/* ---------- features ---------- */
function renderFeatures() {
  const r = state.report, t = $("#feature-table");
  const maxAbs = Math.max(...r.features.map((f) => Math.abs(f.contribution)), 1e-6);
  const head = el("tr", {}, ...["特征", "原始值", "权重", "贡献", ""].map((h) => el("th", {}, h)));
  const rows = r.features.map((f) => {
    const frac = Math.abs(f.contribution) / maxAbs * 50;
    const bar = el("div", { class: "dbar" }, el("div", { class: "mid" }),
      el("div", { class: "fill", style: `background:${BRANCH_COLORS[f.branch]};${f.contribution >= 0 ? `left:50%;width:${frac}%` : `right:50%;width:${frac}%`}` }));
    return el("tr", { title: f.description },
      el("td", {}, el("span", { class: "branch-dot", style: `background:${BRANCH_COLORS[f.branch]}` }), f.name),
      el("td", { class: "mono" }, fmt(f.value)), el("td", { class: "mono" }, fmt(f.coef, 4)),
      el("td", { class: "mono" }, (f.contribution >= 0 ? "+" : "") + fmt(f.contribution)), el("td", { class: "bar-cell" }, bar));
  });
  const legend = el("tr", {}, el("td", { colspan: 5, class: "small muted", style: "text-align:left" },
    ...Object.entries(BRANCH_NAMES).map(([k, n]) => el("span", { style: "margin-right:12px" }, el("span", { class: "branch-dot", style: `background:${BRANCH_COLORS[k]}` }), n))));
  const total = el("tr", { class: "total" }, el("td", {}, "偏置 + 贡献 = 融合分数"), el("td", {}), el("td", { class: "mono" }, fmt(r.fusion.bias, 4)),
    el("td", { class: "mono" }, fmt(r.decision.score, 4)), el("td", { class: "small muted" }, `阈值 ${fmt(r.decision.threshold, 4)}`));
  t.replaceChildren(head, ...rows, total, legend);
}

/* ---------- spots ---------- */
function cropCanvas(s) {
  const img = state.image, k = img.width / state.report.width;
  const c = document.createElement("canvas"); c.width = 168; c.height = 168;
  const half = Math.max(s.r * 1.4, 24) * k;
  c.getContext("2d").drawImage(img, s.x * k - half, s.y * k - half, half * 2, half * 2, 0, 0, 168, 168);
  return c;
}

function renderSpots() {
  const r = state.report, th = opts().detTh, box = $("#spots");
  const spots = allSpots(th);
  $("#spots-sub").textContent = `${spots.length} 个火点（检测阈值 ${th.toFixed(2)}）· 共 ${r.detections.length} 个检测框` +
    (r.decision.fire || !spots.length ? "" : " · 整图判定为安全，以下仅为弱响应");
  box.replaceChildren();
  if (!spots.length) box.append(el("p", { class: "empty-note" }, "未标注火点：热力图未越过判火阈值，且没有高于阈值的检测框。"));
  spots.forEach((s, i) => {
    const isDet = s.source === "detector";
    const rows = isDet
      ? [`检测置信度 ${fmt(s.det.conf)}`, `DINOv2 复核 ${fmt(s.det.recheck)}`, `综合 √c×q ${fmt(s.det.score)}`]
      : [`融合 logit ${fmt(s.logit)}`, `距阈值 ${signed(s.margin)}`, `局部置信度 ${fmt(s.confidence * 100, 1)}%`];
    box.append(el("button", { type: "button", class: `spot${state.focus === i ? " active" : ""}`, "aria-pressed": String(state.focus === i),
      onclick: () => { state.focus = state.focus === i ? null : i; renderStage(); renderSpots(); $("#spots").children[i]?.focus(); } },
      cropCanvas(s),
      el("span", {},
        el("span", { class: "s-title" }, el("span", { class: "num" }, `#${i + 1}`),
          el("span", { class: `tag ${isDet ? "tag-fire" : "tag-amber"}` }, isDet ? "检测火点" : "热力火点")),
        ...rows.map((t) => el("span", { class: "s-row" }, t)),
        el("span", { class: "s-row" }, `位置 (${Math.round(s.x)}, ${Math.round(s.y)}) · 半径约 ${Math.round(s.r)}`))));
  });
}

/* ---------- views ---------- */
function matrix(items, key, title) {
  const xs = [...new Set(items.map((v) => v.box[0]))].sort((a, b) => a - b);
  const grid = el("div", { class: "vgrid", style: `grid-template-columns:repeat(${xs.length},1fr)` });
  for (const v of items) {
    const p = sigmoid(v[key]);
    grid.append(el("div", { class: "vcell", style: cellStyle(p), title: `logit ${v[key].toFixed(3)}` }, `${(p * 100).toFixed(0)}%`));
  }
  return el("div", { class: "vgroup" }, el("h4", {}, title), grid);
}
function renderViews() {
  const v = state.report.views, box = $("#views-panel");
  if (!v) return box.replaceChildren(el("div", { class: "muted" }, "无视角数据"));
  const cell = (name, logit) => el("div", { class: "vcell", style: cellStyle(sigmoid(logit)), title: `logit ${logit.toFixed(3)}` },
    `${name} ${(sigmoid(logit) * 100).toFixed(0)}%`);
  box.replaceChildren(
    el("div", { class: "vgroup" }, el("h4", {}, "整图"), el("div", { class: "wholes" },
      cell("DINOv3 patch", v.whole.c1920), cell("DINOv3 全局", v.whole.global1920), cell("SigLIP", v.whole.siglip_whole))),
    el("div", { class: "views-pair" },
      matrix(v.windows, "lora", "四角窗 · DINOv3 LoRA"), matrix(v.windows, "zoom", "四角窗 · DINOv3 原始"),
      matrix(v.windows, "siglip", "四角窗 · SigLIP"), matrix(v.tiles4x3, "lora", "细分块 4×3 · LoRA")),
    matrix(v.tiles6x4, "lora", "细分块 6×4 · LoRA"));
}

/* ---------- timing ---------- */
function renderTiming() {
  const t = state.report.timings_ms;
  const parts = [["detector", "YOLO + 复核", BRANCH_COLORS.detector], ["vitl", "DINOv3", BRANCH_COLORS.vitl],
    ["siglip", "SigLIP", BRANCH_COLORS.siglip], ["explain", "可视化", NEUTRAL]].filter(([k]) => t[k]);
  $("#timing").replaceChildren(...parts.map(([k, n, c]) =>
    el("span", { style: `flex:${t[k]} 1 0;background:${c}`, title: `${n} ${fmt(t[k] / 1000, 2)} s` })));
  $("#timing-legend").replaceChildren(...parts.map(([k, n, c]) =>
    el("li", {}, el("i", { style: `background:${c}` }), n, el("span", { class: "num" }, `${fmt(t[k] / 1000, 2)} s`))));
  $("#timing-sub").textContent = `总计 ${fmt(t.total / 1000, 2)} s · ${deviceLabel(state.report.device)}`;
}

/* ---------- downloads ---------- */
function download(name, href) { const a = el("a", { href, download: name }); document.body.append(a); a.click(); a.remove(); }
const stem = () => (state.report.filename || "image").replace(/\.[^.]+$/, "");
function downloadPng() {
  const c = document.createElement("canvas"); draw(c, opts());
  c.toBlob((b) => { const u = URL.createObjectURL(b); download(`${stem()}_flamewatch.png`, u); setTimeout(() => URL.revokeObjectURL(u), 5000); });
}
function downloadJson() {
  const r = structuredClone(state.report); delete r.image;
  const u = URL.createObjectURL(new Blob([JSON.stringify(r, null, 2)], { type: "application/json" }));
  download(`${stem()}_flamewatch.json`, u); setTimeout(() => URL.revokeObjectURL(u), 5000);
}

/* ---------- examples ---------- */
function loadExamples() {
  state.examplesLoad ||= api("/api/examples").then((r) => (state.examples = r.items), (e) => { state.examplesLoad = null; throw e; });
  return state.examplesLoad;
}
function exampleCard(x) {
  return el("button", { type: "button", class: "ex", title: x.name,
    onclick: () => { $("#examples-modal").hidden = true; analyzeExample(x.name); } },
    el("img", { src: `/api/examples/${encodeURIComponent(x.name)}?thumb=1`, loading: "lazy", alt: "" }),
    el("span", { class: "ex-caption" }, el("span", { class: "ex-name" }, x.name.replace(/^selftest_/, "")),
      x.reference_label == null ? null
        : el("span", { class: `label ${x.reference_label ? "is-fire" : "is-safe"}` }, x.reference_label ? "有火" : "安全")));
}
function renderExampleStrip() {
  const fire = state.examples.filter((x) => x.reference_label === 1), safe = state.examples.filter((x) => x.reference_label === 0);
  const picks = fire.length || safe.length ? [...fire.slice(0, 4), ...safe.slice(0, 2)] : state.examples.slice(0, 6);
  picks.sort((a, b) => a.name.localeCompare(b.name));
  $("#example-strip-grid").replaceChildren(...picks.map(exampleCard));
  $("#more-examples").textContent = `查看全部 ${state.examples.length} 张`;
  $("#example-strip").hidden = !picks.length;
}
async function openExamples() {
  $("#examples-modal").hidden = false;
  $("#close-examples").focus();
  try { await loadExamples(); } catch (e) { return toast(`无法读取示例：${e.message}`); }
  renderExamples();
}
function renderExamples() {
  const matches = (x, f) => f === "all" || String(x.reference_label) === f;
  $("#ex-filter").querySelectorAll("button").forEach((b) => { b.dataset.count = state.examples.filter((x) => matches(x, b.dataset.f)).length; });
  $("#examples-grid").replaceChildren(...state.examples.filter((x) => matches(x, state.exFilter)).map(exampleCard));
}

/* ---------- wiring ---------- */
function wire() {
  const dz = $("#dropzone"), input = $("#file-input");
  input.addEventListener("change", () => { analyzeFile(input.files[0]); input.value = ""; });
  $("#pick-file").addEventListener("click", () => input.click());
  $("#more-examples").addEventListener("click", openExamples);
  dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") input.click(); });
  ["dragenter", "dragover"].forEach((t) => document.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((t) => document.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  document.addEventListener("drop", (e) => analyzeFile(e.dataTransfer?.files?.[0]));
  document.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) analyzeFile(item.getAsFile());
  });
  $("#cancel-analysis").addEventListener("click", cancelView);
  window.addEventListener("pagehide", cancelView);
  $("#open-examples").addEventListener("click", openExamples);
  $("#close-examples").addEventListener("click", () => ($("#examples-modal").hidden = true));
  $("#examples-modal").addEventListener("click", (e) => { if (e.target.id === "examples-modal") e.target.hidden = true; });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#examples-modal").hidden = true; });
  $("#ex-filter").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    state.exFilter = b.dataset.f;
    $("#ex-filter").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
    renderExamples();
  });
  $("#mode-seg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    state.mode = b.dataset.mode;
    $("#mode-seg").querySelectorAll("button").forEach((x) => x.classList.toggle("active", x === b));
    renderStage();
  });
  $("#layer-select").addEventListener("change", (e) => { state.layerKey = e.target.value; renderStage(); renderLayerThumbs(); });
  ["#cmap-select", "#opacity", "#floor", "#show-heat", "#show-circles", "#show-boxes", "#views-select"]
    .forEach((s) => $(s).addEventListener("input", renderStage));
  $("#det-th").addEventListener("input", () => { state.focus = null; renderStage(); renderSpots(); });
  $("#dl-png").addEventListener("click", downloadPng);
  $("#dl-json").addEventListener("click", downloadJson);
  $("#clear-history").addEventListener("click", () => { state.history = []; renderHistory(); });
  attachHover($("#canvas-a")); attachHover($("#canvas-b"));
}

wire();
pollStatus();
