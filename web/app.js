// In-browser Pix2Pix demo: draw or upload a sketch, run the generator with ONNX Runtime Web.
"use strict";

const SIZES = { shoes: 256, handbags: 256, sketchy: 128 }; // training resolution of each model
const HF_BASE = "https://huggingface.co/NasserHossam/sketch-to-real-pix2pix/resolve/main/";
// ?models=local loads from ./models/ (for testing with locally exported files)
const MODEL_BASE = new URLSearchParams(location.search).get("models") === "local" ? "models/" : HF_BASE;
const EXAMPLES = ["shoe_1", "shoe_2", "handbag_1", "handbag_2"];
const CACHE_NAME = "pix2pix-models-v2"; // v2: 256 px shoes and handbags

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";

const $ = (id) => document.getElementById(id);
const draw = $("draw"), ctx = draw.getContext("2d", { willReadFrequently: true });
const out = $("out"), seen = $("seen");
const statusEl = $("status"), generateBtn = $("generate");
const sessions = {};

// ---------- drawing ----------
let base = null;        // example or uploaded image drawn under the strokes
let strokes = [];       // each stroke: list of [x, y] in canvas pixels
let current = null;
let busy = false;

function redraw() {
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, draw.width, draw.height);
  if (base) ctx.drawImage(base, 0, 0, draw.width, draw.height);
  ctx.strokeStyle = "#000";
  ctx.lineWidth = 4;
  ctx.lineCap = ctx.lineJoin = "round";
  for (const s of strokes.concat(current ? [current] : [])) {
    ctx.beginPath();
    s.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (s.length === 1) ctx.lineTo(s[0][0] + 0.1, s[0][1]);
    ctx.stroke();
  }
  generateBtn.disabled = busy || (!base && strokes.length === 0);
}

function point(e) {
  const r = draw.getBoundingClientRect();
  return [(e.clientX - r.left) * draw.width / r.width, (e.clientY - r.top) * draw.height / r.height];
}
draw.addEventListener("pointerdown", (e) => { draw.setPointerCapture(e.pointerId); current = [point(e)]; redraw(); });
draw.addEventListener("pointermove", (e) => { if (current) { current.push(point(e)); redraw(); } });
const endStroke = () => { if (current) { strokes.push(current); current = null; redraw(); } };
draw.addEventListener("pointerup", endStroke);
draw.addEventListener("pointercancel", endStroke);

$("undo").onclick = () => { if (strokes.length) strokes.pop(); else base = null; redraw(); };
$("clear").onclick = () => { strokes = []; base = null; redraw(); setStatus("Draw something or pick an example."); };

function loadBase(src) {
  const img = new Image();
  img.onload = () => { base = img; strokes = []; redraw(); generate(); };
  img.src = src;
}
$("upload").onchange = (e) => {
  const f = e.target.files[0];
  if (f) loadBase(URL.createObjectURL(f));
  e.target.value = "";
};
for (const name of EXAMPLES) {
  const b = document.createElement("button");
  b.type = "button";
  b.title = `Example: ${name.replace("_", " ")}`;
  b.innerHTML = `<img src="examples/${name}.png" alt="Example edge map: ${name.replace("_", " ")}">`;
  b.onclick = () => {
    const model = name.startsWith("shoe") ? "shoes" : "handbags";
    document.querySelector(`input[name=model][value=${model}]`).checked = true;
    loadBase(`examples/${name}.png`);
  };
  $("examples").appendChild(b);
}

// ---------- preprocessing (mirrors app.py) ----------
function greyOf(imgData) {
  const d = imgData.data, g = new Uint8ClampedArray(d.length / 4);
  for (let i = 0; i < g.length; i++) g[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2];
  return g;
}

// Crop to the dark pixels and centre them on a white square with an 8% margin.
function frameDrawing(SIZE) {
  const W = draw.width, H = draw.height, g = greyOf(ctx.getImageData(0, 0, W, H));
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (g[y * W + x] < 200) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1, side = Math.ceil(Math.max(w, h) * 1.16) + 1;
  const sq = document.createElement("canvas");
  sq.width = sq.height = SIZE;
  const s = sq.getContext("2d", { willReadFrequently: true });
  s.fillStyle = "#fff"; s.fillRect(0, 0, SIZE, SIZE);
  s.imageSmoothingEnabled = true; s.imageSmoothingQuality = "high";
  const k = SIZE / side;
  s.drawImage(draw, x0, y0, w, h, ((side - w) / 2) * k, ((side - h) / 2) * k, w * k, h * k);
  return s;
}

// Zhang-Suen thinning of a binary image (1 = line), in place.
function thin(bin, W, H) {
  const at = (x, y) => (x >= 0 && y >= 0 && x < W && y < H ? bin[y * W + x] : 0);
  let changed = true;
  while (changed) {
    changed = false;
    for (const pass of [0, 1]) {
      const kill = [];
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        if (!bin[y * W + x]) continue;
        const p = [at(x, y - 1), at(x + 1, y - 1), at(x + 1, y), at(x + 1, y + 1),
                   at(x, y + 1), at(x - 1, y + 1), at(x - 1, y), at(x - 1, y - 1)];
        const B = p.reduce((a, v) => a + v, 0);
        if (B < 2 || B > 6) continue;
        let A = 0;
        for (let i = 0; i < 8; i++) if (!p[i] && p[(i + 1) % 8]) A++;
        if (A !== 1) continue;
        if (pass === 0 ? (p[0] * p[2] * p[4] || p[2] * p[4] * p[6]) : (p[0] * p[2] * p[6] || p[0] * p[4] * p[6])) continue;
        kill.push(y * W + x);
      }
      for (const i of kill) bin[i] = 0;
      if (kill.length) changed = true;
    }
  }
}

// Returns a Float32Array (1 x 3 x SIZE x SIZE, values in [-1, 1]) and shows it in "What the model sees".
function prepareInput(SIZE) {
  const framed = frameDrawing(SIZE);
  if (!framed) return null;
  const imgData = framed.getImageData(0, 0, SIZE, SIZE);
  let g = greyOf(imgData);
  if (!base) { // hand-drawn strokes: thin to 1 px like the training edge maps
    const bin = new Uint8Array(g.length);
    for (let i = 0; i < g.length; i++) bin[i] = g[i] < 200 ? 1 : 0;
    thin(bin, SIZE, SIZE);
    g = g.map((_, i) => (bin[i] ? 0 : 255));
  }
  const d = imgData.data, x = new Float32Array(3 * SIZE * SIZE), n = SIZE * SIZE;
  for (let i = 0; i < n; i++) {
    const r = base ? d[4 * i] : g[i], gg = base ? d[4 * i + 1] : g[i], b = base ? d[4 * i + 2] : g[i];
    x[i] = r / 127.5 - 1; x[n + i] = gg / 127.5 - 1; x[2 * n + i] = b / 127.5 - 1;
    d[4 * i] = r; d[4 * i + 1] = gg; d[4 * i + 2] = b; d[4 * i + 3] = 255;
  }
  seen.width = seen.height = SIZE;
  $("size").textContent = `${SIZE} × ${SIZE}`;
  seen.getContext("2d").putImageData(imgData, 0, 0);
  return x;
}

// ---------- model loading and inference ----------
function setStatus(t) { statusEl.textContent = t; }

async function fetchModel(name) {
  const url = MODEL_BASE + name + ".onnx";
  let cache = null;
  try { cache = await caches.open(CACHE_NAME); } catch (_) { /* no Cache API (e.g. http) */ }
  const hit = cache && (await cache.match(url));
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const res = await fetch(url);
  if (!res.ok) throw new Error(`could not download the model (${res.status})`);
  const total = +res.headers.get("content-length") || 1e8;
  const reader = res.body.getReader(), chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    setStatus(`Downloading the ${name} model (once): ${Math.min(100, Math.round(100 * got / total))}%`);
  }
  const bytes = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) { bytes.set(c, o); o += c.length; }
  if (cache) cache.put(url, new Response(bytes)).catch(() => {});
  return bytes;
}

async function getSession(name) {
  if (!sessions[name]) {
    sessions[name] = (async () => {
      const bytes = await fetchModel(name);
      setStatus("Starting the model…");
      return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    })();
    sessions[name].catch(() => delete sessions[name]);
  }
  return sessions[name];
}

async function generate() {
  if (busy) return;
  const name = document.querySelector("input[name=model]:checked").value, SIZE = SIZES[name];
  const x = prepareInput(SIZE);
  if (!x) { setStatus("The canvas is empty: draw some dark lines first."); return; }
  busy = true; redraw();
  try {
    const session = await getSession(name);
    setStatus("Generating…");
    const t0 = performance.now();
    const result = await session.run({ sketch: new ort.Tensor("float32", x, [1, 3, SIZE, SIZE]) });
    const y = result.photo.data, n = SIZE * SIZE, img = new ImageData(SIZE, SIZE);
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) img.data[4 * i + c] = (Math.max(-1, Math.min(1, y[c * n + i])) + 1) * 127.5;
      img.data[4 * i + 3] = 255;
    }
    out.width = out.height = SIZE;
    out.getContext("2d").putImageData(img, 0, 0);
    setStatus(`Done in ${((performance.now() - t0) / 1000).toFixed(1)} s.`);
  } catch (err) {
    console.error(err);
    setStatus("Something went wrong: " + err.message);
  } finally {
    busy = false; redraw();
  }
}

generateBtn.onclick = generate;
document.querySelectorAll("input[name=model]").forEach((r) => (r.onchange = () => { if (!generateBtn.disabled) generate(); }));
redraw();
