// Runs the three small models. Everything stays in this tab.
import * as ort from "./vendor/ort/ort.wasm.min.mjs";

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = 1; // GitHub Pages cannot send the headers that threads need

const SR = 16000, WIN = 5 * SR;
const MAX_SECONDS = 120; // shortcut: only the first 2 minutes are analysed, raise it if long recordings matter
const meta = fetch(new URL("./models/meta.json", import.meta.url)).then((r) => r.json());
const sessions = {};
const session = (name) => (sessions[name] ??= ort.InferenceSession.create(new URL(`./models/${name}.onnx`, import.meta.url).href)
  .catch((e) => { delete sessions[name]; throw e; }));

export const softmax = (l, t = 1) => {
  const m = Math.max(...l), e = l.map((v) => Math.exp((v - m) / t)), s = e.reduce((a, b) => a + b);
  return e.map((v) => v / s);
};
const rank = (labels, p) => labels.map((label, i) => ({ label, p: p[i] })).sort((a, b) => b.p - a.p);

async function run(name, data, dims) {
  const out = await (await session(name)).run({ input: new ort.Tensor("float32", data, dims) });
  return Object.fromEntries(Object.entries(out).map(([k, v]) => [k, Array.from(v.data)]));
}

/** Decoded, mono, 16 kHz, or null when the file has no sound track the browser can read. */
export async function decodeSound(file) {
  try {
    const buf = await new OfflineAudioContext(1, 1, SR).decodeAudioData(await file.arrayBuffer());
    const x = new Float32Array(Math.min(buf.length, MAX_SECONDS * SR));
    for (let c = 0; c < buf.numberOfChannels; c++) {
      const ch = buf.getChannelData(c);
      for (let i = 0; i < x.length; i++) x[i] += ch[i] / buf.numberOfChannels;
    }
    return x.length ? x : null;
  } catch {
    return null;
  }
}

/** Same as windows() and the peak level in the Python code. */
export function windows(x) {
  let peak = 0;
  for (const v of x) peak = Math.max(peak, Math.abs(v));
  const gain = Math.min(100, 0.7 / (peak + 1e-6)), starts = [];
  if (x.length <= WIN) starts.push(-Math.floor((WIN - x.length) / 2));
  else {
    for (let s = 0; s < x.length - WIN; s += WIN / 2) starts.push(s);
    starts.push(x.length - WIN);
  }
  return starts.map((start) => {
    const w = new Float32Array(WIN);
    for (let i = Math.max(0, -start); i < WIN && start + i < x.length; i++) w[i] = x[start + i] * gain;
    return { start: Math.max(0, start), data: w };
  });
}

/** -> null without a dog, else { activity, arousal, valence, sound } */
export async function analyseSound(x) {
  const m = await meta, heard = [], sound = new Array(m.sounds.length).fill(0);
  for (const w of windows(x)) {
    const { output } = await run("dogsound", w.data, [1, WIN]);
    if (output[0] < m.dogThreshold) continue;
    heard.push(x.subarray(w.start, w.start + WIN));
    output.forEach((p, i) => (sound[i] = Math.max(sound[i], p)));
  }
  if (!heard.length) return null;
  const res = await classifyBarks(heard);
  const kinds = m.sounds.map((label, i) => ({ label, p: sound[i] })).slice(1).sort((a, b) => b.p - a.p);
  return { ...res, sound: kinds[0].label };
}

/** Mean of the window logits over all parts, then calibrated probabilities. */
export async function classifyBarks(parts) {
  const m = await meta, sum = {};
  let n = 0;
  for (const part of parts) for (const w of windows(part)) {
    const out = await run("bark", w.data, [1, WIN]);
    for (const [k, l] of Object.entries(out)) sum[k] = l.map((v, i) => v + (sum[k]?.[i] ?? 0));
    n++;
  }
  return Object.fromEntries(Object.entries(sum).map(([k, l]) => [k, rank(m.labels[k], softmax(l.map((v) => v / n), m.temperature[k]))]));
}

const canvas = (w, h) => Object.assign(document.createElement("canvas"), { width: w, height: h });

/** Centre square at 224 px, as in training. */
function pixels(src) {
  const w = src.videoWidth || src.naturalWidth || src.width, h = src.videoHeight || src.naturalHeight || src.height;
  const s = Math.min(w, h) * (224 / 256), c = canvas(224, 224), g = c.getContext("2d", { willReadFrequently: true });
  g.imageSmoothingQuality = "high";
  g.drawImage(src, (w - s) / 2, (h - s) / 2, s, s, 0, 0, 224, 224);
  const d = g.getImageData(0, 0, 224, 224).data, out = new Float32Array(3 * 224 * 224);
  for (let i = 0; i < 224 * 224; i++) for (let k = 0; k < 3; k++) out[k * 224 * 224 + i] = d[i * 4 + k] / 255;
  return out;
}

/** frames: canvases or images -> { mood: ranking, signs: { mouth: "open", ... } }, averaged over the frames */
export async function analyseLook(frames) {
  const m = await meta, sum = {};
  for (const f of frames) for (const [k, l] of Object.entries(await run("mood", pixels(f), [1, 3, 224, 224]))) sum[k] = l.map((v, i) => v / frames.length + (sum[k]?.[i] ?? 0));
  const ranked = (k) => rank(m.labels[k], softmax(sum[k], m.temperature[k]));
  const signs = m.shownSigns.map((k) => [k, ranked(k)[0]]).filter(([, top]) => top.p >= 0.6 && top.label !== "hidden");
  return { mood: ranked("mood"), signs: Object.fromEntries(signs.map(([k, top]) => [k, top.label])) };
}

/** Three stills from a loaded <video>, at 20, 50 and 80 percent. */
export async function stills(video) {
  const out = [];
  for (const at of [0.2, 0.5, 0.8]) {
    const t = Number.isFinite(video.duration) ? video.duration * at : 0;
    await new Promise((ok, fail) => {
      const timer = setTimeout(() => fail(new Error("video seek timed out")), 8000);
      video.addEventListener("seeked", () => { clearTimeout(timer); ok(); }, { once: true });
      video.currentTime = t;
    });
    out.push(shrink(video));
  }
  video.currentTime = 0;
  return out;
}

export function shrink(src, max = 448) {
  const w = src.videoWidth || src.naturalWidth, h = src.videoHeight || src.naturalHeight, k = Math.min(1, max / Math.max(w, h));
  const c = canvas(Math.round(w * k), Math.round(h * k));
  c.getContext("2d").drawImage(src, 0, 0, c.width, c.height);
  return c;
}
