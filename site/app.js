import { decodeSound, analyseSound, analyseLook, stills, shrink } from "./analyse.js";

const TEXT = {
  en: {
    title: "What is your dog saying?", intro: "Record your dog, or choose a sound, photo or video. A model on your own device turns it into words.",
    choose: "Choose a file", again: "Choose another file", drop: "or drop it here. Barking or silent, both work.", guesses: "Best guesses",
    honest: "This is a guess about the situation and mood, put into words. Nobody can really translate a dog, and this is no health check. Worried about your dog? Call your vet.",
    private: "Your file never leaves this device. The first time, your browser downloads the models.",
    source: "Source code and test scores",
    listening: "Listening for a dog", looking: "Looking at your dog", starting: "Starting the language model", loading: (mb, all) => `Downloading the language model, once only: ${mb} of ${all} MB`, loadingDutch: (mb, all) => `Downloading the Dutch translator, once only: ${mb} of ${all} MB`, writing: "Finding the words",
    noDogSound: "I don't hear a dog in this file.", noDogSeen: "I don't see a dog here.", tryOther: "Try another file, with the dog clearly in view or closer to the microphone.",
    unreadable: "This browser can't open that file. Try an MP4, MP3, WAV, JPG or PNG.", heic: "This browser can't open HEIC photos. Open the page in Safari, or save the photo as JPG first.",
    tooBig: "That file is larger than 300 MB. Cut out a short piece first.", failed: "Something went wrong while analysing this file. Reload the page and try again.",
    unsure: (p, a, b) => `Best guess: ${a}, but only ${p}% sure. It could also be ${b}.`,
    heard: (s, a, v) => `Heard mostly ${s}. Your dog sounds ${[a, v].filter(Boolean).join(" and ")}.`,
    looks: (m) => `Your dog looks ${m}.`, sees: (list) => `I see: ${list}.`,
    record: "Record a bark", stop: (s) => `Stop recording (${s} s)`, noMic: "I can't use the microphone. Allow it in your browser, or choose a file.",
    share: "Save as picture",
    signs: { mouth: { closed: "mouth closed", open: "mouth open" }, ears: { up: "ears up", hanging: "ears hanging" }, tail: { high: "tail high", low: "tail low" }, posture: { standing: "standing", sitting: "sitting", lying: "lying down" } },
    byLook: "Qwen3.5-0.8B described what it sees on your device. The last sentence comes from a fixed list.",
    byList: "The sentence comes from a fixed list.", noModel: "The sentence comes from a fixed list, because the language model can't run in this browser.",
    l: { rest: "resting", "alerting to sounds": "reacting to a sound", "seeking attention": "asking for attention", "playing with human": "playing with a person", "playing with other animals": "playing with another animal", "playing with toy": "playing with a toy", "begging for food": "asking for food", "taking shower": "being washed",
      low: "calm", medium: "lively", high: "very excited", negative: "unhappy", positive: "happy",
      happy: "happy", relaxed: "relaxed", sad: "sad", angry: "angry", bark: "barking", yip: "yipping", howl: "howling", "bow-wow": "barking", growl: "growling", whimper: "whimpering" },
  },
  nl: {
    title: "Wat zegt je hond?", intro: "Neem je hond op, of kies een geluid, foto of video. Een model op je eigen apparaat maakt er woorden van.",
    choose: "Kies een bestand", again: "Kies een ander bestand", drop: "of sleep het hierheen. Blaffend of stil, allebei kan.", guesses: "Beste gokken",
    honest: "Dit is een gok over de situatie en de stemming, in woorden. Niemand kan een hond echt vertalen, en dit is geen gezondheidscheck. Maak je je zorgen om je hond? Bel de dierenarts.",
    private: "Je bestand verlaat dit apparaat nooit. De eerste keer downloadt je browser de modellen.",
    source: "Broncode en testscores",
    listening: "Luisteren of er een hond is", looking: "Kijken naar je hond", starting: "Het taalmodel starten", loading: (mb, all) => `Het taalmodel downloaden, één keer maar: ${mb} van ${all} MB`, loadingDutch: (mb, all) => `De vertaler downloaden, één keer maar: ${mb} van ${all} MB`, writing: "De woorden zoeken",
    noDogSound: "Ik hoor geen hond in dit bestand.", noDogSeen: "Ik zie hier geen hond.", tryOther: "Probeer een ander bestand, met de hond duidelijk in beeld of dichter bij de microfoon.",
    unreadable: "Deze browser kan dit bestand niet openen. Probeer een MP4, MP3, WAV, JPG of PNG.", heic: "Deze browser kan geen HEIC-foto's openen. Open de pagina in Safari, of sla de foto eerst op als JPG.",
    tooBig: "Dit bestand is groter dan 300 MB. Knip er eerst een kort stuk uit.", failed: "Er ging iets mis bij het bekijken van dit bestand. Laad de pagina opnieuw en probeer het nog eens.",
    unsure: (p, a, b) => `Beste gok: ${a}, maar voor slechts ${p}% zeker. Het kan ook ${b} zijn.`,
    heard: (s, a, v) => `Vooral ${s} gehoord. Je hond klinkt ${[a, v].filter(Boolean).join(" en ")}.`,
    looks: (m) => `Je hond ziet er ${m} uit.`, sees: (list) => `Ik zie: ${list}.`,
    record: "Neem een blaf op", stop: (s) => `Stop de opname (${s} s)`, noMic: "Ik kan de microfoon niet gebruiken. Geef toestemming in je browser, of kies een bestand.",
    share: "Bewaar als plaatje",
    signs: { mouth: { closed: "bek dicht", open: "bek open" }, ears: { up: "oren omhoog", hanging: "oren omlaag" }, tail: { high: "staart omhoog", low: "staart omlaag" }, posture: { standing: "staand", sitting: "zittend", lying: "liggend" } },
    byLook: "Qwen3.5-0.8B beschreef op je apparaat wat het ziet. De laatste zin komt uit een vaste lijst.",
    byList: "De zin komt uit een vaste lijst.", noModel: "De zin komt uit een vaste lijst, omdat het taalmodel niet werkt in deze browser.",
    l: { rest: "rusten", "alerting to sounds": "reageren op een geluid", "seeking attention": "aandacht vragen", "playing with human": "spelen met een mens", "playing with other animals": "spelen met een ander dier", "playing with toy": "spelen met een speeltje", "begging for food": "om eten vragen", "taking shower": "gewassen worden",
      low: "rustig", medium: "levendig", high: "heel opgewonden", negative: "ontevreden", positive: "blij",
      happy: "blij", relaxed: "ontspannen", sad: "verdrietig", angry: "boos", bark: "blaffen", yip: "keffen", howl: "huilen", "bow-wow": "blaffen", growl: "grommen", whimper: "piepen" },
  },
};
const SURE = 0.4; // below this the page calls it a wild guess
const RECORD_SECONDS = 30;
const $ = (id) => document.getElementById(id);
const phrases = fetch("phrases.json").then((r) => r.json());
let lang = "en", busy = false, last = null, url = null, recorder = null;
try { lang = localStorage.getItem("lang") ?? (navigator.language.startsWith("nl") ? "nl" : "en"); } catch { /* storage blocked */ }
if (!TEXT[lang]) lang = "en";

const problem = (key) => Object.assign(new Error(key), { key });
const status = (text) => { $("status").textContent = text; };

function setLang(next) {
  lang = next;
  try { localStorage.setItem("lang", lang); } catch { /* storage blocked */ }
  document.documentElement.lang = lang;
  if (!recorder) $("record").textContent = TEXT[lang].record;
  for (const el of document.querySelectorAll("[data-t]")) el.textContent = TEXT[lang][el.dataset.t];
  if (document.body.classList.contains("has-result")) document.querySelector("[data-t=choose]").textContent = TEXT[lang].again;
  for (const b of document.querySelectorAll("[data-lang]")) { b.setAttribute("aria-pressed", b.dataset.lang === lang); b.disabled = busy; }
}

function show(file) {
  if (url) URL.revokeObjectURL(url);
  url = URL.createObjectURL(file);
  const kind = file.type.split("/")[0] || { mov: "video", mp4: "video", m4v: "video", webm: "video", jpg: "image", jpeg: "image", png: "image", webp: "image", heic: "image" }[file.name.split(".").pop().toLowerCase()] || "audio";
  if (!["audio", "video", "image"].includes(kind)) throw problem("unreadable");
  const el = document.createElement({ image: "img", video: "video", audio: "audio" }[kind]);
  if (kind === "image") el.alt = file.name; else el.controls = true;
  if (kind === "video") { el.playsInline = true; el.muted = false; el.preload = "auto"; }
  const ready = new Promise((ok, fail) => {
    el.addEventListener({ image: "load", video: "loadeddata", audio: "loadedmetadata" }[kind], ok, { once: true });
    el.addEventListener("error", () => fail(problem(/\.hei[cf]$/i.test(file.name) ? "heic" : "unreadable")), { once: true });
  });
  ready.catch(() => {}); // a sound file reports its own decoding error
  el.src = url;
  $("media").replaceChildren(el);
  return { kind, el, ready };
}

function wave(x) {
  const c = document.createElement("canvas"), n = 160, step = Math.max(1, Math.floor(x.length / n));
  c.width = n * 6; c.height = 200; c.setAttribute("aria-hidden", "true");
  const g = c.getContext("2d"); g.fillStyle = "#1d4ed0";
  const tops = Array.from({ length: n }, (_, i) => x.subarray(i * step, (i + 1) * step).reduce((m, v) => Math.max(m, Math.abs(v)), 0));
  const peak = Math.max(...tops, 1e-6);
  tops.forEach((t, i) => { const h = Math.max(4, (t / peak) * 190); g.fillRect(i * 6, 100 - h / 2, 4, h); });
  $("media").prepend(c);
}

/** Everything that does not depend on the language. */
async function analyse(file) {
  const T = TEXT[lang];
  if (file.size > 300e6) throw problem("tooBig");
  const { kind, el, ready } = show(file);
  if (kind !== "image") {
    status(T.listening);
    const x = await decodeSound(file);
    if (kind === "audio") { if (!x) throw problem("unreadable"); wave(x); }
    const heard = x && await analyseSound(x);
    if (kind === "audio") { if (heard) return heard; throw problem("noDogSound"); }
    status(T.looking);
    const frames = await ready.then(() => stills(el)).catch((e) => { if (heard) return null; throw e; }); // sound alone is enough
    return { ...heard, ...(frames && { frames, ...await analyseLook(frames) }) };
  }
  status(T.looking);
  await ready;
  const frames = [shrink(el)];
  return { frames, ...await analyseLook(frames) };
}

/** Shows the download, but only when there is one: loading from the cache takes a few seconds. */
async function load(start, total, key) {
  const began = Date.now(), bar = $("progress");
  await start((mb) => {
    if (Date.now() - began < 1500) return;
    bar.hidden = false; bar.max = total; bar.value = Math.min(total, mb);
    status(TEXT[lang][key](Math.min(total, Math.round(mb)), total));
  });
  bar.hidden = true;
}

/** res has activity, arousal, valence and sound when a dog was heard, and mood and signs when there is a picture. */
async function words(res) {
  const T = TEXT[lang], list = await phrases, top = (res.mood ?? res.activity)[0];
  const level = res.arousal?.[0].label ?? { happy: "medium", angry: "medium" }[top.label] ?? "low";
  const pick = (options) => options[Math.round(top.p * 1000) % options.length]; // the same file always gives the same sentence
  const line = pick(res.mood ? list[top.label][lang] : top.p < SURE ? list.unsure[lang][level][res.valence[0].label] : list[top.label][lang][level]);
  const plain = { level, sentence: line, how: T.byList };
  if (!res.frames) return plain; // the language model can only look: its own sentences for a sound were worse than the list
  try {
    status(T.starting);
    const w = await import("./writer.js");
    if (!(await w.supported())) return { ...plain, how: T.noModel };
    await load(w.loadQwen, 645, "loading");
    status(T.writing);
    res.seen ??= await w.describe(res.frames);
    if (!res.seen.dog) {
      if (!res.activity) throw problem("noDogSeen");
      delete res.mood; delete res.signs; delete res.frames; // a dog that is only heard
      return words(res);
    }
    if (!res.seen.says) return plain;
    if (lang === "nl" && !res.seen.dutch) {
      await load(w.loadDutch, 115, "loadingDutch");
      status(T.writing);
      res.seen.dutch = await w.toDutch(res.seen.says);
    }
    return { level, sentence: `${lang === "nl" ? res.seen.dutch : res.seen.says} ${line}`, how: T.byLook };
  } catch (e) {
    if (e.key) throw e;
    console.warn("language model failed:", e.message);
    return { ...plain, how: T.noModel };
  } finally { $("progress").hidden = true; }
}

function render(res, out) {
  const T = TEXT[lang], ranking = res.mood ?? res.activity, noticed = [];
  say(out.sentence, out.level);
  if (res.sound) noticed.push(T.heard(T.l[res.sound], T.l[res.arousal[0].label], res.valence[0].label === "neutral" ? "" : T.l[res.valence[0].label]));
  if (res.mood) noticed.push(T.looks(T.l[res.mood[0].label]));
  const signs = Object.entries(res.signs ?? {}).map(([k, v]) => T.signs[k][v]).filter(Boolean);
  if (signs.length) noticed.push(T.sees(signs.join(", ")));
  if (ranking[0].p < SURE) noticed.push(T.unsure(Math.round(ranking[0].p * 100), T.l[ranking[0].label], T.l[ranking[1].label]));
  $("noticed").textContent = noticed.join(" ");
  $("ranking").replaceChildren(...ranking.slice(0, 3).map(({ label, p }) => {
    const li = document.createElement("li"), name = document.createElement("span"), pct = document.createElement("span"), m = document.createElement("meter");
    name.textContent = T.l[label][0].toUpperCase() + T.l[label].slice(1); pct.textContent = `${Math.round(p * 100)}%`; m.value = p; m.setAttribute("aria-label", T.l[label]);
    li.append(name, pct, m);
    return li;
  }));
  $("how").textContent = out.how;
  $("facts").hidden = false;
}

function say(text, level = "medium", waiting = false) {
  $("say").textContent = text; $("say").dataset.level = level;
  const b = $("bubble");
  b.classList.toggle("waiting", waiting); b.classList.remove("fresh");
  if (!waiting) { void b.offsetWidth; b.classList.add("fresh"); }
}

async function go(file) {
  if (busy) return;
  busy = true; document.body.classList.add("busy", "has-result"); setLang(lang);
  $("stage").hidden = false; $("facts").hidden = true; say("…", "low", true);
  try {
    if (file) { last = null; last = await analyse(file); }
    render(last, await words(last));
  } catch (e) {
    if (!e.key) console.error(e);
    say(TEXT[lang][e.key ?? "failed"], "low");
    if (/^noDog/.test(e.key)) { status(TEXT[lang].tryOther); last = null; }
    else status("");
    busy = false; document.body.classList.remove("busy"); $("progress").hidden = true; setLang(lang);
    return;
  }
  status(""); busy = false; document.body.classList.remove("busy"); setLang(lang);
}

/** Starts a recording, or stops the one that is running. */
async function record() {
  if (recorder) return recorder.stop();
  if (busy) return;
  busy = true;
  let stream;
  try {
    // these three are made for speech and filter a bark away
    stream = await navigator.mediaDevices.getUserMedia({ audio: { noiseSuppression: false, echoCancellation: false, autoGainControl: false } });
    recorder = new MediaRecorder(stream);
  } catch (e) {
    console.warn("microphone:", e.message);
    stream?.getTracks().forEach((t) => t.stop());
    busy = false; last = null; $("stage").hidden = false; $("facts").hidden = true; $("media").replaceChildren();
    return say(TEXT[lang].noMic, "low");
  }
  const parts = [], began = Date.now();
  const tick = () => {
    const s = Math.floor((Date.now() - began) / 1000);
    $("record").textContent = TEXT[lang].stop(s);
    if (s >= RECORD_SECONDS && recorder.state === "recording") recorder.stop();
  };
  const timer = setInterval(tick, 250);
  recorder.addEventListener("dataavailable", (e) => parts.push(e.data));
  recorder.addEventListener("stop", () => {
    clearInterval(timer); stream.getTracks().forEach((t) => t.stop());
    const type = recorder.mimeType;
    recorder = null; busy = false; document.body.classList.remove("recording");
    go(new File(parts, "recording", { type }));
  });
  document.body.classList.add("recording"); recorder.start(); tick();
}

/** The picture or sound wave with the sentence in the bubble, drawn on this device. */
function poster() {
  const W = 1080, pad = 60, c = document.createElement("canvas"), g = c.getContext("2d"), src = $("media").querySelector("img, video, canvas");
  const w = src?.videoWidth || src?.naturalWidth || src?.width || 1, h = src?.videoHeight || src?.naturalHeight || src?.height || 0;
  const k = Math.min((W - 2 * pad) / w, 1000 / h), pw = w * k, ph = h * k;
  const lines = [];
  let size = 84;
  for (; ; size -= 6) { // smaller letters until the sentence fits
    g.font = `700 ${size}px Anybody, sans-serif`; lines.length = 0; let line = "";
    for (const word of $("say").textContent.split(" ")) {
      const next = line ? `${line} ${word}` : word;
      if (line && g.measureText(next).width > W - 4 * pad) { lines.push(line); line = word; } else line = next;
    }
    lines.push(line);
    if (size <= 36 || (lines.length <= 5 && lines.every((l) => g.measureText(l).width <= W - 4 * pad))) break;
  }
  const bh = lines.length * size * 1.1 + 2 * pad;
  c.width = W; c.height = Math.round(pad + bh + 70 + ph + 110);
  g.fillStyle = "#c9dbff"; g.fillRect(0, 0, W, c.height);
  g.fillStyle = "#ffd23c"; g.beginPath(); g.roundRect(pad, pad, W - 2 * pad, bh, 40); g.fill();
  g.beginPath(); g.moveTo(160, pad + bh - 2); g.lineTo(230, pad + bh - 2); g.lineTo(170, pad + bh + 50); g.fill();
  g.fillStyle = "#0f2a6b"; g.textBaseline = "top"; g.font = `700 ${size}px Anybody, sans-serif`;
  lines.forEach((l, i) => g.fillText(l, 2 * pad, 2 * pad + i * size * 1.1));
  if (src) g.drawImage(src, (W - pw) / 2, pad + bh + 70, pw, ph);
  g.font = "700 32px Anybody, sans-serif"; g.fillText("Spot Says", pad, c.height - 72);
  g.textAlign = "right"; g.font = "28px Atkinson, sans-serif"; g.fillText("gitguy268.github.io/spot-says", W - pad, c.height - 70);
  return new Promise((ok) => c.toBlob(ok, "image/png"));
}
async function share() {
  const file = new File([await poster()], "spot-says.png", { type: "image/png" });
  if (matchMedia("(pointer: coarse)").matches && navigator.canShare?.({ files: [file] })) {
    try { return await navigator.share({ files: [file] }); } catch (e) { if (e.name === "AbortError") return; }
  }
  const a = document.createElement("a"), href = URL.createObjectURL(file);
  a.href = href; a.download = file.name; a.click();
  setTimeout(() => URL.revokeObjectURL(href), 10000);
}

$("record").hidden = !(navigator.mediaDevices?.getUserMedia && window.MediaRecorder);
$("record").addEventListener("click", record);
$("share").addEventListener("click", share);
for (const b of document.querySelectorAll("[data-lang]")) b.addEventListener("click", () => { setLang(b.dataset.lang); if (last) go(); });
$("file").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) go(f); });
addEventListener("dragover", (e) => { e.preventDefault(); $("drop").classList.add("over"); });
addEventListener("dragleave", () => $("drop").classList.remove("over"));
addEventListener("drop", (e) => { e.preventDefault(); $("drop").classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) go(f); });
setLang(lang);
