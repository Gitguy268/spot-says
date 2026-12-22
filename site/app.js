import { decodeSound, analyseSound, analyseLook, stills, shrink } from "./analyse.js";

const TEXT = {
  en: {
    title: "What is your dog saying?", intro: "Choose a sound, photo or video of your dog. A model on your own device turns it into words.",
    choose: "Choose a file", again: "Choose another file", drop: "or drop it here. Barking or silent, both work.", guesses: "Best guesses",
    honest: "This is a guess about the situation and mood, put into words. Nobody can really translate a dog, and this is no health check. Worried about your dog? Call your vet.",
    private: "Your file never leaves this device. The first time, your browser downloads the models.",
    source: "Source code and test scores",
    listening: "Listening for a dog", looking: "Looking at your dog", starting: "Starting the language model", loading: (mb, all) => `Downloading the language model, once only: ${mb} of ${all} MB`, loadingDutch: (mb, all) => `Downloading the Dutch translator, once only: ${mb} of ${all} MB`, writing: "Finding the words",
    noDogSound: "I don't hear a dog in this file.", noDogSeen: "I don't see a dog here.", tryOther: "Try another file, with the dog clearly in view or closer to the microphone.",
    unreadable: "This browser can't open that file. Try an MP4, MP3, WAV, JPG or PNG.", heic: "This browser can't open HEIC photos. Open the page in Safari, or save the photo as JPG first.",
    tooBig: "That file is larger than 300 MB. Cut out a short piece first.", failed: "Something went wrong while analysing this file. Reload the page and try again.",
    unsure: (p, b) => `This is a wild guess, ${p}% sure. It could also be ${b}.`,
    heard: (s, a, v) => `Heard mostly ${s}. Your dog sounds ${[a, v].filter(Boolean).join(" and ")}.`,
    looks: (m) => `Your dog looks ${m}.`,
    byLook: "Qwen3.5-0.8B described what it sees on your device. The last sentence comes from a fixed list.",
    byList: "The sentence comes from a fixed list.", noModel: "The sentence comes from a fixed list, because the language model can't run in this browser.",
    l: { rest: "resting", "alerting to sounds": "reacting to a sound", "seeking attention": "asking for attention", "playing with human": "playing with a person", "playing with other animals": "playing with another animal", "playing with toy": "playing with a toy", "begging for food": "asking for food", "taking shower": "being washed",
      low: "calm", medium: "lively", high: "very excited", negative: "unhappy", positive: "happy",
      happy: "happy", relaxed: "relaxed", sad: "sad", angry: "angry", bark: "barking", yip: "yipping", howl: "howling", "bow-wow": "barking", growl: "growling", whimper: "whimpering" },
  },
  nl: {
    title: "Wat zegt je hond?", intro: "Kies een geluid, foto of video van je hond. Een model op je eigen apparaat maakt er woorden van.",
    choose: "Kies een bestand", again: "Kies een ander bestand", drop: "of sleep het hierheen. Blaffend of stil, allebei kan.", guesses: "Beste gokken",
    honest: "Dit is een gok over de situatie en de stemming, in woorden. Niemand kan een hond echt vertalen, en dit is geen gezondheidscheck. Maak je je zorgen om je hond? Bel de dierenarts.",
    private: "Je bestand verlaat dit apparaat nooit. De eerste keer downloadt je browser de modellen.",
    source: "Broncode en testscores",
    listening: "Luisteren of er een hond is", looking: "Kijken naar je hond", starting: "Het taalmodel starten", loading: (mb, all) => `Het taalmodel downloaden, één keer maar: ${mb} van ${all} MB`, loadingDutch: (mb, all) => `De vertaler downloaden, één keer maar: ${mb} van ${all} MB`, writing: "De woorden zoeken",
    noDogSound: "Ik hoor geen hond in dit bestand.", noDogSeen: "Ik zie hier geen hond.", tryOther: "Probeer een ander bestand, met de hond duidelijk in beeld of dichter bij de microfoon.",
    unreadable: "Deze browser kan dit bestand niet openen. Probeer een MP4, MP3, WAV, JPG of PNG.", heic: "Deze browser kan geen HEIC-foto's openen. Open de pagina in Safari, of sla de foto eerst op als JPG.",
    tooBig: "Dit bestand is groter dan 300 MB. Knip er eerst een kort stuk uit.", failed: "Er ging iets mis bij het bekijken van dit bestand. Laad de pagina opnieuw en probeer het nog eens.",
    unsure: (p, b) => `Dit is een wilde gok, ${p}% zeker. Het kan ook ${b} zijn.`,
    heard: (s, a, v) => `Vooral ${s} gehoord. Je hond klinkt ${[a, v].filter(Boolean).join(" en ")}.`,
    looks: (m) => `Je hond ziet er ${m} uit.`,
    byLook: "Qwen3.5-0.8B beschreef op je apparaat wat het ziet. De laatste zin komt uit een vaste lijst.",
    byList: "De zin komt uit een vaste lijst.", noModel: "De zin komt uit een vaste lijst, omdat het taalmodel niet werkt in deze browser.",
    l: { rest: "rusten", "alerting to sounds": "reageren op een geluid", "seeking attention": "aandacht vragen", "playing with human": "spelen met een mens", "playing with other animals": "spelen met een ander dier", "playing with toy": "spelen met een speeltje", "begging for food": "om eten vragen", "taking shower": "gewassen worden",
      low: "rustig", medium: "levendig", high: "heel opgewonden", negative: "ontevreden", positive: "blij",
      happy: "blij", relaxed: "ontspannen", sad: "verdrietig", angry: "boos", bark: "blaffen", yip: "keffen", howl: "huilen", "bow-wow": "blaffen", growl: "grommen", whimper: "piepen" },
  },
};
const SURE = 0.4; // below this the page calls it a wild guess
const $ = (id) => document.getElementById(id);
const phrases = fetch("phrases.json").then((r) => r.json());
let lang = "en", busy = false, last = null, url = null;
try { lang = localStorage.getItem("lang") ?? (navigator.language.startsWith("nl") ? "nl" : "en"); } catch { /* storage blocked */ }
if (!TEXT[lang]) lang = "en";

const problem = (key) => Object.assign(new Error(key), { key });
const status = (text) => { $("status").textContent = text; };

function setLang(next) {
  lang = next;
  try { localStorage.setItem("lang", lang); } catch { /* storage blocked */ }
  document.documentElement.lang = lang;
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
    const res = x && await analyseSound(x);
    if (res) {
      const frames = kind === "video" ? await ready.then(() => stills(el)).catch(() => null) : null; // sound alone is enough
      return { type: "sound", frames, ...res };
    }
    if (kind === "audio") throw problem("noDogSound");
  }
  status(T.looking);
  await ready;
  const frames = kind === "image" ? [shrink(el)] : await stills(el);
  return { type: "look", frames, mood: await analyseLook(frames) };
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

async function words(res) {
  const T = TEXT[lang], list = await phrases, sound = res.type === "sound", top = (sound ? res.activity : res.mood)[0];
  const level = sound ? res.arousal[0].label : { happy: "medium", angry: "medium" }[top.label] ?? "low";
  const options = sound ? list[top.label][lang][level] : list[top.label][lang];
  const line = options[Math.round(top.p * 1000) % options.length]; // the same file always gives the same sentence
  const plain = { level, sentence: line, how: T.byList };
  if (!res.frames) return plain; // the language model can only look: its own sentences for a sound were worse than the list
  try {
    status(T.starting);
    const w = await import("./writer.js");
    if (!(await w.supported())) return { ...plain, how: T.noModel };
    await load(w.loadQwen, 645, "loading");
    status(T.writing);
    res.seen ??= await w.describe(res.frames);
    if (!res.seen.dog && !sound) throw problem("noDogSeen");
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
  const T = TEXT[lang], ranking = res.type === "sound" ? res.activity : res.mood;
  say(out.sentence, out.level);
  const noticed = res.type === "sound" ? [T.heard(T.l[res.sound], T.l[res.arousal[0].label], res.valence[0].label === "neutral" ? "" : T.l[res.valence[0].label])] : [T.looks(T.l[res.mood[0].label])];
  if (ranking[0].p < SURE) noticed.push(T.unsure(Math.round(ranking[0].p * 100), T.l[ranking[1].label]));
  $("noticed").textContent = noticed.filter(Boolean).join(" ");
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

for (const b of document.querySelectorAll("[data-lang]")) b.addEventListener("click", () => { setLang(b.dataset.lang); if (last) go(); });
$("file").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) go(f); });
addEventListener("dragover", (e) => { e.preventDefault(); $("drop").classList.add("over"); });
addEventListener("dragleave", () => $("drop").classList.remove("over"));
addEventListener("drop", (e) => { e.preventDefault(); $("drop").classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) go(f); });
setLang(lang);
