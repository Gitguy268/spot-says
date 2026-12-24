// node test/site.mjs [chromium|webkit|firefox] [--llm profile-folder] [--url https://...] [--shots folder]
// Without --llm WebGPU is switched off, so sentences come from the phrase list.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import * as playwright from "playwright";
import { serve } from "./serve.mjs";

const args = process.argv.slice(2), opt = (n) => (args.includes(n) ? args[args.indexOf(n) + 1] : null);
const engine = ["chromium", "webkit", "firefox"].find((e) => args.includes(e)) ?? "chromium";
const profile = opt("--llm"), shots = opt("--shots"), fx = (f) => fileURLToPath(new URL(`fixtures/${f}`, import.meta.url));
const server = opt("--url") ? { url: opt("--url"), close() {} } : await serve(fileURLToPath(new URL("../site", import.meta.url)));
const type = playwright[engine], settings = { locale: "en-US", viewport: { width: 1200, height: 850 } };
// a fake microphone: Chromium plays the bark, Firefox a beep, WebKit has none
const mic = { chromium: { args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-audio-capture=${fx("bark.wav")}`] },
  firefox: { firefoxUserPrefs: { "media.navigator.streams.fake": true, "media.navigator.permission.disabled": true } } }[engine] ?? {};
const context = profile
  ? await type.launchPersistentContext(profile, { ...settings, args: ["--enable-unsafe-webgpu", "--use-angle=metal", ...mic.args] })
  : await (await type.launch(mic)).newContext(settings);
const page = await context.newPage(), requests = [], errors = [];
context.on("request", (r) => requests.push({ url: r.url(), method: r.method(), body: r.postDataBuffer()?.length ?? 0 }));
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => { if (/content security policy/i.test(m.text())) errors.push(m.text()); });

async function translate(file) {
  const t = Date.now();
  await page.setInputFiles("#file", fx(file));
  return settled(file, t);
}
async function settled(name, t = Date.now()) {
  await page.waitForFunction(() => !document.body.classList.contains("busy"), null, { timeout: profile ? 600000 : 60000 });
  const r = { say: await page.textContent("#say"), facts: await page.isVisible("#facts"), noticed: await page.textContent("#noticed"), how: await page.textContent("#how"), rows: await page.locator("#ranking li").count() };
  console.log(`${name} (${Date.now() - t} ms): ${r.say}${r.facts ? ` | ${r.noticed}` : ""}`);
  if (shots) { await page.waitForTimeout(400); await page.screenshot({ path: `${shots}/${name}.png`, fullPage: true }); }
  return r;
}
const good = (r, model = Boolean(profile)) => { assert(r.facts && r.rows === 3 && r.say.length > 3 && r.say !== "…"); assert.match(r.how, model ? /Qwen/ : /list|lijst/); };

if (!profile) await page.addInitScript(() => Object.defineProperty(Navigator.prototype, "gpu", { value: undefined }));
await page.goto(server.url);
const bark = await translate("bark.wav"); good(bark, false); assert.match(bark.noticed, /^Heard/);
const video = await translate("barking.mp4"); good(video); assert.match(video.noticed, /^Heard .*Your dog looks/);
const silent = await translate("silent.mp4"); good(silent); assert.match(silent.noticed, /Your dog looks/);
const photo = await translate("spot.jpg"); good(photo); assert.match(photo.noticed, /Your dog looks/); assert.doesNotMatch(photo.noticed, /Heard/);

const [saved] = await Promise.all([page.waitForEvent("download"), page.click("#share")]);
const png = await readFile(await saved.path());
if (shots) await saved.saveAs(`${shots}/share.png`);
assert.equal(saved.suggestedFilename(), "spot-says.png");
assert.equal(png.readUInt32BE(16), 1080); assert(png.readUInt32BE(20) > 900 && png.length > 100000, "the picture looks empty");
await page.click("[data-lang=nl]");
const dutch = await settled("spot-nl"); good(dutch); assert.match(dutch.noticed, /Je hond ziet er/);
await page.click("[data-lang=en]"); await settled("spot-en");

if (mic.args || mic.firefoxUserPrefs) {
  const t = Date.now();
  await page.click("#record");
  await page.waitForFunction(() => /\(2 s\)/.test(document.querySelector("#record").textContent));
  if (shots) await page.screenshot({ path: `${shots}/recording.png` });
  await page.evaluate(() => { document.querySelector("#say").textContent = "not yet"; });
  await page.click("#record");
  await page.waitForFunction(() => document.querySelector("#say").textContent !== "not yet");
  const live = await settled("recording", t);
  if (engine === "chromium") { good(live, false); assert.match(live.noticed, /^Heard/); } else assert.match(live.say, /don't hear a dog/);
  assert.equal(await page.textContent("#record"), "Record a bark");
}
if (await page.isVisible("#record")) {
  await page.evaluate(() => { navigator.mediaDevices.getUserMedia = async () => { throw new DOMException("refused", "NotAllowedError"); }; });
  await page.click("#record");
  await page.waitForFunction(() => /can't use the microphone/.test(document.querySelector("#say").textContent));
  assert(!(await page.isVisible("#facts")));
}
const noise = await translate("noise.wav"); assert(!noise.facts); assert.match(noise.say, /don't hear a dog/);
const broken = await translate("broken.mp3"); assert(!broken.facts); assert.match(broken.say, /can't open/);
if (profile) { const none = await translate("nodog.png"); assert.match(none.say, /don't see a dog/); }

const site = new URL(server.url).host;
const other = [...new Set(requests.filter((r) => /^http/.test(r.url)).map((r) => new URL(r.url).host))].filter((h) => h !== site);
console.log("other hosts contacted:", other.join(", ") || "none");
assert(other.every((h) => /(^|\.)(huggingface\.co|hf\.co)$/.test(h)), "unexpected host");
assert(requests.every((r) => r.method === "GET" && r.body === 0), "something was sent");
assert.deepEqual(errors, []);
console.log(`${engine}: ok, ${requests.length} requests, all downloads`);
await context.close(); server.close(); process.exit(0);
