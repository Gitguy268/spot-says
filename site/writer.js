// The language models. Loaded only when needed, then kept in the browser's cache.
import { env, pipeline, AutoProcessor, Qwen3_5ForConditionalGeneration, RawImage } from "./vendor/transformers/transformers.min.js";
import { clean, firstPerson, forDutch, fixDutch } from "./text.js";

const base = new URL("./vendor/transformers/ort-wasm-simd-threaded.asyncify", import.meta.url).href;
env.allowLocalModels = false;
env.useWasmCache = false;
env.backends.onnx.wasm.wasmPaths = { mjs: `${base}.mjs`, wasm: `${base}.wasm` };

const QWEN = "onnx-community/Qwen3.5-0.8B-ONNX-OPT", QWEN_REVISION = "9a4c21d8f724176b0a7edaaed36303044451886e";
const DUTCH = "Xenova/opus-mt-en-nl", DUTCH_REVISION = "c3a0541231a7329b4492809fc2bd7ab7d2ceb0bc";

export async function supported() {
  return Boolean(await navigator.gpu?.requestAdapter().catch(() => null));
}

/** Calls onProgress with the megabytes downloaded so far. */
const counter = (onProgress) => {
  const files = {};
  return (e) => {
    if (e.status !== "progress") return;
    files[e.file] = e.loaded;
    onProgress(Object.values(files).reduce((a, b) => a + b, 0) / 1e6);
  };
};
const once = (make) => {
  let p;
  return (onProgress = () => {}) => (p ??= make(counter(onProgress)).catch((e) => { p = undefined; throw e; }));
};

export const loadQwen = once(async (progress_callback) => {
  const dtype = (await navigator.gpu.requestAdapter()).features.has("shader-f16") ? "q4f16" : "q4";
  const [processor, model] = await Promise.all([
    AutoProcessor.from_pretrained(QWEN, { revision: QWEN_REVISION }),
    Qwen3_5ForConditionalGeneration.from_pretrained(QWEN, {
      revision: QWEN_REVISION, device: "webgpu", progress_callback,
      dtype: { embed_tokens: dtype, vision_encoder: dtype, decoder_model_merged: dtype },
    }),
  ]);
  return { processor, model };
});
export const loadDutch = once((progress_callback) => pipeline("translation", DUTCH, { revision: DUTCH_REVISION, dtype: "q8", device: "wasm", progress_callback }));

async function look(picture, question, maxTokens) {
  const { processor, model } = await loadQwen();
  const text = processor.apply_chat_template([{ role: "user", content: [{ type: "image" }, { type: "text", text: question }] }], { add_generation_prompt: true, enable_thinking: false });
  const d = picture.getContext("2d").getImageData(0, 0, picture.width, picture.height);
  const inputs = await processor(text, new RawImage(d.data, picture.width, picture.height, 4).rgb());
  const out = await model.generate({ ...inputs, max_new_tokens: maxTokens, do_sample: false });
  return processor.batch_decode(out.slice(null, [inputs.input_ids.dims.at(-1), null]), { skip_special_tokens: true })[0].trim();
}

/** The first frame with a dog, described by the dog: { dog, says } */
export async function describe(frames) {
  for (const frame of frames) {
    if (!/^yes/i.test(await look(frame, "Is there a dog in this picture? Answer yes or no.", 4))) continue;
    const seen = clean(await look(frame, "Describe what the dog is doing and where it is, in one short sentence. Start with: Your dog", 48));
    return { dog: true, says: seen && firstPerson(seen) };
  }
  return { dog: false };
}

export async function toDutch(text) {
  const translate = await loadDutch(), out = [];
  for (const s of forDutch(text)) out.push((await translate(s))[0].translation_text);
  return fixDutch(out.join(" "));
}
