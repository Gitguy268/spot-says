// Copies the pinned browser libraries from node_modules into site/vendor. Run after `npm ci`.
import { cpSync, existsSync } from "node:fs";
const nm = process.env.NM ?? "node_modules";
const nested = `${nm}/@huggingface/transformers/node_modules/onnxruntime-web/dist`;
const hf = existsSync(nested) ? nested : `${nm}/onnxruntime-web/dist`;
const files = {
  // small models, plain WebAssembly
  [`${nm}/onnxruntime-web/dist/ort.wasm.min.mjs`]: "ort/ort.wasm.min.mjs",
  [`${nm}/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs`]: "ort/ort-wasm-simd-threaded.mjs",
  [`${nm}/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm`]: "ort/ort-wasm-simd-threaded.wasm",
  // Qwen on WebGPU, with the runtime build transformers.js was released with
  [`${nm}/@huggingface/transformers/dist/transformers.min.js`]: "transformers/transformers.min.js",
  [`${hf}/ort-wasm-simd-threaded.asyncify.mjs`]: "transformers/ort-wasm-simd-threaded.asyncify.mjs",
  [`${hf}/ort-wasm-simd-threaded.asyncify.wasm`]: "transformers/ort-wasm-simd-threaded.asyncify.wasm",
  [`${nm}/@huggingface/transformers/LICENSE`]: "transformers/LICENSE",
};
for (const [from, to] of Object.entries(files)) cpSync(from, `site/vendor/${to}`);
cpSync(`${nm}/@fontsource-variable/anybody/files/anybody-latin-standard-normal.woff2`, "site/fonts/anybody.woff2");
cpSync(`${nm}/@fontsource-variable/atkinson-hyperlegible-next/files/atkinson-hyperlegible-next-latin-wght-normal.woff2`, "site/fonts/atkinson.woff2");
for (const f of ["anybody", "atkinson-hyperlegible-next"]) cpSync(`${nm}/@fontsource-variable/${f}/LICENSE`, `site/fonts/${f}-OFL.txt`);
console.log("copied", Object.keys(files).length + 4, "files");
