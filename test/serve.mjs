import http from "node:http";
import { readFile } from "node:fs/promises";
import path from "node:path";
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".css": "text/css", ".wasm": "application/wasm", ".woff2": "font/woff2", ".svg": "image/svg+xml" };
export const serve = (root) => new Promise((ok) => {
  const server = http.createServer(async (req, res) => {
    try {
      const p = path.normalize(decodeURIComponent(new URL(req.url, "http://x").pathname));
      const body = await readFile(path.join(root, p.endsWith("/") ? `${p}index.html` : p));
      res.setHeader("content-type", TYPES[path.extname(p) || ".html"] ?? "application/octet-stream");
      res.end(body);
    } catch { res.statusCode = 404; res.end(); }
  }).listen(0, "127.0.0.1", () => ok({ url: `http://127.0.0.1:${server.address().port}/`, close: () => server.close() }));
});
