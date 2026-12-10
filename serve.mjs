#!/usr/bin/env node
/**
 * Zero-dependency static dev server.
 *
 *   node serve.mjs            # plain headers (like GitHub Pages: single-threaded WASM)
 *   node serve.mjs --isolated # COOP/COEP headers (multi-threaded WASM)
 *   node serve.mjs --gzip       # gzip every response like GitHub Pages does (Content-Length = compressed size)
 *   PORT=8080 node serve.mjs
 *
 * Models: files under ./models/<lang>/{model.onnx,assets.json} are served like any static file and tried before
 * Hugging Face. MODELS_DIR=/elsewhere also exposes that folder at /models/ with ?models=/models.
 *
 * `localhost` counts as a secure context, so AudioWorklet / WebGPU / Cache API work.
 * To test on a phone you need HTTPS (e.g. `npx localtunnel`, Cloudflare Tunnel, or a deployed copy).
 */
import { createServer } from "node:http";
import { readFile, stat } from "node:fs/promises";
import { createReadStream } from "node:fs";
import { gzipSync } from "node:zlib";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL(".", import.meta.url));
const isolated = process.argv.includes("--isolated");
const gzip = process.argv.includes("--gzip");
const modelsDir = process.env.MODELS_DIR;
const port = Number(process.env.PORT) || 8000;
const types = { ".wasm": "application/wasm", ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".json": "application/json", ".svg": "image/svg+xml" };

createServer(async (req, res) => {
  const url = new URL(req.url, "http://x");
  let path = normalize(decodeURIComponent(url.pathname)).replace(/^(\.\.[/\\])+/, "");
  if (path.endsWith("/")) path += "index.html";
  const mirrored = modelsDir && path.startsWith("/models/");
  const file = mirrored ? join(modelsDir, path.slice("/models/".length)) : join(root, path);
  try {
    if (!file.startsWith(mirrored ? modelsDir : root) || !(await stat(file)).isFile()) throw new Error("nf");
    const headers = { "content-type": types[extname(file)] ?? "application/octet-stream", "cache-control": "no-cache" };
    if (isolated) {
      headers["cross-origin-opener-policy"] = "same-origin";
      headers["cross-origin-embedder-policy"] = "require-corp";
    }
    if (mirrored) {
      headers["content-length"] = (await stat(file)).size;
      res.writeHead(200, headers);
      createReadStream(file).pipe(res);
      return;
    }
    let body = await readFile(file);
    if (gzip && /gzip/.test(req.headers["accept-encoding"] ?? "") && body.length < 50e6) {
      body = gzipSync(body);
      headers["content-encoding"] = "gzip";
      headers["content-length"] = body.length; // like GitHub Pages: the compressed size
    }
    res.writeHead(200, headers).end(body);
  } catch {
    res.writeHead(404, { "content-type": "text/plain" }).end("not found");
  }
}).listen(port, () => console.log(`http://localhost:${port}/  (${isolated ? "cross-origin isolated" : "no COOP/COEP"})`));
