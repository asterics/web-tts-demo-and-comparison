/**
 * Inference worker: downloads + caches the model, picks the execution provider
 * (WebGPU vs WASM SIMD), and streams 80 ms PCM frames back to the main thread.
 *
 * Loaded as a module worker: `new Worker("tts.worker.js", { type: "module" })`.
 * onnxruntime-web is imported lazily from a CDN, never bundled.
 */

import {
  CACHE_NAME,
  LANGUAGES,
  MODEL_REPO,
  ORT_WASM_MODULE,
  ORT_WEBGPU_MODULE,
} from "./config.js";
import { PocketEngine, float16ToFloat32 } from "./engine.js";
import { TakeMonitor } from "./quality.js";

const post = (msg, transfer) => self.postMessage(msg, transfer ?? []);

// Macrotask yield without setTimeout's 4 ms nesting clamp.
const channel = new MessageChannel();
const nextTask = () =>
  new Promise((resolve) => {
    channel.port1.onmessage = () => resolve();
    channel.port2.postMessage(0);
  });

let ort = null; // the loaded onnxruntime-web module
let ortFlavor = null; // "wasm" | "webgpu"
let current = null; // { lang, engine, backend, threads, bench, modelBytes }
let cancelled = new Set();
let queue = Promise.resolve(); // serialise load/speak requests

/* ───────────────────────────── caching + download ───────────────────────────── */

async function openCache() {
  try {
    return await caches.open(CACHE_NAME);
  } catch {
    return null; // private windows etc.: still works, just no persistence
  }
}

async function isCached(url) {
  const cache = await openCache();
  return !!(cache && (await cache.match(url)));
}

/** Fetch with a streaming progress callback; stores the result in the Cache API. */
/** The first source that answers with a real file wins (a 200 HTML page is a SPA fallback, not a model). */
async function fetchFirst(sources) {
  let lastError;
  for (const src of sources) {
    try {
      const res = await fetch(src);
      if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${src}`);
      if ((res.headers.get("content-type") || "").includes("text/html")) throw new Error(`${src} is not a model file`);
      return res;
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError;
}

/**
 * `url` is the cache key (always the canonical Hugging Face URL); `sources` are tried in order,
 * so a self-hosted copy under ./models/ is used when present and Hugging Face is the fallback.
 */
async function fetchCached(url, onProgress, sources = [url]) {
  const cache = await openCache();
  const hit = cache && (await cache.match(url));
  if (hit) {
    const size = Number(hit.headers.get("content-length") || 0);
    onProgress?.({ loaded: 0, total: size, cached: true });
    const buf = await hit.arrayBuffer();
    onProgress?.({ loaded: buf.byteLength, total: buf.byteLength, cached: true });
    return buf;
  }
  const res = await fetchFirst(sources);
  // Content-Length is only a hint: hosts that gzip (GitHub Pages does, even for .json/.f16) report the
  // *compressed* size while the stream delivers the decompressed bytes. Start from the hint, grow if needed.
  const total = Number(res.headers.get("content-length") || 0);
  let bytes;
  if (res.body && total > 0) {
    // Preallocate once: avoids holding chunks + a concatenated copy (matters on phones).
    bytes = new Uint8Array(total);
    const reader = res.body.getReader();
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (loaded + value.byteLength > bytes.length) {
        const grown = new Uint8Array(Math.max(Math.ceil(bytes.length * 1.5), loaded + value.byteLength));
        grown.set(bytes.subarray(0, loaded));
        bytes = grown;
      }
      bytes.set(value, loaded);
      loaded += value.byteLength;
      onProgress?.({ loaded, total: Math.max(total, loaded), cached: false });
    }
    if (loaded !== bytes.length) bytes = bytes.subarray(0, loaded);
  } else {
    bytes = new Uint8Array(await res.arrayBuffer());
    onProgress?.({ loaded: bytes.byteLength, total: bytes.byteLength, cached: false });
  }
  if (cache) {
    try {
      await cache.put(url, new Response(bytes, { headers: { "content-length": String(bytes.byteLength) } }));
    } catch {
      /* quota exceeded: keep going, it will simply download again next visit */
    }
  }
  return bytes.buffer.byteLength === bytes.byteLength ? bytes.buffer : bytes.slice().buffer;
}

// Overridable per page via ?models=<base url> (e.g. a local mirror, see serve.mjs).
let localBase = "./models";
const assetKey = (lang, file) => `${MODEL_REPO}/${LANGUAGES[lang].dir}/${file}`;
const assetSources = (lang, file) => [
  new URL(`${localBase}/${LANGUAGES[lang].dir}/${file}`, self.location.href).href,
  assetKey(lang, file),
];
const modelUrl = (lang) => assetKey(lang, "model.onnx");

/* ───────────────────────────── runtime selection ───────────────────────────── */

function threadsForRuntime() {
  const isolated = self.crossOriginIsolated === true && typeof SharedArrayBuffer !== "undefined";
  return isolated ? Math.min(4, self.navigator.hardwareConcurrency || 2) : 1;
}

async function loadOrt(wantWebGpu) {
  const flavor = wantWebGpu ? "webgpu" : "wasm";
  if (ort && (ortFlavor === "webgpu" || ortFlavor === flavor)) return; // webgpu build can also run wasm
  ort = await import(wantWebGpu ? ORT_WEBGPU_MODULE : ORT_WASM_MODULE);
  ortFlavor = flavor;
  ort.env.wasm.numThreads = threadsForRuntime();
  ort.env.wasm.simd = true;
  ort.env.logLevel = "error";
}

const SOFTWARE_GPU = /swiftshader|llvmpipe|lavapipe|software|basic render/i;

/** Is there a hardware WebGPU adapter? Software adapters (SwiftShader, llvmpipe) only waste the benchmark. */
async function gpuStatus(allowSoftware = false) {
  try {
    if (!self.navigator?.gpu) return { ok: false, reason: "this browser has no WebGPU", present: false };
    const adapter = await self.navigator.gpu.requestAdapter();
    if (!adapter) return { ok: false, reason: "no WebGPU adapter", present: true };
    const i = adapter.info ?? (await adapter.requestAdapterInfo?.()) ?? {};
    const desc = [i.vendor, i.architecture, i.description].filter(Boolean).join(" ");
    if (!allowSoftware && (adapter.isFallbackAdapter || SOFTWARE_GPU.test(desc))) return { ok: false, reason: `software adapter (${desc || "fallback"})`, present: true };
    return { ok: true, present: true };
  } catch (err) {
    return { ok: false, reason: String(err?.message ?? err), present: true };
  }
}

async function deviceInfo() {
  const info = {
    userAgent: self.navigator.userAgent,
    cores: self.navigator.hardwareConcurrency || null,
    deviceMemoryGB: self.navigator.deviceMemory ?? null,
    crossOriginIsolated: self.crossOriginIsolated === true,
    webgpu: !!self.navigator.gpu,
    gpu: null,
  };
  try {
    const adapter = self.navigator.gpu && (await self.navigator.gpu.requestAdapter());
    if (adapter) {
      const i = adapter.info ?? (await adapter.requestAdapterInfo?.()) ?? {};
      info.gpu = [i.vendor, i.architecture, i.description].filter(Boolean).join(" ") || "unknown adapter";
    }
  } catch {
    /* ignore */
  }
  return info;
}

async function createEngine(provider, modelBytes, assets) {
  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: [provider],
    graphOptimizationLevel: "all",
  });
  return new PocketEngine(ort, session, assets);
}

/* ─────────────────────────────── load a language ─────────────────────────────── */

async function load({ lang, backend, allowSoftwareGpu }) {
  if (!LANGUAGES[lang]) throw new Error(`unknown language ${lang}`);
  if (current && current.lang === lang && current.requested === backend) {
    post({ type: "ready", ...summary(current), reused: true });
    return;
  }
  await disposeCurrent();

  const progress = (stage) => (p) => post({ type: "progress", stage, ...p });
  const t0 = performance.now();

  post({ type: "status", text: "Fetching model…" });
  const assets = JSON.parse(new TextDecoder().decode(await fetchCached(assetKey(lang, "assets.json"), progress("assets"), assetSources(lang, "assets.json"))));
  const modelBytes = await fetchCached(modelUrl(lang), progress("model"), assetSources(lang, "model.onnx"));
  const downloadMs = performance.now() - t0;

  post({ type: "status", text: "Loading inference runtime…" });
  const gpu = backend === "wasm" ? { ok: false, present: false } : await gpuStatus(allowSoftwareGpu);
  const gpuOk = gpu.ok;
  await loadOrt(gpuOk);
  const threads = threadsForRuntime();

  const voiceName = LANGUAGES[lang].voices.find((v) => v in assets.voices) ?? Object.keys(assets.voices)[0];
  const candidates = {}; // provider -> {engine, ms}
  if (gpu.present && !gpu.ok) candidates.webgpu = { error: gpu.reason }; // say why WebGPU was not tried

  const tryProvider = async (provider) => {
    post({ type: "status", text: `Initialising ${provider === "wasm" ? "WASM SIMD" : "WebGPU"}…` });
    try {
      const engine = await createEngine(provider, modelBytes, assets);
      post({ type: "status", text: `Benchmarking ${provider === "wasm" ? "WASM SIMD" : "WebGPU"} (3 frames)…` });
      await engine.prefillVoice(voiceName);
      const ms = await engine.benchmark(voiceName, 3);
      candidates[provider] = { engine, ms };
    } catch (err) {
      candidates[provider] = { error: String(err?.message ?? err) };
    }
  };

  // Auto = benchmark both when possible and keep the faster one.
  if (backend === "webgpu" && gpuOk) {
    await tryProvider("webgpu");
    if (!candidates.webgpu.engine) await tryProvider("wasm"); // graceful fallback
  } else if (backend === "wasm" || !gpuOk) {
    await tryProvider("wasm");
  } else {
    await tryProvider("wasm");
    await tryProvider("webgpu");
  }

  const ok = Object.entries(candidates).filter(([, c]) => c.engine);
  if (!ok.length) {
    const reasons = Object.entries(candidates).map(([k, c]) => `${k}: ${c.error}`).join("; ");
    throw new Error(`No usable execution provider (${reasons})`);
  }
  ok.sort((a, b) => a[1].ms - b[1].ms);
  const [provider, winner] = ok[0];
  for (const [, c] of ok.slice(1)) await c.engine.session.release?.();

  current = {
    lang,
    requested: backend,
    engine: winner.engine,
    provider,
    threads,
    modelBytes: modelBytes.byteLength,
    downloadMs,
    loadMs: performance.now() - t0,
    bench: Object.fromEntries(
      Object.entries(candidates).map(([k, c]) => [k, c.engine ? Math.round(c.ms * 10) / 10 : { error: c.error }]),
    ),
    voices: winner.engine.voiceNames,
  };
  post({ type: "ready", ...summary(current), device: await deviceInfo() });
}

function backendLabel(c) {
  if (c.provider === "webgpu") return "WebGPU";
  return c.threads > 1 ? "WASM-SIMD-MT" : "WASM-SIMD-ST";
}

function summary(c) {
  return {
    lang: c.lang,
    backend: backendLabel(c),
    provider: c.provider,
    threads: c.provider === "wasm" ? c.threads : null,
    bench: c.bench,
    modelBytes: c.modelBytes,
    loadMs: Math.round(c.loadMs),
    voices: c.voices,
    sampleRate: c.engine.sampleRate,
    defaults: {
      temperature: c.engine.config.temperature,
      decodeSteps: c.engine.config.sampler_decode_steps,
      maxDecodeSteps: c.engine.config.max_decode_steps,
    },
  };
}

async function disposeCurrent() {
  if (!current) return;
  try {
    await current.engine.session.release?.();
  } catch {
    /* ignore */
  }
  current = null;
}

/* ─────────────────────────────────── voices ─────────────────────────────────── */

async function ensureVoice(voice) {
  const engine = current.engine;
  if (voice.startsWith("voice:")) {
    if (!engine.hasVoice(voice)) {
      const name = voice.slice("voice:".length);
      post({ type: "status", scope: "voice", text: `Loading voice “${name}”…` });
      const url = new URL(`${localBase}/voices/${current.lang}/${name}.f16`, self.location.href).href;
      const buf = await fetchCached(url); // cached in the Cache API like the models
      engine.registerVoice(voice, float16ToFloat32(new Uint8Array(buf)));
    }
    return voice;
  }
  const name = voice.replace(/^bundle:/, "");
  if (!engine.hasVoice(name)) throw new Error(`Voice “${name}” is not available for this language`);
  return name;
}

async function prepareVoice({ voice }) {
  const t0 = performance.now();
  const id = await ensureVoice(voice);
  await current.engine.prefillVoice(id);
  post({ type: "voice-ready", voice, ms: Math.round(performance.now() - t0) });
}

/* ─────────────────────────────────── speaking ─────────────────────────────────── */

async function speak({ id, text, voice, temperature, decodeSteps, seed }) {
  const engine = current.engine;
  const received = performance.now();
  const voiceId = await ensureVoice(voice);
  await engine.prefillVoice(voiceId);
  const plan = engine.plan(text);
  post({ type: "plan", id, estSeconds: plan.estSeconds, chunks: plan.chunks.length, tokens: plan.tokenCount, voiceMs: performance.now() - received });

  const monitor = new TakeMonitor(plan.chunks.map((c) => c.tokens.length), engine.config.eos_threshold);
  let last = performance.now();
  let frames = 0;
  let audioSeconds = 0;
  let computeTotal = 0;
  for await (const f of engine.stream({ plan, voice: voiceId, temperature, decodeSteps, seed })) {
    const now = performance.now();
    const computeMs = Math.max(0.1, now - last - f.prefillMs);
    last = now;
    monitor.addFrame(f);
    frames++;
    audioSeconds += f.pcm.length / engine.sampleRate;
    computeTotal += computeMs;
    post(
      { type: "frame", id, pcm: f.pcm, frames: 1, index: frames - 1, computeMs, stepMs: f.stepMs, prefillMs: f.prefillMs, chunk: f.chunk, sinceStartMs: now - received },
      [f.pcm.buffer],
    );
    // ORT resolves run() in a microtask, so hand control back to the event loop
    // once per frame: that is how a pending "cancel" message gets observed.
    await nextTask();
    last = performance.now();
    if (cancelled.has(id)) break;
  }
  cancelled.delete(id);
  post({ type: "done", id, quality: monitor.summary(), frames, audioSeconds, computeMs: computeTotal, totalMs: performance.now() - received });
}

/* ─────────────────────────────────── plumbing ─────────────────────────────────── */

const handlers = { load, speak, "prepare-voice": prepareVoice };

self.onmessage = (event) => {
  const msg = event.data;
  if (msg.modelRepo) localBase = msg.modelRepo;
  if (msg.type === "cancel") {
    cancelled.add(msg.id);
    return;
  }
  if (msg.type === "cache-status") {
    isCached(modelUrl(msg.lang)).then((cached) => post({ type: "cache-status", lang: msg.lang, cached }));
    return;
  }
  if (msg.type === "clear-cache") {
    caches.delete(CACHE_NAME).then(() => post({ type: "cache-cleared" }));
    return;
  }
  const handler = handlers[msg.type];
  if (!handler) return;
  queue = queue
    .then(() => handler(msg))
    .catch((err) => post({ type: "error", id: msg.id, phase: msg.type, message: String(err?.message ?? err) }));
};

post({ type: "worker-alive", crossOriginIsolated: self.crossOriginIsolated === true });
