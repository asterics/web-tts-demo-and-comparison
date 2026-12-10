/**
 * ptts-wasm framework: Gradium Phonon models run by the Rust/WASM runtime `phonon-tts`
 * (https://github.com/gradium-ai/xn-ptts), vendored in vendor/phonon-tts.
 *
 * This class lives on the main thread (the package starts its own worker for the model) and speaks the
 * SAME message protocol as tts.worker.js (postMessage in, onmessage out), so main.js drives both
 * frameworks identically and the adaptive buffer, player and telemetry HUD work unchanged:
 *
 *   in : load | prepare-voice | speak | cancel | configure | cache-status | clear-cache
 *   out: progress | status | ready | voice-ready | plan | frame | done | configured | cache-status
 *        | cache-cleared | error
 *
 * Backend selection mirrors the ONNX worker: "Auto" loads the CPU build, benchmarks it (1 warm-up chunk,
 * then 3 frames), does the same on WebGPU when a hardware adapter exists, and keeps the faster one.
 */

import { CACHE_NAME, PTTS_MODELS } from "./config.js";
import { PHONON_VOICES, PHONON_VOICES_BASE } from "./phonon-voices.js";
import { AudioMonitor } from "./quality.js";

const FRAME_SAMPLES = 1920; // 80 ms @ 24 kHz
const LOAD_TIMEOUT_MS = 90_000; // a stuck WebGPU start must not hang the page
const LS_PREFIX = "ptts-loaded:";
const SOFTWARE_GPU = /swiftshader|llvmpipe|lavapipe|software|basic render/i;

const withTimeout = (promise, ms, what) =>
  Promise.race([promise, new Promise((_, reject) => setTimeout(() => reject(new Error(`${what} timed out after ${ms / 1000} s`)), ms))]);

/** Cached fetch of a small binary file (voice embeddings), tolerant of gzip'd Content-Length. */
async function fetchBytes(url) {
  let cache = null;
  try {
    cache = await caches.open(CACHE_NAME);
  } catch {
    /* private window */
  }
  const hit = cache && (await cache.match(url));
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  try {
    await cache?.put(url, new Response(bytes, { headers: { "content-length": String(bytes.byteLength) } }));
  } catch {
    /* quota */
  }
  return bytes;
}

async function gpuStatus(allowSoftware = false) {
  try {
    if (!navigator.gpu) return { ok: false, reason: "this browser has no WebGPU", present: false };
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { ok: false, reason: "no WebGPU adapter", present: true };
    const info = adapter.info ?? (await adapter.requestAdapterInfo?.()) ?? {};
    const desc = [info.vendor, info.architecture, info.description].filter(Boolean).join(" ");
    if (!allowSoftware && (adapter.isFallbackAdapter || SOFTWARE_GPU.test(desc))) return { ok: false, reason: `software adapter (${desc || "fallback"})`, desc, present: true };
    return { ok: true, desc: desc || "adapter", present: true };
  } catch (err) {
    return { ok: false, reason: String(err?.message ?? err), present: true };
  }
}

export class PhononEngine {
  constructor() {
    this.onmessage = null;
    this.mod = null; // the phonon-tts module, imported on first load
    this.tts = null;
    this.current = null; // {key, model, lang, device, pace, spec, local, added:Set, modelBytes}
    this.queue = Promise.resolve();
    this.controllers = new Map();
    this.localBase = "./models";
  }

  emit(data) {
    this.onmessage?.({ data });
  }

  /** Same entry point as Worker.postMessage. */
  postMessage(msg) {
    if (msg.modelRepo) this.localBase = msg.modelRepo;
    if (msg.type === "cancel") return this.controllers.get(msg.id)?.abort();
    if (msg.type === "cache-status") return void this.cacheStatus(msg);
    if (msg.type === "clear-cache") return void this.clearCache();
    const handler = { load: this.load, "prepare-voice": this.prepareVoice, speak: this.speak, configure: this.configure }[msg.type];
    if (!handler) return;
    this.queue = this.queue
      .then(() => handler.call(this, msg))
      .catch((err) => this.emit({ type: "error", id: msg.id, phase: msg.type, message: String(err?.message ?? err) }));
  }

  /* ───────────────────────────── model files ───────────────────────────── */

  localUrl(model, file) {
    return new URL(`${this.localBase}/phonon/${model}/${file}`, location.href).href;
  }

  async localAvailable(model) {
    try {
      const res = await fetch(this.localUrl(model, "config.json"), { method: "HEAD" });
      return res.ok && !(res.headers.get("content-type") || "").includes("text/html");
    } catch {
      return false;
    }
  }

  /** Builds the package's ModelSpec: local files first, Hugging Face for the public model. */
  async buildSpec(model) {
    const def = PTTS_MODELS[model];
    if (!def) throw new Error(`unknown model ${model}`);
    const local = await this.localAvailable(model);
    if (!local && def.gated) {
      throw new Error(`${def.label} is gated (${def.license}): download it with ./download-phonon.sh into models/phonon/${model}/ (see models/README.md)`);
    }
    const at = (file) => (local ? this.localUrl(model, file) : `https://huggingface.co/${def.repo}/resolve/${def.sha}/${file}`);
    return {
      local,
      spec: {
        weights: { q8: at("model.q8.gguf") },
        tokenizer: at("tokenizer.json"),
        config: at("config.json"),
        voices: { default: at("default-voice.safetensors") },
        defaultVoice: "default",
      },
    };
  }

  async cacheStatus({ key, model }) {
    const local = await this.localAvailable(model);
    const cached = local || localStorage.getItem(LS_PREFIX + model) === "1";
    const def = PTTS_MODELS[model];
    // Gated models cannot be fetched by the page: say what to do instead of "not downloaded yet".
    const note = !cached && def?.gated ? `${def.label} is gated (${def.license}). Download it with ./download-phonon.sh into models/phonon/${model}/ (see models/README.md).` : undefined;
    this.emit({ type: "cache-status", key, cached, note });
  }

  async clearCache() {
    try {
      await (this.mod ??= await import("./vendor/phonon-tts/index.js")).clearCache();
    } catch {
      /* nothing cached */
    }
    for (const model of Object.keys(PTTS_MODELS)) localStorage.removeItem(LS_PREFIX + model);
    this.emit({ type: "cache-cleared" });
  }

  /* ───────────────────────────── loading + backend benchmark ───────────────────────────── */

  loadInstance(spec, lang, device, pace, cache, onProgress) {
    return withTimeout(
      this.mod.PhononTTS.load({
        lang,
        model: spec,
        quant: "q8",
        device,
        threads: "auto",
        cache,
        conditions: pace ? { duration_delta: pace } : undefined,
        onProgress,
      }),
      LOAD_TIMEOUT_MS,
      `Loading on ${device}`,
    );
  }

  /** ms per 80 ms frame: one warm-up chunk (untimed), then at least 3 frames. */
  async benchmark(tts) {
    const controller = new AbortController();
    const speech = tts.stream("Hello there, this is a speed test.", { temperature: 0.3, seed: 1, signal: controller.signal });
    const t0 = performance.now();
    let last = t0;
    let k = 0;
    let ms = 0;
    let frames = 0;
    try {
      for await (const pcm of speech) {
        const now = performance.now();
        if (k++ > 0) {
          ms += now - last;
          frames += pcm.length / FRAME_SAMPLES;
        }
        last = now;
        if (frames >= 3 || now - t0 > 20_000) break;
      }
    } finally {
      controller.abort();
      await speech.done.catch(() => {});
    }
    if (!frames) throw new Error("benchmark produced no audio");
    return ms / frames;
  }

  async load({ key, model, lang, backend, pace = 0, allowSoftwareGpu }) {
    this.mod ??= await import("./vendor/phonon-tts/index.js");
    await this.disposeCurrent();
    const t0 = performance.now();
    const { spec, local } = await this.buildSpec(model);
    let modelBytes = 0;
    const onProgress = (p) => {
      if (p.file !== "weights") return;
      modelBytes = p.total ?? p.loaded;
      this.emit({ type: "progress", stage: "model", loaded: p.loaded, total: p.total ?? 0, cached: p.cached });
    };

    this.emit({ type: "status", text: "Loading ptts-wasm runtime…" });
    const gpu = backend === "wasm" ? { ok: false, present: false, reason: "not requested" } : await gpuStatus(allowSoftwareGpu);
    const candidates = {}; // device -> {tts, ms} | {error}
    const tryDevice = async (device) => {
      const label = device === "cpu" ? "WASM SIMD" : "WebGPU";
      try {
        this.emit({ type: "status", text: `Initialising ${label}…` });
        const tts = await this.loadInstance(spec, lang, device, pace, !local, onProgress);
        this.emit({ type: "status", text: `Benchmarking ${label} (3 frames)…` });
        candidates[device] = { tts, ms: await this.benchmark(tts) };
      } catch (err) {
        candidates[device] = { error: String(err?.message ?? err) };
      }
    };
    if (backend === "webgpu") {
      if (gpu.ok) await tryDevice("webgpu");
      else candidates.webgpu = { error: gpu.reason };
      if (!candidates.webgpu?.tts) await tryDevice("cpu"); // graceful fallback
    } else if (backend === "wasm" || !gpu.ok) {
      if (backend !== "wasm" && gpu.present) candidates.webgpu = { error: gpu.reason }; // say why WebGPU was not tried
      await tryDevice("cpu");
    } else {
      await tryDevice("cpu");
      await tryDevice("webgpu");
    }

    const ok = Object.entries(candidates).filter(([, c]) => c.tts);
    if (!ok.length) throw new Error(`No usable device (${Object.entries(candidates).map(([d, c]) => `${d}: ${c.error}`).join("; ")})`);
    ok.sort((a, b) => a[1].ms - b[1].ms);
    const [device, winner] = ok[0];
    for (const [, c] of ok.slice(1)) c.tts.dispose();
    this.tts = winner.tts;

    this.current = { key, model, lang, device, pace, spec, local, modelBytes, added: new Set(), requested: backend };
    localStorage.setItem(LS_PREFIX + model, "1");
    const threads = this.tts.threads;
    this.emit({
      type: "ready",
      framework: "ptts",
      key,
      lang,
      model,
      backend: device === "webgpu" ? "WebGPU" : threads > 1 ? "WASM-SIMD-MT" : "WASM-SIMD-ST",
      provider: device === "webgpu" ? "webgpu" : "wasm",
      threads: device === "cpu" ? threads : null,
      notes: device === "cpu" ? `threads: ${this.tts.threadsReason}` : this.tts.deviceReason,
      bench: Object.fromEntries(
        Object.entries(candidates).map(([d, c]) => [d === "cpu" ? "wasm" : "webgpu", c.tts ? Math.round(c.ms * 10) / 10 : { error: c.error }]),
      ),
      modelBytes,
      loadMs: Math.round(performance.now() - t0),
      sampleRate: this.tts.sampleRate,
      pace,
      defaults: { temperature: 0.3, decodeSteps: 1, maxDecodeSteps: 1, pace: 0 },
      device: await this.deviceInfo(gpu),
    });
  }

  async deviceInfo(gpu) {
    return {
      userAgent: navigator.userAgent,
      cores: navigator.hardwareConcurrency || null,
      deviceMemoryGB: navigator.deviceMemory ?? null,
      crossOriginIsolated: self.crossOriginIsolated === true,
      webgpu: !!navigator.gpu,
      gpu: gpu?.desc ?? null,
      webgpuNote: gpu && !gpu.ok ? gpu.reason : null,
    };
  }

  async disposeCurrent() {
    try {
      this.tts?.dispose();
    } catch {
      /* ignore */
    }
    this.tts = null;
    this.current = null;
  }

  /** The pace is a load-time condition of the checkpoint: reload on the same device, no new benchmark. */
  async configure({ pace }) {
    const c = this.current;
    if (!c || c.pace === pace) return this.emit({ type: "configured", pace });
    this.emit({ type: "status", scope: "voice", text: "Applying speaking pace…" });
    this.tts.dispose();
    this.tts = await this.loadInstance(c.spec, c.lang, c.device, pace, !c.local);
    c.pace = pace;
    c.added = new Set();
    this.emit({ type: "configured", pace });
  }

  /* ───────────────────────────── voices ───────────────────────────── */

  async ensureVoice(voice) {
    const id = voice.replace(/^ptts:/, "");
    if (id === "default") return "default";
    const c = this.current;
    if (!c.added.has(id)) {
      const info = PHONON_VOICES.find((v) => v[0] === id);
      if (!info) throw new Error(`unknown voice ${id}`);
      this.emit({ type: "status", scope: "voice", text: `Loading voice “${info[1]}”…` });
      await this.tts.addVoice(id, await fetchBytes(`${PHONON_VOICES_BASE}/voices/${id}.safetensors`));
      c.added.add(id);
    }
    return id;
  }

  async prepareVoice({ voice }) {
    const t0 = performance.now();
    await this.ensureVoice(voice);
    this.emit({ type: "voice-ready", voice, ms: Math.round(performance.now() - t0) });
  }

  /* ───────────────────────────── speaking ───────────────────────────── */

  async speak({ id, text, voice, temperature, seed }) {
    const tts = this.tts;
    const received = performance.now();
    const voiceId = await this.ensureVoice(voice);
    const words = text.trim().split(/\s+/).length;
    // No token counts from the package: ~2.5 words per second of speech for the adaptive buffer.
    this.emit({ type: "plan", id, estSeconds: words * 0.4, chunks: null, tokens: words, voiceMs: performance.now() - received });

    const monitor = new AudioMonitor(words);
    const controller = new AbortController();
    this.controllers.set(id, controller);
    const speech = tts.stream(text, { voice: voiceId, temperature, seed: seed ?? Math.floor(Math.random() * 2 ** 32), signal: controller.signal });
    let last = performance.now();
    let chunks = 0;
    let frames = 0;
    const recent = []; // per-frame gaps, to spot sentence-prompt stalls
    try {
      for await (const pcm of speech) {
        const now = performance.now();
        const n = Math.max(1, Math.round(pcm.length / FRAME_SAMPLES));
        const perFrame = (now - last) / n;
        last = now;
        // The first chunk's gap contains the text prompt, so it gives no speed sample. Later gaps that are
        // >3x the running median are the next sentence's prompt, not generation speed: clamp them.
        let computeMs = null;
        if (chunks > 0) {
          const median = recent.length ? [...recent].sort((a, b) => a - b)[recent.length >> 1] : perFrame;
          computeMs = recent.length >= 5 && perFrame > 3 * median ? median : perFrame;
          recent.push(computeMs);
          if (recent.length > 15) recent.shift();
        }
        monitor.addPcm(pcm);
        frames += n;
        this.emit({ type: "frame", id, pcm, frames: n, computeMs, chunk: 0, index: chunks, sinceStartMs: now - received });
        chunks++;
      }
    } finally {
      this.controllers.delete(id);
    }
    const stats = await speech.done.catch(() => null);
    this.emit({
      type: "done",
      id,
      quality: monitor.summary(),
      frames,
      audioSeconds: frames * 0.08,
      computeMs: stats?.stepMs ? stats.stepMs.avg * frames : 0,
      totalMs: stats?.totalMs ?? performance.now() - received,
      stats,
    });
  }
}
