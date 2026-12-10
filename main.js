/**
 * UI + orchestration. Tiny on purpose: the heavy lifting (ONNX runtime, model
 * download, inference) happens in tts.worker.js, started lazily after first paint.
 */

import { EXTRA_VOICES, FRAMEWORKS, LANGUAGES, PRESETS, PTTS_MODELS, PTTS_PACE, VOICE_DEFAULTS } from "./config.js";
import { PHONON_VOICES } from "./phonon-voices.js";
import { PhononEngine } from "./phonon-engine.js";
import { AdaptiveBuffer, FRAME_SECONDS } from "./jitter.js";
import { StreamPlayer } from "./audio-player.js";

const $ = (id) => document.getElementById(id);
const el = Object.fromEntries(
  [
    "framework", "lang", "model", "voice", "backend", "pace", "paceOut", "paceRow", "stepsRow", "rateNote", "text", "loadBtn", "speakBtn", "stopBtn", "copyBtn", "clearBtn",
    "modelStatus", "progress", "benchLine", "runStatus",
    "chipBackend", "chipDevice", "chipIso",
    "mTtfa", "mTtfaSplit", "mSpeed", "mRtf", "mRuntime", "mRuntimeSub", "bufBar", "mBuf", "mUnder",
    "policy", "temp", "tempOut", "tempWarn", "mQuality", "mQualitySub", "steps", "stepsOut", "seed", "resetParams", "mBinit", "mBinitSub", "mMem", "mMemSub", "mLast",
  ].map((id) => [id, $(id)]),
);

const state = {
  worker: null, // the ONNX worker (pocket-tts framework)
  ptts: null, // the PhononEngine (ptts-wasm framework)
  ready: false,
  loading: false,
  loadedKey: null, // framework:model:language of the loaded model
  loadedPace: 0,
  runtime: null, // last "ready" message from the worker
  device: null,
  cached: {}, // model key -> bool
  seq: 0,
  run: null,
  lastRun: null,
  pendingSpeak: false,
  presetKind: "short",
};

const modelRepo = new URLSearchParams(location.search).get("models") || undefined;
/** Debug: ?softwaregpu=1 lets software WebGPU adapters take part in the benchmark. */
const allowSoftwareGpu = new URLSearchParams(location.search).has("softwaregpu");

const fmtMs = (ms) => (ms == null ? "—" : ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
const fmtMB = (bytes) => `${(bytes / 1048576).toFixed(0)} MB`;
const setStatus = (s) => (el.runStatus.textContent = s);

const fw = () => el.framework.value;
/** Identifies the loaded model: framework, model and (for ptts) the text language. */
const modelKey = () => (fw() === "ptts" ? `ptts:${el.model.value}:${el.lang.value}` : `pocket:${el.lang.value}`);
const keyOf = (m) => m.key ?? (m.lang ? `pocket:${m.lang}` : null);
const modelLabel = () => (fw() === "ptts" ? PTTS_MODELS[el.model.value]?.label : LANGUAGES[el.lang.value].label);
const modelSizeMB = () => (fw() === "ptts" ? PTTS_MODELS[el.model.value]?.sizeMB : LANGUAGES[el.lang.value].sizeMB);

/** The engine of the selected framework; both speak the same message protocol. */
function engine() {
  if (fw() === "ptts") {
    if (!state.ptts) {
      state.ptts = new PhononEngine();
      state.ptts.onmessage = (e) => onWorkerMessage(e.data);
    }
    return state.ptts;
  }
  startWorker();
  return state.worker;
}

/* ───────────────────────────── audio output ───────────────────────────── */

const player = new StreamPlayer({
  onStats: onPlayerStats,
  onFirstAudio: onFirstAudio,
  onUnderrun: (n) => {
    el.mUnder.textContent = n;
    el.mUnder.className = "bad";
    setStatus(`Buffer underrun #${n}: re-buffering 3 frames…`);
  },
  onEnded: onPlaybackEnded,
});

/* ───────────────────────────── setup UI ───────────────────────────── */

function fillFrameworks() {
  for (const [id, f] of Object.entries(FRAMEWORKS)) el.framework.add(new Option(f.label, id));
}

/** ptts-wasm only has models for the languages of PTTS_MODELS. */
function fillLanguages() {
  const previous = el.lang.value;
  const supported = fw() === "ptts" ? new Set(Object.values(PTTS_MODELS).flatMap((x) => x.langs)) : null;
  el.lang.innerHTML = "";
  for (const [code, l] of Object.entries(LANGUAGES)) if (!supported || supported.has(code)) el.lang.add(new Option(l.label, code));
  el.lang.value = [...el.lang.options].some((o) => o.value === previous) ? previous : "en";
}

function fillModels() {
  el.model.innerHTML = "";
  if (fw() === "ptts") {
    for (const [id, x] of Object.entries(PTTS_MODELS)) {
      if (x.langs.includes(el.lang.value)) el.model.add(new Option(`${x.label} · ${x.sizeMB} MB · ${x.license}`, id));
    }
    markGatedModels();
  } else {
    el.model.add(new Option(`Pocket TTS 100M · ${LANGUAGES[el.lang.value].sizeMB} MB int8 · CC BY 4.0`, "pocket"));
  }
}

/** Gated Phonon models only work when their files were downloaded into models/phonon/<id>/. */
async function markGatedModels() {
  for (const opt of el.model.options) {
    const x = PTTS_MODELS[opt.value];
    if (!x?.gated) continue;
    try {
      const url = new URL(`${modelRepo ?? "./models"}/phonon/${opt.value}/config.json`, location.href);
      const r = await fetch(url, { method: "HEAD" });
      if (!r.ok || (r.headers.get("content-type") || "").includes("text/html")) throw new Error("missing");
    } catch {
      if (!opt.text.includes("download required")) opt.text += " · download required";
    }
  }
}

function fillVoices(resetVoice = true) {
  const lang = LANGUAGES[el.lang.value];
  const previous = el.voice.value;
  el.voice.innerHTML = "";
  if (fw() === "ptts") {
    const g0 = document.createElement("optgroup");
    g0.label = "Model default";
    g0.append(new Option("default voice of the model", "ptts:default"));
    el.voice.append(g0);
    const g1 = document.createElement("optgroup");
    g1.label = `Gradium voices · ${el.lang.value} (~0.25 MB each)`;
    for (const [id, name, language, locale, gender, age] of PHONON_VOICES) {
      if (language !== el.lang.value) continue;
      g1.append(new Option(`${name} — ${[gender === "F" ? "female" : gender === "M" ? "male" : "", age, locale].filter(Boolean).join(", ")}`, `ptts:${id}`));
    }
    el.voice.append(g1);
    el.voice.value = resetVoice || ![...el.voice.options].some((o) => o.value === previous) ? "ptts:default" : previous;
    return;
  }
  const g1 = document.createElement("optgroup");
  g1.label = "Voices for this language";
  for (const v of lang.voices) g1.append(new Option(v, `bundle:${v}`));
  el.voice.append(g1);
  const g2 = document.createElement("optgroup");
  g2.label = "More voices, encoded for this language (~0.25 MB each)";
  for (const [name, info] of Object.entries(EXTRA_VOICES)) {
    if (lang.voices.includes(name)) continue; // already built in
    const nc = info.license.includes("NC") ? " · non-commercial" : "";
    g2.append(new Option(`${name.replaceAll("_", " ")} (${info.credit}${nc})`, `voice:${name}`));
  }
  el.voice.append(g2);
  const preferred = `bundle:${lang.defaultVoice}`;
  if (resetVoice && [...el.voice.options].some((o) => o.value === preferred)) el.voice.value = preferred;
  else if ([...el.voice.options].some((o) => o.value === previous)) el.voice.value = previous;
}

/** Shows the controls of the selected framework (pace is a Phonon condition, decode steps a Pocket TTS knob). */
function syncFrameworkUi() {
  const ptts = fw() === "ptts";
  el.paceRow.hidden = !ptts;
  el.stepsRow.hidden = ptts;
  el.rateNote.hidden = ptts;
}

function setPreset(kind) {
  state.presetKind = kind;
  el.text.value = PRESETS[el.lang.value][kind];
}

function updateLoadButton() {
  const key = modelKey();
  el.loadBtn.hidden = state.ready && state.loadedKey === key;
  el.loadBtn.disabled = state.loading;
  el.loadBtn.textContent = state.cached[key] ? "Load model (cached)" : `Download model (${modelSizeMB()} MB)`;
}

function updateButtons() {
  const running = !!state.run && !state.run.finished;
  el.speakBtn.disabled = running || state.loading;
  el.stopBtn.disabled = !running;
}

/* ───────────────────────────── worker ───────────────────────────── */

function startWorker() {
  if (state.worker) return;
  try {
    state.worker = new Worker(new URL("./tts.worker.js", import.meta.url), { type: "module" });
  } catch (err) {
    el.modelStatus.textContent = "This browser cannot run module workers.";
    return;
  }
  state.worker.onmessage = (e) => onWorkerMessage(e.data);
  state.worker.onerror = (e) => {
    el.modelStatus.textContent = `Worker error: ${e.message || "failed to start"}`;
    state.loading = false;
    updateLoadButton();
    updateButtons();
  };
  state.worker.postMessage({ type: "cache-status", lang: el.lang.value, modelRepo });
}

function requestCacheStatus() {
  engine().postMessage({ type: "cache-status", key: modelKey(), lang: el.lang.value, model: el.model.value, modelRepo });
}

function loadModel() {
  if (state.loading) return;
  const target = engine();
  state.loading = true;
  state.ready = false;
  el.progress.hidden = false;
  el.progress.value = 0;
  el.benchLine.textContent = "";
  el.modelStatus.textContent = state.cached[modelKey()] ? "Loading model from cache…" : "Downloading model…";
  updateLoadButton();
  updateButtons();
  target.postMessage({ type: "load", key: modelKey(), lang: el.lang.value, model: el.model.value, backend: el.backend.value, pace: Number(el.pace.value), modelRepo, allowSoftwareGpu });
}

function onWorkerMessage(m) {
  switch (m.type) {
    case "worker-alive":
      el.chipIso.textContent = m.crossOriginIsolated ? "Isolation: ✔ threads possible" : "Isolation: ✖ single thread";
      el.chipIso.classList.toggle("on", m.crossOriginIsolated);
      break;
    case "cache-status": {
      const key = keyOf(m);
      state.cached[key] = m.cached;
      updateLoadButton();
      if (key !== modelKey()) break;
      // Repeat visit: weights are already on disk, so starting is instant and free.
      if (m.cached && !state.ready && !state.loading) loadModel();
      else if (!m.cached && !state.loading) {
        el.modelStatus.textContent = m.note ?? `Model not downloaded yet (${modelSizeMB()} MB, cached for next time).`;
      }
      break;
    }
    case "progress":
      if (m.stage !== "model") break;
      if (m.cached) el.modelStatus.textContent = "Loading model from cache…";
      else el.modelStatus.textContent = `Downloading model… ${fmtMB(m.loaded)} / ${m.total ? fmtMB(m.total) : "?"}`;
      el.progress.value = m.total ? m.loaded / m.total : 0;
      el.progress.hidden = false;
      break;
    case "status":
      if (m.scope === "voice") {
        // Voice loading is part of a run, not of model loading: keep the model line untouched.
        if (!state.run || state.run.finished) setStatus(m.text);
        break;
      }
      el.modelStatus.textContent = m.text;
      if (m.text.startsWith("Initialising") || m.text.startsWith("Benchmarking")) el.progress.removeAttribute("value");
      break;
    case "ready":
      onReady(m);
      break;
    case "voice-ready":
      if (!state.run || state.run.finished) setStatus("Ready. Tap Speak.");
      break;
    case "plan":
      onPlan(m);
      break;
    case "frame":
      onFrame(m);
      break;
    case "done":
      onGenerationDone(m);
      break;
    case "configured":
      state.loadedPace = m.pace;
      if (state.pendingSpeak) {
        state.pendingSpeak = false;
        startRun(performance.now());
      }
      break;
    case "cache-cleared":
      state.cached = {};
      state.ready = false;
      state.loadedKey = null;
      el.modelStatus.textContent = "Cache cleared.";
      updateLoadButton();
      break;
    case "error":
      onError(m);
      break;
  }
}

function onReady(m) {
  state.loading = false;
  state.runtime = m;
  if (m.device) state.device = m.device;
  if (keyOf(m) !== modelKey()) return loadModel(); // user switched model/framework meanwhile
  state.ready = true;
  state.loadedKey = keyOf(m);
  state.loadedPace = m.pace ?? 0;
  state.cached[state.loadedKey] = true;
  el.progress.hidden = true;
  el.progress.value = 1;

  const runtimeText = m.provider === "webgpu" ? "WebGPU" : `WASM (Threads: ${m.threads})`;
  el.modelStatus.textContent = `Model ready · ${modelLabel()} · ${m.backend} · loaded in ${fmtMs(m.loadMs)}`;
  el.mRuntime.textContent = runtimeText;
  el.mRuntimeSub.textContent = [m.backend, m.notes].filter(Boolean).join(" · ");
  el.chipBackend.textContent = `Backend: ${fw() === "ptts" ? "ptts-wasm" : "pocket-tts"} · ${m.backend}`;
  el.chipBackend.classList.add("on");
  const b = m.bench || {};
  const fmtBench = (k, label) => (k in b ? `${label} ${typeof b[k] === "number" ? `${b[k]} ms/frame` : `unavailable (${String(b[k].error).slice(0, 70)})`}` : null);
  const parts = [fmtBench("wasm", "WASM"), fmtBench("webgpu", "WebGPU")].filter(Boolean);
  el.benchLine.textContent = `Warm-up benchmark (3 frames, budget 80 ms): ${parts.join(" · ")} → using ${m.backend}.`;
  renderDevice();
  state.modelDefaults = m.defaults;
  applyDefaults();
  updateLoadButton();
  updateButtons();
  engine().postMessage({ type: "prepare-voice", voice: el.voice.value });

  if (state.pendingSpeak) {
    state.pendingSpeak = false;
    proceedToRun(performance.now());
  } else setStatus("Ready. Tap Speak.");
}

/** Model defaults (per language) overridden by the measured-best values for the selected voice. */
function currentDefaults() {
  const base = state.modelDefaults ?? { temperature: 0.3, decodeSteps: 1, maxDecodeSteps: 4 };
  if (fw() === "ptts") return { temperature: 0.3, decodeSteps: 1, maxDecodeSteps: 1, seed: LANGUAGES[el.lang.value].defaultSeed, pace: PTTS_PACE.default };
  return { ...base, seed: LANGUAGES[el.lang.value].defaultSeed, ...VOICE_DEFAULTS[`${el.lang.value}/${el.voice.value}`] };
}

/** Sliders follow the defaults of the selected language and voice until the user touches them. */
function applyDefaults(force = false) {
  const d = currentDefaults();
  el.steps.max = d.maxDecodeSteps;
  if (force || !state.paramsTouched) {
    el.temp.value = d.temperature;
    el.steps.value = d.decodeSteps;
  }
  if (force || !state.paceTouched) el.pace.value = d.pace ?? PTTS_PACE.default;
  if (force || !state.seedTouched) el.seed.value = d.seed;
  syncParamLabels();
}

function syncParamLabels() {
  const t = Number(el.temp.value);
  el.tempOut.textContent = t.toFixed(2);
  el.stepsOut.textContent = el.steps.value;
  el.paceOut.textContent = (Number(el.pace.value) >= 0 ? "+" : "") + Number(el.pace.value).toFixed(2);
  el.tempWarn.textContent = t < 0.2 ? "Below ~0.2 these models often never finish the sentence (see Take quality)." : "";
}

function showQuality(run, quality) {
  if (!quality || run.stopped) return;
  run.quality = quality;
  if (quality.ok) {
    el.mQuality.textContent = "✔ complete";
    el.mQuality.className = "v good";
    el.mQualitySub.textContent = quality.audioOnly ? "Audio present, not silent, plausible length (this framework has no end-of-speech signal: audio-only check)." : "End-of-speech detected and enough audio for the text.";
  } else {
    el.mQuality.textContent = "⚠ incomplete";
    el.mQuality.className = "v bad";
    el.mQualitySub.textContent = `${quality.problems.join("; ")}. Try another seed or the default temperature.`;
  }
}

function renderDevice() {
  const d = state.device;
  const iso = d ? d.crossOriginIsolated : self.crossOriginIsolated;
  const cores = d?.cores ?? navigator.hardwareConcurrency;
  const bits = [`${cores ?? "?"} cores`];
  if (d?.deviceMemoryGB) bits.push(`${d.deviceMemoryGB} GB RAM`);
  bits.push(d?.gpu ? `GPU: ${d.gpu}` : d?.webgpu ? "WebGPU" : "no WebGPU");
  el.chipDevice.textContent = `Device: ${bits.join(" · ")}`;
  el.chipDevice.title = navigator.userAgent;
  el.chipIso.textContent = iso ? "Isolation: ✔ threads possible" : "Isolation: ✖ single thread";
  el.chipIso.classList.toggle("on", !!iso);
}

function onError(m) {
  console.error(m);
  if (m.phase === "load") {
    state.loading = false;
    state.ready = false;
    el.progress.hidden = true;
    el.modelStatus.textContent = `Load failed: ${m.message}`;
    updateLoadButton();
  } else if (m.phase === "prepare-voice") {
    setStatus(`Voice error: ${m.message}`);
  } else {
    // finishRun(message) shows the message instead of "Done", so the error stays visible.
    if (state.run && !state.run.finished) finishRun(`Error: ${m.message}`);
    else setStatus(`Error: ${m.message}`);
  }
  updateButtons();
}

/* ───────────────────────────── speaking ───────────────────────────── */

function speak() {
  // Everything audio-related that needs a user gesture happens synchronously, first.
  const tap = performance.now();
  const audioReady = player.unlock();
  if (!state.ready || state.loadedKey !== modelKey()) {
    state.pendingSpeak = true;
    loadModel();
    return;
  }
  proceedToRun(tap, audioReady);
}

/** ptts: the speaking pace is a load-time condition, so a changed pace reloads the model (about 1 s) first. */
function proceedToRun(tap, audioReady = player.unlock()) {
  const pace = Number(el.pace.value);
  if (fw() === "ptts" && pace !== state.loadedPace) {
    state.pendingSpeak = true;
    setStatus("Applying speaking pace…");
    engine().postMessage({ type: "configure", pace });
    return;
  }
  startRun(tap, audioReady);
}

function startRun(tap, audioReady = player.unlock()) {
  const text = el.text.value.trim();
  if (!text) return setStatus("Please enter some text.");
  const run = {
    id: ++state.seq,
    tap,
    text,
    voice: el.voice.value,
    framework: fw(),
    model: el.model.value,
    ab: null,
    started: false,
    wantStart: false,
    audioReady: false,
    early: [],
    firstFrameAt: null,
    startAt: null,
    ttfaMs: null,
    inferenceMs: null,
    holdMs: null,
    frames: 0,
    generatedS: 0,
    estS: 0,
    underruns: 0,
    genDone: false,
    finished: false,
    stopped: false,
    measuredMs: 0,
    measuredFrames: 0,
    rtfLast: null,
  };
  state.run = run;
  resetHud();
  setStatus("Generating…");
  updateButtons();

  audioReady.then(() => {
    if (state.run !== run) return;
    player.begin();
    run.audioReady = true;
    run.early.forEach((pcm) => player.push(pcm));
    run.early = [];
    if (run.wantStart) player.start();
    if (run.genDone) player.end();
  });
  const seed = el.seed.value.trim() === "" ? undefined : Number(el.seed.value) >>> 0;
  run.params = { bufferPolicy: el.policy.value, temperature: Number(el.temp.value), seed: seed ?? "random", ...(fw() === "ptts" ? { pace: Number(el.pace.value) } : { decodeSteps: Number(el.steps.value) }) };
  engine().postMessage({ type: "speak", id: run.id, text, voice: run.voice, temperature: run.params.temperature, decodeSteps: run.params.decodeSteps, seed });
}

function resetHud() {
  el.mTtfa.textContent = "…";
  el.mTtfaSplit.textContent = "inference — + buffer hold —";
  el.mSpeed.textContent = "—";
  el.mSpeed.className = "v";
  el.mRtf.textContent = "RTF —";
  el.mBinit.textContent = "—";
  el.mBinitSub.textContent = "target before start";
  el.mUnder.textContent = "0";
  el.mUnder.className = "";
  el.mQuality.textContent = "…";
  el.mQuality.className = "v";
  el.mQualitySub.textContent = "Checking when the take finishes…";
  setBar(0, 0, 1);
  el.mBuf.firstChild.textContent = "queued 0.00 s · played 0.00 s · underruns ";
}

function onPlan(m) {
  const run = state.run;
  if (!run || m.id !== run.id) return;
  run.estS = m.estSeconds;
  run.ab = new AdaptiveBuffer(m.estSeconds, el.policy.value);
  setStatus(`Generating… ${m.chunks ? `${m.chunks} chunk${m.chunks > 1 ? "s" : ""}, ` : ""}~${m.estSeconds.toFixed(1)} s of speech expected`);
}

function onFrame(m) {
  const run = state.run;
  if (!run || m.id !== run.id || run.stopped) return;
  const now = performance.now();
  if (run.firstFrameAt === null) {
    run.firstFrameAt = now;
    run.inferenceMs = now - run.tap;
    el.mTtfa.textContent = `${fmtMs(run.inferenceMs)} …`;
  }
  const n = m.frames ?? 1; // WebGPU chunks carry 1, 2, 4 or 8 frames
  run.frames += n;
  run.generatedS += n * FRAME_SECONDS;
  if (m.computeMs != null) {
    run.measuredMs += m.computeMs * n;
    run.measuredFrames += n;
    run.rtfLast = m.computeMs / 1000 / FRAME_SECONDS;
  }
  const ab = run.ab ?? (run.ab = new AdaptiveBuffer(run.estS || 8, el.policy.value));
  ab.addFrame(m.computeMs, n);

  if (run.audioReady) player.push(m.pcm);
  else run.early.push(m.pcm);

  if (ab.rtf !== null) {
    const speed = 1 / ab.rtf;
    el.mSpeed.textContent = `${speed.toFixed(1)}× realtime`;
    el.mSpeed.className = `v ${speed >= 1.3 ? "good" : speed >= 1 ? "warn" : "bad"}`;
    el.mRtf.textContent = `RTF ${ab.rtf.toFixed(2)} (avg) · ${run.rtfLast.toFixed(2)} (last)`;
  }
  maybeStart(run, false);
}

function maybeStart(run, generationDone) {
  if (run.started || !run.ab.shouldStart(generationDone)) return;
  run.started = true;
  run.startAt = performance.now();
  run.holdMs = run.startAt - run.firstFrameAt;
  const target = run.ab.targetSeconds;
  const path = run.ab.rtf <= 0.85 ? "fast path" : "slow path";
  el.mBinit.textContent = target != null ? `${target.toFixed(2)} s` : "flush";
  el.mBinitSub.textContent = `${path} · RTF ${run.ab.rtf.toFixed(2)} at start`;
  if (run.audioReady) player.start();
  else run.wantStart = true;
}

function onGenerationDone(m) {
  const run = state.run;
  if (!run || m.id !== run.id) return;
  run.genDone = true;
  run.audioSeconds = m.audioSeconds;
  run.genTotalMs = m.totalMs;
  showQuality(run, m.quality);
  if (run.ab && run.frames) maybeStart(run, true);
  if (run.audioReady) player.end();
  if (!run.frames) finishRun("No audio was produced.");
  else setStatus("Generation finished, playing the rest of the buffer…");
}

function onFirstAudio(outputLatencyMs) {
  const run = state.run;
  if (!run || run.ttfaMs !== null) return;
  run.ttfaMs = performance.now() - run.tap + (outputLatencyMs || 0);
  const out = run.ttfaMs - run.inferenceMs - run.holdMs;
  el.mTtfa.textContent = fmtMs(run.ttfaMs);
  el.mTtfaSplit.textContent = `inference ${fmtMs(run.inferenceMs)} + buffer hold ${fmtMs(run.holdMs)} + audio out ${fmtMs(Math.max(0, out))}`;
  setStatus("Playing…");
}

function onPlayerStats(s) {
  const run = state.run;
  if (!run || run.finished) return;
  const total = Math.max(run.estS, run.generatedS, s.played + s.queued, 1);
  setBar(s.played, s.queued, total);
  el.mBuf.firstChild.textContent = `queued ${s.queued.toFixed(2)} s · played ${s.played.toFixed(2)} s · underruns `;
  el.mUnder.textContent = s.underruns;
  el.mUnder.className = s.underruns ? "bad" : "";
  run.underruns = s.underruns;
  if (s.state === "playing" && /re-buffering/.test(el.runStatus.textContent)) setStatus("Playing…");
}

function setBar(played, queued, total) {
  const bar = el.bufBar;
  bar.querySelector(".played").style.width = `${Math.min(100, (played / total) * 100)}%`;
  bar.querySelector(".queued").style.width = `${Math.min(100, (queued / total) * 100)}%`;
  bar.classList.toggle("low", queued < 0.16 && played > 0);
  bar.classList.toggle("mid", queued >= 0.16 && queued < 0.4);
}

function onPlaybackEnded() {
  const run = state.run;
  if (run && !run.finished) finishRun();
}

function finishRun(message) {
  const run = state.run;
  if (!run || run.finished) return;
  run.finished = true;
  const audio = run.audioSeconds ?? run.generatedS;
  const avgSpeed = run.measuredMs ? (run.measuredFrames * FRAME_SECONDS * 1000) / run.measuredMs : null;
  state.lastRun = {
    framework: run.framework,
    model: run.model === "pocket" ? "pocket-tts" : run.model,
    backend: state.runtime?.backend,
    language: el.lang.value,
    voice: run.voice,
    params: run.params,
    chars: run.text.length,
    audioSeconds: +audio.toFixed(2),
    frames: run.frames,
    generationMs: run.genTotalMs ? Math.round(run.genTotalMs) : null,
    avgRealtimeFactor: avgSpeed ? +avgSpeed.toFixed(2) : null,
    ttfaMs: run.ttfaMs ? Math.round(run.ttfaMs) : null,
    inferenceLatencyMs: run.inferenceMs ? Math.round(run.inferenceMs) : null,
    bufferHoldMs: run.holdMs != null ? Math.round(run.holdMs) : null,
    takeQuality: run.quality ? { ok: run.quality.ok, problems: run.quality.problems } : null,
    initialBufferTargetS: run.ab?.targetSeconds ?? null,
    underruns: run.underruns,
    stopped: run.stopped,
  };
  const l = state.lastRun;
  el.mLast.textContent = message ?? `${l.audioSeconds} s audio · ${l.frames} frames · ${l.avgRealtimeFactor ?? "—"}× realtime avg · TTFA ${l.ttfaMs ?? "—"} ms · ${l.underruns} underruns${run.stopped ? " · stopped" : ""}`;
  setStatus(run.stopped ? "Stopped." : message ?? "Done. Tap Speak to run again.");
  updateButtons();
}

function stop() {
  const run = state.run;
  if (!run || run.finished) return;
  run.stopped = true;
  engine().postMessage({ type: "cancel", id: run.id });
  player.stop();
  finishRun();
}

/* ───────────────────────────── memory telemetry ───────────────────────────── */

async function updateMemory() {
  const modelMB = state.runtime?.modelBytes ? fmtMB(state.runtime.modelBytes) : null;
  const mem = performance.memory;
  const parts = [];
  if (mem) {
    el.mMem.textContent = `${fmtMB(mem.usedJSHeapSize)}`;
    parts.push(`JS heap (limit ${fmtMB(mem.jsHeapSizeLimit)})`);
  } else {
    el.mMem.textContent = modelMB ? `≈ ${modelMB}` : "n/a";
    parts.push("performance.memory unsupported here");
  }
  if (modelMB) parts.push(`model ${modelMB} int8`);
  if (state.device?.deviceMemoryGB) parts.push(`device ≥ ${state.device.deviceMemoryGB} GB`);
  el.mMemSub.textContent = parts.join(" · ");
  if (self.crossOriginIsolated && performance.measureUserAgentSpecificMemory) {
    try {
      const r = await performance.measureUserAgentSpecificMemory();
      el.mMemSub.textContent += ` · page+workers ${fmtMB(r.bytes)}`;
    } catch {
      /* needs isolation + secure context */
    }
  }
}

/* ───────────────────────────── wiring ───────────────────────────── */

/** Selection of framework/language/model changed: refill the dependent selectors and re-check the cache. */
function onSelectionChanged({ keepVoice = false, keepModels = false } = {}) {
  const old = state.presetKind;
  if (!keepModels) fillModels(); // rebuilding the list would reset the user's model choice
  fillVoices(!keepVoice);
  syncFrameworkUi();
  state.paramsTouched = false; // defaults differ per framework, language and model
  state.seedTouched = false;
  state.paceTouched = false;
  state.modelDefaults = undefined;
  applyDefaults();
  const wasPreset = Object.values(PRESETS).some((p) => Object.values(p).includes(el.text.value));
  if (wasPreset) setPreset(old);
  state.ready = false;
  state.pendingSpeak = false;
  updateLoadButton();
  requestCacheStatus();
  if (!state.cached[modelKey()]) el.modelStatus.textContent = `${modelLabel()} not loaded (${modelSizeMB()} MB).`;
}

function init() {
  fillFrameworks();
  fillLanguages();
  fillModels();
  fillVoices();
  syncFrameworkUi();
  applyDefaults();
  setPreset("short");
  renderDevice();
  updateLoadButton();
  updateButtons();
  el.mMem.textContent = "—";
  updateMemory();
  setInterval(updateMemory, 3000);

  if (!window.WebAssembly || !(window.AudioContext || window.webkitAudioContext)) {
    el.modelStatus.textContent = "This browser lacks WebAssembly or Web Audio, so the demo cannot run.";
    el.speakBtn.disabled = true;
    return;
  }

  document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => setPreset(b.dataset.preset)));
  // pointerdown fires before click: unlock audio as early as the gesture allows.
  el.speakBtn.addEventListener("pointerdown", () => player.unlock());
  el.speakBtn.addEventListener("click", speak);
  el.stopBtn.addEventListener("click", stop);
  el.seed.addEventListener("input", () => (state.seedTouched = true));
  el.pace.addEventListener("input", () => {
    state.paceTouched = true;
    syncParamLabels();
  });
  for (const input of [el.temp, el.steps]) {
    input.addEventListener("input", () => {
      state.paramsTouched = true;
      syncParamLabels();
    });
  }
  el.resetParams.addEventListener("click", () => {
    state.paramsTouched = false;
    state.seedTouched = false;
    state.paceTouched = false;
    applyDefaults(true);
  });
  el.loadBtn.addEventListener("click", loadModel);
  el.clearBtn.addEventListener("click", () => {
    startWorker();
    state.worker?.postMessage({ type: "clear-cache" });
    if (!state.ptts) {
      state.ptts = new PhononEngine();
      state.ptts.onmessage = (e) => onWorkerMessage(e.data);
    }
    state.ptts.postMessage({ type: "clear-cache" });
  });
  el.copyBtn.addEventListener("click", async () => {
    const report = JSON.stringify(
      {
        when: new Date().toISOString(),
        userAgent: navigator.userAgent,
        device: state.device,
        framework: fw(),
        model: modelLabel(),
        runtime: state.runtime && { backend: state.runtime.backend, threads: state.runtime.threads, bench: state.runtime.bench, loadMs: state.runtime.loadMs, notes: state.runtime.notes },
        audio: { output: player.label, contextRate: player.sampleRate },
        lastRun: state.lastRun,
      },
      null,
      2,
    );
    try {
      await navigator.clipboard.writeText(report);
      setStatus("Report copied to clipboard.");
    } catch {
      prompt("Copy report:", report);
    }
  });

  el.framework.addEventListener("change", () => {
    fillLanguages(); // ptts-wasm has no Italian model
    onSelectionChanged();
  });
  el.lang.addEventListener("change", () => onSelectionChanged());
  el.model.addEventListener("change", () => onSelectionChanged({ keepVoice: true, keepModels: true }));
  el.voice.addEventListener("change", () => {
    applyDefaults();
    if (state.ready) engine().postMessage({ type: "prepare-voice", voice: el.voice.value });
  });
  el.backend.addEventListener("change", () => {
    if (state.ready || state.cached[modelKey()]) loadModel();
  });

  // Zero-blocker first paint: the worker (and with it the ONNX runtime) starts only now.
  const idle = window.requestIdleCallback || ((fn) => setTimeout(fn, 200));
  idle(startWorker, { timeout: 1500 });
}

init();
