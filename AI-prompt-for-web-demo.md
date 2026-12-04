Build a complete, self-contained, mobile-first web application (HTML/CSS/JS or Vite + TypeScript) that runs **Kyutai Labs' Pocket TTS (100M)** 100% client-side in the user's browser for cross-device performance testing across **iOS Safari, Android Chrome, and Desktop browsers**.

### 1. Architecture & Low Initial Page Load
- **Zero-Blocker First Paint:** The initial HTML/CSS/UI shell must load in under 100 KB and render immediately. Do NOT bundle or eagerly download the ~148 MB ONNX/WASM model weights on page load.
- **Lazy Worker Initialization & Caching:** Load the inference runtime (`onnxruntime-web` or `wasm-pocket-tts` / `pocket-tts-onnx`) inside a dedicated **Web Worker** only after the UI mounts (or on user interaction/background idle), showing a clean download progress bar. Cache downloaded model weights and voice embeddings in **IndexedDB / Cache API** so repeat visits start instantaneously.
- **Cross-Origin Isolation Resilience:** Detect `self.crossOriginIsolated` at runtime. If `COOP`/`COEP` headers are active, configure multi-threaded WASM (`numThreads = Math.min(4, navigator.hardwareConcurrency || 2)`); if not isolated (e.g., GitHub Pages or iOS Safari constraints), gracefully fall back to single-threaded WASM SIMD without crashing.

### 2. Smart Execution Provider Selection (WebGPU + WASM Benchmark Fallback)
- Support both `webgpu` and `wasm` (SIMD) execution providers in `onnxruntime-web`.
- **Important Pocket TTS Optimization:** Because Pocket TTS generates 80 ms audio frames autoregressively, WebGPU kernel-dispatch overhead can sometimes make `int8` WebGPU *slower* than WASM SIMD on certain laptops or mobile GPUs.
- Implement a **Smart Backend Selector** (`Auto (Benchmark)`, `WASM SIMD (CPU)`, `WebGPU`):
  - In `Auto` mode, check `navigator.gpu` availability, run a quick 3-frame warmup benchmark on initial model load, measure ms-per-frame, and automatically lock in whichever backend (`webgpu` vs. `wasm`) achieves lower per-frame latency on that specific device.
  - Display the active backend (`WASM-SIMD-MT`, `WASM-SIMD-ST`, or `WebGPU`) and device info in a live telemetry bar.

### 3. Voice Selection & Multilingual Support
- Provide a clean dropdown/selector for Pocket TTS's built-in voices (`alba`, `azelma`, `cosette`, `eponine`, `fantine`, `javert`, `jean`, `marius`) and supported languages (`English`, `French`, `German`, `Spanish`, `Portuguese`, `Italian`).
- Lazy-load only the selected voice conditioning embedding (~few hundred KB) on demand rather than downloading all voices up front.
- Include quick-test preset sentences in each language (short conversational phrase, medium sentence, and long paragraph) so testers on mobile devices don't have to type.

### 4. Streaming Playback & Adaptive Jitter-Buffer (Crucial for Slower CPUs)
- Stream generated 24 kHz PCM audio frames (80 ms chunks) from the Web Worker to the main thread's **Web Audio API** (`AudioWorkletNode` ring buffer, with a scheduled `AudioBufferSourceNode` fallback for older Safari versions).
- **Mobile Audio Unlock:** Resume/initialize the `AudioContext` synchronously inside the "Speak" button `pointerdown`/`click` handler so iOS Safari and Android Chrome never block audio playback.
- **Adaptive Buffering Algorithm (Prevent Underruns/Stuttering):**
  - Measure the Real-Time Factor ($RTF = \frac{T_{\text{compute}}}{T_{\text{audio}}}$, where $T_{\text{audio}} = 0.080\text{ s}$ per frame) dynamically on the first 2–3 generated chunks and update an Exponential Moving Average (EMA) of generation speed.
  - **Fast Device ($RTF \le 0.85$):** Start audio playback immediately after **1–2 frames (~80–160 ms)** for ultra-low Time-To-First-Audio (TTFA).
  - **Borderline / Slow Device ($RTF > 0.85$):** Automatically hold playback and pre-buffer additional chunks before triggering audio start. Calculate the required initial buffer $B_{\text{init}}$ dynamically based on estimated remaining text duration $D_{\text{est}}$ and current $RTF$:
    $$B_{\text{init}} = \max\left(0.24\text{ s},\; D_{\text{est}} \times (RTF - 0.85)\right)$$
    (capped at a sensible max like 4.0 seconds so the user still gets progressive streaming rather than waiting for the entire paragraph).
  - If an underrun still occurs mid-stream, pause cleanly, re-buffer 3 frames, and resume without audio clicks/pops (apply a 5 ms linear crossfade/ramp on buffer boundaries).

### 5. Live Device Testing Telemetry HUD
Include a compact, readable diagnostics panel tailored for comparing Android, iOS, and Desktop runs:
- **Active Runtime:** `WebGPU` vs. `WASM (Threads: N)`
- **Time to First Audio (TTFA):** Measured in `ms` from button tap to first audible sample (broken down into *Inference Latency* + *Adaptive Buffer Hold*).
- **Live Speed:** Real-Time Factor (`e.g., 3.4x realtime` or `0.7x realtime`) updated per frame.
- **Buffer Health:** Live visual bar showing queued audio seconds vs. playback head, plus underrun count (`0`).
- **Memory Estimate:** `performance.memory` (where supported) and model footprint.

### 6. Deliverables
1. Complete project file structure (`index.html`, `styles.css`, `main.js`, `tts.worker.js`, `audio-player-worklet.js`).
2. Clean, dependency-minimal code using ES modules and CDN imports for `onnxruntime-web` (or instructions for the exact Pocket TTS ONNX model URLs from Hugging Face such as `KevinAHM/pocket-tts-onnx` / `thewh1teagle/pocket-tts-onnx`).
3. Include a minimal `vite.config.js` (or `vercel.json` / `_headers`) showing the optional `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers so multi-threaded WASM works out of the box when deployed.
