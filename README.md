# Pocket TTS · on-device speed test

Kyutai's Pocket TTS (100M) running 100 % client-side (onnxruntime-web in a Web Worker) for comparing
iOS Safari, Android Chrome and desktop browsers. No build step: plain ES modules.

    node serve.mjs               # http://localhost:8000  (no COOP/COEP: single-threaded WASM, like GitHub Pages)
    node serve.mjs --isolated    # with COOP/COEP: multi-threaded WASM
    ./download-models.sh         # optional: fetch all models into ./models (HF_TOKEN=... for faster downloads)

Phones need HTTPS (AudioWorklet, WebGPU, Cache API are secure-context only): deploy a copy or use a tunnel.

## Files
| file | role |
|---|---|
| `index.html`, `styles.css`, `main.js`, `config.js`, `jitter.js`, `audio-player.js` | first paint (~50 KB): UI, adaptive buffer policy, audio output |
| `tts.worker.js` | lazy: model download + Cache API, WASM/WebGPU selection + benchmark, streaming |
| `engine.js`, `text.js`, `sentencepiece.js` | Pocket TTS streaming-step engine, chunking, tokenizer |
| `audio-player-worklet.js` | AudioWorklet ring buffer, 5 ms ramps, underrun re-buffering |
| `_headers`, `vercel.json`, `vite.config.js` | COOP/COEP headers for multi-threaded WASM |

## Models
`models/<lang>/{model.onnx,assets.json}` (from `thewh1teagle/pocket-tts-onnx`, int8, tokenizer + voices inside) are
used first, Hugging Face is the fallback.

### Voices
Each language ships its own built-in voices (inside `assets.json`). In addition, 22 Kyutai voice recordings are available in
**every** language as `models/voices/<lang>/<voice>.f16` (about 258 KB each, loaded on demand, committed to git). They are
the recordings encoded with each language's own voice encoder (`tools/encode-voices.mjs`); this reproduces the bundles'
built-in voices exactly (correlation 1.0000), so it is the same process. Licences and credits: `models/voices/ATTRIBUTION.md`
(two voices are non-commercial). Voice cloning in the UI is not implemented yet.
Sizes: en 177 MB, de/es/it/pt 174 MB, fr 402 MB. Licence CC BY 4.0, keep the attribution in the footer.
Hosting limits per file: GitHub Pages 100 MB, Cloudflare Pages 25 MB, so use object storage/CDN for the weights
(change `MODEL_REPO` or the `./models` base).

## Frameworks (compare both with the same telemetry)
The **Framework** selector switches the engine; the adaptive buffer, player, backend benchmark and HUD are shared, so the
telemetry (TTFA split, live speed, buffer health, underruns, memory, take quality) is directly comparable.

| | pocket-tts | ptts-wasm |
|---|---|---|
| Runtime | onnxruntime-web (`tts.worker.js`, `engine.js`) | Rust/WASM `phonon-tts` 0.8.4, vendored in `vendor/phonon-tts` (`phonon-engine.js`) |
| Models | Kyutai Pocket TTS 100M, int8, en/fr/de/es/pt/it | Gradium Phonon 31m (en, Apache-2.0), Phonon 40m en/fr/de/es/pt + multilingual (CC BY-NC 4.0, gated) |
| Voices | built-in + 22 encoded Kyutai voices per language | model default + the Gradium catalog (154 voices, 14 languages, Apache-2.0) |
| Parameters | temperature, decode steps, seed | temperature, seed, speaking pace (`duration_delta`) |
| Backends | WASM SIMD (threads if isolated) / WebGPU, auto-benchmarked | same (`device: cpu / webgpu`), auto-benchmarked |
| Take quality | end-of-speech signal | audio-only check |

Phonon models are looked up in `models/phonon/<id>/` first; Phonon 31m falls back to Hugging Face. The gated 40m models need
`HF_TOKEN=... ./download-phonon.sh` (accept the terms on each model page first). The 40m models are **non-commercial**.
Speaking pace is a load-time condition of the checkpoint, so changing it reloads the model once (about 1 s, no new benchmark).

Both frameworks skip software WebGPU adapters (SwiftShader, llvmpipe) because they only slow the benchmark down; `?softwaregpu=1` lets them take part (debug).
A WebGPU start that hangs is abandoned after 90 s and the CPU result is used.

## Parameters
Starting voice and seed per language (`LANGUAGES` in `config.js`): English alba/0, French javert/0, German alba/0, Spanish lola/0,
Portuguese alba/1, Italian alba/0. The seed is pre-filled (reproducible takes); clear the field for a random take.

Temperature, decode steps and seed are exposed. Pocket TTS has no speaking-rate control.

Defaults are set per language and voice (`VOICE_DEFAULTS` in `config.js`) from a 540-take sweep scored by
`quality.js`: 1 decode step everywhere (2 is never better), temperature 0.7 for all non-English voices,
0.3 for English. Temperature 0 never finishes a sentence. For repeatable output keep the default
temperature and set a fixed **seed**. The **Take quality** tile flags takes where the model did not signal
the end of speech (about 1 in 8 takes for de/juergen, es/javert, es/lola). It is a heuristic and cannot
hear wrong words; the sweep was scored automatically, not by listening.

## GitHub Pages
Deployed from `main` (root). Pages cannot send COOP/COEP headers, so WASM runs single-threaded there, and the
model files (> 100 MB, not in the repo) are downloaded from Hugging Face on first use and cached in the browser.
