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
used first, Hugging Face is the fallback. Classic Kyutai voices: `models/classic/*.safetensors`.
Sizes: en 177 MB, de/es/it/pt 174 MB, fr 402 MB. Licence CC BY 4.0, keep the attribution in the footer.
Hosting limits per file: GitHub Pages 100 MB, Cloudflare Pages 25 MB, so use object storage/CDN for the weights
(change `MODEL_REPO` or the `./models` base).

## Parameters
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
