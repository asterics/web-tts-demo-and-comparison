# Self-hosted model files (optional)

The app looks for `models/<lang>/model.onnx` and `models/<lang>/assets.json` first and falls back
to Hugging Face when a file is missing. Download once (e.g. with a logged-in HF account) and ship them:

    huggingface-cli download thewh1teagle/pocket-tts-onnx --local-dir models \
        --include "en/model.onnx" "en/assets.json" "de/*" ...

Sizes: en 177 MB, de/es/it/pt 174 MB, fr 402 MB. Licence: CC BY 4.0 (Kyutai Pocket TTS), keep the attribution.
Note: GitHub Pages rejects files > 100 MB without Git LFS; Netlify, Cloudflare Pages (25 MB limit per file!), Vercel
and plain object storage/CDN need checking against their per-file limits.

## Phonon models (ptts-wasm framework)
`models/phonon/<id>/{config.json,tokenizer.json,model.q8.gguf,default-voice.safetensors}`, with ids `phonon-31m-en` and
`phonon-40m-{en,fr,de,es,pt,multilingual}`. Run `HF_TOKEN=hf_xxx ./download-phonon.sh` (needs the terms accepted on each gated
model page). Voices come from the public catalog https://huggingface.co/gradium/phonon-voices (Apache-2.0) and are fetched on first use.
These files are not committed (65-75 MB each; the 40m models may not be redistributed without accepting their terms).
