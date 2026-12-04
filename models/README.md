# Self-hosted model files (optional)

The app looks for `models/<lang>/model.onnx` and `models/<lang>/assets.json` first and falls back
to Hugging Face when a file is missing. Download once (e.g. with a logged-in HF account) and ship them:

    huggingface-cli download thewh1teagle/pocket-tts-onnx --local-dir models \
        --include "en/model.onnx" "en/assets.json" "de/*" ...

Sizes: en 177 MB, de/es/it/pt 174 MB, fr 402 MB. Licence: CC BY 4.0 (Kyutai Pocket TTS), keep the attribution.
Note: GitHub Pages rejects files > 100 MB without Git LFS; Netlify, Cloudflare Pages (25 MB limit per file!), Vercel
and plain object storage/CDN need checking against their per-file limits.
