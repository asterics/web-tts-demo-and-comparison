#!/usr/bin/env bash
# Downloads Phonon models for the ptts-wasm framework into ./models/phonon/<model>/ (resumable).
#
# The Phonon 40m models are GATED (CC BY-NC 4.0, non-commercial): first accept the terms on each model page
# (https://huggingface.co/gradium/phonon-40m-de ...), then pass a Hugging Face access token:
#   HF_TOKEN=hf_xxx ./download-phonon.sh                 # everything
#   HF_TOKEN=hf_xxx ./download-phonon.sh de fr           # only these 40m models (en fr de es pt multilingual)
# Phonon 31m (English, Apache-2.0) is public and needs no token; the app also falls back to Hugging Face for it.
cd "$(dirname "$0")"
HF=https://huggingface.co
FILES="config.json tokenizer.json model.q8.gguf default-voice.safetensors"
AUTH=(); [ -n "$HF_TOKEN" ] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")
fetch() { # repo dir
  mkdir -p "models/phonon/$2"
  for f in $FILES; do
    curl -fL -C - --retry 5 "${AUTH[@]}" -o "models/phonon/$2/$f" "$HF/$1/resolve/main/$f" && echo "ok  models/phonon/$2/$f" || echo "FAIL $1/$f (gated? accept the terms on the model page and set HF_TOKEN)"
  done
}
fetch gradium/phonon-31m-en phonon-31m-en
if [ -n "$HF_TOKEN" ]; then
  LANGS=${*:-en fr de es pt multilingual}
  for l in $LANGS; do fetch "gradium/phonon-40m-$l" "phonon-40m-$l"; done
else
  echo "No HF_TOKEN set: skipped the gated 40m models."
fi
