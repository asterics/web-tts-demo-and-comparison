#!/usr/bin/env bash
# Downloads every model the demo can use into ./models (resumable, 3 in parallel).
# Faster with a logged-in Hugging Face account:  hf auth login   (then HF_TOKEN is picked up automatically)
#   HF_TOKEN=hf_xxx ./download-models.sh
cd "$(dirname "$0")"
HF=https://huggingface.co
AUTH=(); [ -n "$HF_TOKEN" ] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")
get() { mkdir -p "$(dirname "$2")"; curl -fL -C - --retry 5 "${AUTH[@]}" -o "$2" "$1" && echo "ok  $2"; }
export -f get; export AUTH_STR="${AUTH[*]}"
{
  for l in en fr de es pt it; do
    echo "$HF/thewh1teagle/pocket-tts-onnx/resolve/main/$l/assets.json models/$l/assets.json"
    echo "$HF/thewh1teagle/pocket-tts-onnx/resolve/main/$l/model.onnx models/$l/model.onnx"
  done
  for v in alba azelma cosette eponine fantine javert jean marius; do
    echo "$HF/kyutai/pocket-tts-without-voice-cloning/resolve/main/embeddings/$v.safetensors models/classic/$v.safetensors"
  done
} | xargs -P 3 -L 1 bash -c 'if [ -n "$HF_TOKEN" ]; then curl -fL -C - --retry 5 -H "Authorization: Bearer $HF_TOKEN" -o "$1" "$0" && echo "ok  $1"; else curl -fL -C - --retry 5 -o "$1" "$0" && echo "ok  $1"; fi'
