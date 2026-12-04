#!/usr/bin/env node
/**
 * Encodes the Kyutai voice recordings with every language's own voice encoder, producing
 * models/voices/<lang>/<voice>.f16 (raw little-endian float16, [rows x 1024], row 0 = BOS row)
 * and models/voices/index.json.
 *
 * Verified: encoding alba-mackenna/casual.wav this way reproduces the built-in alba voice of the
 * en and de bundles exactly (correlation 1.0000), i.e. this is how the bundled voices were made.
 *
 * Needs: node, ffmpeg, `npm i onnxruntime-node` (somewhere resolvable), and
 *   --encoders <dir>  containing <lang>.onnx   (thewh1teagle/pocket-tts-onnx/<lang>/encoder.onnx)
 *   --src <dir>       containing <voice>.wav   (the kyutai/tts-voices files listed in voices.json)
 *
 *   node tools/encode-voices.mjs --encoders /tmp/enc --src /tmp/voices-src
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const args = Object.fromEntries(process.argv.slice(2).reduce((a, v, i, all) => (v.startsWith("--") ? [...a, [v.slice(2), all[i + 1]]] : a), []));
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const ort = await import("onnxruntime-node");
const { voices } = JSON.parse(fs.readFileSync(path.join(root, "tools/voices.json"), "utf8"));
const langs = ["en", "fr", "de", "es", "pt", "it"];
const FRAME = 1920; // samples per 80 ms frame @ 24 kHz
const MAX_SECONDS = 20; // the encoder reads at most 20 s

function toFloat16(f32) {
  const out = new Uint16Array(f32.length);
  const view = new DataView(new ArrayBuffer(4));
  for (let i = 0; i < f32.length; i++) {
    view.setFloat32(0, f32[i]);
    const x = view.getUint32(0);
    const sign = (x >>> 16) & 0x8000;
    let exp = ((x >>> 23) & 0xff) - 127 + 15;
    let man = x & 0x7fffff;
    if (exp >= 31) out[i] = sign | 0x7c00;
    else if (exp <= 0) {
      if (exp < -10) out[i] = sign;
      else {
        man = (man | 0x800000) >> (1 - exp);
        out[i] = sign | ((man + 0x1000) >> 13);
      }
    } else {
      let h = sign | (exp << 10) | (man >> 13);
      if (man & 0x1000) h++; // round to nearest
      out[i] = h;
    }
  }
  return out;
}

function decode(file) {
  const raw = execFileSync("ffmpeg", ["-loglevel", "error", "-i", file, "-ar", "24000", "-ac", "1", "-t", String(MAX_SECONDS), "-f", "f32le", "-"], { maxBuffer: 1 << 28 });
  let audio = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const rem = audio.length % FRAME;
  if (rem) {
    const padded = new Float32Array(audio.length + FRAME - rem);
    padded.set(audio);
    audio = padded;
  }
  return audio;
}

const audio = Object.fromEntries(Object.keys(voices).map((v) => [v, decode(path.join(args.src, `${v}.wav`))]));
const index = {};
for (const lang of langs) {
  const enc = await ort.InferenceSession.create(path.join(args.encoders, `${lang}.onnx`), { executionProviders: ["cpu"] });
  fs.mkdirSync(path.join(root, "models/voices", lang), { recursive: true });
  for (const [name, wav] of Object.entries(audio)) {
    const out = await enc.run({ audio: new ort.Tensor("float32", wav, [1, 1, wav.length]) });
    const cond = out.cond.data;
    fs.writeFileSync(path.join(root, "models/voices", lang, `${name}.f16`), Buffer.from(toFloat16(cond).buffer));
    (index[lang] ??= {})[name] = { rows: cond.length / 1024 };
  }
  console.log(lang, "encoded", Object.keys(audio).length, "voices");
}
fs.writeFileSync(path.join(root, "models/voices/index.json"), JSON.stringify({ voices: Object.fromEntries(Object.entries(voices).map(([k, v]) => [k, { license: v.license, credit: v.credit }])), langs: index }, null, 1));
