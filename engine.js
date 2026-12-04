/**
 * Pocket TTS streaming engine on top of onnxruntime (web or node).
 *
 * The exported graph (thewh1teagle/pocket-tts-onnx) is ONE streaming step:
 * text embeddings, a voice conditioning, or the previous latent go in; one
 * latent plus one 80 ms audio frame come out, together with only the *new* keys
 * and values the step produced. This class owns the growing caches in
 * preallocated typed arrays, so a step only hands the runtime a contiguous
 * window of the past.
 *
 * `ort` is injected so the same code runs in the browser worker (CDN build of
 * onnxruntime-web) and in Node tests (onnxruntime-node).
 */

import { SentencePiece } from "./sentencepiece.js";
import { prepareTextPrompt, splitIntoBestSentences } from "./text.js";

const TEXT_GATE = Float32Array.from([1, 0, 0]);
const LATENT_GATE = Float32Array.from([0, 1, 0]);
const COND_GATE = Float32Array.from([0, 0, 1]);

export const FRAME_SECONDS = 0.08;

/** A grow-once buffer whose tail is handed to the graph as "the past". */
class Cache {
  constructor(stride, capacity, prepad = 0) {
    this.stride = stride;
    this.buffer = new Float32Array(stride * (capacity + prepad));
    this.length = prepad;
  }
  get capacity() {
    return this.buffer.length / this.stride;
  }
  reserve(extra) {
    const needed = this.length + extra;
    if (needed <= this.capacity) return;
    const grown = new Float32Array(this.stride * Math.max(needed, this.capacity * 2));
    grown.set(this.buffer.subarray(0, this.length * this.stride));
    this.buffer = grown;
  }
  append(values) {
    this.reserve(values.length / this.stride);
    this.buffer.set(values, this.length * this.stride);
    this.length += values.length / this.stride;
  }
  /** The last `size` entries (zero-padded at the front while short); everything when omitted. */
  window(size) {
    if (size === undefined) return this.buffer.subarray(0, this.length * this.stride);
    const start = this.length - size;
    if (start >= 0) return this.buffer.subarray(start * this.stride, this.length * this.stride);
    const padded = new Float32Array(size * this.stride);
    padded.set(this.buffer.subarray(0, this.length * this.stride), (size - this.length) * this.stride);
    return padded;
  }
}

/** Deterministic normals (mulberry32 + Box-Muller) so a seed reproduces a take. */
class Random {
  constructor(seed) {
    this.state = (seed >>> 0) || 0x9e3779b9;
  }
  next() {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  normal() {
    let u = 0;
    let v = 0;
    while (u === 0) u = this.next();
    while (v === 0) v = this.next();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
}

export function decodeBase64(value) {
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

/** Voices ship as float16 to keep assets small. */
export function float16ToFloat32(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float32Array(bytes.byteLength / 2);
  for (let i = 0; i < out.length; i++) {
    const half = view.getUint16(i * 2, true);
    const sign = half >> 15 ? -1 : 1;
    const exponent = (half >> 10) & 0x1f;
    const fraction = half & 0x3ff;
    if (exponent === 0) out[i] = sign * fraction * 2 ** -24;
    else if (exponent === 31) out[i] = fraction ? NaN : sign * Infinity;
    else out[i] = sign * (fraction / 1024 + 1) * 2 ** (exponent - 15);
  }
  return out;
}

/**
 * Read the first tensor of a (float32) safetensors file.
 * Used for the small (~500 KB) classic Kyutai voice embeddings `[1, T, 1024]`.
 */
export function readSafetensors(buffer) {
  const headerLength = Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLength)));
  const name = Object.keys(header).find((k) => k !== "__metadata__");
  const { dtype, shape, data_offsets: [from, to] } = header[name];
  if (dtype !== "F32") throw new Error(`unsupported safetensors dtype ${dtype}`);
  const start = 8 + headerLength + from;
  return { name, shape, data: new Float32Array(buffer.slice(start, 8 + headerLength + to)) };
}

export class PocketEngine {
  /**
   * @param ort       the onnxruntime module (web or node)
   * @param session   an InferenceSession created from the language's model.onnx
   * @param assets    parsed assets.json ({config, tokenizer, voices})
   */
  constructor(ort, session, assets) {
    this.ort = ort;
    this.session = session;
    this.config = assets.config;
    this.sp = new SentencePiece(decodeBase64(assets.tokenizer));
    this.voiceBlobs = assets.voices;
    this.inputNames = new Set(session.inputNames);
    /** name -> Float32Array [T * model_dim] for voices that are not in assets.json */
    this.extraVoices = new Map();
    this.prefills = new Map();
  }

  get sampleRate() {
    return this.config.sample_rate;
  }
  get frameSamples() {
    return this.config.frame_size;
  }
  get voiceNames() {
    return Object.keys(this.voiceBlobs);
  }

  registerVoice(name, cond) {
    this.extraVoices.set(name, cond);
    this.prefills.delete(name);
  }

  hasVoice(name) {
    return name in this.voiceBlobs || this.extraVoices.has(name);
  }

  voiceConditioning(name) {
    if (this.extraVoices.has(name)) return this.extraVoices.get(name);
    const blob = this.voiceBlobs[name];
    if (!blob) throw new Error(`unknown voice "${name}"`);
    return float16ToFloat32(decodeBase64(blob));
  }

  /** The cond row the model expects in front of every voice (row 0 of any bundled voice). */
  bosRow() {
    const name = this.voiceNames[0];
    return this.voiceConditioning(name).slice(0, this.config.model_dim);
  }

  /** Split text into chunks and estimate the audio duration it will produce. */
  plan(text) {
    const c = this.config;
    const chunks = splitIntoBestSentences(
      this.sp,
      text,
      c.max_tokens_per_chunk,
      c.pad_with_spaces_for_short_inputs,
      c.remove_semicolons,
    ).map((chunk) => {
      const { prompt, framesAfterEosGuess } = prepareTextPrompt(
        chunk,
        c.pad_with_spaces_for_short_inputs,
        c.remove_semicolons,
      );
      const tokens = this.sp.encode(prompt);
      return { prompt, tokens, framesAfterEos: c.frames_after_eos ?? framesAfterEosGuess + 2 };
    });
    const tokenCount = chunks.reduce((n, ch) => n + ch.tokens.length, 0);
    return { chunks, tokenCount, estSeconds: tokenCount / c.tokens_per_second_estimate };
  }

  maxFrames(tokenCount) {
    const c = this.config;
    return Math.ceil((tokenCount / c.tokens_per_second_estimate + c.gen_seconds_padding) * c.frame_rate);
  }

  emptyFlowCache(capacity) {
    const c = this.config;
    return new Cache(c.flow_layers * 2 * c.flow_heads * c.flow_head_dim, capacity);
  }

  /** The graph always reads `mimi_kv_len` entries, so the mimi cache starts zero-padded. */
  emptyMimiCache(capacity = 0) {
    const c = this.config;
    return new Cache(c.mimi_layers * 2 * c.mimi_heads * c.mimi_head_dim, capacity, c.mimi_kv_len);
  }

  tensor(type, data, dims) {
    return new this.ort.Tensor(type, data, dims);
  }

  /** One graph invocation; fills in every input and drops the ones this export lacks. */
  async step(a) {
    const c = this.config;
    const seq = a.seq;
    const feeds = {
      tokens: this.tensor("int64", a.tokens ?? new BigInt64Array(seq), [1, seq]),
      latent: this.tensor("float32", a.latent ?? new Float32Array(seq * c.latent_dim), [1, seq, c.latent_dim]),
      is_bos: this.tensor("float32", a.isBos ?? new Float32Array(seq), [1, seq, 1]),
      cond: this.tensor("float32", a.cond ?? new Float32Array(seq * c.model_dim), [1, seq, c.model_dim]),
      gates: this.tensor("float32", a.gates, [3]),
      noise: this.tensor("float32", a.noise, [1, c.latent_dim]),
      flow_kv: this.tensor("float32", a.flowKv.window(), [
        a.flowKv.length,
        c.flow_layers,
        2,
        1,
        c.flow_heads,
        c.flow_head_dim,
      ]),
      flow_offset: this.tensor("int64", BigInt64Array.from([BigInt(a.flowKv.length)]), []),
      mimi_kv: this.tensor("float32", a.mimiKv.window(c.mimi_kv_len), [
        c.mimi_kv_len,
        c.mimi_layers,
        2,
        1,
        c.mimi_heads,
        c.mimi_head_dim,
      ]),
      mimi_offset: this.tensor("int64", BigInt64Array.from([a.mimiOffset]), []),
      mimi_conv: this.tensor("float32", a.mimiConv, [c.conv_state_size]),
      decode_steps: this.tensor("float32", Float32Array.from([a.decodeSteps]), []),
      lora: this.tensor("float32", Float32Array.from([0]), []), // 0 = base model (no adapter)
    };
    for (const name of Object.keys(feeds)) if (!this.inputNames.has(name)) delete feeds[name];
    return this.session.run(feeds);
  }

  /** Flow-LM cache holding just the voice prompt; computed once per voice. */
  async prefillVoice(voice) {
    let prefill = this.prefills.get(voice);
    if (!prefill) {
      const c = this.config;
      const cond = this.voiceConditioning(voice);
      const frames = cond.length / c.model_dim;
      const out = await this.step({
        cond,
        gates: COND_GATE,
        seq: frames,
        noise: new Float32Array(c.latent_dim),
        flowKv: this.emptyFlowCache(frames + 1),
        mimiKv: this.emptyMimiCache(),
        mimiOffset: 0n,
        mimiConv: new Float32Array(c.conv_state_size),
        decodeSteps: c.sampler_decode_steps,
      });
      prefill = { values: out.flow_kv_new.data.slice(), length: frames };
      this.prefills.set(voice, prefill);
    }
    return prefill;
  }

  /**
   * Generate speech frame by frame.
   * Yields `{ pcm, stepMs, chunk, frame, prefillMs }` with `pcm` = 1920 samples (80 ms @ 24 kHz).
   * `prefillMs` is only set on the first frame of each chunk (text prefill time).
   */
  async *stream({ text, plan, voice, temperature, decodeSteps, seed, signal, maxFrames: frameCap }) {
    const c = this.config;
    plan ??= this.plan(text);
    temperature ??= c.temperature;
    decodeSteps = Math.min(decodeSteps ?? c.sampler_decode_steps, c.max_decode_steps);
    const random = new Random(seed ?? (Math.random() * 2 ** 32) >>> 0);
    const deviation = Math.sqrt(temperature);

    const prefill = await this.prefillVoice(voice);
    const flowKv = this.emptyFlowCache(prefill.length + 256);
    flowKv.append(prefill.values);

    // Reused decode-step inputs: only scalars and the latent change per frame.
    const latent = new Float32Array(c.latent_dim);
    const isBos = Float32Array.from([1]);
    const noise = new Float32Array(c.latent_dim);
    const flowOffset = new BigInt64Array(1);
    const mimiOffsetBuf = new BigInt64Array(1);
    const zeroCond = new Float32Array(c.model_dim);
    const zeroTokens = new BigInt64Array(1);
    const kvDims = [c.flow_layers, 2, 1, c.flow_heads, c.flow_head_dim];
    const mimiKvDims = [c.mimi_kv_len, c.mimi_layers, 2, 1, c.mimi_heads, c.mimi_head_dim];

    let emitted = 0;
    for (let chunkIndex = 0; chunkIndex < plan.chunks.length; chunkIndex++) {
      const chunk = plan.chunks[chunkIndex];
      signal?.throwIfAborted();
      const tokens = BigInt64Array.from(chunk.tokens, BigInt);
      const limit = this.maxFrames(tokens.length);

      flowKv.length = prefill.length;
      flowKv.reserve(tokens.length + limit);
      const mimiKv = this.emptyMimiCache(limit * c.mimi_steps_per_latent);
      let mimiConv = new Float32Array(c.conv_state_size);
      let mimiOffset = 0n;

      // Text prefill: embed the whole prompt into the flow-LM cache.
      const prefillStart = performance.now();
      let out = await this.step({
        tokens,
        gates: TEXT_GATE,
        seq: tokens.length,
        noise: new Float32Array(c.latent_dim),
        flowKv,
        mimiKv,
        mimiOffset,
        mimiConv,
        decodeSteps,
      });
      flowKv.append(out.flow_kv_new.data);
      const prefillMs = performance.now() - prefillStart;

      latent.fill(0);
      isBos[0] = 1;
      let eosFrame = null;
      const limitFrames = frameCap ? Math.min(limit, frameCap - emitted) : limit;

      for (let frame = 0; frame < limitFrames; frame++) {
        signal?.throwIfAborted();
        for (let i = 0; i < noise.length; i++) noise[i] = random.normal() * deviation;
        flowOffset[0] = BigInt(flowKv.length);
        mimiOffsetBuf[0] = mimiOffset;

        const feeds = {
          tokens: this.tensor("int64", zeroTokens, [1, 1]),
          latent: this.tensor("float32", latent, [1, 1, c.latent_dim]),
          is_bos: this.tensor("float32", isBos, [1, 1, 1]),
          cond: this.tensor("float32", zeroCond, [1, 1, c.model_dim]),
          gates: this.tensor("float32", LATENT_GATE, [3]),
          noise: this.tensor("float32", noise, [1, c.latent_dim]),
          flow_kv: this.tensor("float32", flowKv.window(), [flowKv.length, ...kvDims]),
          flow_offset: this.tensor("int64", flowOffset, []),
          mimi_kv: this.tensor("float32", mimiKv.window(c.mimi_kv_len), mimiKvDims),
          mimi_offset: this.tensor("int64", mimiOffsetBuf, []),
          mimi_conv: this.tensor("float32", mimiConv, [c.conv_state_size]),
          decode_steps: this.tensor("float32", Float32Array.from([decodeSteps]), []),
          lora: this.tensor("float32", Float32Array.from([0]), []),
        };
        for (const name of Object.keys(feeds)) if (!this.inputNames.has(name)) delete feeds[name];

        const t0 = performance.now();
        out = await this.session.run(feeds);
        const stepMs = performance.now() - t0;

        flowKv.append(out.flow_kv_new.data);
        mimiKv.append(out.mimi_kv_new.data);
        mimiConv = out.mimi_conv_out.data;
        mimiOffset = out.mimi_offset_out.data[0];
        latent.set(out.next_latent.data);
        isBos[0] = 0;

        const eosLogit = out.eos_logit.data[0];
        if (eosFrame === null && eosLogit > c.eos_threshold) eosFrame = frame;
        if (eosFrame !== null && frame >= eosFrame + chunk.framesAfterEos) break;

        emitted++;
        yield {
          pcm: out.audio.data.slice(),
          stepMs,
          chunk: chunkIndex,
          frame,
          prefillMs: frame === 0 ? prefillMs : 0,
          eosLogit,
        };
      }
    }
  }

  /**
   * Quick warmup benchmark: one untimed frame (JIT / shader compilation), then
   * `frames` timed frames. Returns mean ms per 80 ms frame.
   */
  async benchmark(voice, frames = 3, giveUpMs = 1500) {
    const times = [];
    let i = 0;
    for await (const f of this.stream({ text: "Hello there, this is a speed test.", voice, seed: 1, maxFrames: frames + 1 })) {
      if (i++ > 0) times.push(f.stepMs);
      // A backend that is already > 1.5 s per 80 ms frame will not win: stop wasting the user's time.
      if (times.length && times[times.length - 1] > giveUpMs) break;
    }
    return times.reduce((a, b) => a + b, 0) / Math.max(1, times.length);
  }
}
