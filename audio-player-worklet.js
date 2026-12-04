/**
 * AudioWorklet playback processor for streamed Pocket TTS audio.
 *
 *  - Ring buffer of 24 kHz mono PCM (grows if the producer gets far ahead).
 *  - Linear-interpolating resampler, so it works whatever rate the AudioContext
 *    runs at (iOS Safari may ignore the requested 24 kHz).
 *  - 5 ms linear gain ramps on every start / stop / underrun boundary: no clicks.
 *  - Underrun handling: when the queue runs dry mid-stream it fades out, goes to
 *    "rebuffering", and only resumes once 3 frames (240 ms) are queued again.
 *
 * Messages in : {type:"reset"} {type:"push", pcm} {type:"start"} {type:"end"} {type:"stop"}
 * Messages out: {type:"stats", queued, played, underruns, state}
 *               {type:"first-audio"} {type:"underrun"} {type:"resumed"} {type:"ended"}
 */

const RAMP_SECONDS = 0.005; // 5 ms
const FRAME_SAMPLES = 1920; // 80 ms @ 24 kHz
const RESUME_FRAMES = 3;
const STATS_INTERVAL_S = 0.05;

class PocketPlayer extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = options.processorOptions || {};
    this.srcRate = opts.srcRate || 24000;
    this.ratio = this.srcRate / sampleRate;
    this.rampSrc = Math.ceil(RAMP_SECONDS * this.srcRate); // 120 source samples
    this.gainStep = 1 / Math.max(1, Math.round(RAMP_SECONDS * sampleRate));
    this.cap = this.srcRate * 30;
    this.buf = new Float32Array(this.cap);
    this.statsEvery = Math.round(STATS_INTERVAL_S * sampleRate);
    this.resetState();

    this.port.onmessage = (e) => {
      const m = e.data;
      switch (m.type) {
        case "reset":
          this.resetState();
          break;
        case "push":
          this.push(m.pcm);
          break;
        case "start":
          if (this.state === "idle") {
            this.state = "playing";
            this.announceFirst = true;
          }
          break;
        case "end":
          this.ended = true;
          break;
        case "stop":
          // Let the next ~10 ms fade out instead of cutting mid-waveform.
          this.count = Math.min(this.count, this.rampSrc * 2);
          this.ended = true;
          break;
      }
    };
  }

  resetState() {
    this.ri = 0; // read index (integer source sample)
    this.w = 0; // write index
    this.frac = 0; // fractional read position between ri and ri+1
    this.count = 0; // unread source samples
    this.state = "idle"; // idle | playing | rebuffering
    this.ended = false;
    this.gain = 0;
    this.played = 0; // consumed source samples
    this.underruns = 0;
    this.announceFirst = false;
    this.sinceStats = 0;
  }

  push(pcm) {
    const n = pcm.length;
    if (this.count + n > this.cap) this.grow(this.count + n);
    const first = Math.min(n, this.cap - this.w);
    this.buf.set(pcm.subarray(0, first), this.w);
    if (first < n) this.buf.set(pcm.subarray(first), 0);
    this.w = (this.w + n) % this.cap;
    this.count += n;
  }

  grow(min) {
    const cap = Math.max(this.cap * 2, min + this.srcRate);
    const next = new Float32Array(cap);
    const first = Math.min(this.count, this.cap - this.ri);
    next.set(this.buf.subarray(this.ri, this.ri + first), 0);
    if (first < this.count) next.set(this.buf.subarray(0, this.count - first), first);
    this.buf = next;
    this.cap = cap;
    this.ri = 0;
    this.w = this.count % cap;
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    const left = out[0];
    const n = left.length;

    for (let i = 0; i < n; i++) {
      // ── state transitions ───────────────────────────────────────────────
      if (this.state === "playing" && this.count < 2) {
        if (this.ended) {
          this.state = "idle";
          this.count = 0;
          this.port.postMessage({ type: "ended" });
        } else {
          this.state = "rebuffering";
          this.underruns++;
          this.port.postMessage({ type: "underrun", n: this.underruns });
        }
      } else if (this.state === "rebuffering") {
        if (this.count >= RESUME_FRAMES * FRAME_SAMPLES || (this.ended && this.count >= 2)) {
          this.state = "playing";
          this.port.postMessage({ type: "resumed" });
        } else if (this.ended && this.count < 2) {
          this.state = "idle";
          this.count = 0;
          this.port.postMessage({ type: "ended" });
        }
      }

      // ── gain ramp: fade in on (re)start, fade out as the queue runs dry ──
      const target = this.state === "playing" && this.count > this.rampSrc ? 1 : 0;
      if (this.gain < target) this.gain = Math.min(target, this.gain + this.gainStep);
      else if (this.gain > target) this.gain = Math.max(target, this.gain - this.gainStep);

      // ── sample ──────────────────────────────────────────────────────────
      let s = 0;
      if (this.state === "playing" && this.count >= 2) {
        const a = this.buf[this.ri];
        const b = this.buf[this.ri + 1 < this.cap ? this.ri + 1 : 0];
        s = (a + (b - a) * this.frac) * this.gain;
        if (this.announceFirst && s !== 0) {
          this.announceFirst = false;
          this.port.postMessage({ type: "first-audio" });
        }
        this.frac += this.ratio;
        while (this.frac >= 1) {
          this.frac -= 1;
          this.ri = this.ri + 1 < this.cap ? this.ri + 1 : 0;
          this.count--;
          this.played++;
        }
      }
      left[i] = s;
    }
    for (let c = 1; c < out.length; c++) out[c].set(left);

    this.sinceStats += n;
    if (this.sinceStats >= this.statsEvery) {
      this.sinceStats = 0;
      this.port.postMessage({
        type: "stats",
        queued: this.count / this.srcRate,
        played: this.played / this.srcRate,
        underruns: this.underruns,
        state: this.state,
      });
    }
    return true;
  }
}

registerProcessor("pocket-player", PocketPlayer);
