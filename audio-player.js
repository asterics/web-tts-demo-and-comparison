/**
 * Main-thread audio output for streamed PCM.
 *
 * Preferred path: AudioWorkletNode ring buffer (audio-player-worklet.js).
 * Fallback (older Safari without AudioWorklet): scheduled AudioBufferSourceNodes
 * with the same 5 ms ramp / 3-frame re-buffer policy implemented on this thread.
 *
 * Both expose the same API:
 *   unlock()  call SYNCHRONOUSLY from a pointerdown/click handler (iOS/Android autoplay policy)
 *   begin()   reset for a new utterance
 *   push(f32) enqueue a PCM frame (24 kHz mono)
 *   start()   begin playback of what is queued
 *   end()     no more frames will arrive
 *   stop()    stop quickly (short fade-out)
 */

const SRC_RATE = 24000;
const FRAME_SAMPLES = 1920;
const RAMP_SAMPLES = 120; // 5 ms @ 24 kHz
const RESUME_FRAMES = 3;

export class StreamPlayer {
  /** @param {{onStats?:Function,onFirstAudio?:Function,onUnderrun?:Function,onEnded?:Function}} handlers */
  constructor(handlers = {}) {
    this.h = handlers;
    this.ctx = null;
    this.mode = "none"; // "worklet" | "scheduled"
    this.ready = null;
    this.node = null;
    this.latencyS = 0;
    this.sched = null;
  }

  /** Create/resume the AudioContext. Must run in the user-gesture call stack. */
  unlock() {
    if (!this.ctx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      try {
        this.ctx = new Ctx({ sampleRate: SRC_RATE, latencyHint: "interactive" });
      } catch {
        this.ctx = new Ctx(); // browsers that reject a custom rate: the worklet resamples
      }
      // Play one silent sample inside the gesture: fully unlocks iOS Safari.
      const silent = this.ctx.createBuffer(1, 1, this.ctx.sampleRate);
      const src = this.ctx.createBufferSource();
      src.buffer = silent;
      src.connect(this.ctx.destination);
      src.start(0);
      this.ready = this.setup();
    }
    if (this.ctx.state !== "running") this.ctx.resume(); // deliberately not awaited
    return this.ready;
  }

  async setup() {
    const ctx = this.ctx;
    if (ctx.audioWorklet && typeof AudioWorkletNode !== "undefined") {
      try {
        await ctx.audioWorklet.addModule(new URL("./audio-player-worklet.js", import.meta.url));
        this.node = new AudioWorkletNode(ctx, "pocket-player", {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [1],
          processorOptions: { srcRate: SRC_RATE },
        });
        this.node.connect(ctx.destination);
        this.node.port.onmessage = (e) => this.onWorkletMessage(e.data);
        this.mode = "worklet";
        return;
      } catch (err) {
        console.warn("AudioWorklet unavailable, using scheduled fallback:", err);
      }
    }
    this.sched = new ScheduledPlayback(ctx, this.h);
    this.mode = "scheduled";
  }

  onWorkletMessage(m) {
    switch (m.type) {
      case "stats":
        this.h.onStats?.(m);
        break;
      case "first-audio":
        this.h.onFirstAudio?.(this.outputLatencyMs());
        break;
      case "underrun":
        this.h.onUnderrun?.(m.n);
        break;
      case "ended":
        this.h.onEnded?.();
        break;
    }
  }

  outputLatencyMs() {
    const c = this.ctx;
    return ((c.outputLatency || 0) + (c.baseLatency || 0)) * 1000;
  }

  get label() {
    return this.mode === "worklet" ? "AudioWorklet" : this.mode === "scheduled" ? "BufferSource" : "—";
  }

  get sampleRate() {
    return this.ctx?.sampleRate ?? 0;
  }

  begin() {
    if (this.mode === "worklet") this.node.port.postMessage({ type: "reset" });
    else this.sched.begin();
  }
  push(pcm) {
    if (this.mode === "worklet") this.node.port.postMessage({ type: "push", pcm }, [pcm.buffer]);
    else this.sched.push(pcm);
  }
  start() {
    if (this.mode === "worklet") this.node.port.postMessage({ type: "start" });
    else this.sched.start();
  }
  end() {
    if (this.mode === "worklet") this.node.port.postMessage({ type: "end" });
    else this.sched.end();
  }
  stop() {
    if (this.mode === "worklet") this.node?.port.postMessage({ type: "stop" });
    else this.sched?.stop();
  }
}

/** Fallback: schedule each 80 ms frame as an AudioBufferSourceNode, back to back. */
class ScheduledPlayback {
  constructor(ctx, handlers) {
    this.ctx = ctx;
    this.h = handlers;
    this.sources = [];
    this.begin();
    this.timer = setInterval(() => this.tick(), 50);
  }

  begin() {
    this.sources.forEach((s) => {
      try {
        s.stop();
      } catch {
        /* already stopped */
      }
    });
    this.sources = [];
    this.pending = []; // frames held back (pre-start or re-buffering)
    this.pendingSamples = 0;
    this.nextTime = 0;
    this.state = "idle"; // idle | playing | rebuffering
    this.ended = false;
    this.underruns = 0;
    this.playedSamples = 0;
    this.firstStart = null;
    this.firstAnnounced = true;
    this.fadeInNext = true;
  }

  push(pcm) {
    if (this.state === "playing") this.schedule(pcm);
    else {
      this.pending.push(pcm);
      this.pendingSamples += pcm.length;
      if (this.state === "rebuffering" && this.pending.length >= RESUME_FRAMES) this.resume();
    }
  }

  start() {
    if (this.state !== "idle") return;
    this.state = "playing";
    this.firstAnnounced = false;
    this.flushPending();
  }

  resume() {
    this.state = "playing";
    this.fadeInNext = true;
    this.flushPending();
  }

  flushPending() {
    const frames = this.pending;
    this.pending = [];
    this.pendingSamples = 0;
    frames.forEach((f) => this.schedule(f));
  }

  schedule(pcm) {
    const ctx = this.ctx;
    const data = Float32Array.from(pcm);
    if (this.fadeInNext) {
      for (let i = 0; i < Math.min(RAMP_SAMPLES, data.length); i++) data[i] *= i / RAMP_SAMPLES;
      this.fadeInNext = false;
    }
    const buffer = ctx.createBuffer(1, data.length, SRC_RATE);
    buffer.copyToChannel(data, 0);
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(ctx.destination);
    const when = Math.max(this.nextTime, ctx.currentTime + 0.02);
    src.start(when);
    if (this.firstStart === null) this.firstStart = when;
    this.nextTime = when + data.length / SRC_RATE;
    this.sources.push(src);
    this.lastBuffer = buffer;
  }

  end() {
    this.ended = true;
    if (this.state !== "playing" && this.pending.length) {
      this.state = "playing";
      this.flushPending();
    }
    if (this.state === "playing" && this.lastBuffer) {
      // 5 ms fade-out on the final frame (scheduled buffers cannot be edited once queued,
      // so ramp the tail of the last one before it is heard).
      const d = this.lastBuffer.getChannelData(0);
      for (let i = 0; i < Math.min(RAMP_SAMPLES, d.length); i++) d[d.length - 1 - i] *= i / RAMP_SAMPLES;
    }
  }

  stop() {
    const t = this.ctx.currentTime;
    this.sources.forEach((s) => {
      try {
        s.stop(t + 0.01);
      } catch {
        /* ignore */
      }
    });
    this.sources = [];
    this.pending = [];
    this.pendingSamples = 0;
    this.nextTime = 0;
    this.ended = true;
    this.state = "idle";
    this.h.onEnded?.();
  }

  tick() {
    const ctx = this.ctx;
    const ahead = Math.max(0, this.nextTime - ctx.currentTime);
    if (this.state === "playing") {
      if (!this.firstAnnounced && this.firstStart !== null && ctx.currentTime >= this.firstStart) {
        this.firstAnnounced = true;
        this.h.onFirstAudio?.(((ctx.outputLatency || 0) + (ctx.baseLatency || 0)) * 1000);
      }
      if (ahead <= 0 && this.firstAnnounced) {
        if (this.ended) {
          this.state = "idle";
          this.h.onEnded?.();
        } else {
          this.state = "rebuffering";
          this.underruns++;
          this.h.onUnderrun?.(this.underruns);
          if (this.pending.length >= RESUME_FRAMES) this.resume();
        }
      }
    } else if (this.state === "rebuffering" && this.ended && this.pending.length) {
      this.resume();
    }
    const played = this.firstStart === null ? 0 : Math.max(0, Math.min(ctx.currentTime, this.nextTime) - this.firstStart);
    this.h.onStats?.({
      type: "stats",
      queued: ahead + this.pendingSamples / SRC_RATE,
      played,
      underruns: this.underruns,
      state: this.state,
    });
  }
}
