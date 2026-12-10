/**
 * Adaptive start-of-playback policy (the "jitter buffer" brain).
 *
 *   RTF = T_compute / T_audio,  T_audio = 0.080 s per frame
 *
 *   RTF <= 0.85  -> fast device: start after 1-2 frames (80-160 ms)
 *   RTF  > 0.85  -> hold playback until B_init seconds of audio are queued, where D is the
 *                   estimated remaining audio duration and B_init is, per policy:
 *
 *   "exact" (default): the smallest buffer that cannot run dry while generating the rest,
 *       B = D * max(0, 1 - 1/RTF) + 0.16 s      (margin = 2 frames for per-sentence prefill stalls)
 *   "spec": the conservative heuristic from the original brief,
 *       B = D * (RTF - 0.85)
 *
 *   Both are clamped to [0.24 s, 4.0 s].
 *
 * Pure logic (no DOM / audio APIs) so it can be unit-tested in Node.
 */

export const FRAME_SECONDS = 0.08;
export const FAST_RTF = 0.85;
export const MIN_BUFFER_S = 0.24;
export const MAX_BUFFER_S = 4.0;
export const EMA_ALPHA = 0.35;

export const POLICIES = ["exact", "spec"];
export const MARGIN_S = 2 * FRAME_SECONDS;

export function initialBufferSeconds(estRemainingSeconds, rtf, policy = "exact") {
  const wanted =
    policy === "spec"
      ? estRemainingSeconds * (rtf - FAST_RTF)
      : estRemainingSeconds * Math.max(0, 1 - 1 / rtf) + MARGIN_S;
  return Math.min(MAX_BUFFER_S, Math.max(MIN_BUFFER_S, wanted));
}

export class AdaptiveBuffer {
  /**
   * @param {number} estSeconds estimated total audio duration of the utterance
   * @param {"exact"|"spec"} policy start-buffer formula for devices slower than FAST_RTF
   */
  constructor(estSeconds, policy = "exact") {
    this.estSeconds = estSeconds;
    this.policy = policy;
    this.frames = 0;
    this.rtf = null; // EMA of compute time / audio time
    this.lastSample = null;
    this.started = false;
    this.targetSeconds = null;
  }

  /**
   * Record `n` generated frames (one per call for most engines, 1/2/4/8 for WebGPU chunks).
   * `computeMs` is the compute time PER FRAME, excluding text prefill; `null` = unknown, count the
   * frames but leave the speed estimate alone.
   */
  addFrame(computeMs, n = 1) {
    this.frames += n;
    if (computeMs == null) return this.rtf;
    this.lastSample = computeMs / 1000 / FRAME_SECONDS;
    this.rtf = this.rtf === null ? this.lastSample : EMA_ALPHA * this.lastSample + (1 - EMA_ALPHA) * this.rtf;
    return this.rtf;
  }

  get bufferedSeconds() {
    return this.frames * FRAME_SECONDS;
  }

  /**
   * Should playback start now? `generationDone` forces a start so short
   * utterances never wait for a buffer they can never reach.
   */
  shouldStart(generationDone = false) {
    if (this.started) return false;
    if (this.rtf === null) return generationDone && this.frames > 0;
    if (generationDone) return this.start();

    if (this.rtf <= FAST_RTF) {
      // Very fast devices can go after a single frame; otherwise two.
      const need = this.rtf <= 0.5 ? 1 : 2;
      this.targetSeconds = need * FRAME_SECONDS;
      return this.frames >= need && this.start();
    }
    // Do not trust a single (possibly warm-up inflated) sample on slow devices.
    if (this.frames < 3) return false;
    const remaining = Math.max(0, this.estSeconds - this.bufferedSeconds);
    this.targetSeconds = initialBufferSeconds(remaining, this.rtf, this.policy);
    return this.bufferedSeconds >= this.targetSeconds && this.start();
  }

  start() {
    this.started = true;
    return true;
  }
}
