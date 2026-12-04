/**
 * Take-quality heuristic: did the model finish the text, or did it run into the length cap / go quiet?
 *
 * Pocket TTS signals the end of an utterance with an EOS logit. When sampling goes off the rails
 * (e.g. temperature 0, some seeds on weaker voices) EOS never fires and the chunk runs on to the
 * frame cap as babble or silence.
 *
 * Calibrated on ~540 takes across all languages/voices: every take where EOS fired produced at least
 * 1.17 frames per text token, so the "cut off" limit is set just below that.
 * A heuristic, not a speech recogniser: it cannot hear wrong words or odd pauses.
 * Pure logic, shared by the worker and the parameter sweep scripts.
 */

export const SILENT_RMS = 0.005; // frame counts as silence below this RMS
export const MIN_FRAMES_PER_TOKEN = 1.0;
export const MAX_SILENT_FRACTION = 0.6;

export function frameRms(pcm) {
  let e = 0;
  for (let i = 0; i < pcm.length; i++) e += pcm[i] * pcm[i];
  return Math.sqrt(e / pcm.length);
}

export class TakeMonitor {
  /** @param {number[]} tokensPerChunk @param {number} eosThreshold */
  constructor(tokensPerChunk, eosThreshold) {
    this.eosThreshold = eosThreshold;
    this.chunks = tokensPerChunk.map((tokens) => ({ tokens, frames: 0, silent: 0, eos: false }));
  }

  addFrame({ chunk, pcm, eosLogit }) {
    const c = this.chunks[chunk];
    c.frames++;
    if (frameRms(pcm) < SILENT_RMS) c.silent++;
    if (eosLogit > this.eosThreshold) c.eos = true;
  }

  /** @returns {{ok: boolean, problems: string[], chunks: object[]}} */
  summary() {
    const problems = [];
    this.chunks.forEach((c, i) => {
      if (c.frames === 0) return;
      const label = this.chunks.length > 1 ? ` (part ${i + 1})` : "";
      if (!c.eos) problems.push(`no end-of-speech signal${label}: ran to the length cap`);
      else if (c.frames < MIN_FRAMES_PER_TOKEN * c.tokens) problems.push(`very short audio${label}: text probably cut off`);
      else if (c.silent / c.frames > MAX_SILENT_FRACTION) problems.push(`mostly silence${label}`);
    });
    return { ok: problems.length === 0, problems, chunks: this.chunks.map((c) => ({ ...c })) };
  }
}
