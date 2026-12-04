/**
 * Text preparation for Pocket TTS (ported from the Python / TypeScript runtimes).
 *
 * The model is trained on single sentences with a per-chunk token budget, so
 * long input is split on sentence boundaries, oversized sentences on clause
 * punctuation, and the pieces are regrouped into chunks that fit the budget.
 */

/** A blank line is a sentence boundary; a single line break is not. */
const PARAGRAPH = /([^\s"'”’)\]])(["'”’)\]]*)[ \t]*\n[ \t]*\n\s*/gu;

function breakParagraphs(text) {
  return text.replace(PARAGRAPH, (_, last, closers) =>
    /[\p{L}\p{N}]/u.test(last) ? `${last}${closers}. ` : `${last}${closers} `,
  );
}

/**
 * Normalise a chunk the way the model was trained.
 * @returns {{prompt: string, framesAfterEosGuess: number}}
 */
export function prepareTextPrompt(text, padShortInputs = false, removeSemicolons = false) {
  let prompt = breakParagraphs(text.trim());
  if (prompt === "") throw new Error("Text prompt cannot be empty");
  prompt = prompt.replaceAll("\n", " ").replaceAll("\r", " ").replaceAll("  ", " ");
  if (removeSemicolons) prompt = prompt.replaceAll(";", ",");
  const guess = prompt.trim().split(/\s+/).length <= 4 ? 3 : 1;

  const first = prompt[0];
  if (first !== first.toUpperCase()) prompt = first.toUpperCase() + prompt.slice(1);
  if (/[\p{L}\p{N}]/u.test(prompt[prompt.length - 1])) prompt += ".";
  if (padShortInputs && prompt.trim().split(/\s+/).length < 5) prompt = " ".repeat(8) + prompt;
  return { prompt, framesAfterEosGuess: guess };
}

function isDecimalPeriod(tokens, start, sp) {
  const prefix = sp.decode(tokens.slice(0, start));
  const suffix = sp.decode(tokens.slice(start));
  return (
    prefix.length >= 2 &&
    prefix.endsWith(".") &&
    /[0-9]/.test(prefix[prefix.length - 2]) &&
    suffix.length > 0 &&
    /[0-9]/.test(suffix[0])
  );
}

function boundaryIndices(tokens, boundaries, sp, skipDecimalPeriods = false) {
  const set = new Set(boundaries);
  const indices = [0];
  let previousWasBoundary = false;
  tokens.forEach((token, index) => {
    if (set.has(token)) {
      previousWasBoundary = true;
      return;
    }
    if (previousWasBoundary) {
      if (skipDecimalPeriods && sp && isDecimalPeriod(tokens, index, sp)) {
        previousWasBoundary = false;
        return;
      }
      indices.push(index);
    }
    previousWasBoundary = false;
  });
  indices.push(tokens.length);
  return indices;
}

function segments(tokens, indices, sp) {
  const out = [];
  for (let i = 0; i < indices.length - 1; i++) {
    const [start, end] = [indices[i], indices[i + 1]];
    out.push([end - start, sp.decode(tokens.slice(start, end))]);
  }
  return out;
}

function regroup(parts, maxTokens) {
  const chunks = [];
  let current = "";
  let count = 0;
  for (const [tokens, text] of parts) {
    if (current === "") {
      current = text;
      count = tokens;
    } else if (count + tokens > maxTokens) {
      chunks.push(current.trim());
      current = text;
      count = tokens;
    } else {
      current += " " + text;
      count += tokens;
    }
  }
  if (current !== "") chunks.push(current.trim());
  return chunks;
}

/**
 * Split text into chunks of at most `maxTokens` tokens.
 * @param {import("./sentencepiece.js").SentencePiece} sp
 * @returns {string[]}
 */
export function splitIntoBestSentences(sp, text, maxTokens, padShortInputs, removeSemicolons) {
  const { prompt } = prepareTextPrompt(text, padShortInputs, removeSemicolons);
  const tokens = sp.encode(prompt.trim());

  const sentenceEnds = sp.encode(".!...?").slice(1);
  const sentences = segments(tokens, boundaryIndices(tokens, sentenceEnds, sp, true), sp);

  // Oversized sentences are sub-split on clause punctuation, otherwise the model skips words.
  const fallback = sp.encode(",;:").slice(1);
  const refined = [];
  for (const [count, sentence] of sentences) {
    if (count <= maxTokens) {
      refined.push([count, sentence]);
      continue;
    }
    const subTokens = sp.encode(sentence.trim());
    const sub = segments(subTokens, boundaryIndices(subTokens, fallback), sp);
    refined.push(...(sub.length > 1 ? sub : [[count, sentence]]));
  }
  return regroup(refined, maxTokens);
}
