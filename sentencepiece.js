/**
 * Minimal unigram SentencePiece tokenizer (encode/decode) for the Pocket TTS
 * tokenizer model that ships inside each language's `assets.json`.
 *
 * It is the "easy" SentencePiece case: identity normalizer, byte fallback,
 * Viterbi over the vocabulary. Ported from thewh1teagle/pocket-tts-onnx
 * (Apache-2.0).
 */

const SPACE = "▁"; // ▁
const UNK_PENALTY = 10.0;

// Piece types from sentencepiece_model.proto
const NORMAL = 1;
const UNKNOWN = 2;
const USER_DEFINED = 4;
const BYTE = 6;

/** Just enough protobuf to read a ModelProto's pieces and normalizer flags. */
class Reader {
  constructor(bytes) {
    this.bytes = bytes;
    this.offset = 0;
  }
  get done() {
    return this.offset >= this.bytes.length;
  }
  varint() {
    let result = 0;
    let shift = 0;
    for (;;) {
      const byte = this.bytes[this.offset++];
      result += (byte & 0x7f) * 2 ** shift;
      if ((byte & 0x80) === 0) return result;
      shift += 7;
    }
  }
  bytesField() {
    const length = this.varint();
    const slice = this.bytes.subarray(this.offset, this.offset + length);
    this.offset += length;
    return slice;
  }
  float() {
    const view = new DataView(this.bytes.buffer, this.bytes.byteOffset + this.offset, 4);
    this.offset += 4;
    return view.getFloat32(0, true);
  }
  skip(wire) {
    if (wire === 0) this.varint();
    else if (wire === 1) this.offset += 8;
    else if (wire === 2) this.bytesField();
    else if (wire === 5) this.offset += 4;
    else throw new Error(`unsupported protobuf wire type ${wire}`);
  }
}

const utf8 = new TextDecoder();

function parsePiece(bytes) {
  const reader = new Reader(bytes);
  let piece = "";
  let score = 0;
  let type = NORMAL;
  while (!reader.done) {
    const tag = reader.varint();
    const field = tag >>> 3;
    const wire = tag & 7;
    if (field === 1 && wire === 2) piece = utf8.decode(reader.bytesField());
    else if (field === 2 && wire === 5) score = reader.float();
    else if (field === 3 && wire === 0) type = reader.varint();
    else reader.skip(wire);
  }
  return { piece, score, type };
}

function parseNormalizer(bytes) {
  const reader = new Reader(bytes);
  let addDummyPrefix = true;
  while (!reader.done) {
    const tag = reader.varint();
    const field = tag >>> 3;
    const wire = tag & 7;
    if (field === 3 && wire === 0) addDummyPrefix = reader.varint() !== 0;
    else reader.skip(wire);
  }
  return addDummyPrefix;
}

function parseModel(bytes) {
  const reader = new Reader(bytes);
  const pieces = [];
  let addDummyPrefix = true;
  while (!reader.done) {
    const tag = reader.varint();
    const field = tag >>> 3;
    const wire = tag & 7;
    if (field === 1 && wire === 2) pieces.push(parsePiece(reader.bytesField()));
    else if (field === 4 && wire === 2) addDummyPrefix = parseNormalizer(reader.bytesField());
    else reader.skip(wire);
  }
  return { pieces, addDummyPrefix };
}

/** Length in UTF-16 units of the character ending at `end` (surrogate pairs count as one). */
function charLengthEndingAt(text, end) {
  const code = text.charCodeAt(end - 1);
  return code >= 0xdc00 && code <= 0xdfff && end >= 2 ? 2 : 1;
}

export class SentencePiece {
  /** @param {Uint8Array} model serialized sentencepiece ModelProto */
  constructor(model) {
    const parsed = parseModel(model);
    this.pieces = parsed.pieces;
    this.addDummyPrefix = parsed.addDummyPrefix;
    this.unkId = 0;
    this.ids = new Map();
    this.byteIds = new Map();

    let minScore = Infinity;
    let longest = 1;
    this.pieces.forEach((piece, id) => {
      if (piece.type === NORMAL || piece.type === USER_DEFINED) {
        this.ids.set(piece.piece, id);
        longest = Math.max(longest, piece.piece.length);
        minScore = Math.min(minScore, piece.score);
      } else if (piece.type === BYTE) {
        this.byteIds.set(parseInt(piece.piece.slice(3, 5), 16), id);
      } else if (piece.type === UNKNOWN) {
        this.ids.delete(piece.piece);
      }
    });
    this.maxPieceLength = longest;
    this.unkScore = minScore - UNK_PENALTY;
  }

  get vocabSize() {
    return this.pieces.length;
  }

  /** @returns {number[]} */
  encode(text) {
    if (text === "") return [];
    let normalized = text.replaceAll(" ", SPACE);
    if (this.addDummyPrefix) normalized = SPACE + normalized;

    // Viterbi: best[i] = best score for the first i UTF-16 units, back[i] = start of the last piece.
    const length = normalized.length;
    const best = new Float64Array(length + 1).fill(-Infinity);
    const back = new Int32Array(length + 1).fill(-1);
    best[0] = 0;

    for (let end = 1; end <= length; end++) {
      const earliest = Math.max(0, end - this.maxPieceLength);
      for (let start = earliest; start < end; start++) {
        if (best[start] === -Infinity) continue;
        const id = this.ids.get(normalized.slice(start, end));
        if (id === undefined) continue;
        const score = best[start] + this.pieces[id].score;
        if (score > best[end]) {
          best[end] = score;
          back[end] = start;
        }
      }
      if (best[end] === -Infinity) {
        const start = end - charLengthEndingAt(normalized, end);
        if (best[start] !== -Infinity) {
          best[end] = best[start] + this.unkScore;
          back[end] = start;
        }
      }
    }

    const spans = [];
    for (let end = length; end > 0; ) {
      const start = back[end];
      if (start < 0) break;
      spans.push([start, end]);
      end = start;
    }
    spans.reverse();

    const out = [];
    const encoder = new TextEncoder();
    for (const [start, end] of spans) {
      const piece = normalized.slice(start, end);
      const id = this.ids.get(piece);
      if (id !== undefined) {
        out.push(id);
        continue;
      }
      const bytes = encoder.encode(piece);
      if ([...bytes].every((b) => this.byteIds.has(b))) {
        for (const b of bytes) out.push(this.byteIds.get(b));
      } else {
        out.push(this.unkId);
      }
    }
    return out;
  }

  /** @param {number[]} ids */
  decode(ids) {
    const out = [];
    let pending = [];
    const flush = () => {
      if (pending.length) {
        out.push(utf8.decode(new Uint8Array(pending)));
        pending = [];
      }
    };
    for (const id of ids) {
      const piece = this.pieces[id];
      if (!piece) continue;
      if (piece.type === BYTE) {
        pending.push(parseInt(piece.piece.slice(3, 5), 16));
        continue;
      }
      flush();
      if (piece.type === NORMAL || piece.type === USER_DEFINED) out.push(piece.piece);
    }
    flush();
    return out.join("").replaceAll(SPACE, " ").replace(/^ /, "");
  }
}
