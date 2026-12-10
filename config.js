/**
 * Static configuration shared by the UI (main.js) and the worker.
 * Tiny on purpose: this is part of the < 100 KB first paint.
 */

/** Pinned onnxruntime-web build, loaded lazily from inside the worker. */
export const ORT_VERSION = "1.31.1";
export const ORT_CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
/** Plain WASM build (≈15 MB wasm). */
export const ORT_WASM_MODULE = `${ORT_CDN}ort.wasm.min.mjs`;
/** WASM + WebGPU build (≈30 MB wasm); only fetched when `navigator.gpu` exists. */
export const ORT_WEBGPU_MODULE = `${ORT_CDN}ort.webgpu.min.mjs`;

/**
 * Pocket TTS ONNX exports (single streaming-step graph, int8, tokenizer + voices
 * bundled in assets.json). Hosted with CORS enabled, so the browser can fetch them.
 * https://huggingface.co/thewh1teagle/pocket-tts-onnx
 */
export const MODEL_REPO = "https://huggingface.co/thewh1teagle/pocket-tts-onnx/resolve/main";

export const CACHE_NAME = "pocket-tts-demo-v1";

/** defaultVoice / defaultSeed: the starting voice and (fixed, reproducible) seed per language. Clear the seed field for a random take. */
export const LANGUAGES = {
  en: { label: "English", dir: "en", sizeMB: 177, voices: ["alba", "anna", "michael"], defaultVoice: "alba", defaultSeed: 0 },
  fr: { label: "Français (French)", dir: "fr", sizeMB: 402, voices: ["estelle", "javert"], defaultVoice: "javert", defaultSeed: 0 },
  de: { label: "Deutsch (German)", dir: "de", sizeMB: 174, voices: ["alba", "juergen"], defaultVoice: "alba", defaultSeed: 0 },
  es: { label: "Español (Spanish)", dir: "es", sizeMB: 174, voices: ["javert", "lola"], defaultVoice: "lola", defaultSeed: 0 },
  pt: { label: "Português (Portuguese)", dir: "pt", sizeMB: 174, voices: ["alba", "rafael"], defaultVoice: "alba", defaultSeed: 1 },
  it: { label: "Italiano (Italian)", dir: "it", sizeMB: 174, voices: ["alba", "giovanni"], defaultVoice: "alba", defaultSeed: 0 },
};

/**
 * Extra voices, available in every language: the Kyutai voice recordings
 * (https://huggingface.co/kyutai/tts-voices) encoded with each language's own voice encoder by
 * tools/encode-voices.mjs, shipped as models/voices/<lang>/<name>.f16 (about 258 KB each).
 * Verified: this reproduces the built-in voices of the bundles exactly. "NC" = non-commercial licence.
 */
export const EXTRA_VOICES = {
  alba: { license: "CC BY 4.0", credit: "Alba MacKenna" },
  estelle: { license: "CC0", credit: "Kyutai" },
  anna: { license: "CC BY 4.0", credit: "VCTK" },
  azelma: { license: "CC BY 4.0", credit: "VCTK" },
  bill_boerst: { license: "CC0", credit: "voice-zero" },
  caro_davy: { license: "CC0", credit: "voice-zero" },
  charles: { license: "CC BY 4.0", credit: "VCTK" },
  cosette: { license: "CC BY-NC 4.0", credit: "Expresso" },
  eponine: { license: "CC BY 4.0", credit: "VCTK" },
  eve: { license: "CC BY 4.0", credit: "VCTK" },
  fantine: { license: "CC BY 4.0", credit: "VCTK" },
  george: { license: "CC BY 4.0", credit: "VCTK" },
  jane: { license: "CC BY 4.0", credit: "VCTK" },
  jean: { license: "CC BY-NC 4.0", credit: "EARS" },
  javert: { license: "CC0", credit: "Unmute voice donation" },
  marius: { license: "CC0", credit: "Unmute voice donation" },
  mary: { license: "CC BY 4.0", credit: "VCTK" },
  michael: { license: "CC BY 4.0", credit: "VCTK" },
  paul: { license: "CC BY 4.0", credit: "VCTK" },
  peter_yearsley: { license: "CC0", credit: "voice-zero" },
  stuart_bell: { license: "CC0", credit: "voice-zero" },
  vera: { license: "CC BY 4.0", credit: "VCTK" }
};

/** Quick-test sentences so nobody has to type on a phone: short / medium / long. */
export const PRESETS = {
  en: {
    short: "Hi there! How are you doing today?",
    medium: "The quick brown fox jumps over the lazy dog, while the sun slowly sets behind the distant mountains.",
    long: "Speech synthesis has come a long way in recent years. Today, a small neural network can run entirely inside your web browser, turning plain text into natural sounding speech without ever sending a single word to a server. That means better privacy, lower latency, and the freedom to work offline. Of course, how well it performs depends on the device in your hands, which is exactly what this page is designed to measure.",
  },
  fr: {
    short: "Bonjour ! Comment allez-vous aujourd'hui ?",
    medium: "Le renard brun et rapide saute par-dessus le chien paresseux, pendant que le soleil se couche lentement derrière les montagnes.",
    long: "La synthèse vocale a beaucoup progressé ces dernières années. Aujourd'hui, un petit réseau de neurones peut fonctionner entièrement dans votre navigateur, et transformer du texte en parole naturelle sans envoyer le moindre mot à un serveur. C'est meilleur pour la confidentialité, plus rapide, et cela fonctionne même hors ligne. Bien sûr, les performances dépendent de l'appareil que vous tenez en main, et c'est précisément ce que cette page permet de mesurer.",
  },
  de: {
    short: "Hallo! Wie geht es dir heute?",
    medium: "Der schnelle braune Fuchs springt über den faulen Hund, während die Sonne langsam hinter den fernen Bergen untergeht.",
    long: "Die Sprachsynthese hat in den letzten Jahren enorme Fortschritte gemacht. Heute kann ein kleines neuronales Netz vollständig in deinem Browser laufen und Text in natürlich klingende Sprache verwandeln, ohne dass ein einziges Wort an einen Server gesendet wird. Das bedeutet mehr Datenschutz, geringere Latenz und die Freiheit, auch offline zu arbeiten. Wie gut das funktioniert, hängt natürlich vom jeweiligen Gerät ab, und genau das soll diese Seite messen.",
  },
  es: {
    short: "¡Hola! ¿Cómo estás hoy?",
    medium: "El rápido zorro marrón salta sobre el perro perezoso, mientras el sol se oculta lentamente detrás de las montañas lejanas.",
    long: "La síntesis de voz ha avanzado mucho en los últimos años. Hoy, una pequeña red neuronal puede funcionar por completo dentro de tu navegador y convertir texto en voz natural sin enviar ni una sola palabra a un servidor. Eso significa más privacidad, menor latencia y la libertad de trabajar sin conexión. Por supuesto, el rendimiento depende del dispositivo que tengas en la mano, y eso es exactamente lo que esta página sirve para medir.",
  },
  pt: {
    short: "Olá! Como você está hoje?",
    medium: "A rápida raposa marrom pula sobre o cão preguiçoso, enquanto o sol se põe lentamente atrás das montanhas distantes.",
    long: "A síntese de voz avançou muito nos últimos anos. Hoje, uma pequena rede neural pode funcionar inteiramente no seu navegador e transformar texto em fala natural sem enviar uma única palavra a um servidor. Isso significa mais privacidade, menor latência e a liberdade de trabalhar offline. Claro, o desempenho depende do dispositivo que você tem em mãos, e é exatamente isso que esta página foi feita para medir.",
  },
  it: {
    short: "Ciao! Come stai oggi?",
    medium: "La rapida volpe marrone salta sopra il cane pigro, mentre il sole tramonta lentamente dietro le montagne lontane.",
    long: "La sintesi vocale ha fatto grandi progressi negli ultimi anni. Oggi una piccola rete neurale può funzionare interamente nel tuo browser e trasformare il testo in voce naturale senza inviare nemmeno una parola a un server. Questo significa più privacy, minore latenza e la libertà di lavorare offline. Naturalmente le prestazioni dipendono dal dispositivo che hai in mano, ed è esattamente ciò che questa pagina serve a misurare.",
  },
};

/**
 * Measured-best sampling defaults per language/voice, keyed "<lang>/<voice id>" (voice ids as in the
 * voice dropdown: "bundle:<name>" or "voice:<name>"). Missing entries fall back to the model's own
 * defaults.
 *
 * Basis: a sweep of 540 takes (every language and voice x temperature 0.3/0.5/0.7/0.9 x decode steps 1/2
 * x 4 seeds x short+medium preset), scored with quality.js ("did the model signal end-of-speech and
 * produce enough audio"). Findings: 1 decode step is never worse than 2; temperature 0.7 is the best
 * or tied-best for every non-English voice; English completes 8/8 at any temperature, so it keeps the
 * model's steadier 0.3. Temperature 0 never finishes. Residual failures (~1 in 8 takes) remain for
 * de/juergen, es/javert and es/lola: the Take quality indicator flags them. The extra voices use the
 * model's own default (0.7, English 0.3), which is what the sweep found best for the bundle voices.
 */
const T07 = { temperature: 0.7, decodeSteps: 1 };
export const VOICE_DEFAULTS = {
  "en/bundle:alba": { temperature: 0.3, decodeSteps: 1 },
  "en/bundle:anna": { temperature: 0.3, decodeSteps: 1 },
  "en/bundle:michael": { temperature: 0.3, decodeSteps: 1 },
  "fr/bundle:estelle": T07,
  "fr/bundle:javert": T07,
  "de/bundle:alba": T07,
  "de/bundle:juergen": T07,
  "es/bundle:javert": T07,
  "es/bundle:lola": T07,
  "pt/bundle:alba": T07,
  "pt/bundle:rafael": T07,
  "it/bundle:alba": T07,
  "it/bundle:giovanni": T07,
};

/* ───────────────────────── model frameworks ───────────────────────── */

/**
 * Model frameworks that can be compared with the same telemetry:
 *  - "pocket": Kyutai Pocket TTS (100M) exported to ONNX, run with onnxruntime-web (tts.worker.js)
 *  - "ptts":   Gradium Phonon models run by the Rust/WASM runtime `phonon-tts` (xn-ptts), vendored
 *              in vendor/phonon-tts and driven by phonon-engine.js
 */
export const FRAMEWORKS = {
  pocket: { label: "pocket-tts (ONNX Runtime Web)" },
  ptts: { label: "ptts-wasm (Rust/WASM, Phonon)" },
};

/** Pinned commit of the public Apache-2.0 Phonon model (the gated 40m models have to be downloaded locally). */
const PHONON_31M_SHA = "0a1604157a6c659480e779361a61f809451d0d49";
const FIVE = ["en", "fr", "de", "es", "pt"];

/**
 * Phonon checkpoints for the ptts-wasm framework (https://huggingface.co/collections/gradium/phonon).
 * Files are looked up under models/phonon/<id>/ first (config.json, tokenizer.json, model.q8.gguf,
 * default-voice.safetensors); public models fall back to Hugging Face. The 40m models are gated
 * (CC BY-NC 4.0, non-commercial): download them with ./download-phonon.sh.
 */
export const PTTS_MODELS = {
  "phonon-31m-en": { label: "Phonon 31m · English", repo: "gradium/phonon-31m-en", sha: PHONON_31M_SHA, langs: ["en"], license: "Apache-2.0", sizeMB: 65, gated: false },
  "phonon-40m-en": { label: "Phonon 40m · English", repo: "gradium/phonon-40m-en", langs: ["en"], license: "CC BY-NC 4.0", sizeMB: 75, gated: true },
  "phonon-40m-fr": { label: "Phonon 40m · French", repo: "gradium/phonon-40m-fr", langs: ["fr"], license: "CC BY-NC 4.0", sizeMB: 75, gated: true },
  "phonon-40m-de": { label: "Phonon 40m · German", repo: "gradium/phonon-40m-de", langs: ["de"], license: "CC BY-NC 4.0", sizeMB: 75, gated: true },
  "phonon-40m-es": { label: "Phonon 40m · Spanish", repo: "gradium/phonon-40m-es", langs: ["es"], license: "CC BY-NC 4.0", sizeMB: 75, gated: true },
  "phonon-40m-pt": { label: "Phonon 40m · Portuguese", repo: "gradium/phonon-40m-pt", langs: ["pt"], license: "CC BY-NC 4.0", sizeMB: 75, gated: true },
  "phonon-40m-multilingual": { label: "Phonon 40m · multilingual", repo: "gradium/phonon-40m-multilingual", langs: FIVE, license: "CC BY-NC 4.0", sizeMB: 75, gated: true },
};

/** Speaking pace of Phonon models: the checkpoint's `duration_delta` conditioner (negative = faster). */
export const PTTS_PACE = { min: -0.5, max: 0.5, step: 0.05, default: 0 };
