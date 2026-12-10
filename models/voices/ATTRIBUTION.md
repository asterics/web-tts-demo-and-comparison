# Voice attribution and licences

The extra voices in `models/voices/` are embeddings of the recordings in
[kyutai/tts-voices](https://huggingface.co/kyutai/tts-voices), computed by `tools/encode-voices.mjs`.
Each embedding is a derivative of its source recording and keeps that recording's licence:

| voice | source recording | licence | credit |
|---|---|---|---|
| alba | `alba-mackenna/casual.wav` | CC BY 4.0 | Alba MacKenna |
| estelle | `unmute-prod-website/developpeuse-3.wav` | CC0 | Kyutai |
| anna | `vctk/p228_023_enhanced.wav` | CC BY 4.0 | VCTK |
| azelma | `vctk/p303_023_enhanced.wav` | CC BY 4.0 | VCTK |
| bill_boerst | `voice-zero/bill_boerst.wav` | CC0 | voice-zero |
| caro_davy | `voice-zero/caro_davy.wav` | CC0 | voice-zero |
| charles | `vctk/p254_023_enhanced.wav` | CC BY 4.0 | VCTK |
| cosette | `expresso/ex04-ex02_confused_001_channel1_499s.wav` | CC BY-NC 4.0 | Expresso |
| eponine | `vctk/p262_023_enhanced.wav` | CC BY 4.0 | VCTK |
| eve | `vctk/p361_023_enhanced.wav` | CC BY 4.0 | VCTK |
| fantine | `vctk/p244_023_enhanced.wav` | CC BY 4.0 | VCTK |
| george | `vctk/p315_023_enhanced.wav` | CC BY 4.0 | VCTK |
| jane | `vctk/p339_023_enhanced.wav` | CC BY 4.0 | VCTK |
| jean | `ears/p010/freeform_speech_01_enhanced.wav` | CC BY-NC 4.0 | EARS |
| javert | `voice-donations/Butter.wav` | CC0 | Unmute voice donation |
| marius | `voice-donations/Selfie.wav` | CC0 | Unmute voice donation |
| mary | `vctk/p333_023_enhanced.wav` | CC BY 4.0 | VCTK |
| michael | `vctk/p360_023_enhanced.wav` | CC BY 4.0 | VCTK |
| paul | `vctk/p259_023_enhanced.wav` | CC BY 4.0 | VCTK |
| peter_yearsley | `voice-zero/peter_yearsley.wav` | CC0 | voice-zero |
| stuart_bell | `voice-zero/stuart_bell.wav` | CC0 | voice-zero |
| vera | `vctk/p229_023_enhanced.wav` | CC BY 4.0 | VCTK |

- **CC BY 4.0** (VCTK, alba-mackenna): attribution required. VCTK: Voice Cloning Toolkit, University of Edinburgh (https://datashare.ed.ac.uk/handle/10283/3443).
- **CC0**: no restrictions (voice-zero, Unmute voice donations, Kyutai's own recordings).
- **CC BY-NC 4.0** (cosette = Expresso, jean = EARS): **non-commercial use only**. The app marks these in the voice list; remove them from `EXTRA_VOICES` in `config.js` and delete their `.f16` files for a commercial deployment.
- Some recordings are `*_enhanced.wav`, cleaned by Kyutai with ai-coustics (see the tts-voices README).
- The built-in voices of the model bundles (`alba`, `anna`, `michael`, `estelle`, `javert`, `juergen`, `lola`, `rafael`, `giovanni`) come with the model files (CC BY 4.0, Kyutai Pocket TTS).
- Not included: the source recordings of `juergen`, `lola`, `rafael` and `giovanni` live in the gated `kyutai/pocket-tts` repo, so these four exist only in their own language.

## Phonon (ptts-wasm framework)
- `vendor/phonon-tts`: npm package `phonon-tts` 0.8.4, MIT OR Apache-2.0 (licences and `THIRD_PARTY_LICENSES.md` are included).
- Phonon 31m: Apache-2.0. Phonon 40m models: CC BY-NC 4.0 (non-commercial, gated, not redistributed here).
- Voice catalog `gradium/phonon-voices`: Apache-2.0, fetched at runtime; `phonon-voices.js` is a pinned index of it.
