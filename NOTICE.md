# Notices

This repository's code is MIT-licensed (`LICENSE`). The notices below cover the data, models, and libraries `@tilawa/core` ships or is built from across current (`3.x`) and historical (`0.x`–`2.x`) releases. The old Python harness `lab/` was removed from the tree; it is in history at [`2a29b3b`](https://github.com/yazinsai/tilawa/tree/2a29b3b/lab).

## `@tilawa/core` 3.x (Tilawa v6)

`@tilawa/core` `3.0.0` and later ship **only** the independently redesigned Tilawa v6 stack (`tilawa-v6-lite-int8@2`, `tilawa-v6-verifier-int8@2`, and `assets/ref-v6-45.json`). Every legacy design item from earlier releases (the `tilawa-atomic-v3` 38-token alphabet, the multi-head v2/v3 output layout, the legacy two-score `gating.ts` confirmation rule, and the word-boundary blank-merge path) has been removed from the shipped SDK, models, and platform bundles.

- **Weights and SDK code:** The [MIT licence](LICENSE) covers the `@tilawa/core` 3.x TypeScript/native SDK code and both Tilawa v6 ONNX models (`tilawa-v6-lite-int8@2` and `tilawa-v6-verifier-int8@2`). Include the copyright and permission notice when redistributing these weights. Third-party data and reference assets retain their own terms.
- **Acoustic design & provenance:** Tilawa v6 uses an independently designed 45-token Hafs phonological inventory (`tilawa-hafs-v6-45`), a 4-head streaming Conformer/Zipformer encoder (`stream_phonemes`, `vad_probs`, `prosody_holds`, `signal_quality`), a 3-head local bidirectional acoustic verifier (`verifier_phonemes`, `verifier_holds`, `verifier_quality`), and a calibrated L2-regularized logistic confirmation gate (`v6-gate.ts`). No Quran Lab code, weights, tokenizers, labels, or model outputs were used anywhere in training or shipping v6.
- **Training data:** Both v6 models were trained under Tilawa's licensing and consent firewall (no NPL datasets, no non-commercial datasets, no non-consented recordings, and no `help-eval` or `field-eval-v2` leakage; see `docs/model-card.md` for Cycle 1 clip-level `gold-per-v1` overlap), matching the sources recorded in `packages/tilawa-core/src/models-v6.json`:
  - **ArVoice** (`MBZUAI/ArVoice`), licensed **CC-BY-4.0**.
  - **tlog** (`tarteel-ai/tlog`), by Tarteel, licensed **CC-BY-4.0**.
  - `Salama1429/tarteel-ai-everyayah-Quran`, licensed **CC-BY-4.0** (dataset card; MIT metadata).
  - `obadx/muaalem-annotated-v3` (raw audio only, skipping legacy `phonemes`/`sifat` columns), licensed **MIT**.
  - `fawazahmed0/quran-audio`, licensed **CC0-1.0**.
  - `rabah2026/Quran-Ayah-Corpus`, licensed **Apache-2.0**.
  - `zaibihassan/Quranic-Recitation-Data`, licensed **Apache-2.0**.
  - Consented learner training recordings from tilawa.dev (`help/v1` training split verified against `2026-09-30` CC-BY-4.0 submissions and 46 of 60 eligible consented `field-dev-v2` contributors, owning up to 61 sessions; streaming model only, not redistributed, strictly disjoint from `help-eval` and `field-eval-v2`; the verifier was trained on the earlier 2,357.89h open-corpus set with no learner audio).
- **Noise & room impulse responses:** **OpenSLR-28 (`RIRS_NOISES`)**, licensed **Apache-2.0**.
- **Architecture & training method:** Streaming Zipformer2 encoder architecture and export tooling from **k2-fsa icefall** (`k2-fsa/icefall`, **Apache-2.0**). Both v6 models were trained directly (multi-head CTC, VAD, prosodic holds, and signal quality; no teacher KD logits in student training, with ~95 hours of recovered phone/learner audio using two-model as-spoken transcripts) using alignments from a from-scratch bidirectional Zipformer2 aligner (`bootstrap-zipformer-r2.pt`) paired with **w2v-BERT 2.0** (`facebook/w2v-bert-2.0`, **MIT**, fine-tuned solely on Tilawa's open-licensed clean-room corpus).
- **Quran text (`assets/ref-v6-45.json`):** Derived from the **Tanzil** Uthmani Quran text (`Copyright (C) 2007-2021 Tanzil Project`, **CC-BY-3.0**, `https://tanzil.net`, `https://tanzil.net/updates/`). Reproduced verbatim with attribution per Tanzil's terms. Phonemized into `tilawa-hafs-v6-45` via `tools/build_ref_v6.py` using **quran-transcript** (`obadx/quran-transcript`, 0.6.4, **MIT**); the madd-rule annotation table structure builds on Tilawa's own prior reference tooling.
- **Non-Quran phrases (`assets/phrases-v1.json`):** Derived from **quran-transcript** (`obadx/quran-transcript`, 0.6.4, **MIT**) and normalized into `tilawa-hafs-v6-45` at runtime.
- **ONNX Runtime** (`microsoft/onnxruntime`, **MIT**): inference peer dependency.
- **QuickJS** (**MIT**, Android SDK) and **JavaScriptCore** (Apple OS framework, Swift SDK): embedded JS runtime for native SDKs.
- **Score helper:** `scoreRecitation` (`packages/tilawa-core/src/score.ts`) is adapted from [Mr70da/tilawati](https://github.com/Mr70da/tilawati) (`src/engine/score.ts`, MIT, Copyright (c) 2026 Mr70da), with two scoring rules from [Tilawi/quran-asr](https://github.com/Tilawi/quran-asr) (`src/judge.ts`, MIT, Copyright (c) 2025-2026 Muhammed Durakovic).

## `@tilawa/core` 1.x and 2.x (historical / retired)

The notices below are retained verbatim for historical releases (`1.x` and `2.x`), which are no longer shipped in `@tilawa/core` 3.0+.

The engine (`packages/tilawa-core/src/engine/`, `packages/tilawa-core/src/runtime/`) is copied from the research engine in this repository (`packages/core/`, `packages/sdk/`) at a pinned commit, unmodified apart from import paths, and released here under this repository's MIT licence. `packages/tilawa-core/src/engine/SOURCE.json` records the source commit and file hashes.

### Design credit: Quran Lab (applicable to 2.x only)

In `@tilawa/core` 2.x, the 38-symbol phoneme alphabet (`tilawa-atomic-v3`), the output-head layout of the v2 and v3 models, and the two-score confirmation rule in `packages/core/src/gating.ts` were informed by the public description in Quran Lab's TajweedFormer V4 model card. No Quran Lab code, weights, audio, labels or model outputs were used to train the v2, v3 or v5 models; their training data is listed below and in the [model card](docs/model-card.md). All three items were removed in `@tilawa/core` 3.0.0.

### Tilawa v5 (2.5.x)

The [MIT licence](LICENSE) covers Tilawa’s weights for the v5 word verifier (`tilawa-v5-word-microscope-int8@1`) and both v3 trackers (`tilawa-v3-full-c16-l256-int8@1` and `tilawa-v3-lite-c16-l256-int8@1`). Include the copyright and permission notice when redistributing these weights. Third-party data and reference assets retain their own terms. See the [model card](docs/model-card.md) for source credits.

### The v2 models (retired)

The v2 models were retired on 20 December 2026 and are no longer distributed.

The v2 listener models (`tilawa-v2-full-c16-l128-int8`, `tilawa-v2-lite-c16-l128-int8`) are trained on the sources below. Their attribution terms apply to redistributions of the models. The weights are released under **CC BY 4.0** (see `docs/model-card.md`). Their reference, `assets/ref-v3.json`, is phonemized from the Tanzil text with quran-transcript (both credited below).

- **tlog** (`tarteel-ai/tlog`), by Tarteel, licensed **CC-BY-4.0**.
- `Salama1429/tarteel-ai-everyayah-Quran`, `azizbekphd/ikhlas_recitations`, `obadx/muaalem-annotated-v3`, `obadx/qdat` and `sobolev210/quran-recitation-errors`, licensed **MIT**.
- `fawazahmed0/quran-audio`, licensed **CC0-1.0**.
- `rabah2026/Quran-Ayah-Corpus` and `zaibihassan/Quranic-Recitation-Data`, licensed **Apache-2.0**.
- Consented contributor recordings from tilawa.dev (`help/v1`, `field-dev-v2`), not redistributed.

### The 1.0 models (`models: "v1"` in 2.x)

The 1.0 listener models (`spliced-clean`, `spliced-clean-lite`) and their reference data are built from the works below. Their attribution terms apply to redistributions of the models and assets. The `spliced-clean` and `spliced-clean-lite` weights themselves are released under **CC BY 4.0** (see `docs/model-card.md`).

- **tlog** (`tarteel-ai/tlog`), by Tarteel, licensed **CC-BY**: training and evaluation audio. The test clip `packages/tilawa-core/test/fixtures/tlog-clean-00010-630.wav` (not shipped in the package) comes from tlog.
- **Quranic Universal Ayahs** and the **QUD alignment benchmark** (`QUD-Technologies/quranic-universal-ayahs`), by QUD Technologies, licensed **CC-BY**: training and evaluation audio and alignments.
- **muaalem** (`obadx/muaalem-model-v3_2` at revision `01a1ef9f`, run with the `quran-muaalem` 0.2.2 package), both licensed **MIT**: the teacher the listener is distilled from, and its phoneme inventory (`muaalem-v3_2-phonemes`). Later releases of the `quran-muaalem` package (0.3.0 on) are under the Quran Muaalem License (QML) 1.0; the 1.0 models were built before that change, from the MIT versions named here.
- **quran-transcript** (`obadx/quran-transcript`, 0.6.4), licensed **MIT**: the phonemization behind `assets/ref-v3.json`, `assets/ref-v2.json` and `assets/phrases-v1.json`.
- **k2-fsa icefall** (`k2-fsa/icefall`), licensed **Apache-2.0**: the streaming Zipformer architecture, training recipe and ONNX export. The full tier is initialised from icefall's LibriSpeech streaming Zipformer.
- **Tanzil** (tanzil.net): the Uthmani Quran text the reference is derived from. Tanzil's terms ask that the text be reproduced verbatim, with Tanzil credited as its source and a link to tanzil.net.
- **ONNX Runtime** (`microsoft/onnxruntime`, MIT): inference. It is a peer dependency, installed by the app.

## Web demo and lab pages (not part of `@tilawa/core`)

- **[Digital Khatt V2 Font](https://qul.tarteel.ai/resources/font/digital-khatt-v2-font)**, from Tarteel's Quranic Universal Library (QUL). Copyright (c) 2020-2024 Amine Anane, (c) 2024 Tarteel Inc. Licensed under the **SIL Open Font License 1.1**. The copies in `web/frontend/fonts/` and `modal/lab_web/fonts/` are modified by `tools/quran_font.py`, with the licence beside them.
- **[Digital Khatt (KFGQPC V2 1421H print) layout](https://qul.tarteel.ai/resources/mushaf-layout/digital-khatt-kfgqpc-v2-1421h-print-layout)** and **[Digital Khatt V2 script, word by word](https://qul.tarteel.ai/resources/quran-script/digital-khatt-v2-script-word-by-word)**, from QUL: the page starts and line breaks in `web/frontend/public/mushaf.json`.

## 0.x engine and the old `lab/` harness (not part of `@tilawa/core` 1.x, 2.x, or 3.x)

The 0.x package and the Python harness in `lab/` (removed; see [`2a29b3b`](https://github.com/yazinsai/tilawa/tree/2a29b3b/lab)) used the models and data below. Nothing from them ships in `@tilawa/core` 1.x, 2.x, or 3.x.

### Acknowledgements

- **Quran-Lab** ([`Quran-Lab/zipformer_p-arabic-v3`](https://huggingface.co/Quran-Lab/zipformer_p-arabic-v3), author Muno459 / Quran-Lab): streaming Zipformer2-CTC acoustic model, 251-token vocabulary, phoneme lexicon (`quran_text2phoneme.json`), and eval/export scripts. NPL-1.2 §6 does not require attribution; we credit them anyway. Full text: [`licenses/NPL-1.2.txt`](licenses/NPL-1.2.txt).
- **alketab** ([ملقّن القرآن](https://prompter.alketab.app/), `@alketab/quran-engine`): design source for the recitation pipeline specified in `lab/docs/specs/recitation-engine-spec.md`. The phoneme corpus in `lab/data/zipformer/quran.json` comes from alketab (itself derived from Quran-Lab's `quran_text2phoneme.json`). Nothing from the recovered alketab engine remains in this repository. The 0.x `packages/tilawa-core/src/recitation/` (removed in 1.0) was a clean-room MIT reimplementation from that spec plus the dump-vector oracles in `lab/docs/specs/vectors/` (dumped from the original engine before its removal at `e172b79`). Licence of the original engine was unstated; we grant no licence to that recovered source.
- **k2 / icefall** (Apache-2.0) and **lhotse** (Apache-2.0): Zipformer training and export stack.
- **onnxruntime** (MIT): ONNX inference.
- Training audio for our fine-tunes: EveryAyah (`tarteel-ai/everyayah` / `greentechapps/everyayah_curated_1s_20s`, MIT); QUA (`hetchyy/quranic-universal-ayahs`, CC-BY-4.0); Iqra (`IqraEval/Iqra_train`, unstated); RetaSy (`RetaSy/quranic_audio_dataset`, unstated); TLOG (`tarteel-ai/tlog`, unstated). QuranTTS (`Quran-Lab/QuranTTS`, NPL-1.2) is excluded. See `lab/docs/plans/2026-09-14-sota-tilawa.md` §3.1 and `lab/scripts/prepare_zipformer_data_modal.py`.

### Licensing of 0.x model artefacts

These artefacts are **NPL-1.2 Derivatives** of Quran-Lab's Work. NPL-1.2 §7 is share-alike: a Derivative includes models trained, fine-tuned, or *evaluated* with the Work, and datasets, lexicons, or label sets produced from it. They are **not** covered by this repository's MIT licence:

- `lab/data/zipformer/quran_phoneme_zipformer.onnx` (byte-identical to Quran-Lab `zipformer_p_arabic_v3.1.int8.onnx`)
- Fine-tuned checkpoints (`ft-*`)
- Blended model `interp-gentle-a0.5` (0.5 v3.1 + 0.5 ft-gentle), the previous default
- Default model `a0w-ep1-a0.5` (`zipformer_a0w_ep1_a05.int8.onnx`: 0.5 v3 + 0.5 a0w-w2 epoch 1, fine-tuned on the training audio above; int8, with an extra encoder-frame output), distributed with `NPL-1.2.txt` at the `zipformer-a0w-ep1-a0.5` GitHub release
- 251-token vocabulary `lab/experiments/zipformer-ctc/tokens.txt`
- Phoneme lexicon in `lab/data/zipformer/quran.json`
- Training labels produced from that lexicon
- Copied eval scripts in `lab/experiments/zipformer-ctc/reference_tools/` (already marked NPL-1.2)

NPL-1.2 §§3/5/9: you may not charge for the Work or any feature it powers; hosted use is free or cost recovery only. Every Derivative must be distributed under NPL-1.2 (or a later Quran-Lab version). See [`licenses/NPL-1.2.txt`](licenses/NPL-1.2.txt).

Repository code and non-derived assets remain MIT.
