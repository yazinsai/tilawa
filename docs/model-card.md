# Model card: the Tilawa listener models

The acoustic models behind `@tilawa/core`. They turn recitation audio into a live stream of phonemes, voice-activity probabilities, prosodic holds, and channel-quality signals, paired with a local bidirectional acoustic verifier and calibrated logistic confirmation gate.

`@tilawa/core` `3.0.0` ships **only** the [v6 Lite models](#v6-models-30). The [1.0 models](#10-models-legacy) section below covers the legacy 1.x models still hosted for older apps.

## v6 models (3.0+)

`tilawa-v6-lite-int8@2` (streaming encoder) + `tilawa-v6-verifier-int8@2` (local acoustic verifier) + `ref-v6-45.json` (`tilawa-hafs-v6-45`, 45-token phonological alphabet), the only model set shipped in `@tilawa/core` `3.0.0+`.

### At a glance

| | Streaming encoder (`lite`) | Local acoustic verifier | Reference (`ref-v6-45`) |
|---|---|---|---|
| Id | `tilawa-v6-lite-int8@2` | `tilawa-v6-verifier-int8@2` | `ref-v6-45` (`tilawa-hafs-v6-45`) |
| File | `models/tilawa-v6-lite-int8/2/model.onnx` | `models/tilawa-v6-verifier-int8/2/verifier.onnx` | `reference/ref-v6-45.json` |
| Size | 25,730,001 bytes (25.7 MB) | 13,692,713 bytes (13.7 MB) | 2,274,422 bytes (2.3 MB) |
| sha256 | `fa3afec750979740f4477cee9837f9fbe07290eea239e11743baddb06f19d8a0` | `292b3eb01361e3d6c43b4ab07f68770026708e74abd0f9b0a91fc95057299a2a` | `09d628ac59dde4dd5f2c6cb159a3019f1ac95761c012d2eea347991aadc8ee08` |
| Licence | MIT | MIT | CC-BY-3.0 (Tanzil text) / MIT (phonemization) |

All hashes, manifests, and calibrated confirmation-gate parameters are bundled in `packages/tilawa-core/src/models-v6.json`.

### Architecture (independently redesigned)

- **Alphabet (`tilawa-hafs-v6-45`, 45 tokens):** CTC blank + 28 Arabic consonants + 2 heavy allophones (`ɫ`, `ʀ`) + 2 concealed nasal allophones (`ŋ`, `ɱ`) + 6 vowels (`a i u ā ī ū`) + non-speech token (`§`) + 5 qalqalah releases (`Q T B J D`). No word-boundary token or blank-merge path.
- **Streaming encoder (`tilawa-v6-lite-int8`):** Causal streaming Zipformer2 (`k2-fsa/icefall`, Apache-2.0; 23.35M params, chunk 16 / left context 128 / right context 0; FP32 ONNX matches PyTorch with `0.000%` streaming PER delta, while int8 quantization has a `0.167%` PER delta vs PyTorch on the 20-clip parity slice). Inputs: 80-bin Kaldi log-mel filterbank + recurrent encoder states. Outputs (4 heads): `stream_phonemes` (40 ms, 45 classes), `vad_probs` (20 ms, 3 classes: pause / recitation / non-speech), `prosody_holds` (20 ms, 3 classes), and `signal_quality` (40 ms, 2 text-independent channel/SNR classes).
- **Local bidirectional verifier (`tilawa-v6-verifier-int8`):** 12.93M-param bidirectional Conformer (83-dim input: 80 CMVN log-mel bins + 2 energy channels + 1 target-span mask channel, int8 quantized with pointwise `MatMul` export and dynamic sinusoidal PE: 13.7 MB; FP32 export matches PyTorch within `<4.1e-5`, while int8 quantization introduces raw logit diffs up to 5.13). Outputs (3 heads): `verifier_phonemes` (20 ms, 45 classes), `verifier_holds` (20 ms, 3 classes), and `verifier_quality` (20 ms, 1 quality channel).
- **Confirmation gate (`v6-gate.ts`):** L2-regularized logistic calibration over multi-signal verifier + stream + prosody + VAD + signal-quality + error-fit/flank/length-normalized LLR features (`gate-c1-stream`). `wrong_word`, `omitted_word`, `skipped_passage`, and core vowel checks were fitted on contributor-disjoint practice data; `added_word` kept its conservative base gate parameters (with the positive verifier-LLR guard), and several pronunciation classes (`shadda`, `ghunna`, `qalqalah`, `makharij`, `tafkheem`) use hand-set conservative priors.

### Training & provenance

- **Training data:** Exclusively the 9 sources recorded in `packages/tilawa-core/src/models-v6.json` (for the streaming model: **1,890.87 effective post-filter training hours** out of 2,707.27 raw manifest hours, including **535.74 effective real-phone hours** before 55% phone upsampling and ~95 hours of as-spoken transcripts recovered via two-model agreement; the local verifier was trained on the earlier **2,357.89-hour** open-corpus set with zero learner audio; zero WSOLA speed perturbation; OpenSLR-28 Apache-2.0 noise/RIR augmentation): 7 public corpora (`MBZUAI/ArVoice` CC-BY-4.0, `tarteel-ai/tlog` CC-BY-4.0, `Salama1429/tarteel-ai-everyayah-Quran` CC-BY-4.0 per dataset card / MIT metadata, `obadx/muaalem-annotated-v3` MIT raw audio only, `fawazahmed0/quran-audio` CC0-1.0, `rabah2026/Quran-Ayah-Corpus` Apache-2.0, and `zaibihassan/Quranic-Recitation-Data` Apache-2.0) plus 2.26 hours of explicitly consented learner recordings (`help/v1` training split verified against raw `2026-09-30` CC-BY-4.0 consent submissions, and 46 of 60 eligible consented `field-dev-v2` contributors owning up to 61 sessions, excluding all non-consented sessions and all `help-eval`/`field-eval-v2` speakers and clips). Direct multi-head student training (no teacher KD logits in student training, though ~95 hours of recovered phone/learner audio use two-model as-spoken transcripts): two-model recovery paired a clean-room `facebook/w2v-bert-2.0` (MIT) acoustic labeler fine-tuned solely on Tilawa's clean-room corpus (3.24% clean / 4.14% phone val PER at the deployed checkpoint) with Tilawa's own from-scratch bidirectional Zipformer2 aligner (`bootstrap-zipformer-r2.pt`). Note that `tarteel-ai/tlog` has no true speaker IDs (so `tlog` holdouts are clip/hash-excluded rather than speaker-disjoint), and `gold-per-v1` exclusions in Cycle 1 were clip-level rather than full-speaker (11 `help/v1` speakers appeared in both training and 18 `gold-per-v1` clips; full speaker blocking has been added to `v6_firewall.py` for future runs).
- **Labeling model weights:** The w2v-BERT 2.0 labeler (`v6-c1-teacher-45`) is published under MIT as the [`models-v6-teacher`](https://github.com/yazinsai/tilawa/releases/tag/models-v6-teacher) release (16-bit, 1.16 GB, for research; not part of the SDK). It was trained on 347.44 raw hours from the 7 public corpora above, with no learner recordings. The Zipformer2 aligner's weights are not published.
- **Excluded:** Zero third-party recitation models, tokenizers, or non-commercial/NPL datasets; zero `QUD-Technologies/quranic-universal-ayahs`; zero `obadx/qdat` (held out in `qdat-bench`); zero `ikhlas_recitations`; zero `RetaSy`; zero non-consented recordings; zero `help-eval`, `field-eval-v2`, `lab-exam`, `zaibihassan` eval, `qud-*`, or `juz-1-13` recordings.
- **Reference text:** Derived from the Tanzil Uthmani Quran text (`Copyright (C) 2007-2021 Tanzil Project`, CC-BY-3.0, `https://tanzil.net`), phonemized with `obadx/quran-transcript` 0.6.4 (MIT) via `tools/build_ref_v6.py` and losslessly dictionary-packed (`2.27 MB`, 72.6% smaller than unpacked 8.29 MB, 100% exact round-trip equivalence in `loadReferenceIndex()`).

### Evaluation (`v6-c1-lite-45` + compressed `v6-m2-verifier-45` + `gate-c1-stream`)

None of the evaluation suites below were used for training or gate fitting (note that these benchmarks were reopened across development checkpoints to track progress, and `gold-per-v1` had clip-level rather than full-speaker exclusion on `help/v1`).

| Evaluation suite (not used for training or gate fitting) | Tilawa v6 Lite (`3.0.0`) |
|---|---|
| `help-eval` (388 real-learner clips, declared mode) | **93.3% precision** (**42 / 70** caught, **3** total false positives: **2** on 318 clean clips + **1** on mistake clips, **387 / 388** locked) |
| `help-eval` (388 real-learner clips, free mode) | **83.3% precision** (**20 / 70** caught, **2** warnings on 318 clean clips, **352 / 388** locked) |
| `field-eval-v2` (84 WebRTC sessions, 174 min) | **20** total warnings, **2** surviving denied warnings (0.057 / 5 min), **5 / 54** mistake hits (**4 / 27** previously confirmed + **1 / 27** previously user-missed), **32** tracking jumps |
| `lab-exam` phone-degraded planted mistakes (100 sessions, 427 min) | **444 / 532** caught (**83.5%**), **7** false warnings (0.082 / 5 min), **16.2× real-time** (1 CPU thread on integrated exam) |
| `lab-exam` studio planted mistakes (100 sessions, 427 min) | **479 / 532** caught (**90.0%**), **6** false warnings (0.070 / 5 min) |
| Continuous clean recitation suite #2 (15 reciters, 31 recordings, 560.15 clean min) | **7** false warnings (0.063 / 5 min: 3 `skipped_passage`, 2 `omitted_word`, 1 `wrong_word`, 1 `added_word`) |
| `zaibihassan` public reciters (clean; evaluation reciters held out from the `zaibihassan` training split) | **6** false warnings (0.089 / 5 min: 3 `wrong_word`, 2 `skipped_passage`, 1 `omitted_word`, 0 `added_word`) |
| `juz-1-13` continuous clean recitation (7.5 hours, 449 min) | **23** false warnings (0.256 / 5 min: 11 `added_word`, 8 `wrong_word`, 4 `omitted_word`, 0 `skipped_passage`) |
| `qud-alignment` (197.5 min clean) / `qud-mistakes-v1` (64 planted) | **7** clean warnings (3 `added_word`, 2 `skipped_passage`, 2 `wrong_word`) / **47 / 64** exact caught (**49 / 64** any class, 0 / 16 control FW) |
| `qdat-bench` (159 real-learner clips) | **6.11% PER**, **159 / 159 (100%)** locked, **1** warning |
| `gold-per-v1` (233 clips; 219 `help-eval`-disjoint; clip-excluded, not speaker-disjoint on `tlog`/11 `help` speakers) | **0** clean warnings; overall PER **11.25%** (**10.41%** on 219 `help-eval`-disjoint clips, 0 FW), `tlog` **7.08%**, real-phone **23.21%**, laptop **33.58%** |

### Known limits of v6 Lite (`3.0.0`)

- **Real-phone learner speech:** Real-phone PER on `gold-per-v1` is **23.21%** (laptop **33.58%**, up slightly from 22.47% / 32.59% on the earlier M3 checkpoint while `tlog` improved 8.32% → 7.08%), and real-learner recall (`42 / 70` on `help-eval` declared vs 45/70 earlier, `352 / 388` free locks vs 359/388, `5 / 54` on `field-eval-v2` with 2 denied vs 1) still leaves room for improvement in future v6 updates.
- **Long clean recitation:** `juz-1-13` dropped 49% to **23** warnings across 7.5 h (`0.256 / 5 min`, 0 `skipped_passage`), while `zaibihassan` (2), `qud-alignment` (2, 7 total vs 5 earlier), and continuous #2 (3) still emit occasional `skipped_passage` warnings.
- **Pronunciation Mode:** Opt-in and off by default. On 75 minutes of phone-degraded recitation (`live_long_phone_pron`) it emitted **175** notes (~11.7 per 5 minutes, mostly `madd_natural`, `missing_shadda`, and consonant swaps), so treat it as practice guidance rather than a strict judge on noisy microphones.
- **Download size:** **41.7 MB** total (25.7 MB stream + 13.7 MB verifier + 2.3 MB packed reference), cached once for offline use.

---

## 1.0 models (legacy)

`spliced-clean@1-int8` and `spliced-clean-lite@1-int8`, hosted for legacy `@tilawa/core` 1.x apps (no longer shipped in `3.0.0`).

### At a glance

| | `full` | `lite` |
|---|---|---|
| Id | `spliced-clean@1-int8` | `spliced-clean-lite@1-int8` |
| File | `models/spliced-clean/1-int8/model.onnx` | `models/spliced-clean-lite/1-int8/model.onnx` |
| Size | 67,759,744 bytes | 24,650,054 bytes |
| sha256 | `714e98addee73b1b8781ad7d99b6d3c745acd9116638baf4e12891f53a15af1b` | `4974de78d3c35d2542e7a24d99b747e1160d6e31e366fb68492b74a789890f1b` |
| Quantized from (fp32 sha256) | `a8552d517fa1393b91c9fe00145fafe0c80166e2aa408aeda08b2685930c71a8` | `3af366b9ae5c2587293748b2a09ea664c531206112829bfcd88ca84edcb544ab` |
| Default in 1.x for | browsers and Node | low-memory devices, mobile browsers without WebGPU, React Native |
| Licence | CC BY 4.0 | CC BY 4.0 |

The hashes and manifests are in `packages/tilawa-core/src/runtime/models-v1.json`, which the SDK bundles and checks every download against.

### Architecture

- **Streaming Zipformer2 with a CTC head** (`zipformer2-streaming-ctc`), following the k2-fsa icefall recipe and ONNX export.
- **Input:** 16 kHz mono audio, as 80-bin log-mel filterbank features (25 ms window, 10 ms shift).
- **Output:** phoneme posteriors every **40 ms**, over 42 phoneme tokens plus the CTC blank. The inventory is `muaalem-v3_2-phonemes`, from quran-transcript.
- **Streaming:** windows of 45 feature frames, advancing 32 at a time, with a left context of 128 frames. The encoder carries its state between windows, so latency doesn't grow with the length of the recitation.
- **Quantization:** dynamic int8 on the MatMul weights. It runs on onnxruntime-web (WebGPU or WASM), onnxruntime-node and onnxruntime-react-native.
- The `lite` model uses the same recipe at a smaller size.

The models don't output text, and they aren't a general Arabic speech recogniser. Finding the place and judging mistakes is done by the SDK, not the model.

### Training

- **Distillation.** Both models are distilled from the muaalem model (`obadx/muaalem-model-v3_2`, MIT), and use its phoneme inventory.
- **Initialisation.** The `full` model is initialised from icefall's LibriSpeech streaming Zipformer (Apache-2.0). The `lite` model is trained from scratch.
- **Audio.** The sources approved for training in the research plan: recitation from tlog (`tarteel-ai/tlog`, Tarteel, CC-BY) and Quranic Universal Ayahs (`QUD-Technologies/quranic-universal-ayahs`, QUD Technologies, CC-BY, Hafs only), with other openly licensed Quran recitation sets, including `zaibihassan/Quranic-Recitation-Data` (Apache-2.0), EveryAyah-derived sets, `obadx/muaalem-annotated-v3` (MIT) and `obadx/qdat` (MIT).
- **Augmentation.** Room impulse responses and noise from the same plan: OpenSLR-28 (Apache-2.0), the MIT IR survey (CC-BY), the MUSAN noise subset, and `obadx/freesound-commercial-50k-noise-only`.
- **Excluded.** Non-commercial and NPL-licensed models and datasets.
- **Licensing of the training data.** Some sources carry no licence tag. They were used for training at the project's own risk.
- **Leakage controls.** Splits are by reciter, never by clip. Evaluation uses held-out reciters and held-out help-page speakers (see Evaluation).
- **Reference text.** The Quran reference (`ref-v2`) is the Hafs riwayah, Uthmani text from Tanzil, phonemized with quran-transcript 0.6.4 (MIT).

#### Credits

tlog (Tarteel, CC-BY) and Quranic Universal Ayahs / the QUD alignment benchmark (QUD Technologies, CC-BY) for training and evaluation audio. muaalem and quran-transcript (`obadx`, MIT) for the teacher model and phonemization. k2-fsa icefall (Apache-2.0) for the architecture, recipe and export. Tanzil for the Quran text. Full notices: [NOTICE.md](../NOTICE.md).

### Evaluation

Release readiness of engine `73c6a92f` with `spliced-clean@1-int8`, 11 November 2026. **Preview quality: 7 of Tilawa's 13 release bars pass, and the 6 below their bar are marked.** The bars have not been lowered.

| Measure (`full`) | Result | Release bar |
|---|---|---|
| Listener phoneme error rate (gold set, 233 clips) | 4.82% | ≤ 3.7% (not met) |
| Long recitations, simulated phone audio, held-out reciters (427 min): mistakes caught | 91.2% (485 of 532) | — |
| Same: warnings that were real mistakes | 88.8% | — |
| Same: false warnings per 5 min | 0.71 | — |
| Same: locked within 5 s / on the right place / wrong jumps | 98.7% / 99.2% / 38 in 427 min | — |
| Learner clips (help page), free recitation with 1–2 ayahs before and after: mistakes caught | 87.5% (56 of 64) | ≥ 80% |
| Same: warnings that were real mistakes | 81.2% | ≥ 90% (not met) |
| Declared passage: mistakes caught / warnings correct | 87.5% / 83.6% | ≥ 80% / ≥ 90% (not met) |
| Correct ayah within 5 s, short learner clips | 84.0% | ≥ 95% (not met) |
| Wrong jumps, short learner clips | 0 of 225 | ≤ 2% |
| False warnings per 5 min: short clips / repeats / recitation before / after the clip / long stitched sessions | 0.76 / 0 / 0.54 / 1.69 / 1.35 | ≤ 1 each (last two not met) |
| Real users' clean recitation | 0.36 false warnings per 5 min (126 min) | — |
| Speed, desktop CPU (Apple M4, onnxruntime-node) | about 1/18 of real time per session | — |

`lite` (`spliced-clean-lite@1-int8`): gold phoneme error rate 5.74%; about 1/27 of real time per session on the same desktop. Its mistake and warning rates were not re-measured for this release; earlier measurements showed similar recall and about twice the false warnings of `full`.

Not measured yet: latency and memory on phones and in browsers, long sessions with self-corrections, and scripted-error recordings from volunteers. Added words and skipped passages are measured only on the lab set (no learner examples), where planted additions sit at pauses.

## Licence

The [MIT licence](../LICENSE) covers the `@tilawa/core` `3.0.0+` SDK code and Tilawa v6 weights (`tilawa-v6-lite-int8@2` and `tilawa-v6-verifier-int8@2`). You can use, modify and distribute them in commercial apps. Include the copyright and permission notice. Third-party materials retain their own terms. See [NOTICE.md](../NOTICE.md).

The legacy 1.0 model weights are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit "Tilawa (tilawa.dev)" and the sources above when you redistribute them.

## Intended use

- Following a reader's recitation of the Quran, word by word, on their own device.
- Flagging **memorization mistakes** as they happen: `wrong_word`, `omitted_word`, `added_word` and `skipped_passage`.
- Memorization (hifz) practice and revision apps, recitation followers, and research.

Use the warnings as prompts for the reader, not as verdicts. Each one says "this sounded different", with a confidence; the reader, or a teacher, decides.

## Out of scope

- **Pronunciation and tajweed by default.** Out of the box, sessions don't judge vowels, letter articulation, shadda, madd or any tajweed rule. With Tilawa v6, the opt-in Pronunciation Mode (`policy.pronunciation`) checks harakat, confusable letters, shadda, madds, tafkheem, ghunna and qalqalah.
- **Other qira'at.** The reference is Hafs only.
- **Grading or certifying** a reader, or any decision about a person, without a human teacher.
- **Identifying speakers**, and any use outside Quran recitation.

## Limitations

- **Hafs only.** Recitation in another riwayah will be followed poorly and produce false warnings.
- **Memorization classes by default.** Without Pronunciation Mode, a pronunciation mistake that doesn't change the word may go unflagged, or show up as `wrong_word`.
- **Adult reciters.** Training and evaluation audio is mostly adult recitation. **Children's voices have not been evaluated.**
- **Recording conditions.** Noise, echo, distance from the microphone and very fast recitation (hadr) reduce accuracy. Fast recitation is not part of the evaluation.
- **Repeated and near-identical ayahs.** Passages that recur across the Quran (for example in Ar-Rahman or Ash-Shu'ara) can be ambiguous in free recitation until the reader reaches a word that tells the copies apart. Declaring the passage (`startMemorization`) helps.
- **False warnings and missed mistakes both happen.** The rates are below.
- **Single `lite` tier in 3.0.** `@tilawa/core` `3.0.0` ships Tilawa v6 Lite only.

## Versioning

A model is `<id>@<version>` plus its sha256. Files at a model's URL never change: a new model gets a new version and a new path. The SDK's default model changes only in a new SDK minor or major version, with a changelog line. See the [version policy](api.md#version-policy).

## Reporting problems

If the model gets something wrong, readers can report it from apps that use [reporting](reporting.md), or recite at [tilawa.dev/help](https://tilawa.dev/help/). Code issues: [github.com/yazinsai/tilawa/issues](https://github.com/yazinsai/tilawa/issues).
