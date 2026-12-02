# Tilawa v2 — Master Plan to Beat Quran-Lab (v3.1 & TajweedFormer V4)

Created 2026-11-24. Builds on `PLAN.md` (v1) and the `@tilawa/core@1.0.0-rc.1` baseline (`spliced-clean@1-int8` / `spliced-clean-lite@1-int8`).

**Objective:** Beat Quran-Lab 3.1 and TajweedFormer V4 on **both** phoneme/word error rate (studio and real phone audio) and **false-mistake flagging**, while preserving Tilawa's commercial-friendly **MIT + CC BY 4.0** licensing and widening Tilawa's lead on real-mistake recall.

---

## 1. Root-Cause Diagnosis: Why v1 Trailed Quran-Lab (and Where Tilawa Already Wins)

Cross-referencing the external Muhaffidh model comparison against `modal/student_train.py`, `tools/student.py`, `docs/benchmarks/scoreboard.md`, and Quran-Lab's public model cards (`zipformer_p-arabic-v3` and `tajweedformer-v4`) pinpoints five structural gaps in Tilawa v1:

| Dimension | Quran-Lab 3.1 | TajweedFormer V4 | Tilawa v1 (`rc.1` `full` / `lite`) | **Tilawa v2 Strategy** |
|---|---|---|---|---|
| **Training scale & diversity** | ~5,400 eff. hrs/epoch × 10 epochs (54k hr-epochs): EveryAyah + 1,161 archive reciters + phone + multi-ayah + repeats + broad Arabic | Multi-source + multi-head calibration | **535 hrs of `tlog` crowd clips ONLY** × 12 epochs (6.4k hr-epochs — **8.4× less data/compute**). Zero clean mushaf, zero multi-ayah, zero repeats | **3,500–5,500+ hrs** OSI/CC-clean corpus, phone-first 40–50% mix, multi-ayah + repeats + E3++ |
| **Supervision & teacher ceiling** | Direct canonical phonetic labels + v3.1 madd fine-tune | Factorized multi-head labels + legal pausal (*waqf*) forms | Distilled from `obadx/muaalem-model-v3_2` (3.39% gold PER) **with run-collapsed CTC (`spliced_target`)** — causing **28× more deletions** (142 vs 5 on Clean·Tilawa) | **600M `facebook/w2v-bert-2.0` (MIT) Super-Teacher** + clean-room factorized multi-head targets + legal *waqf* forms |
| **Output representation** | 251 units (42 singles + 208 compounds) @ 40 ms | 38 atomic tokens (`|` word boundary, no shadda/madd repeats) @ 40 ms + 20 ms aux heads | 43 single-phone tokens @ 40 ms (CTC blank starvation on doubled letters/madd) | **Clean-room ~38–40 atomic CTC (`|`, 28 consonants, `ں`, `a/i/u`, `aa/ii/uu`, `foreign`) @ 40 ms + lightweight 20 ms aux heads** |
| **Pretraining & augmentation** | Broad-Arabic tier + speed, tempo, wind, RIR, noise | Multi-context (`c8/c16/c24`), studio-calibrated | `full` from **English LibriSpeech**; `lite` **from scratch**; no tempo/speed, no phone-codec/AGC/bandpass aug (10.1% phone PER) | **Permissive Arabic pretraining** (both `full` & `lite`) + MEMS/WebRTC AGC/codec/clipping/tempo aug + foundation distillation |
| **Phone / learner robustness & recall** | Canonicalizes 81/94 plain-noon clips; catches 7/30 (23%) subs w/ Muhaffidh | **Degrades ~10×** on real phone/child audio (3–7% false flags/site vs 0.3–0.6% studio); catches 46% L2-KSU consonant / 32% vowel errors | Catches 18/30 (60%) subs in Tilawa stack, fixes abrupt surah splices, faster latency (480 ms); fails FW gates (1.35–1.69 / 5 min) | **E3++ random-order word streams** + dual-head (`log_probs` + `inter1_log_probs`) LLR fusion + **entropy/`conf`/SNR-adaptive checker gating** |
| **License** | NPL-1.3 (no commercial apps) | NPL-1.3 (closed SDK, no commercial apps) | MIT + CC BY 4.0 | **100% Clean-Room MIT + CC BY 4.0** |

### Core architectural lesson
Acoustic PER alone will not clear false-warning gates: even Tilawa's offline 660M teacher (3.39% gold PER) still triggers **1.41 false warnings / 5 min** on stitched sessions and **83.8% declared precision**. Beating TajweedFormer V4 requires attacking **both** fronts together:
1. **Acoustic Front:** Close and beat V4's phone PER (≤ 1.8%) and match studio PER (≤ 0.8%) without building an implicit Quranic language model inside the encoder.
2. **Engine Front:** Attack V4's weakest point—its ~10× false-flag spike on everyday phone/learner audio—via uncertainty-adaptive confirmation gating, dual-head verification, and CTC word-boundary (`|`) alignment.

---

## 2. Clean-Room Data Inventory & Strict Licensing Firewall

### A. Private Evaluation & Field Assets (Strictly Held Out from Training)
1. **Long-Form Continuous Clean Benchmark (14 files, Juz 1–13, 7.49 hours / 450 min):**
   - Private continuous clean recitation by a single everyday adult speaker (~35 min/file = **90 five-minute windows**).
   - **Never trained on.** Stored on private Modal volume `tilawa-private-eval` (never in git). Serves as our long-session zero-false-alarm stress benchmark for state drift, breathing/pauses, *waqf*/*wasl*, and mutashabihat. Automated ASR triage + targeted human spot-listening in Phase 0 verifies true clean ground truth.
2. **Consented `/help/v2` WebRTC Field Sessions (108 valid sessions with WAVs, 210.3 min / 3.50 h, 401 labeled incidents):**
   - Includes 114 warnings (57 user-denied, 33 confirmed, 12 unsure), 182 unflagged controls, 37 stumbles, 29 wrong-position reports, and 39 missed-mistake reports.
   - Split **50/50 by contributor/session** into **`field-dev-v2`** (error Pareto, checker calibration, Stage 2 phone adaptation) and **`field-eval-v2`** (frozen unseen real-user holdout).
   - Legacy `/help/v1` (923 submissions): keep the **388-clip / 29-speaker eval split strictly frozen**; use the remaining train split for Stage 2 learner adaptation.

### B. Permissive Training Corpus (~3,500–5,500+ Effective Hours, Phone-First 40–50% Mix)

| Bucket | Target Batch Share | Verified Permissive Sources | License |
|---|---:|---|---|
| **Real Phone / Crowd / WebRTC** | **40–45%** | Full `tarteel-ai/tlog` (745 shards, incl. >30 s clips re-segmented at pauses/ayahs → ~700–1,000h), `obadx/qdat` *(minus `qdat_bench`)*, `/help/v1` train, `field-dev-v2` (54 WebRTC sessions), `sobolev210/quran-recitation-errors`, `azizbekphd/ikhlas_recitations` | CC-BY-4.0 / MIT / Consented |
| **Clean Complete-Mushaf** | **30–35%** | `obadx/muaalem-annotated-v3` (~848h, 22 reciters), `zaibihassan/Quranic-Recitation-Data` (128 reciters minus 15 eval holdouts), deduplicated `rabah2026/Quran-Ayah-Corpus` + `fawazahmed0/quran-audio` + `Salama1429/tarteel-ai-everyayah-Quran` *(optional extended tier: untagged `mp3quran` archives excluding all 32 lab reciters)* | MIT / Apache-2.0 / CC0-1.0 |
| **E3++ Anti-LM & Synthetic Streams** | **15–20%** | **(1) Random-order same-reciter word sequences** (15–20% of batches — destroys verse-transition memorization in the 65M encoder), **(2) Minimal-pair consonant/vowel splices** (`ق↔ك`, `ص↔س`, `ض↔د`, `ط↔ت`, `ح↔ه`, `ع↔ء`, short/long vowels, omissions, additions) paired 1:1 with same-seam clean controls, **(3) Multi-ayah concatenations + same-ayah repeats** | Derived from clean OSI corpus above |
| **Broad Non-Quranic Arabic** | **5–10%** | Permissive diacritized Arabic speech (Common Voice Arabic `CC0`, FLEURS-ar `CC-BY`, `ClArTTS`, `ArVoice` — license-verified per source), phonemized to our ~38–40 atomic alphabet | CC0 / CC-BY / MIT |

### C. Strict Clean-Room Licensing Firewall (**DO NOT USE**)
Never use any of the following for **training, G2P/reference generation, distillation, checkpoint selection, or threshold tuning**:
- **Quran-Lab / NPL-1.2 & NPL-1.3 assets:** `Quran-Lab/zipformer_p-arabic-v2/v3/v3.1`, `Quran-Lab/tajweedformer-v4` & SDK, `tajweedformer-eval`, **`Quran-Lab/quran-g2p`**, **`Quran-Lab/quran-tajweed-phonetics`** (NPL-1.2 share-alike), and `Muno459/*`.
- **Non-commercial / Free-app-only datasets:** `QUD-Technologies/quranic-universal-ayahs` (`qua-dataset-1.0` — free-app-only), `IqraEval/QuranMB.v2` (`CC-BY-NC-4.0`), `QCRI/QASR` (`CC-BY-NC-2.0`), `MohamedRashad/SADA22` (`CC-BY-NC-SA-4.0`). *(Keep `QUD-Technologies/quran-alignment-benchmark` CC-BY-4.0 for evaluation only.)*
- **Reciter & Speaker Blocklist:** Strictly exclude all 32 lab reciters (`docs/benchmarks/lab-reciters-v1.md`), the 15 `zaibihassan` eval reciters, `qdat_bench`, `docs/benchmarks/gold-per-v1-exclude.txt`, and `help` eval speakers from every training source.

---

## 3. Clean-Room Factorized Multi-Head Architecture (`Tilawa-v2`)

Built clean-room from **Tanzil (Uthmani)** + **`quran-transcript` (MIT)** + **k2-fsa `icefall` Zipformer2 (Apache-2.0)**:

1. **Primary Identity CTC Head (`log_probs`, 40 ms / 25 Hz, ~38–40 atomic tokens):**
   - **No 251-compound units and no repeated-symbol runs (`بب`, `اااا`, `نننن`)** in the primary identity CTC stream—eliminating CTC blank starvation while keeping full-distribution distillation compact (~76 bytes/frame in fp16).
   - Atomic inventory (`ref-v3`):
     - `0`: `blank`
     - `1`: explicit **word boundary `|`**
     - `2–29`: 28 single Arabic consonants (shadda factored out into `gem`)
     - `30`: *ikhfaa* nasal (`ں`)
     - `31–33`: 3 short vowels (`a`, `i`, `u`)
     - `34–36`: 3 atomic long vowels (`aa`, `ii`, `uu`)
     - `37`: `foreign` (non-Quranic / breath / filler)
     - *(Up to 2 optional atomic slots only if required by clean-room `quran-transcript` Hafs rules.)*
   - **Clean-room MIT legal pausal (*waqf*) generator:** Deterministic rules over Tanzil + `quran-transcript` generate legal stop forms at clip/pause boundaries (final sukun, `ة → ه`, tanween fath → alif, etc.) so valid stops never inject training label noise or trigger false warnings.
2. **Early-Layer Anti-Canonicalization Head (`inter1_log_probs`, 40 ms / 25 Hz, same ~38–40 tokens):**
   - Attached to Zipformer2 stack 1/2 (trained jointly with weight `0.3`).
   - Captures local acoustics with minimal sequence-LM prior at zero extra encoder FLOPs.
   - **Scoring rule in `checker.ts`:** Merge the word-boundary `|` token probability into `blank` when scoring `inter1_log_probs`, since early encoder layers hear sounds before word boundaries settle.
3. **Lightweight 20 ms (50 Hz) Auxiliary Heads (attached to Zipformer2's pre-downsample 50 Hz features):**
   - `timing_log_probs` (~38–40 tokens @ 20 ms): non-spiky occupancy/duration chain for speaker-rate-normalized duration ratios.
   - `gem` (2-class @ 20 ms): single vs held/geminated consonant (shadda).
   - `boundary` (1-logit @ 20 ms): phonetic unit onset detector.
   - `conf` (1-logit @ 20 ms): frame acoustic reliability / noise indicator (drives uncertainty-adaptive checker gating).
   - Optional articulatory heads (`tafkheem`, `ghunna`, `qalqalah` @ 20 ms): multi-task regularization in v2.0, enabling future v2.x pronunciation/tajweed shipping without retraining the backbone.

---

## 4. 5-Phase Execution Roadmap (~$4,900–$6,900 of $20k Modal Credits)

### Phase 0 — Field Audit, Baseline & Security Hygiene (Days 1–3 | ~$50 Modal)
1. **Security:** Disable or auth-gate legacy unauthenticated `/api/reports` and `/api/diagnostics` upload routes on `tilawa.dev`.
2. **Private Eval Ingestion:** Pull the **108 `/help/v2` sessions** and upload the **14 Juz 1–13 continuous recordings (7.49h)** to private Modal volume `tilawa-private-eval` (never in git).
3. **Baseline Replay (`1.0.0-rc.1`):**
   - Replay all 450 min of Juz 1–13 and all 108 `/help/v2` sessions through frozen `1.0.0-rc.1` (including the 4 Nov 22 folds: `tracker-istiadha-lock`, `checker-parallel-phrase-collapse`, `checker-skip-span-dedupe`, `checker-tajweed-nasal-ending`).
   - Run automated independent ASR triage (`docs/agents/audio-review.md`) on every Juz 1–13 warning (for targeted human spot-listening of any real slips) and every surviving `/help/v2` user-denied warning to produce an exact false-warning Pareto chart.
   - Split `/help/v2` 50/50 by contributor into `field-dev-v2` and frozen `field-eval-v2`.
4. **Freeze `ref-v3` and `bench-v2`:** Implement clean-room atomic ~38–40 `ref-v3` + MIT legal *waqf* table, and freeze the unified `bench-v2` suite (studio PER, phone PER, learner as-said PER on `qdat_bench`, E1b error retention, Juz 1–13 FW/5 min, `field-eval-v2`, `help` 388, `lab-exam`, `zaibihassan` 15-reciter holdout).

### Phase 1 — 5,000h Corpus Pipeline + 600M Foundation Super-Teacher (Days 4–11 | ~$1,300–$1,800 Modal)
1. **Ingest, Deduplicate & Align the OSI-Clean Corpus (`tilawa-v2-data` volume):**
   - Deduplicate studio sources by `(reciter, surah, ayah)` with strict reciter blocklist.
   - Re-segment long `tlog` clips (>30 s, previously discarded) at pauses/ayahs via forced alignment to recover full ~700–1,000h crowd phone audio.
   - Clean-filter studio ayahs (`PER ≤ 5%`, `lenRatio ∈ [0.90, 1.10]`), trim audio to aligned speech + realistic edge padding, extract word cuts, and attach clean-room legal *waqf* labels.
2. **Fine-Tune 600M Bidirectional `facebook/w2v-bert-2.0` (MIT) Super-Teacher (~$500–$700 on 8× H100):**
   - Fine-tune on the full OSI-clean + E3++ corpus with the **exact same factorized multi-head targets** (`log_probs`, `timing_log_probs`, `gem`, `boundary`, `conf`, optional articulatory heads).
   - **Target:** `< 0.5%` studio PER, `< 1.4%` phone PER, faithful on minimal-pair & random-order word errors.
   - Extract **full-distribution fp16 soft posteriors** (all ~38–40 classes — zero top-5 truncation!) + **intermediate hidden-state targets** + frame-accurate word alignments across `tlog`, `/help` train, `qdat`, and studio shards.
3. **Build E3++ Anti-LM & Context Generators:**
   - **15–20%** random-order same-reciter word sequences, minimal-pair consonant/vowel splices paired 1:1 with same-seam clean controls (KD masked over edited seams), multi-ayah concatenations, same-ayah repeats, and **5–10%** permissive non-Quranic Arabic.

### Phase 2 — Controlled Ablations (Days 12–18 | ~$1,500–$2,200 Modal)
*Fixed 1,500h / 8-epoch budget per arm (~$150–$200/run), evaluated strictly on `field-dev-v2`, `lab-practice`, `gold-dev`, and `E1b` error retention (zero peeking at holdouts).*

1. **Ablation 1 — Arabic Pretraining vs LibriSpeech Init:** Pretrain `Zipformer2-M` (65M) and `Zipformer2-S` (25M) encoders on permissive Arabic speech before Quran fine-tuning.
2. **Ablation 2 — Factorized Multi-Head (`ref-v3` ~38–40 atomic + `|` + 20 ms aux + `inter1`) vs Legacy 43-Single:** Quantifies studio/phone PER, deletion reduction, word-boundary precision, `inter1` error retention, and CPU/WASM RTF overhead of the 20 ms heads.
3. **Ablation 3 — Foundation Distillation Depth:** Compare (a) CTC only, (b) CTC + delayed full-distribution posterior KD (`0/40/80 ms` bounded monotonic alignment), and (c) CTC + delayed posterior KD + **intermediate hidden-state distillation** from `w2v-bert-2.0` (training-only linear projectors discarded at export).
4. **Ablation 4 — E3++ Anti-LM Mix & Phone/WebRTC Augmentation:** Sweep random-order word ratio (10% vs 20%) + realistic **MEMS mic / WebRTC AGC / Opus-AAC-AMR codec (16–64 kbps) / clipping / bandpass / RIR / SNR (0–25 dB) / tempo (0.85×–1.25×, warped alignments)**. Gate on phone PER + E1b/minimal-pair recall with zero clean regression.
5. **Ablation 5 — Dynamic Multi-Chunk Training (`chunk = 8, 16, 24, 32, -1`, `left = 64, 128, 256`):** Measure exact PER vs latency delta of one checkpoint served at `c16` (320 ms hop) vs `c24` (480 ms hop).

### Phase 3 — Full-Scale `Tilawa-v2-full` (65M) & `Tilawa-v2-lite` (25M) (Days 19–26 | ~$1,400–$2,000 Modal)
*Incorporates Phase 1/2 empirical adjustments: time-warped Super-Teacher KD under speed/tempo augmentation, 22–25 epoch schedule on the 2,601h OSI-clean corpus to match/exceed 54k hr-epochs, doubled `left=256` lookback context, shippable-only chunk focus (`16,24,32,-1`, dropping `chunk=8`), locked 20% E3++ mix, expanded 64-pair `e1b-dev` faithfulness check, and silence-headroom-aware batch packing.*

1. **Flagship `Tilawa-v2-full` (~65M, 8× H100/H200 DDP, 22 epochs on full 2,601h phone-first + 20% E3++ mix):**
   - Winning Phase 2 recipe: Arabic-pretrained init, factorized multi-head + `inter1`, delayed full-posterior + intermediate-representation distillation from 600M `w2v-bert-2.0` **with frame-warped speed/tempo augmentation (`0.85×–1.25×`) active on KD rows**, dynamic multi-chunk focused on shippable configs (`chunk = 16, 24, 32, -1`, `left = 128, 256`), 20% E3++ anti-LM, MEMS/WebRTC phone aug + leading/trailing room-tone padding, and 64-pair `e1b-dev` monitoring.
   - **Stage 2 learner adaptation (1–2 low-LR epochs):** 15% reviewed real learners (`/help/v1` train + `field-dev-v2` + `qdat` train) + 85% clean/crowd replay.
   - **Checkpoint averaging** over the last 5 epochs (`ckpt_avg5.pt`).
2. **Flagship `Tilawa-v2-lite` (~25M, ≤ 25 MB int8, 25 epochs):**
   - Arabic-pretrained `lite` distilled jointly from **600M Super-Teacher + Causal `Tilawa-v2-full`** (zero-lag same-chunk frame posteriors + intermediate representations + `inter1` + 20 ms aux heads, with speed/tempo warping and `left = 128, 256`) for 25 epochs + Stage 2 learner adaptation + last-5 checkpoint averaging.
3. **Export & Selective Int8 Quantization (`modal/v2_student_export.py`):**
   - Export `log_probs`, `inter1_log_probs`, `timing_log_probs`, `gem`, `boundary`, `conf` in one streaming ONNX graph at both `c16_l256` / `c24_l256` (and `l128` comparison); verify `per_onnx_vs_torch == 0.0`.
   - Keep `encoder_embed` and small head projections in fp16/fp32 if full dynamic int8 costs `> 0.05%` PER (target ≤ 65 MB `full`, ≤ 25 MB `lite`).

### Phase 4 — Checker & Tracker Upgrade: Phone-First, Uncertainty-Adaptive Gating (Days 27–33 | ~$400–$600 Modal)
*Isolated lab experiments on `packages/core/src/`, gated on `lab-practice` + `field-dev-v2` + `help-train`.*

1. **Dual-Head LLR Fusion with `|`→`blank` Merge (`checker.ts` + `ctc.ts`):**
   - Score full-distribution `log_probs` and `inter1_log_probs` (merging `|` probability into `blank` on `inter1_log_probs`).
   - Fuse per error class: `fusedLLR = α · LLR_final + (1 − α) · LLR_inter1` (`α = 0.5` for consonant substitutions/deletions, `α = 0.8` for omissions/additions).
2. **Uncertainty-Adaptive Confirmation Gating (Defeating V4's 10× Phone Degradation):**
   - Condition confirmation thresholds on **posterior entropy + `conf` head + local SNR** instead of static studio-fitted cuts: noisy phone/child audio smoothly requires stronger cross-head agreement or downgrades to `uncertain` rather than firing false reds.
3. **CTC Word-Boundary `|` Integration + Boundary-Robust Windows + Legal *Waqf* Variants:**
   - Feed CTC `|` word boundaries directly into `tracker.ts` and `checker.ts` to eliminate word-boundary bleed, tighten skip/substitution localization, and sharpen mutashabihat handling.
   - Score `supported()` across 2–3 plausible flank-anchored boundary windows against clean-room legal *waqf*/*wasl* variants, add posterior verification to `skipped_passage`, and require local flank anchoring in `declared` mode.
4. **Speaker-Rate-Normalized Delayed Duration Ratios:**
   - Compute madd/gemination ratios from `timing_log_probs` and `gem` **after right-context lands**, normalized against the speaker's running median short-vowel duration (never raw causal-edge duration cuts).
5. **Occurrence-Aware State, Multi-Hypothesis Tracker & WASM/Node Parity:**
   - Track decisions by recitation occurrence, retain top-K competing tracker hypotheses across ambiguous phrases (`within5s`: `84% → ≥ 95%`), and add CI regression tests eliminating WASM vs Node numerical drift.

### Phase 5 — Final Frozen Evaluation & Device Verification (Days 34–38 | ~$250 Modal)
Run ONE frozen pass of `Tilawa-v2-full-int8` and `Tilawa-v2-lite-int8` + upgraded engine across every untouched holdout:
1. **Juz 1–13 Continuous Clean Stress Test** (450 min, 14 files)
2. **`field-eval-v2`** (54 unseen `/help/v2` WebRTC sessions, ~105 min)
3. **Scoreboard Release Gates** (`help` 388 clips, `gold` 233 clips, lead-in/out, stitched 743 min)
4. **Lab Exam** (15 unseen mp3quran reciters, phone + studio, 532 planted mistakes)
5. **External Holdouts** (`zaibihassan` 15-reciter holdout 8h, `obadx/qdat_bench` 159 learners, `QUD-alignment-benchmark`)
6. **Device Floor (B1):** Mid-range Android (Snapdragon 7xx Chrome WASM SIMD) + iPhone XR/11 Safari, 10-min thermal latency/RTF.
7. **Post-Freeze External Benchmark:** Share the frozen `@tilawa/core@2.0` package for independent third-party comparison (never feeding Quran-Lab outputs back into training or tuning).

---

## 5. Target Scorecard (Beating TajweedFormer V4 + Quran-Lab 3.1)

| Metric | Quran-Lab 3.1 | TajweedFormer V4 | Tilawa v1 (`rc.1`) | **Tilawa v2 Target (`full` / `lite`)** |
|---|---:|---:|---:|---:|
| **Studio PER** (`c24` / `c16`) | 1.43% – 1.70% | 0.57% / 1.23% | 4.94% / 7.14% (`c16`) | **≤ 0.8% / ≤ 1.5%** (`c24`); **≤ 1.1% / ≤ 1.9%** (`c16`) |
| **Real Phone PER** | 3.65% | 1.98% (`c24_l256`) | 4.82% gold (10.1% phone) | **≤ 1.8% / ≤ 2.8%** (gold phone ≤ 3.5%) |
| **Everyday / Phone False Warnings (Juz 1–13, 450 min)** | — | ~10× studio degradation on phone/child | *(Phase 0 baseline)* | **≤ 0.15 / ≤ 0.30 FW per 5 min** |
| **Stitched / Lead-Out False Warnings** | — | — | 1.35 / 1.69 per 5 min | **≤ 0.35 / ≤ 0.45 per 5 min** (bar ≤ 1.0) |
| **Memorization Precision / Recall (`help` free+leadin)** | — | — | 81.2% / 87.5% | **≥ 93% / ≥ 90%** (bar ≥ 90% / ≥ 80%) |
| **Held-Out Substitutions / Real-Error Recall** | 7/30 (23% w/ Muhaffidh) | 46% L2-KSU cons / 32% vowel | 18/30 (60%); 41.7% E1b canon | **≥ 25/30 (83%+) at ≤ 2 false reds; E1b canon ≤ 22%; beat V4 on real-error recall** |
| **Tracker Correct Ayah ≤ 5 s / False Jumps** | — | — | 84.0% / 0.0% | **≥ 95.0% / ≤ 0.5%** |
| **Model Size (int8) & Latency** | 72.7 MB / 620 ms | 56.5 MB / 480–620 ms | 67.8 MB & 24.7 MB / 480 ms | **≤ 65 MB & ≤ 25 MB / 480 ms (`c16`) or 600 ms (`c24`)** |
| **License** | NPL-1.3 | NPL-1.3 | MIT + CC BY 4.0 | **100% Clean-Room MIT + CC BY 4.0** |

---

## 6. Modal Compute Budget ($20,000 Credits)

| Phase | Scope | Estimated Spend |
|---|---|---:|
| **Phase 0** | Pull `/help/v2` + Juz 1–13 baseline replay + automated triage | ~$50 |
| **Phase 1** | 5,000h OSI-clean ingestion/alignment + 600M `w2v-bert-2.0` multi-head Super-Teacher + posterior/hidden extraction | $1,300 – $1,800 |
| **Phase 2** | 5 controlled ablations (Arabic pretrain, factorized heads, hidden+posterior KD, E3++ & WebRTC aug, multi-chunk) | $1,500 – $2,200 |
| **Phase 3** | Full-scale `Tilawa-v2-full` (65M) + `Tilawa-v2-lite` (25M) + Stage 2 learner adaptation + export/quantization | $1,400 – $2,000 |
| **Phase 4** | Checker/tracker lab experiments (dual-head LLR, entropy/`conf` gating, `|` boundary, rate-normalized duration) | $400 – $600 |
| **Phase 5** | Final frozen eval across all 6 suites + device profiling | ~$250 |
| **Total** | | **$4,900 – $6,900** *(>$13k buffer retained for v2.1 / kids / tajweed)* |
