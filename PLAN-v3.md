# Tilawa v3 — Master Plan for Phone PER, Near-Zero False Warnings & Pronunciation Error Detection

Created 2026-12-01. Builds on `PLAN-v2.md` and the frozen `@tilawa/core@2.0.0` baseline (`Tilawa-v2-full` / `Tilawa-v2-lite`).

**Objective:** Close the 3×–5× Teacher-to-Student PER gap on real phone & studio audio, push true false warnings down to **≤ 0.02–0.03 per 5 min** without losing recall, and unlock **production-grade pronunciation error detection** (makharij, harakat, shadda, madd, ghunna, tafkheem, qalqalah) — while staying **100% clean-room MIT + CC-BY-4.0**, **≤ 25 MB** (`lite`) / **≤ 65 MB** (`full`), and fully on-device.

---

## 1. What We Learned from v2 (Postmortem & Private Holdout Audit)

### A. Listening Audit of v2's Remaining Holdout Warnings (`Tilawa-v2-lite`, `c16`)
Auditing all **21 raw warnings** from the 7.5-hour continuous Juz 1–13 stress test (449.4 min = 90 five-minute windows) and the **1 surviving user-denied warning** on unseen `field-eval-v2` (84 real WebRTC sessions) completely reframes where v2 stands:

| Audit Suite | Raw Warnings | Genuine Reciter Slips / Audio Dropouts | Unverified (Clip Offset) | **True False Alarms** | **True FW / 5 min** |
|---|---:|---:|---:|---:|---:|
| **Juz 1–13 continuous (7.5 hrs)** | 21 | **14** (67% — lexical slips, mutashabihat, wrong harakah + self-corrections, 1 source dropout) | 1 | **6** *(5 acoustic + 1 Basmala-before-muqatta'at)* | **0.067** *(1 per ~75 min)* |
| **`field-eval-v2` (84 unseen WebRTC users)** | 1 / 49 denied | **1** *(genuine wrong word — user denied in error)* | 0 | **0 / 48** | **0.000** |

**Exact failure taxonomy of the 6 true false alarms on Juz 1–13:**
1. **Post-silence / post-pause weak onsets on short 2-letter words (3 of 6):** Short words immediately following a pause or long *madd* (`إِذَا`, `إِذْ`, `قُلْ`) had soft initial onsets swallowed into CTC `blank` (causing `omitted_word`, or in one case absorbing the following phrase into `wrong_word`).
2. **Fast connected / nasalized 2-letter particles (2 of 6):** Weak glottal elision (`وَأَنْ أَقِيمُوا`) and soft *ikhfaa* (`عَن قَوْلِكَ`) dropped as omissions.
3. **Basmala before surah-opening *muqatta'at* (1 of 6):** Non-Quran phrase stripping missed *Basmala* immediately preceding disconnected opening letters (`الٓر`).

### B. Five Verified Bottlenecks & Bugs Uncovered in the v2 Pipeline
Auditing `modal/v2_teacher_train.py`, `modal/v2_student_train.py`, `tools/v2_student_model.py`, `tools/v2_e3pp.py`, `tools/v2_phone_aug.py`, and `packages/core/src/checker.ts` revealed why v2 left massive headroom on the table:

1. **3×–5× Teacher-to-Student Distillation Gap (and Why 25 MB Lite Beat 68 MB Full):**
   - Our 600M Super-Teacher already hit **0.55% studio / 0.73%–0.86% phone** real sound errors despite stopping early (3.3 of 8 epochs on 2,601h), yet `full` stopped at **2.07% studio / 2.68% exam phone / 4.41% crowd phone**.
   - `lite` (25 MB) beat `full` (68 MB) on phone audio (**2.49% vs 2.68%** exam phone, **3.91% vs 4.41%** crowd phone, **5.62% vs 6.27%** dev) and achieved **2× stronger `inter1` minimal-pair honesty** because `lite` received **live, zero-lag same-chunk causal distillation** from `full` on **100% of batches** (including noisy & E3++ batches) and across **every head** (`log_probs`, `inter1`, hidden taps, 20 ms aux). `full` only received cached **offline bidirectional** teacher targets with a narrow `0/40/80 ms` shift window, **zero `inter1` KD**, and only **1 of 24 teacher layers** compressed to 88% variance.
2. **Broken `conf` Head Supervision (`tools/v2_student_model.py` + `modal/v2_student_train.py`):**
   - On all ~82.5% non-E3++ batches, `PhoneAug` applied heavy noise/RIR/clipping/codec and computed true per-frame `conf`, which was averaged to a scalar and then **completely ignored** whenever `has_teacher_20ms` was true — training the student's `conf` head to copy the Super-Teacher's **un-augmented clean-audio** confidence (~0.95) even on 0 dB noisy or clipped audio.
3. **Phone Augmentation Gaps (`modal/v2_teacher_train.py` + `modal/v2_student_train.py` + `tools/v2_phone_aug.py`):**
   - The Super-Teacher looked for module name `v2_phone_augment` instead of `v2_phone_aug`, silently falling back to basic bandpass + noise with **no MEMS EQ, no AGC, no codec, and no tempo warp**.
   - Student training used `codec_backend="sim"` (STFT spectral-hole math stand-in) instead of real Opus/AAC/WebRTC codecs, and applied the same heavy noise/reverb probabilities to already-noisy `phone_crowd` and `learner_real` clips (double degradation).
4. **455,000 Discarded Real Phone Clips (`tarteel-ai/tlog`):**
   - Dropping `115,613` deviant + `~340,000` ambiguous `tlog` clips was right for *canonical textbook* labels, leaving 2,601h total and only **6.1h** of real learner audio. Yet with a sub-1% as-said Super-Teacher ensemble, those discarded clips are hundreds of hours of real phone mics, accents, children, and genuine pronunciation errors that can be distilled **strictly via soft as-said posteriors (never textbook text)**.
5. **Pronunciation Error Detection Was Not Built End-to-End:**
   - **Checker:** `packages/core/src/checker.ts` is explicitly a *memorization* checker (`SOFT = 3`, `MIN_HARD = 2`), intentionally ignoring single-consonant slips, vowel (*harakat*) swaps, *madd* length, *shadda*, *ghunna*, *tafkheem*, and *qalqalah*. `HeadFrames` doesn't even load `tafkheem`/`ghunna`/`qalqalah`, and `durations()` doesn't emit warnings.
   - **Non-contrastive training:** The articulatory heads (`tafkheem`, `ghunna`, `qalqalah`, `gem`) were trained almost exclusively on *correct* textbook labels — teaching them to predict the rule from letter identity rather than listen to the acoustic realization.
   - **Narrow synthetic edits:** `tools/v2_e3pp.py` only swapped 6 consonant pairs (`ق↔ك, ص↔س, ض↔د, ط↔ت, ح↔ه, ع↔ء`) and basic vowels, with zero synthetic *shadda*, *madd*, *tafkheem*, *ghunna*, or *qalqalah* errors.
   - **Streaming chunk-edge blind spot:** Block-chunk Zipformer2 gives right-edge frames ~0 ms of lookahead, blurring quick consonants and short vowels right at chunk boundaries.

---

## 2. Silence, Pause & Non-Speech Modeling Design

**Question:** Should we detect silence and add a `<sil>` token to the primary CTC vocabulary?

### Why NOT a spiky `<sil>` token in the primary 40 ms CTC target (by default)
In CTC, token `0` (`blank`) currently conflates three causes: (1) inter-frame speech padding, (2) true silence / *waqf* pauses, and (3) unlabeled non-speech / dropouts. That overload is a real problem — it directly contributed to **3 of our 6 remaining Juz 1–13 false alarms** (post-pause weak onsets on `إِذَا`, `إِذْ`, `قُلْ`).

However, inserting `<sil>` directly into the primary 40 ms CTC label sequence has three well-known drawbacks:
1. **Borderline-pause label noise:** Short gaps (120–250 ms) blur the boundary between a stop closure (`ق/ط/ب/ت/د/ك`) and a brief breath/pause; forcing hard CTC `<sil>` targets injects insertion/deletion errors and hurts PER.
2. **Spiky CTC emissions don't measure duration:** A single `<sil>` spike cannot tell the engine whether a pause lasted 120 ms (hesitation) or 450 ms (legal *waqf* where pausal forms apply).
3. **Breaks 38-token drop-in compatibility** with `ref-v3` and existing alignments.

### The v3 Solution: Dedicated 20 ms `speech_state` Head + Active `foreign` Token (Plus Optional Ablation)
1. **Add a 20 ms (50 Hz) 3-class `speech_state` head (`silence`, `speech`, `non_speech`)** on Zipformer2's existing 50 Hz pre-downsample tap (zero extra encoder FLOPs or streaming cache):
   - **`silence`:** True acoustic silence / room tone / pause (exact 20 ms duration → crisp *waqf* vs *wasl* detection, hesitation timing, and learned neural VAD that outperforms energy VAD in noisy rooms).
   - **`speech`:** Active human recitation (including weak post-pause onsets — trained explicitly on post-silence word starts!).
   - **`non_speech`:** Breaths, coughs, throat clears, background chatter/TV, mic handling pops.
2. **Actually train existing `ref-v3` token 37 (`foreign` / `~`)** on real breaths, coughs, fillers, and non-Quranic chatter (in v2 it was defined in `ref-v3.json` as *"Non-Quranic / breath / filler"* but never populated outside rare Latin chars in Common Voice).
3. **Wire `speech_state` into the checker & tracker:**
   - **Omission / weak-onset protection:** Before confirming `omitted_word` on a short 1–3 phoneme word (`قُلْ`, `إِذَا`, `إِذْ`, `عَن`), inspect `speech_state` across the gap: if `P(speech)` is high (meaning the reciter *did* speak there, rather than clean silence), do not treat `blank` as a clean skip — require stronger cross-head LLR agreement.
   - **Clean *waqf* / *wasl* switching:** Use measured `silence` span ≥ 250 ms to select legal *waqf* vs connected *wasl* reference forms automatically.
4. **Optional Phase 2 Ablation (Low-Cost Check):** Test a single controlled arm adding an explicit `<pause>` CTC token *only* for pauses ≥ 300 ms vs the 20 ms `speech_state` head alone; adopt CTC `<pause>` only if it strictly improves both PER and post-pause onset recall on dev suites.

---

## 3. Clean-Room Data & Training Upgrades

Strict licensing firewall from `PLAN-v2.md` §2.C remains 100% unchanged (**MIT / Apache-2.0 / CC-BY-4.0 / CC0 / Consented only** — zero Quran-Lab/NPL, zero NC/free-app-only datasets, strict blocklist on all holdout reciters/speakers).

> **Model-card disclosure — Quran Lab held-out reciters (`namedReciters.quranLabV1` in `tools/bench_v2_blocklist.json`):** Sahl Yassin (`shl.ysn`), Akram AlAlaqimy (`akrm.alkm`, `akrm.akm`), and Abdul Muhsin Al-Qasim (`abtmhsn.ksm`) are held out across every source (`fawazahmed0`, `Salama1429`, `rabah2026`, `zaibihassan`) so Tilawa v3 students and checkpoint selection never train on Quran Lab's `tarteel-ai/everyayah` PER benchmark reciters. Transparent caveat for the v3 model card: these three reciters were present in `corpus-v2` (~70.4h / 21,916 clips across four sources) during Phase 1 teacher training before the leak was caught and blocked prior to Phase 2 student distillation.

### A. Reclaim ~455,000 Discarded Crowd Phone Clips Safely (As-Said Soft Distillation Only)
- Run our new **Super-Teacher Ensemble** over the previously discarded `tarteel-ai/tlog` clips (`115,613` deviant + `~340,000` ambiguous/unclean).
- **Strict consensus filter (zero textbook labels used):**
  - Keep a clip only if: (a) active speech ratio ≥ 0.45, (b) both diverse Super-Teachers agree with **inter-teacher PER ≤ 3%**, and (c) mean frame confidence ≥ 0.85.
  - Train students on these clips **strictly via soft as-said teacher posteriors + hidden states + teacher-consensus as-said CTC targets — NEVER canonical ayah text**.
- **Expected yield:** ~300–600+ hours of real everyday phone mics, diverse accents, children, elderly speakers, and genuine pronunciation mistakes (a **50×–100× increase** over v2's 6.1h of learner recordings).

### B. Full-Spectrum Pronunciation Synthesis (`E3+++`) & Contrastive Articulatory Supervision
1. **Full Arabic Learner Confusion Matrix (expanding from 6 pairs to all high-frequency makharij + harakat errors):**
   - Consonant swaps: `ق↔ك`, `ص↔س`, `ض↔د`, `ط↔ت`, `ح↔ه`, `ع↔ء`, **`ث↔س/ت`**, **`ذ↔ز/د`**, **`ظ↔ز/ض/ذ`**, **`خ↔غ/ح`**, **`غ↔ق/ر`**, **`ج↔ش/ز`**, **`ف↔ب`**, **`ن↔م`**.
   - Vowel (*harakat*) swaps & drops: all `a/i/u` swaps (especially final case endings like `أَمْوَاتٌ` vs `أَمْوَاتًا` and `مُنذَرِينَ` vs `مُنذِرِينَ`), short↔long swaps (`a↔aa`, `i↔ii`, `u↔uu`).
   - Fix `OnlineE3PP` support-pool bug (`tools/v2_training_data.py` stopped after finding just 1 swap pair per reciter).
2. **Direct Duration & Articulatory Contrastive Edits (So Heads Actually Listen Instead of Memorizing Letters):**
   - **Shadda (`gem`) errors:** Synthesize dropped shadda (WSOLA-compress a geminated consonant to 0.45×–0.60× duration, label `gem=0`) and added shadda (stretch a single consonant 1.8×–2.3×, label `gem=1`), paired 1:1 with clean controls.
   - **Madd (`timing`) errors:** Synthesize shortened *madd* (compress 4–6 harakat *madd* to 1–1.5 harakat) and over-held short vowels.
   - **Tafkheem / Ghunna / Qalqalah contrastive negatives:**
     - Pull **non-Quranic MSA/colloquial Arabic** (Common Voice, FLEURS, ClArTTS, ArVoice) where `ن`/`م` have **no held ghunna**, `ق/ط/ب/ج/د` have **no qalqalah**, and emphatic/heavy consonants are lightened — explicitly supervising `ghunna=0`, `qalqalah=0`, `tafkheem=0` on those letters!
     - Pair with teacher-consensus audited real learner mistakes from reclaimed `tlog` + `qdat` + `/help` train.
3. **Hard-Phone Loss Weighting:** Upweight error-prone subtle Arabic phonemes (`ض, ظ, ذ, ث, ع, ح, ق, ص, ط, ں`, short vowels, and post-pause onset frames) so easy frequent consonants do not dominate the gradient.

### C. Realistic, Source-Aware Phone Augmentation & True `conf` Supervision
1. **Fix Super-Teacher phone-aug wiring** (`v2_phone_aug.py`, not `v2_phone_augment`) so the Teacher trains on full MEMS EQ, AGC, real codecs, tempo, and silence padding from step 1.
2. **Real codecs (cached on disk):** Replace `codec_backend="sim"` with real `ffmpeg` **Opus (12–48 kbps), AAC, AMR-WB, AMR-NB** plus simulated WebRTC noise-suppressor / packet-loss micro-dropouts (20–60 ms).
3. **Source-aware augmentation:** Full mic/room/codec chain on `clean_mushaf` and `e3pp`; light/tempo-only augmentation on already-degraded `phone_crowd` and `learner_real` (eliminating double degradation).
4. **Vocal-Tract Length Perturbation (VTLP) + pitch shift:** Covers children, female, and elderly voices.
5. **True post-augmentation `conf` target (fixing the v2 bug):** On **100%** of batches (never overwritten by clean teacher `conf`), supervise `conf` per 20 ms frame with:
   $$\text{conf}_{\text{target}}(t) = \text{audio\_quality}_{\text{post-aug}}(t) \times P(\text{teacher matches acoustic truth at } t)$$
   plus hard-negative non-speech clips (breaths, coughs, room chatter, mic bumps) mapped to `speech_state = non_speech` and `foreign` / `blank`.

---

## 4. Architecture & Distillation Upgrades

### A. Super-Teacher Ensemble (Offline Ceiling: `< 0.35%` Studio / `< 0.55%` Phone PER)
- **Teacher 1:** Full-schedule (8 full epochs, not 3.3!) **600M `facebook/w2v-bert-2.0`** (MIT) with fixed `v2_phone_aug`, full `E3+++`, `speech_state` head, and contrastive pronunciation heads.
- **Teacher 2:** Diverse clean-room **~300–600M second backbone** (e.g., `facebook/mms-300m` / `w2v2-xls-r-300m` or `nvidia/stt_ar_fastconformer` / large non-streaming Conformer, verified MIT/Apache-2.0) fine-tuned on the exact same `ref-v3` + 20 ms heads.
- **Ensemble extraction:** Average calibrated log-posteriors across both Teachers + extract **both mid (L12) and top (L24)** hidden states (higher-fidelity PCA-384 or dual 256+256) + 20 ms `speech_state`, `timing`, `gem`, `boundary`, and articulatory soft targets.

### B. Two-Stage "Causal Bridge" Distillation & Low-Latency Word Timing (Closing the 3×–5× Gap Without Delay Drift)
Stealing the exact mechanism that let 25 MB `v2-lite` beat 68 MB `v2-full` — while fixing v2's **+240 ms word-start timing lag** (Qira'ah QDC benchmark: v1 median word-start 100 ms / 53 ms de-biased / +83 ms offset vs v2 243 ms / 100 ms de-biased / +240 ms offset):
1. **Stage A — Causal Bridge Teacher (~120–150M Zipformer2-L, streaming):**
   - Distilled from the offline Super-Teacher Ensemble with **zero KD delay slack (`kd_delays = "0"`, never widening to `0..5`!)**, optional **FastEmit CTC delay penalty** (`fastemit_lambda`), and **annealed temperature (`T = 2.0 → 1.0`)** so the streaming model emits sharply on acoustic onset instead of waiting for free slack.
   - Trained with `left = 256` from epoch 1.
2. **Stage B — Shipping `Tilawa-v3-full` (≤65 MB) & `Tilawa-v3-lite` (≤25 MB):**
   - Distilled jointly from **BOTH the Offline Super-Teacher Ensemble AND the Live Causal Bridge Teacher** on **100% of batches** (including `E3+++`, reclaimed `tlog`, and noisy augmented batches!) with **`kd_delays = "0"`** (plus FastEmit if validated in Phase 2 Ablation E).
   - **Every head gets live zero-lag causal distillation**, including **`inter1_log_probs`** (eliminating the v2 `full` honesty gap!) and the 20 ms heads (`timing`, `gem`, `boundary`, `speech_state`, articulatory).
   - **Lightweight adapter branch for articulatory heads:** Route `tafkheem` / `ghunna` / `qalqalah` through a small dedicated 1-layer residual adapter off the 50 Hz tap so their contrastive gradients never trade off against primary phoneme PER.

### C. Eliminating the Streaming Chunk-Edge Blind Spot
- Add a **small fixed right-context lookahead** (e.g. **120–160 ms** overlapped chunk right-context, serving `chunk = 16` + `right = 4` = ~440–480 ms total hop latency, keeping single-thread browser WASM well above 10× real time).
- Every decoded frame now sees at least 120–160 ms of future acoustics — eliminating right-edge phonetic blur and post-pause consonant clipping.
- Train strictly on shippable streaming configs (`c16` / `c24`, `l256`) from epoch 1 — zero wasted capacity on unused chunk sizes.

---

## 5. Engine Upgrades: Dual-Mode Checking & Calibrated Gating

1. **Immediate Quick Fix (Zero Training):** Fix Basmala-before-*muqatta'at* phrase stripping (`الٓر`, `الٓمٓ`, etc.) in `packages/core/src/checker.ts` — immediately removes clip `[16]` from Juz 1–13.
2. **Silence-Aware Omission & Post-Pause Verification:**
   - Wire 20 ms `speech_state` (`silence` / `speech` / `non_speech`) into `HeadFrames`, `tracker.ts`, and `checker.ts`.
   - Use measured `silence` spans for automatic *waqf*/*wasl* form selection and to stop swallowing weak post-pause onsets (`إِذَا`, `إِذْ`, `قُلْ`) as clean omissions when `P(speech)` is active in the gap.
3. **Calibrated Gating (Replacing Hand-Tuned Rules):**
   - With the fixed post-augmentation `conf` head + causally distilled `inter1` + `speech_state`, fit a tiny, interpretable **calibrated logistic gate** on dev suites (`lab-practice` + `field-dev-v2` + `help-train`) optimizing recall at ≤ 0.02 FW / 5 min.
4. **Dedicated Pronunciation Mode (Alongside Ultra-Quiet Memorization Mode):**
   - Keep **Memorization Mode** focused on word-level wrong/omitted/added/skipped errors with near-zero false warnings.
   - Add opt-in **Pronunciation Mode** (`mode: "pronunciation" | "memorization"`) that scores and reports structured per-phone & tajweed errors (gated by the calibrated `conf` head so noisy audio downgrades to `uncertain` instead of false-flagging):
     - **Makharij (single-consonant swap):** Dual-head (`log_probs` + `inter1`) phone-level LLR over aligned word span.
     - **Harakat (short-vowel swap/drop):** Focused vowel LLR check on aligned nuclei & endings.
     - **Shadda (dropped/added gemination):** Combined `gem` head probability + speaker-rate-normalized consonant duration from `timing`.
     - **Madd (short/long elongation):** Delayed speaker-rate-normalized vowel duration ratio from `DelayedDurations` against `ref-v3` `madd` class (`tabii`, `munfasil`, `muttasil`, `lazim`, `aarid`).
     - **Tajweed articulatory (`tafkheem`, `ghunna`, `qalqalah`):** Wire the 3 contrastive 20 ms heads into `HeadFrames` and score over each target site's 20 ms span after right-context lands.

---

## 6. 5-Phase Execution Roadmap (~$3,100–$4,400 of ~$13k+ Remaining Credits)

### Phase 0 — Bug Fixes, Audits & Pronunciation Benchmark (Days 1–2 | ~$20 Modal)
1. Fix the 4 verified v2 pipeline bugs (`conf` target override, Teacher `v2_phone_aug` wiring, `OnlineE3PP` donor support cap, Basmala-before-*muqatta'at*).
2. Build and freeze **`pronun-bench-v3`** (strictly held out from training): a 7-category Pronunciation Error Eval Suite (makharij, harakat, shadda, madd, ghunna, tafkheem, qalqalah) combining held-out `qdat_bench`, audited real learner clips, and controlled minimal-pair edits, plus a dedicated **post-pause onset** slice.
3. Implement `E3+++` (full confusion matrix + duration-edited shadda/madd + contrastive non-Quranic articulatory negatives + hard-negative non-speech clips) and cached real `ffmpeg` codecs + source-aware augmentation + VTLP.

### Phase 1 — Super-Teacher Ensemble & Reclaimed Crowd Phone Corpus (Days 3–5 | ~$700–$1,000 Modal)
1. Train **Teacher 1** (600M `w2v-bert-2.0`, full 8 epochs, fixed `v2_phone_aug`, `E3+++`, `speech_state`, contrastive aux heads) and **Teacher 2** (diverse clean-room 300–600M backbone) on 8× H100/H200.
2. **Go/No-Go Checkpoint 1:** Ensemble must clear **`< 0.35%` studio PER**, **`< 0.55%` phone PER**, **`≥ 97%` minimal-pair honesty**, and **> 0.90 AUC** on contrastive shadda/tafkheem/ghunna/qalqalah dev checks before extracting targets.
3. Extract ensemble multi-layer targets (L12 + L24 + full 38-class posteriors + 20 ms heads) across the clean corpus **AND** consensus-filter the ~455k discarded `tlog` clips into a new **as-said real-phone distillation bucket**.

### Phase 2 — Causal Bridge Teacher & 5 Focused Ablations (Days 6–8 | ~$750–$1,050 Modal)
1. Build **`timing-bench-v3`** on Modal (`tilawa-private-eval:/phase5-inputs/timing-bench-v3/`): reproduces the Qira'ah QDC word-segment timing benchmark across 9 reciters × 6 surahs (Al-Fatiha `1`, Ar-Rahman `55`, Al-Mulk `67`, An-Naba `78`, Ad-Duha `93`, Al-Ikhlas `112`; excluding wholesale-shifted files and word 0), measuring raw & de-biased median word-start/end error, median offset, `% within 100 ms`, `% within 250 ms` via CTC Viterbi alignment + SDK `startMemorization` cross-check for **v1, v2, and every v3 candidate** (plus phone/learner timing where timed labels exist).
2. Train the **Causal Bridge Teacher (~120–150M Zipformer2-L)** from the offline Super-Teacher Ensemble (**`kd_delays = "0"`**, annealed temperature `2.0 → 1.0`, `l256`, optional FastEmit validated first).
3. Run **5 cheap, decisive student ablations** (1,500h / 8 epochs each, dev splits + `timing-bench-v3` only):
   - **Ablation A (Lookahead):** Fixed 120–160 ms right-context lookahead vs v2 block-chunking.
   - **Ablation B (Reclaimed Phone Data):** Adding consensus-filtered as-said `tlog` distillation bucket vs clean-only.
   - **Ablation C (Silence Representation):** 20 ms `speech_state` head alone vs `speech_state` + explicit CTC `<pause>` (≥ 300 ms).
   - **Ablation D (Pronunciation Branch):** Shared encoder vs lightweight dedicated articulatory adapter + contrastive hard-phone weighting.
   - **Ablation E (Emission Latency / Timing Gate):** `kd_delays = "0"` vs `kd_delays = "0" + FastEmit` vs `kd_delays = "0,1,2"`, scored jointly on **`timing-bench-v3`** AND phone PER / `pronun-bench-v3` dev; pick the winner by both.
4. **Go/No-Go Checkpoint 2:** Winning ablation recipe must push streaming `lite`/`full` dev phone PER **below 1.2%** on `lab-practice` phone (down from 2.48%), deliver a sharp jump on `pronun-bench-v3` dev, **AND match or beat v1 on `timing-bench-v3` studio audio** (`median word-start <= 100 ms` raw / `<= 53 ms` de-biased, `median offset <= +83 ms`, `within 100 ms >= 52%`, `within 250 ms >= 83%`, `word-end <= 89 ms`) before launching Phase 3.

### Phase 3 — Full-Scale `Tilawa-v3-full` & `Tilawa-v3-lite` (Days 9–11 | ~$1,400–$2,000 Modal)
1. Train **`Tilawa-v3-full` (≤65 MB int8)** and **`Tilawa-v3-lite` (≤25 MB int8)** for 25 epochs with **Dual-Teacher Distillation** (Offline Ensemble + Live Causal Bridge on 100% of batches and all heads including `inter1`), true post-augmentation `conf`, and Stage 2 learner adaptation + last-5 checkpoint averaging.
2. Export single-graph streaming selective-int8 ONNX (`per_onnx_vs_torch == 0.0`) with `speech_state` and all pronunciation heads verified in Node & browser WASM.

### Phase 4 — Engine Pronunciation Mode & Calibrated Gating (Days 12–13 | ~$200 Modal)
1. Wire `speech_state` omission/waqf handling, calibrated logistic confirmation gate, and opt-in **Pronunciation Mode** in `packages/core/src/`.
2. Calibrate strictly on dev suites (`lab-practice`, `field-dev-v2`, `help-train`, `pronun-bench-v3-dev`).

### Phase 5 — Single Frozen Holdout Evaluation & Release Verification (Days 14–15 | ~$200 Modal)
Run ONE frozen pass of `Tilawa-v3-full` and `Tilawa-v3-lite` across all untouched v2 holdouts + frozen `pronun-bench-v3-eval` + single-thread browser WASM latency/thermal benchmark.

---

## 7. Target Scorecard: Tilawa v2 (Actual) vs. Tilawa v3 (Target)

| Metric (Untouched Holdouts) | Tilawa v2 **Lite** *(actual)* | Tilawa v2 **Full** *(actual)* | **Tilawa v3 Target (`full` / `lite`)** |
|---|---:|---:|---:|
| **Studio PER** *(15 unseen reciters)* | 2.01% | 2.07% | **≤ 0.40% / ≤ 0.55%** |
| **Unseen Exam Phone PER** *(15 reciters)* | 2.49% | 2.68% | **≤ 0.65% / ≤ 0.85%** |
| **Held-Out Crowd Phone PER** *(`tlog`)* | 3.91% | 4.41% | **≤ 1.30% / ≤ 1.60%** |
| **Unseen Learner PER** *(`qdat_bench`)* | 3.35% | 3.00% | **≤ 1.20% / ≤ 1.50%** |
| **Juz 1–13 True False Warnings** *(7.5 hrs)* | 0.067 / 5m *(6 true FW)* | ~0.11 / 5m | **≤ 0.02 / 5m** *(≤ 2 in 7.5 hrs)* |
| **`field-eval-v2` True False Warnings** *(84 users)* | **0.00 / 5m** *(0/48)* | ~0.00 / 5m | **0.00 / 5m** *(while lifting confirmed-mistake recall ≥ 85%)* |
| **Memorization Recall / Precision** *(unseen exam phone)* | 83.9% / ~98% | 87.3% / ~97% | **≥ 95% / ≥ 97%** |
| **Unseen Learner Known-Passage P / R** *(388 clips)* | 93.3% / 80.0% | 91.9% / 81.4% | **≥ 96% / ≥ 92%** *(0 clean FW)* |
| **Pronunciation Mode — Makharij & Harakat F1** | *(ignored by checker)* | *(ignored by checker)* | **≥ 90% P / ≥ 85% R** *(≤ 0.15 FW/5m on clean phones)* |
| **Pronunciation Mode — Shadda / Madd / Tajweed F1** | *(unwired / non-contrastive)* | *(unwired / non-contrastive)* | **≥ 88% P / ≥ 80% R** across shadda, madd, ghunna, tafkheem, qalqalah |
| **Word Timing — Studio QDC** *(9 reciters × 6 surahs)* | 243 ms raw / 100 ms de-biased *(v1: 100 / 53 ms)* | ~243 ms / ~100 ms | **≤ 100 ms raw / ≤ 53 ms de-biased, offset ≤ +83 ms, ≥ 52% @100ms, ≥ 83% @250ms, end ≤ 89 ms** *(match/beat v1)* |
| **Size (int8) & Browser WASM Speed** | 24.7 MB / 20× RT | 67.8 MB / 13× RT | **≤ 65 MB & ≤ 25 MB / ≥ 12×–18× RT (≤ 480 ms hop)** |
| **License** | MIT + CC-BY-4.0 | MIT + CC-BY-4.0 | **100% Clean-Room MIT + CC-BY-4.0** |
