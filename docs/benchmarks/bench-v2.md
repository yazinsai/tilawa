# `bench-v2` — Frozen Evaluation Specification & Unified Blocklist

Frozen: **2026-11-24** (Phase 0.4 of [`PLAN-v2.md`](../../PLAN-v2.md)).  
Machine-readable blocklist & helper: [`tools/bench_v2_blocklist.json`](../../tools/bench_v2_blocklist.json) / [`tools/bench_v2_blocklist.py`](../../tools/bench_v2_blocklist.py).  
Phoneme reference contract: [`packages/core/assets/ref-v3.json`](../../packages/core/assets/ref-v3.json) (`tilawa-atomic-v3`, 38 atomic tokens, IDs `0..37`, MIT clean-room).

---

## 1. Purpose & Governance

`bench-v2` freezes the unified evaluation suites, dev-vs-holdout separation, exact metric definitions, target bars, and reciter/speaker/clip blocklist governing all Tilawa v2 development (Phases 1–5):

- **Dev / Ablation Suites (Phase 2–4 tuning & gate selection):** `field-dev-v2`, `lab-practice`, `gold-dev`, `E1b` spliced-error probe, and `/help/v1` train.
- **Frozen Holdout Suites (Phase 5 ONE-SHOT evaluation — zero peeking during training, checkpoint selection, or threshold tuning):**
  1. **Juz 1–13 Continuous Clean Stress Test** (private, 14 files, 7.49 h / 450 min, 90 five-minute windows)
  2. **`field-eval-v2`** (frozen unseen contributor/session holdout of consented `/help/v2` WebRTC sessions: 84 sessions, 67 contributors, 174.22 min, frozen on `tilawa-private-eval:/splits/help-v2-split.json`)
  3. **Scoreboard Release Gates** (`/help/v1` 388 eval clips / 29 scored speakers, `gold-per-v1` 233 human-verified clips, lead-in/lead-out, stitched clean sessions 743 min)
  4. **Lab Exam** (16 unseen mp3quran Hafs reciters in `lab-reciters-v1.json`, phone + studio, 532 planted mistakes)
  5. **External Holdouts** (`zaibihassan` 15-reciter holdout 8.03 h / 99 clean files, `obadx/qdat_bench` 159 learners, `QUD-Technologies/quran-alignment-benchmark` regression)
  6. **Device Floor (B1)** (Mid-range Android Snapdragon 7xx Chrome WASM SIMD + iPhone XR/11 Safari, 10-min thermal latency/RTF)

---

## 2. Target Scorecard (`PLAN-v2.md` Section 5)

| Metric | Primary Suite(s) | Quran-Lab 3.1 | TajweedFormer V4 | Tilawa v1 (`rc.1`) | **Tilawa v2 Target (`full` / `lite`)** |
|---|---|---:|---:|---:|---:|
| **Studio PER** (`c24` / `c16`) | `lab-exam` studio + `zaibihassan` 15-reciter | 1.43% – 1.70% | 0.57% / 1.23% | 4.94% / 7.14% (`c16`) | **≤ 0.8% / ≤ 1.5%** (`c24`); **≤ 1.1% / ≤ 1.9%** (`c16`) |
| **Real Phone PER** | `field-eval-v2`, `help` 388, `gold-per-v1` (phone/laptop/tlog), `lab-exam` phone | 3.65% | 1.98% (`c24_l256`) | 4.82% gold (10.1% phone) | **≤ 1.8% / ≤ 2.8%** (gold phone ≤ 3.5%) |
| **Learner As-Said PER** | `obadx/qdat_bench` (159 learners, 5:109) | — | — | *(v1 teacher/student E1)* | Tracked as-said PER & error retention (no canonicalization drift) |
| **Everyday / Phone False Warnings (Long Clean)** | Juz 1–13 continuous (450 min, 14 files) + `field-eval-v2` clean stretches | — | ~10× studio degradation on phone/child | *(Phase 0.3 baseline)* | **≤ 0.15 / ≤ 0.30 FW per 5 min** |
| **Stitched / Lead-Out False Warnings** | `stitched-warnings-v1` (743 min) & `leadin-v2` (354 lead-outs, 53.2 min) | — | — | 1.35 / 1.69 per 5 min | **≤ 0.35 / ≤ 0.45 per 5 min** (bar ≤ 1.0) |
| **Memorization Precision / Recall (`help` free+leadin)** | `/help/v1` 388 eval clips (free with lead-in/out & declared) | — | — | 81.2% / 87.5% | **≥ 93% / ≥ 90%** (bar ≥ 90% / ≥ 80%) |
| **Held-Out Substitutions / Real-Error Recall** | `help` wrong_word (29), `lab-exam` phone (532), `E1b` spliced probe, `field-eval-v2` | 7/30 (23% w/ Muhaffidh) | 46% L2-KSU cons / 32% vowel | 18/30 (60%); 41.7% E1b canon | **≥ 25/30 (83%+) at ≤ 2 false reds; E1b canon ≤ 22%; beat V4 on real-error recall** |
| **Tracker Correct Ayah ≤ 5 s / False Jumps** | `help` clean (225 clips) + `lab-exam` + `zaibihassan` + `Juz 1–13` | — | — | 84.0% / 0.0% | **≥ 95.0% / ≤ 0.5%** |
| **Model Size (int8) & Latency** | Streaming ONNX export + B1 device floor | 72.7 MB / 620 ms | 56.5 MB / 480–620 ms | 67.8 MB & 24.7 MB / 480 ms | **≤ 65 MB & ≤ 25 MB / 480 ms (`c16`) or 600 ms (`c24`)** |
| **License** | Full artifact + training + ref-v3 provenance audit | NPL-1.3 | NPL-1.3 | MIT + CC BY 4.0 | **100% Clean-Room MIT + CC BY 4.0** |

---

## 3. Dataset Inventory, Splits & Metric Definitions

Bench CLIs (`help`, `decode`, `scoreboard`, `lab`) select `ref-v3.json` for a model manifest with `inventory: "tilawa-atomic-v3"`; `--ref <path>` overrides the selection. Other models retain `ref-v2.json`.

Phase 5 accepts `--asr` to triage Juz 1–13 warnings with the Phase 0 label-blind Qwen3-ASR + Whisper calibration protocol. Uncalibrated or unresolved findings remain in the human review queue. The license gate requires each exported `trainingSources` entry to include its source ID, MIT or CC-BY-4.0 license, and corpus manifest SHA-256.

### 3.1 Acoustic PER Metrics (`ref-v3` Atomic Space)
- **Primary Identity PER (`per_atomic`):** Levenshtein edit distance divided by reference length over the 36 non-special phonetic tokens (`2..36`, excluding `blank` id 0, `|` id 1, and `foreign` id 37). Because `ref-v3` factors shadda (`gem`), madd duration (`madd`), and qalqalah (`qalqalah`) out of the primary identity stream and eliminates repeated runs, `per_atomic` is directly comparable across studio and phone without run-collapse distortion.
- **Word-Boundary F1 (`boundary_f1`):** Precision/recall/F1 of emitted `|` (id 1) word boundaries against aligned `ref-v3` word boundaries within ±80 ms (2 frames @ 40 ms).
- **Waqf-Aware PER (`per_waqf`):** Minimum edit distance across canonical connected sequence and legal `ref-v3` pausal (`waqf`) variants at detected pause/clip boundaries, ensuring valid stops (`ة → ه`, tanween fath → `aa`, final short vowel → sukun, Hafs 7 alifs) never count as acoustic errors.
- **Auxiliary 20 ms Head Metrics (Phase 2+):**
  - `gem`: binary F1 / recall on shadda consonants vs singletons.
  - `madd_dur_mae`: speaker-rate-normalized duration ratio error across `madd_class` (`tabii` 2 vs `munfasil/muttasil` 4–5 vs `lazim` 6).
  - `conf`: AUROC / calibration ECE predicting frame-level acoustic error on phone vs studio audio.
- **Canonicalization Rate (`e1b_canon_rate`):** Share of `E1b` minimal-pair spliced errors (9 classes: `ح/ه`, `ع/ء`, `ص/س`, `ض/د`, `ط/ت`, `ق/ك`, `ذ/ز`, `ث/س`, missing shadda; 2,661 splices + 2,661 same-seam controls) where greedy decode outputs the canonical prompt phoneme instead of the spliced phoneme. Target: **≤ 22%** (vs 41.7% in v1).

### 3.2 Benchmark Suites & Splits

| Suite | Role | Split / Size | Primary Metrics | Storage / Provenance |
|---|---|---|---|---|
| **Juz 1–13 Continuous Clean** | **Holdout (Phase 5)** | 14 files, 1 private adult speaker, 7.49 h / 450 min (90 × 5-min windows) | FW / 5 min, time on right place, false jumps, waqf/wasl & breathing drift | Private Modal volume `tilawa-private-eval` (never in git) |
| **`field-dev-v2`** | **Dev (Phase 2–4)** | Frozen contributor/session dev split of consented `/help/v2` WebRTC sessions (`tilawa-private-eval:/splits/help-v2-split.json`) | User-denied FW Pareto, checker threshold calibration, Stage 2 learner adaptation | Private Modal volume `tilawa-private-eval` (never in git) |
| **`field-eval-v2`** | **Holdout (Phase 5)** | Frozen unseen contributor/session holdout: **84 sessions**, **67 contributors**, **174.22 min** (`tilawa-private-eval:/splits/help-v2-split.json`) | Phone PER, real-user FW / 5 min, confirmed/denied precision & missed-mistake recall | Private Modal volume `tilawa-private-eval` (never in git) |
| **`/help/v1` eval** | **Holdout (Phase 5)** | 388 scored clips (413 total eval clips), 29 scored speakers (30 total eval speakers) | Free+leadin & declared precision/recall, mutashabihat, short-clip FW/5 min, repeat FW (= 0), tracker ≤ 5 s / false jumps | Private Modal volume `tilawa-help`; split frozen in `tools/help_import.py` (seed 12) |
| **`gold-per-v1`** | **Holdout (Phase 5)** | 233 human-verified exact clips (191 `tlog` + 42 audited `help`: 26 phone, 16 laptop, 191 tlog) | Gold PER overall + by device (phone/laptop/tlog) + by group (pharyngeals, emphatics, hamza/ain, short vowels) | `docs/benchmarks/gold-per-v1.json` + `gold-per-v1-exclude.txt` |
| **`stitched-warnings-v1` & `leadin-v2`** | **Holdout (Phase 5)** | 129 stitched clean sessions (743 min) + 346 lead-ins (55.4 min) + 354 lead-outs (53.2 min) | FW / 5 min on stitched, lead-in, and lead-out recitation | `docs/benchmarks/stitched-warnings-v1.md`, `leadin-v2-manifest.json` |
| **`lab-practice`** | **Dev (Phase 2–4)** | 16 held-out mp3quran reciters (`lab-reciters-v1.json`), 100 sessions (429 min), phone + studio, 617 planted mistakes | Component-attributed wrong calls / 5 min, studio & phone PER, recall by error class | `docs/benchmarks/lab-reciters-v1.json` (split=`practice`) |
| **`lab-exam`** | **Holdout (Phase 5)** | 16 held-out mp3quran reciters (`lab-reciters-v1.json`), 100 sessions (427 min), phone + studio, 532 planted mistakes | Component-attributed wrong calls / 5 min, studio & phone PER, tracker lock ≤ 5 s & false jumps | `docs/benchmarks/lab-reciters-v1.json` (split=`exam`) |
| **`zaibihassan` 15-reciter holdout** | **Holdout (Phase 5)** | 15 reciters, surahs `36, 55, 67, 78, 112, 113, 114`, 100 files / 99 clean scored (336.9 clean recited min; `zaib-idris-abkar-036` corrupted audio excluded from headline) | Studio PER, FW / 5 clean min, warnings on repeats, % time located, first lock ≤ 5 s | `zaibihassan/Quranic-Recitation-Data` rev `38cd909a` (Apache-2.0) |
| **`obadx/qdat_bench`** | **Holdout (Phase 5)** | 159 learner clips (158 unique PCM sha256s, 159 `s<N>` speakers), 5:109 fragment | Learner as-said PER, error retention vs canonicalization | `obadx/qdat_bench` rev `8003b22e` (MIT/CC-BY) |
| **`QUD-alignment-benchmark`** | **Eval-Only Regression** | 16 continuous recordings (11 non-hadr scored, 197.5 min) | Long-form regression: FW / 5 min, % time located, wrong-position events | `QUD-Technologies/quran-alignment-benchmark` rev `76c3d804` (CC-BY-4.0 annotations; eval only) |
| **`E1b` Spliced Probe** | **Dev / Diagnostic** | 2,661 minimal-pair splices + 2,661 same-seam controls + 1,990 clean ayahs (EveryAyah Husary & Minshawy Juz 29–30) | Greedy recall, canonicalization rate (`≤ 22%`), posterior-preference recall, control FP | `docs/benchmarks/e1b-spliced-v1.md` |
| **Device Floor (B1)** | **Release Gate (Phase 5)** | Mid-range Android (Snapdragon 7xx, Chrome WASM SIMD) + iPhone XR/11 Safari, 10-min continuous session | RTF, highlight latency p50/p95 (`≤ 600 ms`), suspected latency p95 (`≤ 1 s`), memory & thermal stability | Sample harness (`measureLatency`, `realtime=true`) |

---

## 4. Unified Reciter, Speaker, Clip & License Blocklist

Machine-readable source of truth: [`tools/bench_v2_blocklist.json`](../../tools/bench_v2_blocklist.json).  
Every Phase 1–3 ingestion, pseudo-labeling, splicing, and distillation script **MUST** filter against `tools/bench_v2_blocklist.json` using `tools/bench_v2_blocklist.py`.

### 4.1 Summary Counts

| Blocklist Category | Count | Exclusion Scope |
|---|---:|---|
| **Lab mp3quran reciters** (`lab-reciters-v1.json`) | **32** (16 practice + 16 exam) | Name-matched (Arabic + English via `tools/lab_reciters.py`) across ALL training sources, ALL surahs, ALL riwayat |
| **`zaibihassan` eval reciters** | **15** | Name-matched + folder-matched across ALL training sources and ALL 114 surahs (not only the 7 eval surahs) |
| **Total named professional reciters blocked** | **47** (0 overlap between sets) | Zero audio from any of these 47 voices in training or teacher distillation |
| **`obadx/qdat_bench` clips / speakers** | **159 clips** (158 unique PCM sha256s; **159 `s<N>` speaker prefixes**) | All 159 exact clip IDs/hashes blocked; **see Speaker-Overlap Audit Finding below** |
| **`gold-per-v1` `tlog` clips** (`gold-per-v1-exclude.txt`) | **191** (136 `clean-*` + 55 `unclean-*`) | Exact `shard:row` excluded from every `tlog` training shard |
| **`gold-per-v1` `help` clips** | **42** (19 eval-split + 23 train-split audited) | Exact clip IDs excluded from training |
| **`/help/v1` eval speakers & clips** | **30 speakers** (29 scored + 1 audit-excluded) / **413 clips** (388 scored) | All 30 eval-split speakers and all 413 eval-split clips strictly excluded from training |
| **Juz 1–13 private continuous speaker** | **1 speaker** (14 files, 7.49 h / 450 min) | Isolated on `tilawa-private-eval`; never ingested into training |
| **`field-eval-v2` holdout** | **84 sessions** (67 contributors, 174.22 min) | Frozen on `tilawa-private-eval:/splits/help-v2-split.json` (private/anonymized; zero raw IDs or PII in git) |
| **Forbidden NPL / NC datasets & models** | **6 source patterns** | Hard-blocked by clean-room license firewall |

### 4.2 Critical Audit Finding: `obadx/qdat_bench` vs `obadx/qdat` Speaker Overlap
During Phase 0.4 verification against `obadx/qdat` (1,505 rows, 161 speakers `s0`..`s160`) and `obadx/qdat_bench` (159 rows):
- All **159** `qdat_bench` clips appear verbatim in `obadx/qdat` (158 unique PCM sha256 hashes).
- Moreover, those 159 clips span **159 distinct `s<N>` speaker prefixes** out of the 161 total speakers in `obadx/qdat` — meaning **1,486 of 1,505 rows** in `obadx/qdat` are additional takes of the **same 5:109 fragment by the same 159 held-out speakers**.
- **Rule:** `tools/bench_v2_blocklist.py::is_blocked_qdat(..., speaker_disjoint=True)` blocks all 159 speaker prefixes by default. Do **NOT** train on `obadx/qdat` rows from those 159 speakers while reporting `obadx/qdat_bench` as an unseen-speaker holdout.

### 4.3 Blocked Named Reciters (47 Total)

- **Lab Practice (16):** Khalid Abdulkafi, Dawood Hamza, Shirazad Taher, Saleh Alsahood, Saleh Al-Habdan, Abdulhadi Kanakeri, Abdulwali Al-Arkani, Neamah Al-Hassan, Mohammad Saleh Alim Shah, Jamaan Alosaimi, Mohammad Rashad Alshareef, Sayed Ahmad Hashemi, Khalid Mohammadi, Issa Omar Sanankoua, Anas Alemadi, Hassan Aldaghriri.
- **Lab Exam (16):** Ibrahim Al-Asiri, Ahmad Al-Hawashi, Ahmad Saber, Zaki Daghistani, Salah Alhashim, Adel Ryyan, Abdulbari Mohammad, Abdulmohsin Al-Harthy, Abdulrahman Alsuwayid, Abdulrahman Aloosi, Mohammad Khalil Al-Qari, Abdulrahman Al-Majed, Abdullah Al-Khalaf, Mohammad Albukheet, Hasan Saleh, Saleh Alshamrani.
- **`zaibihassan` Eval Holdout (15):** Abdallah Abdal, AbdulBari ath-Thubaity, Abdullah Khayat, Adel Kalbani, Alijon Qari, Fatih Seferagic, Idris Abkar, Islam Othman, Khalid Al Jalil, Muhammad Sulaiman Patel, Okasha Kameny, Peshawa Qadir al-Kurdi, Qari Bilal Muaz, Sadaqat Ali, Salman Obaid Al Mutairi.

### 4.4 Strict Clean-Room Licensing Firewall (Hard-Blocked Sources)
Never use for training, G2P/reference generation, distillation, checkpoint selection, or threshold tuning:
1. `Quran-Lab/*` (`zipformer_p-arabic-v2/v3/v3.1`, `tajweedformer-v4`, `tajweedformer-eval`, `quran-g2p`, `quran-tajweed-phonetics`) — **NPL-1.2 / NPL-1.3**
2. `Muno459/*` — **NPL-1.2 / NPL-1.3 derivative**
3. `QUD-Technologies/quranic-universal-ayahs` — **`qua-dataset-1.0` (free-app-only)**
4. `IqraEval/QuranMB.v2` (+ `IqraEval/IqraEval_Test_GT`) — **CC-BY-NC-4.0**
5. `QCRI/QASR` — **CC-BY-NC-2.0**
6. `MohamedRashad/SADA22` — **CC-BY-NC-SA-4.0**

*(Note: `QUD-Technologies/quran-alignment-benchmark` CC-BY-4.0 annotations are kept strictly eval-only for long-form regression.)*

## 5. Phase 5 Frozen-Pass Harness

- `modal/v2_phase5_eval.py`: the one-shot pass. Dry run by default (zero Modal workers); the pass needs `--execute --confirm-frozen-pass`, pre-registers `tilawa-private-eval:/phase5-frozen/<run_id>/frozen.json` (commit, tree, SHA-256 of engine archive, ref-v3, harness, models, manifests) and refuses a second pass via `/phase5-frozen/ledger.jsonl`.
- `tools/v2_phase5_scorecard.py`: `results.json` → `scorecard.md` / `scorecard.json` against §2; missing metrics fail closed.
- `tools/v2_device_bench.mjs` (+ `tools/v2_device_bench.html` for phones): B1 chunk p50/p95/p99, latency, RTF, memory, thermal drift.
