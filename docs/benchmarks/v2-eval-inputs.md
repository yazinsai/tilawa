# Tilawa v2 Standardized Evaluation Inputs (`phase5-inputs`)

Prepared & verified: **2026-11-24** (`2026-11-24T16:19:38Z`), Modal volume `tilawa-private-eval:/phase5-inputs/`.  
Preparation script: [`modal/v2_eval_inputs_prep.py`](../../modal/v2_eval_inputs_prep.py)  
Unit tests: [`tools/test_v2_eval_inputs_prep.py`](../../tools/test_v2_eval_inputs_prep.py)  
Downstream frozen harness: [`modal/v2_phase5_eval.py`](../../modal/v2_phase5_eval.py)

Pure CPU audio normalization and `ref-v3` target preparation only — **no model inference, checkpoint evaluation, or holdout peeking was performed.** All audio remains isolated on `tilawa-private-eval`; this document records only aggregate non-private counts, pinned source revisions, schema guarantees, and manifest SHA-256 digests.

---

## 1. Verified Inventory (`tilawa-private-eval:/phase5-inputs/`)

All 7 suites are normalized to **16 kHz mono PCM16 WAV** (`sampleRate=16000`, `channels=1`, `sampleWidth=2`) with per-file `sha256` and `pcmSha256` digests, `tilawa.v2.eval-manifest/1` manifests, and clean-room MIT `ref-v3` (`tilawa-atomic-v3`, 38 tokens, IDs `0..37`) canonical and legal `waqf` target sequences.

- **`packages/core/assets/ref-v3.json` SHA-256:** `e99a307aec4fd5d5d5bf8f3ad0d9dcb7f6f92c92f3e98c56a0ece874482d1c37`
- **`tools/bench_v2_blocklist.json` SHA-256:** `5aad3e66daa5a0235bb63ab98f4b3225416c25fd3a6bea068f1a61f52189c988`
- **Volume index:** `tilawa-private-eval:/phase5-inputs/index.json` (`tilawa.v2.phase5-inputs-index/1`)

| Suite | Role | Items | Scored / Clean Min | Raw Audio Min | Raw Audio Hours | Total WAV MB | Corrupt / Missing | Phase 5 Loader Check | Manifest SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **`gold-per-v1`** | Frozen holdout | 233 | 39.28 | 39.28 | 0.6547 | 75.44 | 0 / 0 | `ready` (233 / 39.28 min) | `4caef99d178b462663f810304e7448f0cbb377c24f02047d709ff081fe16add0` |
| **`zaibihassan`** | Frozen holdout | 99 | 336.85 | 463.19 | 7.7198 | 889.33 | 0 / 0 | `ready` (99 / 336.85 min) | `a7562072bc69731f48433a2f32b8e7ac1a12f272a20b9a805494f284ec571353` |
| **`qdat-bench`** | Frozen holdout | 159 | 24.42 | 24.42 | 0.4070 | 46.90 | 0 / 0 | `ready` (159 / 24.42 min) | `925f6bd756e7f9b1c48b64feb6ce2f21efb366a03441271e6dc4f8f064f447bf` |
| **`qud-alignment`** | Eval-only regression | 11 | 197.55 | 235.33 | 3.9221 | 451.83 | 0 / 0 | `ready` (11 / 197.55 min) | `b5470d18cd36a9f2d6597f6a4fb3d6779e2ff80f03f8603591e55771758f7ba5` |
| **`leadin-audio`** | Frozen scoreboard input | 374 | 63.89 | 63.89 | 1.0649 | 122.70 | 0 / 0 | `ready` (374 top-level WAVs) | `8156b8e78346249b6dc1f425ff95444eb9978a1e7c9e87423a14775805163b4d` |
| **`gold-dev`** | Phase 2–4 dev | 165 | 37.25 | 37.25 | 0.6209 | 71.54 | 0 / 0 | n/a (dev suite) | `f025b743f6081a2109dd4b1551b48df3a3937c6de115a455aa6bb9705dac4d6b` |
| **`lab-practice`** | Phase 2–4 dev | 200 | 868.48 | 868.48 | 14.4747 | 1,667.49 | 0 / 0 | n/a (dev suite) | `2fd14fce0b19cd27dbb67eaaf098c247962405630573cbcce54f0f93ed1362bf` |
| **Total (7 suites)** | **5 Phase 5 + 2 Dev** | **1,241** | **1,567.72** | **1,731.84** | **28.8641** | **3,325.23** | **0 / 0** | **5 / 5 ready** | — |

*(Note: `juz-1-13` and `field-eval-v2` / `help-v2` live separately at `tilawa-private-eval:/juz-1-13/` and `tilawa-private-eval:/help-v2/` as ingested in Phase 0.2.)*

---

## 2. Suite Details & Provenance

### Phase 5 Frozen Evaluation Inputs

1. **`gold-per-v1`** (`frozen-holdout`, 233 items, 39.28 min)
   - **Sources:** 191 clips from `tarteel-ai/tlog` (rev `9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51`, CC-BY-4.0) + 42 audited clips from consented `tilawa-help` (`/help/v1`).
   - **Device tags:** `tlog` = 191, `phone` = 26, `laptop` = 16.
   - **Targets:** Every item carries `refV3` (`canonical`, `canonicalIds`, `waqf`, `waqfIds`, `waqfEndWords`, `waqfEndWordIds`). Full-ayah items populate `refSpan` (matching `v2_phase5_eval.ref_phonemes`); partial-ayah / multi-occurrence text spans populate `refWordSpan` and exact word-sliced `asSaid`.

2. **`zaibihassan`** (`frozen-holdout`, 99 items, 336.85 clean min / 463.19 raw audio min)
   - **Source:** `zaibihassan/Quranic-Recitation-Data` (rev `38cd909ac07661b122d8ebee99c93b6a3f9b208a`, Apache-2.0), exact 15 holdout reciters across surahs `36, 55, 67, 78, 112, 113, 114`.
   - **Exclusion:** `zaib-idris-abkar-036` excluded due to corrupted/garbled source audio (per `docs/benchmarks/bench-v2.md`).
   - **Duration & targets:** `durationS` stores exact clean spoken-word duration (336.85 min, matching `sessions.ts` and `v2_phase5_eval.py`'s `336.9 min` expectation); `audioDurationS` stores full WAV duration (463.19 min). Every item carries `device: "studio"`, `refSpan`, and `refV3`.

3. **`qdat-bench`** (`frozen-holdout`, 159 items, 24.42 min)
   - **Source:** `obadx/qdat_bench` (rev `8003b22ece41b26ea65e0dd71843e5943686a4fa`, MIT / CC-BY-4.0), 159 learner clips of `5:109` words 8–15 (`158` unique PCM SHA-256s), verified 1:1 against `tools/bench_v2_blocklist.json`.
   - **Targets:** Preserves learner **as-said** phonetic transcripts converted into `tilawa-atomic-v3` (`asSaid`, `refV3.asSaid`, `refV3.asSaidIds`) alongside the canonical `5:109` words 8–15 `refV3` and `tajweedLabels`, with `clean: false` and `device: "learner"`.

4. **`qud-alignment`** (`eval-only-regression`, 11 items, 197.55 clean min / 235.33 raw audio min)
   - **Source:** `QUD-Technologies/quran-alignment-benchmark` (`v1`, rev `76c3d804d082c3cc189601faf13a41996e17b6dc`, CC-BY-4.0 annotations — **strictly eval-only, never used for training**).
   - **Scope:** Exact 11 non-hadr, non-witr scored recordings (`afasy-baqarah`, `badri-juz-tabarak`, `diban-sad`, `jaber-nisa`, `witr-muawwidhat` excluded, matching `docs/benchmarks/v1-release/session-qud-int8-441dddc3.json`).
   - **Duration & targets:** `durationS` matches `packages/core/src/bench/sessions.ts::qudSession` (excluding special non-Quran tokens such as `basmala`/`istiadha`/`takbir` in `truth.words` and `truth.non_quran` intervals → 197.55 min vs `197.5 min` in `v2_phase5_eval.py`). `refV3` captures the ordered recited word sequence; clean single-surah studio recordings also carry `refSpan`.

5. **`leadin-audio`** (`frozen-scoreboard-input`, 374 items, 63.89 min)
   - **Source:** All 374 unique `tlog` lead-in / lead-out clips referenced by [`docs/benchmarks/leadin-v2-manifest.json`](leadin-v2-manifest.json) from `tarteel-ai/tlog` (rev `9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51`, CC-BY-4.0).
   - **Layout:** WAVs are placed directly at `/phase5-inputs/leadin-audio/<shard>_<row>.wav` so `packages/sdk/src/bench/decode-cli.ts --wavs /private/phase5-inputs/leadin-audio` consumes them directly (it filters `*.wav`), alongside `/phase5-inputs/leadin-audio/manifest.json` with `refSpan` and `refV3` targets.

### Phase 2–4 Dev Evaluation Inputs (Strictly Disjoint from All Frozen Holdouts)

6. **`gold-dev`** (`phase2-dev`, 165 items, 37.25 min)
   - **Source:** Clean (`kind == "none"`) `/help/v1` `train`-split clips from `tilawa-help`.
   - **Disjointness guarantee:** Hard-filtered and asserted to have **zero clip overlap and zero speaker overlap** with both `gold-per-v1` (233 clips) and `/help/v1` eval (all 30 eval speakers / 413 eval clips in `tools/bench_v2_blocklist.json`).

7. **`lab-practice`** (`phase2-dev`, 200 items, 868.48 total audio min / ~434.24 min per channel)
   - **Source:** `tilawa-lab:/data/lab-v1.5` `practice` split: 100 sessions × `{studio, phone}` = 200 WAVs across the 16 practice reciters in `docs/benchmarks/lab-reciters-v1.json`.
   - **Disjointness guarantee:** Asserts **zero `exam` reciters** (`readId` check against all 16 exam reciters) and **zero `exam` session IDs**. Each item stores `plantedMistakes`, `clean`, and `refV3` built from the session's truth word sequence.

---

## 3. Clean-Room License Firewall & Integrity Checks

- `enforce_license_firewall` fails closed on every forbidden source pattern in `tools/bench_v2_blocklist.json` (`Quran-Lab/*`, `Muno459/*`, `QUD-Technologies/quranic-universal-ayahs`, `IqraEval/QuranMB.v2`, `QCRI/QASR`, `MohamedRashad/SADA22`).
- `verify_phase5_inputs` verifies across all 1,241 WAVs:
  1. Valid RIFF/WAVE 16 kHz mono PCM16 header and non-truncated PCM payload.
  2. Exact `sha256`, `pcmSha256`, and `audioDurationS` match against `manifest.json`.
  3. Valid `ref-v3` (`tilawa-atomic-v3`) `canonicalIds` and `waqfIds` (all IDs in `1..36`, zero adjacent duplicates), valid `asSaid` encoding, and valid `refSpan` lookup via `v2_phase5_eval.ref_phonemes`.
  4. Direct execution of `modal/v2_phase5_eval.py::_suite_jobs` and `check_expected` for all 4 Phase 5 replay suites (`gold-per-v1`, `zaibihassan`, `qdat-bench`, `qud-alignment`) plus exact count of 374 top-level `*.wav` files for `scoreboard:leadin-audio`.

### Downstream Harness Note (`modal/v2_phase5_eval.py`)

During Modal verification, invoking `v2_phase5_eval._suite_jobs` with `DATA = Path("/private")` raised `ValueError: '/__modal/volumes/<id>/...' is not in the subpath of '/private'` because Modal mounts `/private` as a symlink while `v2_phase0_pareto.within()` resolves paths and `modal/v2_phase5_eval.py:443` calls `audio.relative_to(DATA)` without resolving `DATA` (unlike `tools/v2_phase0_pareto.py:59`, which sets `root = root.resolve()`). `verify_phase5_inputs` passes `p5.DATA = Path("/private").resolve()`; `modal/v2_phase5_eval.py` should update `DATA` / `_suite_jobs` to resolve `DATA` before the live Phase 5 run.

---

## 4. Verification Commands

```bash
# Deterministic local unit tests (no network, no Modal, no private data)
python3 -m unittest -v tools/test_v2_eval_inputs_prep.py tools/test_v2_phase5.py

# Re-verify all 7 suites on tilawa-private-eval (pure CPU, no inference)
modal run modal/v2_eval_inputs_prep.py --verify-only

# Re-prepare specific suite(s) idempotently (skips already-verified WAVs)
modal run modal/v2_eval_inputs_prep.py --suites gold-per-v1,zaibihassan
```
