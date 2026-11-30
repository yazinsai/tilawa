# Phase 0.3 baseline harness and Phase 1 readiness

Audited 2026-11-24, Modal profile `amal-invest`, environment `main`.
No baseline replay, model inference on private audio, or GPU worker was run.

## Frozen baseline

`v2` was `6510c794add402585a169b284918e9ab0db6cfbc`. It contains all four
2026-11-22 folds, including in the SDK's vendored engine:

| Fold | Merge |
|---|---|
| tracker-istiadha-lock | `33bb3917` |
| checker-parallel-phrase-collapse | `7ba1e8fa` |
| checker-skip-span-dedupe | `5629a4e3` |
| checker-tajweed-nasal-ending | `8cb52cb4` |

The research `packages/core/src` and `packages/sdk/src` Git trees at that `v2`
commit are identical to those at `8cb52cb4`. The package is `1.0.0-rc.1`, with
engine pin `8cb52cb4af3a6697d600a6f0292c86e17956a246`. This is not a claim that
all later `main` changes are on `v2`.

| Tier | Frozen registry model | SHA-256 |
|---|---|---|
| full | spliced-clean@1-int8 | `714e98addee73b1b8781ad7d99b6d3c745acd9116638baf4e12891f53a15af1b` |
| lite | spliced-clean-lite@1-int8 | `4974de78d3c35d2542e7a24d99b747e1160d6e31e366fb68492b74a789890f1b` |

Existing `modal/lab_decode.py` calls `lab_run.shard` against the caller's
worktree, then `pnpm --filter @tilawa/sdk decode` for 20 ms Node/ONNX streaming
pushes. It writes listener evidence; it does not freeze rc.1 or preserve the
complete production session event channel. `lab_run.source()` packages the
caller's tracked and nonignored source. These are useful patterns, but blindly
reusing them would allow baseline drift.

`modal/review_asr.py` already provides label-blind Qwen3/Whisper transcripts,
Nemotron transcription/likelihood experiments, audio/model hashes and calibration.
Its volumes and queue paths are bound to the lab. `modal/help_review_asr.py`
calibrates Qwen3/Whisper on local saved human findings. Neither automatically
accepts generic ASR as fine-pronunciation truth.

## Usage

```bash
# Local only: archive validation, no network, no images, no GPU.
python3 tools/v2_phase0_pareto.py dry-run
python3 -m unittest tools/test_v2_phase0.py
# After building packages/tilawa-core:
node --test tools/test_v2_phase0_replay.mjs

# Print the future invocation only:
python3 tools/v2_phase0_pareto.py run --models full,lite --asr

# Only after ingestion is complete and replay is authorized:
python3 tools/v2_phase0_pareto.py run --models full,lite --asr --execute
python3 tools/v2_phase0_pareto.py download
python3 tools/v2_phase0_pareto.py analyze .scratch/v2-phase0/baseline-rc1
```

`modal run modal/v2_phase0_baseline.py --models full,lite` is also a dry-run;
it registers no workers and needs no volume. `--execute` registers real workers.
The first smoke test before that guard attempted image setup and stopped on the
missing private volume; no replay or GPU worker ran.

The harness fails closed unless both versioned manifests contain all 14 Juz
recordings and 108 help reports with matching audio hashes, durations and session
configuration. It supports `full`, `lite`, or both. SDK source comes from a fixed
Git archive, never the evolving checkout. The Node adapter uses the public
`createTilawa` API, one ONNX thread, 20 ms pushes, the original mode/passage/policy,
and no additional VAD. It saves all position/checker events, emission clock,
end-of-session emissions, evidence and final mistakes. Both ONNX bytes and the
entire model manifest must match the frozen registry. Full is available under
`tilawa-lab:/data/models/spliced-clean-int8`; its manifest matches exactly. Lite
was absent from that directory listing; the harness can fetch the pinned model
URL on Modal and verify its hash. It never silently substitutes an experimental
model.

Outputs stay under `tilawa-private-eval:/baseline-rc1/`. Large evidence and input
files remain on Modal unless explicitly downloaded. Replays resume only when
source, input, model, reference, session configuration and Node adapter hashes
match. A stale replay stops rather than overwriting evidence.

Every Juz warning and location/class/time-matched surviving help user-denied
warning receives a sample-exact short WAV and tracker/checker context. Denied
incidents with missing source events or ambiguous matches remain explicitly
unresolved in the matching report. No event-ID equality is assumed across runs.
Audio clocks add the report's `audio.startMs`; truncated recordings are marked
as partial-session replays because the original state before saved audio cannot
be reconstructed from missing samples. `warningsPer5min` counts unique confirmed
warnings fired, including later resolutions. Final mistakes remain separately
available. `reviewedFalseWarningsPer5min` is explicitly incomplete until all
Juz warnings have reviewed truth; unreviewed warnings are not called false.

ASR uses Qwen3-ASR-1.7B and faster-whisper large-v3 on one L4 at a time. Each gets
only opaque clip IDs and audio. Transcription precedes comparison with the
tracker's expected-text hypothesis. Raw outputs, model revisions, config, hashes
and calibration decisions are saved. Supply reviewed clean, omission and
substitution clips in `/baseline-rc1/calibration-input.json` (schema in the Modal
module docstring). The same comparison rule must reach 95% agreement and 90%
omission/substitution recall, with at least five examples of each class. Missing
or failed calibration leaves all cases queued. Suspected real slips,
disagreements and a deterministic 10% spot sample of provisional agreements are
queued. Fine-pronunciation claims remain provisional. Human findings retain
verbatim text and require the exact clip hash.

`triage.json`, `summary.md`, and `pareto.svg` contain exact warning counts by
root-cause **hypothesis**, separated from human-reviewed false warnings. Waqf,
clipping, drift and introductory-phrase categories require corresponding audio,
trace or independent-transcript evidence. Unknowns stay unresolved. A category
heuristic cannot establish a causal diagnosis or alter benchmark labels.

## Phase 1 volume audit (read-only)

Listings used `modal volume ls ... --json`; a single small full-model manifest
was downloaded to check packaging. Directory-size fields in Modal listings are
not recursive corpus byte totals. Presence does not prove license approval,
complete snapshots or absence of held-out speakers.

| Volume | Observed | Reuse / missing work |
|---|---|---|
| tilawa-tlog | 743 `pass1/*.parquet`, 743 `emb/*.parquet`; 411 clean-of-00411 + 332 unclean-of-00332, no gaps within those series; 6 cluster maps | Reusable v1 teacher paths/top-5 and speaker clustering. PLAN-v2's 745-shard count needs reconciliation with the source inventory; not evidence of two missing files in these series. |
| tilawa-student | 743 `s1` shards, 109 MiB `manifest-s1.jsonl`, noise/RIR banks, 59 run entries, eval directories, kids/kids_v2 | Prepared FLAC + old phoneme labels + truncated top-5 KD. New atomic labels, legal waqf, full posteriors and hidden states are absent from this preparation path. |
| tilawa-lab | lab-v1…v1.5u, sources/public/recordings, realuser sets, ext-eval, 33 model directories, review outputs | Reuse held-out manifests and review calibration. Models are mainly full-tier experimental exports; do not train on these evaluation assets. |
| tilawa-bench | 16 QUD alignment parquets; E1 ikhlas and qdat_bench parquets | Evaluation only. qdat_bench must remain excluded from training. |
| tilawa-help | 902 WAVs and 297.6 KiB labels.jsonl | Legacy help data available; reconstruct speaker-safe train subset while preserving frozen 388-clip/29-speaker eval. Not the new help-v2 reports. |
| tilawa-hf-cache | TLOG audio cache has 743 shards at `9fe4f7e6…`; Qwen/Whisper/Nemotron and old teacher caches; qdat, broad Arabic and some mushaf audio | Good starting cache; detailed source licensing, holdout exclusion, deduplication and segmentation still required. |
| tilawa-private-eval | Not found at initial audit | Phase 0.2 ingestion must complete before `--execute`; harness does not create it. |

Additional HF cache listings:

- `obadx/qdat`: two of two train parquets at `624d5827…`.
- `MBZUAI/ClArTTS`: 26 of 26 train parquets at `2f6e820a…`.
- `MBZUAI/ArVoice`: 35 train parquets plus other source directories at `98ade23b…`; do not infer their composition without inspection.
- Common Voice 18 Arabic mirror: seven data entries including two train shards.
- FLEURS Arabic mirror: three train shards plus validation/test.
- `zaibihassan/Quranic-Recitation-Data`: only 14 reciter directories plus README
  in the cached snapshot, so the planned 128-reciter corpus is not fully present.
- `tarteel-ai/everyayah`: ten cached test parquets of a 13-shard series; incomplete
  and not automatically equivalent to the separately named source in PLAN-v2.
- No cache repo directory was listed for `obadx/muaalem-annotated-v3`,
  `rabah2026/Quran-Ayah-Corpus`, `fawazahmed0/quran-audio`,
  `Salama1429/tarteel-ai-everyayah-Quran`, or `facebook/w2v-bert-2.0`.

`student_prep.py` joins cached TLOG audio with `pass1` and `manifest-s1` and writes
16 kHz FLAC, old reference/hypothesis strings and top-5 probabilities. It has no
long-clip resegmentation or factorized-target path. `student_train.py` reads only
`/student/s1`, defaults to 30 s maximum clips, filters through the old gold
exclusions, and uses teacher/spliced targets with collapsed runs. Full supports
English LibriSpeech initialization; lite has no Arabic pretraining path. Existing
augmentation is noise/RIR/SpecAugment, not the planned codec/AGC/tempo pipeline.
It does not extract full-distribution/hidden-state targets or train the new heads.

Several cached sources and student run names refer to QASR, SADA and QuranMB.
Those caches must not enter the new training, distillation, tuning or checkpoint
selection path. Create a source/license allowlist and a union of all holdout
exclusions before any v2 ingestion. Then ingest missing clean-mushaf sources,
recover >30 s TLOG audio via pause/ayah segmentation, build phone/dev training
splits, deduplicate reciters/audio across sources, generate clean-room atomic and
waqf labels, and extract the new teacher's full posteriors/hidden alignments.
The listing audit establishes reusable storage, not Phase 1 training readiness.

## Verification

- `python3 -m unittest tools/test_v2_phase0.py`: 20 passed (manifest completeness,
  hashes/consent, clock-aware warning matching, sample-exact clip cuts, complete
  offline queue/report generation, calibration, stale evidence and truth separation).
- `node --test tools/test_v2_phase0_replay.mjs`: 2 passed (real tiny ONNX through
  the public session pipeline, plus rejection of a non-rc1 model).
- SDK: typecheck, build, 264 Vitest tests, packed-tarball smoke and sync-engine
  check all passed; 52 vendored files match `8cb52cb4`.
- Demo: build and 81 Vitest tests passed.
- Python syntax compilation, Node syntax check and Modal no-worker dry-run passed.
- Full private replay and GPU ASR inference intentionally remain unrun. The first
  real run still needs to validate cloud image/model loading against the populated
  private volume; local unit/integration tests do not claim that validation.
