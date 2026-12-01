# `pronun-bench-v3`: pronunciation error benchmark

Phase 0 item 2 of [`PLAN-v3.md`](../../PLAN-v3.md) §6. It covers seven pronunciation categories plus a post-pause onset stress slice, in two splits:

- **`pronun-bench-v3-dev`** is for tuning, calibration and Checkpoint 2.
- **`pronun-bench-v3-eval`** is frozen and read once, in the Phase 5 pass.

Code:

- [`tools/v3_pronun_bench.py`](../../tools/v3_pronun_bench.py) holds the registry, validator, scorer and gates. It is stdlib only.
- [`modal/v3_pronun_bench_prep.py`](../../modal/v3_pronun_bench_prep.py) builds both splits on `tilawa-private-eval:/phase5-inputs/pronun-bench-v3-{dev,eval}/`.
- [`tools/test_v3_pronun_bench.py`](../../tools/test_v3_pronun_bench.py) holds the tests.

## Categories

The categories live in one registry (`Category`, `SUBTYPES`). A subtype outside the registry fails validation. Every category also accepts `learner`, which marks an audited real mistake with no finer label.

| Category | Subtypes | Raw score |
|---|---|---|
| `makharij` | `X>Y` for the 14 learner confusion groups of PLAN-v3 §3.B, both ways (`ق>ك`, `ث>ت`, `ظ>ذ`, `ن>م`, ...) | PER, `inter1` honesty |
| `harakat` | `swap:a>i` (all six), `drop:a/i/u`; case endings are included as word-final sites | PER, `inter1` honesty |
| `shadda` | `dropped`, `added` (added only after a vowel) | `gem` AUC / F1 |
| `madd` | `shortened:` or `overheld:` × `tabii`, `munfasil`, `muttasil`, `lazim`, `aarid` | `timing` AUC / F1 |
| `ghunna` | `missing` (held ghunna said with none), `shortened` (nasal but not held) | `ghunna` AUC / F1 |
| `tafkheem` | `lightened` (a heavy letter said light), `heavied` (a light `ر`/`ل` said heavy) | `tafkheem` AUC / F1 |
| `qalqalah` | `missing:sughra`, `missing:kubra` | `qalqalah` AUC / F1 |
| `post_pause_onset` | `after_pause` (gap of 250 ms or more), `after_madd` (the word before ends in a madd) | onset PER, `speech_state` AUC |

A post-pause word is short when it has at most two consonants. That covers every PLAN example: `قُلْ`, `إِذْ`, `إِذَا` and `عَن`.

## Cases

A manifest (`tilawa.v3.pronun-bench/1`) holds one split's `cases`. A case is one clip scored for one category:

| Field | Meaning |
|---|---|
| `kind` | `error` means the clip has the mistake. `control` means it is clean for that category. |
| `pairId` | Every error has exactly one control with the same `pairId`, category and split. Controls with no `pairId` add clean minutes. |
| `origin` | `real` is an audited learner mistake. `splice` is a word-level cut of real recitation. `synthetic` is a phone-level edit of donor audio. |
| `source` | A registered source. Each source belongs to one split (see below). |
| `upstream` | The dataset it came from. It is checked against the license firewall. |
| `speaker`, `clipId` | Namespaced identities: `lab:<readId>`, `help:<id>`, `qdat:<id>`, `tlog:<shard:row>`. |
| `audio`, `sha256`, `durationS` | The 16 kHz mono PCM16 WAV in the suite folder. |
| `canonical`, `asSaid` | ref-v3 compact phones. `asSaid` is null when the mistake has no phoneme-level label (`/help` tajweed). |

Pairing keeps the false-flag rate next to recall. A synthetic or spliced error is paired with the same clip unedited. A `/help` error is paired with a clean clip by the same speaker. A qdat-bench error is paired with another learner's clip of the same fragment that is clean for that category.

## Sources and splits

| Split | Source | What it gives |
|---|---|---|
| dev | `lab-practice` | Post-pause excerpts from the 16 practice reciters. Each is a pause, the short word and the next word, with an omission error that cuts the short word. They also donate audio for synthetic edits. |
| dev | `help-dev` | `/help/v1` train-split planted mistakes from speakers off every frozen holdout: `missing_shadda`, `madd_natural`, light emphatics and `short_vowel`. |
| eval | `lab-exam` | The same as `lab-practice`, from the 16 exam reciters. |
| eval | `help-eval` | `/help/v1` eval-split planted mistakes. |
| eval | `qdat-bench` | Makharij and harakat mistakes, found by aligning each learner's as-said transcript against the nearest legal reading (canonical or waqf). |
| eval | `gold-per-v1` | The 191 verified-exact tlog clips, as unpaired clean makharij and harakat controls. |

Each split also gets `synthetic-plan.json`. It lists ref-v3 sites for phone-level edits in the seven pronunciation categories. Sampling takes a stable hash order with about 60 errors per category, spread evenly over subtypes, each with its same-clip control. The sites come from ayahs the split's lab reciters recite.

The audio for those edits is rendered later by the E3+++ tooling (Phase 0 item 3), which needs phone alignments. Until then, `ghunna` and `qalqalah` have no materialized cases, so their eval gates fail closed.

`gold-dev` is not a separate source. Its clips are the clean `/help/v1` train clips, which `help-dev` already draws on.

## Leakage and license firewall

`validate()` enforces each rule. The build refuses to write a manifest that breaks one.

1. **License.** No `upstream` or `source` may match a forbidden pattern in [`tools/bench_v2_blocklist.json`](../../tools/bench_v2_blocklist.json): Quran-Lab/NPL, Muno459, QuranMB.v2, QASR, SADA22 or quranic-universal-ayahs. Every source must be registered.
2. **Split roles.** A source can only feed its own split. For example, a `lab-exam` case in dev is rejected.
3. **Dev never touches a frozen holdout.** No dev speaker or clip may be a bench-v2 frozen identity. Those are the lab exam reciters, `/help/v1` eval speakers and clips, gold-per-v1 help and tlog clips, qdat-bench clips and speakers, and the Juz 1–13 speaker. Lab practice reciters are dev holdouts, so they are allowed.
4. **Eval is covered by the bench-v2 blocklist.** Every eval case must have a speaker or clip already on the blocklist. Any training set filtered by `bench_v2_blocklist.py` then excludes `pronun-bench-v3-eval` without a new list.
5. **Dev and eval are disjoint** on speaker, clip and audio SHA-256.
6. **Training splits.** `--train-ids` takes a JSON file of `{"speakers", "clipIds", "sha256"}` from a training manifest. Any overlap with either split fails.
7. **Pairs and records.** Each pair has one error and one control of the same category and split. Every error is paired, and ids are unique. An identity error must have `asSaid` different from `canonical`. Every case has audio, a SHA-256 and a duration. A plan (`--plan`) skips the audio and identity checks.

The eval build refuses to overwrite an existing `pronun-bench-v3-eval/manifest.json`.

## Metrics

Engine events (`mode: events`) give each case a list of flagged categories. Only a flag in the case's own category counts.

- **Recall** is flagged errors divided by errors.
- **Precision** is flagged errors divided by flagged errors plus flagged controls. Scoring is per clip, so a flag anywhere in an error clip counts as a hit. False flags are measured on controls.
- **F1** is 2TP / (2TP + FP + FN).
- **Specificity** is unflagged controls divided by controls.
- **FW / 5 min** is flagged controls per 5 minutes of control audio. A clip that is a control in two categories counts once in each.
- For `post_pause_onset`, an engine `omitted_word` on the target word is reported as that category's flag. Its control flag rate is the false omission rate.

Raw model outputs (`mode: raw`) give each case `phones`, `inter1` and `heads`. `heads` maps a head name to P(mistake at the site), as computed by the harness.

- **PER** is the edit distance to `asSaid` over its phones, with word boundaries dropped.
- **`inter1` honesty** is the share of identity errors whose `inter1` decode is closer to `asSaid` than to `canonical`. A tie is not honest. The `overall` row pools makharij and harakat.
- **Head AUC** is the Mann-Whitney U statistic, with ties counted as half. Head F1 uses a 0.5 threshold.

## Gates

Gates come from PLAN-v3 §7 and §6. A missing metric fails its gate.

| Set (mode) | Gate |
|---|---|
| `release` (events, Phase 5 on eval) | `makharij` and `harakat`: precision ≥ 0.90, recall ≥ 0.85, FW ≤ 0.15 / 5 min |
| | `shadda`, `madd`, `ghunna`, `tafkheem` and `qalqalah`: precision ≥ 0.88, recall ≥ 0.80 |
| `checkpoint1` (raw, dev) | `inter1` honesty ≥ 0.97; AUC > 0.90 for `shadda` (`gem`), `tafkheem`, `ghunna` and `qalqalah` |

`post_pause_onset` is reported but not gated, because PLAN-v3 sets no number for it yet.

## Usage

```bash
python3 modal/v3_pronun_bench_prep.py --dry-run [--out plan.json]   # local: synthetic plan + firewall, no volumes
modal run modal/v3_pronun_bench_prep.py [--splits dev,eval] [--verify-only]
python3 tools/v3_pronun_bench.py validate --manifest dev.json --manifest eval.json [--train-ids train.json] [--plan]
python3 tools/v3_pronun_bench.py score --manifest dev.json --predictions preds.json [--out report.json]
uv run --python 3.12 --with pytest pytest tools/test_v3_pronun_bench.py
```

`score` exits 0 when its gate set passes and 2 when it does not. Predictions use `tilawa.v3.pronun-predictions/1`: `{"mode": "events", "items": {id: {"flags": [...]}}}` or `{"mode": "raw", "items": {id: {"phones", "inter1", "heads"}}}`.
