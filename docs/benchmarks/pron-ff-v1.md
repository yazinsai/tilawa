# `pron-ff-v1`: Pronunciation Mode false flags on studio reciters

Pronunciation Mode had no measure of its own. The lab scores memorization only, and `pronun-bench-v3` has no long
stretch of clean recitation. `pron-ff-v1` counts the notes Pronunciation Mode gives professional reciters. Their
recitation reads as written, so every note is a false flag.

- **Studio set:** 93 passages from the 32 held-out lab reciters (`lab-reciters-v1.json`: 16 practice, 16 exam), 3 per
  reciter where the audio allows. Each passage is a run of whole, clean ayahs of 20–150 s, cut from the reciter's
  mp3quran full-surah recording at its aligned ayah boundaries (fixed seed). That is 95 min and 4,678 words. Alafasy
  2:1-5 from everyayah is kept apart as a named clip, since he isn't held out.
- **Recall set:** the madd category of `pronun-bench-v3-dev`, 51 synthetic shortened or overheld madds on practice
  reciters, each paired with the same clip unedited.
- **Run:** both shipped v3 models (`lite`, `full`) decode each clip (the SDK's `pnpm decode`). Then `pnpm pron` replays
  the evidence through the tracker and checker with Pronunciation Mode on, over the declared passage as the reader app
  does. An engine change is re-scored without decoding again.

```bash
modal run modal/pron_ff.py                      # prepare, decode what's missing, score this worktree
LAB_SRC=<worktree> modal run modal/pron_ff.py --stage score [--config '{"maddShort": 1.0}']
python3 tools/pron_ff_report.py .scratch/pron-ff/<sha> [--base .scratch/pron-ff/<base>]
```

## Results

Confirmed notes per 1000 words, lite / full. The baseline is the engine shipped in `@tilawa/core` 2.3.0 (`9519fd27`).
The experiment is `checker-pron-madd-voiced-span`.

| | practice, baseline | practice, experiment | exam, baseline | exam, experiment |
|---|---|---|---|---|
| `madd_natural` | 263.5 / 262.3 | 0.78 / 1.17 | 299.9 / 295.1 | 0 / 0 |
| `missing_shadda` | 4.3 / 3.1 | 7.8 / 5.1 | 3.4 / 3.4 | 6.2 / 7.2 |
| `ghunna` | 4.3 / 5.1 | 4.3 / 5.1 | 2.9 / 3.8 | 2.9 / 3.8 |
| `qalqalah` + `tafkheem` | 0.8 / 1.2 | 0.8 / 1.2 | 1.0 / 2.4 | 1.0 / 2.4 |
| **all** | 272.9 / 271.7 | 13.7 / 12.5 | 307.1 / 304.7 | 10.1 / 13.4 |

The named Alafasy 2:1-5 clip goes from 12 / 10 madd notes to none.

The `missing_shadda` rise isn't new flagging. The baseline dropped about 45% of duration sites unjudged: a commit
that re-cut the window discarded that push's measurements. Those shadda notes now show. Their false flags come from the
`gem` head, not from the span measurement (onset spans for shaddas too changed nothing).

**Recall.** Baseline: lite 7/51 caught with 7/51 controls flagged, full 9/51 with 10/51. Every catch was also flagged on
its unedited control, so the baseline had no measurable skill. Experiment: 0/51 and 0/51. This set can't test madd
detection. Only 22 of the 51 pairs get measured at all, because the clips are 2–7 s, too short to set the reciter's
pace. Where they are measured, the edit moves the measured length by 0–30% (shortened muttasil: 54 vs 74 frames). A real
learner's 2-count muttasil is about half that length. Madd recall needs real or longer learner clips.

## Why the madd notes were wrong

- **The span was cut.** `speech_state` reads a steadily held vowel as silence. Alafasy holds the munfasil in 2:4:3
  for 1.4 s (the audio stays at −18 dB), but P(silence) reaches 0.99 after 80 ms, so the madd measured 4 frames.
- **The units were wrong.** Bands were in harakat, counting one haraka as one short vowel. Across the 32 reciters,
  long madds run 9–14 short vowels and madd tabii 1.3–3, so correct muttasil, munfasil and 'arid madds read as
  overheld. Local SNR wasn't a fix: its noise floor climbs through continuous recitation. One reciter's median SNR is
  10 dB, so an SNR pause rule cut 246 tabii and 61 'arid madds at their first frame.
- **Measured madd lengths, in units of the reciter's median madd tabii** (onset to the next onset, 2,388 tabii sites),
  5th / 50th / 95th percentile: tabii 0.10 / 1.0 / 2.2, 'arid 0.08 / 2.1 / 5.6, munfasil 0.14 / 2.4 / 6.2,
  muttasil 0.17 / 4.7 / 10.3. The low tails are spikes or a pause inside the span. With a madd inside its word only,
  an obligatory madd (muttasil, lazim) under 1.25 madd tabii happens 3–5 times in about 90 sites. No other rule
  separates correct from wrong. For example, a tabii over 3 madd tabii fires 5 times per 1000 words, and under 0.35
  fires 5 times.

The experiment flags only that one case: an obligatory long madd held under 1.25 of the reciter's madd tabii. It is
measured inside a word, from onset to onset. What's left is 3 sites on full (ٱلْمَآءَ 32:27:5, سَوَآءَ 28:22:10,
مَآءًۭ 22:63:8) and 2 on lite (32:27:5, سَآءَ 63:2:9).

## Rule audit (Hafs 'an 'Asim)

- **munfasil** was {4, 5} harakat, so a permitted qasr of 2 counts was flagged. It is now {2, 5} and isn't judged.
- **'arid and leen** {2, 6}: the band was right, but held lengths read as overheld because of the units above.
- **Pausal classes** (`wm` in ref-v3) aren't loaded. A tabii before a reciter's mid-ayah stop becomes 'arid
  (فِيهْ, 2:2:5) but kept the tabii band. Word-final and pausal madds are no longer judged, so this is moot for now.
- **Mislabel:** ref-v3 marked 4 vocative يَـٰٓ madds as muttasil (2:179:5, 12:43:16, 27:18:9, 37:104:3). The other 185
  are munfasil, as they should be (a separate particle). Fixed.
- **badal** is labelled tabii (2 counts), which is right for Hafs. The opening letters (الٓمٓ, كٓهيعٓصٓ) are lazim, tabii
  and leen as expected.
- **ghunna** (not changed): 14 of 29 notes on full are mushaddad نّ/مّ (إِنَّ، ٱلنَّار، جَهَنَّم) heard as no ghunna, which
  is the head missing a held ghunna. 7 are ayah-initial مَّ/نَّ labelled `nasal` and heard `held`. The label assumes a
  fresh start, but joining from the previous ayah makes the held ghunna correct.
- **qalqalah** (not changed): ayah-final kubra assumes a stop. A reciter who joins the next ayah is flagged (2 notes).
