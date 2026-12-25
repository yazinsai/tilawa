# Listener only: 1.0 full vs v6 Lite

Raw greedy phonemes of two published listeners on the same recordings, with no tracker, checker or verifier. Run on 25 December 2026.

- **v1**: `spliced-clean` 1-int8, the full 1.0 streaming model (67.8 MB).
- **v6**: `tilawa-v6-lite-int8` 2 through `createV6StreamListener` with its defaults (25.7 MB).

**In quiet audio and under steady noise the two listeners are level. With other reciters behind the voice, v6 makes about three times as many errors**, nearly all of them added phonemes.

| Audio | Takes | Phonemes | v1 PER | v6 PER | v6 - v1, 95% | v1 added | v6 added | v1 words exact | v6 words exact |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Passages | 114 | 20,602 | 1.34% | 1.78% | -0.05 to +0.96 | 52 | 167 | 94.3% | 96.0% |
| Look-alike ayahs | 175 | 18,600 | 1.13% | 1.17% | -0.22 to +0.33 | 25 | 143 | 95.2% | 98.5% |
| Pink noise, 10 dB | 57 | 10,638 | 2.58% | 2.12% | -1.11 to +0.17 | 60 | 68 | 89.8% | 92.8% |
| Eight reciters behind, 10 dB | 57 | 10,638 | 6.55% | 18.89% | +10.22 to +14.92 | 415 | 1,719 | 87.1% | 88.7% |

- **v6 gets slightly more words exactly right in every row.** What it loses, it loses to phonemes added between the right ones. A word counts as exact when none of its phonemes is missed or substituted, so added phonemes only show in PER.
- **v6 places a phoneme 80 ms later than v1** (median, in every row). Timings tuned on 1.0 need that shift.
- **`resetOnPauseMs: 400` hurts.** PER becomes 6.56% on passages, 7.53% on look-alikes, 7.47% in pink noise and 25.13% with reciters behind, mostly from added phonemes. Add `--listeners v1,v6,v6-reset` to see it.

## Reproduce

Needs `ffmpeg`. The models, the 1.0 reference and 923 ayah recordings are downloaded from tilawa.dev and everyayah.com. It takes about 25 minutes on four cores.

```sh
pnpm install && pnpm --filter @tilawa/sdk build
pnpm --filter @tilawa/sdk listener-compare --out "$PWD/.scratch/listener-compare"
uv run tools/listener_compare/score.py .scratch/listener-compare
```

`tools/listener_compare/set.json` lists every take: two or three ayahs by one reciter, 0.6 s apart. The look-alikes are ayahs that differ from another ayah by a few words. The noisy rows reuse 57 of the passages.

## Scoring

- **One spelling for both models.** References and outputs are folded to what both alphabets share, and the two references then agree on 6,229 of 6,236 ayahs. Shadda, madd length, ghunnah and qalqala are not scored.
- **Repeats.** Reciters go back and repeat phrases, so the reference follows the word path that best explains both clean decodes together. Neither model picks its own reference, but words that both misheard the same way could be forgiven.
- **Interval.** 1,000 bootstrap resamples over takes.

## Limits

- All voices are professional reciters from EveryAyah, which v6's training sources include (see the [model card](../model-card.md)). Results on learners and on phone audio may differ.
- The voices behind are a mix of eight other recitations at equal loudness, repeated every two minutes. One noise level was tested.
