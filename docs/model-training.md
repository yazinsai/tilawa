# Model training playbook

The running record for training Tilawa's models. Follow the steps in order, and read the lessons before writing a plan. Every run ends by updating this file, so the next one starts from here. Lessons cover V2 to V7.

This repo is public. Keep to aggregate numbers here: no clip ids, learner details, competitor material or internal plans. Release numbers live in the [model card](model-card.md), lab results in [benchmarks](benchmarks/).

## Steps

1. **Find where the errors come from.** Replay the shipped model and trace misses and false warnings through the listener, tracker, checker and verifier. Feed in the sounds actually recited, mistakes included, with verification on and off. *Done when you can name the remaining failures and say what the replay holds fixed.* Artificial timing and confidence make this a diagnostic, so measure a real listener swap separately.
2. **Fix what needs no training.** Try the engine and calibration fixes on the existing checkpoint first. *Done when each cheap fix has a measured result.*
3. **Write the target and the plan.** Define success as both misses and false warnings, per mistake type, against the shipped model. Set a budget. Start from the next bets in `../tilawa-private/next-training-bets.md` on the Mac mini. Get a review from a different model. *Done when the target, the budget and the review's objections are written down.*
4. **Design for the phone.** Read [Runtime optimizations](runtime-optimizations.md) before fixing the architecture. Prefer a hand-built runtime version when the gain is significant, and accept rebuilding it if a better architecture needs that. *Done when the plan states the size and speed budget, and which operators the runtime must handle.*
5. **Clear the data.** Check recording rights, licence and training consent at the pinned source version, and set aside anything with conflicting terms. Audit the starting checkpoint and the final manifest against the real holdout lists (see [Data](#data)). *Done when the checks pass, a known blocked alias in `speaker_id` fails them, and separate speaker and audio checks back every claim of unseen data.* A pass from `tools/v6_firewall.py` alone doesn't establish this.
6. **Pilot small.** Change one thing against a matched control. Score it through the whole engine, not only on phoneme errors. Get the pilot reviewed before scaling. *Done when the pilot meets the plan's bars on practice and development data that includes real learners.*
7. **Scale, then calibrate** on practice speakers only. *Done when the model and its confirmation gate are frozen, with hashes recorded.*
8. **Export and optimize.** Work through the checklist in [Runtime optimizations](runtime-optimizations.md). Compare the export with the same model in PyTorch, then run the int8 version through the whole engine and check every decision that changed, including real mistakes that trigger the verifier. *Done when it passes the agreed accuracy and speed checks on a real phone and the tested files are frozen.*
9. **Take the sealed exams once**, next to the shipped model. *Done when every suite is reported, including the ones that got worse.*
10. **Update this file.** Add what worked, what failed and the traps, each with its number and test set. Correct or delete anything now wrong. *Done when it is merged to `main`.*

## Lessons

"Staged" means mistakes planted in real recitation, with phone sound simulated. It is not evidence about real learners.

### Where the gains came from

- **The listener is only part of the problem.** With the correct sounds fed in, the V3-era checker still missed 8 of 118 staged mistakes. In a V7 diagnostic with exact sounds but artificial timing and confidence, phone misses went from 76 to 27 of 617, not to zero.
- **Fixes without training can beat a retrain.** V6 threw away mistakes made before the tracker locked on. Fixing that took `help-eval` catches from 22 to 41 of 70 with no training.
- **Use the assigned passage when it is known.** On 328 short scripted learner recordings, the same V6 listener and checker caught 27 of 64 confirmed mistakes in free mode and 50 with the passage supplied. Only 45 recordings had no known overlap with training. On those, catches went from two to three of six.
- **Phone sound and scrambled word order in training** gave V2 its largest single gain: phoneme errors on long phone audio fell from 5.58% to 4.00%.
- **More varied data.** V2 went from 535 to 2,601 hours. Quran phone audio shrinks to a small share as studio hours grow, so set its share after filtering. V6 Lite used 55%.
- **A second look at the end of a passage.** V7's wider phrase search with end review cut misses from 108 to 47 of 331 on a staged long phone test, and unmatched warnings from 34 to 18. These arrive at the end, so don't count them as live catches.
- **A larger listener helped modestly offline**: staged phone misses went from 76 to 60 of 617. Its cost on a phone is unmeasured.

### What failed

- **Learning the expected text instead of the sound.** This is the recurring failure. Whole-verse teacher models, too much correct recitation and longer context (V3) all taught the listener to write the right word over a wrong one. In V7, a five-second Quran-guided decoder cut phoneme edits from 4,869 to 877 on staged phone practice. In a separate synthetic test of words changed by one sound, it kept the changed word in only 8 of 321 cases, down from 240. Check that wrong sounds survive, and keep the raw evidence separate from any corrected transcript.
- **Teacher distillation is not a default.** It helped V2. In V6's pilot it lowered phoneme errors but caught fewer staged phone mistakes than training directly (539 against 544 of 617). Test it against a no-teacher control.
- **Spliced or time-stretched audio.** The unshipped V4 learned to hear the edits instead of the mistakes. Use untouched speech where possible, and check that the model can't tell an edited but correct clip from the original.
- **Better phoneme scores without better catches.** A V7 retrain on speech as actually uttered cut phoneme edits from 4,870 to 4,732, while catches went from 541 to 540 of 617.
- **Tuning for silence.** V6 passes that cut false warnings on long clean audio dropped `help-eval` catches from 45 to 22 of 70. Hold both sides at every step.
- **Count new warnings and lost catches separately.** On staged long phone passages, a broader V7 end check caught 51 of 61 extra words, against 30 before. It removed five unmatched warnings and added four on corrected readings. On 84 real development reports it caught one of nine confirmed extra words, against two before, with four new unreviewed warnings. Eight of the nine were on recordings that overlapped training.

### Data

- **Speakers hide under several names.** One held-out reciter matched 6,824 training rows across three sources. Match Arabic and Latin spellings, short names, bitrate suffixes and duplicate audio. Keep every copy, edit and retry of a recording in one split. Treat an unknown speaker as unproven, not as new.
- **Hash audio one way.** V6's training and holdout tools scaled audio differently (32767 and 32768), so identical clips got different hashes and the overlap check could miss them.
- **Check the licence file and the recording rights**, not only the dataset's label. Permission to send a report isn't permission to train on it.
- **Audit what a starting checkpoint was trained on**, all the way back.
- **Filters drop data silently.** V3 lost 93.5 hours to one flag. Compare hours before and after every filter.
- **Unlabelled openings look like errors.** Up to 165 of 410 phoneme edits on 26 phone clips may be an opening phrase missing from the reference. This is unverified: review them, don't relabel them quietly.

### Training and scoring code

- **Prove the augmentation runs.** V2's teacher skipped phone augmentation because of a mistyped module name. In V6 a frozen epoch counter repeated the same random choices.
- **Recheck timing offsets after every export.** V6 subtracted 60 ms twice in one scorer, and later cropped the verifier's audio 140 ms late.
- **Test each mistake type can fire.** One V6 threshold was higher than the highest score the gate could reach, so short-vowel mistakes were never reported.
- **Compare like with like.** Pin the engine, reference files, phoneme inventory and scorer, and check that required models and inputs loaded. Replay the shipped model and the candidate on the same workers, with the same audio, passage hints, chunking, padding and thresholds, unless one of those is what you're testing. Repeat the baseline to see how much it varies, and explain any drift before comparing. Score live warnings when they are shown, including ones later cleared, and score end review separately.
- **On Modal**, detach long jobs, start the collector independently, record its call ID and save each shard as it finishes. Resume only the missing shards and check the final counts add up. In V7 a dropped connection cancelled the collector while its workers were still running.

### Which tests to trust

| Test | Use it for | Limits |
|---|---|---|
| Staged practice (`lab`, 617 mistakes) | Comparing versions under the same conditions | No labelled self-corrections. Phone and studio are the same readings |
| Paired clean, repeated, corrected and uncorrected clips | Finding which behaviour broke | Often synthetic, with few voices |
| Long clean recitation | False warnings per hour | Says nothing about catches. A silent model passes |
| Learner development data (scripted training clips, `field-dev-v2`) | Finding failures and comparing changes | Overlaps training, and labels are incomplete. Review unmatched warnings |
| Learner exams (`help-eval`, `field-eval-v2`) | Comparing frozen candidates with the shipped model | Keep out of tuning. Report earlier exposure and overlap. Claims about unseen learners need new readers |
| Phoneme error rate | Diagnosing the listener | Not for picking a model |
| `qdat-bench` | Tracking and false warnings on real learners | Calls the verifier once in 159 clips, so it can't test it |

Several sealed sets have been opened many times during development. Before claiming a large gain, use recordings nobody has tuned on.

## Testing corrections

Have two reviewers independently label complete, consented recitations without seeing the model's output. Record what was said on each attempt and whether the mistake remained. Include uninterrupted speech, pauses, deliberate repeats, the same mistake twice and returns several words later. Keep prompted and spontaneous cases apart.

A useful paired test means catching the uncorrected mistake and leaving its corrected twin alone. In V7, end review got both right on 82 of 108 staged phone pairs, against 36 for V6. The pairs came from two voices.
