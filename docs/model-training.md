# Model training playbook

The running record for training Tilawa's models. Follow the steps in order, and read the lessons before writing a plan. Every run ends by updating this file, so the next one starts from here. Lessons cover V1 to V7.

This repo is public. Keep to aggregate numbers here: no clip ids, learner details, competitor material, spending or internal plans. If you have the private plans folder named in [AGENTS.md](../AGENTS.md), read its training files too. Release numbers live in the [model card](model-card.md), lab results in [benchmarks](benchmarks/).

"Staged" means mistakes planted in real recitation, with phone sound simulated. It is not evidence about real learners. PER is the phoneme error rate.

## Steps

1. **Find where the errors come from.** Replay the shipped model and trace misses and false warnings through the listener, tracker, checker and verifier. Check for missing anchors and timing offsets first. Feed in the sounds actually recited, mistakes included, with verification on and off. *Done when you can name the remaining failures and say what the replay holds fixed.* Artificial timing and confidence make this a diagnostic, so measure a real listener swap separately.
2. **Fix what needs no training.** Try engine, anchor, timing and calibration fixes on the existing checkpoint. *Done when each suspected cause has a matched replay or a written reason to skip it.*
3. **Write the target and the plan.** Set a floor for catches and a ceiling for false warnings, per mistake type, against the shipped model. Fix the scoring rules now: start hints, warning deadline, pronunciation mode, live or end review. Set the budget, and the size and offline limits. Never ask people to recite the Quran wrongly on purpose. Get a review from a different model. *Done when the targets, scoring rules, budget and the review's objections are written down.*
4. **Design for the phone.** Read [Runtime optimizations](runtime-optimizations.md) before fixing the architecture. Prefer a hand-built runtime version when the gain is significant, and accept rebuilding it if a better architecture needs that. *Done when the plan states the size and speed budget, and which operators the runtime must handle.*
5. **Clear the data.** Check recording rights, licence files and training consent at the pinned source version, and set aside anything with conflicting terms. Resolve speaker aliases and remove duplicate audio before splitting. Audit inherited labels, alignments and every earlier checkpoint (see [Data](#data)). *Done when the final manifest and every inherited checkpoint pass the pinned holdout checks inside the worker, a missing holdout list or a known blocked alias in `speaker_id` stops the job, and separate speaker and audio checks back every claim of unseen data.* A pass from `tools/v6_firewall.py` alone doesn't establish this.
6. **Pilot small.** Change one thing against a matched control.
   - Run the model as a stream. Its output must match training within a stated tolerance, and later audio must not change results already committed.
   - Compare untouched speech with a real splice that keeps the same sound and speaker. The model shouldn't be able to tell them apart.
   - Score through the whole engine, with the gate fixed, with the gate refitted for both arms, and with the verifier bypassed.
   - Get the pilot reviewed before scaling.

   *Done when it meets the plan's floors, ceilings and delay limits on practice and development data that includes real learners.* If it fails, stop and go to step 10.
7. **Scale, then calibrate** on practice speakers only, split by resolved speaker. Fix the number of training steps, because repeating phone clips lengthens an epoch. Log the hours and shares actually delivered. *Done when every mistake type can fire and the model and gate are frozen, with hashes recorded.*
8. **Export and optimize.** Work through the checklist in [Runtime optimizations](runtime-optimizations.md). Compare the export with the same model in PyTorch, then run the int8 version through the whole engine and inspect every warning that changed, including real mistakes that trigger the verifier. Test short and long inputs, pauses and the final word. *Done when it passes the agreed accuracy and speed checks on a real phone and the tested files are frozen.*
9. **Take the sealed exams once**, next to the shipped model on identical recordings. *Done when every suite is reported, including the ones that got worse and any overlap with training.* For an approved release, version the tested files and check the hashes of the live downloads before tagging.
10. **Update this file.** Do this for stopped runs too, with the reason. Add what worked, what failed and the traps, each with its number and test set. Correct or delete anything now wrong. *Done when it is merged to `main`.*

## Lessons

### Where the gains came from

- **The listener is only part of the problem.** With the right sounds and perfect tracking fed in, V5's checker still missed 8 of 118 staged mistakes. In V7, exact sounds with artificial timing and confidence cut staged phone misses from 76 to 27 of 617, not to zero.
- **The verifier trades catches for quiet.** On 532 staged phone mistakes, V6 caught 502 with 72 false warnings before verification, and 444 with 7 after it. Look here for lost catches before retraining the listener.
- **Check for missing anchors.** Stricter V6 checks took `help-eval` catches from 45 to 22 of 70. Recovering anchors before the tracker locked on and at the end of the clip brought that to 41 with no retraining or refit. False warnings rose from 4 to 6.
- **Use the assigned passage when it is known.** On 328 short scripted learner recordings, V6 caught 27 of 64 confirmed mistakes in free mode and 50 with the passage supplied. On the 45 recordings with no known training overlap, it went from two to three of six. A start one verse too early cost 12 catches.
- **Most of V6's last staged gain came before its last retrain.** An engine and gate update took staged phone catches from 398 to 439 of 532. The retrain, with more recovered data, more phone audio and a new gate, reached 444. False warnings went 7, 12, 7, and `help-eval` catches 45, 41, 42 of 70. PER on real phone clips got slightly worse.
- **Phone sound and scrambled word order**, added together in V2, cut staged phone PER from 5.58% to 4.00%. PER on a small set of real recordings got worse, from 8.38% to 8.62%. Nobody has separated the two.
- **Train on the chunk size you ship.** A V2 model trained at one fixed chunk size went from 3.92% PER on staged phone audio to 10.28% at a larger one.
- **Give the verifier the surrounding audio.** Trimming the clip around the word held V6's final-vowel catches at 38.6% on simulated phone validation. Keeping the context and marking the target word gave 72.1% after one epoch and 89.3% after six. These are run reports whose splice check was later found invalid, so repeat the comparison with real edits.
- **A second look at the end of a passage.** V7's end review cut misses from 108 to 47 of 331 on a staged long phone test, and unmatched warnings from 34 to 18. On 84 real recordings it matched the same 10 of 27 confirmed mistakes as V6. Score end review separately from live catches.

### What failed

- **Learning the expected text instead of the sound.** Two V3 teachers preferred the sound actually spoken in only 3 and 5 of 109 staged cases. Of 240 one-sound changes V7's raw teacher heard correctly in synthetic words, Quran guidance alone kept 12. A learned version cut that teacher's staged phone edits from 2,820 to 662 but got only 167 such changes right. A cautious one got all 240, with 2,552 edits. Check that wrong sounds survive, and keep the raw evidence separate from any corrected transcript.
- **Teacher distillation is not a default.** In V2 it slightly improved staged phone PER (4.39% to 4.31%) and worsened real recordings (8.07% to 8.79%). In V6's pilot it lowered PER but caught 539 of 617 staged phone mistakes, against 544 without it. That pilot also changed the augmentation. Test it against a no-teacher control.
- **Spliced or time-stretched audio.** The unshipped V4 learned to hear the edits: it told a same-sound splice from the original with an AUC of 0.96, where 0.50 is chance. A test that rejoins unchanged features scores 0.50 by default and proves nothing. Use real edits with matched originals.
- **PER can move the opposite way from catches.** A V7 retrain on speech as actually uttered cut phone edits from 4,870 to 4,732, while staged catches went from 541 to 540 of 617. In a V6 pilot, changing the speed and trimming edges worsened phone PER from 8.86% to 10.25%, while staged catches rose from 371 to 478 of 617.
- **Tuning for silence.** One V6 gate cut false warnings on a long clean recitation from 45 to 30, and `help-eval` catches from 45 to 36 of 70. Hold both sides at every step.
- **Staged wins that don't reach real learners.** A broader V7 check caught 51 of 61 staged extra words, against 30 before. On 84 real development recordings it caught one of nine confirmed extra words, against two before, and added four unreviewed warnings. Eight of those nine are in recordings that overlap the listener's training data, so judge added words on new readers. Count lost catches and new warnings separately: a flat total can hide both.
- **Smaller isn't free.** V6's 4.5 MB verifier caught 454 of 532 staged phone mistakes with 12 false warnings, against 444 with 7 for the 13.7 MB one. It flagged 106 words on 134 clean pronunciation clips, against 59.
- **Learning rate too high.** The 65M Zipformer2 diverged at 1.5e-3 from scratch and trained at 6e-4. Starting from pretrained weights, it diverged at 0.045 and trained at 0.015. The optimizers and settings differ, so don't compare the two pairs.

### Data

- **Speakers hide under several names.** One held-out reciter matched 6,824 training rows across three sources. In V7, 101 speaker groups turned out to be 46. Match Arabic and Latin spellings, short names and bitrate suffixes. Keep every copy, edit and retry of a recording in one split. Treat an unknown speaker as unproven, not as new.
- **Hash audio one way.** V6's training and holdout tools scaled audio differently (32767 and 32768), so identical clips got different hashes and the overlap check could miss them.
- **Check the licence file and the recording rights**, not only the dataset's label. Permission to send a report isn't permission to train on it.
- **Filters drop data silently.** V3 lost all 93.5 hours of one Arabic source to one flag. V6's last manifest went from 2,707 to 1,891 hours after filtering. Compare hours before and after every filter, and set the phone share afterwards.
- **Some errors belong to the reference.** On 3,000 held-out crowd clips, clip edges and sound-length conventions explained 6.4 of 8.5 points of a V1 teacher's PER. In V7, up to 165 of 410 edits on 26 phone clips may be an opening phrase missing from the reference (unverified). Report these separately, and don't relabel quietly.

### Training and scoring code

- **Prove the augmentation runs.** A mistyped module name made V2's teacher fall back to simpler phone sound. In V6 a frozen epoch counter repeated the same random choices. Check that the changed audio reaches the loss and that choices differ between epochs.
- **Recheck timing and look-ahead after every change.** An early V6 model saw future audio in training, so its validation score collapsed when streamed. V6 also subtracted 60 ms twice in one scorer, and cropped the verifier's audio 140 ms late.
- **A matching PER can hide different output.** On 20 clips, V6's PyTorch, FP32 and int8 streams all scored 1.672% PER, yet int8 disagreed with PyTorch on 0.167% of sounds. Compare the outputs and the warnings.
- **Change the model's version and hash together.** Two V6 models had the same file size, so a size check can't tell a stale cached copy from the new one.
- **Test that each mistake type can fire.** One V6 gate had a short-vowel threshold higher than the highest score it could reach, and caught 0 of 150. In another scorer, a mismatched key reported 0 of 51 for a class that worked. Keep one known hit and one known non-hit per type.
- **Compare like with like.** Pin the engine, reference files, scorer, chunking, padding, start hints and thresholds. Confirm that each changed model really decoded the same audio. Repeat the baseline and explain any drift.
- **Refit both sides or neither.** With V6's gate fixed, V6 and V7 caught 542 and 543 of 617 staged phone mistakes. After refitting it was 507 and 548, mostly because V6 lost added words.
- **Score warnings when they are shown**, including ones later cleared. Dating them back to the first suspicion gave V6 76 misses and 1 unmatched warning on staged practice. Scored when shown, it had 93 and 18, and 17 of those 18 were late catches.
- **Save each finished batch.** On Modal, a collection job can stop while its workers continue, and detached runs have stopped too. Start the collector independently, save job ids, resume only what's missing and check the final counts add up. Resuming training restarts the data order, so use a fresh run id for each experiment.

### Which tests to trust

| Test | Use it for | Limits |
|---|---|---|
| Staged practice (`lab-practice`, 617 mistakes) | Comparing versions under the same conditions | No labelled self-corrections. Phone and studio are the same readings |
| Staged exam (`lab-exam`, 532 scored in V6) | Checking held-out staged speakers | Same limits as practice |
| Paired clean, repeated, corrected and uncorrected clips | Finding which behaviour broke | Often synthetic, with few voices |
| Long clean recitation | False warnings per hour | Says nothing about catches. A silent model passes |
| Learner development data (`help-train`, `field-dev-v2`) | Finding failures and comparing changes | Overlaps training, and labels are incomplete. Review unmatched warnings |
| Learner exams (`help-eval`, `field-eval-v2`) | Comparing frozen candidates with the shipped model | Keep out of tuning. Report earlier exposure and overlap. Claims about unseen learners need new readers |
| Phoneme error rate | Diagnosing the listener | Not for picking a model |
| `qdat-bench` | Tracking and false warnings on real learners | Calls the verifier once in 159 clips, so it can't test it |

Several sealed sets have been opened many times during development. Before claiming a large gain, use recordings nobody has tuned on.

## Testing corrections

Have two reviewers independently label complete, consented recitations without seeing the model's output. Record what was said on each attempt and whether the mistake remained. Include uninterrupted speech, pauses, deliberate repeats, the same mistake twice and returns several words later. Keep prompted and spontaneous cases apart.

A useful paired test means catching the uncorrected mistake and leaving its corrected twin alone. In V7, end review got both right on 82 of 108 staged phone pairs, against 36 for V6. The pairs came from two voices. In 15 of them the audio was identical through the six-second deadline, so no live warning could have told them apart.
