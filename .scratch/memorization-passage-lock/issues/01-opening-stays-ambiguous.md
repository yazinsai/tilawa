# 01 Memorization mode keeps a declared passage's opening `ambiguous`

Status: done (@tilawa/core 2.0.2)
Type: task
Blocked by: none

Found by the Tilawa reference app (Expo, `@tilawa/core@1.0.0-rc.1`), finding 1 in its `docs/sdk-findings.md`.

In a memorization session the reader declares the passage, so the expected opening words are known. The tracker still treats the opening as a repeated span and reports `ambiguous` with `expected: null` until the words become unique. The opening words then never highlight, and in hide mode they stay hidden while the reader recites them.

## Repro

`startMemorization({ surah: 1, fromAyah: 1, toAyah: 7 })`, then a clean Al-Fātiḥah (Alafasy, everyayah.com). Position log on the iOS simulator:

```
[pos] memorization t=1040ms ambiguous 1:1:2 expected=-
[pos] memorization t=1880ms ambiguous 1:1:3 expected=-
[pos] memorization t=2880ms ambiguous 1:1:4 expected=-
[pos] memorization t=6920ms ambiguous 1:2:1 expected=-
[pos] memorization t=8000ms ambiguous 1:2:3 expected=-
[pos] memorization t=9000ms locked 1:2:4 expected=1:2:4
```

The first lock comes at 1:2:4, nine seconds in, and the basmala (1:1) never locks. Its words also occur at 27:30, 6:45, 10:10 and elsewhere. In the same run, after rolling into a 2:1–286 session on the tail of the Fātiḥah audio, candidates left the passage altogether (`ambiguous 20:39:13`, `ambiguous 26:77:3`).

## App workaround

In a memorization session, the app counts an `ambiguous` position as the position when its best candidate lies inside the declared passage, and still ignores candidates outside it (`actionOf` in the app's `src/recite/events.ts`):

```ts
const inPassage = !!passage && g >= passage[0] && g <= passage[1];
if (e.state !== "locked" && !(e.state === "ambiguous" && inPassage)) return null;
```

## Proposed fix

In memorization mode, prefer the declared passage when choosing between repeated spans, so the opening locks and `expected` is set from the first word. This changes tracker behaviour, so it is a lab experiment (`tools/lab.py new … --component tracker`) in `packages/core`, and it reaches `@tilawa/core` only at the next promotion. Watch for declared-mode false locks when the reader starts outside the passage.

## Resolution

Fixed in the tracker (branch `exp/tracker-declared-passage-ties`, merged by hand: lab-neutral since lab sessions declare no passage) and released in `@tilawa/core` 2.0.2. The session passes the passage to the tracker; an outside candidate within the commit margin of the best in-passage one is dropped, and a passage from 1:1 keeps the basmala. Declared al-Fatiha (Alafasy, Husary, Abdul Basit; v2 full and lite) first locks at 1:1:3, about 2 s in (was 1:3, 12-13 s), with no candidates outside the passage. A second report (an SDK user, 2 Dec) asked for the same.
