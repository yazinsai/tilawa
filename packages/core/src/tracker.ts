import { createReturnSearch } from "./return-search.js";
import type { ReturnSearch } from "./return-search.js";
import type { AlignmentOp } from "./align.js";
import { PosteriorFrames } from "./ctc.js";
import { CONSONANTS, MID_WORD_START, UNIT, alignSubstring, collapseHeld, fitBounds, growingFit, insertionCost, isHeld } from "./fuzzy.js";
import { EVENT_SCHEMA_VERSION } from "./events.js";
import type { EngineEvent, PositionCandidate, PositionEvent, TraceCandidate, TrackerState, TrackerTrace, WordRef, WordSupport } from "./events.js";
import { EvidenceError } from "./evidence.js";
import { minGapFrames } from "./gap-decode.js";
import type { DecodedPhoneme, PhonemeEvidence } from "./evidence.js";
import { createLocalSearch } from "./local.js";
import type { LocalPosition, LocalSearch } from "./local.js";
import { fatihaMeta, gramLookup, normalizePhonemesForReference, wordStartFn } from "./reference.js";
import type { AyahRef, PhraseAsset, ReferenceIndex } from "./reference.js";
import { letterSkeleton } from "./parallel-phrases.js";
import { continuationDecision, longestSpanAt, spanId, slotSpans } from "./slot-spans.js";
import type { SlotSpan } from "./slot-spans.js";
import { Hypotheses } from "./hypotheses.js";
import type { HypothesisOptions } from "./hypotheses.js";

export interface TrackerOptions {
  mode?: "free" | "memorization";
  /** Grams occurring more often than this carry too little location information to vote. */
  maxGramOccurrences?: number;
  maxCandidates?: number;
  /** Fit: a candidate fits only with PER at most this. Default 0.35. */
  maxPer?: number;
  /** Fit: and weighted cost per observed phoneme at most this. Default {@link MISFIT_MAX_COST}. */
  maxCost?: number;
  /** Evidence: `locked` needs at least this many observed phonemes. Default 10. */
  minPhonemes?: number;
  /** Evidence: and a span of at least this many words. Default 2. */
  minWords?: number;
  /**
   * Separation: `locked` needs the best distinct candidate to trail by `max(minSeparation, separationScale / n)`
   * plain edits for `n` observed phonemes, so short clips need a wider margin. Defaults {@link COMMIT_MIN_SEPARATION}
   * and {@link COMMIT_SEPARATION_SCALE}.
   */
  minSeparation?: number;
  separationScale?: number;
  /** `locked` also needs the top candidate's confidence at least this; a unique but poor fit stays `acquiring`. Default 0.08. */
  minLockConfidence?: number;
  /** Bonus for the intended or filename ayah (full) and its neighbours (half). Bounded so it can't override fit or separation. */
  prior?: { surah: number; ayah: number; weight: number };
  /**
   * Full prior bonus, uniformly, for any ayah inside one of the inclusive ranges (a surah or a page); `ayah: Infinity` ends at the surah's last ayah. Capped at two plain
   * edits before the first lock, and like `prior` after it. It can settle a tie between identical ayahs; the other copies are then
   * followed alongside, and take over when the reader goes on as one of them does.
   */
  priorRange?: { ranges: { from: AyahRef; to: AyahRef }[]; weight: number };
  /**
   * Memorization: the declared passage's first and last words. In global search it wins any tie it is part of: a
   * candidate outside it that scores within the commit margin of the best candidate inside it is dropped, so a shared
   * opening (al-Fatiha's with 10:10 and 39:75) locks on the passage, and a passage starting at 1:1 keeps the basmala
   * as text. A candidate outside that clearly fits better still wins. With `refinements.declaredStart` (default on in
   * memorization mode) the first lock can also come directly from its opening, and `refinements.passageWindow` bounds
   * local-search jumps to the passage.
   */
  passage?: { from: WordRef; to: WordRef };
  /**
   * Once locked, a distant location must hold a global lock for this many consecutive observed phonemes before the
   * tracker jumps there. Default 8.
   */
  jumpPhonemes?: number;
  /**
   * Non-Quran phrases to recognise and skip in a stream. A basmala outside 1:1 and 27:30 is skipped too, and then
   * favours surah openings. Skipping only acts on earlier pushes, so a single-push clip is unaffected.
   */
  phrases?: PhraseAsset;
  /** Attach shortlist, state transition and alignment path to every position event. */
  trace?: boolean;
  /**
   * Streaming: before the first lock, run global search once per this much audio on a fixed grid of evidence time
   * rather than once per push. How often a stream is searched decides how short a prefix can lock, so with this set
   * the events don't depend on how the caller chunks evidence. Default: once per push (offline locate of a whole clip).
   */
  acquireMs?: number;
  /**
   * Retain the top-K competing hypotheses across ambiguous (mutashabihat) phrases and resolve one early
   * once the continuation picks it (see {@link Hypotheses}). Ambiguous events then list them in `hypotheses`.
   * Default on when `index.capabilities?.competingHypotheses` is true; `false` turns it off.
   */
  hypotheses?: boolean | HypothesisOptions;
  /**
   * The tracker's refinements of rc.1's rules ({@link TrackerRefinements}): declared-start and tracker-lock rules are
   * on unless set `false`.
   */
  refinements?: TrackerRefinements;
}

/**
 * Refinements of the 1.0.0-rc.1 tracker's rules. All on by default (set `false` to turn off):
 * - Declared-start rules (memorization mode): `declaredStart`, `declaredLeadIn`, `declaredMove`, `noLostBeforeLock`,
 *   `passageWindow`, `passageHold`.
 * - Tracker-lock rules: `consonantConfirm`, `rivalHold`, `restartNoEntry`.
 *
 * Off, a field keeps the rule it replaces, so each can be measured alone.
 */
export interface TrackerRefinements {
  /**
   * Memorization: the take's first words, from the declared passage (`passage`). Before the first lock, the phonemes
   * heard from each onset (the take's first phoneme, or the first after a pause; leading phrases set aside) are also
   * aligned against the passage's opening, which may lock once they fit it as a landing must (`CONFIRM_COST` per
   * phoneme) over `DECLARED_MIN` phonemes (its whole first word when that is shorter) and no phrase still being said
   * fits as well. Every ayah's opening in the mushaf is a rival, judged by how well the speech heard so far fits it: a
   * rival is in play while its fit is less than half an edit worse than the declared opening's (`DISTINCT`), and told
   * apart once it is worse by more. While rivals are in play, the declared opening's words show only as far as every
   * rival in play shares them: the same word as written (the orthography's marks set aside: تَبَٰرَكَ is تَبَارَكَ),
   * the same sounds, or the same sounds split into other words that end together (وَإِن مَّا and وَإِمَّا). So of
   * ayahs that open with the same words, the declared one, the one next in order, lights as they are said, and the page
   * moves at the first word they do not share; while a rival whose first word differs, however alike it sounds, is in
   * play, nothing locks, and the opening shows once the speech tells them apart. The lock shows the word the local
   * search would show there, or the word before it when the phoneme that told them apart is the first of the next word,
   * and each later word shows as it is said. With `declaredLeadIn`, every word of the
   * lead-in tail (the ayahs just before the declared one) is a rival too. When a rival fits better by an edit, or the
   * speech no longer fits the declared opening as a landing must, the reciter started that other ayah: the lock is let
   * go and global search finds them, as after any wrong lock, or, for a rival near the passage, the lock moves there
   * (`declaredMove`). Sounds that are no phrase, said before a pause, do not hold the lock back: the opening is tried
   * from the onset after them, and not with them when they do not fit it. Off, a take's first words show once global
   * search finds the reciter, as in rc.1.
   *
   * Risks: once the lock is let go for a rival far from the passage (another surah's ayah that opens alike), global
   * search finds the reciter only from what it heard after the lock, as with `declaredMove` off; an opening that a
   * rival's differs from only in a held length (إِنَّ and إِنَّآ), or that is the start of a longer rival (الٓمٓ and
   * الٓمٓر, طسٓ and طسٓمٓ), shows its first word with the first sound of the next word, so a pause after it delays it
   * by the pause; a declared passage of one word whose pausal form opens longer ayahs (55:1 alone) is not shown by its
   * opening at all, but only once global search finds it, as in rc.1; a reciter who says an ayah that opens with the
   * same words as the declared one is shown the declared words they share while saying them, and the page moves when
   * the words part; a false start of the declared opening lights the words said in it; a declared opening that also
   * opens a phrase (ٱللَّهُ, the takbir's) locks once the speech leaves the phrase; a reciter who starts inside an ayah
   * elsewhere, not at its opening, with words that fit the declared opening, is shown on it until the local search
   * loses them; sounds said straight into the opening, with no pause, still delay the lock as in rc.1.
   */
  declaredStart?: boolean;
  /**
   * Memorization, with `declaredStart`: a reciter who leads in from just before the passage is not shown its first word
   * before saying it. Every word of the lead-in tail (the declared ayah's words before the declared word, and every word
   * of the `LEAD_AYAHS` (2) ayahs before it) is a rival of the declared opening as an ayah's opening is, fitted from its
   * first phoneme: while one whose first word differs is in play nothing locks, and once one fits the speech better by
   * an edit the lock is let go (or moves to it, `declaredMove`). Off, only ayah openings are rivals: a lead-in from
   * inside the ayah before (its last words, or going on after a breath inside it) whose sounds fit the declared opening
   * as a landing must is shown the declared first word before it is said. A tail word inside its ayah shares no word
   * with the declared opening: the declared ayah is the one next in order only to an ayah that opens alike, while a
   * reciter who leads in says the tail's words first. Risks: a reciter who leads in from further back is shown as with
   * the field off; a declared opening whose first words recur inside the tail shows only once the speech parts from
   * the tail, a word or two later.
   */
  declaredLeadIn?: boolean;
  /**
   * Memorization, with `declaredStart`: when the lock on the declared opening is let go because another ayah's opening
   * (or a word of the lead-in tail, `declaredLeadIn`) fits the speech better by an edit, and that rival lies near the
   * passage (from the lead-in tail to `NEAR_AYAHS` (2) ayahs past the passage's last, in its surah), the reciter
   * started there: the lock moves to it, on all the speech heard since the onset the declared lock was made on, as that
   * lock was made, and the words said there show. A declared opening that no longer fits as a landing must yields to a
   * near rival that does, the same way. While two or more near rivals fit alike (within half an edit), the speech has
   * not told them apart and the mushaf's order does not either (a lead-in from before the passage and a later start
   * open alike): the contest stays open, the declared words showing only as far as every rival in play shares them,
   * until one stands apart; past what a fit reads, the last before the declared ayah, else the first after it. The
   * declared words the page showed that the new run does not cover are named in its `withdrawn`. A move is made on one
   * onset's speech, so the first onset after a pause that follows it (or that ends a contest held open) is judged again
   * against the declared opening and its rivals, as the take's first is: when the declared opening locks there and the
   * run shown does not already cover its first word, the lock goes back to it, and the declared ayah lights from its
   * first word. A rival far from the passage lets go to global search, as with the field off. Off, every let-go goes to
   * global search, which reads only the speech heard after the lock: words said can stay dark, a lost-place prompt can
   * come while the reciter recites correctly, and words of another place can light. Risks: the declared words shown
   * before the move show, then go dark (an app that shows `withdrawn`), as for any lock let go; while near rivals fit
   * alike, the reciter's words past what they share wait for the words to part (or for a pause), and a pause that ends
   * the contest held open leaves the place to the declared run and the tracker's search.
   */
  declaredMove?: boolean;
  /**
   * Memorization: no `lost` before the place is first found. Until the first lock an assessment that fits nowhere is
   * reported `acquiring`; the tracker's own state is unchanged. The take's final event still reports `lost` when the
   * place was never found.
   */
  noLostBeforeLock?: boolean;
  /**
   * One syllable heard on weak evidence is not yet the word. A later word of the run entered on weak evidence (one of
   * the last `CONFIRM` phonemes up to its first not heard as written, or a faint sound after a pause below
   * `BREATH_CONFIDENCE`),
   * whose phonemes heard so far another word's opening that a skip forward lands on (a later word of its ayah, or the
   * next ayah's first word; none past the declared passage's end with `passageWindow`) fits as well as the word itself
   * (`fitsElsewhere`), shows once two of its consonants (all of a word with fewer) were heard as written, a doubled
   * consonant (a shadda: a sun letter, idgham) counting once, or once its last phoneme is reached: the reciter may have
   * left it out and be saying that one. A word entered on phonemes heard as written shows on its first sound, as in
   * rc.1. Never an ayah's first word, which shows as before, and never a word the reference gives no consonant (a nasal
   * alone, ںںں). A held word is never kept dark, nor shown with the next: when the run goes on into the next word
   * before it has shown, it shows then, and the next word waits for its own consonants. A lock shows its last word by
   * the same rule (the word before it while that word is held), so the word shown does not depend on where the pushes
   * fall; a new run's first word keeps its own rule (`CONFIRM`). Risk: a correct word entered on a sound the decoder
   * did not hear as written, whose opening a word nearby shares, shows when its second consonant is heard, a phoneme or
   * a few later than in rc.1, and one whose consonants the decoder mishears shows at its last phoneme, or as the next
   * word begins.
   */
  consonantConfirm?: boolean;
  /**
   * A misheard opening that fits a word further on does not advance the run. While what was heard of a later word of
   * the run is not all as written, and the opening of another word that a skip forward lands on (a later word of its
   * ayah, or the next ayah's first word; none past the declared passage's end with `passageWindow`) fits it as well as
   * the word itself or better (`fitsElsewhere`), the word waits, until `RIVAL_MATCHES` of its phonemes (all of a
   * shorter word's) were heard as written or its last phoneme is reached: the reciter may have left it out and be
   * saying that one. A word whose phonemes are heard as written shows on its first sound, as in rc.1, even where
   * another word opens alike: by the owner's rule for look-alikes the order the reciter reads in decides, and the
   * tracker moves if they were saying the other. Never an ayah's first word, for the same reason. A held word shows as
   * `consonantConfirm` shows one, alone, as the run goes on past it, and a lock judges its last word the same way, from
   * what it heard of it. Risks: a correct word whose first sound the decoder misheard as a word nearby opens shows a
   * few phonemes later than in rc.1; a word left out whose next word opens with its sound still shows on that sound,
   * as in rc.1.
   */
  rivalHold?: boolean;
  /**
   * Memorization: no jump out of the declared passage (`passage`). While the local search's position is inside the
   * passage, none of its jumps lands past the passage's end, so a look-alike after it (a phrase of the next ayahs that
   * fits a sound or two of the passage's) takes no lock while the reciter is still reading the passage, and a global
   * lock past the end is not near it, however close (`NEAR_AYAHS`): one the local search cannot follow, which commits
   * as any jump does. A reciter who reads on past the passage's last word is followed there in order, as without it,
   * and is then not bounded; a return before the passage's start is followed as without it. Risk: a reciter who leaves
   * the passage by a skip forward, not by reading on, is followed there only once global search commits the jump
   * (`jumpPhonemes`), a few phonemes later than without it.
   */
  passageWindow?: boolean;
  /**
   * A restart is not a surah entry. A jump back to the first word of the surah the local search is in costs a plain
   * jump: only entering a surah from outside it (reading on from the one before, or jumping in from another) pays the
   * surah entry, which keeps what ends a surah from sliding into the next one's opening. Without it, a reciter who
   * starts the surah again pays for an entry they never made, and a look-alike before the surah's start (17:111
   * against 18:1) can take the restart. Risk: none known; entering a surah in order costs what it did.
   */
  restartNoEntry?: boolean;
  /**
   * Memorization with a declared passage: a reader who strays is waited for. The session shows the last word they read
   * in order while they are elsewhere or have skipped ahead (`createPassageHold`), and the tracker, which goes on
   * following them, listens for them to come back to it (`createReturnSearch`) instead of searching the whole Quran
   * for where they went next. Once they are back, the expected word moves on with them. Risk: a reader who means to go
   * on from the place they skipped to is not followed there until they read up to it.
   */
  passageHold?: boolean;
}

export interface Tracker {
  push(evidence: PhonemeEvidence): EngineEvent[];
  /** refinements.passageHold: the place the session holds for a reader who left it (`PassageHold.home`); null for none. */
  awaitReturn(home: WordRef | null): void;
  end(): EngineEvent[];
}

/** An aligned phoneme's frames and decoder confidence, by its index in the aligned string (undefined outside it). */
type HeardAt = (at: number) => { start: number; end: number; conf: number } | undefined;

interface Match {
  offset: number;
  length: number;
  /** Weighted cost in `UNIT`s. */
  cost: number;
  per: number;
  votes: number;
  path: AlignmentOp[];
  basmala?: boolean;
  /** The decoded alignment cost, kept when posteriors replace `cost` for ranking. */
  decodedCost?: number;
  /** With `basmala`: observed phonemes before this index are the prefix, which costs `prefixCost`. */
  prefixEnd?: number;
  prefixCost?: number;
}

const MAX_BASMALA_PER = 0.25;
/** The largest prior bonus, in `UNIT`s; below `minSeparation` so a prior alone never separates. */
const MAX_PRIOR_BONUS = UNIT / 2;
/** Largest `priorRange` bonus: two plain edits. Enough to settle look-alikes on the open page, too little to rescue a poor fit. */
const MAX_RANGE_BONUS = 2 * UNIT;
/** A copy elsewhere takes over once the words since the lock fit it this many plain edits better than the place shown. */
const COPY_MARGIN = 3;
/** Nats of CTC likelihood, relative to the decoded sequence, that cost as much as one plain edit. */
const NATS_PER_EDIT = 3;
/** Posteriors are rejected when fewer decoded phonemes than this appear in the top-k over their frames. */
const MIN_LISTED = 0.5;
/**
 * While acquiring, at most this many earlier phonemes are kept when a new chunk arrives. The chunk itself is always
 * searched whole, so a single-push clip is unaffected; streamed acquisitions longer than this depend on chunking.
 */
const MAX_HISTORY = 96;
/** Local recent cost, in plain edits per phoneme, above which global search runs alongside local tracking. */
const WEAK_COST = 0.3;
/** Phonemes before the weakness was noticed that the global search also sees: recent cost lags the deviation. */
const LOOKBACK = 6;
/** Global search while weak or after `lost` looks at only the latest this many phonemes. */
const WINDOW = 48;
/** While weak: hold the anchor once the window (lookback included) holds this many phonemes, nothing fits globally and local cost exceeds `maxCost`. `lost` follows only when that search locks off the anchor. */
const LOST_AFTER = 24;
/** A global lock within this many ayahs of the local bookmark is the local search's to follow, not a jump. */
const NEAR_AYAHS = 2;
/**
 * refinements.declaredLeadIn, refinements.declaredMove: the ayahs before the declared ayah a reciter may lead in from,
 * reading into the passage: as many as `NEAR_AYAHS`, the ayahs past the passage a rival near it may open.
 */
const LEAD_AYAHS = NEAR_AYAHS;
/** Phonemes by which recent cost lags a deviation: half the local search's recent-cost window. */
const WEAK_LAG = 8;
/** A new local run shows once its last this many phonemes cost at most `CONFIRM_COST` plain edits each on average. */
const CONFIRM = 3;
const CONFIRM_COST = 0.34;
/** refinements.passageHold: what a phoneme costs, in plain edits, while the reader is nowhere the tracker knows. */
const STRAY_COST = 0.5;
/**
 * refinements.declaredStart: the declared opening locks once this many phonemes were heard (leading phrases set aside),
 * or its whole first word when that is shorter, and never on fewer than `CONFIRM`, the evidence a new local run shows
 * on. Nine ayahs in ten open on a first word of five phonemes or more (median 8), so the first word shows while it is
 * still being said; the fifth phoneme is heard past the first syllable, so the lock does not rest on the last sound
 * heard (where a sound cut off or held blurs it).
 */
const DECLARED_MIN = 5;
/** refinements.declaredStart: the reference a fit of an opening reads, from the opening on (as `fitAt`). */
const FIT_REACH = 2 * WINDOW;
/**
 * refinements.declaredStart: a rival opening is in play while its fit of the speech is less than this much worse than
 * the declared opening's: half an edit, so an opening a held length away is in play, and one an edit away is told
 * apart.
 */
const DISTINCT = UNIT / 2;
/** refinements.declaredMove: `rivalAhead`'s answer while near rivals fit the speech alike: the contest stays open. */
const HELD = -2;
/**
 * refinements.declaredStart: every ayah's opening (the first phoneme of its first spoken word), sorted by the reference
 * text a fit of it reads, as `fitBounds` walks them: the rivals of a declared opening. Built once per reference.
 */
const openingsByText = new WeakMap<ReferenceIndex, Int32Array>();
function ayahOpenings(index: ReferenceIndex): Int32Array {
  let sorted = openingsByText.get(index);
  if (sorted) return sorted;
  const openings: { offset: number; text: string }[] = [];
  let last: WordRef | null = null;
  for (const w of index.words) {
    if (w.end <= w.start || (last && last.surah === w.surah && last.ayah === w.ayah)) continue;
    last = w;
    openings.push({ offset: w.start, text: index.phonemes.slice(w.start, w.start + FIT_REACH) });
  }
  openings.sort((a, b) => (a.text < b.text ? -1 : a.text > b.text ? 1 : a.offset - b.offset));
  openingsByText.set(index, (sorted = Int32Array.from(openings, (o) => o.offset)));
  return sorted;
}
/**
 * Phonemes of a word heard as written that count it as heard (all of a shorter word's), as the checker counts a visit
 * as reciting a word (`counts` in checker.ts: two of its phonemes consumed, all of a shorter word's).
 */
const ADVANCE_MATCHES = 2;
/**
 * refinements.consonantConfirm: consonants of a later word of the run heard as written before it shows (all of a word
 * with fewer). Two, as `ADVANCE_MATCHES` counts two sounds for a visit to count as reciting a word, but consonants:
 * every consonant carries a vowel, so the first consonant and its vowel are two sounds that many words share.
 */
const CONFIRM_CONSONANTS = ADVANCE_MATCHES;
/**
 * refinements.rivalHold: phonemes of the word heard as written after which the run's order wins over a rival that
 * still fits as well (all of a shorter word's). Four: two syllables, each a consonant and its vowel, the evidence
 * `consonantConfirm` asks of a word (`CONFIRM_CONSONANTS`) counted in sounds heard as written. A rival that still fits
 * as well after them is the same text (a refrain, a phrase said twice), which no wait tells apart, so the order the
 * reciter is reading in decides.
 */
const RIVAL_MATCHES = 2 * CONFIRM_CONSONANTS;
/**
 * refinements.consonantConfirm: below this decoder confidence, the first phoneme heard after a pause may be a breath or
 * a stray sound rather than speech, making the entry into a word weak evidence.
 */
const BREATH_CONFIDENCE = 0.6;
/**
 * After a skipped takbir, al-Fatiha's opening gets this bonus: in prayer each rak'ah restarts with it, and its al-hamd
 * opening is shared with five other passages, so the half-edit `prior` bonus couldn't separate it.
 */
const FATIHA_BONUS = 2 * UNIT;
/** A phrase is heard when it aligns to the latest phonemes at most this weighted cost per phrase phoneme. */
const PHRASE_MAX_COST = 0.3;
/** While locked, a heard phrase is skipped only if local search fit it this badly, per phoneme: else it's Quran text. */
const PHRASE_LOCAL_COST = 0.25;
/** Phonemes kept for phrase detection; longer than any phrase as recited. */
const HEARD = 64;
/**
 * A phrase in progress holds off locking once this many of its phonemes, and this share of it, are heard. Shorter
 * prefixes ("Allahu" of the takbir) are everyday Quran text.
 */
const PHRASE_PREFIX = 12;
/** A restart in progress holds off locking once this many phonemes restate the window's start. */
const RESTART_PREFIX = 6;
/** Repeated blocks this long, at most this weighted cost per phoneme apart, collapse to one copy in a stream. */
const MIN_REPEAT = 8;
const MAX_REPEAT = 40;
const REPEAT_MAX_COST = 0.15;

const ayahCompare = (a: AyahRef, b: AyahRef) => a.surah - b.surah || a.ayah - b.ayah;
/** Mushaf order of two words. */
const refOrder = (a: WordRef, b: WordRef) => ayahCompare(a, b) || a.word - b.word;

/** Local recent cost above this, in plain edits per phoneme, is the misfit that starts a hold. */
export const MISFIT_MAX_COST = 0.35;
/** Commit separation, in plain edits: `max(COMMIT_MIN_SEPARATION, COMMIT_SEPARATION_SCALE / n)`. */
export const COMMIT_MIN_SEPARATION = 1;
export const COMMIT_SEPARATION_SCALE = 30;

/** The lock's commit margin for `n` observed phonemes, in plain edits. */
export function commitMargin(n: number, minSeparation = COMMIT_MIN_SEPARATION, separationScale = COMMIT_SEPARATION_SCALE): number {
  return Math.max(minSeparation, separationScale / Math.max(1, n));
}

export interface IssueDropFit {
  n: number;
  /** Weighted cost per observed phoneme, in plain edits. */
  unedited: number;
  edited: number;
  /** Plain edits by which the edited anchor beats the written one. */
  gain: number;
  /** {@link commitMargin} for this span. */
  margin: number;
  explains: boolean;
}

/**
 * Cost of aligning every heard phoneme to a substring of `reference`, starting at its first phoneme, in `UNIT`s.
 * The same weighted word costs as local tracking (`subCost`, `insertionCost`, `deletionCost`).
 */
export function anchorFitCost(reference: string, heard: string): number | null {
  return anchorFit(reference, heard)?.cost ?? null;
}

function anchorFit(reference: string, heard: string) {
  if (!reference || !heard) return null;
  return alignSubstring(reference, 0, reference.length, heard, (offset) => offset === 0, { strictStart: true });
}

/**
 * Whether applying an issue's edit to the anchor text explains a misfit. `written` is the anchor from the issue
 * through the drop; `edited` is that text with the issue's own edit applied; `heard` is the phonemes between them.
 * The edited fit must beat the unedited fit by the commit margin and fall below the misfit cost. No new threshold.
 */
export function issueDropFit(
  written: string,
  edited: string,
  heard: string,
  maxCost = MISFIT_MAX_COST,
  minSeparation = COMMIT_MIN_SEPARATION,
  separationScale = COMMIT_SEPARATION_SCALE,
): IssueDropFit | null {
  const uneditedCost = anchorFitCost(written, heard);
  const editedCost = anchorFitCost(edited, heard);
  if (uneditedCost === null || editedCost === null) return null;
  const n = heard.length;
  const gain = (uneditedCost - editedCost) / UNIT;
  const margin = commitMargin(n, minSeparation, separationScale);
  const unedited = uneditedCost / UNIT / n;
  const editedPer = editedCost / UNIT / n;
  return { n, unedited, edited: editedPer, gain, margin, explains: gain >= margin && editedPer < maxCost };
}

/**
 * An added word's heard phones deleted, the phones after them kept. `heard` is the issue through the drop;
 * `kept` is `heard` without the inserted span. The margin is the commit margin of the full span, so a short
 * tail is not asked to clear the margin a longer one would. Same word costs as {@link issueDropFit}.
 */
export function insertionDropFit(
  reference: string,
  heard: string,
  kept: string,
  maxCost = MISFIT_MAX_COST,
  minSeparation = COMMIT_MIN_SEPARATION,
  separationScale = COMMIT_SEPARATION_SCALE,
): IssueDropFit | null {
  if (!reference || !heard || !kept) return null;
  const uneditedCost = anchorFitCost(reference, heard);
  const editedCost = anchorFitCost(reference, kept);
  if (uneditedCost === null || editedCost === null) return null;
  const n = heard.length;
  const gain = (uneditedCost - editedCost) / UNIT;
  const margin = commitMargin(n, minSeparation, separationScale);
  const unedited = uneditedCost / UNIT / n;
  const editedPer = editedCost / UNIT / n;
  return { n, unedited, edited: editedPer, gain, margin, explains: gain >= margin && editedPer < maxCost };
}

export interface DestinationWord {
  /** Phonemes of the destination word this span aligned to. */
  destination: string;
  /** Heard phonemes the destination alignment gave that word. */
  heard: string;
}

/**
 * Heard words that fit a relocation's destination better than the anchor continuation with exactly one
 * inserted heard word, by the commit margin. A word the insertion hypothesis also fits, such as the anchor's
 * own next word, counts zero. `total` is the winning hypothesis's cost, in `UNIT`s, so callers can prefer the
 * anchor start the hypothesis actually explains.
 */
export function relocationSupport(
  anchorWords: readonly string[],
  heard: readonly DestinationWord[],
  minSeparation = COMMIT_MIN_SEPARATION,
  separationScale = COMMIT_SEPARATION_SCALE,
): { count: number; total: number } | null {
  const words = heard.filter((h) => h.heard.length > 0 && h.destination.length > 0);
  if (!words.length || !anchorWords.length) return null;
  let best: { count: number; total: number } | null = null;
  for (let ins = 0; ins < words.length; ins++) {
    let ai = 0;
    let total = 0;
    let count = 0;
    let placed = true;
    for (let i = 0; i < words.length; i++) {
      const h = words[i];
      const dest = anchorFitCost(h.destination, h.heard);
      let hyp: number | null = null;
      if (i === ins) {
        let c = 0;
        for (const ch of h.heard) c += insertionCost("", 0, ch);
        hyp = c;
      } else if (ai < anchorWords.length) {
        hyp = anchorFitCost(anchorWords[ai], h.heard);
        ai++;
      }
      if (dest === null || hyp === null) {
        placed = false;
        break;
      }
      // The commit margin widens on a short span. A word the destination reads exactly is already that sure, so it
      // counts once it leads by the margin's floor; a partial or imperfect reading has to clear the wide margin, which
      // is what keeps a shared word heard in part from voting.
      const gain = (hyp - dest) / UNIT;
      const margin = commitMargin(h.heard.length, minSeparation, separationScale);
      if (gain >= margin || (dest === 0 && gain >= minSeparation)) count++;
      total += hyp;
    }
    if (placed && (!best || total < best.total)) best = { count, total };
  }
  return best;
}

/** What the tracker is fed from one chunk of listener evidence, in the product and in every bench alike: phonemes only. */
export function trackerInput(evidence: PhonemeEvidence): PhonemeEvidence {
  return { ...evidence, posteriors: undefined };
}

/** The live session and lab replay first search on the same one-second grid. */
export const TRACKER_ACQUIRE_MS = 250;

/** The opening isti'adha may follow this many stray phonemes (a breath or noise decoded as a sound). */
const ISTIADHA_LEAD = 6;

/**
 * The isti'adha a reciter opens with says nothing about where they are, yet 16:98, 23:97 and 2:67 share its words.
 * `heard` is everything decoded since the session began. Returns where the isti'adha ends in it, so the caller can
 * drop that much and start over; 0 while it may still come; null once it can no longer be the opening.
 */
export function istiadhaEnd(heard: string, index: ReferenceIndex, phrases: PhraseAsset): number | null {
  const phrase = phrases.phrases.find((ph) => ph.name === "istiadha");
  if (!phrase) return null;
  const p = normalizePhonemesForReference(phrase.p, index);
  const reach = p.length + ISTIADHA_LEAD + 4;
  const a = alignSubstring(heard, 0, Math.min(heard.length, reach), p, (o) => o <= ISTIADHA_LEAD);
  // Whole: close enough, with its last two phonemes heard rather than cheap to leave out.
  if (a && a.cost / UNIT / p.length <= PHRASE_MAX_COST
    && a.path.filter((o) => o.op === "match" && o.obsAt >= p.length - 2).length >= 2) return a.end;
  return heard.length < reach ? 0 : null;
}

export function createTracker(index: ReferenceIndex, options: TrackerOptions = {}): Tracker {
  const maxGramOccurrences = options.maxGramOccurrences ?? 5000;
  const maxCandidates = options.maxCandidates ?? 64;
  const maxPer = options.maxPer ?? 0.35;
  const maxCost = options.maxCost ?? MISFIT_MAX_COST;
  const minPhonemes = options.minPhonemes ?? 10;
  const minWords = options.minWords ?? 2;
  const minSeparation = options.minSeparation ?? COMMIT_MIN_SEPARATION;
  const separationScale = options.separationScale ?? COMMIT_SEPARATION_SCALE;
  const minLockConfidence = options.minLockConfidence ?? 0.08;
  const prior = options.prior;
  const priorRange = options.priorRange;
  const jumpPhonemes = options.jumpPhonemes ?? 8;
  const memorization = options.mode === "memorization";
  const wordAt = (r: WordRef) => index.words.findIndex((w) => w.surah === r.surah && w.ayah === r.ayah && w.word === r.word);
  const passage = options.passage && { from: wordAt(options.passage.from), to: wordAt(options.passage.to) };
  const refine = options.refinements ?? {};
  const declaredStart = memorization && refine.declaredStart !== false;
  const declaredLeadIn = declaredStart && refine.declaredLeadIn !== false;
  const declaredMove = declaredStart && refine.declaredMove !== false;
  const noLostBeforeLock = memorization && refine.noLostBeforeLock !== false;
  const consonantConfirm = refine.consonantConfirm !== false;
  const rivalHold = refine.rivalHold !== false;
  const passageWindow = memorization && refine.passageWindow !== false;
  const restartNoEntry = refine.restartNoEntry !== false;
  const passageHold = memorization && !!passage && refine.passageHold !== false;
  /** refinements.passageWindow: the declared passage's first and last words, and its phonemes; null without one. */
  const bounds = passageWindow && passage && passage.from >= 0 && passage.to >= passage.from
    ? { from: passage.from, to: passage.to, phonemes: { from: index.words[passage.from].start, to: index.words[passage.to].end } }
    : null;
  /**
   * refinements.passageWindow: the local search at `offset` is inside the declared passage
   * (`LocalSearchOptions.passage`).
   */
  const boundedAt = (offset: number) => !!bounds && offset >= bounds.phonemes.from && offset <= bounds.phonemes.to;
  const isWordStart = wordStartFn(index);
  const { basmala, ayah1Start: fatihaAyah1, ayah2Start: fatihaAyah2, rabbiWord: fatihaRabbi } = fatihaMeta(index);
  let getGrams: ((gram: string) => readonly number[] | Int32Array | undefined) | null = null;

  let observed = "";
  let observedConf: number[] = [];
  const observedFrames: { start: number; end: number }[] = [];
  const tokenIds = new Map([...index.tokens].map((t, i) => [t, i + 1]));
  const supportsHyps = Boolean(index.capabilities?.competingHypotheses);
  const hyps = options.hypotheses === false || (!options.hypotheses && !supportsHyps)
    ? null
    : new Hypotheses(typeof options.hypotheses === "object" ? options.hypotheses : {});
  /** Only the first acquisition reranks with posteriors; dropped at lock, so later global searches are decoded-only. */
  let posteriors: PosteriorFrames | null = null;
  let decodedOnly = false;
  let withPosteriors = false;
  let frameMs: number | null = null;
  let lastFrame = 0;
  let audioFrame: number | undefined;
  let speechFrame = 0;
  let previousPhoneEnd = -1;
  let last: PositionEvent | null = null;
  /** Set once locked: from then on the tracker follows the reciter locally, phoneme by phoneme. */
  let local: LocalSearch | null = null;
  let lockedOn: Match | null = null;
  /** The event that reported the lock, kept with its trace until a local event replaces it. */
  let lockEvent: PositionEvent | null = null;
  let emittedSinceLock = false;
  /** Local fit has degraded: global search over the latest phonemes runs alongside the local search. */
  let weak = false;
  /** A distant global lock seen while weak, and for how many consecutive phonemes it has held. */
  let pending: { m: Match; held: number } | null = null;
  /** After a misfit: global search over a rolling window, one phoneme at a time, until it locks again. */
  let reacquiring = false;
  /** Places that fit the first lock's words as well as the one `priorRange` chose, each followed since the lock. */
  let copies: { search: LocalSearch; cost: number; at: number }[] = [];
  /** The word of the chosen place that lines up with each copy's `at`: the last one the lock heard. */
  let homeAt = -1;
  /** What the words since the lock cost where the tracker is, in plain edits. */
  let homeCost = 0;
  /** From the last search that locked: the other places its words alone could not rule out. */
  let tied: Match[] = [];
  /**
   * Lock kept while that search runs. A misfit used to emit `lost` before any destination had committed, and the
   * checker then dropped the anchor and the tokens heard in the gap. `lost` is emitted only when a lock commits off
   * this anchor, or the session ends still uncommitted. The held event carries `hold: "start"` once. The checker
   * keeps an open issue only when that issue's edit explains the drop, and downgrades the rest; tokens after the
   * signal still enter the window.
   */
  let holding: PositionEvent | null = null;
  /** Set at the first lock. The onset veto applies only to that lock. */
  let everLocked = false;
  /** Slot-differing span the lock is inside, until its continuation picks a member. */
  let twin: { span: SlotSpan; memberStart: number; endPhone: number; buf: string } | null = null;
  /**
   * A lock onto the other member of a parallel span (or an exact copy of the next ayah). The phones heard until
   * the in-order continuation commits are what a retro rebind is scored on.
   */
  let excursion: { home: number; dest: number; length: number; entry: number; phones: string; trimmed: boolean } | null = null;
  /**
   * Holding and continuation resolution run only on the first lock, and only until that lock's position leaves
   * every slot-differing span. A word outside those spans is unique to its location. Any later `startLocal`
   * (a jump, a reacquisition, the re-anchor after a copy change) closes it.
   */
  let arm = false;
  /** Spans already resolved or given up at the lost timeout. Not watched again. */
  const twinSettled = new Set<string>();
  const allSpans = slotSpans(index);
  /**
   * The end frame of the latest phoneme heard, whether it may be a breath (heard after a pause, below
   * `BREATH_CONFIDENCE`), and the word the local search's run is in (`consonantConfirm`, `declaredStart`).
   */
  let heardEnd = -1;
  let breath = false;
  /** A pause between a phoneme that ends at frame `end` and one that starts at `start`: the checker's labelled gap. */
  const isPause = (end: number, start: number) => frameMs !== null && frameMs > 0 && start - end - 1 >= minGapFrames(frameMs);
  let runWord = -1;
  /** refinements.consonantConfirm: the run's word was entered on weak evidence (`weakEntry` in `localEvent`). */
  let weakEntry = false;
  /**
   * refinements.rivalHold: the word the local search's best path is in, and the phonemes heard since it entered it (from
   * a lock, those its path placed there).
   */
  let wordHeard = { word: -1, heard: "" };
  /** Every phoneme until the first lock, untrimmed, so a first-lock veto can see back to the speech onset. */
  let raw = "";
  let rawConf: number[] = [];
  /** Phones of `raw` consumed by a leading non-Quran phrase the streaming matcher already cut. */
  let onsetCut = 0;
  /** Memorization mode: the expected bookmark held in place after the reciter jumped away from it. */
  let frozen: WordRef | null = null;
  /** refinements.passageHold: the place held for the reader (`awaitReturn`). */
  let home: WordRef | null = null;
  /** refinements.passageHold: listens for the reader to come back to `home`, or to `frozen` before any is held. */
  let returning: { to: WordRef; search: ReturnSearch; heard: DecodedPhoneme[] } | null = null;
  /** The expected bookmark from before local fit last turned weak. */
  let steady: WordRef | null = null;
  /**
   * The expected bookmark after each recent phoneme. Recent cost lags a deviation by several phonemes, during which
   * local skips can already have moved the bookmark; the one from before that lag is what weakness should freeze.
   */
  const expectedHistory: (WordRef | null)[] = [];
  /** The local search's cost for each of the last `CONFIRM` phonemes. */
  const stepCosts: number[] = [];

  const phraseList = options.phrases ? [
    ...options.phrases.phrases.map((phrase) => ({ ...phrase, p: normalizePhonemesForReference(phrase.p, index) })),
    // A declared al-Fatiha from 1:1 starts with the basmala as its own first ayah, not a phrase to skip.
    ...(passage && passage.from === 0 ? [] : [{ name: "basmala", text: "", p: basmala }]),
  ] : [];
  /** The latest phonemes, with the local search's cost for each and its state before each, for phrase detection. */
  let heard = "";
  let heardCost: number[] = [];
  let heardState: unknown[] = [];
  /** While acquiring: observed phonemes up to here end with a phrase, to drop at the next push. */
  let phraseCut = 0;
  /** A basmala was skipped in an earlier push (`surahStart`) or this one (`basmalaHeard`): favour surah openings. */
  let surahStart = false;
  let basmalaHeard = false;
  /** A takbir was skipped: in prayer al-Fatiha comes next (`fatihaNext`), promoted from `takbirHeard` like the basmala. */
  let fatihaNext = false;
  /** Re-acquiring after a basmala ended a locked passage: where it ended, and phonemes since. */
  let afterBasmala: { from: WordRef; held: number } | null = null;
  let takbirHeard = false;
  /** A phrase was just skipped while locked: a boundary, so the next distant lock needn't wait for persistence. */
  let afterPhrase = false;
  let pushes = 0;
  const validate = (e: PhonemeEvidence) => {
    if (e.inventory !== index.inventoryId) {
      throw new EvidenceError(`Evidence inventory "${e.inventory}" does not match index inventory "${index.inventoryId}"`);
    }
    if (frameMs !== null && e.frameMs !== frameMs) {
      throw new EvidenceError(`Frame stride changed from ${frameMs} ms to ${e.frameMs} ms within a session`);
    }
    for (const ph of e.phonemes) {
      if (!index.tokens.has(ph.p)) throw new EvidenceError(`Phoneme "${ph.p}" is not in inventory "${index.inventoryId}"`);
    }
    if (e.posteriors ? decodedOnly : withPosteriors) throw new EvidenceError("Every chunk in a session must carry posteriors, or none");
    const p = e.posteriors;
    if (!p) return;
    if (p.ids.length !== p.nFrames * p.k || p.probs.length !== p.nFrames * p.k) {
      throw new EvidenceError(`Posterior rows hold ${p.ids.length} ids and ${p.probs.length} probs, expected nFrames x k = ${p.nFrames * p.k}`);
    }
    let listed = 0;
    for (const ph of e.phonemes) {
      if (ph.start < p.startFrame || ph.end >= p.startFrame + p.nFrames) {
        throw new EvidenceError(`Phoneme frames ${ph.start}..${ph.end} fall outside posterior frames ${p.startFrame}..${p.startFrame + p.nFrames - 1}; check the frame stride`);
      }
      const id = tokenIds.get(ph.p)!;
      let found = false;
      for (let f = ph.start; f <= ph.end && !found; f++) {
        for (let c = 0; c < p.k; c++) if (p.ids[(f - p.startFrame) * p.k + c] === id) found = true;
      }
      if (found) listed++;
    }
    if (e.phonemes.length && listed < MIN_LISTED * e.phonemes.length) {
      throw new EvidenceError(`Only ${listed} of ${e.phonemes.length} decoded phonemes appear in their frames' top-k; posterior ids don't follow the inventory order`);
    }
  };

  const exactScan = (query: string): Match[] => {
    const found: Match[] = [];
    for (let at = index.phonemes.indexOf(query); at !== -1 && found.length < maxCandidates; at = index.phonemes.indexOf(query, at + 1)) {
      const path: AlignmentOp[] = [...query].map((p, k) => ({ op: "match", ref: p, refAt: k, obsAt: k }));
      found.push({ offset: at, length: query.length, cost: 0, per: 0, votes: 0, path });
    }
    return found;
  };

  const fuzzyMatches = (query: string, queryConf: number[]): Match[] => {
    if (query.length < index.gramSize) return exactScan(query);
    const lookup = (getGrams ??= gramLookup(index));
    const votes = new Map<number, number>();
    for (let q = 0; q + index.gramSize <= query.length; q++) {
      const hits = lookup(query.slice(q, q + index.gramSize));
      if (!hits || hits.length > maxGramOccurrences) continue;
      for (let h = 0; h < hits.length; h++) {
        const diagonal = Math.max(0, hits[h] - q);
        votes.set(diagonal, (votes.get(diagonal) ?? 0) + 1);
      }
    }
    // Every gram was too common to vote; fall back to a direct scan.
    if (votes.size === 0) return exactScan(query);

    // Learner insertions and deletions shift the diagonal, so nearby diagonals vote for one location.
    const slack = Math.max(4, Math.ceil(query.length * 0.25));
    // Bins are centred on vote peaks with a fixed width: chaining nearby diagonals lets common grams join one bin
    // across the whole Quran on long clips.
    const diagonals = [...votes.keys()].sort((a, b) => a - b);
    const prefix = [0];
    for (const d of diagonals) prefix.push(prefix.at(-1)! + votes.get(d)!);
    const firstAtLeast = (x: number) => {
      let a = 0;
      let b = diagonals.length;
      while (a < b) {
        const mid = (a + b) >> 1;
        if (diagonals[mid] < x) a = mid + 1;
        else b = mid;
      }
      return a;
    };
    const windowed = diagonals.map((d, k) => {
      const a = firstAtLeast(d - slack);
      const b = firstAtLeast(d + slack + 1);
      return { k, lo: diagonals[a], hi: diagonals[b - 1], votes: prefix[b] - prefix[a] };
    });
    windowed.sort((x, y) => y.votes - x.votes || diagonals[x.k] - diagonals[y.k]);
    const bins: { lo: number; hi: number; votes: number; centre: number }[] = [];
    for (const c of windowed) {
      if (bins.length >= maxCandidates) break;
      const centre = diagonals[c.k];
      if (bins.some((b) => Math.abs(b.centre - centre) <= slack)) continue;
      bins.push({ lo: c.lo, hi: c.hi, votes: c.votes, centre });
    }

    const byStart = new Map<number, Match>();
    for (const bin of bins) {
      const lo = Math.max(0, bin.lo - slack);
      const hi = Math.min(index.phonemes.length, bin.hi + query.length + slack);
      const a = alignSubstring(index.phonemes, lo, hi, query, isWordStart, { conf: queryConf });
      if (!a || a.per > maxPer) continue;
      const prev = byStart.get(a.start);
      if (prev && prev.cost <= a.cost) continue;
      byStart.set(a.start, { offset: a.start, length: a.end - a.start, cost: a.cost, per: a.per, votes: bin.votes, path: a.path });
    }
    return [...byStart.values()].sort((a, b) => a.cost - b.cost || a.offset - b.offset);
  };

  /** Matches for the evidence, plus matches for what follows a leading basmala, which the index only holds as 1:1. */
  const locate = (): Match[] => {
    const plain = fuzzyMatches(observed, observedConf);
    const prefix = alignSubstring(observed, 0, observed.length, basmala, (o) => o === 0, { strictStart: true });
    if (!prefix || prefix.per > MAX_BASMALA_PER || observed.length - prefix.end < index.gramSize) return plain;
    const k = prefix.end;
    const after = fuzzyMatches(observed.slice(k), observedConf.slice(k))
      // Basmala then 1:2 is just 1:1–1:2, which the plain search already found.
      .filter((m) => m.offset !== fatihaAyah2)
      .map((m) => ({
        ...m,
        cost: m.cost + prefix.cost,
        basmala: true,
        prefixEnd: k,
        prefixCost: prefix.cost,
        path: m.path.map((o) => (o.op === "del" ? o : { ...o, obsAt: o.obsAt + k })),
      }));
    const byStart = new Map<number, Match>();
    for (const m of [...plain, ...after]) if (!byStart.has(m.offset) || byStart.get(m.offset)!.cost > m.cost) byStart.set(m.offset, m);
    return [...byStart.values()].sort((a, b) => a.cost - b.cost || a.offset - b.offset);
  };

  const toIds = (tokens: string[]) => collapseHeld(tokens).map((t) => tokenIds.get(t)!);
  /**
   * Reranking cost: the CTC likelihood, over every frame of the evidence, of the candidate's alignment read as labels
   * (reference tokens where it matches, substitutes or deletes; observed tokens where it inserts), relative to the
   * decoded sequence. Insertions, a mid-word start and a basmala prefix add their decoded costs on top.
   */
  const posteriorCost = (frames: PosteriorFrames, m: Match, self: number): number => {
    const from = observedFrames[0].start;
    const to = observedFrames.at(-1)!.end + 1;
    const labels: string[] = [];
    const prefixEnd = m.basmala ? m.prefixEnd! : 0;
    for (let j = 0; j < prefixEnd; j++) labels.push(observed[j]);
    let edits = (m.basmala ? m.prefixCost! : 0) + (isWordStart(m.offset) ? 0 : MID_WORD_START);
    const token = (o: AlignmentOp | undefined) => (!o ? undefined : o.op === "ins" ? o.obs : o.ref);
    m.path.forEach((o, i) => {
      if (o.op === "ins") {
        // An inserted held sound beside the same sound only lengthens it; the collapse drops it, so don't charge it.
        const lengthens = isHeld(o.obs) && (labels.at(-1) === o.obs || token(m.path[i + 1]) === o.obs);
        if (!lengthens) edits += UNIT * observedConf[o.obsAt];
        labels.push(o.obs);
      } else labels.push(o.ref);
    });
    const nll = frames.nll(toIds(labels), from, to);
    if (!Number.isFinite(nll) || !Number.isFinite(self)) return m.cost;
    return Math.max(0, edits + ((nll - self) * UNIT) / NATS_PER_EDIT);
  };

  const ref = (i: number): WordRef => {
    const w = index.words[i];
    return { surah: w.surah, ayah: w.ayah, word: w.word };
  };

  const normCost = (m: Match) => m.cost / UNIT / observed.length;
  /** Fit takes the better of the two costs: posteriors can rescue a mangled decode, but CTC charges held-sound length in full. */
  const fitCost = (m: Match) => Math.min(m.cost, m.decodedCost ?? m.cost) / UNIT / observed.length;

  const firstWord = (m: Match) => index.wordAt(m.offset);
  const lastWord = (m: Match) => index.wordAt(m.offset + Math.max(0, m.length - 1));

  const supportFromPath = (path: AlignmentOp[], offset: number, wi: number): WordSupport | undefined => {
    const w = index.words[wi];
    if (!w || w.end <= w.start) return undefined;
    let matched = 0;
    let covered = 0;
    for (const op of path) {
      if (op.op !== "match" && op.op !== "sub") continue;
      const r = offset + op.refAt;
      if (r < w.start || r >= w.end) continue;
      covered++;
      if (op.op === "match") matched++;
    }
    return { matched, covered, length: w.end - w.start };
  };
  const matchSupport = (m: Match, wi: number) => supportFromPath(m.path, m.offset, wi);
  const withSupport = (candidate: PositionCandidate, support: WordSupport | undefined): PositionCandidate =>
    support ? { ...candidate, support } : candidate;

  const toCandidate = (m: Match, confidence: number): PositionCandidate => {
    const end = ref(lockWord(m, observedAt));
    return { word: end, span: { start: ref(firstWord(m)), end }, confidence, cost: normCost(m), per: m.per, ...(m.basmala ? { prefix: "basmala" as const } : {}) };
  };

  const priorBonus = (m: Match): number => {
    const first = index.words[firstWord(m)];
    const opening = first.word === 1 && (first.ayah === 1 || (first.surah === 1 && first.ayah === 2));
    const nextSurah = afterBasmala && opening && first.ayah === 1 && first.surah === afterBasmala.from.surah + 1 ? MAX_PRIOR_BONUS : 0;
    const openingBonus = (surahStart && opening ? MAX_PRIOR_BONUS : 0) + nextSurah;
    // Only once the span reaches "rabbi": "al-hamdu lillahi" alone is also how 6:1, 18:1, 34:1 and 35:1 open.
    if (fatihaNext && first.surah === 1 && first.word === 1 && first.ayah <= 2 && lastWord(m) >= fatihaRabbi) return FATIHA_BONUS;
    let bonus = openingBonus;
    if (priorRange) {
      const inside = priorRange.ranges.some(({ from, to }) => {
        for (let i = firstWord(m); i <= lastWord(m); i++) {
          const w = index.words[i];
          if (ayahCompare(w, from) >= 0 && ayahCompare(w, to) <= 0) return true;
        }
        return false;
      });
      if (inside) bonus = Math.max(bonus, (everLocked ? MAX_PRIOR_BONUS : MAX_RANGE_BONUS) * Math.min(1, Math.max(0, priorRange.weight)));
    }
    if (!prior) return bonus;
    let best = 0;
    for (let i = firstWord(m); i <= lastWord(m); i++) {
      const w = index.words[i];
      if (w.surah !== prior.surah) continue;
      const d = Math.abs(w.ayah - prior.ayah);
      best = Math.max(best, d === 0 ? 1 : d === 1 ? 0.5 : 0);
    }
    return Math.max(bonus, best * MAX_PRIOR_BONUS * Math.min(1, Math.max(0, prior.weight)));
  };

  /** Overlapping or touching ranges describe one location, e.g. shifted spans of the same ayah. */
  const sameLocation = (a: Match, b: Match) => a.offset <= b.offset + b.length && b.offset <= a.offset + a.length;

  /** Phoneme offset where the ayah containing `offset` starts. */
  const ayahOrigin = (offset: number): number => {
    let i = index.wordAt(Math.max(0, Math.min(offset, index.phonemes.length - 1)));
    const w = index.words[i];
    while (i > 0) {
      const prev = index.words[i - 1];
      if (prev.surah !== w.surah || prev.ayah !== w.ayah) break;
      i--;
    }
    return index.words[i].start;
  };
  /** Ayah start immediately before an ayah start, or -1 at the beginning of the mushaf. */
  const previousAyahOrigin = (origin: number): number => {
    const i = index.wordAt(origin);
    if (i <= 0) return -1;
    return ayahOrigin(index.words[i - 1].start);
  };

  /**
   * Heard phonemes from the first Quran onset. Phrases the streaming matcher already cut are dropped via
   * `onsetCut`; anything still leading is stripped with the same phrase alignment.
   */
  const onsetSpeech = (): { text: string; conf: number[] } => {
    const cut = leadingPhrases(raw.slice(onsetCut), phraseList);
    return { text: raw.slice(onsetCut + cut), conf: rawConf.slice(onsetCut + cut) };
  };
  /**
   * Where each phrase ends when it leads the speech `rest[0, hi)` (0 when it does not): `leadingPhrases` asks again with
   * the same speech on every phoneme heard before the first lock, so the answers are kept (a bounded memo, cleared
   * at each lock: `startLocal`).
   */
  const phraseLeads = new Map<string, number>();
  const leadEnd = (phrase: string, rest: string, hi: number): number => {
    const key = `${phrase}\u0000${rest.slice(0, hi)}`;
    const known = phraseLeads.get(key);
    if (known !== undefined) return known;
    // Same alignment as `hear`: the phrase is the query, any reference offset may start it, and the cost cap is
    // PHRASE_MAX_COST. Only a match that begins at the onset is a leading phrase.
    const n = phrase.length;
    const a = alignSubstring(rest, 0, hi, phrase, () => true);
    const end = !a || a.start !== 0 || a.cost / UNIT / n > PHRASE_MAX_COST ||
      a.path.filter((o) => o.op === "match" && o.obsAt >= n - 2).length < 2 ? 0 : a.end;
    if (phraseLeads.size >= 4096) phraseLeads.clear();
    phraseLeads.set(key, end);
    return end;
  };
  /** How many leading phonemes of `text` are finished phrases of `list`, said one after another. */
  const leadingPhrases = (text: string, list: typeof phraseList): number => {
    let total = 0;
    for (let guard = 0; guard < 6 && total < text.length; guard++) {
      const rest = text.slice(total);
      let cut = 0;
      for (const phrase of list) {
        const n = phrase.p.length;
        if (n < 2 || rest.length < 2) continue;
        const end = leadEnd(phrase.p, rest, Math.min(rest.length, Math.ceil(n * 1.6) + 4));
        if (end > cut) cut = end;
      }
      if (!cut) break;
      total += cut;
    }
    return total;
  };

  /**
   * Alignment of every onset phone against the contiguous ayahs ending at this candidate. The run walks back an ayah
   * at a time until it covers that speech, so a look-alike tail has to match the heard opening with its own
   * preceding ayah.
   */
  const contiguousRunCost = (m: Match, speech: string, conf: number[]): number => {
    const refEnd = Math.min(index.phonemes.length, m.offset + Math.max(m.length, 0));
    if (refEnd <= 0 || !speech) return Infinity;
    let lo = ayahOrigin(Math.min(m.offset, refEnd - 1));
    for (let guard = 0; refEnd - lo < speech.length && guard < 30; guard++) {
      const prev = previousAyahOrigin(lo);
      if (prev < 0 || prev >= lo) break;
      lo = prev;
    }
    const a = alignSubstring(index.phonemes, lo, refEnd, speech, isWordStart, {
      strictStart: true,
      ...(conf.length === speech.length ? { conf } : {}),
    });
    return a ? a.cost : Infinity;
  };

  /** Global search over the observed phonemes: the event it supports, the lock if any, and its trace. */
  const assess = () => {
    const frames = posteriors;
    const self = frames ? frames.nll(toIds([...observed]), observedFrames[0].start, observedFrames.at(-1)!.end + 1) : 0;
    const matches = frames ? locate().map((m) => ({ ...m, cost: posteriorCost(frames, m, self), decodedCost: m.cost })) : locate();
    const scored = matches
      .map((m) => ({ m, score: m.cost - priorBonus(m) }))
      .sort((a, b) => a.score - b.score || a.m.offset - b.m.offset);
    const distinct: typeof scored = [];
    for (const c of scored) if (!distinct.some((k) => sameLocation(k.m, c.m))) distinct.push(c);
    let fitting = distinct.filter((c) => c.m.per <= maxPer && fitCost(c.m) <= maxCost);

    const n = observed.length;
    const required = UNIT * Math.max(minSeparation, separationScale / n);
    if (passage) {
      const inPassage = (c: (typeof fitting)[number]) => lastWord(c.m) >= passage.from && firstWord(c.m) <= passage.to;
      const best = fitting.find(inPassage);
      if (best) fitting = fitting.filter((c) => inPassage(c) || Math.abs(c.score - best.score) >= required);
    }
    const decide = (pool: typeof fitting, resolved = false) => {
      // How far each candidate leads the best other fitting candidate; negative when it trails.
      const lead = (c: (typeof pool)[number]) => Math.min(...pool.filter((o) => o !== c).map((o) => o.score - c.score), Infinity);
      const top = pool[0];
      const separated = top !== undefined && (resolved || lead(top) >= required);
      const terms = (c: (typeof pool)[number]) => {
        const perFit = Math.max(0, 1 - c.m.per / maxPer);
        return {
          fit: perFit * Math.max(0, 1 - fitCost(c.m) / maxCost),
          separation: Math.min(1, Math.max(0, 0.5 + lead(c) / (2 * required))),
        };
      };
      const confidence = (c: (typeof pool)[number]) => {
        const t = terms(c);
        return t.fit * t.separation;
      };
      const enough =
        n >= minPhonemes && top !== undefined && lastWord(top.m) - firstWord(top.m) + 1 >= minWords && confidence(top) >= minLockConfidence;
      const state: TrackerState = !top ? "lost" : !separated ? "ambiguous" : !enough ? "acquiring" : "locked";
      // Ambiguous lists every candidate within the margin of the best; otherwise only the best.
      const shown = !top ? [] : separated ? [top] : pool.filter((c) => c.score - top.score < required);
      const candidates = shown.map((c) => toCandidate(c.m, confidence(c)));
      const event: PositionEvent = {
        type: "position",
        v: EVENT_SCHEMA_VERSION,
        timeMs: lastFrame * (frameMs ?? 0),
        referenceVersion: index.version,
        expected: state === "locked" ? candidates[0].word : null,
        observed: candidates,
        state,
      };
      const trace = (from: TrackerState | null): TrackerTrace => ({
        shortlist: scored.map(({ m }) => ({
          span: toCandidate(m, 0).span,
          offset: m.offset,
          length: m.length,
          votes: m.votes,
          cost: normCost(m),
          per: m.per,
        })),
        transition: { from, to: state },
        path: scored[0]?.m.path ?? null,
        decision: top ? { ...terms(top), leadEdits: lead(top) / UNIT, requiredEdits: required / UNIT } : null,
      });
      return { event, lock: state === "locked" ? top.m : null, trace, top: top && n >= minPhonemes && confidence(top) > 0 ? top.m : null, state };
    };

    let decision = decide(fitting);
    if (hyps) {
      const { resolved } = hyps.update(fitting.map((c) => ({ firstWord: firstWord(c.m), lastWord: lastWord(c.m), score: c.score })), required);
      if (decision.state === "ambiguous" && resolved) decision = decide(fitting, true);
      if (decision.state === "ambiguous") {
        const shown = fitting.slice(0, hyps.retained.length || 1);
        decision.event.hypotheses = shown.map((c) => toCandidate(c.m, 0));
      }
      if (decision.state === "locked") hyps.reset();
    }
    // First lock only. A suffix window can prefer a look-alike whose own ayah matches the tail. Score each
    // candidate on the contiguous ayahs back to the speech onset, and drop the commit when that winner is beaten
    // by the same margin that would commit a lock. A winner that is not beaten is left exactly as ranked.
    // An opening that already starts on an ayah's first word is the clean case: the heard onset is that ayah, and
    // the candidate stays. The veto is for a tail match, whose own preceding ayah has to cover the onset.
    const ayahStart = decision.state === "locked" && index.words[firstWord(fitting[0].m)].word === 1;
    if (decision.state === "locked" && !everLocked && fitting.length > 1 && !ayahStart) {
      const speech = onsetSpeech();
      if (speech.text.length >= minPhonemes) {
        const costs = fitting.map((c) => contiguousRunCost(c.m, speech.text, speech.conf));
        const best = Math.min(...costs);
        if (costs[0] - best >= required) {
          const kept = fitting.filter((_, i) => costs[i] - best < required);
          if (kept.length) decision = decide(kept);
        }
      }
    }
    const chosen = decision.lock;
    tied = chosen && priorRange && !everLocked ? fitting.filter((c) => c.m !== chosen && c.m.cost - chosen.cost < required).map((c) => c.m) : [];
    return { event: decision.event, lock: decision.lock, trace: decision.trace, top: decision.top };
  };

  const marked = (event: PositionEvent): PositionEvent => (arm ? { ...event, spanHold: true } : event);
  /** Word index of `r` (the words are in the mushaf's order). */
  const wordOf = (r: WordRef): number => {
    let [lo, hi] = [0, index.words.length - 1];
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (refOrder(index.words[mid], r) < 0) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  /** An event repeated (a hold, the take's end): what it withdrew was withdrawn when it was first sent. */
  const settled = (event: PositionEvent): PositionEvent => {
    if (!event.withdrawn && !event.previousWordSupport) return event;
    const { withdrawn: _, previousWordSupport: __, ...rest } = event;
    return rest;
  };
  const emit = (event: PositionEvent, trace: (from: TrackerState | null) => TrackerTrace): PositionEvent => {
    const from = last?.state ?? null;
    const out = marked(event);
    if (openingContest) pageLit(openingContest, out);
    last = out;
    const stamped = { ...out, speechMs: speechFrame * (frameMs ?? 0) };
    return options.trace ? { ...stamped, trace: trace(from) } : stamped;
  };
  const emitMatch = (event: PositionEvent, trace: (from: TrackerState | null) => TrackerTrace, m: Match | null): PositionEvent =>
    emit(m ? { ...event, observed: event.observed.map((c) => withSupport(c, matchSupport(m, wordOf(c.word)))) } : event, trace);
  const freeRun = (event: PositionEvent): PositionEvent => ({ ...event, speechMs: speechFrame * (frameMs ?? 0), freeRun: true });
  const bare = (event: PositionEvent) => {
    const { spanHold: _, timeMs: __, trace: ___, withdrawn: ____, previousWordSupport: _____, ...rest } = event;
    // Evidence metadata does not decide whether to publish another position.
    return JSON.stringify(rest, (key, value) => key === "support" ? undefined : value);
  };
  const unchanged = (event: PositionEvent) => !!last && bare(last) === bare(event);

  const evaluate = (final: boolean): PositionEvent[] => {
    if (!observed) return [];
    const a = assessOutsidePhrases();
    if (a.lock && !everLocked && longestSpanAt(allSpans, lastWord(a.lock)) !== null) arm = true;
    if (unchanged(a.event) && !final) return [];
    if (a.lock && !final) lockedOn = a.lock;
    const out = emitMatch(a.event, a.trace, a.lock);
    // refinements.noLostBeforeLock: a memorization session has not lost its place before it first found it. Only the
    // report changes: `last` keeps the assessment, so trimming and re-emission work as before.
    if (noLostBeforeLock && !everLocked && out.state === "lost" && !final) {
      return [{ ...out, state: "acquiring", ...(out.trace && { trace: { ...out.trace, transition: { ...out.trace.transition, to: "acquiring" as const } } }) }];
    }
    return [out];
  };

  const quietTrace = (from: TrackerState | null, to: TrackerState, shortlist: TraceCandidate[] = []): TrackerTrace => ({
    shortlist,
    transition: { from, to },
    path: null,
    decision: null,
  });

  const observeSpeech = (ph: DecodedPhoneme) => {
    // Declared opening and regular acquisition may both see buffered phonemes.
    if (ph.end <= previousPhoneEnd) return;
    const isBreath = previousPhoneEnd >= 0 && isPause(previousPhoneEnd, ph.start) && ph.conf < BREATH_CONFIDENCE;
    previousPhoneEnd = ph.end;
    if (!isBreath) speechFrame = ph.end + 1;
  };
  const observe = (ph: DecodedPhoneme) => {
    observeSpeech(ph);
    breath = heardEnd >= 0 && isPause(heardEnd, ph.start) && ph.conf < BREATH_CONFIDENCE;
    heardEnd = ph.end;
    observedFrames.push({ start: ph.start, end: ph.end });
    observed += ph.p;
    observedConf.push(ph.conf);
    if (!everLocked) {
      raw += ph.p;
      for (let i = 0; i < ph.p.length; i++) rawConf.push(ph.conf);
    }
    lastFrame = Math.max(lastFrame, ph.end + 1);
    if (excursion) {
      excursion.phones += ph.p;
      if (excursion.phones.length > 480) {
        excursion.phones = excursion.phones.slice(-480);
        excursion.trimmed = true;
      }
    }
  };
  /** Keep only the latest `n` observed phonemes. */
  const keepLast = (n: number) => {
    const drop = observed.length - n;
    if (drop <= 0) return;
    observed = observed.slice(drop);
    observedConf = observedConf.slice(drop);
    observedFrames.splice(0, drop);
  };

  /**
   * Record one phoneme for phrase detection, with the local search's state before it and its cost; returns how many
   * of the latest phonemes form a whole phrase that ends here, and which.
   */
  const hear = (p: string, state: unknown, cost: number): { name: string; length: number } | null => {
    if (!phraseList.length) return null;
    heard += p;
    heardCost.push(cost);
    heardState.push(state);
    if (heard.length > HEARD) {
      heard = heard.slice(1);
      heardCost = heardCost.slice(1);
      heardState = heardState.slice(1);
    }
    for (const phrase of phraseList) {
      const n = phrase.p.length;
      const lo = Math.max(0, heard.length - Math.ceil(n * 1.6) - 4);
      const a = alignSubstring(heard, lo, heard.length, phrase.p, () => true);
      if (!a || a.end < heard.length - 1 || a.cost / UNIT / n > PHRASE_MAX_COST) continue;
      // The phrase must be finished: its last two phonemes heard, not just cheap to leave out.
      const heardEnd = a.path.filter((o) => o.op === "match" && o.obsAt >= n - 2).length;
      if (heardEnd < 2) continue;
      return { name: phrase.name, length: heard.length - a.start };
    }
    return null;
  };
  /** The latest phonemes are a phrase still being said: hold off locking, a prefix like "a'udhu billahi" is Quran text too. */
  const phraseInProgress = (): boolean => {
    for (const phrase of phraseList) {
      // Nothing waits on an opening isti'adha: `istiadhaEnd` lets the caller start over once it has been said.
      if (!everLocked && !options.passage && phrase.name === "istiadha") continue;
      const n = phrase.p.length;
      for (let k = Math.min(n - 2, heard.length); k >= PHRASE_PREFIX; k--) {
        const a = alignSubstring(phrase.p, 0, n - 2, heard.slice(-k), (o) => o === 0, { strictStart: true });
        if (a && a.cost / UNIT / k <= PHRASE_MAX_COST / 2) return true;
      }
    }
    return false;
  };
  /** The window's latest phonemes restate its start: a restart still being said, not yet a repeat to collapse. */
  const repeatInProgress = (): boolean => {
    for (let k = Math.min(MAX_REPEAT, observed.length >> 1); k >= RESTART_PREFIX; k--) {
      const a = alignSubstring(observed, 0, observed.length - k, observed.slice(-k), (o) => o === 0, { strictStart: true });
      if (a && a.cost / UNIT / k <= REPEAT_MAX_COST) return true;
    }
    return false;
  };
  /** Assess, but never lock while a phrase or a repeat is in progress, or right after a phrase ended before new speech. */
  const assessOutsidePhrases = () => {
    const a = assess();
    const phraseJustEnded = phraseCut > 0 && observed.length - phraseCut < minPhonemes;
    if (!a.lock || !phraseList.length || (!phraseJustEnded && !phraseInProgress() && !repeatInProgress())) return a;
    const event: PositionEvent = { ...a.event, state: "acquiring", expected: null };
    return { ...a, event, lock: null, top: null, trace: (from: TrackerState | null) => ({ ...a.trace(from), transition: { from, to: "acquiring" as const } }) };
  };
  /**
   * An immediately repeated block at the end of the window ("Alif Lam Mim" twice) is a repetition, not two ayahs: keep
   * one copy, so global search doesn't prefer passages that happen to continue like the repeat.
   */
  const collapseRepeat = () => {
    for (let n = Math.min(MAX_REPEAT, observed.length >> 1); n >= MIN_REPEAT; n--) {
      const tail = observed.slice(-n);
      const before = observed.slice(-2 * n, -n);
      const a = alignSubstring(before, 0, n, tail, (o) => o === 0, { strictStart: true });
      if (a && a.end >= n - 1 && a.cost / UNIT / n <= REPEAT_MAX_COST) {
        const at = observed.length - 2 * n;
        const collapsed = observed.slice(0, at) + tail;
        const conf = [...observedConf.slice(0, at), ...observedConf.slice(-n)];
        // Quran text can itself contain a near-repeat (من أجر إن أجري). Removing it would manufacture evidence
        // for a different passage. Keep the whole phrase whenever it fits the reference at least as well.
        const cost = (text: string, confidence: number[]) => Math.min(...fuzzyMatches(text, confidence).map((m) => m.cost));
        if (cost(observed, observedConf) <= cost(collapsed, conf)) continue;
        observed = collapsed;
        observedConf = [...observedConf.slice(0, at), ...observedConf.slice(-n)];
        observedFrames.splice(at, n);
        return;
      }
    }
  };
  const forget = () => {
    heard = "";
    heardCost = [];
    heardState = [];
  };

  /** Drop the latest `n` observed phonemes. */
  const dropLast = (n: number) => {
    const keep = Math.max(0, observed.length - n);
    observed = observed.slice(0, keep);
    observedConf = observedConf.slice(0, keep);
    observedFrames.length = keep;
  };

  /**
   * How a lock's match entered its last word: on a risky step (its first phoneme there deleted or not heard as
   * written, or one that may be a breath: heard after a pause, below `BREATH_CONFIDENCE`; `heardAt` gives an observed
   * phoneme's frames and confidence), and how many of that word's phonemes it heard as written.
   */
  const lockEntry = (m: Match, heardAt: HeardAt) => {
    const w = index.words[lastWord(m)];
    const inWord = m.path.filter((o) => o.op !== "ins" && m.offset + o.refAt >= w.start && m.offset + o.refAt < w.end);
    const first = inWord[0];
    let risky = !first || first.op !== "match";
    if (first?.op === "match") {
      const [at, before] = [heardAt(first.obsAt), heardAt(first.obsAt - 1)];
      risky = !!at && !!before && isPause(before.end, at.start) && at.conf < BREATH_CONFIDENCE;
    }
    const once = (refAt: number, r: string) => m.offset + refAt === w.start || index.phonemes[m.offset + refAt - 1] !== r;
    const consonants = inWord.filter((o) => o.op === "match" && CONSONANTS.has(o.ref) && once(o.refAt, o.ref)).length;
    // refinements.consonantConfirm: the path's last `CONFIRM` heard phonemes up to the word's first, as the local
    // search's step costs read them: not all heard as written.
    let weak = !first;
    if (first) {
      let heard = 0;
      for (let k = m.path.indexOf(first); k >= 0 && heard < CONFIRM; k--) {
        const o = m.path[k];
        if (o.op !== "del") heard++;
        if (o.op !== "match") weak = true;
      }
    }
    return { matches: inWord.filter((o) => o.op === "match").length, consonants, weak: weak || risky };
  };
  /** An observed phoneme's frames and decoder confidence, by its index in the observed string. */
  const observedAt: HeardAt = (j) => (observedFrames[j] ? { ...observedFrames[j], conf: observedConf[j] } : undefined);
  /**
   * refinements.consonantConfirm, refinements.rivalHold: phonemes `heard` in word `wi` fit the opening of a word a
   * skip forward from it lands on (a later word of its ayah, or the next ayah's first word; with `passageWindow`, none
   * past the declared passage's end while the search is inside it) at no more cost than they fit the word itself: the
   * reciter may have left the word out and be saying that one. With `misheard`, only when the word itself does not fit
   * them as written: phonemes heard as written are the word's, the run's order decides, and the word shows at once. It
   * reads only what was heard in the word, so a lock and the run that follows it judge a word alike, wherever the
   * pushes fall.
   */
  const fitsElsewhere = (wi: number, heard: string, misheard: boolean) => {
    if (!heard) return false;
    const fit = (start: number) => {
      const f = growingFit(index.phonemes, start, Math.min(index.phonemes.length, start + 2 * heard.length + 2));
      for (const p of heard) f.push(p);
      return f.cost();
    };
    const own = fit(index.words[wi].start);
    if (own === null || (misheard && own === 0)) return false;
    const end = ayahEndOf(wi);
    let last = end < index.words.length && index.words[end].surah === index.words[wi].surah ? spoken(end) : -1;
    if (last < 0) last = end - 1;
    if (boundedAt(index.words[wi].start)) last = Math.min(last, bounds!.to);
    for (let k = wi + 1; k <= last; k++) {
      if (index.words[k].end <= index.words[k].start) continue;
      const cost = fit(index.words[k].start);
      if (cost !== null && cost <= own) return true;
    }
    return false;
  };
  /** The phonemes a lock on `m` heard in word `wi`, from the first one its path placed there. */
  const heardIn = (m: Match, wi: number) => {
    const w = index.words[wi];
    let heard = "";
    for (const op of m.path) {
      if (op.op === "del" || (op.op !== "ins" ? m.offset + op.refAt < w.start : !heard)) continue;
      heard += op.op === "match" ? op.ref : op.obs;
    }
    return heard;
  };
  /**
   * The word a lock on `m` shows, on the terms the local search shows a word by once it takes over: unless it opens an
   * ayah, a later word the lock is still inside, while another word's opening fits what was heard of it as well
   * (`fitsElsewhere`), shows only once two of its consonants were heard as written if it was entered on weak evidence
   * (`consonantConfirm`), and four of its phonemes if what was heard of it is not all as written (`rivalHold`).
   */
  const lockWord = (m: Match, heardAt: HeardAt): number => {
    const last = lastWord(m);
    const before = spokenStep(last, -1);
    if ((consonantConfirm || rivalHold) && before >= firstWord(m) && !opensAyah(last) && m.offset + m.length < index.words[last].end) {
      const { matches, consonants, weak } = lockEntry(m, heardAt);
      const length = index.words[last].end - index.words[last].start;
      const heard = heardIn(m, last);
      if (consonantConfirm && weak && consonants < Math.min(CONFIRM_CONSONANTS, consonantsOf(last)) && fitsElsewhere(last, heard, false)) return before;
      if (rivalHold && matches < Math.min(RIVAL_MATCHES, length) && fitsElsewhere(last, heard, true)) return before;
    }
    return last;
  };

  const startLocal = (m: Match, heardAt: HeardAt = observedAt, contest = false) => {
    // refinements.declaredStart: a new lock (a relocation, a reacquisition) ends the take's opening contest, and the
    // second look a move waits for (refinements.declaredMove).
    openingContest = null;
    rejudge = null;
    // The run goes on counting the matches the lock heard in its last word, from how it entered it
    // (a relocation to a twin passage starts after a whole word, heard).
    const entry = (consonantConfirm || rivalHold) && m.length > 0 ? lockEntry(m, heardAt) : { matches: 0, consonants: 0, weak: false };
    runWord = m.length > 0 ? lastWord(m) : index.wordAt(Math.max(0, m.offset - 1));
    weakEntry = consonantConfirm && entry.weak;
    wordHeard = { word: runWord, heard: (consonantConfirm || rivalHold) && m.length > 0 ? heardIn(m, runWord) : "" };
    const support = new Map<number, WordSupport>();
    if (m.length > 0) {
      const from = contest ? firstWord(m) : Math.max(firstWord(m), spokenStep(runWord, -1));
      for (let wi = from; wi <= runWord; wi++) {
        const own = matchSupport(m, wi);
        if (own) support.set(wi, own);
      }
    }
    local = createLocalSearch(
      index,
      { offset: m.offset + m.length, origin: m.offset, edits: Math.round(m.per * m.length), wordMatches: entry.matches, consonantMatches: entry.consonants, support },
      {
        countMatches: consonantConfirm || rivalHold,
        countConsonants: consonantConfirm || rivalHold,
        openingContest: contest,
        restartNoEntry,
        ...(bounds && { passage: bounds.phonemes }),
      },
    );
    weak = false;
    pending = null;
    reacquiring = false;
    holding = null;
    if (everLocked) arm = false;
    everLocked = true;
    raw = "";
    rawConf = [];
    phraseLeads.clear();
    onsetCut = 0;
    surahStart = false;
    basmalaHeard = false;
    fatihaNext = false;
    takbirHeard = false;
    afterBasmala = null;
    afterPhrase = false;
    twin = null;
    copies = [];
    homeCost = 0;
    keepLast(0);
  };

  /** Memorization holds the expected bookmark where a jump left it; free mode follows the reciter. */
  const expectedFor = (word: WordRef): WordRef => {
    if (passageHold && frozen && nearWord(frozen, word)) frozen = null;
    return frozen ?? word;
  };
  /** Neither a jump nor a passage change happened, so the bookmark stays where local tracking last trusted it. */
  const expectedWhileLost = () => frozen ?? steady;

  const near = (m: Match, offset: number) => {
    // refinements.passageWindow: the local search, inside the passage, does not jump past its end.
    if (boundedAt(offset) && lastWord(m) > bounds!.to) return false;
    const a = index.words[lastWord(m)];
    const b = index.words[index.wordAt(Math.max(0, offset - 1))];
    return a.surah === b.surah && Math.abs(a.ayah - b.ayah) <= NEAR_AYAHS;
  };
  /** Same passage the local search would keep: not a relocation. */
  const nearWord = (a: WordRef, b: WordRef) => a.surah === b.surah && Math.abs(a.ayah - b.ayah) <= NEAR_AYAHS;

  const spokenStep = (wi: number, dir: -1 | 1): number => {
    if (wi < 0) return -1;
    for (let k = wi + dir; k >= 0 && k < index.words.length; k += dir) {
      if (index.words[k].end > index.words[k].start) return k;
    }
    return -1;
  };
  /** Heard words of a destination match: reference word, and the phonemes the alignment heard for it. */
  const destinationWords = (m: Match): DestinationWord[] => {
    const groups: { wi: number; heard: string }[] = [];
    let cur: { wi: number; heard: string } | null = null;
    let lead = "";
    for (const op of m.path) {
      if (op.op === "ins") {
        if (cur) cur.heard += op.obs;
        else lead += op.obs;
        continue;
      }
      const wi = index.wordAt(Math.max(0, Math.min(index.phonemes.length - 1, m.offset + op.refAt)));
      if (!cur || cur.wi !== wi) {
        cur = { wi, heard: lead };
        lead = "";
        groups.push(cur);
      }
      if (op.op === "match") cur.heard += op.ref;
      else if (op.op === "sub") cur.heard += op.obs;
    }
    if (lead) {
      if (groups.length) groups[0].heard = lead + groups[0].heard;
      else groups.push({ wi: -1, heard: lead });
    }
    return groups.filter((g) => g.heard.length > 0 && g.wi >= 0).map((g) => ({
      destination: index.phonemes.slice(index.words[g.wi].start, index.words[g.wi].end),
      heard: g.heard,
    }));
  };
  const anchorWordsFrom = (wi: number, n: number): string[] => {
    const out: string[] = [];
    for (let k = wi; k < index.words.length && out.length < n; k++) {
      const w = index.words[k];
      if (w.end > w.start) out.push(index.phonemes.slice(w.start, w.end));
    }
    return out;
  };
  /**
   * A distant lock relocates only when enough heard words fit it better than the anchor plus one inserted word.
   * The anchor start is whichever of the cursor and its neighbours that hypothesis explains cheapest: the cursor
   * sits on the word before a shared word as often as on the shared word itself.
   */
  const relocationCommits = (m: Match, anchorWi: number): boolean => {
    const heard = destinationWords(m);
    if (heard.length < minWords) return false;
    const seeds = [anchorWi, spokenStep(anchorWi, -1), spokenStep(anchorWi, 1), spokenStep(spokenStep(anchorWi, 1), 1)].filter((i) => i >= 0);
    let best: { count: number; total: number } | null = null;
    for (const seed of seeds) {
      const fit = relocationSupport(anchorWordsFrom(seed, heard.length + 1), heard, minSeparation, separationScale);
      if (fit && (!best || fit.total < best.total)) best = fit;
    }
    return !!best && best.count >= minWords;
  };

  /**
   * The anchor stays locked and relocation search continues. One event tells the checker to downgrade issues open
   * now; `last` stays the plain lock, so later re-emits of the anchor compare unchanged.
   */
  const beginHold = (): PositionEvent => {
    if (twin) {
      twinSettled.add(spanId(twin.span));
      twin = null;
    }
    if (memorization) frozen ??= steady;
    const anchor = refreshPositionSupport(settled(last!));
    holding = anchor;
    local = null;
    weak = false;
    pending = null;
    reacquiring = true;
    // The hold hears nothing new, so it keeps the time the held word was heard.
    const event: PositionEvent = { ...anchor, hold: "start" };
    return options.trace ? { ...event, trace: quietTrace(anchor.state, "locked") } : event;
  };

  const lostEvent = (timeMs: number, trace: (from: TrackerState | null) => TrackerTrace): PositionEvent =>
    emit(
      { type: "position", v: EVENT_SCHEMA_VERSION, timeMs, referenceVersion: index.version, expected: expectedWhileLost(), observed: [], state: "lost" },
      trace,
    );

  /** Next word that has its own phonemes. Assimilated words are skipped. */
  const spoken = (wi: number) => {
    let k = wi;
    while (k < index.words.length && index.words[k].end === index.words[k].start) k++;
    return k;
  };

  const ayahStartOf = (wi: number) => {
    let k = wi;
    const w = index.words[wi];
    while (k > 0 && index.words[k - 1].surah === w.surah && index.words[k - 1].ayah === w.ayah) k--;
    return k;
  };
  const ayahEndOf = (wi: number) => {
    let k = wi + 1;
    const w = index.words[wi];
    while (k < index.words.length && index.words[k].surah === w.surah && index.words[k].ayah === w.ayah) k++;
    return k;
  };
  const phonesBetween = (from: number, to: number) => {
    if (from < 0 || to <= from || to > index.words.length) return "";
    return index.phonemes.slice(index.words[from].start, index.words[to - 1].end);
  };
  const skeleton = (from: number, to: number) => {
    let s = "";
    for (let i = from; i < to; i++) s += `${letterSkeleton(index.wordText?.[i] ?? "")}\0`;
    return s;
  };
  /**
   * A jump off the in-order ayah onto a parallel copy. Closed when a later lock is that copy's in-order
   * continuation and the skipped-over text fits the excursion's phones no worse than the copy does.
   * Exact copies tie. A one-word variant pays that word's edits, so the heard copy is the cheaper one.
   */
  const beginExcursion = (fromWi: number, m: Match) => {
    const destWi = firstWord(m);
    if (fromWi < 0 || destWi < 0) return;
    if (excursion && destWi >= excursion.dest && destWi < excursion.dest + excursion.length) return;
    const at = lastWord(m);
    const span = longestSpanAt(allSpans, destWi);
    if (span) {
      const dest = span.starts.find((st) => destWi >= st && destWi < st + span.length);
      const home = span.starts.find((st) => fromWi >= st && fromWi < st + span.length);
      if (dest !== undefined && home !== undefined && dest !== home) {
        excursion = { home, dest, length: span.length, entry: Math.max(0, Math.min(span.length - 1, at - dest)), phones: "", trimmed: false };
        return;
      }
    }
    const homeLo = fromWi < index.words.length ? ayahEndOf(fromWi) : -1;
    const destLo = destWi < index.words.length ? ayahStartOf(destWi) : -1;
    if (homeLo >= 0 && homeLo < index.words.length && destLo >= 0 && destLo !== homeLo) {
      const homeHi = ayahEndOf(homeLo);
      const destHi = ayahEndOf(destLo);
      const length = homeHi - homeLo;
      if (length > 0 && destHi - destLo === length && skeleton(homeLo, homeHi) === skeleton(destLo, destHi)) {
        excursion = { home: homeLo, dest: destLo, length, entry: Math.max(0, Math.min(length - 1, at - destLo)), phones: "", trimmed: false };
        return;
      }
    }
    excursion = null;
  };
  /** Retro locked event, or null when this lock does not close the excursion. */
  const finishExcursion = (destWi: number): PositionEvent | null => {
    const ex = excursion;
    if (!ex || ex.trimmed || destWi < 0) return null;
    if (destWi >= ex.dest && destWi < ex.dest + ex.length) return null;
    const cont = spoken(ex.home + ex.length);
    // Landing here is the commit: the search already preferred this continuation by the commit margin.
    if (destWi < cont || destWi >= cont + 4) return null;
    const from = ex.entry;
    const homeText = phonesBetween(ex.home + from, ex.home + ex.length);
    const destText = phonesBetween(ex.dest + from, ex.dest + ex.length);
    const homeFit = anchorFit(homeText, ex.phones);
    const destCost = anchorFitCost(destText, ex.phones);
    // Exact copies tie. A one-word variant pays that word, so the copy that was heard stays cheaper.
    if (!homeFit || destCost === null || homeFit.cost > destCost) return null;
    const end = ex.home + ex.length - 1;
    const support = supportFromPath(homeFit.path, index.words[ex.home + from].start + homeFit.start, end);
    const event: PositionEvent = {
      type: "position",
      v: EVENT_SCHEMA_VERSION,
      timeMs: lastFrame * (frameMs ?? 0),
      referenceVersion: index.version,
      expected: expectedFor(ref(ex.home)),
      observed: [withSupport({ word: ref(end), span: { start: ref(ex.home), end: ref(end) }, confidence: 1, cost: 0, per: 0 }, support)],
      state: "locked",
      relocated: { from: ref(ex.dest), to: ref(ex.home) },
    };
    return emit(event, (fromState) => quietTrace(fromState, "locked"));
  };
  const takeJump = (fromWi: number, m: Match): PositionEvent | null => {
    const closing = finishExcursion(firstWord(m));
    if (closing) {
      excursion = null;
      return closing;
    }
    beginExcursion(fromWi, m);
    return null;
  };

  /**
   * While the lock sits in a slot-differing span, score heard phones against each member's next word. The current
   * copy wins when its own continuation fits. Another copy wins only when the heard word fits that continuation and
   * beats every other member by the commit margin. Held slot accusations then follow that copy.
   */
  const considerTwin = (p: string, pos: LocalPosition): PositionEvent | null => {
    const wi = index.wordAt(Math.max(0, pos.offset - 1));
    const outside = longestSpanAt(allSpans, wi) === null;
    if (!twin && !arm) return null;
    if (!twin) {
      if (outside) {
        arm = false;
        return null;
      }
      const span = longestSpanAt(allSpans, wi);
      if (!span || twinSettled.has(spanId(span))) return null;
      const memberStart = span.starts.find((st) => wi >= st && wi < st + span.length);
      if (memberStart === undefined) return null;
      const endWi = memberStart + span.length;
      if (endWi >= index.words.length) return null;
      twin = { span, memberStart, endPhone: index.words[endWi].start, buf: "" };
    }
    // A clean phone still inside the span belongs to the shared text, not to the continuation.
    if (pos.offset <= twin.endPhone && pos.stepCost < 1) twin.buf = "";
    else {
      twin.buf += p;
      if (twin.buf.length > 96) twin.buf = twin.buf.slice(-96);
    }
    const span = twin.span;
    const candidates = span.starts.map((st) => {
      const w = spoken(st + span.length);
      const word = index.words[w];
      return { id: st, phonemes: word ? index.phonemes.slice(word.start, word.end) : "" };
    });
    const pick = continuationDecision(twin.buf, candidates, twin.memberStart, (n) => commitMargin(n, minSeparation, separationScale), maxCost);
    // The continuation settled the copy. A later global return must not rebind it again.
    if (pick) excursion = null;
    // Past the first continuation word with no unique other copy: keep the locked one and let the window move on.
    // The continuation word itself sits outside the span; the open span still gets to judge it.
    if (!pick && wi < twin.memberStart + twin.span.length + 4) return null;
    if (!pick) {
      const fromWi = twin.memberStart;
      twinSettled.add(spanId(twin.span));
      twin = null;
      if (outside) arm = false;
      const word = ref(wi);
      emittedSinceLock = true;
      return emit({
        type: "position",
        v: EVENT_SCHEMA_VERSION,
        timeMs: lastFrame * (frameMs ?? 0),
        referenceVersion: index.version,
        expected: expectedFor(word),
        observed: [withSupport({ word, span: { start: ref(index.wordAt(pos.origin)), end: word }, confidence: 1, cost: pos.recentCost, per: 0 }, local?.support(wi))],
        state: "locked",
        relocated: { from: ref(fromWi), to: ref(fromWi) },
      }, (from) => quietTrace(from, "locked"));
    }
    const fromWi = twin.memberStart;
    const toWi = pick.id;
    twinSettled.add(spanId(span));
    twin = null;
    if (outside) arm = false;
    const at = toWi === fromWi ? wi : spoken(toWi + span.length);
    const origin = toWi === fromWi ? index.wordAt(pos.origin) : toWi;
    const word = ref(at);
    const event: PositionEvent = {
      type: "position",
      v: EVENT_SCHEMA_VERSION,
      timeMs: lastFrame * (frameMs ?? 0),
      referenceVersion: index.version,
      expected: expectedFor(word),
      observed: [withSupport({
        word,
        span: { start: ref(origin), end: word },
        confidence: 1,
        cost: pos.recentCost,
        per: 0,
      }, toWi === fromWi ? local?.support(wi) : pick.support)],
      state: "locked",
      relocated: { from: ref(fromWi), to: ref(toWi) },
    };
    emittedSinceLock = true;
    if (toWi !== fromWi) {
      const dest = index.words[at];
      if (!dest) return null;
      stepCosts.length = 0;
      startLocal({ offset: dest.end, length: 0, cost: 0, per: 0, votes: 0, path: [] });
    }
    return emit(event, (from) => quietTrace(from, "locked"));
  };

  /**
   * The open page chose between places that sound alike. Each other place hears the same phonemes: one that the words
   * since the lock fit better by `COPY_MARGIN` is where the reader is, and one they fit worse by as much is dropped.
   */
  const considerCopies = (p: string, pos: LocalPosition): PositionEvent | null => {
    if (!copies.length) return null;
    homeCost += pos.stepCost;
    for (const c of copies) {
      c.search.step(p);
      c.cost += c.search.position().stepCost;
    }
    copies = copies.filter((c) => c.cost - homeCost < COPY_MARGIN);
    if (!copies.length) return null;
    const best = copies.reduce((a, b) => (b.cost < a.cost ? b : a));
    const to = best.search.position();
    if (homeCost - best.cost < COPY_MARGIN || to.stepCost > 0) return null;
    const others = copies.filter((c) => c !== best && c.cost - best.cost < COPY_MARGIN).map((c) => ({ ...c, cost: c.cost - best.cost }));
    const from = homeAt;
    const at = index.wordAt(Math.max(0, to.offset - 1));
    const word = ref(at);
    const event: PositionEvent = {
      type: "position",
      v: EVENT_SCHEMA_VERSION,
      timeMs: lastFrame * (frameMs ?? 0),
      referenceVersion: index.version,
      expected: expectedFor(word),
      observed: [withSupport({ word, span: { start: ref(index.wordAt(to.origin)), end: word }, confidence: 1, cost: to.recentCost, per: 0 }, best.search.support(at))],
      state: "locked",
      relocated: { from: ref(from), to: ref(best.at), copy: true },
    };
    stepCosts.length = 0;
    excursion = null;
    startLocal({ offset: to.offset, length: 0, cost: 0, per: 0, votes: 0, path: [] });
    copies = others;
    homeAt = best.at;
    emittedSinceLock = true;
    return emit(event, (state) => quietTrace(state, "locked"));
  };

  /** refinements.passageHold: the lock on the place the reader left, once what they say now reads on from it. */
  const comeBack = (ph: DecodedPhoneme): PositionEvent | null => {
    const to = home ?? frozen;
    if (!passageHold || !to) return (returning = null);
    if (!returning || refOrder(returning.to, to) !== 0) returning = { to, search: createReturnSearch(index, wordOf(to), passage!.to), heard: [] };
    returning.heard.push(ph);
    if (returning.heard.length > WINDOW) returning.heard.shift();
    const back = returning.search.step(ph.p, local ? local.position().stepCost : STRAY_COST);
    if (!back || back.heard > returning.heard.length) return null;
    const run = returning.heard.slice(-back.heard);
    const text = run.map((h) => h.p).join("");
    const a = fitAt(back.offset, text);
    if (!a || a.start !== back.offset || a.per > maxPer) return null;
    const heardAt: HeardAt = (j) => run[j];
    const m: Match = { offset: a.start, length: a.end - a.start, cost: a.cost, per: a.per, votes: 0, path: a.path };
    const end = ref(lockWord(m, heardAt));
    const cost = m.cost / UNIT / text.length;
    const confidence = Math.max(0, 1 - m.per / maxPer) * Math.max(0, 1 - cost / maxCost);
    home = frozen = returning = excursion = null;
    forget();
    startLocal(m, heardAt);
    return emitMatch({
      type: "position",
      v: EVENT_SCHEMA_VERSION,
      timeMs: lastFrame * (frameMs ?? 0),
      referenceVersion: index.version,
      expected: end,
      observed: [{ word: end, span: { start: ref(firstWord(m)), end }, confidence, cost, per: m.per }],
      state: "locked",
    }, (from) => quietTrace(from, "locked"), m);
  };

  /** Word `wi` is its ayah's first spoken word. */
  const opensAyah = (wi: number) => spoken(ayahStartOf(wi)) === wi;
  /** refinements.consonantConfirm: the consonants of word `wi`, a doubled one once (as the local search counts them). */
  const consonantsOf = (wi: number) => {
    const w = index.words[wi];
    let n = 0;
    for (let k = w.start; k < w.end; k++) if (CONSONANTS.has(index.phonemes[k]) && (k === w.start || index.phonemes[k - 1] !== index.phonemes[k])) n++;
    return n;
  };
  /**
   * refinements.consonantConfirm: the run's word `wi`, entered on weak evidence, has fewer than `CONFIRM_CONSONANTS` of
   * its consonants heard as written, and what was heard of it fits another word's opening as well (`fitsElsewhere`).
   */
  const unconfirmed = (wi: number, pos: LocalPosition) =>
    consonantConfirm && weakEntry && pos.consonantMatches < Math.min(CONFIRM_CONSONANTS, consonantsOf(wi)) && wordHeard.word === wi &&
    fitsElsewhere(wi, wordHeard.heard, false);
  /**
   * refinements.rivalHold: what was heard in word `wi`, not all as written, fits another word's opening in the window
   * as well (`fitsElsewhere`), and fewer than `RIVAL_MATCHES` of its phonemes (all of a shorter word's) were heard as
   * written.
   */
  const contested = (wi: number, pos: LocalPosition) =>
    rivalHold && pos.wordMatches < Math.min(RIVAL_MATCHES, index.words[wi].end - index.words[wi].start) && wordHeard.word === wi &&
    fitsElsewhere(wi, wordHeard.heard, true);

  const localReportSupport = (wi: number): WordSupport | undefined => {
    const support = local?.support(wi);
    if (support || !openingContest || wi < declaredFirst || wi > openingContest.shows) return support;
    // A local restart can start after the word the contest lets us show. Use the contest's own
    // alignment. It can establish zero coverage if it never aligned a phoneme to that word.
    const fit = fitAt(declaredOffset, openingContest.text);
    return fit ? supportFromPath(fit.path, fit.start, wi) : undefined;
  };

  /** Reuse only the selected path for the same run. A restart can visit the same word with different evidence. */
  const refreshedSupport = (candidate: PositionCandidate): WordSupport | undefined => {
    if (!local || refOrder(candidate.span.start, ref(index.wordAt(local.position().origin))) !== 0) return undefined;
    const support = localReportSupport(wordOf(candidate.word));
    if (support && (support.matched !== candidate.support?.matched || support.covered !== candidate.support?.covered)) return support;
    return undefined;
  };
  const refreshPositionSupport = (event: PositionEvent): PositionEvent => {
    if (event.state !== "locked") return event;
    const [candidate, ...others] = event.observed;
    const support = refreshedSupport(candidate);
    return support ? { ...event, observed: [withSupport(candidate, support), ...others] } : event;
  };

  /** The local search's position as an event, or null when its word and run start haven't changed. */
  const localEvent = (shortlist: TraceCandidate[]): PositionEvent | null => {
    const pos = local!.position();
    const at = index.wordAt(pos.offset - 1);
    // refinements.declaredStart: while the take's speech may still be another ayah's opening, the declared opening's
    // words show only as far as every rival in play shares them.
    const shown = Math.min(at, openingContest ? openingContest.shows : Infinity);
    const word = ref(shown);
    const length = pos.offset - pos.origin;
    const per = length ? pos.edits / length : 0;
    const confidence = Math.max(0, 1 - per / maxPer) * Math.max(0, 1 - pos.recentCost / maxCost);
    const candidate: PositionCandidate = { word, span: { start: ref(index.wordAt(pos.origin)), end: word }, confidence, cost: pos.recentCost, per };
    const prev = last!.observed[0];
    if (last!.state === "locked" && JSON.stringify([prev.word, prev.span.start]) === JSON.stringify([word, candidate.span.start])) return null;
    const newRun = JSON.stringify(prev.span.start) !== JSON.stringify(candidate.span.start);
    // A weak local search jumps around chasing evidence that may belong elsewhere; only its current run may advance. So
    // too while near rivals hold the take's opening contest open (refinements.declaredMove): the speech is one of theirs.
    if ((weak || openingContest?.held) && newRun) return null;
    // A skip or restart shows once its landing fits: at a jump's onset, local skips chase audio that belongs elsewhere.
    if (newRun && stepCosts.length >= CONFIRM && stepCosts.slice(-CONFIRM).reduce((a, b) => a + b, 0) / CONFIRM > CONFIRM_COST) return null;
    if (at !== runWord) {
      runWord = at;
      // refinements.consonantConfirm: one of the run's last `CONFIRM` phonemes, this word's first among them, was not
      // heard as written (or may be a breath).
      weakEntry = consonantConfirm && (breath || pos.stepCost > 0 || stepCosts.some((c) => c > 0));
    }
    const later = !newRun && last!.state === "locked" && shown === at && refOrder(word, prev.word) > 0;
    let observed = candidate;
    // refinements.consonantConfirm, refinements.rivalHold: a later word of the run that is not an ayah's first word
    // waits for its own evidence while the search is still inside it. Meanwhile the word before it, if the run has gone
    // past it without showing it and heard it as a visit counts a word read (`ADVANCE_MATCHES`), shows on its own: no
    // word that was heard is kept dark, and none shows with the next one. A word the path left out whole stays dark.
    if (later && !opensAyah(at) && pos.offset < index.words[at].end && (unconfirmed(at, pos) || contested(at, pos))) {
      const before = spokenStep(at, -1);
      if (before < 0 || refOrder(ref(before), prev.word) <= 0) return null;
      if (pos.previousMatches < Math.min(ADVANCE_MATCHES, index.words[before].end - index.words[before].start)) return null;
      observed = { ...candidate, word: ref(before), span: { ...candidate.span, end: ref(before) } };
    }
    const previousSupport = last!.state === "locked" && !newRun && refOrder(observed.word, prev.word) > 0
      ? refreshedSupport(prev)
      : undefined;
    const event: PositionEvent = {
      type: "position",
      v: EVENT_SCHEMA_VERSION,
      timeMs: lastFrame * (frameMs ?? 0),
      referenceVersion: index.version,
      expected: expectedFor(observed.word),
      observed: [withSupport(observed, localReportSupport(wordOf(observed.word)))],
      state: "locked",
      ...(previousSupport && { previousWordSupport: { word: prev.word, support: previousSupport } }),
    };
    emittedSinceLock = true;
    return emit(event, (from) => quietTrace(from, "locked", shortlist));
  };

  /**
   * Global search over the latest phonemes, until it locks somewhere. While `holding`, the anchor stays locked:
   * non-locked assessments are not emitted. A lock off the anchor emits `lost` and then the new place; a lock on
   * the same passage emits only that lock, so tokens heard in the gap stay in the checker's window.
   */
  const reacquire = (): PositionEvent[] => {
    keepLast(WINDOW);
    if (phraseList.length) collapseRepeat();
    const a = assessOutsidePhrases();
    // After a basmala ends a surah, the next surah is the expected continuation: its opening on top is enough.
    // Al-Fatiha excepted: in prayer any surah follows it.
    if (!a.lock && afterBasmala && afterBasmala.from.surah !== 1 && a.top) {
      const first = index.words[firstWord(a.top)];
      if (first.surah === afterBasmala.from.surah + 1 && first.ayah === 1) {
        a.lock = a.top;
        const c = toCandidate(a.top, a.event.observed[0]?.confidence ?? 0);
        a.event = { ...a.event, state: "locked", observed: [c], expected: c.word };
      }
    }
    if (a.lock) {
      const anchorWord = holding?.observed[0]?.word;
      const dest = a.event.observed[0]?.word;
      const release = !!(holding && anchorWord && dest && !nearWord(anchorWord, dest));
      const anchorWi = anchorWord ? index.words.findIndex((w) => w.surah === anchorWord.surah && w.ayah === anchorWord.ayah && w.word === anchorWord.word) : -1;
      // A lookalike of the anchor plus one inserted word has not earned the move. Keep searching.
      if (!(release && anchorWi >= 0 && !relocationCommits(a.lock, anchorWi))) {
        if (memorization && afterBasmala) {
          const first = index.words[firstWord(a.lock)];
          if (!(first.surah === afterBasmala.from.surah + 1 && first.ayah === 1)) frozen ??= steady;
        }
        afterBasmala = null;
        const released = release ? [lostEvent(a.event.timeMs, (from) => quietTrace(from, "lost"))] : [];
        const fromWi = anchorWi >= 0 ? anchorWi : -1;
        const rebind = fromWi >= 0 ? takeJump(fromWi, a.lock) : null;
        startLocal(a.lock);
        return [...released, ...(rebind ? [rebind] : []), emitMatch({ ...a.event, expected: expectedFor(a.event.observed[0].word) }, a.trace, a.lock)];
      }
    }
    // Between surahs the last position stays on screen, unless nothing locks for a while.
    if (afterBasmala && ++afterBasmala.held < WINDOW) return [];
    // Junk that fits nowhere would otherwise favour passages with text before the recited phrase to absorb it.
    if (a.event.state === "lost") keepLast(LOOKBACK);
    if (holding) {
      return unchanged(holding) ? [] : [emit(holding, (from) => quietTrace(from, "locked"))];
    }
    const event = { ...a.event, expected: expectedWhileLost() };
    return unchanged(event) ? [] : [emit(event, a.trace)];
  };

  /**
   * Phoneme by phoneme after the first lock. Local tracking emits one event per change of word or run start. When its
   * fit degrades, global search over the latest phonemes runs alongside: a distant global lock that holds for
   * `jumpPhonemes` commits a jump, and nothing fitting anywhere for long enough holds the anchor while the search
   * continues. `lost` is emitted when that search locks off the anchor, or when the session ends still there.
   */
  const follow = (evidence: PhonemeEvidence): EngineEvent[] => {
    const events: EngineEvent[] = [];
    for (const ph of evidence.phonemes) {
      const onset = heardEnd >= 0 && isPause(heardEnd, ph.start);
      observe(ph);
      // refinements.declaredMove: after a move, the first onset after a pause is judged again against the declared
      // opening and its rivals (`rejudge`); so is the onset after a pause while near rivals hold the contest open.
      if (onset && (rejudge === "after" || (openingContest?.held && declaredMove))) {
        if (openingContest?.held) openingContest = null;
        rejudge = "on";
        opening = "";
        openingFrames = [];
        onsets = [];
        onsetFits = [];
        openingEnd = -1;
      }
      // refinements.declaredStart: the reciter started another ayah that opens like the declared one: the lock on the
      // declared opening is let go, and global search finds where they are; or, when that ayah is near the passage
      // (refinements.declaredMove), the lock moves there on the speech since the onset.
      if (openingContest) {
        const contest = openingContest;
        const rival = hearContest(ph);
        if (!openingContest) local?.endSupportHistory();
        if (rival !== null) {
          local = null;
          weak = false;
          pending = null;
          reacquiring = true;
          const moved = rival >= 0 ? rivalLock(rival, contest) : null;
          if (moved) {
            events.push(moved);
            continue;
          }
        }
      }
      if (rejudge === "on" && local) {
        const moved = rejudgeOnset(ph);
        if (moved) {
          events.push(moved);
          continue;
        }
      }
      if (!local) {
        const back = comeBack(ph);
        if (back) {
          events.push(back);
          continue;
        }
        const heardPhrase = hear(ph.p, null, NaN);
        if (heardPhrase) {
          forget();
          dropLast(heardPhrase.length);
          if (heardPhrase.name === "basmala") surahStart = true;
          if (heardPhrase.name === "takbir") fatihaNext = true;
          continue;
        }
        const positions = reacquire();
        events.push(...(holding ? positions.map(freeRun) : positions));
        continue;
      }
      const before = local.save();
      local.step(ph.p);
      const back = comeBack(ph);
      if (back) {
        events.push(back);
        continue;
      }
      if (consonantConfirm || rivalHold) {
        const w = index.wordAt(Math.max(0, local.position().offset - 1));
        wordHeard = w === wordHeard.word ? { word: w, heard: wordHeard.heard + ph.p } : { word: w, heard: ph.p };
      }
      stepCosts.push(local.position().stepCost);
      if (stepCosts.length > CONFIRM) stepCosts.shift();
      const heardPhrase = hear(ph.p, before, local.position().stepCost);
      if (heardPhrase) {
        const from = heardCost.length - heardPhrase.length;
        const cost = heardCost.slice(from).reduce((a, b) => a + b, 0) / heardPhrase.length;
        if (cost >= PHRASE_LOCAL_COST) {
          // Not Quran text where we are: rewind the local search to before the phrase, as if it was never heard.
          if (heardPhrase.name === "basmala") {
            // A surah starts, not necessarily the next one: hand over to global search, favouring openings.
            afterBasmala = { from: last!.observed[0].word, held: 0 };
            if (memorization) steady = last!.expected;
            local = null;
            reacquiring = true;
            surahStart = true;
            forget();
            keepLast(0);
            continue;
          }
          local.restore(heardState[from]);
          copies = [];
          wordHeard = { word: -1, heard: "" };
          if (heardPhrase.name === "takbir") fatihaNext = true;
          afterPhrase = true;
          forget();
          // The phrase is a boundary: global search restarts after it.
          keepLast(0);
          const e = localEvent([]);
          if (e) events.push(e);
          continue;
        }
      }
      const pos = local.position();
      const relocated = considerCopies(ph.p, pos) ?? considerTwin(ph.p, pos);
      if (relocated) {
        events.push(relocated);
        continue;
      }
      if (!weak && pos.recentCost > WEAK_COST) {
        weak = true;
        steady = expectedHistory[0] ?? last!.expected;
      } else if (weak && pos.recentCost <= WEAK_COST) {
        weak = false;
        pending = null;
        afterPhrase = false;
      }
      let shortlist: TraceCandidate[] = [];
      if (!weak) keepLast(LOOKBACK);
      else {
        keepLast(WINDOW);
        const a = assessOutsidePhrases();
        if (options.trace) shortlist = a.trace(null).shortlist;
        if (a.lock && !near(a.lock, pos.offset)) {
          pending = { m: a.lock, held: pending && sameLocation(pending.m, a.lock) ? pending.held + 1 : 1 };
        } else pending = null;
        if (pending && pending.held >= (afterPhrase ? 1 : jumpPhonemes) && relocationCommits(pending.m, index.wordAt(Math.max(0, pos.offset - 1)))) {
          if (memorization) frozen ??= steady;
          const fromWi = index.wordAt(Math.max(0, pos.offset - 1));
          const rebind = takeJump(fromWi, pending.m);
          if (rebind) events.push(rebind);
          startLocal(pending.m);
        } else if (!pending && a.event.state === "lost" && pos.recentCost > maxCost && observed.length >= LOST_AFTER) {
          // Nothing has committed elsewhere. Keep this anchor until the search locks off it, or the session ends.
          events.push(freeRun(beginHold()));
          continue;
        }
      }
      const e = localEvent(shortlist);
      if (e) events.push(e);
      expectedHistory.push(last!.expected);
      if (expectedHistory.length > WEAK_LAG) expectedHistory.shift();
    }
    return events;
  };

  /**
   * Trim older phonemes and their posterior rows before evaluation.
   */
  const trimHistory = () => {
    if (phraseCut) {
      if (!everLocked) onsetCut += phraseCut;
      keepLast(observed.length - phraseCut);
      phraseCut = 0;
    }
    if (basmalaHeard) surahStart = true;
    if (takbirHeard) fatihaNext = true;
    const keep = last?.state === "lost" ? LOOKBACK : MAX_HISTORY;
    if (observed.length <= keep) return;
    keepLast(keep);
    if (observedFrames.length) posteriors?.dropBefore(observedFrames[0].start);
  };

  /**
   * Leading junk (a takbir, a cough) costs every candidate the same insertions, which can hold a stream in
   * `acquiring` long after the recitation itself is clear. So when the history doesn't lock, try its latest phonemes.
   */
  const evaluateSuffix = (fresh: number): PositionEvent[] => {
    const keep = Math.max(WINDOW, fresh);
    if (observed.length <= keep) return [];
    const saved = { observed, observedConf, frames: [...observedFrames] };
    keepLast(keep);
    const a = assessOutsidePhrases();
    if (a.lock) {
      lockedOn = a.lock;
      if (!everLocked && longestSpanAt(allSpans, lastWord(a.lock)) !== null) arm = true;
      return [emitMatch(a.event, a.trace, a.lock)];
    }
    observed = saved.observed;
    observedConf = saved.observedConf;
    observedFrames.splice(0, observedFrames.length, ...saved.frames);
    return [];
  };

  /** One acquisition step: a push's phonemes, or one `acquireMs` cell's, searched globally. */
  const acquire = (phonemes: DecodedPhoneme[]): EngineEvent[] => {
    trimHistory();
    for (const ph of phonemes) {
      observe(ph);
      const heardPhrase = hear(ph.p, null, NaN);
      if (heardPhrase) {
        forget();
        phraseCut = observed.length;
        basmalaHeard ||= heardPhrase.name === "basmala";
        takbirHeard ||= heardPhrase.name === "takbir";
      }
    }
    if (pushes++ > 0 && phraseList.length) collapseRepeat();
    const events: EngineEvent[] = evaluate(false);
    if (!lockedOn) events.push(...evaluateSuffix(phonemes.length));
    if (lockedOn) {
      lockEvent = events.at(-1) as PositionEvent;
      const others = tied;
      const lockAt = lastWord(lockedOn);
      startLocal(lockedOn);
      homeAt = lockAt;
      copies = others.map((m) => ({ search: createLocalSearch(index, { offset: m.offset + m.length, origin: m.offset, edits: Math.round(m.per * m.length) }), cost: 0, at: lastWord(m) }));
      posteriors = null;
    }
    return events;
  };

  const endLocal = (): PositionEvent[] => {
    const timeMs = lastFrame * (frameMs ?? 0);
    // The search never committed. The anchor was held; give it up now.
    if (holding) {
      holding = null;
      return [freeRun(lostEvent(timeMs, (from) => quietTrace(from, "lost")))];
    }
    const event = settled(local && !emittedSinceLock ? lockEvent! : last!);
    const final = freeRun({ ...refreshPositionSupport(event), timeMs });
    // Nothing followed the lock: its event, with the global search's trace, is still the answer.
    if (local && !emittedSinceLock) {
      return [final.trace ? { ...final, trace: { ...final.trace, transition: { from: "locked", to: "locked" } } } : final];
    }
    return [options.trace ? { ...final, trace: quietTrace(final.state, final.state) } : final];
  };

  /** Phonemes of the current acquisition cell, held until a phoneme from a later cell shows the cell is complete. */
  let cell: DecodedPhoneme[] = [];
  let cellAt = 0;

  /** refinements.declaredStart: phoneme offset of the declared passage's first word, or -1 when the rule does not apply. */
  const declaredOffset = (() => {
    const p = options.passage?.from;
    if (!declaredStart || !p) return -1;
    const w = index.words.find((x) => x.surah === p.surah && x.ayah === p.ayah && x.word === p.word);
    return w && w.end > w.start ? w.start : -1;
  })();
  /** Phrases a reciter may say before the passage; a passage that opens al-Fatiha opens with the basmala itself. */
  const openingPhrases = declaredOffset === fatihaAyah1 ? phraseList.filter((ph) => ph.name !== "basmala") : phraseList;
  /** The longest of those phrases: a finished phrase can set at most this much speech aside. */
  const longestPhrase = Math.max(0, ...openingPhrases.map((ph) => ph.p.length));
  /** refinements.declaredStart: the opening of the declared passage's first ayah, which is no rival of its own. */
  const declaredAyah = (() => {
    const p = options.passage?.from;
    if (declaredOffset < 0 || !p) return -1;
    return index.words.find((x) => x.surah === p.surah && x.ayah === p.ayah && x.end > x.start)?.start ?? -1;
  })();
  /** refinements.declaredStart: the declared opening's first spoken word, or -1. */
  const declaredFirst = declaredOffset < 0 ? -1 : index.wordAt(declaredOffset);
  /**
   * refinements.declaredStart: the phonemes the declared opening locks on (`DECLARED_MIN`, or its whole first word when
   * that is shorter, never fewer than `CONFIRM`).
   */
  const declaredFloor = declaredFirst < 0 ? DECLARED_MIN
    : Math.max(CONFIRM, Math.min(DECLARED_MIN, index.words[declaredFirst].end - index.words[declaredFirst].start));
  /**
   * refinements.declaredStart: after a lock on the declared opening while rivals are in play (`contestLimit`), the fits
   * and the speech since its onset, grown with each phoneme heard; null otherwise. While it lasts, the declared
   * opening's words show only as far as every rival in play shares them (`shows`). It ends when no rival is in play
   * (the declared opening was said), when the speech has fitted both as far as a fit reads (`FIT_REACH`: the same
   * text, and the order the reciter was asked for decides), or when another lock is made. When the speech no longer
   * fits the declared opening as a landing must, or a rival fits it better by an edit, the reciter started that other
   * ayah: the lock is let go and the tracker's search finds them, as after any wrong lock.
   */
  let openingContest: OpeningContest | null = null;
  /**
   * refinements.declaredMove: after a move, `"after"` until the first onset after a pause, `"on"` while that onset is
   * judged again (`rejudgeOnset`); null otherwise.
   */
  let rejudge: "after" | "on" | null = null;
  /** refinements.declaredMove: the run the last move started, from its first word to the word it locked on. */
  let moved = { start: -1, word: -1 };
  /**
   * refinements.declaredStart: the take's opening contest hears phoneme `ph`. Null while the lock holds; when it is to be
   * let go, the offset of the rival opening the reciter is saying, if the lock is to move there (`declaredMove`: a
   * rival near the passage, `nearDeclared`), else -1: global search finds them.
   */
  const hearContest = (ph: DecodedPhoneme): number | null => {
    const c = openingContest!;
    c.text += ph.p;
    for (let i = 0; i < ph.p.length; i++) c.frames.push({ start: ph.start, end: ph.end, conf: ph.conf });
    const n = c.text.length;
    const grow: Grow = (fit, bar = Infinity) => {
      for (let cost = fit.cost(); fit.heard < n; cost = fit.cost()) {
        if (cost === null || cost >= bar) return cost;
        fit.push(c.text[fit.heard]);
      }
      return fit.cost();
    };
    const cost = grow(c.fits.declared);
    const fails = cost === null || cost / UNIT / n > CONFIRM_COST;
    // With declaredMove, a declared opening that no longer fits still yields to a near rival that fits as a landing must.
    const rival = !fails ? rivalAhead(c.fits, grow, cost, c.text)
      : declaredMove ? rivalAhead(c.fits, grow, Math.min(cost ?? Infinity, CONFIRM_COST * UNIT * n + minSeparation * UNIT), c.text) : -1;
    // Near rivals that fit alike: the contest stays open, the declared words shown as far as they all share them.
    c.held = rival === HELD;
    if (c.held) return null;
    if (fails || rival >= 0) {
      openingContest = null;
      return declaredMove && rival >= 0 && nearDeclared(rival) ? rival : -1;
    }
    const shared = n >= FIT_REACH ? Infinity : contestLimit(c.fits, grow, cost, c.text, -1);
    if (shared === Infinity) openingContest = null;
    else c.shows = Math.max(c.shows, declaredWord(shared - 1));
    return null;
  };
  /** The reference span a fit of an opening at `offset` reads (as `fitAt`). */
  const reachEnd = (offset: number) => Math.min(index.phonemes.length, offset + FIT_REACH);
  /**
   * refinements.declaredStart: a word as written, without the marks the mushaf's orthography adds to it (the tatweel,
   * the madd sign, the small high and low letters and the pause signs), with the dagger alif written as an alif: so
   * تَبَٰرَكَ and تَبَارَكَ, or ٱلَّذِىٓ before a hamza and ٱلَّذِى, are one word. An index without the text compares
   * phonemes alone.
   */
  const writtenAs = (wi: number) => index.wordText?.[wi]?.replace(/[\u0640\u0653\u06D6-\u06ED]/g, "").replace(/\u0670/g, "\u0627");
  const soundsOf = (wi: number) => index.phonemes.slice(index.words[wi].start, index.words[wi].end);
  /** refinements.declaredStart: how many of the declared opening's first words each rival opening shares, by offset. */
  const sharedWords = new Map<number, number>();
  /**
   * refinements.declaredStart: how many of the declared opening's first spoken words the ayah opening at `offset`
   * shares with it, as far as a fit reads (`FIT_REACH`): word for word, the same word as written (`writtenAs`) or the
   * same sounds; or the same sounds split into other words, ending together at a word's end (وَإِن مَّا and وَإِمَّا).
   * 0 when their first words differ.
   */
  const sharedWith = (offset: number): number => {
    let n = sharedWords.get(offset);
    if (n !== undefined) return n;
    const reach = reachEnd(declaredOffset);
    n = 0;
    for (let a = declaredFirst, b = index.wordAt(offset); a >= 0 && b >= 0 && index.words[a].start < reach; a = spokenStep(a, 1), b = spokenStep(b, 1)) {
      const text = writtenAs(a);
      if ((text === undefined || text !== writtenAs(b)) && soundsOf(a) !== soundsOf(b)) break;
      n++;
    }
    let ours = "";
    let theirs = "";
    for (let a = declaredFirst, b = index.wordAt(offset), k = 0; a >= 0 && index.words[a].start < reach;) {
      if (ours.length <= theirs.length) {
        ours += soundsOf(a);
        a = spokenStep(a, 1);
        k++;
      } else if (b >= 0) {
        theirs += soundsOf(b);
        b = spokenStep(b, 1);
      } else break;
      const length = Math.min(ours.length, theirs.length);
      if (ours.slice(0, length) !== theirs.slice(0, length)) break;
      if (ours.length === theirs.length) n = Math.max(n, k);
    }
    sharedWords.set(offset, n);
    return n;
  };
  /** refinements.declaredStart: the declared opening's spoken word `k` words after its first (its first for k <= 0). */
  const declaredWord = (k: number) => {
    let wi = declaredFirst;
    for (let i = 0; i < k && spokenStep(wi, 1) >= 0; i++) wi = spokenStep(wi, 1);
    return wi;
  };
  /**
   * refinements.declaredStart: the fewest of the declared opening's words that a rival in play shares with it
   * (`sharedWith`), or Infinity when no rival is in play. A rival is in play while its fit of an onset's speech `text`
   * is less than `DISTINCT` worse than the declared opening's fit (cost `cost`), or better. Every ayah's opening in the
   * mushaf is a rival (`ayahOpenings`): `fitBounds` finds the ones whose fit of the speech may come within the bar,
   * cheapest first, and each that shares fewer words than the fewest so far is then fitted as the declared opening is.
   * It stops at the first one in play that shares `floor` words or fewer. With `declaredLeadIn`, every word of the
   * lead-in tail inside its ayah (`leadStarts`) is a rival too, fitted from its first phoneme as an opening is, that
   * shares no word: the declared ayah is the one next in order only to an ayah that opens alike, while a reciter who
   * leads in says the tail's words first.
   *
   * Half an edit, not the commit margin global search needs for its own lock (30/n edits, six at the five phonemes a
   * declared lock needs at least): the passage is declared, so its opening needs only to fit the speech better than any
   * other ayah the reciter may be starting at, not to stand out from the whole Qur'an. A fit's cost only grows as it
   * hears more, so a rival whose fit of part of the speech already reaches the bar is grown no further.
   */
  const contestLimit = (fits: OnsetFits, grow: Grow, cost: number, text: string, floor: number): number => {
    const bar = cost + DISTINCT;
    let fewest = Infinity;
    const inPlay = (start: number, shared: number) => {
      if (start === declaredAyah || shared >= fewest) return false;
      const rival = grow(rivalFit(fits, start), bar);
      if (rival === null || rival >= bar) return false;
      fewest = shared;
      return fewest <= floor;
    };
    for (const { start } of fitBounds(index.phonemes, ayahOpenings(index), reachEnd, text, bar)) if (inPlay(start, sharedWith(start))) return fewest;
    for (const start of leadStarts) if (inPlay(start, 0)) return fewest;
    return fewest;
  };
  /** refinements.declaredStart: an onset's fit of the rival opening at `start`, made the first time it is sought. */
  const rivalFit = (fits: OnsetFits, start: number) => {
    let fit = fits.rivals.get(start);
    if (!fit) fits.rivals.set(start, (fit = growingFit(index.phonemes, start, reachEnd(start))));
    return fit;
  };
  /**
   * refinements.declaredStart: the lead-in tail: the declared ayah's spoken words before the declared word, and every
   * spoken word of the `LEAD_AYAHS` ayahs before it, as word indices (`from` to the declared word), or null. A reciter
   * may begin a little before the passage, reading into it.
   */
  const leadTail = (() => {
    if (declaredFirst < 0) return null;
    const d = index.words[declaredFirst];
    let from = declaredFirst;
    let ayahs = 0;
    let ayah = `${d.surah}:${d.ayah}`;
    for (let wi = declaredFirst - 1; wi >= 0; wi--) {
      const w = index.words[wi];
      if (w.end <= w.start) continue;
      const at = `${w.surah}:${w.ayah}`;
      if (at !== ayah && ++ayahs > LEAD_AYAHS) break;
      ayah = at;
      from = wi;
    }
    return { from, to: declaredFirst };
  })();
  /**
   * refinements.declaredLeadIn: the first phoneme of every word of the lead-in tail (`leadTail`) inside its ayah: rivals
   * of the declared opening besides the ayah openings, which are rivals already.
   */
  const leadStarts: number[] = [];
  if (declaredLeadIn && leadTail) {
    for (let wi = leadTail.from; wi < leadTail.to; wi++) if (index.words[wi].end > index.words[wi].start && !opensAyah(wi)) leadStarts.push(index.words[wi].start);
  }
  /**
   * refinements.declaredMove: the last word of the passage's surroundings: `NEAR_AYAHS` ayahs past the passage's last
   * ayah, in its surah.
   */
  const nearEnd = (() => {
    const to = options.passage?.to;
    if (!declaredMove || !to) return -1;
    let end = index.words.findIndex((w) => w.surah === to.surah && w.ayah === to.ayah && w.word === to.word);
    if (end < 0) return -1;
    while (end + 1 < index.words.length && index.words[end + 1].surah === to.surah && index.words[end + 1].ayah <= to.ayah + NEAR_AYAHS) end++;
    return end;
  })();
  /**
   * refinements.declaredMove: the rival opening at phoneme offset `offset` is near the passage: from the lead-in tail
   * (`leadTail`) to `NEAR_AYAHS` ayahs past the passage's end (`nearEnd`).
   */
  const nearDeclared = (offset: number) => {
    const wi = index.wordAt(offset);
    return !!leadTail && wi >= leadTail.from && wi <= nearEnd;
  };
  /**
   * refinements.declaredStart: another ayah's opening (or, with `declaredLeadIn`, a word of the lead-in tail) fits the
   * onset's speech `text` better than the declared opening's fit (`cost`) by at least an edit: the reciter is saying
   * that ayah. Gives its offset, or -1 for none. With `declaredMove`, a rival near the passage (`nearDeclared`) when
   * there is one, once it stands apart: the one near rival within `DISTINCT` of the best. While two or more fit alike,
   * the speech has not told them apart, and the order of the mushaf does not tell which one the reciter is saying (a
   * lead-in from before the passage, or a later start, opens alike): `HELD`, the contest stays open. Past what a fit
   * reads (`FIT_REACH`), the last before the declared ayah, else the first after it.
   */
  const rivalAhead = (fits: OnsetFits, grow: Grow, cost: number, text: string): number => {
    const bar = cost - minSeparation * UNIT;
    if (bar <= 0) return -1;
    let found = -1;
    const near: { start: number; cost: number }[] = [];
    const ahead = (start: number) => {
      if (start === declaredAyah) return false;
      const rival = grow(rivalFit(fits, start), bar);
      if (rival === null || rival >= bar) return false;
      if (!declaredMove) return true;
      if (found < 0) found = start;
      if (nearDeclared(start)) near.push({ start, cost: rival });
      return false;
    };
    for (const { start } of fitBounds(index.phonemes, ayahOpenings(index), reachEnd, text, bar)) if (ahead(start)) return start;
    for (const start of leadStarts) if (ahead(start)) return start;
    if (!near.length) return found;
    const best = Math.min(...near.map((r) => r.cost));
    const alike = near.filter((r) => r.cost < best + DISTINCT).map((r) => r.start);
    if (alike.length === 1) return alike[0];
    if (text.length < FIT_REACH) return HELD;
    const before = alike.filter((start) => start < declaredOffset);
    return before.length ? Math.max(...before) : Math.min(...alike);
  };
  /**
   * refinements.declaredStart: phonemes heard before the first lock, from the oldest onset that can still fit the opening,
   * with their frames; and where each onset (the take's first phoneme, or the first after a pause) begins in them.
   */
  let opening = "";
  let openingFrames: { start: number; end: number; conf: number }[] = [];
  let onsets: number[] = [];
  /**
   * refinements.declaredStart: for each onset, the fits its speech (leading phrases set aside, from `cut`) grows a phoneme at
   * a time: the declared opening, each phrase, and each rival opening tried so far. They start over when the leading
   * phrases set aside change.
   */
  /**
   * Grows a fit with the onset's speech and gives its cost, stopping early once the cost reaches `bar`: the cost of
   * all the speech is then at least that.
   */
  type Grow = (fit: ReturnType<typeof growingFit>, bar?: number) => number | null;
  interface OnsetFits {
    cut: number;
    declared: ReturnType<typeof growingFit>;
    phrases: ReturnType<typeof growingFit>[];
    rivals: Map<number, ReturnType<typeof growingFit>>;
    /** The speech before the next onset is not the opening (decided once that onset exists). */
    other?: boolean;
  }
  let onsetFits: (OnsetFits | undefined)[] = [];
  /** refinements.declaredStart: an onset's fits and its speech, while rivals are in play. */
  interface OpeningContest {
    fits: OnsetFits;
    text: string;
    /** The frames each phoneme of `text` was heard in, with its confidence. */
    frames: { start: number; end: number; conf: number }[];
    /** The last of the declared opening's words that may show: as far as every rival in play shares them. */
    shows: number;
    /** The words the page showed since the lock (refinements.declaredMove): a move withdraws only these. */
    lit: Set<number>;
    /** Near rivals fit the speech alike (refinements.declaredMove): the contest is held open. */
    held: boolean;
  }
  /** The end frame of the latest phoneme heard before the first lock, for the pause test. */
  let openingEnd = -1;
  /** Fits the declared opening from its first phoneme, strictly, with the speech `text`. */
  const fitAt = (offset: number, text: string) =>
    alignSubstring(index.phonemes, offset, reachEnd(offset), text, (o) => o === offset, { strictStart: true });
  /**
   * refinements.declaredStart: the declared opening, once the speech from some onset (leading phrases set aside) fits it from
   * its first phoneme as a landing must (`CONFIRM_COST` per phoneme), no phrase still being said fits it as well, and
   * every rival opening in play shares at least its first word (`contestLimit`). Onsets are tried oldest first: the
   * most speech that fits.
   */
  const declaredLock = (): { m: Match; n: number; base: number; contest: OpeningContest | null } | null => {
    for (let k = 0; k < onsets.length; k++) {
      const said = opening.slice(onsets[k]);
      const cut = leadingPhrases(said, openingPhrases);
      const text = said.slice(cut);
      const n = text.length;
      if (n < declaredFloor || n > WINDOW) continue;
      // The onset's speech only grows while the leading phrases set aside stay the same.
      let fits = onsetFits[k];
      if (!fits || fits.cut !== cut) {
        fits = onsetFits[k] = {
          cut, rivals: new Map(),
          declared: growingFit(index.phonemes, declaredOffset, reachEnd(declaredOffset)),
          phrases: openingPhrases.map((phrase) => growingFit(phrase.p, 0, phrase.p.length)),
        };
      }
      const grow: Grow = (fit, bar = Infinity) => {
        for (let c = fit.cost(); fit.heard < n; c = fit.cost()) {
          if (c === null || c >= bar) return c;
          fit.push(text[fit.heard]);
        }
        return fit.cost();
      };
      // Speech said before a pause that does not fit the opening as a landing must (`DECLARED_MIN` phonemes or more) was
      // not the opening: if the reciter has begun it, they began after the pause, at an onset tried in its turn. Fitted
      // with it, that speech would count as insertions, and every rival within an edit of so poor a fit would be sought.
      if (k + 1 < onsets.length && fits.other === undefined) {
        const before = text.slice(0, Math.max(0, onsets[k + 1] - onsets[k] - cut));
        const lead = growingFit(index.phonemes, declaredOffset, reachEnd(declaredOffset));
        for (const p of before) lead.push(p);
        const c = lead.cost();
        fits.other = before.length >= DECLARED_MIN && (c === null || c / UNIT / before.length > CONFIRM_COST);
      }
      if (fits.other) continue;
      const cost = grow(fits.declared);
      if (cost === null || cost / UNIT / n > CONFIRM_COST) continue;
      if (fits.phrases.some((fit) => {
        const b = grow(fit);
        return b !== null && b <= cost;
      })) continue;
      // The whole alignment, for the path a lock reports: only once the speech is about to lock.
      const a = fitAt(declaredOffset, text);
      if (!a || a.start !== declaredOffset || a.per > maxPer) continue;
      // A rival in play whose first word differs: the first word is not yet told apart.
      const shared = contestLimit(fits, grow, cost, text, 0);
      if (shared === 0) continue;
      const contest = shared === Infinity ? null
        : { fits, text, frames: openingFrames.slice(onsets[k] + cut), shows: declaredWord(shared - 1), lit: new Set<number>(), held: false };
      return { m: { offset: a.start, length: a.end - a.start, cost: a.cost, per: a.per, votes: 0, path: a.path }, n, base: onsets[k] + cut, contest };
    }
    return null;
  };
  /**
   * refinements.declaredStart: one phoneme heard before the first lock. A pause before it opens a new onset. Onsets whose
   * speech (leading phrases set aside) can no longer fit within a window are dropped, with the speech before the
   * oldest one left, so the search before the first lock stays bounded however long the reciter speaks elsewhere.
   */
  const hearOpening = (ph: DecodedPhoneme) => {
    if (openingEnd < 0 || isPause(openingEnd, ph.start)) {
      onsets.push(opening.length);
      onsetFits.push(undefined);
    }
    openingEnd = ph.end;
    if (!onsets.length) return;
    opening += ph.p;
    for (let i = 0; i < ph.p.length; i++) openingFrames.push({ start: ph.start, end: ph.end, conf: ph.conf });
    while (onsets.length && opening.length - onsets[0] > WINDOW + longestPhrase) {
      onsets.shift();
      onsetFits.shift();
    }
    const keep = onsets[0] ?? opening.length;
    if (keep > 0) {
      opening = opening.slice(keep);
      openingFrames = openingFrames.slice(keep);
      onsets = onsets.map((o) => o - keep);
    }
  };
  /** refinements.declaredStart: lock on the declared opening, as an acquisition lock would, and hand over to local search. */
  const openingLock = ({ m, n, base, contest }: { m: Match; n: number; base: number; contest: OpeningContest | null }, midTake = false): PositionEvent => {
    const heardAt: HeardAt = (j) => openingFrames[base + j];
    let word = lockWord(m, heardAt);
    // The phoneme that told the declared opening apart may be the first of its next word: the lock shows the word that
    // was heard, and the next one shows as the local search hears it, so each shows as it is said.
    if (word > declaredFirst && word === lastWord(m) && lockEntry(m, heardAt).matches < ADVANCE_MATCHES && spokenStep(word, -1) >= firstWord(m)) {
      word = spokenStep(word, -1);
    }
    const shown = contest ? Math.min(word, contest.shows) : word;
    const end = ref(shown);
    const cost = m.cost / UNIT / n;
    const confidence = Math.max(0, 1 - m.per / maxPer) * Math.max(0, 1 - cost / maxCost);
    const event: PositionEvent = {
      type: "position",
      v: EVENT_SCHEMA_VERSION,
      timeMs: lastFrame * (frameMs ?? 0),
      referenceVersion: index.version,
      expected: expectedFor(end),
      observed: [withSupport({ word: end, span: { start: ref(firstWord(m)), end }, confidence, cost, per: m.per }, matchSupport(m, shown))],
      state: "locked",
    };
    if (longestSpanAt(allSpans, lastWord(m)) !== null) arm = true;
    hyps?.reset();
    const out = emit(event, (from) => quietTrace(from, "locked"));
    lockEvent = out;
    startLocal(m, heardAt, contest !== null);
    openingContest = contest;
    // What the lock put on the page, sent before the contest was the tracker's.
    if (contest) pageLit(contest, out);
    if (!midTake) {
      // The opening's phonemes never went through `observe`: the next phoneme's pause test is against the last of them.
      heardEnd = openingEnd;
      posteriors = null;
    }
    cell = [];
    opening = "";
    openingFrames = [];
    onsets = [];
    onsetFits = [];
    return out;
  };
  /**
   * refinements.declaredMove: the reciter is saying the rival opening at `offset`, near the passage, that the take's
   * opening `contest` let go for: lock there on the speech heard since the contest's onset, as `openingLock` locks the
   * declared opening, and hand over to local search. The lock names in `withdrawn` the declared words shown since the
   * declared lock that its run does not cover. Null when that speech does not fit the rival as a lock must: global
   * search finds the reciter, as after any wrong lock. The move withdraws only declared words the page showed, and the
   * first onset after a pause is judged again (`rejudgeOnset`).
   */
  const rivalLock = (offset: number, contest: OpeningContest): PositionEvent | null => {
    const { text, frames } = contest;
    const a = fitAt(offset, text);
    if (!a || a.start !== offset || a.per > maxPer) return null;
    const m: Match = { offset: a.start, length: a.end - a.start, cost: a.cost, per: a.per, votes: 0, path: a.path };
    const heardAt: HeardAt = (j) => frames[j];
    const word = lockWord(m, heardAt);
    const end = ref(word);
    const cost = m.cost / UNIT / text.length;
    const confidence = Math.max(0, 1 - m.per / maxPer) * Math.max(0, 1 - cost / maxCost);
    const withdrawn: WordRef[] = [];
    for (const wi of [...contest.lit].sort((a, b) => a - b)) {
      if (wi >= firstWord(m) && wi <= word) continue;
      withdrawn.push(ref(wi));
    }
    const event: PositionEvent = {
      type: "position",
      v: EVENT_SCHEMA_VERSION,
      timeMs: lastFrame * (frameMs ?? 0),
      referenceVersion: index.version,
      expected: expectedFor(end),
      observed: [withSupport({ word: end, span: { start: ref(firstWord(m)), end }, confidence, cost, per: m.per }, matchSupport(m, word))],
      state: "locked",
      ...(withdrawn.length && { withdrawn }),
    };
    const out = emit(event, (from) => quietTrace(from, "locked"));
    lockEvent = out;
    // The speech heard is the rival's: none of it is a phrase to set aside from the run that reads it.
    forget();
    startLocal(m, heardAt);
    rejudge = "after";
    moved = { start: firstWord(m), word };
    return out;
  };
  /**
   * refinements.declaredMove: a move is made on one onset's speech, so the first onset after a pause that follows it is
   * judged again against the declared opening and its rivals, as the take's first is (`hearOpening`, `declaredLock`),
   * while the local search goes on from the move. When the declared opening locks on that onset, the run shown does not
   * already cover its first word, and the run the move started has not read on in order into that speech (an ayah the
   * same as the declared one may follow the moved-to one: 109:5 after 109:4, with 109:3 declared), the lock goes there
   * (`openingLock`): the reciter's run lights the declared ayah from its first word. The look ends with that lock, with
   * any other, or once the onset's speech is longer than a lock reads (`WINDOW`).
   */
  const rejudgeOnset = (ph: DecodedPhoneme): PositionEvent | null => {
    hearOpening(ph);
    const lock = declaredLock();
    if (!lock && opening.length <= WINDOW) return null;
    rejudge = null;
    const shown = last?.state === "locked" ? last.observed[0] : undefined;
    const covers = !!shown && wordOf(shown.span.start) <= declaredFirst && wordOf(shown.word) >= declaredFirst;
    const readOn = !!shown && wordOf(shown.span.start) === moved.start && wordOf(shown.word) > moved.word;
    if (lock && !covers && !readOn) {
      local = null;
      weak = false;
      pending = null;
      return openingLock(lock, true);
    }
    opening = "";
    openingFrames = [];
    onsets = [];
    onsetFits = [];
    return null;
  };
  /** refinements.declaredMove: the words a locked page `event` shows join the contest's (`OpeningContest.lit`). */
  function pageLit(contest: OpeningContest, event: PositionEvent) {
    const c = event.state === "locked" ? event.observed[0] : undefined;
    if (!c) return;
    for (let wi = wordOf(c.span.start); wi >= 0 && wi <= wordOf(c.word); wi = spokenStep(wi, 1)) contest.lit.add(wi);
  }

  // Watermarks describe emission context. Keep them out of the tracker's history and deduplication.
  const stamp = (events: EngineEvent[]): EngineEvent[] => {
    if (!events.length || frameMs === null || audioFrame === undefined) return events;
    const audioMs = audioFrame * frameMs;
    return events.map(event => event.type === "position" ? { ...event, audioMs } : event);
  };
  return {
    awaitReturn(word) {
      home = word;
    },
    push: evidence => stamp(pushPhonemes(evidence)),
    end: () => stamp(endTake()),
  };

  function pushPhonemes(evidence: PhonemeEvidence): EngineEvent[] {
    validate(evidence);
    frameMs = evidence.frameMs;
    if (evidence.decodedTo !== undefined) audioFrame = Math.max(audioFrame ?? 0, evidence.decodedTo);
    if (evidence.posteriors) withPosteriors = true;
    else decodedOnly = true;
    if (local || reacquiring) return follow(evidence);
    if (evidence.posteriors) (posteriors ??= new PosteriorFrames(index.tokens.size)).append(evidence.posteriors);
    const opens = declaredOffset >= 0 && !everLocked;
    const events: EngineEvent[] = [];
    const phs = evidence.phonemes;
    // Phonemes in time order: the acquisition cells a phoneme closes are searched before the declared opening hears
    // it, so the events don't depend on how the caller chunks evidence.
    for (let i = 0; i < phs.length; i++) {
      if (options.acquireMs) {
        const at = Math.floor((phs[i].start * frameMs) / options.acquireMs);
        while (at > cellAt && !local) {
          events.push(...acquire(cell));
          cell = [];
          cellAt++;
        }
        if (local) return [...events, ...follow({ ...evidence, phonemes: phs.slice(i), posteriors: undefined })];
      }
      if (opens && !everLocked) {
        observeSpeech(phs[i]);
        hearOpening(phs[i]);
        const lock = declaredLock();
        if (lock) {
          lastFrame = Math.max(lastFrame, phs[i].end + 1);
          const event = openingLock(lock);
          return [...events, event, ...follow({ ...evidence, phonemes: phs.slice(i + 1), posteriors: undefined })];
        }
      }
      if (options.acquireMs) cell.push(phs[i]);
    }
    if (!options.acquireMs) return acquire(evidence.phonemes);
    const complete = evidence.decodedTo === undefined ? 0 : Math.floor((evidence.decodedTo * frameMs) / options.acquireMs);
    while (complete > cellAt && !local) {
      events.push(...acquire(cell));
      cell = [];
      cellAt++;
    }
    return events;
  }

  function endTake(): EngineEvent[] {
    if (!local && !reacquiring) {
      const events = cell.length ? acquire(cell) : [];
      cell = [];
      return [...events, ...(local ? endLocal() : evaluate(true).map(freeRun))];
    }
    return endLocal();
  }
}
