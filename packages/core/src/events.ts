import type { AlignmentOp } from "./align.js";

export const EVENT_SCHEMA_VERSION = 1;

export interface WordRef {
  surah: number;
  ayah: number;
  word: number;
}

export interface WordSpan {
  start: WordRef;
  end: WordRef;
}

/** Phonemes aligned to the named reference word, excluding insertions and deletions from coverage. */
export interface WordSupport {
  matched: number;
  covered: number;
  length: number;
}

export interface PositionCandidate {
  /** The most recently recited word. */
  word: WordRef;
  /** Words covered by the evidence so far; may cross ayahs. */
  span: WordSpan;
  confidence: number;
  /** Weighted alignment cost per observed phoneme, used only for ranking. 0 is an exact match. */
  cost: number;
  /** Unweighted phoneme error rate against the matched span, from the same alignment path. */
  per: number;
  /** Evidence so far for this candidate's word when its locked alignment is available. */
  support?: WordSupport;
  /** Set when a leading basmala was recited before the span; it is excluded from `span` and `per`. */
  prefix?: "basmala";
}

export type TrackerState = "acquiring" | "locked" | "ambiguous" | "lost";

export interface TraceCandidate {
  span: WordSpan;
  /** Half-open phoneme range in the reference index. */
  offset: number;
  length: number;
  votes: number;
  cost: number;
  per: number;
}

export interface TrackerTrace {
  shortlist: TraceCandidate[];
  transition: { from: TrackerState | null; to: TrackerState };
  /** Alignment of the observed phonemes against the top candidate; null without a candidate. */
  path: AlignmentOp[] | null;
  /** The top fitting candidate's confidence terms; null when nothing fits. `confidence = fit * separation`. */
  decision: { fit: number; separation: number; leadEdits: number; requiredEdits: number } | null;
}

export interface PositionEvent {
  type: "position";
  v: typeof EVENT_SCHEMA_VERSION;
  timeMs: number;
  /** Finalized decoder audio time, in ms, when its progress is available. Advances during silence. */
  audioMs?: number;
  /** End of the latest decoded speech phoneme in ms. Stays at the last speech during silence. */
  speechMs?: number;
  /** A hold report or a terminal settlement. The position can still carry updated word evidence. */
  freeRun?: true;
  referenceVersion: string;
  expected: WordRef | null;
  /** Ranked best first; deduplicated so each entry is a distinct location. */
  observed: PositionCandidate[];
  /** Updated alignment evidence for the preceding reported word as the same run moves past it. */
  previousWordSupport?: { word: WordRef; support: WordSupport };
  state: TrackerState;
  /**
   * Set on the locked event that starts a misfit hold. An open issue stays open only when its own edit makes the
   * heard words after it fit the anchor again; every other open issue ends `uncertain`, as on a lock drop. The
   * checker's window stays so tokens heard after this are still judged. `timeMs` is the held word's own time, not
   * the time the hold began.
   */
  hold?: "start";
  /**
   * A slot-differing parallel span resolved. `from` and `to` are the member span starts. Equal means the
   * continuation confirmed the locked copy, and held slot accusations are judged against it. Different means the
   * heard word fit only the other member: the span is re-read against that copy.
   */
  relocated?: { from: WordRef; to: WordRef };
  /**
   * The session's first lock has not yet heard a word outside every slot-differing span. Slot accusations wait
   * for the continuation. Absent once that word arrives, and on every later lock.
   */
  spanHold?: true;
  /**
   * Words shown earlier that the reader said as another place, when a take's start moves from the declared opening to
   * the ayah the reader started at (`TrackerRefinements.declaredMove`): show them dark again. Set on the locked event
   * that first shows the run the reader moved to, which never covers them. A later locked event whose run covers one of
   * them (from its span's start to its word) shows it again.
   */
  withdrawn?: WordRef[];
  /**
   * Memorization: the reader has left their place, for another part of the Quran or by skipping ahead, and this is the
   * word heard there. `observed` stays at the last word read in order, and no other position comes until they return.
   */
  away?: WordRef;
  /** Present only when the tracker was created with `trace: true`. */
  trace?: TrackerTrace;
  /** While `ambiguous`: the competing hypotheses retained, best first. */
  hypotheses?: PositionCandidate[];
}

export type MemorizationErrorClass = "wrong_word" | "omitted_word" | "added_word" | "skipped_passage";

export type PronunciationErrorClass =
  | "short_vowel"
  | "long_vowel"
  | "vowel_length"
  | "consonant_h_ha"
  | "consonant_ain_hamza"
  | "consonant_sad_sin"
  | "consonant_dad_dal"
  | "consonant_ta_ta"
  | "consonant_qaf_kaf"
  | "consonant_dhal_zay"
  | "consonant_tha_sin"
  | "consonant_zha_dhal"
  | "consonant_kha_ha"
  | "consonant_shin_sin"
  /** A consonant swap outside the pairs above (و/ف, or any that makes another word of the reference). */
  | "consonant_other"
  | "missing_shadda"
  | "madd_natural"
  | "tafkheem"
  | "ghunna"
  | "qalqalah";

export type ErrorClass = MemorizationErrorClass | PronunciationErrorClass;

/**
 * A mistake is `suspected` first, then ends in one of the other three, which are final: `confirmed`, `resolved` (the
 * reader corrected themselves, or a skip was recovered) or `uncertain` (too unclear to judge). A suspected mistake can
 * be sent `suspected` again with {@link CheckerEvent.due} before it ends.
 *
 * `suspected` is not for display. It is the checker's working state: raised as soon as the alignment sees a possible
 * mistake and withdrawn (`resolved`, `uncertain`) as often as not, while the reciter reads on, corrects themselves or
 * moves, and the alignment window can raise one outside the passage. Show a mistake once it is `confirmed`, or once it
 * is `due` (an omission as a word still owed), taken down if it then ends `resolved` or `uncertain`.
 */
export type CheckerState = "suspected" | "confirmed" | "resolved" | "uncertain";

/** Measured versus expected elongation counts for a `madd_natural` pronunciation note. */
export interface MaddDetail {
  /** Approximate counts (harakat) the reciter held, scaled by their own madd tabii (2 harakat). */
  held: number;
  /** Permitted Hafs range in harakat. */
  expected: { min: number; max: number };
  /** Whether the madd was cut short or overheld. */
  direction: "short" | "long";
  /** Reference madd rule name (e.g. "muttasil", "lazim", "aarid", "muttasil_waqf"). */
  rule: string;
}

export interface CheckerEvent {
  type: "checker";
  v: typeof EVENT_SCHEMA_VERSION;
  id: string;
  timeMs: number;
  state: CheckerState;
  errorClass: ErrorClass;
  location: WordRef;
  expected?: string;
  observed?: string;
  confidence: number;
  /**
   * Occurrence-aware checker: which recitation of this word the decision belongs to, from 1. Absent
   * unless the checker tracks occurrences.
   */
  occurrence?: number;
  /**
   * Set on a `suspected` omission (`omitted_word`, `skipped_passage`) in a declared passage once the reciter has read
   * on past it (`refinements.omissionDue`). The same id was sent `suspected` before; confirmation still waits for the
   * usual rule and the mistake can still end `resolved` (the reciter goes back and says it, or the reading that follows
   * explains it). Provisional: an app may show it (as a word still owed) and must take it down when the same id ends
   * `resolved` or `uncertain`. Absent on every other event.
   */
  due?: true;
  /**
   * Set on a second `resolved` event of a skip (`policy.outOfOrder`): the skipped ayahs were recited, but after the ayahs
   * that follow them, which were not said again. `location` is the first skipped word. The same id was sent `resolved`
   * before, when the reciter came back to them. Absent on every other event.
   */
  outOfOrder?: true;
  /** Measured and expected counts for `madd_natural` events. Absent on every other event. */
  madd?: MaddDetail;
}

export interface CapabilityEvent {
  type: "capabilities";
  v: typeof EVENT_SCHEMA_VERSION;
  modelVersion: string;
  referenceVersion: string;
  supported: ErrorClass[];
  unsupported: ErrorClass[];
}

export type EngineEvent = PositionEvent | CheckerEvent | CapabilityEvent;
