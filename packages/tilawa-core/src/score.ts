import type { AyahRef, EngineEvent as ResearchEvent, ReferenceIndex, WordRef } from "./engine/index.js";
import { MEMORIZATION_CLASSES } from "./runtime/capabilities.js";
import type { EngineEvent, MemorizationPassage } from "./session.js";

/**
 * Adapted from `scoreSession` in Mr70da/tilawati (`src/engine/score.ts`, MIT, Copyright (c) 2026 Mr70da). Leaving
 * uncertain words out of the score and counting added words against it follow `judgeAttempt` in Tilawi/quran-asr
 * (`src/judge.ts`, MIT, Copyright (c) 2025-2026 Muhammed Durakovic).
 */

/**
 * - `correct`: recited, with no mistake left on it.
 * - `mistake`: a confirmed mistake on the word itself.
 * - `uncertain`: a possible mistake the checker could not judge. Not scored.
 * - `missed`: left out, before the furthest word reached.
 * - `unreached`: after the furthest word reached. Not scored.
 */
export type WordResult = "correct" | "mistake" | "uncertain" | "missed" | "unreached";

export interface ScoredWord extends WordRef {
  result: WordResult;
}

export interface ScoreOptions {
  /** The engine's reference (`loadReferenceIndex`), the same version as the session's. */
  reference: Pick<ReferenceIndex, "words">;
  /** What the reader meant to recite, e.g. `session.passage`. Leave out for a free recitation. */
  passage?: MemorizationPassage | { from: AyahRef; to: AyahRef } | null;
}

export interface RecitationScore {
  /**
   * 0-100 over the words judged: `correct / (correct + mistake + missed + added)`, rounded down, so it is 100 only
   * without a mistake. Null when no word was judged.
   */
  score: number | null;
  /** 0-100, rounded down: how far into the passage the reader got. Null without a passage. */
  coverage: number | null;
  /** Words with each result. */
  counts: Record<WordResult, number>;
  /** Confirmed `added_word` events. They lower the score but belong to no word. */
  added: number;
  /** In mushaf order: every word of the passage, or without one the words recited or missed. */
  words: ScoredWord[];
}

const compare = (a: WordRef, b: WordRef) => a.surah - b.surah || a.ayah - b.ayah || a.word - b.word;

/**
 * Scores a take from its events, once the session has ended. Stopping early lowers `coverage`, never `score`. An event
 * that ended `resolved` (the reader corrected themselves) costs nothing. Every confirmed class counts, pronunciation
 * included: filter the events first to leave some out.
 */
export function scoreRecitation(events: Iterable<EngineEvent | ResearchEvent>, { reference, passage }: ScoreOptions): RecitationScore {
  const { words } = reference;
  /** Index of the first word at or after `w`. */
  const lowerBound = (w: WordRef) => {
    let lo = 0;
    let hi = words.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (compare(words[mid], w) < 0) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };

  // The words followed. A locked span grows from one start; the tracker opens another span after a skip or a jump.
  const recited = new Set<number>();
  let run = null as { start: number; end: number } | null;
  const closeRun = () => {
    if (run) for (let i = run.start; i <= run.end; i++) recited.add(i);
    run = null;
  };
  const decided = new Map<string, Extract<ResearchEvent, { type: "checker" }>>();
  for (const e of events) {
    if (e.type === "checker") decided.set(e.id, e);
    if (e.type !== "position" || e.state !== "locked" || !e.observed[0]) continue;
    // The end of the last span was heard at another copy of the same words: those there were not recited.
    if (e.relocated && run && compare(e.relocated.from, e.relocated.to)) run.end = Math.min(run.end, lowerBound(e.relocated.from) - 1);
    if (e.withdrawn) {
      closeRun();
      for (const w of e.withdrawn) recited.delete(lowerBound(w));
    }
    const start = lowerBound(e.observed[0].span.start);
    const end = lowerBound(e.observed[0].word);
    if (run && run.start === start) run.end = Math.max(run.end, end);
    else {
      closeRun();
      run = { start, end };
    }
  }
  closeRun();

  // `from`..`to` is the passage; in a free recitation, the whole reference, of which only the words touched are kept.
  let from = 0;
  let to = words.length - 1;
  if (passage) {
    const [a, b] = "from" in passage
      ? [passage.from, passage.to]
      : [{ surah: passage.surah, ayah: passage.fromAyah }, { surah: passage.surah, ayah: passage.toAyah }];
    from = lowerBound({ surah: a.surah, ayah: a.ayah, word: 1 });
    to = lowerBound({ surah: b.surah, ayah: b.ayah + 1, word: 1 }) - 1;
  }

  const mistakes = new Set<number>();
  const missed = new Set<number>();
  const uncertain = new Set<number>();
  let added = 0;
  for (const e of decided.values()) {
    if (e.state !== "confirmed" && e.state !== "uncertain") continue;
    const first = lowerBound(e.location);
    if (first < from || first > to) continue;
    if (e.errorClass === "added_word") {
      // `location` is the word it was heard before, which may itself be right.
      if (e.state === "confirmed") added++;
      continue;
    }
    // One event can cover several words (a skip, or two words left out). `expected` is their reference phonemes, so its
    // length gives the last one. A pronunciation event's `expected` is only part of its word.
    let last = first;
    if ((MEMORIZATION_CLASSES as readonly string[]).includes(e.errorClass) && e.expected) {
      const end = words[first].start + e.expected.length;
      while (last < words.length - 1 && words[last].end < end) last++;
      if (words[last].end !== end) last = first;
    }
    const omission = e.errorClass === "omitted_word" || e.errorClass === "skipped_passage";
    const into = e.state === "uncertain" ? uncertain : omission ? missed : mistakes;
    for (let i = first; i <= last; i++) into.add(i);
  }

  let reached = from - 1;
  for (const set of [recited, mistakes, missed]) for (const i of set) if (i >= from && i <= to) reached = Math.max(reached, i);

  const counts: Record<WordResult, number> = { correct: 0, mistake: 0, uncertain: 0, missed: 0, unreached: 0 };
  const scored: ScoredWord[] = [];
  for (let i = from; i <= (passage ? to : reached); i++) {
    const touched = recited.has(i) || mistakes.has(i) || missed.has(i) || uncertain.has(i);
    if (!passage && !touched) continue;
    const result: WordResult = i > reached ? "unreached"
      : mistakes.has(i) ? "mistake"
      : missed.has(i) ? "missed"
      : uncertain.has(i) ? "uncertain"
      : recited.has(i) ? "correct"
      : "missed";
    counts[result]++;
    const { surah, ayah, word } = words[i];
    scored.push({ surah, ayah, word, result });
  }

  const judged = counts.correct + counts.mistake + counts.missed + added;
  return {
    score: judged ? Math.floor((100 * counts.correct) / judged) : null,
    coverage: passage && scored.length ? Math.floor((100 * (reached - from + 1)) / scored.length) : null,
    counts,
    added,
    words: scored,
  };
}
