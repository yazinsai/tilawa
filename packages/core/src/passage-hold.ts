import { deletionCost, insertionCost, subCost, UNIT } from "./fuzzy.js";
import type { CheckerEvent, EngineEvent, PositionEvent, WordRef } from "./events.js";
import type { DecodedPhoneme } from "./evidence.js";
import type { ReferenceIndex } from "./reference.js";

/** Words read in order from a lock inside the passage before its place is held: more than any refrain repeats alone. */
const ARM_WORDS = 8;
/** Words a reader may leave out and still be followed: the checker reports the word, and a longer gap is a skip. */
const STEP_WORDS = 1;
/** Words heard elsewhere before the reader is told: fewer can be one misheard word. */
const AWAY_WORDS = 3;
/** Ayahs before the passage a reader may go back to. */
const LEAD_AYAHS = 2;
/** Phonemes kept since the furthest word, to tell a skip from words the listener did not place. */
const HEARD_MAX = 600;
/** Below this cost per phoneme, in plain edits, the words a jump passed over were said. */
const SAID_COST = 0.5;
/** And the words before the part the reader had already skipped to, found anywhere in it, at this cost. */
const SKIPPED_COST = 0.25;

export interface PassageHold {
  /** The phonemes of the evidence chunk whose events come next. */
  hear(phonemes: readonly DecodedPhoneme[]): void;
  /** The events to show for the ones the tracker and the checker returned, in order. */
  show(events: EngineEvent[]): EngineEvent[];
  /** The place held for the reader while they are elsewhere, for the tracker to listen for; null while followed. */
  home(): WordRef | null;
}

interface Range {
  from: number;
  to: number;
}

/**
 * Keeps the place a memorization session shows on the reader's passage. The tracker goes on following the speech
 * wherever it goes, and the checker with it, so a skip is still found and judged. What is shown stays at the last word
 * read in order while the reader is elsewhere in the Quran or has skipped ahead, until they come back to it.
 *
 * Followed: words in order (up to `STEP_WORDS` left out), a step back to repeat, and reading on past the passage's
 * end. Not held: a take whose place is not sure yet (`ARM_WORDS`), and a passage already read to its end.
 */
export function createPassageHold(index: ReferenceIndex, passage: { from: WordRef; to: WordRef }): PassageHold {
  const { words } = index;
  const key = (w: WordRef) => `${w.surah}:${w.ayah}:${w.word}`;
  const at = new Map(words.map((w, i) => [key(w), i]));
  const indexOf = (w: WordRef) => at.get(key(w)) ?? -1;
  const spokenBetween = (from: number, to: number) => {
    let n = 0;
    for (let i = from; i < to; i++) if (words[i].end > words[i].start) n++;
    return n;
  };
  const ref = (i: number): WordRef => ({ surah: words[i].surah, ayah: words[i].ayah, word: words[i].word });
  const last = indexOf(passage.to);
  let first = indexOf(passage.from);
  for (let ayahs = 0; first > 0; first--) {
    const before = words[first - 1];
    if (before.surah !== words[first].surah) break;
    if (before.ayah !== words[first].ayah && ayahs++ === LEAD_AYAHS) break;
  }

  /** The furthest word read in order; -1 before the place is sure. */
  let furthest = -1;
  let shown: PositionEvent | null = null;
  /** Where the reader is while the place shown is held. */
  let away: Range | null = null;
  /** Words heard while held: the checker's findings there are not the reader's passage. */
  const strays: Range[] = [];
  const dropped = new Set<string>();
  let heard = "";

  /** The words from `from` up to `to` were said just before what was heard of the word at `to` on. */
  const said = (from: number, to: number, landed: number): boolean => {
    const ref = index.phonemes.slice(words[from].start, words[to].start);
    const obs = heard.slice(0, Math.max(0, heard.length - landed));
    if (!ref.length || obs.length < ref.length * SAID_COST) return false;
    // Reading on from where a skip landed says the end of the gap, never its start.
    const skippedTo = Math.min(to, ...strays.filter((s) => s.from > from && spokenBetween(s.from, s.to + 1) >= AWAY_WORDS).map((s) => s.from));
    const unread = words[skippedTo].start - words[from].start;
    // Alignment of the whole text with the end of what was heard: anything before it is free.
    let row = new Float64Array(obs.length + 1);
    for (let i = 1; i <= ref.length; i++) {
      const next = new Float64Array(obs.length + 1);
      next[0] = row[0] + deletionCost(ref, i - 1);
      for (let j = 1; j <= obs.length; j++) {
        next[j] = Math.min(row[j - 1] + subCost(ref[i - 1], obs[j - 1]), row[j] + deletionCost(ref, i - 1), next[j - 1] + insertionCost(ref, i, obs[j - 1]));
      }
      row = next;
      if (i === unread && skippedTo < to && Math.min(...row) / UNIT / i > SKIPPED_COST) return false;
    }
    return row[obs.length] / UNIT / ref.length < SAID_COST;
  };

  const follows = (start: number, word: number): boolean => {
    if (word < first) return false;
    if (word <= furthest || spokenBetween(furthest + 1, start) <= STEP_WORDS) return true;
    // Already judged: the run only reads on from where it landed.
    if (away && start === away.from) return false;
    return said(furthest + 1, start, words[word].end - words[start].start);
  };

  const position = (e: PositionEvent): PositionEvent | null => {
    const candidate = e.observed[0];
    if (e.state !== "locked" || !candidate) return away ? null : e;
    const word = indexOf(candidate.word);
    const start = indexOf(candidate.span.start);
    if (furthest < 0) {
      if (start >= first && word <= last && spokenBetween(start, word + 1) >= ARM_WORDS) {
        furthest = word;
        heard = "";
      }
      shown = e;
      return e;
    }
    if (furthest >= last || follows(start, word)) {
      if (word > furthest) {
        furthest = word;
        heard = "";
      }
      for (let i = strays.length - 1; i >= 0; i--) if (word >= strays[i].from && word <= strays[i].to) strays.splice(i, 1);
      away = null;
      shown = e;
      return e;
    }
    if (away && start === away.from) away.to = Math.max(away.to, word);
    else strays.push((away = { from: start, to: word }));
    if (shown!.away || spokenBetween(start, word + 1) < AWAY_WORDS) return null;
    const { withdrawn: _, previousWordSupport: __, hold: ___, relocated: ____, ...held } = shown!;
    const event: PositionEvent = { ...held, timeMs: e.timeMs, speechMs: e.speechMs, freeRun: true, away: candidate.word };
    // The tracker's bookmark is where it last trusted the speech: a word shown after it was the first of the stray ones.
    const trusted = e.expected ? indexOf(e.expected) : -1;
    const at = indexOf(held.observed[0].word);
    if (trusted >= indexOf(held.observed[0].span.start) && trusted < at) {
      const { support: _____, ...observed } = held.observed[0];
      const word = ref(trusted);
      event.observed = [{ ...observed, word, span: { ...observed.span, end: word } }];
      event.expected = word;
      event.withdrawn = [];
      for (let i = trusted + 1; i <= at; i++) event.withdrawn.push(ref(i));
      furthest = trusted;
    }
    return (shown = event);
  };

  return {
    hear(phonemes) {
      for (const ph of phonemes) heard += ph.p;
      if (heard.length > HEARD_MAX) heard = heard.slice(-HEARD_MAX);
    },
    show(events) {
      const out: EngineEvent[] = [];
      for (const e of events) {
        if (e.type === "position") {
          const p = position(e);
          // A jump is the tracker's `lost` and then its new place: a place held through it was never lost.
          if (p?.away && out.at(-1)?.type === "position" && (out.at(-1) as PositionEvent).state === "lost") out.pop();
          if (p) out.push(p);
        } else if (e.type !== "checker" || !stray(e)) out.push(e);
      }
      return out;
    },
    home: () => (away ? shown!.observed[0].word : null),
  };

  function stray(e: CheckerEvent): boolean {
    const word = indexOf(e.location);
    if (strays.some((s) => word >= s.from && word <= s.to + ARM_WORDS)) dropped.add(e.id);
    return dropped.has(e.id);
  }
}
