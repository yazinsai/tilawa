import { deletionCost, insertionCost, subCost, UNIT } from "./fuzzy.js";
import type { CheckerEvent, EngineEvent, PositionEvent, WordRef } from "./events.js";
import type { PhonemeEvidence } from "./evidence.js";
import type { ReferenceIndex } from "./reference.js";

/** Words read in order from a lock inside the passage before its place is held: more than any refrain repeats alone. */
const ARM_WORDS = 8;
/** And from the passage's own first word, where the reader is expected. */
const OPENING_WORDS = 3;
/** Words a reader may leave out and still be followed: the checker reports the word, and a longer gap is a skip. */
const STEP_WORDS = 1;
/** Words heard elsewhere before the reader is told: fewer can be one misheard word. */
const AWAY_WORDS = 3;
/** Ayahs before the passage a reader may go back to. */
const LEAD_AYAHS = 2;
/** Phonemes kept, to tell a skip from words the listener did not place. */
const HEARD_MAX = 600;
/** Phonemes before the last word shown that say where the reader was. */
const TAIL = 60;
/** Words before the place shown that they may have been at. */
const TAIL_WORDS = 16;
/** What a phoneme between the place left and the next one costs, in plain edits: it was read from neither. */
const BETWEEN_COST = 0.75;
/**
 * Plain edits by which another place must fit them better than the one shown: this share of the words that would then
 * not have been read, within these bounds. A word said unclearly is still a word read.
 */
const LEAD_SHARE = 0.4;
const MIN_LEAD = 2;
const MAX_LEAD = 5;
/** Below this cost per phoneme, in plain edits, the words a jump passed over were said. */
const SAID_COST = 0.5;
/** And the words before the part the reader had already skipped to, found anywhere in it, at this cost. */
const SKIPPED_COST = 0.25;
/** Phonemes of a look-alike's words that must be the passage's next ones: fewer can be any common word. */
const TWIN_HEARD = 6;
/** Words compared with a look-alike's, back from the one shown. */
const TWIN_WORDS = 12;

export interface PassageHold {
  /** The evidence chunk whose events come next. */
  hear(evidence: Pick<PhonemeEvidence, "phonemes" | "frameMs">): void;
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
 * end. Not held: a take whose place is not sure yet (`OPENING_WORDS`, `ARM_WORDS`), and a passage already read to its
 * end. Going on from a repeat to anywhere already read is no skip: nothing is left out.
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
  const opening = indexOf(passage.from);
  let first = opening;
  for (let ayahs = 0; first > 0; first--) {
    const before = words[first - 1];
    if (before.surah !== words[first].surah) break;
    if (before.ayah !== words[first].ayah && ayahs++ === LEAD_AYAHS) break;
  }

  const openingWords = Math.min(OPENING_WORDS, spokenBetween(opening, last + 1));

  /** The furthest word read in order; -1 before the place is sure. */
  let furthest = -1;
  /** The word the place was made sure from. */
  let sureFrom = -1;
  /** The passage was read to its end: nothing is held any more. */
  let done = false;
  let shown: PositionEvent | null = null;
  /** Where the run of words now followed started. */
  let run = -1;
  /** Words shown that the reader had not read when they left. */
  let unread: WordRef[] = [];
  /** Where the reader is while the place shown is held. */
  let away: Range | null = null;
  /** Words heard while held: the checker's findings there are not the reader's passage. */
  let strays: Range[] = [];
  const dropped = new Set<string>();
  let heard = "";
  /** Where in `heard` the furthest word was shown. */
  let since = 0;
  /** And the last one. */
  let lit = 0;
  /** When each phoneme in `heard` ended, and how many were by the event being shown: a chunk can hold what came after. */
  let times: number[] = [];
  let now = 0;
  /** The place shown before a step back to word `from`, until enough was read there: it can be a fleeting match. */
  let settled: { shown: PositionEvent; lit: number; from: number } | null = null;

  /** The words from `from` up to `to` were said just before what was heard of the word at `to` on. */
  const said = (from: number, to: number, landed: number): boolean => {
    const ref = index.phonemes.slice(words[from].start, words[to].start);
    const obs = heard.slice(since, Math.max(since, now - landed));
    if (!ref.length || obs.length < ref.length * SAID_COST) return false;
    // Reading on from where a skip landed says the end of the gap, never its start.
    let skippedTo = to;
    for (const s of strays) if (s.from > from && s.from < skippedTo && spokenBetween(s.from, s.to + 1) >= AWAY_WORDS) skippedTo = s.from;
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

  /**
   * The last word read before the reader jumped to the word at `start`. The tracker can show a word or two that the
   * first sounds of the new place only resembled, or a place nearby that they did: the speech itself decides.
   */
  const leftAt = (start: number, word: number): number => {
    const at = indexOf(shown!.observed[0].word);
    // A landing can be found from its second word on.
    const opens = start > 0 && words[start - 1].ayah === words[start].ayah && words[start - 1].surah === words[start].surah ? start - 1 : start;
    const landing = index.phonemes.slice(words[opens].start, words[word].end);
    const obs = heard.slice(Math.max(0, lit - TAIL), now);
    // after[j]: what is left from obs[j] on, read from the start of a landing word. Its first ones can be the
    // reader's last words, misheard.
    const starts = new Set(words.slice(opens, word + 1).map((w) => w.start - words[opens].start));
    const after = new Float64Array(obs.length + 1).fill(Infinity);
    after[obs.length] = 0;
    let next = new Float64Array(obs.length + 1);
    for (let j = obs.length - 1; j >= 0; j--) next[j] = next[j + 1] + UNIT;
    for (let i = landing.length; i >= 0; i--) {
      if (i < landing.length) {
        const row = new Float64Array(obs.length + 1);
        for (let j = obs.length - 1; j >= 0; j--) row[j] = Math.min(next[j + 1] + subCost(landing[i], obs[j]), next[j] + UNIT, row[j + 1] + UNIT);
        next = row;
      }
      if (starts.has(i)) for (let j = 0; j < obs.length; j++) after[j] = Math.min(after[j], next[j]);
    }
    for (let j = obs.length - 1; j >= 0; j--) after[j] = Math.min(after[j], after[j + 1] + BETWEEN_COST * UNIT);
    let from = Math.min(at, furthest);
    for (let n = 0; n < TAIL_WORDS && from > 0; from--) if (words[from].end > words[from].start) n++;
    const lo = words[from].start;
    const to = Math.max(at, furthest);
    const text = index.phonemes.slice(lo, words[to].end);
    // The speech before the landing, read from anywhere in those words up to each of their phonemes.
    let row = new Float64Array(text.length + 1);
    const cost = new Float64Array(text.length + 1).fill(Infinity);
    for (let j = 0; ; j++) {
      for (let i = 0; i <= text.length; i++) cost[i] = Math.min(cost[i], row[i] + after[j]);
      if (j === obs.length) break;
      const then = new Float64Array(text.length + 1);
      then[0] = row[0] + UNIT;
      for (let i = 1; i <= text.length; i++) then[i] = Math.min(row[i - 1] + subCost(text[i - 1], obs[j]), row[i] + insertionCost(text, i, obs[j]), then[i - 1] + deletionCost(text, i - 1));
      row = then;
    }
    /** Word `w` read whole, and maybe part of the next. */
    const upTo = (w: number) => {
      const end = w < to ? words[w + 1].end - 1 : words[w].end;
      let best = Infinity;
      for (let i = words[w].end; i <= end; i++) best = Math.min(best, cost[i - lo]);
      return best;
    };
    let best = at;
    const shownCost = upTo(at);
    let least = Infinity;
    for (let w = from; w <= to; w++) {
      if (w === at || words[w].end === words[w].start) continue;
      const c = upTo(w);
      const lead = Math.min(MAX_LEAD, Math.max(MIN_LEAD, LEAD_SHARE * (words[at].end - words[w].end)));
      if (c <= shownCost - lead * UNIT && c <= least) [best, least] = [w, c];
    }
    return best;
  };

  /** The run from `start` to `word` goes on from the passage as read up to `left`. */
  const follows = (start: number, word: number, left: number): boolean => {
    if (word < first) return false;
    if (word <= furthest) return true;
    if (spokenBetween(furthest + 1, start) <= STEP_WORDS) return spokenBetween(left + 1, start) <= STEP_WORDS;
    // Already judged: the run only reads on from where it landed.
    if (away && start === away.from) return false;
    return said(furthest + 1, start, words[word].end - words[start].start);
  };

  /**
   * One wrong word can make an ayah into its look-alike elsewhere, such as the same story with another prophet's name,
   * and the tracker goes there. While what it follows there is also what comes after word `left`, but for that one
   * word, the reader is still in the passage. Returns the passage's word and the run's first, `sure` once enough of it
   * was heard; null when it reads differently.
   */
  const twinOf = (start: number, word: number, left: number): { word: number; start: number; sure: boolean } | null => {
    const same = (a: number, b: number) => index.phonemes.slice(words[a].start, words[a].end) === index.phonemes.slice(words[b].start, words[b].end);
    const before = (i: number) => {
      for (i--; i >= 0 && words[i].end === words[i].start; ) i--;
      return i;
    };
    const after = (i: number) => {
      for (i++; i < words.length && words[i].end === words[i].start; ) i++;
      return i;
    };
    // The last word can be shown again, or one before it.
    for (let n = STEP_WORDS + 2 + spokenBetween(start, word), q = Math.max(first, before(left)); n >= 0 && q <= last; n--, q = after(q)) {
      let wrong = 0;
      let heardSame = 0;
      let [a, b] = [q, word];
      let from = q;
      for (let k = 0; k < TWIN_WORDS && b >= start && a >= first && wrong <= STEP_WORDS; k++, a = before(a), b = before(b)) {
        from = a;
        if (!same(a, b)) wrong++;
        else if (a > left) heardSame += words[a].end - words[a].start;
      }
      if (wrong <= STEP_WORDS && spokenBetween(left + 1, from) <= STEP_WORDS) return { word: q, start: from, sure: same(q, word) && (start === run || heardSame >= TWIN_HEARD) };
    }
    return null;
  };

  const follow = (e: PositionEvent, start: number, word: number): PositionEvent => {
    if (word > furthest || (settled && spokenBetween(settled.from, word + 1) >= ARM_WORDS)) settled = null;
    else if (!settled && !away && word < indexOf(shown!.observed[0].word)) settled = { shown: shown!, lit, from: word };
    if (word > furthest) {
      furthest = word;
      since = now;
    }
    strays = strays.filter((s) => word < s.from || word > s.to);
    away = null;
    run = start;
    lit = now;
    return (shown = e);
  };

  /** Keeps the place the reader left, at `left`. */
  const leave = (left: number): void => {
    const observed = shown!.observed[0];
    const at = indexOf(observed.word);
    unread = [];
    if (left === at) return;
    for (let i = left + 1; i <= at; i++) unread.push(ref(i));
    if (at === furthest) furthest = left;
    const { support: _, ...held } = observed;
    const word = ref(left);
    const start = indexOf(observed.span.start) <= left ? observed.span.start : word;
    shown = { ...shown!, expected: word, observed: [{ ...held, word, span: { start, end: word } }] };
  };

  const strayed = (start: number, word: number): void => {
    if (away && start === away.from) {
      away.to = Math.max(away.to, word);
      return;
    }
    away = { from: start, to: word };
    strays = strays.filter((s) => {
      if (s.to < start || s.from > word) return true;
      away = { from: Math.min(s.from, away!.from), to: Math.max(s.to, away!.to) };
      return false;
    });
    strays.push(away);
  };

  const position = (e: PositionEvent): PositionEvent | null => {
    const candidate = e.observed[0];
    if (e.state !== "locked" || !candidate) return away ? null : e;
    while (now < times.length && times[now] <= e.timeMs) now++;
    const word = indexOf(candidate.word);
    const start = indexOf(candidate.span.start);
    const read = spokenBetween(start, word + 1);
    if (furthest < 0) {
      if (start >= first && word <= last && read >= (start <= opening ? openingWords : ARM_WORDS)) {
        sureFrom = start;
        return follow(e, start, word);
      }
      shown = e;
      return e;
    }
    if (done) return e;
    let left = furthest;
    const jumped = !away && start !== run;
    if (jumped) {
      if (settled) ({ shown, lit } = settled);
      left = leftAt(start, word);
      if ((start > furthest || start < first) && furthest >= last && spokenBetween(left + 1, last + 1) === 0) {
        done = true;
        return e;
      }
    }
    if (follows(start, word, left)) return follow(e, start, word);
    const twin = twinOf(start, word, jumped ? left : indexOf(shown!.observed[0].word));
    if (twin?.sure) {
      const at = ref(twin.word);
      const { previousWordSupport: _, ...rest } = e;
      return follow({ ...rest, expected: at, observed: [{ ...candidate, word: at, span: { start: ref(twin.start), end: at } }] }, start, twin.word);
    }
    if (jumped) {
      // The opening only resembled the passage's: the place was never sure.
      if (spokenBetween(sureFrom, furthest + 1) < ARM_WORDS && spokenBetween(sureFrom, left + 1) < openingWords) {
        furthest = -1;
        shown = e;
        return e;
      }
      leave(left);
    }
    strayed(start, word);
    if (shown!.away || twin || read < AWAY_WORDS) return null;
    const { withdrawn: _, previousWordSupport: __, hold: ___, relocated: ____, ...held } = shown!;
    return (shown = { ...held, timeMs: e.timeMs, speechMs: e.speechMs, freeRun: true, away: candidate.word, ...(unread.length && { withdrawn: unread }) });
  };

  return {
    hear({ phonemes, frameMs }) {
      for (const ph of phonemes) {
        heard += ph.p;
        times.push((ph.end + 1) * frameMs);
      }
      const over = heard.length - HEARD_MAX;
      if (over <= 0) return;
      heard = heard.slice(over);
      times = times.slice(over);
      since = Math.max(0, since - over);
      lit = Math.max(0, lit - over);
      now = Math.max(0, now - over);
      if (settled) settled.lit = Math.max(0, settled.lit - over);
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
