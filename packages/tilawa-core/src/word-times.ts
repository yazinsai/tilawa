import type { CheckerState, EngineEvent as ResearchEvent, PositionEvent, WordRef } from "./engine/index.js";
import type { EngineEvent } from "./session.js";

/** The word counts `wordTimes` needs. `@tilawa/core/assets/ref-v3.json` has this shape. */
export interface WordTimesReference {
  ayahs: readonly { s: number; a: number; w: readonly unknown[] }[];
}

/** When a word was heard. The engine measures no word ends, so there is none here. */
export interface WordTime {
  word: WordRef;
  /** Which recitation of this word in the take, from 1. */
  occurrence: number;
  /** Session clock, ms: the engine first placed the reader on this word. The word began at or just before it. */
  heardMs: number;
  /**
   * How long the word stayed the current one, for display: until the next word was heard, the place was lost, or the
   * session's last report. It includes any pause, so it isn't the end of the word. Null while nothing has followed.
   */
  untilMs: number | null;
  /** No event named this word on its own. `heardMs` is the later word reported in its place, so it's only an upper bound. */
  grouped?: true;
  /** The reader turned out to be elsewhere right after this word, which may have been a wrong guess. */
  unsure?: true;
}

interface Entry { i: number; heardMs: number; grouped: boolean; unsure: boolean }
/** Words `lo` to `hi - 1` had no event of their own when `hi` was reported. */
interface Gap { lo: number; hi: number; timeMs: number }
interface Omission { i: number; timeMs: number; passage: boolean; state: CheckerState }

const key = (w: WordRef) => `${w.surah}:${w.ayah}:${w.word}`;

/**
 * The time each word was heard, in the order recited, from all of a session's events.
 *
 * - A restart or a move back lists the words again, with the next `occurrence`.
 * - A pause belongs to the word before it.
 * - A word the checker reports as omitted or skipped isn't listed.
 */
export function wordTimes(events: Iterable<EngineEvent | ResearchEvent>, reference: WordTimesReference): WordTime[] {
  const words: WordRef[] = [];
  for (const { s, a, w } of reference.ayahs) for (let n = 1; n <= w.length; n++) words.push({ surah: s, ayah: a, word: n });
  const indexes = new Map(words.map((w, i) => [key(w), i]));
  const indexOf = (w: WordRef) => {
    const i = indexes.get(key(w));
    if (i === undefined) throw new RangeError(`Word ${key(w)} is not in the reference`);
    return i;
  };

  let entries: Entry[] = [];
  const gaps: Gap[] = [];
  const losses: number[] = [];
  const omissions = new Map<string, Omission>();
  let current: { i: number; start: number } | null = null;
  let lost = false;
  let lastReportMs = 0;

  const locked = (e: PositionEvent) => {
    const best = e.observed[0];
    if (!best) return;
    const i = indexOf(best.word);
    const start = indexOf(best.span.start);
    if (e.relocated && current) {
      // The words since `from` were read in the other copy of the passage.
      const from = indexOf(e.relocated.from);
      const shift = indexOf(e.relocated.to) - from;
      if (shift) {
        for (let n = entries.length - 1, next = Infinity; n >= 0 && entries[n]!.i >= from && entries[n]!.i < next; n--) {
          next = entries[n]!.i;
          entries[n]!.i += shift;
        }
        if (current.i >= from) current.i += shift;
      }
      current.start = start;
    }
    lastReportMs = e.timeMs;
    if (current && !lost && i === current.i && start === current.start) return;

    let lo = Math.min(start, i);
    if (current) {
      const sameRun = !lost && start === current.start;
      if (i > current.i && (sameRun || start <= current.i + 1)) lo = current.i + 1;
      else {
        if (sameRun) lo = i;
        entries.at(-1)!.unsure = true;
      }
    }
    if (lo < i) gaps.push({ lo, hi: i, timeMs: e.timeMs });
    for (let n = lo; n <= i; n++) entries.push({ i: n, heardMs: e.timeMs, grouped: n < i, unsure: false });
    current = { i, start };
    lost = false;
  };

  for (const e of events) {
    if (e.type === "position") {
      if (e.state === "locked") locked(e);
      else if (e.state === "lost" && current && !lost) {
        losses.push(e.timeMs);
        lost = true;
      }
    } else if (e.type === "checker" && (e.errorClass === "omitted_word" || e.errorClass === "skipped_passage")) {
      omissions.set(e.id, {
        i: indexOf(e.location),
        timeMs: omissions.get(e.id)?.timeMs ?? e.timeMs,
        passage: e.errorClass === "skipped_passage",
        state: e.state,
      });
    }
  }

  for (const o of omissions.values()) {
    if (o.state === "uncertain") continue;
    const guess = entries.filter((x) => x.unsure && x.i === o.i && x.heardMs <= o.timeMs).at(-1);
    const around = gaps.filter((g) => g.lo <= o.i && o.i < g.hi);
    // Later gaps can be the reader going back for the word, so only a confirmed omission can match one.
    const gap = around.filter((g) => g.timeMs <= o.timeMs && g.timeMs > (guess?.heardMs ?? -1)).at(-1) ?? (o.state === "confirmed" && !guess ? around[0] : undefined);
    const last = o.passage && gap ? gap.hi - 1 : o.i;
    entries = entries.filter((x) => x !== guess && !(gap && x.grouped && x.heardMs === gap.timeMs && x.i >= o.i && x.i <= last));
  }

  const counts = new Map<number, number>();
  return entries.map((x, n) => {
    const occurrence = (counts.get(x.i) ?? 0) + 1;
    if (!x.unsure) counts.set(x.i, occurrence);
    const next = entries.slice(n + 1).find((y) => y.heardMs > x.heardMs)?.heardMs ?? (lastReportMs > x.heardMs ? lastReportMs : null);
    const loss = losses.find((t) => t > x.heardMs);
    return {
      word: { ...words[x.i]! },
      occurrence,
      heardMs: x.heardMs,
      untilMs: loss !== undefined && (next === null || loss < next) ? loss : next,
      ...(x.grouped && { grouped: true as const }),
      ...(x.unsure && { unsure: true as const }),
    };
  });
}

export interface SubtitleOptions {
  /** The text to show for a word. The SDK supplies none. */
  text: (word: WordRef) => string;
  /** Where the last cue ends when its `untilMs` is null, for example `session.now()`. */
  endMs?: number;
}

interface Cue { from: number; to: number; words: WordTime[] }

/**
 * One cue for each unbroken reading of an ayah: a restart, a move or a lost place starts another. When one event reports
 * the end of an ayah with the start of the next, the first cue ends there. Ayahs first heard together share a cue.
 */
function cues(times: readonly WordTime[], endMs: number | undefined): Cue[] {
  const out: Cue[] = [];
  let prev: WordTime | undefined;
  for (const t of times) {
    if (t.unsure) continue;
    const to = t.untilMs ?? endMs;
    if (to === undefined || to <= t.heardMs) throw new RangeError(`Pass an endMs after ${t.heardMs}: word ${key(t.word)} has no untilMs`);
    const cue = out.at(-1);
    const sameAyah = prev?.word.surah === t.word.surah && prev.word.ayah === t.word.ayah && prev.word.word < t.word.word;
    if (cue && (t.heardMs === cue.from || (sameAyah && t.heardMs <= cue.to))) {
      cue.words.push(t);
      cue.to = to;
    } else {
      if (cue) cue.to = Math.min(cue.to, t.heardMs);
      out.push({ from: t.heardMs, to, words: [t] });
    }
    prev = t;
  }
  return out;
}

function clock(ms: number, separator: "," | "."): string {
  const t = Math.round(ms);
  const pad = (n: number, width = 2) => String(n).padStart(width, "0");
  return `${pad(Math.floor(t / 3_600_000))}:${pad(Math.floor(t / 60_000) % 60)}:${pad(Math.floor(t / 1000) % 60)}${separator}${pad(t % 1000, 3)}`;
}

const oneLine = (s: string) => s.replace(/\s+/g, " ").trim();

// The cue layouts below follow quran-word-align's formats.py (MIT, https://github.com/voltarostudio/quran-word-align).

/** SubRip: one subtitle for each reading of an ayah. Leaves out `unsure` words. */
export function wordTimesToSrt(times: readonly WordTime[], { text, endMs }: SubtitleOptions): string {
  return cues(times, endMs)
    .map((c, n) => `${n + 1}\n${clock(c.from, ",")} --> ${clock(c.to, ",")}\n${oneLine(c.words.map((t) => text(t.word)).join(" "))}\n`)
    .join("\n");
}

/** WebVTT: one cue for each reading of an ayah, with a timestamp before each later word. Leaves out `unsure` words. */
export function wordTimesToVtt(times: readonly WordTime[], { text, endMs }: SubtitleOptions): string {
  const escape = (s: string) => oneLine(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const body = (c: Cue) => {
    let at = c.from;
    return c.words.map((t) => {
      const stamp = t.heardMs > at && t.heardMs < c.to ? `<${clock(t.heardMs, ".")}>` : "";
      at = t.heardMs;
      return stamp + escape(text(t.word));
    }).join(" ");
  };
  return ["WEBVTT\n", ...cues(times, endMs).map((c) => `${clock(c.from, ".")} --> ${clock(c.to, ".")}\n${body(c)}\n`)].join("\n");
}

/** CSV: one row for each entry, `unsure` ones included. Adds a `text` column when `text` is given. */
export function wordTimesToCsv(times: readonly WordTime[], { text }: Partial<Pick<SubtitleOptions, "text">> = {}): string {
  const cell = (s: string) => (/[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);
  const rows = times.map((t) => [
    t.word.surah, t.word.ayah, t.word.word, t.occurrence, t.heardMs, t.untilMs ?? "", t.grouped ? 1 : 0, t.unsure ? 1 : 0,
    ...(text ? [cell(text(t.word))] : []),
  ].join(","));
  return [`surah,ayah,word,occurrence,heard_ms,until_ms,grouped,unsure${text ? ",text" : ""}`, ...rows].join("\n") + "\n";
}
