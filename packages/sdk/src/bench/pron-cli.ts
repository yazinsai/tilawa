/**
 * Pronunciation Mode false flags on clean studio recitation (`pron-ff`). Replays recorded evidence (`pnpm decode`
 * output, with heads) through the tracker and checker exactly as a session does, with Pronunciation Mode on, and counts
 * every pronunciation note: a professional reciter's recitation reads as written, so each one is a false flag.
 *
 *   pnpm --filter @tilawa/sdk pron --evidence <dir> [--cases cases.json] [--free] [--out report.json] [--config '{...}']
 *
 * A case is `<dir>/<id>.evidence.json`. Its passage comes from `--cases` (`{ cases: [{ id, surah, fromAyah, toAyah }] }`, or
 * word refs `from` and `to`) or from an id ending `-SSS-AAA-BBB`. Declared passage by default (the reader app's Pronunciation Mode); `--free`
 * runs free recitation. The report keeps every note and every measured madd; `tools/pron_ff_report.py` aggregates it.
 */
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, resolve } from "node:path";
import { parseArgs } from "node:util";
import { MADD_HARAKAT, TRACKER_ACQUIRE_MS, createChecker, createTracker, loadReferenceIndex, trackerInput } from "@tilawa/core";
import type { CheckerEvent, PhonemeEvidence, PhraseAsset, PronunciationConfig, ReferenceAssetV3, WordRef } from "@tilawa/core";

const { values } = parseArgs({ options: {
  evidence: { type: "string" },
  cases: { type: "string" },
  free: { type: "boolean", default: false },
  out: { type: "string" },
  config: { type: "string", description: "PronunciationConfig JSON" },
} });
if (!values.evidence) throw new Error("--evidence is required");

const MEMORIZATION = new Set(["wrong_word", "omitted_word", "added_word", "skipped_passage"]);
const asset = (p: string) => JSON.parse(readFileSync(new URL(`../../../core/assets/${p}`, import.meta.url), "utf8"));
const phrases = asset("phrases-v1.json") as PhraseAsset;
const index = loadReferenceIndex(asset("ref-v3.json") as ReferenceAssetV3);
const pronunciation: PronunciationConfig = values.config ? JSON.parse(values.config) : {};
const dir = resolve(values.evidence);
interface Case { surah?: number; fromAyah?: number; toAyah?: number; from?: WordRef; to?: WordRef }
const listed: Map<string, Case> = values.cases
  ? new Map(JSON.parse(readFileSync(resolve(values.cases), "utf8")).cases.map((c: any) => [c.id, c]))
  : new Map();
const key = (w: WordRef) => `${w.surah}:${w.ayah}:${w.word}`;

/** The passage's words with letters, in order. */
function passageOf(id: string) {
  let c = listed.get(id);
  if (!c) {
    const m = /-(\d{3})-(\d{3})-(\d{3})$/.exec(id);
    if (!m) throw new Error(`No passage for ${id}`);
    c = { surah: +m[1], fromAyah: +m[2], toAyah: +m[3] };
  }
  const from = c.from ?? { surah: c.surah!, ayah: c.fromAyah!, word: 1 }, to = c.to ?? { surah: c.surah!, ayah: c.toAyah!, word: Infinity };
  const at = (w: WordRef) => [w.surah, w.ayah, w.word];
  const le = (a: WordRef, b: WordRef) => { const x = at(a), y = at(b); for (let i = 0; i < 3; i++) if (x[i] !== y[i]) return x[i] < y[i]; return true; };
  return index.words.filter((w) => w.end > w.start && le(from, w) && le(w, to));
}

interface Note { at: string; errorClass: string; state: string; confidence: number; expected?: string; observed?: string }
interface Madd { at: string; maddClass: string; frames: number; ratio: number; median: number; flagged: boolean }

function runCase(id: string, cells: PhonemeEvidence[]) {
  const words = passageOf(id);
  const ref = (w: WordRef): WordRef => ({ surah: w.surah, ayah: w.ayah, word: w.word });
  const passage = { from: ref(words[0]), to: ref(words.at(-1)!) };
  const mode = values.free ? "free" : "memorization";
  const tracker = createTracker(index, { mode, phrases, acquireMs: TRACKER_ACQUIRE_MS, ...(!values.free && { passage }) });
  const checker = createChecker(index, { phrases, ...(!values.free && { passage }), mode: "pronunciation", pronunciation });
  const latest = new Map<string, CheckerEvent>();
  const dueEvents: string[] = [];
  const take = (events: ReturnType<typeof checker.push>) => {
    for (const e of events) {
      latest.set(e.id, e);
      if (e.due) dueEvents.push(`${e.errorClass}@${key(e.location)}`);
    }
  };
  for (const e of cells) take(checker.push(e, tracker.push(trackerInput(e))));
  take(checker.end(tracker.end()));
  const all = [...latest.values()].filter((e) => e.state === "confirmed" || e.state === "uncertain");
  const notes: Note[] = all.filter((e) => !MEMORIZATION.has(e.errorClass)).map((e) => ({
    at: key(e.location), errorClass: e.errorClass, state: e.state, confidence: +e.confidence.toFixed(3),
    ...(e.expected !== undefined && { expected: e.expected }), ...(e.observed !== undefined && { observed: e.observed }),
  }));
  const flaggedAt = new Set(notes.filter((n) => n.errorClass === "madd_natural").map((n) => n.at));
  const madds: Madd[] = checker.durations().filter((r) => r.kind === "madd").map((r) => {
    const at = key(index.words[index.wordAt(r.ref)]);
    return { at, maddClass: MADD_HARAKAT[r.maddClass ?? 0]?.name ?? String(r.maddClass), frames: r.frames, span: r.to - r.from, final: r.ref === index.words[index.wordAt(r.ref)].end - 1, ratio: +r.ratio.toFixed(2),
      median: +(r.frames / r.ratio).toFixed(2), flagged: flaggedAt.has(at) };
  });
  const memorization = all.filter((e) => MEMORIZATION.has(e.errorClass) && e.state === "confirmed").map((e) => `${e.errorClass}@${key(e.location)}`);
  return { id, passage: `${key(passage.from)}-${key(passage.to)}`, words: words.length, notes, memorization, due: dueEvents, madds };
}

const files = readdirSync(dir).filter((f) => f.endsWith(".evidence.json")).sort();
const cases = files.map((f) => {
  const ev = JSON.parse(readFileSync(resolve(dir, f), "utf8"));
  if (!ev.cells?.length || !ev.cells.some((c: PhonemeEvidence) => c.heads)) throw new Error(`${f}: evidence has no heads (decode a v3 model)`);
  return runCase(basename(f, ".evidence.json"), ev.cells);
});

const notes = cases.reduce((s, c) => s + c.notes.length, 0), words = cases.reduce((s, c) => s + c.words, 0);
console.log(`${cases.length} cases, ${words} words, ${notes} pronunciation notes (${values.free ? "free" : "declared"})`);
if (values.out) writeFileSync(resolve(values.out), JSON.stringify({ mode: values.free ? "free" : "declared", config: pronunciation, cases }));
