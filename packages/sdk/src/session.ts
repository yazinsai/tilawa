import { EVENT_SCHEMA_VERSION, HeadsBuffer, TRACKER_ACQUIRE_MS, createChecker, createTracker, trackerInput } from "@tilawa/core";
import type {
  AyahRef,
  CapabilityEvent,
  CheckerRefinements,
  CheckerEvent,
  CheckerPolicy,
  DecodedPhoneme,
  EngineEvent,
  PhonemeEvidence,
  PhraseAsset,
  PronunciationConfig,
  ReferenceIndex,
  TrackerRefinements,
  WordRef,
} from "@tilawa/core";
import { Resampler } from "./audio.js";
import { capabilities } from "./capabilities.js";
import { addInsertionEvidence, insertionCells } from "./seam-insertion.js";
import { spliceContextFreeGaps } from "./gap-decode.js";
import { createListener } from "./listener.js";
import type { ListenerOptions } from "./listener.js";
import type { LoadedModel } from "./model.js";

export interface SessionPolicy {
  /** Decision 5: a self-correction (or a recovered skip) goes `suspected` then `resolved`; count it as a mistake? Default false. */
  countSelfCorrections?: boolean;
  /** When a suspected wrong or added word is confirmed. Default 2.5 s after it. */
  confirm?: CheckerPolicy["confirm"];
  /** Opt in to earlier confirmation of omissions in a declared passage once this many later words are heard correctly. */
  confirmOmission?: CheckerPolicy["confirmOmission"];
  /** Below this mean decoder confidence an error ends `uncertain`. Default 0.6. */
  minConfidence?: number;
  /** Opt in to confirming the omission of a very short word (مِن, لَا) on the early head's evidence. Default false. */
  confirmShortOmission?: boolean;
  /**
   * The tracker and checker see evidence in cells of this much audio on a fixed grid, so their events don't depend on
   * how the caller chunks audio or evidence. Default: one CTC frame (40 ms), so a cell is passed on as soon as it is decoded.
   */
  evidenceMs?: number;
  /**
   * Refinements of the 1.0.0-rc.1 engine's rules ({@link Refinements}): all on by default unless set `false`.
   */
  refinements?: Refinements;
  /**
   * Opt-in Pronunciation Mode (v3 models + `ref-v3`): in addition to memorization mistakes, checks aligned words for
   * makharij, harakat, shadda, madd and tajweed (`tafkheem`, `ghunna`, `qalqalah`). Pass `true` for calibrated
   * defaults or a {@link PronunciationConfig} to filter classes or tune thresholds. Default `false`.
   */
  pronunciation?: boolean | PronunciationConfig;
}

export type { PronunciationConfig };

/**
 * Refinements of the 1.0.0-rc.1 engine's rules: how it follows a reciter and what it marks. All on by default (set
 * `false` to turn off):
 * - Tracker declared-start (memorization): `declaredStart`, `declaredLeadIn`, `declaredMove`, `noLostBeforeLock`,
 *   `passageWindow`.
 * - Tracker lock: `consonantConfirm`, `rivalHold`, `restartNoEntry`.
 * - Checker: `omissionDue`.
 *
 * The checker's fields are {@link CheckerRefinements}'s, the tracker's {@link TrackerRefinements}'s.
 */
export interface Refinements extends CheckerRefinements, TrackerRefinements {}

export interface MemorizationPassage {
  surah: number;
  fromAyah: number;
  toAyah: number;
}

/** An inclusive ayah range in mushaf order, which can span consecutive surahs. */
export interface MemorizationRange {
  from: AyahRef;
  to: AyahRef;
}

export interface EngineOptions {
  reference: ReferenceIndex;
  phrases?: PhraseAsset;
  model: LoadedModel;
  listener?: ListenerOptions;
  /** Keep every evidence chunk the listener produced, for `Session.evidence()` (benchmarks, bug reports). */
  recordEvidence?: boolean;
}

export interface Session {
  readonly mode: "memorization" | "free";
  /** The declared passage's first and last words; null in free recitation. */
  readonly passage: { from: WordRef; to: WordRef } | null;
  readonly capabilities: CapabilityEvent;
  /** Called with every event, starting with `capabilities`. Returns an unsubscribe function. */
  subscribe(listener: (event: EngineEvent) => void): () => void;
  /** Microphone or file audio at any sample rate. */
  pushAudio(samples: Float32Array, sampleRate: number): Promise<EngineEvent[]>;
  /** Drains the listener and decides every open error, including warm-crop seam judgments when a teacher is installed. */
  end(): Promise<EngineEvent[]>;
  /** Evidence from another listener, bypassing the model; use `endEvidence` to finish. */
  pushEvidence(evidence: PhonemeEvidence): EngineEvent[];
  endEvidence(): EngineEvent[];
  /** Confirmed errors, plus resolved ones when the policy counts self-corrections. */
  mistakes(): CheckerEvent[];
  /** The evidence so far, when the engine records it; otherwise empty. */
  evidence(): PhonemeEvidence[];
}

export interface Engine {
  startMemorization(passage: MemorizationPassage | MemorizationRange, policy?: SessionPolicy): Session;
  startFreeRecitation(policy?: SessionPolicy): Session;
}

export function createEngine(options: EngineOptions): Engine {
  const { reference: index, phrases, model } = options;
  if (model.manifest.inventory !== index.inventoryId)
    throw new Error(`Model inventory ${model.manifest.inventory} does not match reference ${index.inventoryId}`);
  const caps: CapabilityEvent = {
    type: "capabilities",
    v: EVENT_SCHEMA_VERSION,
    modelVersion: model.manifest.id,
    referenceVersion: index.version,
    ...capabilities(model.supported),
  };

  function declare(p: MemorizationPassage | MemorizationRange) {
    const legacy = "surah" in p;
    const { from, to } = legacy ? {
      from: { surah: p.surah, ayah: p.fromAyah },
      to: { surah: p.surah, ayah: p.toAyah },
    } : p;
    if (!from || !to) throw new RangeError("A memorization range needs both ayah endpoints");
    const words = (ayah: AyahRef) => index.words.filter((w) => w.surah === ayah.surah && w.ayah === ayah.ayah && w.end > w.start);
    const first = words(from)[0];
    const last = words(to).at(-1);
    if (!first || !last || to.surah < from.surah || (to.surah === from.surah && to.ayah < from.ayah)) {
      const label = legacy ? `${p.surah}:${p.fromAyah}-${p.toAyah}` : `${from.surah}:${from.ayah}-${to.surah}:${to.ayah}`;
      throw new RangeError(`No passage ${label}`);
    }
    const ref = (w: WordRef): WordRef => ({ surah: w.surah, ayah: w.ayah, word: w.word });
    return { from: ref(first), to: ref(last) };
  }

  function start(mode: Session["mode"], passage: Session["passage"], policy: SessionPolicy = {}): Session {
    const trackerOptions = { mode, phrases, acquireMs: TRACKER_ACQUIRE_MS, refinements: policy.refinements, ...(passage && { passage }) };
    const tracker = createTracker(index, trackerOptions);
    const recordLegacyGaps = options.recordEvidence && !index.boundary;
    const useWordVerifier = !!(policy.pronunciation && model.wordVerifier && model.wordVerifier.spec.inventory === index.inventoryId);
    const pronCfg: PronunciationConfig = typeof policy.pronunciation === "object" ? policy.pronunciation : {};
    const checkerOptions = {
      phrases,
      policy: {
        confirmShortOmission: policy.confirmShortOmission,
        countResolved: policy.countSelfCorrections ?? false, confirm: policy.confirm, minConfidence: policy.minConfidence, refinements: policy.refinements,
        confirmOmission: policy.confirmOmission,
      },
      ...(passage && { passage }),
      ...(policy.pronunciation
        ? {
            mode: "pronunciation" as const,
            ...(typeof policy.pronunciation === "object" && { pronunciation: policy.pronunciation }),
            ...(useWordVerifier && { externalPronunciationVerifier: true }),
          }
        : {}),
    };
    const checker = createChecker(index, checkerOptions);
    const listener = createListener(model, { posteriors: true, ...(useWordVerifier && { keepFbank: true }), ...options.listener });
    const wordIndex = recordLegacyGaps ? new Map(index.words.map((w, i) => [`${w.surah}:${w.ayah}:${w.word}`, i])) : null;
    const locks: { wi: number; timeMs: number }[] = [];
    const noteLocks = (events: EngineEvent[]) => {
      if (!wordIndex) return;
      for (const ev of events) {
        if (ev.type !== "position" || ev.state !== "locked" || !ev.expected) continue;
        const wi = wordIndex.get(`${ev.expected.surah}:${ev.expected.ayah}:${ev.expected.word}`);
        if (wi !== undefined && locks.at(-1)?.wi !== wi) locks.push({ wi, timeMs: ev.timeMs });
      }
    };
    const rate = model.manifest.sampleRate;
    const pcmParts: Float32Array[] = [];
    let pcmResampler: Resampler | null = null;
    const keepAudio = (samples: Float32Array, sampleRate: number) => {
      if (!recordLegacyGaps && !model.insertionTeacher) return;
      let pcm = samples;
      if (sampleRate !== rate) {
        if (!pcmResampler || pcmResampler.from !== sampleRate) pcmResampler = new Resampler(sampleRate, rate);
        pcm = pcmResampler.push(samples);
      }
      if (pcm.length) pcmParts.push(Float32Array.from(pcm));
    };
    const subscribers = new Set<(e: EngineEvent) => void>();
    let queue = Promise.resolve();
    const emit = (events: EngineEvent[]) => {
      for (const e of events) for (const s of subscribers) s(e);
      return events;
    };
    const recorded: PhonemeEvidence[] = [];
    const auxiliaryMistakes: CheckerEvent[] = [];
    const cells = evidenceGrid(policy.evidenceMs ?? model.manifest.frameMs);
    const feed = (ready: PhonemeEvidence[]) => ready.flatMap(step);
    const step = (e: PhonemeEvidence) => {
      if (options.recordEvidence || model.insertionTeacher) recorded.push(e);
      // Posteriors feed the checker's local-window check only; the tracker runs on the decode.
      const out = tracker.push(trackerInput(e));
      if (recordLegacyGaps) noteLocks(out);
      return emit([...out, ...checker.push(e, out)]);
    };
    const finish = () => {
      const out = tracker.end();
      if (recordLegacyGaps) noteLocks(out);
      return emit([...out, ...checker.end(out)]);
    };
    const verifyQueuedWords = async (): Promise<EngineEvent[]> => {
      if (!useWordVerifier || !model.wordVerifier) return [];
      const words = checker.drainPronunciationWords();
      if (!words.length) return [];
      const emittedVerified: EngineEvent[] = [];
      for (const site of words) {
        const judgments = await model.wordVerifier.verifyWord(
          site,
          listener.fbankSlice,
          listener.frames,
          index,
          pronCfg,
        );
        if (judgments.length) {
          emittedVerified.push(...emit(checker.applyPronunciationJudgments(judgments)));
        }
      }
      return emittedVerified;
    };
    /** Audio calls run one at a time even when the caller doesn't await them (an AudioWorklet callback won't). */
    const serial = <T>(f: () => Promise<T>) => {
      const run = queue.then(f);
      queue = run.then(() => undefined, () => undefined);
      return run;
    };
    return {
      mode,
      passage,
      capabilities: caps,
      subscribe(fn) {
        subscribers.add(fn);
        fn(caps);
        return () => subscribers.delete(fn);
      },
      pushAudio: (samples, sampleRate) =>
        serial(async () => {
          keepAudio(samples, sampleRate);
          const e = await listener.push(samples, sampleRate);
          if (e) cells.add(e);
          const out = feed(cells.ready(listener.decoded));
          const verified = await verifyQueuedWords();
          return verified.length ? [...out, ...verified] : out;
        }),
      end: () =>
        serial(async () => {
          if (pcmResampler) {
            const tail = pcmResampler.flush();
            if (tail.length) pcmParts.push(Float32Array.from(tail));
          }
          const e = await listener.end();
          if (e) cells.add(e);
          const events = [...feed(cells.rest()), ...finish()];
          const verified = await verifyQueuedWords();
          if (verified.length) events.push(...verified);
          if (pcmParts.length) {
            const n = pcmParts.reduce((s, p) => s + p.length, 0);
            const audio = new Float32Array(n);
            let o = 0;
            for (const part of pcmParts) {
              audio.set(part, o);
              o += part.length;
            }
            const spliced = recordLegacyGaps && locks.length > 1
              ? await spliceContextFreeGaps(model, audio, rate, recorded, locks, index) : recorded;
            const enriched = await addInsertionEvidence(model, audio, spliced, index, phrases);
            recorded.splice(0, recorded.length, ...enriched);
            if (model.insertionTeacher) {
              // Auxiliary replay cannot replace primary events or change the live tracker.
              // Only newly certified seam additions are published at end().
              const reviewTracker = createTracker(index, trackerOptions);
              const review = createChecker(index, checkerOptions);
              for (const e of insertionCells(enriched)) review.push(e, reviewTracker.push(trackerInput(e)));
              review.end(reviewTracker.end());
              const known = new Set(checker.mistakes().filter(e => e.errorClass === "added_word")
                .map(e => JSON.stringify(e.location)));
              const certificates = enriched.flatMap(e => e.phonemes.flatMap(p => p.seamInsertions ?? []));
              for (const e of review.mistakes()) {
                if (e.errorClass !== "added_word" || known.has(JSON.stringify(e.location)) ||
                  !certificates.some(c => c.marginal > 0.5 && c.observed === e.observed &&
                    c.word.surah === e.location.surah && c.word.ayah === e.location.ayah && c.word.word === e.location.word)) continue;
                auxiliaryMistakes.push(e);
                known.add(JSON.stringify(e.location));
              }
              events.push(...emit(auxiliaryMistakes));
            }
          }
          return events;
        }),
      pushEvidence: (e) => {
        cells.add(e);
        const decoded = e.posteriors && e.posteriors.startFrame + e.posteriors.nFrames;
        return feed(cells.ready(decoded));
      },
      endEvidence: () => [...feed(cells.rest()), ...finish()],
      mistakes: () => [...checker.mistakes(), ...auxiliaryMistakes],
      evidence: () => options.recordEvidence ? recorded : [],
    };
  }

  return {
    startMemorization: (p, policy) => start("memorization", declare(p), policy),
    startFreeRecitation: (policy) => start("free", null, policy),
  };
}

/**
 * Cuts an evidence stream into cells of `ms` audio by phoneme start, whatever chunks it arrives in. A cell is ready once
 * a phoneme from a later cell arrives or decoding has passed its end.
 */
function evidenceGrid(ms: number) {
  let held: DecodedPhoneme[] = [];
  let frameMs = 0;
  let inventory = "";
  let post: { k: number; startFrame: number; ids: number[]; probs: number[] } | null = null;
  const heads = new HeadsBuffer();
  const cellOf = (frame: number) => Math.floor((frame * frameMs) / ms);
  const cut = (n: number, until: number, decodedTo?: number): PhonemeEvidence => {
    const e: PhonemeEvidence = { inventory, frameMs, phonemes: held.slice(0, n), ...(decodedTo !== undefined && { decodedTo }) };
    held = held.slice(n);
    if (post) {
      const take = Math.max(0, Math.min(until, post.startFrame + post.ids.length / post.k) - post.startFrame);
      e.posteriors = { k: post.k, startFrame: post.startFrame, nFrames: take, ids: post.ids.splice(0, take * post.k), probs: post.probs.splice(0, take * post.k) };
      post.startFrame += take;
      if (heads.length) {
        const h = heads.take(take);
        if (h) e.heads = h;
      }
    }
    return e;
  };
  return {
    add(e: PhonemeEvidence) {
      frameMs = e.frameMs;
      inventory = e.inventory;
      held.push(...e.phonemes);
      if (e.posteriors) {
        post ??= { k: e.posteriors.k, startFrame: e.posteriors.startFrame, ids: [], probs: [] };
        post.ids.push(...Array.from(e.posteriors.ids));
        post.probs.push(...Array.from(e.posteriors.probs));
      }
      if (e.heads) heads.add(e.heads);
    },
    /** Complete cells; `decoded`: the first frame whose phonemes may still be coming, when the source knows it. */
    ready(decoded?: number): PhonemeEvidence[] {
      const out: PhonemeEvidence[] = [];
      while (held.length) {
        const c = cellOf(held[0].start);
        const n = held.findIndex((p) => cellOf(p.start) > c);
        if (n < 0 && !(decoded !== undefined && cellOf(decoded) > c)) break;
        const end = Math.ceil(((c + 1) * ms) / frameMs);
        out.push(cut(n < 0 ? held.length : n, n < 0 ? end : held[n].start, end));
      }
      return out;
    },
    rest(): PhonemeEvidence[] {
      const out = this.ready();
      if (held.length || post?.ids.length) out.push(cut(held.length, Infinity));
      return out;
    },
  };
}
