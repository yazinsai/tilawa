/**
 * Tilawa v6 local acoustic verifier ONNX runtime wrapper (`V6-007`, `V6-015`, `V6-018`).
 *
 * Implements full-coverage candidate generation & verification:
 * 1. Every aligned word (including confidently accepted words!) -> catches BOTH pronunciation
 *    mistakes AND auto-corrected memorization `wrong_word` mistakes.
 * 2. Every neighboring word gap (including zero-duration gaps!) -> catches missed `omitted_word`s
 *    and distinguishes true omissions from pauses/coughs.
 * 3. Every unassigned speech span (between locked words or outside expected words) -> catches
 *    missed `added_word`s while respecting repeats/restarts.
 *
 * Uses 83-dim streaming speech-only running CMVN (`RunningCmvnBuffer`), 3 v6 heads ONLY
 * (`verifier_phonemes`, `verifier_holds`, `verifier_quality`), and `evaluateV6Gate`.
 */

import { confusionClass, ctcNll, evaluateV6Gate, defaultV6GateConfig } from "@tilawa/core";
import type { ReferenceIndex, V6DecisionClass, V6GateConfig, V6GateFeatures, V6GateResult } from "@tilawa/core";
import type { InferenceBackend } from "./model.js";
import type { RunningCmvnBuffer } from "./v6-cmvn.js";

export interface V6VerifierManifest {
  schema: "tilawa.v6.verifier/1";
  id: string;
  inventory: string;
  vocabSize: number;
  tokens: string; // compact_tokens (length vocabSize - 1; id 1..vocabSize-1)
  frameMs: 20;
  inDim?: 82 | 83;
  streamShift10ms?: number;
}

export interface V6CandidateSpan {
  kind: "aligned_word" | "word_gap" | "unassigned_speech" | "skipped_span";
  /** Target word index in `ReferenceIndex.words` (for `aligned_word`, first omitted word in `word_gap`, or first word in `skipped_span`). */
  wi: number;
  /** Inclusive last word index for `word_gap` (1–2 missing words) or `skipped_span` (`endWi >= wi`). */
  endWi?: number;
  /** Optional single neighboring words for 1–3 word acoustic context. */
  prevWi?: number | null;
  nextWi?: number | null;
  /** Optional multi-word left/right flank word indices (`[L..first-1]` and `[last+1..R]`) for boundary-immune memorization vetting. */
  leftWis?: readonly number[];
  rightWis?: readonly number[];
  /** Checker's observed phoneme hint for `unassigned_speech` (`added_word`). */
  observedHint?: string;
  /** Physical speech occupancy ratio `(speech(L..R) - D(L) - D(R)) / D(skip)` for `skipped_span` (`~0` true skip, `~1` false skip). */
  occupancyRatio?: number;
  /** Optional 20 ms VAD buffer for silence compression when cross-ayah pauses push a crop past 600 frames. */
  vad20?: Float32Array;
  total20?: number;
  /** 10 ms frame range of the target word in the session's `RunningCmvnBuffer`. */
  start10ms: number;
  end10ms: number;
  /** Optional 1-3 word phrase 10 ms frame range (`prevWi`..`nextWi`) for boundary-immune contextual verification. */
  phraseStart10ms?: number;
  phraseEnd10ms?: number;
  /** Streaming 40 ms LLR & VAD stats computed by the streaming pass. */
  streamLlr: number;
  /** Optional site-local stream CTC NLL scorer on this word's/phrase's 40 ms posteriors. */
  streamSeqNll?: (ids: number[], repeats?: ReadonlyArray<readonly [number, number]>) => number;
  /** Optional greedy token-ID decode from streaming 40 ms posteriors over the phrase span (for > 4.0 s speech crops). */
  streamPhraseHyp?: readonly number[];
  vadRecitationProb: number;
  vadNonSpeechProb: number;
  declaredMode: boolean;
  /** True when the reciter stopped (*waqf*) after this word (pause >= 200 ms or ayah-final stop); false in continuous *wasl*. */
  pausedAfter?: boolean;
  /** True when this word starts a recitation phrase (clip start, ayah start, or after a pause) — enables hamzat al-wasl onset. */
  pausedBefore?: boolean;
  /** True when `prevWi` / left flank starts a recitation phrase (enables hamzat al-wasl onset). */
  prevPausedBefore?: boolean;
  /** True when the reciter paused or stopped after `nextWi` / right flank (enables *waqf* ending). */
  nextPausedAfter?: boolean;
}

export interface V6VerificationFinding {
  kind: V6CandidateSpan["kind"];
  wi: number;
  errorClass: V6DecisionClass;
  gate: V6GateResult;
  features: V6GateFeatures;
  verifierLlr: number;
  verifierEditRatio: number;
  holdPeakProb: number;
  holdDurationRatio: number;
  signalQuality: number;
  observedTokens: string;
  /** Expected single phoneme token at the winning phoneme-edit site, when applicable. */
  expectedToken?: string;
  /** Observed/alternate single phoneme token at the winning phoneme-edit site, when applicable. */
  observedToken?: string;
  /** True when a single-letter swap matched a different attested Quran word and was promoted to `wrong_word`. */
  lexicalWordSwap?: boolean;
}

export interface V6Verifier {
  readonly manifest: V6VerifierManifest;
  readonly backend: InferenceBackend;
  verifyCandidate(
    span: V6CandidateSpan,
    cmvn: RunningCmvnBuffer,
    index: ReferenceIndex,
    gateCfg?: V6GateConfig,
    opts?: { includePass?: boolean },
  ): Promise<V6VerificationFinding[]>;
  release(): Promise<void>;
}

const CROP_PAD_10MS = 12; // ±120 ms context around word/gap edges
const SHORT_VOWELS = new Set(["a", "i", "u"]);
const LONG_VOWELS = new Set(["ā", "ī", "ū"]);
const LONG_TO_SHORT: Readonly<Record<string, string>> = { "ā": "a", "ī": "i", "ū": "u" };
const TAFKHEEM_PAIR = new Set(["ل:ɫ", "ɫ:ل", "ر:ʀ", "ʀ:ر"]);
const QALQALAH_PAIR = new Set(["ق:Q", "Q:ق", "ط:T", "T:ط", "ب:B", "B:ب", "ج:J", "J:ج", "د:D", "D:د"]);
const QALQALAH_CHARS = new Set(["Q", "T", "B", "J", "D"]);
/** How much better `B` fits than plain `ب` on a normally released ayah-final ب (mean of 56 correct ayahs, 21 reciters). */
const BA_RELEASE_LLR = 9;
/**
 * How much better (nats) a word opening with `و` must fit with `ف`, or the reverse, to be reported. The `makharij` bar is
 * set for near sounds; these two sound nothing alike.
 */
const WAW_FA_LLR = 5;
const LEXICAL_ALLOPHONE_BASE: Readonly<Record<string, string>> = {
  "ɫ": "ل", "ʀ": "ر", "ŋ": "ن", "ɱ": "م",
  Q: "ق", T: "ط", B: "ب", J: "ج", D: "د",
};

/** Allophone-folded, trailing-haraka-stripped lexical key for whole-Quran word lookup. */
function lexicalWordKey(phonemes: string): string {
  let out = "";
  for (let i = 0; i < phonemes.length; i++) {
    const raw = phonemes[i];
    if (raw === "§") continue;
    const ch = LEXICAL_ALLOPHONE_BASE[raw] ?? raw;
    if (LONG_VOWELS.has(ch) && out.endsWith(ch)) continue;
    out += ch;
  }
  if (out.length > 1 && SHORT_VOWELS.has(out[out.length - 1])) {
    out = out.slice(0, -1);
  }
  return out;
}

const knownQuranWordsCache = new WeakMap<ReferenceIndex, Set<string>>();

/** Lazily indexed set of every attested Quran word form in `index` (allophone-folded, waqf/wasl invariant). */
function knownQuranLexicalKeys(index: ReferenceIndex): Set<string> {
  let cached = knownQuranWordsCache.get(index);
  if (cached) return cached;
  cached = new Set<string>();
  const add = (raw: string | undefined) => {
    if (!raw) return;
    const k = lexicalWordKey(raw);
    if (k.length >= 2) cached!.add(k);
  };
  for (let wi = 0; wi < index.words.length; wi++) {
    const w = index.words[wi];
    add(index.phonemes.slice(w.start, w.end));
    for (const f of index.wordForms?.[wi] ?? []) add(f);
    for (const f of index.waqfForms?.[wi] ?? []) add(f);
    add(index.waslForms?.[wi]);
    for (const f of index.isolatedWordForms?.[wi] ?? []) add(f);
  }
  knownQuranWordsCache.set(index, cached);
  return cached;
}

function ownWordLexicalKeys(index: ReferenceIndex, wi: number): Set<string> {
  const out = new Set<string>();
  const w = index.words[wi];
  const add = (raw: string | undefined) => {
    if (!raw) return;
    const k = lexicalWordKey(raw);
    if (k) out.add(k);
  };
  add(index.phonemes.slice(w.start, w.end));
  for (const f of index.wordForms?.[wi] ?? []) add(f);
  for (const f of index.waqfForms?.[wi] ?? []) add(f);
  add(index.waslForms?.[wi]);
  for (const f of index.isolatedWordForms?.[wi] ?? []) add(f);
  return out;
}

function isAttestedLexicalWordSwap(
  index: ReferenceIndex,
  wi: number,
  pClass: V6DecisionClass,
  expCh: string | undefined,
  obsCh: string | undefined,
  altWordStr: string | undefined,
): boolean {
  if (!expCh || !obsCh || !altWordStr) return false;
  // Promote written-letter swaps that produce a different attested Quran word:
  // - long-vowel letter swaps (ā ↔ ī ↔ ū, e.g. الظالمون → الظالمين), never vowel-length shortening;
  // - non-makharij consonant swaps (e.g. تعلمون → يعلمون, ربهم → ربكم), preserving classic makharij pairs (ق/ك, ص/س, ع/ء) as pronunciation notes.
  const eligible =
    (pClass === "long_vowel" && LONG_VOWELS.has(expCh) && LONG_VOWELS.has(obsCh)) ||
    (pClass === "makharij" && confusionClass(expCh, obsCh) === null);
  if (!eligible) return false;
  const altKey = lexicalWordKey(altWordStr);
  if (altKey.length < 2) return false;
  if (ownWordLexicalKeys(index, wi).has(altKey)) return false;
  return knownQuranLexicalKeys(index).has(altKey);
}

/** The word's opening `و` read as `ف`, or the reverse. */
function isWawFaSwap(index: ReferenceIndex, wi: number, expCh?: string, obsCh?: string, altWordStr?: string): boolean {
  const pair = `${expCh}${obsCh}`;
  return (pair === "وف" || pair === "فو") && index.phonemes[index.words[wi].start] === expCh && altWordStr?.[0] === obsCh;
}

const MAX_VERIFIER_FRAMES_10MS = 600; // Verifier hard max (6.0 s)
const RELIABLE_SKIP_VERIFIER_FRAMES_10MS = 400; // Above 4.0 s of solid speech, local verifier collapses middle phonemes -> use streaming posteriors!
const RELIABLE_ADDED_VERIFIER_FRAMES_10MS = 450; // Above 4.5 s of solid speech (multi-word added phrase) -> use streaming posteriors!

function safeLlr(a: number, b: number): number {
  if (!Number.isFinite(a) && !Number.isFinite(b)) return 0;
  if (!Number.isFinite(a)) return 60;
  if (!Number.isFinite(b)) return -60;
  return Math.max(-60, Math.min(60, a - b));
}

function dedupeIdSeqs(seqs: number[][], maxCount = 4): number[][] {
  const out: number[][] = [];
  const seen = new Set<string>();
  for (const s of seqs) {
    if (!s.length) continue;
    const k = s.join(",");
    if (seen.has(k)) continue;
    seen.add(k);
    out.push(s);
    if (out.length >= maxCount) break;
  }
  return out;
}

function greedyDecode(logProbs: Float32Array, t20: number, V: number, ignoreId = -1): number[] {
  const out: number[] = [];
  let prev = -1;
  for (let t = 0; t < t20; t++) {
    const off = t * V;
    let best = 0;
    let bestV = logProbs[off];
    for (let v = 1; v < V; v++) {
      if (logProbs[off + v] > bestV) {
        bestV = logProbs[off + v];
        best = v;
      }
    }
    if (best !== prev && best !== 0 && best !== ignoreId) out.push(best);
    prev = best;
  }
  return out;
}

function editDistanceIds(a: number[], b: number[]): number {
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  let cur = new Array<number>(b.length + 1);
  for (let i = 1; i <= a.length; i++) {
    cur[0] = i;
    for (let j = 1; j <= b.length; j++) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    [prev, cur] = [cur, prev];
  }
  return prev[b.length];
}

interface EditOp {
  op: "sub" | "del" | "ins";
  expIdx: number; // position in expected (0..a.length)
  expId: number;  // 0 for ins
  hypId: number;  // 0 for del
}

function computeFlankFit(leftIds: number[], rightIds: number[], hyp: number[]): number {
  const denom = leftIds.length + rightIds.length;
  if (denom === 0) return 1.0;
  const leftHyp = leftIds.length ? hyp.slice(0, Math.min(hyp.length, leftIds.length + 2)) : [];
  const rightHyp = rightIds.length ? hyp.slice(Math.max(0, hyp.length - rightIds.length - 2)) : [];
  const edL = leftIds.length ? editDistanceIds(leftIds, leftHyp) : 0;
  const edR = rightIds.length ? editDistanceIds(rightIds, rightHyp) : 0;
  return Math.max(0, Math.min(1, 1 - (edL + edR) / denom));
}

function editBacktrace(a: number[], b: number[]): EditOp[] {
  const n = a.length;
  const m = b.length;
  const dp: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0));
  for (let i = 0; i <= n; i++) dp[i][0] = i;
  for (let j = 0; j <= m; j++) dp[0][j] = j;
  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      const sub = dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1);
      dp[i][j] = Math.min(sub, dp[i - 1][j] + 1, dp[i][j - 1] + 1);
    }
  }
  const ops: EditOp[] = [];
  let i = n;
  let j = m;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)) {
      if (a[i - 1] !== b[j - 1]) {
        ops.push({ op: "sub", expIdx: i - 1, expId: a[i - 1], hypId: b[j - 1] });
      }
      i--;
      j--;
    } else if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
      ops.push({ op: "del", expIdx: i - 1, expId: a[i - 1], hypId: 0 });
      i--;
    } else {
      ops.push({ op: "ins", expIdx: i, expId: 0, hypId: b[j - 1] });
      j--;
    }
  }
  return ops.reverse();
}

function classifyPhonemeEdit(expCh: string, hypCh: string): V6DecisionClass {
  if (expCh && hypCh) {
    const pair = `${expCh}:${hypCh}`;
    if (TAFKHEEM_PAIR.has(pair)) return "tafkheem";
    if (QALQALAH_PAIR.has(pair)) return "qalqalah";
    if (LONG_VOWELS.has(expCh) || LONG_VOWELS.has(hypCh)) return "long_vowel";
    if (SHORT_VOWELS.has(expCh) && SHORT_VOWELS.has(hypCh)) return "short_vowel";
    return "makharij";
  }
  const ch = expCh || hypCh;
  if (QALQALAH_CHARS.has(ch)) return "qalqalah";
  if (LONG_VOWELS.has(ch)) return "long_vowel";
  if (SHORT_VOWELS.has(ch)) return "short_vowel";
  return "makharij";
}

function applySingleEdit(expIds: number[], e: EditOp): number[] {
  if (e.op === "sub") {
    const alt = expIds.slice();
    alt[e.expIdx] = e.hypId;
    return alt;
  }
  if (e.op === "del") {
    return [...expIds.slice(0, e.expIdx), ...expIds.slice(e.expIdx + 1)];
  }
  return [...expIds.slice(0, e.expIdx), e.hypId, ...expIds.slice(e.expIdx)];
}

export function createV6Verifier(manifest: V6VerifierManifest, backend: InferenceBackend): V6Verifier {
  const charToId = new Map<string, number>();
  const idToChar: string[] = [""];
  for (let i = 0; i < manifest.tokens.length; i++) {
    const ch = manifest.tokens[i];
    charToId.set(ch, i + 1);
    idToChar.push(ch);
  }
  const V = manifest.vocabSize;
  const shift10 = manifest.streamShift10ms ?? 0;
  const nsId = charToId.get("§") ?? -1;

  const encode = (s: string): number[] => {
    const out: number[] = [];
    for (const ch of s) {
      const id = charToId.get(ch);
      if (id !== undefined && id > 0 && id !== nsId) out.push(id);
    }
    return out;
  };

  const isAyahEndWord = (index: ReferenceIndex, wi: number): boolean => {
    const w = index.words[wi];
    const next = index.words[wi + 1];
    return !next || next.ayah !== w.ayah || next.surah !== w.surah;
  };

  /**
   * Wasl/Waqf-conditioned legal forms:
   * - In continuous *wasl* (`isWaqf === false`): NEVER include vowel-less *waqf* forms (prevents masking
   *   final-vowel errors like `مَـٰلِكُ`, `أَنْعَمْتُ`, `ٱلرَّحْمَـٰنُ`, `تَذْكِرَةٌ`); for ayah-final words
   *   joined into the next ayah, include `waslForms[wi]` (`we`).
   * - In pausal *waqf* (`isWaqf === true`): use exact `waqfForms[wi]` (plus ayah-final `base`, which is
   *   already pausal in `ref-v6`), preventing *wasl* expectations from causing false flags at stops.
   * - A *hamzat al-wasl* is said only when starting on the word. `ref-v6` writes it on the first word of an ayah, so
   *   without a pause before it (`isPhraseStart === false`) each form is also legal without it (*ar-raḥīmi l-ḥamdu*).
   */
  const legalFormsOf = (
    index: ReferenceIndex,
    wi: number,
    isWaqf?: boolean,
    isPhraseStart = false,
  ): string[] => {
    const forms = writtenFormsOf(index, wi, isWaqf, isPhraseStart);
    if (isPhraseStart || !index.wordText?.[wi]?.startsWith("ٱ")) return forms;
    const joined = forms.filter((f) => f[0] === "ء" && SHORT_VOWELS.has(f[1])).map((f) => f.slice(2));
    // The lam of ٱللَّه is light after a kasra.
    return [...new Set([...forms, ...joined, ...joined.filter((f) => f[0] === "ɫ").map((f) => "ل" + f.slice(1))])];
  };

  const writtenFormsOf = (
    index: ReferenceIndex,
    wi: number,
    isWaqf?: boolean,
    isPhraseStart = false,
  ): string[] => {
    const w = index.words[wi];
    const base = index.phonemes.slice(w.start, w.end);
    const ayahEnd = isAyahEndWord(index, wi);
    const out: string[] = [];
    const add = (s: string | undefined) => {
      if (s && !out.includes(s)) out.push(s);
    };
    const iso = index.isolatedWordForms?.[wi];
    const hamzaPrefix =
      isPhraseStart &&
      iso &&
      iso.length >= 2 &&
      iso[0] === "ء" &&
      SHORT_VOWELS.has(iso[1]) &&
      !base.startsWith("ء")
        ? iso.slice(0, 2)
        : "";
    if (isWaqf === true) {
      const wq = index.waqfForms?.[wi];
      if (wq && wq.length) {
        for (const f of wq) {
          add(f);
          if (hamzaPrefix && !f.startsWith("ء")) add(hamzaPrefix + f);
        }
      }
      if (hamzaPrefix) {
        add(iso);
        add(hamzaPrefix + base);
      }
      // At an ayah-end stop, `base` in ref-v6 is already pausal; mid-ayah, a brief breath
      // pause may leave a reader with either the pausal or connected ending, so allow `base`
      // as well on mid-ayah pauses to avoid false warnings on natural phrasing pauses.
      add(base);
      return out;
    }
    if (isWaqf === false) {
      if (ayahEnd) {
        const ws = index.waslForms?.[wi];
        add(ws);
        if (hamzaPrefix && ws && !ws.startsWith("ء")) add(hamzaPrefix + ws);
      }
      if (hamzaPrefix) add(hamzaPrefix + base);
      add(base);
      return out;
    }
    // Unspecified (e.g. word_gap check): allow all legal forms
    add(base);
    if (hamzaPrefix) add(hamzaPrefix + base);
    const forms = index.wordForms?.[wi];
    if (forms) {
      for (const f of forms) add(f);
    }
    return out;
  };

  const pushIfEmit = (
    findings: V6VerificationFinding[],
    includePass: boolean,
    kind: V6CandidateSpan["kind"],
    wi: number,
    errorClass: V6DecisionClass,
    features: V6GateFeatures,
    gateCfg: V6GateConfig,
    observedTokens: string,
  ) => {
    const gate = evaluateV6Gate(errorClass, features, gateCfg);
    if (includePass || gate.state !== "pass") {
      findings.push({
        kind,
        wi,
        errorClass,
        gate,
        features,
        verifierLlr: features.verifierLlr,
        verifierEditRatio: features.verifierEditRatio,
        holdPeakProb: features.holdPeakProb,
        holdDurationRatio: features.holdDurationRatio,
        signalQuality: features.signalQuality,
        observedTokens,
      });
    }
  };

  const bInputs = (backend as { inputNames?: readonly string[] }).inputNames;
  const useCtxMask = manifest.inDim === 83 || Boolean(bInputs?.includes("feats_83"));
  const pad10 = useCtxMask ? 16 : CROP_PAD_10MS;

  /**
   * Build up to `maxCands` legal phoneme-ID realizations for a contiguous flank word list `wis`.
   * Skips zero-length reference words, keeps interior words canonical, and allows pause/hamza
   * variation on boundary words without combinatorial explosion.
   */
  const encodeFlankCands = (
    index: ReferenceIndex,
    wis: readonly number[],
    opts: { allowStartHamza?: boolean; allowEndWaqf?: boolean; maxCands?: number },
  ): number[][] => {
    const valid = wis.filter((i) => i >= 0 && i < index.words.length && index.words[i].end > index.words[i].start);
    if (!valid.length) return [];
    const maxCands = opts.maxCands ?? 4;
    if (valid.length === 1) {
      const wi = valid[0];
      const forms = opts.allowEndWaqf
        ? legalFormsOf(index, wi, undefined, Boolean(opts.allowStartHamza))
        : legalFormsOf(index, wi, false, Boolean(opts.allowStartHamza));
      return dedupeIdSeqs(forms.map(encode), maxCands);
    }
    const firstForms = dedupeIdSeqs(
      legalFormsOf(index, valid[0], false, Boolean(opts.allowStartHamza)).map(encode),
      2,
    );
    const midIds: number[] = [];
    for (let k = 1; k < valid.length - 1; k++) {
      const w = index.words[valid[k]];
      midIds.push(...encode(index.phonemes.slice(w.start, w.end)));
    }
    const lastWi = valid[valid.length - 1];
    const lastForms = dedupeIdSeqs(
      (opts.allowEndWaqf ? legalFormsOf(index, lastWi, undefined, false) : legalFormsOf(index, lastWi, false, false)).map(encode),
      2,
    );
    const out: number[][] = [];
    for (const f of firstForms) {
      for (const l of lastForms) {
        out.push([...f, ...midIds, ...l]);
      }
    }
    return dedupeIdSeqs(out, maxCands);
  };

  /** Encode Surah 1 Ayah 1 (Basmalah) phoneme IDs if present in the reference index. */
  const basmalahIdsOf = (index: ReferenceIndex): number[] => {
    const ids: number[] = [];
    for (let i = 0; i < Math.min(8, index.words.length); i++) {
      const w = index.words[i];
      if (w.surah !== 1 || w.ayah !== 1) break;
      ids.push(...encode(index.phonemes.slice(w.start, w.end)));
    }
    return ids;
  };

  return {
    manifest,
    backend,
    async verifyCandidate(span, cmvn, index, gateCfg = defaultV6GateConfig(), opts = {}) {
      const includePass = Boolean(opts.includePass);
      const tgtStart = Math.max(0, span.start10ms - shift10);
      const tgtEnd = Math.max(tgtStart + 4, span.end10ms - shift10);
      const resolvedLeftWis: number[] =
        span.leftWis && span.leftWis.length
          ? [...span.leftWis]
          : span.prevWi != null && span.prevWi >= 0 && span.prevWi < index.words.length
            ? [span.prevWi]
            : [];
      const resolvedRightWis: number[] =
        span.rightWis && span.rightWis.length
          ? [...span.rightWis]
          : span.nextWi != null && span.nextWi >= 0 && span.nextWi < index.words.length
            ? [span.nextWi]
            : [];
      const usePhraseCtx =
        (span.kind === "aligned_word" ||
          span.kind === "word_gap" ||
          span.kind === "skipped_span" ||
          span.kind === "unassigned_speech") &&
        span.phraseStart10ms != null &&
        span.phraseEnd10ms != null &&
        span.phraseEnd10ms > span.phraseStart10ms &&
        (resolvedLeftWis.length > 0 || resolvedRightWis.length > 0);
      const cropMaskStart = usePhraseCtx ? Math.max(0, span.phraseStart10ms! - shift10) : tgtStart;
      const cropMaskEnd = usePhraseCtx ? Math.max(cropMaskStart + 4, span.phraseEnd10ms! - shift10) : tgtEnd;
      const s10 = Math.max(0, cropMaskStart - pad10);
      const e10 = Math.max(s10 + 16, cropMaskEnd + pad10);
      // Cap verifier crops at 600 frames (6.0 s). Compress interior pauses > 300 ms on multi-word
      // memorization spans (`word_gap`, `skipped_span`, `unassigned_speech`), NEVER on `aligned_word`
      // so prosodic hold frame indices `(tgtStart - s10) / 2` always stay exact.
      const crop = cmvn.sliceWithSilenceTrim(
        s10,
        e10,
        cropMaskStart,
        cropMaskEnd,
        span.vad20,
        span.total20 ?? 0,
        16,
        MAX_VERIFIER_FRAMES_10MS,
        30,
        span.kind === "aligned_word" ? Infinity : 350,
      );
      if (!crop) return [];

      // Long solid-speech spans (> 4.0 s on skipped_span, > 4.5 s on unassigned_speech) exceed the local
      // verifier's reliable multi-word decoding horizon (causing middle-phoneme collapse). Score exact
      // symmetric contrast directly on the streaming 40 ms posteriors (`streamSeqNll`), which never collapse!
      if (span.kind === "skipped_span" && crop.trimmedFrames > RELIABLE_SKIP_VERIFIER_FRAMES_10MS) {
        if (!usePhraseCtx || !resolvedLeftWis.length || !resolvedRightWis.length) return [];
        const occ = span.occupancyRatio ?? 1.0;
        const endWi = Math.max(span.wi, Math.min(index.words.length - 1, span.endWi ?? span.wi + 1));
        const skipIds: number[] = [];
        for (let k = span.wi; k <= endWi; k++) {
          const w = index.words[k];
          if (w && w.end > w.start) skipIds.push(...encode(index.phonemes.slice(w.start, w.end)));
        }
        if (!skipIds.length) return [];
        let verifierLlr = occ >= 0.5 ? -20.0 : 0.0;
        let editRatio = Math.max(0, Math.min(1, 1.0 - occ));
        let obsStr = "";
        if (span.streamSeqNll) {
          const leftCands = encodeFlankCands(index, resolvedLeftWis, {
            allowStartHamza: Boolean(span.prevPausedBefore ?? index.words[resolvedLeftWis[0]]?.word === 1),
            allowEndWaqf: true,
            maxCands: 4,
          });
          const rightCands = encodeFlankCands(index, resolvedRightWis, {
            allowStartHamza: true,
            allowEndWaqf: true,
            maxCands: 4,
          });
          if (leftCands.length && rightCands.length) {
            let bestWithoutNll = Infinity;
            let bestWithoutIds: number[] = [...leftCands[0], ...rightCands[0]];
            for (const pIds of leftCands) {
              for (const nIds of rightCands) {
                const cand = [...pIds, ...nIds];
                const nll = span.streamSeqNll(cand);
                if (nll < bestWithoutNll) {
                  bestWithoutNll = nll;
                  bestWithoutIds = cand;
                }
              }
            }
            let bestWithNll = Infinity;
            let bestWithIds: number[] = [...leftCands[0], ...skipIds, ...rightCands[0]];
            for (const pIds of leftCands) {
              for (const nIds of rightCands) {
                const cand = [...pIds, ...skipIds, ...nIds];
                const nll = span.streamSeqNll(cand);
                if (nll < bestWithNll) {
                  bestWithNll = nll;
                  bestWithIds = cand;
                }
              }
            }
            verifierLlr = safeLlr(bestWithNll, bestWithoutNll);
            const sHyp = span.streamPhraseHyp ? [...span.streamPhraseHyp] : [];
            obsStr = sHyp.map((id) => idToChar[id] ?? "").join("");
            if (!Number.isFinite(bestWithNll) && Number.isFinite(bestWithoutNll)) {
              editRatio = 1.0;
            } else if (sHyp.length > 0) {
              editRatio = Math.max(
                0,
                Math.min(1, (editDistanceIds(bestWithIds, sHyp) - editDistanceIds(bestWithoutIds, sHyp)) / Math.max(1, skipIds.length)),
              );
            }
          }
        }
        const features: V6GateFeatures = {
          verifierLlr,
          streamLlr: span.streamLlr,
          holdDurationRatio: Math.max(0, Math.min(1, occ)),
          holdPeakProb: 1,
          vadRecitationProb: span.vadRecitationProb,
          vadNonSpeechProb: span.vadNonSpeechProb,
          signalQuality: 1.0,
          verifierEditRatio: editRatio,
          declaredMode: span.declaredMode,
        };
        const findings: V6VerificationFinding[] = [];
        pushIfEmit(findings, includePass, span.kind, span.wi, "skipped_passage", features, gateCfg, obsStr);
        return findings;
      }

      if (span.kind === "unassigned_speech" && crop.trimmedFrames > RELIABLE_ADDED_VERIFIER_FRAMES_10MS) {
        if (!usePhraseCtx || !resolvedLeftWis.length || !resolvedRightWis.length || !span.streamSeqNll) return [];
        const leftCands = encodeFlankCands(index, resolvedLeftWis, {
          allowStartHamza: Boolean(span.prevPausedBefore ?? index.words[resolvedLeftWis[0]]?.word === 1),
          allowEndWaqf: true,
          maxCands: 4,
        });
        const rightCands = encodeFlankCands(index, resolvedRightWis, {
          allowStartHamza: true,
          allowEndWaqf: true,
          maxCands: 4,
        });
        if (!leftCands.length || !rightCands.length) return [];
        const targetW = index.words[span.wi];
        const allowBasmalah =
          Boolean(targetW) && targetW.ayah === 1 && targetW.word === 1 && targetW.surah !== 1 && targetW.surah !== 9;
        const basmalahIds = allowBasmalah ? basmalahIdsOf(index) : [];

        // Multi-word restart protection: build local ±3 word phrase sequences in the same ayah so a
        // reciter restarting a 2–3 word phrase before `wi` is recognized in expected `E` rather than flagged as `added_word`.
        const restartSeqs: number[][] = [];
        if (targetW) {
          for (let back = 2; back <= 3; back++) {
            const startW = span.wi - back;
            if (startW >= 0 && index.words[startW]?.surah === targetW.surah && index.words[startW]?.ayah === targetW.ayah) {
              const seq: number[] = [];
              for (let k = startW; k < span.wi; k++) {
                const w = index.words[k];
                if (w && w.end > w.start) seq.push(...encode(index.phonemes.slice(w.start, w.end)));
              }
              if (seq.length >= 4) restartSeqs.push(seq);
            }
          }
        }

        let bestENll = Infinity;
        let bestL: number[] = leftCands[0];
        let bestR: number[] = rightCands[0];
        let bestEIds: number[] = [...bestL, ...bestR];
        for (const lIds of leftCands) {
          for (const rIds of rightCands) {
            const lr = [...lIds, ...rIds];
            const repeats: [number, number][] = [];
            if (lIds.length > 0) repeats.push([0, lIds.length - 1]);
            if (rIds.length > 0) repeats.push([lIds.length, lr.length - 1]);
            const nll = span.streamSeqNll(lr, repeats);
            if (nll < bestENll) {
              bestENll = nll;
              bestL = lIds;
              bestR = rIds;
              bestEIds = lr;
            }
            if (basmalahIds.length > 0) {
              const withBasm = [...lIds, ...basmalahIds, ...rIds];
              const bNll = span.streamSeqNll(withBasm);
              if (bNll < bestENll) {
                bestENll = bNll;
                bestL = lIds;
                bestR = rIds;
                bestEIds = withBasm;
              }
            }
            for (const rSeq of restartSeqs) {
              const withRestart = [...lIds, ...rSeq, ...rIds];
              const rNll = span.streamSeqNll(withRestart);
              if (rNll < bestENll) {
                bestENll = rNll;
                bestL = lIds;
                bestR = rIds;
                bestEIds = withRestart;
              }
            }
          }
        }
        const sHyp = span.streamPhraseHyp ? [...span.streamPhraseHyp] : [];
        const xCands: number[][] = [];
        const hintIds = span.observedHint ? encode(span.observedHint) : [];
        if (hintIds.length >= 2) xCands.push(hintIds);
        if (sHyp.length > 0) {
          const baseLR = [...bestL, ...bestR];
          const bPos = bestL.length;
          const ops = editBacktrace(baseLR, sHyp);
          const insAtBoundary: number[] = [];
          for (const op of ops) {
            if (op.op === "ins" && op.expIdx >= Math.max(0, bPos - 1) && op.expIdx <= Math.min(baseLR.length, bPos + 1)) {
              insAtBoundary.push(op.hypId);
            }
          }
          if (insAtBoundary.length && bestL.length && insAtBoundary[0] === bestL[bestL.length - 1]) insAtBoundary.shift();
          if (insAtBoundary.length && bestR.length && insAtBoundary[insAtBoundary.length - 1] === bestR[0]) insAtBoundary.pop();
          if (insAtBoundary.length >= 2) xCands.push(insAtBoundary);
        }
        const uniqueX = dedupeIdSeqs(xCands, 3);
        if (!uniqueX.length) return [];
        let bestANll = Infinity;
        let bestAIds: number[] = [...bestL, ...uniqueX[0], ...bestR];
        let bestXLen = uniqueX[0].length;
        for (const xIds of uniqueX) {
          for (const lIds of leftCands) {
            for (const rIds of rightCands) {
              const cand = [...lIds, ...xIds, ...rIds];
              const nll = span.streamSeqNll(cand);
              if (Number.isFinite(nll) && nll < bestANll) {
                bestANll = nll;
                bestAIds = cand;
                bestXLen = xIds.length;
              }
            }
          }
        }
        if (!Number.isFinite(bestANll)) return [];
        const verifierLlr = safeLlr(bestENll, bestANll);
        const editRatio =
          !Number.isFinite(bestENll)
            ? 1.0
            : sHyp.length > 0
              ? Math.max(0, Math.min(1, (editDistanceIds(bestEIds, sHyp) - editDistanceIds(bestAIds, sHyp)) / Math.max(1, bestXLen)))
              : 0.5;
        const features: V6GateFeatures = {
          verifierLlr,
          streamLlr: span.streamLlr,
          holdDurationRatio: 1,
          holdPeakProb: 1,
          vadRecitationProb: span.vadRecitationProb,
          vadNonSpeechProb: span.vadNonSpeechProb,
          signalQuality: 1.0,
          verifierEditRatio: editRatio,
          declaredMode: span.declaredMode,
        };
        const findings: V6VerificationFinding[] = [];
        pushIfEmit(findings, includePass, span.kind, span.wi, "added_word", features, gateCfg, sHyp.map((id) => idToChar[id] ?? "").join(""));
        return findings;
      }

      if (crop.exceededMaxFrames && span.kind === "word_gap") {
        return [];
      }

      let feedKey = "feats_82";
      let feedData = crop.data;
      let feedDim = 82;
      if (useCtxMask) {
        feedKey = "feats_83";
        feedDim = 83;
        feedData = new Float32Array(crop.frames * 83);
        const relLo = crop.relLo;
        const relHi = crop.relHi;
        for (let t = 0; t < crop.frames; t++) {
          feedData.set(crop.data.subarray(t * 82, (t + 1) * 82), t * 83);
          feedData[t * 83 + 82] = t >= relLo && t < relHi ? 1.0 : 0.0;
        }
      }

      const out = await backend.run({
        [feedKey]: { type: "float32", data: feedData, dims: [1, crop.frames, feedDim] },
        lengths_10ms: { type: "int64", data: BigInt64Array.from([BigInt(crop.frames)]), dims: [1] },
      });

      const logProbs = out.verifier_phonemes?.data as Float32Array | undefined;
      const holds = out.verifier_holds?.data as Float32Array | undefined; // [1, T_20, 3] sigmoid probs
      const quality = out.verifier_quality?.data as Float32Array | undefined; // [1, T_20, 1] sigmoid probs
      const l20Arr = out.lengths_20ms?.data as BigInt64Array | undefined;
      if (!logProbs || !holds || !quality) return [];

      const t20 = l20Arr ? Number(l20Arr[0]) : Math.floor((crop.frames + 1) / 2);
      if (t20 <= 0) return [];

      let qSum = 0;
      for (let t = 0; t < t20; t++) qSum += quality[t];
      const signalQuality = qSum / t20;

      const rowAt = (f: number) => logProbs.subarray(f * V, (f + 1) * V);
      const hyp = greedyDecode(logProbs, t20, V, nsId);
      const observedTokens = hyp.map((id) => idToChar[id] ?? "").join("");

      const findings: V6VerificationFinding[] = [];

      if (span.kind === "word_gap") {
        // Exact symmetric two-sided phrase contrast for 1–2 missing words `[wi..endWi]`:
        //   LLR = min_{L,M,R} NLL(L + M + R) - min_{L,R} NLL(L + R)
        // Fails closed without reliable two-sided anchors (no unanchored blank/hyp fallback).
        if (!usePhraseCtx || !resolvedLeftWis.length || !resolvedRightWis.length) return [];
        const endWi = Math.max(span.wi, Math.min(index.words.length - 1, span.endWi ?? span.wi));
        const missingWis: number[] = [];
        for (let k = span.wi; k <= endWi; k++) {
          if (index.words[k] && index.words[k].end > index.words[k].start) missingWis.push(k);
        }
        if (!missingWis.length) return [];

        const leftCands = encodeFlankCands(index, resolvedLeftWis, {
          allowStartHamza: Boolean(span.prevPausedBefore ?? index.words[resolvedLeftWis[0]]?.word === 1),
          allowEndWaqf: true,
          maxCands: 4,
        });
        const rightCands = encodeFlankCands(index, resolvedRightWis, {
          allowStartHamza: true,
          allowEndWaqf: true,
          maxCands: 4,
        });
        const missingCands = encodeFlankCands(index, missingWis, {
          allowStartHamza: true,
          allowEndWaqf: true,
          maxCands: 4,
        });
        if (!leftCands.length || !rightCands.length || !missingCands.length) return [];

        let bestWithoutNll = Infinity;
        let bestWithoutL: number[] = leftCands[0];
        let bestWithoutR: number[] = rightCands[0];
        let bestWithoutIds: number[] = [...leftCands[0], ...rightCands[0]];
        for (const pIds of leftCands) {
          for (const nIds of rightCands) {
            const cand = [...pIds, ...nIds];
            const nll = ctcNll(rowAt, cand, 0, t20);
            if (nll < bestWithoutNll) {
              bestWithoutNll = nll;
              bestWithoutL = pIds;
              bestWithoutR = nIds;
              bestWithoutIds = cand;
            }
          }
        }
        let bestWithNll = Infinity;
        let bestWithIds: number[] = [...leftCands[0], ...missingCands[0], ...rightCands[0]];
        let bestMissingLen = missingCands[0].length;
        for (const pIds of leftCands) {
          for (const mIds of missingCands) {
            for (const nIds of rightCands) {
              const cand = [...pIds, ...mIds, ...nIds];
              const nll = ctcNll(rowAt, cand, 0, t20);
              if (nll < bestWithNll) {
                bestWithNll = nll;
                bestWithIds = cand;
                bestMissingLen = mIds.length;
              }
            }
          }
        }
        const verifierLlr = safeLlr(bestWithNll, bestWithoutNll);
        const editRatio =
          !Number.isFinite(bestWithNll) && Number.isFinite(bestWithoutNll)
            ? 1.0
            : Math.max(0, Math.min(1, (editDistanceIds(bestWithIds, hyp) - editDistanceIds(bestWithoutIds, hyp)) / Math.max(1, bestMissingLen)));
        const errorHypEditRatio = Math.min(2, editDistanceIds(bestWithoutIds, hyp) / Math.max(1, bestWithoutIds.length));
        const flankFitRatio = computeFlankFit(bestWithoutL, bestWithoutR, hyp);
        const llrPerPhoneme = Math.max(-10, Math.min(15, verifierLlr / Math.max(1, bestMissingLen)));
        const features: V6GateFeatures = {
          verifierLlr,
          streamLlr: span.streamLlr,
          holdDurationRatio: 1,
          holdPeakProb: 1,
          vadRecitationProb: span.vadRecitationProb,
          vadNonSpeechProb: span.vadNonSpeechProb,
          signalQuality,
          verifierEditRatio: editRatio,
          declaredMode: span.declaredMode,
          errorHypEditRatio,
          flankFitRatio,
          llrPerPhoneme,
        };
        pushIfEmit(findings, includePass, span.kind, span.wi, "omitted_word", features, gateCfg, observedTokens);
        return findings;
      }

      if (span.kind === "unassigned_speech") {
        // Exact symmetric two-sided contrast for `added_word` (zero free-hyp bias):
        //   E = min_{L,R} NLL(L + R) with single-flank repeat allowance (+ Basmalah at surah word 1)
        //   A = min_{X,L,R} NLL(L + X + R) for interior insertion X at the L|R boundary
        // Fails closed without reliable two-sided anchors or genuine interior insertion phonemes.
        if (!usePhraseCtx || !resolvedLeftWis.length || !resolvedRightWis.length) return [];
        const leftCands = encodeFlankCands(index, resolvedLeftWis, {
          allowStartHamza: Boolean(span.prevPausedBefore ?? index.words[resolvedLeftWis[0]]?.word === 1),
          allowEndWaqf: true,
          maxCands: 4,
        });
        const rightCands = encodeFlankCands(index, resolvedRightWis, {
          allowStartHamza: true,
          allowEndWaqf: true,
          maxCands: 4,
        });
        if (!leftCands.length || !rightCands.length) return [];

        const targetW = index.words[span.wi];
        const allowBasmalah =
          Boolean(targetW) && targetW.ayah === 1 && targetW.word === 1 && targetW.surah !== 1 && targetW.surah !== 9;
        const basmalahIds = allowBasmalah ? basmalahIdsOf(index) : [];

        // Multi-word restart protection inside the same ayah (2–3 word phrase restart before `wi`)
        // plus 1-word ayah-crossing restart when `wi` begins a new ayah.
        const restartSeqs: number[][] = [];
        if (targetW) {
          for (let back = 2; back <= 3; back++) {
            const startW = span.wi - back;
            if (startW >= 0 && index.words[startW]?.surah === targetW.surah && index.words[startW]?.ayah === targetW.ayah) {
              const seq: number[] = [];
              for (let k = startW; k < span.wi; k++) {
                const w = index.words[k];
                if (w && w.end > w.start) seq.push(...encode(index.phonemes.slice(w.start, w.end)));
              }
              if (seq.length >= 4) restartSeqs.push(seq);
            }
          }
          if (targetW.word === 1 && span.wi >= 1) {
            const prevAyahEnd = index.words[span.wi - 1];
            if (prevAyahEnd && prevAyahEnd.end > prevAyahEnd.start) {
              const seq = encode(index.phonemes.slice(prevAyahEnd.start, prevAyahEnd.end));
              if (seq.length >= 2) restartSeqs.push(seq);
            }
          }
        }

        let bestENll = Infinity;
        let bestL: number[] = leftCands[0];
        let bestR: number[] = rightCands[0];
        let bestEIds: number[] = [...bestL, ...bestR];
        for (const lIds of leftCands) {
          for (const rIds of rightCands) {
            const lr = [...lIds, ...rIds];
            const repeats: [number, number][] = [];
            if (lIds.length > 0) repeats.push([0, lIds.length - 1]);
            if (rIds.length > 0) repeats.push([lIds.length, lr.length - 1]);
            const nll = ctcNll(rowAt, lr, 0, t20, repeats);
            if (nll < bestENll) {
              bestENll = nll;
              bestL = lIds;
              bestR = rIds;
              bestEIds = lr;
            }
            // Cut-off false-start / stumble prefix of right flank `R` (e.g. "la tu— la nukallifu"):
            // only genuine prefixes of `R` (2..min(5, |R|-1) phonemes) so unrelated added words still fire.
            if (rIds.length >= 4) {
              const maxPref = Math.min(5, rIds.length - 1);
              for (let k = 2; k <= maxPref; k++) {
                const withStumble = [...lIds, ...rIds.slice(0, k), ...rIds];
                const sNll = ctcNll(rowAt, withStumble, 0, t20);
                if (sNll < bestENll) {
                  bestENll = sNll;
                  bestL = lIds;
                  bestR = rIds;
                  bestEIds = withStumble;
                }
              }
            }
            if (basmalahIds.length > 0) {
              const withBasm = [...lIds, ...basmalahIds, ...rIds];
              const bNll = ctcNll(rowAt, withBasm, 0, t20);
              if (bNll < bestENll) {
                bestENll = bNll;
                bestL = lIds;
                bestR = rIds;
                bestEIds = withBasm;
              }
            }
            for (const rSeq of restartSeqs) {
              const withRestart = [...lIds, ...rSeq, ...rIds];
              const rNll = ctcNll(rowAt, withRestart, 0, t20);
              if (rNll < bestENll) {
                bestENll = rNll;
                bestL = lIds;
                bestR = rIds;
                bestEIds = withRestart;
              }
            }
          }
        }

        // Build interior insertion candidates X strictly between L and R (flank substitutions alone never qualify).
        const xCands: number[][] = [];
        const hintIds = span.observedHint ? encode(span.observedHint) : [];
        if (hintIds.length >= 2) xCands.push(hintIds);

        const baseLR = [...bestL, ...bestR];
        const bPos = bestL.length;
        const ops = editBacktrace(baseLR, hyp);
        const insAtBoundary: number[] = [];
        for (const op of ops) {
          if (op.op === "ins" && op.expIdx >= Math.max(0, bPos - 1) && op.expIdx <= Math.min(baseLR.length, bPos + 1)) {
            insAtBoundary.push(op.hypId);
          }
        }
        // Trim single-phoneme echoes of flank edges before requiring >= 2 genuine inserted phonemes.
        if (insAtBoundary.length && bestL.length && insAtBoundary[0] === bestL[bestL.length - 1]) {
          insAtBoundary.shift();
        }
        if (insAtBoundary.length && bestR.length && insAtBoundary[insAtBoundary.length - 1] === bestR[0]) {
          insAtBoundary.pop();
        }
        if (insAtBoundary.length >= 2) xCands.push(insAtBoundary);

        const uniqueX = dedupeIdSeqs(xCands, 3);
        if (!uniqueX.length) return [];

        let bestANll = Infinity;
        let bestAL: number[] = bestL;
        let bestAR: number[] = bestR;
        let bestAIds: number[] = [...bestL, ...uniqueX[0], ...bestR];
        let bestXLen = uniqueX[0].length;
        for (const xIds of uniqueX) {
          for (const lIds of leftCands) {
            for (const rIds of rightCands) {
              const cand = [...lIds, ...xIds, ...rIds];
              const nll = ctcNll(rowAt, cand, 0, t20);
              if (Number.isFinite(nll) && nll < bestANll) {
                bestANll = nll;
                bestAL = lIds;
                bestAR = rIds;
                bestAIds = cand;
                bestXLen = xIds.length;
              }
            }
          }
        }
        if (!Number.isFinite(bestANll)) return [];

        const verifierLlr = safeLlr(bestENll, bestANll);
        const editRatio =
          !Number.isFinite(bestENll) && Number.isFinite(bestANll)
            ? 1.0
            : Math.max(0, Math.min(1, (editDistanceIds(bestEIds, hyp) - editDistanceIds(bestAIds, hyp)) / Math.max(1, bestXLen)));
        const errorHypEditRatio = Math.min(2, editDistanceIds(bestAIds, hyp) / Math.max(1, bestAIds.length));
        const flankFitRatio = computeFlankFit(bestAL, bestAR, hyp);
        const llrPerPhoneme = Math.max(-10, Math.min(15, verifierLlr / Math.max(1, bestXLen)));
        const features: V6GateFeatures = {
          verifierLlr,
          streamLlr: span.streamLlr,
          holdDurationRatio: 1,
          holdPeakProb: 1,
          vadRecitationProb: span.vadRecitationProb,
          vadNonSpeechProb: span.vadNonSpeechProb,
          signalQuality,
          verifierEditRatio: editRatio,
          declaredMode: span.declaredMode,
          errorHypEditRatio,
          flankFitRatio,
          llrPerPhoneme,
        };
        pushIfEmit(findings, includePass, span.kind, span.wi, "added_word", features, gateCfg, observedTokens);
        return findings;
      }

      if (span.kind === "skipped_span") {
        // Exact symmetric two-sided contrast for `skipped_passage` `[wi..endWi]` (any word count fitting <= 6.0 s)
        // paired with physical speech occupancy ratio `occ` in `holdDurationRatio` (`~0` true skip -> deficit ~1,
        // `~1` false skip -> deficit ~0). Fails closed without reliable two-sided anchors.
        if (!usePhraseCtx || !resolvedLeftWis.length || !resolvedRightWis.length) return [];
        const endWi = Math.max(span.wi, Math.min(index.words.length - 1, span.endWi ?? span.wi + 1));
        const skipIds: number[] = [];
        for (let k = span.wi; k <= endWi; k++) {
          const w = index.words[k];
          if (w && w.end > w.start) skipIds.push(...encode(index.phonemes.slice(w.start, w.end)));
        }
        if (!skipIds.length) return [];

        const leftCands = encodeFlankCands(index, resolvedLeftWis, {
          allowStartHamza: Boolean(span.prevPausedBefore ?? index.words[resolvedLeftWis[0]]?.word === 1),
          allowEndWaqf: true,
          maxCands: 4,
        });
        const rightCands = encodeFlankCands(index, resolvedRightWis, {
          allowStartHamza: true,
          allowEndWaqf: true,
          maxCands: 4,
        });
        if (!leftCands.length || !rightCands.length) return [];

        let bestWithoutNll = Infinity;
        let bestWithoutL: number[] = leftCands[0];
        let bestWithoutR: number[] = rightCands[0];
        let bestWithoutIds: number[] = [...leftCands[0], ...rightCands[0]];
        for (const pIds of leftCands) {
          for (const nIds of rightCands) {
            const cand = [...pIds, ...nIds];
            const nll = ctcNll(rowAt, cand, 0, t20);
            if (nll < bestWithoutNll) {
              bestWithoutNll = nll;
              bestWithoutL = pIds;
              bestWithoutR = nIds;
              bestWithoutIds = cand;
            }
          }
        }
        let bestWithNll = Infinity;
        let bestWithIds: number[] = [...leftCands[0], ...skipIds, ...rightCands[0]];
        for (const pIds of leftCands) {
          for (const nIds of rightCands) {
            const cand = [...pIds, ...skipIds, ...nIds];
            const nll = ctcNll(rowAt, cand, 0, t20);
            if (nll < bestWithNll) {
              bestWithNll = nll;
              bestWithIds = cand;
            }
          }
        }

        const verifierLlr = safeLlr(bestWithNll, bestWithoutNll);
        const editRatio =
          !Number.isFinite(bestWithNll) && Number.isFinite(bestWithoutNll)
            ? 1.0
            : Math.max(0, Math.min(1, (editDistanceIds(bestWithIds, hyp) - editDistanceIds(bestWithoutIds, hyp)) / Math.max(1, skipIds.length)));
        const occ = span.occupancyRatio ?? 1.0;
        const errorHypEditRatio = Math.min(2, editDistanceIds(bestWithoutIds, hyp) / Math.max(1, bestWithoutIds.length));
        const flankFitRatio = computeFlankFit(bestWithoutL, bestWithoutR, hyp);
        const llrPerPhoneme = Math.max(-10, Math.min(15, verifierLlr / Math.max(1, skipIds.length)));
        const features: V6GateFeatures = {
          verifierLlr,
          streamLlr: span.streamLlr,
          holdDurationRatio: Math.max(0, Math.min(1, occ)),
          holdPeakProb: 1,
          vadRecitationProb: span.vadRecitationProb,
          vadNonSpeechProb: span.vadNonSpeechProb,
          signalQuality,
          verifierEditRatio: editRatio,
          declaredMode: span.declaredMode,
          errorHypEditRatio,
          flankFitRatio,
          llrPerPhoneme,
        };
        pushIfEmit(findings, includePass, span.kind, span.wi, "skipped_passage", features, gateCfg, observedTokens);
        return findings;
      }

      // Aligned word: condition legal forms on *wasl* vs *waqf* (stopping at ayah-end or breath pause)
      // and phrase-start hamzat al-wasl onset (`pausedBefore` / clip start)!
      // When 3-word phrase context (`prevWi`..`nextWi`) is supplied, score `NLL(prev + target + next) - NLL(prev + alt + next)`
      // using legal onset/pausal forms for flanking words so flanking hamzat-al-wasl or stops never corrupt the middle word!
      const ayahEnd = isAyahEndWord(index, span.wi);
      const isWaqf = span.pausedAfter ?? ayahEnd;
      const isPhraseStart = span.pausedBefore ?? (span.prevWi == null || index.words[span.wi].word === 1);
      const legal = legalFormsOf(index, span.wi, isWaqf, isPhraseStart).map(encode).filter((ids) => ids.length > 0);
      if (!legal.length) return [];

      const prevCands =
        usePhraseCtx && span.leftWis && span.leftWis.length
          ? encodeFlankCands(index, span.leftWis, {
              allowStartHamza: Boolean(span.prevPausedBefore ?? index.words[span.leftWis[0]]?.word === 1),
              allowEndWaqf: true,
              maxCands: 4,
            })
          : usePhraseCtx && span.prevWi != null && span.prevWi >= 0 && span.prevWi < index.words.length
            ? legalFormsOf(
                index,
                span.prevWi,
                false,
                Boolean(span.prevPausedBefore ?? index.words[span.prevWi].word === 1),
              )
                .map(encode)
                .filter((ids) => ids.length > 0)
            : [[]];
      const nextCands =
        usePhraseCtx && span.rightWis && span.rightWis.length
          ? encodeFlankCands(index, span.rightWis, {
              allowStartHamza: true,
              allowEndWaqf: true,
              maxCands: 4,
            })
          : usePhraseCtx && span.nextWi != null && span.nextWi >= 0 && span.nextWi < index.words.length
            ? legalFormsOf(
                index,
                span.nextWi,
                span.nextPausedAfter ?? isAyahEndWord(index, span.nextWi),
                false,
              )
                .map(encode)
                .filter((ids) => ids.length > 0)
            : [[]];
      if (!prevCands.length) prevCands.push([]);
      if (!nextCands.length) nextCands.push([]);

      let prevIds: number[] = prevCands[0] ?? [];
      let nextIds: number[] = nextCands[0] ?? [];
      let bestExpIds = legal[0];
      let bestPhraseIds = [...prevIds, ...legal[0], ...nextIds];
      let bestExpNll = Infinity;
      for (const pIds of prevCands) {
        for (const ids of legal) {
          for (const nIds of nextCands) {
            const phr = pIds.length || nIds.length ? [...pIds, ...ids, ...nIds] : ids;
            const nll = ctcNll(rowAt, phr, 0, t20);
            if (nll < bestExpNll) {
              bestExpNll = nll;
              prevIds = pIds;
              nextIds = nIds;
              bestExpIds = ids;
              bestPhraseIds = phr;
            }
          }
        }
      }

      const midLo = prevIds.length;
      const midHi = prevIds.length + bestExpIds.length;
      let midOps: EditOp[] = [];
      let midHypIds: number[] = hyp;
      if (prevIds.length || nextIds.length) {
        const fullOps = editBacktrace(bestPhraseIds, hyp);
        // Reconstruct the exact middle-word hypothesis tokens aligned to `[midLo, midHi)` via DP ops
        const byPos = new Map<number, EditOp[]>();
        for (const op of fullOps) {
          const list = byPos.get(op.expIdx) ?? [];
          list.push(op);
          byPos.set(op.expIdx, list);
        }
        midHypIds = [];
        for (let p = midLo; p < midHi; p++) {
          const opsAt = byPos.get(p) ?? [];
          for (const op of opsAt) {
            if (op.op === "ins") {
              // Ignore an insertion right at the left boundary if it echoes the last phoneme of prevIds
              if (p === midLo && prevIds.length && op.hypId === prevIds[prevIds.length - 1]) continue;
              midHypIds.push(op.hypId);
              midOps.push({ ...op, expIdx: p - midLo });
            }
          }
          const subOrDel = opsAt.find((o) => o.op === "sub" || o.op === "del");
          if (!subOrDel) {
            midHypIds.push(bestPhraseIds[p]);
          } else if (subOrDel.op === "sub") {
            midHypIds.push(subOrDel.hypId);
            midOps.push({ ...subOrDel, expIdx: p - midLo });
          } else {
            midOps.push({ ...subOrDel, expIdx: p - midLo });
          }
        }
        // Check insertions right after the last phoneme of the middle word (ignore if echoing first phoneme of nextIds)
        for (const op of byPos.get(midHi) ?? []) {
          if (op.op === "ins") {
            if (nextIds.length && op.hypId === nextIds[0]) continue;
            midHypIds.push(op.hypId);
            midOps.push({ ...op, expIdx: bestExpIds.length });
          }
        }
      } else {
        midOps = editBacktrace(bestExpIds, hyp);
        midHypIds = hyp;
      }

      const midObsTokens = midHypIds.map((id) => idToChar[id] ?? "").join("");
      const hypPhrase = prevIds.length || nextIds.length ? [...prevIds, ...midHypIds, ...nextIds] : midHypIds;
      const hypNll = ctcNll(rowAt, hypPhrase, 0, t20);
      const verifierLlr = safeLlr(bestExpNll, hypNll);
      const editDist = editDistanceIds(bestExpIds, midHypIds);
      const editRatio = editDist / Math.max(1, bestExpIds.length);

      // 1. Memorization verification: `wrong_word`
      // Guard only against catastrophic alignment corruption (`editRatio <= 1.8`); never hard-zero
      // near-minimal-pair wrong words (`0.14 <= editRatio < 0.35`) when the checker already flagged them!
      const wwValid = editRatio <= 1.8;
      if (includePass || (wwValid && editRatio >= 0.35 && verifierLlr > 0)) {
        const effLlr = wwValid ? verifierLlr : 0;
        const errorHypEditRatio = Math.min(2, editDistanceIds(hypPhrase, hyp) / Math.max(1, hypPhrase.length));
        const flankFitRatio = computeFlankFit(prevIds, nextIds, hyp);
        const llrPerPhoneme = Math.max(-10, Math.min(15, effLlr / Math.max(1, bestExpIds.length)));
        const features: V6GateFeatures = {
          verifierLlr: effLlr,
          streamLlr: wwValid ? span.streamLlr : 0,
          holdDurationRatio: 1,
          holdPeakProb: 1,
          vadRecitationProb: span.vadRecitationProb,
          vadNonSpeechProb: span.vadNonSpeechProb,
          signalQuality,
          verifierEditRatio: Math.min(editRatio, 2.0),
          declaredMode: span.declaredMode,
          errorHypEditRatio,
          flankFitRatio,
          llrPerPhoneme,
        };
        pushIfEmit(findings, includePass, span.kind, span.wi, "wrong_word", features, gateCfg, midObsTokens);
      }

      // 2. Phoneme-level pronunciation verification (`short_vowel`, `long_vowel`, `makharij`, `tafkheem`, `qalqalah`)
      // Guard `editRatio <= 0.67`: allows 3-phoneme words with 1 vowel swap + 1 boundary edit while blocking
      // full wrong-word substitutions.
      const wordHeard = editRatio <= 0.67;
      if (wordHeard) {
        const streamBestExpNll = span.streamSeqNll ? span.streamSeqNll(bestExpIds) : NaN;
        const pairStreamLlrFor = (altIds: number[]): number => {
          if (span.streamSeqNll && Number.isFinite(streamBestExpNll)) {
            const altNll = span.streamSeqNll(altIds);
            if (Number.isFinite(altNll)) {
              return Math.max(0, Math.min(30, streamBestExpNll - altNll));
            }
          }
          return span.streamLlr;
        };
        const bestByClass = new Map<
          V6DecisionClass,
          { siteLlr: number; streamLlr: number; expCh?: string; hypCh?: string; altWordStr?: string }
        >();
        const recordBest = (
          pClass: V6DecisionClass,
          siteLlr: number,
          pStreamLlr: number,
          expCh?: string,
          hypCh?: string,
          altWordIds?: number[],
        ) => {
          const prev = bestByClass.get(pClass);
          if (!prev || siteLlr + 0.25 * pStreamLlr > prev.siteLlr + 0.25 * prev.streamLlr) {
            bestByClass.set(pClass, {
              siteLlr,
              streamLlr: pStreamLlr,
              expCh,
              hypCh,
              altWordStr: altWordIds ? altWordIds.map((id) => idToChar[id] ?? "").join("") : undefined,
            });
          }
        };
        if (editDist >= 1 && verifierLlr > 0) {
          for (const op of midOps) {
            const expCh = op.expId ? (idToChar[op.expId] ?? "") : "";
            const hypCh = op.hypId ? (idToChar[op.hypId] ?? "") : "";
            const pClass = classifyPhonemeEdit(expCh, hypCh);
            const altWordIds = applySingleEdit(bestExpIds, op);
            if (altWordIds.length === 0) continue;
            const altPhraseIds = prevIds.length || nextIds.length ? [...prevIds, ...altWordIds, ...nextIds] : altWordIds;
            let siteLlr = bestExpNll - ctcNll(rowAt, altPhraseIds, 0, t20);
            // At ayah-final *waqf* stops, final `r/ʀ` and final `qalqalah kubra` before silence have weaker
            // release cues and classical dual-ruling *ra* cases; apply a +2.5 nat waqf-edge margin to prevent
            // false alarms on clean ayah-end stops without blinding real letter/vowel mistakes.
            if (isWaqf && ayahEnd && op.expIdx >= bestExpIds.length - 1 && (pClass === "tafkheem" || pClass === "qalqalah")) {
              siteLlr -= 2.5;
            }
            recordBest(pClass, siteLlr, pairStreamLlrFor(altWordIds), expCh || undefined, hypCh || undefined, altWordIds);
          }
        }
        // Direct CTC Forward-Backward minimal-pair contrast over `{a, i, u}` (short_vowel) and
        // `{ā, ī, ū}` (long_vowel, e.g. `-ūn` vs `-īn` ayah endings) so subtle vowel swaps are always
        // scored by full CTC mass rather than 1-best greedy argmax.
        // Never score a word-final short vowel during a pausal *waqf* stop (dropping final harakah is legal).
        const svIds = ["a", "i", "u"].map((c) => charToId.get(c)).filter((id): id is number => id !== undefined && id > 0);
        if (svIds.length === 3 && bestExpIds.length >= 2) {
          for (let vi = 0; vi < bestExpIds.length; vi++) {
            const expId = bestExpIds[vi];
            if (!svIds.includes(expId)) continue;
            const isFinalVowel = vi === bestExpIds.length - 1;
            if (isWaqf && isFinalVowel) continue;
            for (const altId of svIds) {
              if (altId === expId) continue;
              const altWordIds = bestExpIds.slice();
              altWordIds[vi] = altId;
              const altPhraseIds = prevIds.length || nextIds.length ? [...prevIds, ...altWordIds, ...nextIds] : altWordIds;
              const siteLlr = bestExpNll - ctcNll(rowAt, altPhraseIds, 0, t20);
              const pStreamLlr = pairStreamLlrFor(altWordIds);
              if (siteLlr > 0 || (pStreamLlr >= 1.5 && siteLlr > -1.5) || (includePass && pStreamLlr >= 0.5 && siteLlr > -2.5)) {
                recordBest("short_vowel", siteLlr, pStreamLlr, idToChar[expId], idToChar[altId], altWordIds);
              }
            }
          }
        }
        const lvIds = ["ā", "ī", "ū"].map((c) => charToId.get(c)).filter((id): id is number => id !== undefined && id > 0);
        if (lvIds.length === 3 && bestExpIds.length >= 2) {
          for (let vi = 0; vi < bestExpIds.length; vi++) {
            const expId = bestExpIds[vi];
            if (!lvIds.includes(expId)) continue;
            for (const altId of lvIds) {
              if (altId === expId) continue;
              const altWordIds = bestExpIds.slice();
              altWordIds[vi] = altId;
              const altPhraseIds = prevIds.length || nextIds.length ? [...prevIds, ...altWordIds, ...nextIds] : altWordIds;
              const siteLlr = bestExpNll - ctcNll(rowAt, altPhraseIds, 0, t20);
              const pStreamLlr = pairStreamLlrFor(altWordIds);
              if (siteLlr > 0 || (pStreamLlr >= 1.5 && siteLlr > -1.5)) {
                recordBest("long_vowel", siteLlr, pStreamLlr, idToChar[expId], idToChar[altId], altWordIds);
              }
            }
          }
        }
        // Missing qalqalah on an ayah-final ب: the greedy decode writes `B` (released) or some other letter, hardly ever plain
        // `ب`, so it doesn't show the mistake. Compare `B` with plain `ب` directly, measured from a normal release.
        const lastPos = bestExpIds.length - 1;
        const plainBa = charToId.get("ب");
        if (ayahEnd && plainBa && lastPos > 0 && idToChar[bestExpIds[lastPos]] === "B") {
          const altWordIds = [...bestExpIds.slice(0, lastPos), plainBa];
          const altPhraseIds = prevIds.length || nextIds.length ? [...prevIds, ...altWordIds, ...nextIds] : altWordIds;
          const siteLlr = bestExpNll - ctcNll(rowAt, altPhraseIds, 0, t20) + BA_RELEASE_LLR;
          recordBest("qalqalah", siteLlr, pairStreamLlrFor(altWordIds), "B", "ب", altWordIds);
        }
        const classResults: {
          pClass: V6DecisionClass;
          features: V6GateFeatures;
          gate: V6GateResult;
          expectedToken?: string;
          observedToken?: string;
          altWordStr?: string;
        }[] = [];
        for (const [pClass, best] of bestByClass.entries()) {
          if (!includePass && best.siteLlr <= 0 && best.streamLlr < 1.5) continue;
          const features: V6GateFeatures = {
            verifierLlr: best.siteLlr,
            streamLlr: best.streamLlr,
            holdDurationRatio: 1,
            holdPeakProb: 1,
            vadRecitationProb: span.vadRecitationProb,
            vadNonSpeechProb: span.vadNonSpeechProb,
            signalQuality,
            verifierEditRatio: Math.max(editRatio, 1 / Math.max(1, bestExpIds.length)),
            declaredMode: span.declaredMode,
          };
          let gate = evaluateV6Gate(pClass, features, gateCfg);
          if (
            pClass === "makharij" && gate.state !== "confirmed" && signalQuality >= gateCfg.classes.makharij.minSignalQuality &&
            best.siteLlr >= WAW_FA_LLR && isWawFaSwap(index, span.wi, best.expCh, best.hypCh, best.altWordStr)
          ) {
            // The two spellings were compared directly: their likelihood ratio is the confidence.
            gate = { state: "confirmed", probability: 1 / (1 + Math.exp(-best.siteLlr)), logit: best.siteLlr, reason: "confirmed" };
          }
          classResults.push({
            pClass,
            features,
            gate,
            expectedToken: best.expCh,
            observedToken: best.hypCh,
            altWordStr: best.altWordStr,
          });
        }
        // General whole-Quran lexical rule: if a confirmed written-letter swap (long vowel `ā/ī/ū`
        // or non-makharij consonant) produces a different real word attested in the Quran (e.g.
        // الظالمون → الظالمين, تعلمون → يعلمون), report it as `wrong_word` rather than a pronunciation note.
        const lexicalPromotion = !includePass
          ? classResults.find(
              (r) =>
                r.gate.state === "confirmed" &&
                isAttestedLexicalWordSwap(index, span.wi, r.pClass, r.expectedToken, r.observedToken, r.altWordStr),
            )
          : undefined;
        if (lexicalPromotion) {
          findings.push({
            kind: span.kind,
            wi: span.wi,
            errorClass: "wrong_word",
            gate: lexicalPromotion.gate,
            features: lexicalPromotion.features,
            verifierLlr: lexicalPromotion.features.verifierLlr,
            verifierEditRatio: lexicalPromotion.features.verifierEditRatio,
            holdPeakProb: lexicalPromotion.features.holdPeakProb,
            holdDurationRatio: lexicalPromotion.features.holdDurationRatio,
            signalQuality: lexicalPromotion.features.signalQuality,
            observedTokens: lexicalPromotion.altWordStr || midObsTokens,
            lexicalWordSwap: true,
            ...(lexicalPromotion.expectedToken ? { expectedToken: lexicalPromotion.expectedToken } : {}),
            ...(lexicalPromotion.observedToken ? { observedToken: lexicalPromotion.observedToken } : {}),
          });
        } else {
          // Root-cause precedence: in Arabic phonology, *tafkheem* of r/l is conditioned by the vowel.
          // If a root phonemic error (`short_vowel`, `long_vowel`, or `makharij`) is confirmed on the word,
          // suppress secondary `tafkheem` on that word so e.g. `رَبِّ -> رَبَّ` reports `short_vowel`, not `tafkheem`.
          const hasConfirmedPhonemic = classResults.some(
            (r) => r.gate.state === "confirmed" && (r.pClass === "short_vowel" || r.pClass === "long_vowel" || r.pClass === "makharij"),
          );
          for (const r of classResults) {
            if (hasConfirmedPhonemic && r.pClass === "tafkheem" && !includePass) continue;
            if (includePass || r.gate.state !== "pass") {
              findings.push({
                kind: span.kind,
                wi: span.wi,
                errorClass: r.pClass,
                gate: r.gate,
                features: r.features,
                verifierLlr: r.features.verifierLlr,
                verifierEditRatio: r.features.verifierEditRatio,
                holdPeakProb: r.features.holdPeakProb,
                holdDurationRatio: r.features.holdDurationRatio,
                signalQuality: r.features.signalQuality,
                observedTokens: r.altWordStr || midObsTokens,
                ...(r.expectedToken ? { expectedToken: r.expectedToken } : {}),
                ...(r.observedToken ? { observedToken: r.observedToken } : {}),
              });
            }
          }
        }
      }

      // 3. Overlapping prosodic holds verification (`shadda` ch 0, `ghunna` ch 1, `madd_natural` ch 2).
      // Under the same guard: over another word's audio, a hold of this word is missing whatever the reciter did.
      if (index.holds && wordHeard) {
        const w = index.words[span.wi];
        const gemSlice = index.holds.gem.slice(w.start, w.end);
        const nasalSlice = index.holds.nasal.slice(w.start, w.end);
        const maddSlice = index.holds.madd.slice(w.start, w.end);
        // In *waqf* (stopped), a word-final geminate before silence has no following vowel release, and
        // word-final cross-word *wasl* ghunna (idgham/ikhfaa into the next word) does not apply.
        // A first letter doubled only by joining (مَّا after a tanween) is read single when the reciter starts on the
        // word: its isolated form opens with that same letter. ٱلنَّاسِ opens with a hamza there and keeps its shadda.
        const from = isPhraseStart && index.isolatedWordForms?.[span.wi]?.[0] === index.phonemes[w.start] ? 1 : 0;
        const gemInterior = gemSlice.slice(from, isWaqf ? Math.max(0, gemSlice.length - 1) : undefined);
        const nasalEffective = nasalSlice.slice(from, isWaqf ? Math.max(0, nasalSlice.length - 1) : undefined);
        const hasGem = gemInterior.includes("1");
        const hasNasal = nasalEffective.includes("1");
        let maxMaddClass = 0;
        for (let k = 0; k < maddSlice.length; k++) {
          const d = maddSlice.charCodeAt(k) - 48;
          if (d > maxMaddClass && d <= 5) maxMaddClass = d;
        }

        // Restrict hold measurements to the middle word's 20 ms span inside the crop (±40 ms margin)
        const holdLo20 = usePhraseCtx ? Math.max(0, Math.floor((tgtStart - s10) / 2) - 2) : 0;
        const holdHi20 = usePhraseCtx ? Math.min(t20, Math.ceil((tgtEnd - s10) / 2) + 2) : t20;
        let peakGem = 0, sumGem = 0;
        let peakNasal = 0, sumNasal = 0;
        let peakMadd = 0, sumMadd = 0;
        for (let t = holdLo20; t < holdHi20; t++) {
          const g = holds[t * 3 + 0];
          const n = holds[t * 3 + 1];
          const m = holds[t * 3 + 2];
          if (g > peakGem) peakGem = g;
          if (n > peakNasal) peakNasal = n;
          if (m > peakMadd) peakMadd = m;
          sumGem += g;
          sumNasal += n;
          sumMadd += m;
        }

        if (hasGem) {
          const holdDurationRatio = Math.min(2.0, sumGem / 7.0);
          const features: V6GateFeatures = {
            verifierLlr: 0,
            streamLlr: 0,
            holdDurationRatio,
            holdPeakProb: peakGem,
            vadRecitationProb: span.vadRecitationProb,
            vadNonSpeechProb: span.vadNonSpeechProb,
            signalQuality,
            verifierEditRatio: editRatio,
            declaredMode: span.declaredMode,
          };
          pushIfEmit(findings, includePass, span.kind, span.wi, "shadda", features, gateCfg, observedTokens);
        }
        if (hasNasal) {
          const holdDurationRatio = Math.min(2.0, sumNasal / 10.0);
          const features: V6GateFeatures = {
            verifierLlr: 0,
            streamLlr: 0,
            holdDurationRatio,
            holdPeakProb: peakNasal,
            vadRecitationProb: span.vadRecitationProb,
            vadNonSpeechProb: span.vadNonSpeechProb,
            signalQuality,
            verifierEditRatio: editRatio,
            declaredMode: span.declaredMode,
          };
          pushIfEmit(findings, includePass, span.kind, span.wi, "ghunna", features, gateCfg, observedTokens);
        }
        if (maxMaddClass > 0) {
          // Expected hold-head mass (20ms frames): calibrated so clean studio medians sit near ~0.9-1.0
          // rather than saturating at the cap, keeping `deficit = max(0, 1 - ratio)` sensitive to shortened madds.
          const minFrames = maxMaddClass === 4 ? 24.0 : maxMaddClass === 3 ? 18.0 : 10.0;
          const holdDurationRatio = Math.min(2.0, sumMadd / minFrames);
          // Also score vowel-shortening CTC LLR if the word has a long vowel token
          let maddLlr = 0;
          for (let pos = 0; pos < bestExpIds.length; pos++) {
            const ch = idToChar[bestExpIds[pos]] ?? "";
            const shortCh = LONG_TO_SHORT[ch];
            if (!shortCh) continue;
            const shortId = charToId.get(shortCh);
            if (!shortId) continue;
            const shortAlt = bestExpIds.slice();
            shortAlt[pos] = shortId;
            const shortPhrase = prevIds.length || nextIds.length ? [...prevIds, ...shortAlt, ...nextIds] : shortAlt;
            const llr = bestExpNll - ctcNll(rowAt, shortPhrase, 0, t20);
            if (llr > maddLlr) maddLlr = llr;
          }
          const features: V6GateFeatures = {
            verifierLlr: maddLlr,
            streamLlr: span.streamLlr,
            holdDurationRatio,
            holdPeakProb: peakMadd,
            vadRecitationProb: span.vadRecitationProb,
            vadNonSpeechProb: span.vadNonSpeechProb,
            signalQuality,
            verifierEditRatio: editRatio,
            declaredMode: span.declaredMode,
          };
          pushIfEmit(findings, includePass, span.kind, span.wi, "madd_natural", features, gateCfg, observedTokens);
        }
      }

      return findings;
    },
    release: () => backend.release(),
  };
}
