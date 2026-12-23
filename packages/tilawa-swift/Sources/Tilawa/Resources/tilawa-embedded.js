"use strict";
var Tilawa = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/embedded.ts
  var embedded_exports = {};
  __export(embedded_exports, {
    create: () => create,
    createRecorder: () => createRecorder,
    encodeReport: () => encodeReport,
    version: () => version
  });

  // src/runtime/models.ts
  var MODEL_BUDGET_BYTES = 200 * 1024 * 1024;
  var ModelBudgetError = class extends Error {
  };
  var ModelIntegrityError = class extends Error {
  };
  var verifierKey = (v) => `${v.id}@${v.version}/${v.file}`;

  // src/errors.ts
  var SessionEndedError = class extends Error {
    name = "SessionEndedError";
    constructor(message = "The session has ended") {
      super(message);
    }
  };
  var TilawaLoadError = class extends Error {
    constructor(stage, cause) {
      super(`Could not load the ${stage}: ${cause instanceof Error ? cause.message : String(cause)}`, { cause });
      this.stage = stage;
      this.cause = cause;
    }
    stage;
    cause;
    name = "TilawaLoadError";
  };
  var MicrophoneError = class extends Error {
    constructor(reason, message, options) {
      super(message, options);
      this.reason = reason;
    }
    reason;
    name = "MicrophoneError";
  };
  function abortError(signal) {
    if (signal?.reason instanceof Error) return signal.reason;
    if (typeof DOMException === "function") return new DOMException("The operation was aborted", "AbortError");
    return Object.assign(new Error("The operation was aborted"), { name: "AbortError" });
  }
  var isAbortError = (e) => e instanceof Error && e.name === "AbortError";

  // src/runtime/capabilities.ts
  var MEMORIZATION_CLASSES = ["wrong_word", "omitted_word", "added_word", "skipped_passage"];
  var ALL_CLASSES = [
    ...MEMORIZATION_CLASSES,
    "short_vowel",
    "consonant_h_ha",
    "consonant_ain_hamza",
    "consonant_sad_sin",
    "consonant_dad_dal",
    "consonant_ta_ta",
    "consonant_qaf_kaf",
    "consonant_dhal_zay",
    "consonant_tha_sin",
    "missing_shadda",
    "madd_natural"
  ];
  function capabilities(supported) {
    const s = new Set(supported);
    return { supported: ALL_CLASSES.filter((c) => s.has(c)), unsupported: ALL_CLASSES.filter((c) => !s.has(c)) };
  }

  // src/engine/align.ts
  function align(ref, obs) {
    const n = ref.length;
    const m = obs.length;
    const d = new Uint32Array((n + 1) * (m + 1));
    const at = (i2, j2) => i2 * (m + 1) + j2;
    for (let i2 = 0; i2 <= n; i2++) d[at(i2, 0)] = i2;
    for (let j2 = 0; j2 <= m; j2++) d[at(0, j2)] = j2;
    for (let i2 = 1; i2 <= n; i2++) {
      for (let j2 = 1; j2 <= m; j2++) {
        const diag = d[at(i2 - 1, j2 - 1)] + (ref[i2 - 1] === obs[j2 - 1] ? 0 : 1);
        d[at(i2, j2)] = Math.min(diag, d[at(i2 - 1, j2)] + 1, d[at(i2, j2 - 1)] + 1);
      }
    }
    const ops = [];
    let i = n;
    let j = m;
    while (i > 0 || j > 0) {
      if (i > 0 && j > 0 && d[at(i, j)] === d[at(i - 1, j - 1)] + (ref[i - 1] === obs[j - 1] ? 0 : 1)) {
        ops.push(
          ref[i - 1] === obs[j - 1] ? { op: "match", ref: ref[i - 1], refAt: i - 1, obsAt: j - 1 } : { op: "sub", ref: ref[i - 1], obs: obs[j - 1], refAt: i - 1, obsAt: j - 1 }
        );
        i--;
        j--;
      } else if (i > 0 && d[at(i, j)] === d[at(i - 1, j)] + 1) {
        ops.push({ op: "del", ref: ref[i - 1], refAt: i - 1 });
        i--;
      } else {
        ops.push({ op: "ins", obs: obs[j - 1], obsAt: j - 1 });
        j--;
      }
    }
    return ops.reverse();
  }

  // src/engine/events.ts
  var EVENT_SCHEMA_VERSION = 1;

  // src/engine/evidence.ts
  var EvidenceError = class extends Error {
  };

  // src/engine/ctc.ts
  var MIN_P = 1e-6;
  var PosteriorFrames = class {
    /**
     * `boundaryId`: a word-boundary token (`ref-v3` `|`) whose probability is merged into blank, exactly, in every
     * row. Label sequences never carry it, so its mass is timing, not identity. Omitted, rows are unchanged.
     */
    constructor(size, boundaryId) {
      this.size = size;
      this.boundaryId = boundaryId;
    }
    size;
    boundaryId;
    ids = [];
    probs = [];
    k = 0;
    start = -1;
    cache = /* @__PURE__ */ new Map();
    /**
     * `nll` of a plain chain (no repeats, no cut) by labels and frame range. A row never changes once appended, so the
     * same question has the same answer while its first frame is kept; the checker asks the same ones at every cell
     * while a phrase stays in its window.
     */
    chains = /* @__PURE__ */ new Map();
    get startFrame() {
      return this.start;
    }
    get endFrame() {
      return this.start + this.ids.length / Math.max(1, this.k);
    }
    append(p) {
      if (p.ids.length !== p.nFrames * p.k || p.probs.length !== p.nFrames * p.k) {
        throw new EvidenceError(`Posterior rows hold ${p.ids.length} ids and ${p.probs.length} probs, expected nFrames x k = ${p.nFrames * p.k}`);
      }
      if (this.k && p.k !== this.k) throw new EvidenceError(`Posterior k changed from ${this.k} to ${p.k} within a session`);
      if (this.start !== -1 && p.startFrame !== this.endFrame) {
        throw new EvidenceError(`Posterior rows start at frame ${p.startFrame}, expected ${this.endFrame} to continue the session`);
      }
      for (let i = 0; i < p.ids.length; i++) {
        if (!Number.isInteger(p.ids[i]) || p.ids[i] < 0 || p.ids[i] > this.size) {
          throw new EvidenceError(`Posterior token id ${p.ids[i]} is outside the inventory's 0..${this.size}`);
        }
      }
      if (this.start === -1) this.start = p.startFrame;
      this.k = p.k;
      for (let i = 0; i < p.ids.length; i++) {
        this.ids.push(p.ids[i]);
        this.probs.push(p.probs[i]);
      }
    }
    /** Forget rows before `frame`. */
    dropBefore(frame) {
      const drop = Math.min(this.ids.length / Math.max(1, this.k), frame - this.start);
      if (drop <= 0) return;
      this.ids.splice(0, drop * this.k);
      this.probs.splice(0, drop * this.k);
      this.start += drop;
      for (const f of this.cache.keys()) if (f < this.start) this.cache.delete(f);
      for (const [key, chain] of this.chains) if (chain.from < this.start) this.chains.delete(key);
    }
    /** Whether token `id` is among the listed top-k at `frame`. */
    lists(frame, id) {
      const r = (frame - this.start) * this.k;
      for (let c = 0; c < this.k; c++) if (this.ids[r + c] === id) return true;
      return false;
    }
    /** Log-probabilities of blank and every token at `frame`; omitted mass is spread over the unlisted tokens. */
    row(frame) {
      let row = this.cache.get(frame);
      if (row) return row;
      const r = (frame - this.start) * this.k;
      const p = new Float64Array(this.size + 1);
      let listed = 0;
      let unlisted = this.size + 1;
      for (let c = 0; c < this.k; c++) {
        const id = this.ids[r + c];
        if (p[id] === 0) unlisted--;
        p[id] += this.probs[r + c];
        listed += this.probs[r + c];
      }
      const rest = unlisted ? Math.max(0, 1 - listed) / unlisted : 0;
      let total = 0;
      for (let i = 0; i <= this.size; i++) {
        if (p[i] === 0) p[i] = rest;
        total += p[i];
      }
      const b = this.boundaryId;
      if (b !== void 0 && b > 0 && b <= this.size) {
        p[0] += p[b];
        p[b] = 0;
      }
      row = new Float64Array(this.size + 1);
      for (let i = 0; i <= this.size; i++) row[i] = Math.log(Math.max(MIN_P, p[i] / total));
      this.cache.set(frame, row);
      return row;
    }
    /**
     * CTC negative log-likelihood, in nats, of `labels` (token ids, no blanks) over frames `[from, to)`.
     * `repeats` are inclusive label spans that may be said again: from the end of the span, the forward
     * sum may re-enter its first label. The same arcs the alignment already uses to repeat a contiguous
     * word or ayah. No filler loop. Omitted, the sum is the plain chain.
     * `cut`, when present, removes those frames from both the emissions and the
     * recurrence; it does not replace them with blank or modify stored evidence.
     */
    nll(labels, from, to, repeats, cut) {
      if (repeats || cut || from < this.start) return ctcNll((f) => this.row(f), labels, from, to, repeats, cut);
      const key = `${from} ${to} ${Array.prototype.join.call(labels, ",")}`;
      const known = this.chains.get(key);
      if (known) return known.nll;
      const nll = ctcNll((f) => this.row(f), labels, from, to);
      if (this.chains.size >= 4096) this.chains.clear();
      this.chains.set(key, { from, nll });
      return nll;
    }
  };
  function ctcNll(rowAt, labels, from, to, repeats, cut) {
    const L = labels.length;
    if (cut && from >= cut[0] && from < cut[1]) from = cut[1];
    if (to <= from) return L ? Infinity : 0;
    const S = 2 * L + 1;
    const token = new Int32Array(S);
    const skips = new Uint8Array(S);
    for (let s = 1; s < S; s += 2) token[s] = labels[s - 1 >> 1];
    for (let s = 3; s < S; s += 2) skips[s] = token[s] !== token[s - 2] ? 1 : 0;
    const back = repeatBack(repeats, L);
    let prev = new Float64Array(S).fill(-Infinity);
    let next = new Float64Array(S);
    const r0 = rowAt(from);
    prev[0] = r0[0];
    if (L) prev[1] = r0[token[1]];
    for (let f = from + 1; f < to; f++) {
      if (cut && f >= cut[0] && f < cut[1]) continue;
      const row = rowAt(f);
      next[0] = prev[0] + row[0];
      for (let s = 1; s < S; s++) {
        let a = logAdd(prev[s], prev[s - 1]);
        if (skips[s] === 1) a = logAdd(a, prev[s - 2]);
        if (back && (s & 1) === 1) {
          const extra = back[s - 1 >> 1];
          for (let k = 0; k < extra.length; k++) a = logAdd(a, prev[extra[k]]);
        }
        next[s] = a + row[token[s]];
      }
      const swap = prev;
      prev = next;
      next = swap;
    }
    const end = L ? logAdd(prev[S - 1], prev[S - 2]) : prev[0];
    return -end;
  }
  function repeatBack(repeats, L) {
    if (!repeats?.length || !L) return null;
    const S = 2 * L + 1;
    const lists = Array.from({ length: L }, () => []);
    const seen = Array.from({ length: L }, () => /* @__PURE__ */ new Set());
    let any = false;
    for (const [start, end] of repeats) {
      if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end < start || end >= L) continue;
      const add2 = (state2) => {
        if (state2 < 0 || state2 >= S || state2 === 2 * start + 1 || seen[start].has(state2)) return;
        seen[start].add(state2);
        lists[start].push(state2);
        any = true;
      };
      add2(2 * end + 1);
      add2(2 * end + 2);
    }
    return any ? lists.map((xs) => Int32Array.from(xs)) : null;
  }
  function logAdd(a, b) {
    if (a === -Infinity) return b;
    if (b === -Infinity) return a;
    return a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b));
  }

  // src/engine/fuzzy.ts
  var UNIT = 10;
  var LENGTH_CHANGE = 2;
  var CONFUSABLE = 5;
  var SHORT_VOWEL = 5;
  var MADD_LETTERS = /* @__PURE__ */ new Set(["\u0627", "\u06E6", "\u06E5", "A", "I", "U", "aa", "ii", "uu"]);
  var SHORT_VOWELS = /* @__PURE__ */ new Set(["\u064E", "\u064F", "\u0650", "a", "i", "u"]);
  var WORD_BOUNDARY = "|";
  var CONFUSABLE_PAIRS = ["\u0647\u062D", "\u0639\u0621", "\u0635\u0633", "\u0636\u062F", "\u0637\u062A", "\u0642\u0643", "\u0630\u0632", "\u062B\u0633"];
  var confusable = new Set(CONFUSABLE_PAIRS.flatMap(([a, b]) => [a + b, b + a]));
  var CONSONANTS = new Set("\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A");
  function subCost(ref, obs) {
    if (ref === obs) return 0;
    if (confusable.has(ref + obs)) return CONFUSABLE;
    if (SHORT_VOWELS.has(ref) && SHORT_VOWELS.has(obs)) return SHORT_VOWEL;
    return UNIT;
  }
  var GHUNNA_RUNS = /* @__PURE__ */ new Set(["\u06BA", "\u06FE"]);
  var GHUNNA_DOUBLED = /* @__PURE__ */ new Set(["\u0646", "\u0645"]);
  function isLengthening(p, run) {
    if (MADD_LETTERS.has(p) || GHUNNA_RUNS.has(p)) return run >= 2;
    if (GHUNNA_DOUBLED.has(p)) return run >= 3;
    return false;
  }
  var HELD = /* @__PURE__ */ new Set([...MADD_LETTERS, ...GHUNNA_RUNS]);
  var isHeld = (p) => HELD.has(p);
  function collapseHeld(tokens) {
    const out = [];
    for (let i = 0; i < tokens.length; ) {
      let j = i;
      while (j < tokens.length && tokens[j] === tokens[i]) j++;
      const run = j - i;
      const keep = HELD.has(tokens[i]) ? 1 : GHUNNA_DOUBLED.has(tokens[i]) && run >= 3 ? 2 : run;
      for (let k = 0; k < keep; k++) out.push(tokens[i]);
      i = j;
    }
    return out;
  }
  function indelCost(p, lengthening) {
    if (lengthening) return LENGTH_CHANGE;
    if (p === WORD_BOUNDARY) return LENGTH_CHANGE;
    if (SHORT_VOWELS.has(p)) return SHORT_VOWEL;
    return UNIT;
  }
  function runAt(s, k) {
    let a = k;
    let b = k;
    while (a > 0 && s[a - 1] === s[k]) a--;
    while (b + 1 < s.length && s[b + 1] === s[k]) b++;
    return b - a + 1;
  }
  function insertionCost(ref, at, p, end = ref.length) {
    const before = at > 0 && ref[at - 1] === p ? runAt(ref, at - 1) : 0;
    const after = at < end && ref[at] === p ? runAt(ref, at) : 0;
    return indelCost(p, isLengthening(p, Math.max(before, after) + 1));
  }
  function deletionCost(ref, at) {
    return indelCost(ref[at], isLengthening(ref[at], runAt(ref, at)));
  }
  var INF = Infinity;
  var codes = /* @__PURE__ */ new Map();
  var tokenCode = (p) => {
    let c = codes.get(p);
    if (c === void 0) codes.set(p, c = codes.size);
    return c;
  };
  var subRows = [];
  function subTable(refCode) {
    const have = subRows[refCode];
    if (have && have.filled === codes.size) return have.row;
    const ref = [...codes.keys()][refCode];
    const row = new Float64Array(codes.size);
    for (const [obs, c] of codes) row[c] = ref === obs ? 0 : subCost(ref, obs) + EDIT;
    subRows[refCode] = { row, filled: codes.size };
    return row;
  }
  var EDIT = 2 ** -20;
  var MID_WORD_START = 10;
  function growingFit(ref, lo, hi) {
    const n = hi - lo;
    const del = new Float64Array(n + 1);
    for (let i = 1; i <= n; i++) del[i] = deletionCost(ref, lo + i - 1) + EDIT;
    let col = new Float64Array(n + 1).fill(INF);
    col[0] = 0;
    let cost = 0;
    let heard = 0;
    return {
      /** Phonemes pushed so far. */
      get heard() {
        return heard;
      },
      push(p) {
        const next = new Float64Array(n + 1);
        let min = next[0] = col[0] + (insertionCost(ref, lo, p, hi) + EDIT);
        for (let i = 1; i <= n; i++) {
          const r = ref[lo + i - 1];
          let v = col[i] + (insertionCost(ref, lo + i, p, hi) + EDIT);
          const sub = col[i - 1] + (r === p ? 0 : subCost(r, p) + EDIT);
          if (sub < v) v = sub;
          const gap = next[i - 1] + del[i];
          if (gap < v) v = gap;
          next[i] = v;
          if (v < min) min = v;
        }
        col = next;
        cost = min;
        heard++;
      },
      // As `alignSubstring` reports it: the weighted cost, without the edit count that only breaks ties.
      cost: () => cost < INF ? Math.floor(cost) : null
    };
  }
  var indelFloor = (p) => indelCost(p, isLengthening(p, Infinity));
  function fitBounds(ref, starts, end, obs, bar) {
    const m = obs.length;
    const found = [];
    const floor = new Float64Array(m);
    const plain = new Float64Array(m);
    for (let j = 0; j < m; j++) [floor[j], plain[j]] = [indelFloor(obs[j]), indelCost(obs[j], false)];
    const subs = /* @__PURE__ */ new Map();
    const subRow = (r) => {
      let row = subs.get(r);
      if (!row) {
        row = new Float64Array(m);
        for (let j = 0; j < m; j++) row[j] = subCost(r, obs[j]);
        subs.set(r, row);
      }
      return row;
    };
    const rows = [new Float64Array(m + 1)];
    for (let j = 1; j <= m; j++) rows[0][j] = rows[0][j - 1] + floor[j - 1];
    const walk = (a, b, depth, best) => {
      if (best < bar) {
        for (let k = a; k < b; k++) found.push({ start: starts[k], bound: best });
        return;
      }
      const row = rows[depth];
      const next = rows[depth + 1] ??= new Float64Array(m + 1);
      for (let k = a; k < b; ) {
        const s = starts[k];
        const e = end(s);
        if (s + depth >= e) {
          k++;
          continue;
        }
        const r = ref[s + depth];
        let l = k + 1;
        while (l < b && starts[l] + depth < end(starts[l]) && ref[starts[l] + depth] === r) l++;
        const one = l - k === 1;
        const del = one ? deletionCost(ref, s + depth) : indelFloor(r);
        const sub = subRow(r);
        const at = s + depth + 1;
        const [before, after] = [ref[at - 1], at < e ? ref[at] : ""];
        let min = next[0] = row[0] + del;
        for (let j = 1; j <= m; j++) {
          const p = obs[j - 1];
          let v = row[j] + del;
          const d = row[j - 1] + sub[j - 1];
          if (d < v) v = d;
          const ins = next[j - 1] + (!one ? floor[j - 1] : p === before || p === after ? insertionCost(ref, at, p, e) : plain[j - 1]);
          if (ins < v) v = ins;
          next[j] = v;
          if (v < min) min = v;
        }
        if (min < bar) walk(k, l, depth + 1, Math.min(best, next[m]));
        k = l;
      }
    };
    walk(0, starts.length, 0, rows[0][m]);
    return found.sort((x, y) => x.bound - y.bound);
  }
  function alignSubstring(ref, lo, hi, obs, isStart, options = {}) {
    const n = hi - lo;
    const m = obs.length;
    const w = m + 1;
    const d = new Float64Array((n + 1) * w);
    const at = (i2, j2) => i2 * w + j2;
    const r = (i2) => ref[lo + i2 - 1];
    const insCost = (i2, j2) => insertionCost(ref, lo + i2, obs[j2 - 1], hi) + EDIT;
    const delCost = (i2) => deletionCost(ref, lo + i2 - 1) + EDIT;
    const sub = (i2, j2) => r(i2) === obs[j2 - 1] ? 0 : subCost(r(i2), obs[j2 - 1]) + EDIT;
    const startCost = (i2) => isStart(lo + i2) ? 0 : options.strictStart ? INF : MID_WORD_START;
    const skip = new Float64Array(m + 1).fill(INF);
    skip[0] = 0;
    if (options.conf) for (let j2 = 1; j2 <= m; j2++) skip[j2] = skip[j2 - 1] + Math.round(UNIT * options.conf[j2 - 1]) + EDIT;
    const obsCode = new Int32Array(m + 1);
    const insBase = new Float64Array(m + 1);
    for (let j2 = 1; j2 <= m; j2++) {
      obsCode[j2] = tokenCode(obs[j2 - 1]);
      insBase[j2] = indelCost(obs[j2 - 1], false) + EDIT;
    }
    for (let i2 = 0; i2 <= n; i2++) {
      const start = startCost(i2);
      const row = i2 * w;
      d[row] = start;
      const prevCode = lo + i2 > 0 ? tokenCode(ref[lo + i2 - 1]) : -1;
      const nextCode = lo + i2 < hi ? tokenCode(ref[lo + i2]) : -1;
      const del = i2 > 0 ? delCost(i2) : INF;
      const subRow = i2 > 0 ? subTable(prevCode) : null;
      for (let j2 = 1; j2 <= m; j2++) {
        const c = obsCode[j2];
        const ins = c === prevCode || c === nextCode ? insCost(i2, j2) : insBase[j2];
        let best = Math.min(d[row + j2 - 1] + ins, start + skip[j2]);
        if (subRow) best = Math.min(best, d[row - w + j2 - 1] + subRow[c], d[row - w + j2] + del);
        d[row + j2] = best;
      }
    }
    let endI = -1;
    for (let i2 = 0; i2 <= n; i2++) if (endI === -1 || d[at(i2, m)] < d[at(endI, m)]) endI = i2;
    if (endI === -1 || d[at(endI, m)] >= INF) return null;
    const ops = [];
    let i = endI;
    let j = m;
    while (j > 0) {
      const here = d[at(i, j)];
      if (here === startCost(i) + skip[j]) {
        for (let k = j; k > 0; k--) ops.push({ op: "ins", obs: obs[k - 1], obsAt: k - 1 });
        break;
      }
      if (i > 0 && j > 0 && here === d[at(i - 1, j - 1)] + sub(i, j)) {
        ops.push(r(i) === obs[j - 1] ? { op: "match", ref: r(i), refAt: i - 1, obsAt: j - 1 } : { op: "sub", ref: r(i), obs: obs[j - 1], refAt: i - 1, obsAt: j - 1 });
        i--;
        j--;
      } else if (i > 0 && here === d[at(i - 1, j)] + delCost(i)) {
        ops.push({ op: "del", ref: r(i), refAt: i - 1 });
        i--;
      } else {
        ops.push({ op: "ins", obs: obs[j - 1], obsAt: j - 1 });
        j--;
      }
    }
    ops.reverse();
    for (const o of ops) if (o.op !== "ins") o.refAt -= i;
    const length = endI - i;
    const edits = ops.filter((o) => o.op !== "match").length;
    return { start: lo + i, end: lo + endI, cost: Math.floor(d[at(endI, m)]), per: length ? edits / length : edits ? Infinity : 0, path: ops };
  }

  // src/engine/noisy-channel.ts
  var ALPHA = 0.5;
  function channelFromCounts(c) {
    const n = c.phones.length;
    const index = new Map(c.phones.map((p, i) => [p, i]));
    const logSub = [];
    const logDel = new Float64Array(n);
    for (let w = 0; w < n; w++) {
      let total = c.del[w] ?? 0;
      const rowCounts = c.sub[w] ?? [];
      for (let h = 0; h < n; h++) total += rowCounts[h] ?? 0;
      const z = total + ALPHA * (n + 1);
      const row = new Float64Array(n);
      for (let h = 0; h < n; h++) row[h] = Math.log(((rowCounts[h] ?? 0) + ALPHA) / z);
      logDel[w] = Math.log(((c.del[w] ?? 0) + ALPHA) / z);
      logSub.push(row);
    }
    const logIns = new Float64Array(n);
    const zIns = Math.max(1, c.nWritten) + ALPHA * n;
    for (let h = 0; h < n; h++) logIns[h] = Math.log(((c.ins[h] ?? 0) + ALPHA) / zIns);
    return { phones: c.phones, index, logSub, logDel, logIns, cut: c.cut };
  }
  var NEG = -1e9;
  function spanLogP(heard, written, ch) {
    const n = heard.length;
    const m = written.length;
    const hi = heard.map((p) => ch.index.get(p) ?? -1);
    const wi = written.map((p) => ch.index.get(p) ?? -1);
    const w = m + 1;
    const dp = new Float64Array((n + 1) * w).fill(NEG);
    const at = (i, j) => i * w + j;
    dp[0] = 0;
    for (let i = 0; i <= n; i++) {
      for (let j = 0; j <= m; j++) {
        const cur = dp[at(i, j)];
        if (cur <= NEG / 2) continue;
        if (i < n) {
          const h = hi[i];
          const add2 = h < 0 ? Math.log(ALPHA / (ALPHA * ch.phones.length)) : ch.logIns[h];
          const to = at(i + 1, j);
          if (cur + add2 > dp[to]) dp[to] = cur + add2;
        }
        if (j < m) {
          const wr = wi[j];
          const add2 = wr < 0 ? Math.log(ALPHA / (ALPHA * (ch.phones.length + 1))) : ch.logDel[wr];
          const to = at(i, j + 1);
          if (cur + add2 > dp[to]) dp[to] = cur + add2;
        }
        if (i < n && j < m) {
          const h = hi[i];
          const wr = wi[j];
          const add2 = h < 0 || wr < 0 ? Math.log(ALPHA / (ALPHA * (ch.phones.length + 1))) : ch.logSub[wr][h];
          const to = at(i + 1, j + 1);
          if (cur + add2 > dp[to]) dp[to] = cur + add2;
        }
      }
    }
    return dp[at(n, m)];
  }

  // src/engine/listener-channel.ts
  var LISTENER_CHANNEL = { "phones": ["\u0621", "\u0628", "\u062A", "\u062B", "\u062C", "\u062D", "\u062E", "\u062F", "\u0630", "\u0631", "\u0632", "\u0633", "\u0634", "\u0635", "\u0636", "\u0637", "\u0638", "\u0639", "\u063A", "\u0641", "\u0642", "\u0643", "\u0644", "\u0645", "\u0646", "\u0647", "\u0648", "\u064A", "\u0627", "\u06E6", "\u06E5", "\u064E", "\u064F", "\u0650", "\u06EA", "\u0640", "\u0672", "\u0687", "\u06BA", "\u06FE", "\u06DC", "\u0619"], "sub": [[155, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 246, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0], [0, 0, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [2, 2, 0, 0, 0, 42, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 2, 0, 0, 0, 87, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 2, 7, 0, 0, 0, 2, 87, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 139, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 130, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 2, 0, 0, 0, 0, 0, 0, 1, 0, 179, 0, 3, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 27, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 94, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 87, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 102, 5, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 92, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 528, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 97, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 59, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 44, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 162, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 176, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 152, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1422, 1, 5, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 45, 1, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 1, 402, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], "del": [35, 23, 0, 0, 2, 5, 2, 28, 5, 19, 0, 9, 0, 7, 0, 6, 0, 6, 0, 7, 9, 0, 17, 4, 1, 12, 32, 9, 41, 8, 6, 134, 12, 27, 0, 0, 0, 0, 0, 0, 0, 0], "ins": [0, 2, 0, 0, 0, 0, 0, 0, 0, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 6, 0, 1, 2, 1, 0, 0, 0, 0, 8, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0], "nWritten": 5246, "cut": 11.784810472510289 };

  // src/engine/gap-decode.ts
  var GAP_PAD_S = 0.3;
  var GAP_MIN_CONF = 0.6;
  var CONSONANTS2 = new Set("\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A");
  var MIN_ADDED = 3;
  function minGapFrames(frameMs) {
    return Math.max(1, Math.round(GAP_PAD_S * 1e3 / frameMs));
  }
  function placeGap(phonemes, gap, kept) {
    const placed = kept.map((p) => ({
      ...p,
      start: Math.max(gap.fromFrame, Math.min(gap.toFrame - 1, p.start)),
      end: Math.max(gap.fromFrame, Math.min(gap.toFrame - 1, Math.max(p.start, p.end)))
    }));
    return [
      ...phonemes.filter((p) => (p.start + p.end) / 2 < gap.fromFrame || (p.start + p.end) / 2 >= gap.toFrame),
      ...placed
    ].sort((a, b) => a.start - b.start || a.end - b.end);
  }
  function gapCarriesAddition(phones) {
    if (phones.length < MIN_ADDED) return false;
    let consonants2 = 0;
    for (const ph of phones) if (CONSONANTS2.has(ph.p)) consonants2++;
    return consonants2 >= 2;
  }
  function recoverGapPhonemes(decoded, gapStart, gapEnd, left, right) {
    const mid = decoded.filter((p) => {
      const centre = (p.start + p.end) / 2;
      return centre >= gapStart && centre < gapEnd;
    });
    let a = 0;
    const leftChars = [...left];
    for (let k = Math.min(mid.length, leftChars.length); k > 0; k--) {
      if (left.endsWith(mid.slice(0, k).map((p) => p.p).join(""))) {
        a = k;
        break;
      }
    }
    const last = leftChars.at(-1);
    while (a < mid.length && last !== void 0 && mid[a].p === last) a++;
    let b = mid.length;
    const rightChars = [...right];
    for (let k = Math.min(b - a, rightChars.length); k > 0; k--) {
      if (right.startsWith(mid.slice(b - k, b).map((p) => p.p).join(""))) {
        b -= k;
        break;
      }
    }
    const first = rightChars[0];
    while (b > a && first !== void 0 && mid[b - 1].p === first) b--;
    return mid.slice(a, b);
  }
  function interWordGaps(args) {
    const { phonemes, from, to, wordAt, wordText, obs, minFrames } = args;
    const minConf = args.minConf ?? GAP_MIN_CONF;
    if (!obs.length || to <= from) return [];
    const path = align(phonemes.slice(from, to), obs.map((p) => p.p).join(""));
    const segs = [];
    for (const op of path) {
      if (op.op !== "match" && op.op !== "sub") continue;
      const wi = wordAt(from + op.refAt);
      const ph = obs[op.obsAt];
      const tail = segs.at(-1);
      if (!tail || tail.wi !== wi) segs.push({ wi, first: ph.start, last: ph.end, confident: ph.conf >= minConf });
      else {
        tail.last = ph.end;
        if (ph.conf >= minConf) tail.confident = true;
      }
    }
    const gaps = [];
    for (let i = 0; i < segs.length - 1; i++) {
      const left = segs[i];
      const right = segs[i + 1];
      if (right.wi !== left.wi + 1 || !left.confident || !right.confident) continue;
      const fromFrame = left.last + 1;
      const toFrame = right.first;
      if (toFrame - fromFrame < minFrames) continue;
      const leftText = wordText(left.wi);
      const rightText = wordText(right.wi);
      if (!leftText || !rightText) continue;
      gaps.push({ fromFrame, toFrame, left: leftText, right: rightText });
    }
    return gaps;
  }

  // src/engine/local.ts
  var JUMP_COST = 2 * UNIT;
  var JUMP_DISTANCE = 1e-3;
  var BACK_AYAHS = 2;
  var AHEAD_AYAHS = 2;
  var SURAH_ENTRY = 3 * UNIT;
  var RECENT = 16;
  function createLocalSearch(index, start, options = {}) {
    const counting = options.countMatches !== false;
    const consonants2 = options.countConsonants === true && counting;
    const passage = options.passage;
    const ref = index.phonemes;
    const ayahOfWord = [];
    const ayahStart = [];
    const ayahEnd = [];
    index.words.forEach((w, i) => {
      const prev = index.words[i - 1];
      if (!prev || prev.surah !== w.surah || prev.ayah !== w.ayah) ayahStart.push(w.start);
      ayahOfWord.push(ayahStart.length - 1);
      ayahEnd[ayahStart.length - 1] = w.end;
    });
    const wordStarts = new Set(index.words.map((w) => w.start));
    const surahFirst = new Set(index.words.filter((w, i) => i > 0 && w.surah !== index.words[i - 1].surah && w.surah !== 9).map((w) => w.start));
    const surahOf = (offset) => index.words[index.wordAt(offset)].surah;
    const entry = (offset) => surahFirst.has(offset) ? SURAH_ENTRY : 0;
    const crossing = (offset) => surahOf(offset) === surahOf(Math.max(0, best - 1)) ? 0 : SURAH_ENTRY;
    const ayahOf = (offset) => ayahOfWord[index.wordAt(Math.max(0, offset - 1))];
    let lo = 0;
    let cost = new Float64Array(0);
    let origin = new Int32Array(0);
    let edits = new Int32Array(0);
    let matches = new Int32Array(0);
    let consonantHits = new Int32Array(0);
    let previous = new Int32Array(0);
    let best = start.offset;
    let ayah = -1;
    const recent = [];
    const recentre = (offset) => {
      const a = ayahOf(offset);
      if (a === ayah) return;
      ayah = a;
      const newLo = ayahStart[Math.max(0, a - BACK_AYAHS)];
      const newHi = ayahEnd[Math.min(ayahEnd.length - 1, a + AHEAD_AYAHS)];
      const c = new Float64Array(newHi - newLo + 1).fill(Infinity);
      const o = new Int32Array(c.length);
      const e = new Int32Array(c.length);
      const m = new Int32Array(counting ? c.length : 0);
      const q = new Int32Array(consonants2 ? c.length : 0);
      const r = new Int32Array(consonants2 ? c.length : 0);
      for (let i = 0; i < c.length; i++) {
        const old = newLo + i - lo;
        if (old >= 0 && old < cost.length) {
          c[i] = cost[old];
          o[i] = origin[old];
          e[i] = edits[old];
          if (counting) m[i] = matches[old];
          if (consonants2) {
            q[i] = consonantHits[old];
            r[i] = previous[old];
          }
        }
      }
      lo = newLo;
      cost = c;
      origin = o;
      edits = e;
      matches = m;
      consonantHits = q;
      previous = r;
    };
    recentre(start.offset);
    cost[start.offset - lo] = 0;
    origin[start.offset - lo] = start.origin;
    edits[start.offset - lo] = start.edits;
    if (counting) matches[start.offset - lo] = start.wordMatches ?? 0;
    if (consonants2) consonantHits[start.offset - lo] = start.consonantMatches ?? 0;
    return {
      step(p) {
        const n = cost.length;
        const base = cost[best - lo];
        const jumpsTo = passage && best >= passage.from && best <= passage.to ? passage.to : Infinity;
        const c = new Float64Array(n);
        const o = new Int32Array(n);
        const e = new Int32Array(n);
        const m = new Int32Array(counting ? n : 0);
        const q = new Int32Array(consonants2 ? n : 0);
        const r = new Int32Array(consonants2 ? n : 0);
        for (let i = 0; i < n; i++) {
          const at = lo + i;
          let bc = cost[i] + insertionCost(ref, at, p);
          let bo = origin[i];
          let be = edits[i] + 1;
          let bm = counting ? matches[i] : 0;
          let bq = consonants2 ? consonantHits[i] : 0;
          let br = consonants2 ? previous[i] : 0;
          if (i > 0) {
            const s = subCost(ref[at - 1], p) + entry(at - 1);
            const edit = ref[at - 1] === p ? 0 : 1;
            const opens = wordStarts.has(at - 1);
            const hit = consonants2 && edit === 0 && CONSONANTS.has(p) && (opens || ref[at - 2] !== p) ? 1 : 0;
            if (cost[i - 1] + s <= bc) {
              bc = cost[i - 1] + s;
              bo = origin[i - 1];
              be = edits[i - 1] + edit;
              if (counting) bm = (opens ? 0 : matches[i - 1]) + 1 - edit;
              if (consonants2) {
                bq = (opens ? 0 : consonantHits[i - 1]) + hit;
                br = opens ? matches[i - 1] : previous[i - 1];
              }
            }
            const from = at - 1;
            if (from !== best && from < jumpsTo && wordStarts.has(from)) {
              const enter = entry(at - 1) && !(options.restartNoEntry && !crossing(from)) ? entry(at - 1) : 0;
              const j = base + JUMP_COST + Math.abs(from - best) * JUMP_DISTANCE + s - entry(at - 1) + enter + (entry(at - 1) ? 0 : crossing(from));
              if (j < bc) {
                bc = j;
                bo = from;
                be = edit;
                bm = 1 - edit;
                bq = hit;
                br = 0;
              }
            }
            const d = c[i - 1] + deletionCost(ref, at - 1) + entry(at - 1);
            if (d < bc) {
              bc = d;
              bo = o[i - 1];
              be = e[i - 1] + 1;
              if (counting) bm = opens ? 0 : m[i - 1];
              if (consonants2) {
                bq = opens ? 0 : q[i - 1];
                br = opens ? m[i - 1] : r[i - 1];
              }
            }
          }
          c[i] = bc;
          o[i] = bo;
          e[i] = be;
          if (counting) m[i] = bm;
          if (consonants2) {
            q[i] = bq;
            r[i] = br;
          }
        }
        let k = -1;
        for (let i = 0; i < n; i++) {
          if (k === -1 || c[i] < c[k] || c[i] === c[k] && Math.abs(lo + i - best - 1) < Math.abs(lo + k - best - 1)) k = i;
        }
        const min = c[k];
        for (let i = 0; i < n; i++) c[i] -= min;
        recent.push(min - base);
        if (recent.length > RECENT) recent.shift();
        cost = c;
        origin = o;
        edits = e;
        matches = m;
        consonantHits = q;
        previous = r;
        best = lo + k;
        recentre(best);
      },
      position() {
        const i = best - lo;
        const recentCost = recent.length ? recent.reduce((a, b) => a + b, 0) / UNIT / recent.length : 0;
        return {
          offset: best,
          origin: origin[i],
          edits: edits[i],
          recentCost,
          stepCost: (recent.at(-1) ?? 0) / UNIT,
          wordMatches: counting ? matches[i] : 0,
          consonantMatches: consonants2 ? consonantHits[i] : 0,
          previousMatches: consonants2 ? previous[i] : 0
        };
      },
      // Steps replace the arrays rather than writing into them, so a saved state can share them.
      save: () => ({ lo, cost, origin, edits, matches, consonantHits, previous, best, ayah, recent: [...recent] }),
      restore(state2) {
        const s = state2;
        ({ lo, cost, origin, edits, matches, consonantHits, previous, best, ayah } = s);
        recent.splice(0, recent.length, ...s.recent);
      }
    };
  }

  // src/engine/reference.ts
  var WORD_BOUNDARY2 = "|";
  var LEGACY_TO_ATOMIC = {
    "\u064E": "a",
    "\u0650": "i",
    "\u064F": "u",
    "\u0627": "A",
    "\u06E6": "I",
    "\u06E5": "U",
    "\u0672": "\u0621",
    "\u06FE": "\u0645",
    "\u06EA": "A",
    "\u0640": "A"
  };
  var SHORT_FOR_LONG = { A: "a", I: "i", U: "u" };
  function normalizePhonemesForReference(phonemes, index) {
    if (index.inventoryId !== "tilawa-atomic-v3" || [...phonemes].every((p) => index.tokens.has(p))) return phonemes;
    const out = [];
    for (const raw of phonemes) {
      const p = LEGACY_TO_ATOMIC[raw] ?? raw;
      if (!index.tokens.has(p) || p === index.boundary) continue;
      if (SHORT_FOR_LONG[p] && out.at(-1) === SHORT_FOR_LONG[p]) out.pop();
      if (out.at(-1) !== p) out.push(p);
    }
    return out.join("") || phonemes;
  }
  var GRAM_SIZE = 4;
  function plainOnset(connected, iso) {
    if (!connected || !iso || connected[0] !== iso[0]) return void 0;
    const run = (s) => {
      let n = 1;
      while (s[n] === s[0]) n++;
      return n;
    };
    const extra = run(connected) - run(iso);
    return extra > 0 ? connected.slice(extra) : void 0;
  }
  var EMPTY_STRINGS = Object.freeze([]);
  function dedupForms(connected, waqf, iso, wasl) {
    const wLen = waqf ? waqf.length : 0;
    const iLen = iso ? iso.length : 0;
    if (connected && !wasl && wLen <= 1 && iLen <= 1) {
      const w0 = wLen === 1 ? waqf[0] : "";
      const i0 = iLen === 1 ? iso[0] : "";
      if (!w0 || w0 === connected) return !i0 || i0 === connected ? [connected] : [connected, i0];
      return !i0 || i0 === connected || i0 === w0 ? [connected, w0] : [connected, w0, i0];
    }
    const out = [];
    if (connected) out.push(connected);
    if (waqf) {
      for (let i = 0; i < wLen; i++) {
        const s = waqf[i];
        if (s && out.indexOf(s) < 0) out.push(s);
      }
    }
    if (iso) {
      for (let i = 0; i < iLen; i++) {
        const s = iso[i];
        if (s && out.indexOf(s) < 0) out.push(s);
      }
    }
    if (wasl && out.indexOf(wasl) < 0) out.push(wasl);
    return out;
  }
  function loadReferenceIndex(asset) {
    if (isV3(asset)) return loadV3(asset);
    const words = [];
    const wordForms = [];
    const isolatedWordForms = [];
    const wordText = [];
    const pParts = [];
    let offset = 0;
    for (let ai = 0; ai < asset.ayahs.length; ai++) {
      const ayah = asset.ayahs[ai];
      const base = offset;
      const w = ayah.w;
      const o = ayah.o;
      const p = ayah.p;
      const iso = ayah.iso;
      for (let i = 0; i < w.length; i++) {
        const start = o[i];
        const end = i + 1 < o.length ? o[i + 1] : p.length;
        words.push({ surah: ayah.s, ayah: ayah.a, word: i + 1, start: base + start, end: base + end });
        const connected = p.slice(start, end);
        const isoWord = iso[i];
        const onset = plainOnset(connected, isoWord);
        const forms = [];
        if (connected) forms.push(connected);
        if (isoWord && forms.indexOf(isoWord) < 0) forms.push(isoWord);
        if (onset && forms.indexOf(onset) < 0) forms.push(onset);
        wordForms.push(forms);
        isolatedWordForms.push(isoWord);
        wordText.push(w[i]);
      }
      pParts.push(p);
      offset += p.length;
    }
    return finish(asset.version, asset.inventory.id, asset.inventory.tokens, pParts.join(""), words, { wordForms, isolatedWordForms, wordText });
  }
  var isV3 = (a) => "compact_tokens" in a.inventory;
  function loadV3(asset) {
    const words = [];
    const wordForms = [];
    const isolatedWordForms = [];
    const waqfForms = [];
    const waslForms = [];
    const waqfMadd = [];
    const wordText = [];
    const pParts = [];
    const auxGem = [];
    const auxMadd = [];
    const auxTafkheem = [];
    const auxGhunna = [];
    const auxQalqalah = [];
    let offset = 0;
    for (let ai = 0; ai < asset.ayahs.length; ai++) {
      const ayah = asset.ayahs[ai];
      const w = ayah.w;
      const o = ayah.o;
      const p = ayah.p;
      const aWaqf = ayah.waqf;
      const aIso = ayah.iso;
      const aWm = ayah.wm;
      const aAux = ayah.aux;
      const wLen = w.length;
      for (let i = 0; i < wLen; i++) {
        const oStart = o[i];
        const oEnd = i + 1 < o.length ? o[i + 1] - 1 : p.length;
        const connected = p.slice(oStart, oEnd);
        const start = offset;
        offset += connected.length;
        pParts.push(connected);
        auxGem.push(aAux.gem.slice(oStart, oEnd));
        auxMadd.push(aAux.madd.slice(oStart, oEnd));
        auxTafkheem.push(aAux.tafkheem.slice(oStart, oEnd));
        auxGhunna.push(aAux.ghunna.slice(oStart, oEnd));
        auxQalqalah.push(aAux.qalqalah.slice(oStart, oEnd));
        words.push({ surah: ayah.s, ayah: ayah.a, word: i + 1, start, end: offset });
        const last = i === wLen - 1;
        const wasl = last && ayah.we && ayah.we !== connected ? ayah.we : void 0;
        const wq = aWaqf[i];
        const is = aIso[i];
        wordForms.push(dedupForms(connected, wq, is, wasl));
        isolatedWordForms.push(is?.[0] ?? connected);
        waqfForms.push(wq ?? EMPTY_STRINGS);
        waslForms.push(wasl);
        waqfMadd.push(aWm?.[i] ?? 0);
        wordText.push(w[i]);
      }
    }
    const aux = {
      gem: auxGem.join(""),
      madd: auxMadd.join(""),
      tafkheem: auxTafkheem.join(""),
      ghunna: auxGhunna.join(""),
      qalqalah: auxQalqalah.join("")
    };
    return finish(asset.version, asset.inventory.id, asset.inventory.compact_tokens, pParts.join(""), words, {
      wordForms,
      isolatedWordForms,
      wordText,
      boundary: WORD_BOUNDARY2,
      waqfForms,
      waslForms,
      waqfMadd,
      aux
    });
  }
  var loaderBuilt = /* @__PURE__ */ new WeakSet();
  function buildGramsMap(phonemes, gramSize) {
    const grams = /* @__PURE__ */ new Map();
    for (let i = 0; i + gramSize <= phonemes.length; i++) {
      const g = phonemes.slice(i, i + gramSize);
      const list = grams.get(g);
      if (list) list.push(i);
      else grams.set(g, [i]);
    }
    return grams;
  }
  function finish(version2, inventoryId, tokens, phonemes, words, extra) {
    const starts = new Int32Array(words.length);
    for (let i = 0; i < words.length; i++) starts[i] = words[i].start;
    const wordAt = (offset) => {
      let lo = 0;
      let hi = starts.length - 1;
      while (lo < hi) {
        const mid = lo + hi + 1 >> 1;
        if (starts[mid] <= offset) lo = mid;
        else hi = mid - 1;
      }
      return lo;
    };
    let gramsCache;
    const index = {
      version: version2,
      inventoryId,
      tokens: new Set(tokens),
      phonemes,
      words,
      ...extra,
      gramSize: GRAM_SIZE,
      get grams() {
        return gramsCache ??= buildGramsMap(phonemes, GRAM_SIZE);
      },
      wordAt
    };
    loaderBuilt.add(index);
    return index;
  }
  var compactGramCache = /* @__PURE__ */ new WeakMap();
  function buildCompactGrams(phonemes) {
    const n = phonemes.length;
    if (n < 4) return null;
    const charToId = new Uint8Array(2048);
    const ids = new Uint8Array(n);
    let nextId = 1;
    for (let i = 0; i < n; i++) {
      const c = phonemes.charCodeAt(i);
      if (c >= 2048) return null;
      let id = charToId[c];
      if (id === 0) {
        if (nextId >= 64) return null;
        id = nextId++;
        charToId[c] = id;
      }
      ids[i] = id;
    }
    let cap = 64;
    const target = Math.min(1 << 17, n * 2);
    while (cap < target) cap <<= 1;
    let mask = cap - 1;
    let keys = new Int32Array(cap);
    let counts = new Int32Array(cap);
    let used = 0;
    let limit = cap * 2 / 3;
    let grew = false;
    const slotOf = new Int32Array(n);
    const grow = () => {
      grew = true;
      const oldKeys = keys;
      const oldCounts = counts;
      cap <<= 1;
      mask = cap - 1;
      limit = cap * 2 / 3;
      keys = new Int32Array(cap);
      counts = new Int32Array(cap);
      for (let s = 0; s < oldKeys.length; s++) {
        const k2 = oldKeys[s];
        if (k2 === 0) continue;
        let slot = Math.imul(k2, 2654435761) & mask;
        while (keys[slot] !== 0) slot = slot + 1 & mask;
        keys[slot] = k2;
        counts[slot] = oldCounts[s];
      }
    };
    let k = ids[0] << 12 | ids[1] << 6 | ids[2];
    for (let i = 3; i < n; i++) {
      k = k << 6 & 16777215 | ids[i];
      let slot = Math.imul(k, 2654435761) & mask;
      for (; ; ) {
        const cur = keys[slot];
        if (cur === k) {
          counts[slot]++;
          slotOf[i] = slot;
          break;
        }
        if (cur === 0) {
          keys[slot] = k;
          counts[slot] = 1;
          slotOf[i] = slot;
          if (++used >= limit) grow();
          break;
        }
        slot = slot + 1 & mask;
      }
    }
    const heads = new Int32Array(cap);
    const writePos = new Int32Array(cap);
    let total = 0;
    for (let s = 0; s < cap; s++) {
      if (keys[s] !== 0) {
        heads[s] = total;
        writePos[s] = total;
        total += counts[s];
      }
    }
    const offsets = new Int32Array(total);
    if (!grew) {
      for (let i = 3; i < n; i++) offsets[writePos[slotOf[i]]++] = i - 3;
    } else {
      k = ids[0] << 12 | ids[1] << 6 | ids[2];
      for (let i = 3; i < n; i++) {
        k = k << 6 & 16777215 | ids[i];
        let slot = Math.imul(k, 2654435761) & mask;
        while (keys[slot] !== k) slot = slot + 1 & mask;
        offsets[writePos[slot]++] = i - 3;
      }
    }
    return { charToId, mask, keys, heads, counts, offsets };
  }
  function gramLookup(index) {
    if (!loaderBuilt.has(index) || index.gramSize !== 4) return (g) => index.grams.get(g);
    let table = compactGramCache.get(index);
    if (table === void 0) {
      table = buildCompactGrams(index.phonemes);
      compactGramCache.set(index, table);
    }
    if (!table) return (g) => index.grams.get(g);
    const { charToId, mask, keys, heads, counts, offsets } = table;
    return (gram) => {
      const c0 = gram.charCodeAt(0), c1 = gram.charCodeAt(1), c2 = gram.charCodeAt(2), c3 = gram.charCodeAt(3);
      if ((c0 | c1 | c2 | c3) >= 2048) return void 0;
      const i0 = charToId[c0], i1 = charToId[c1], i2 = charToId[c2], i3 = charToId[c3];
      if (i0 === 0 || i1 === 0 || i2 === 0 || i3 === 0) return void 0;
      const k = i0 << 18 | i1 << 12 | i2 << 6 | i3;
      let slot = Math.imul(k, 2654435761) & mask;
      for (; ; ) {
        const cur = keys[slot];
        if (cur === k) {
          const h = heads[slot];
          return offsets.subarray(h, h + counts[slot]);
        }
        if (cur === 0) return void 0;
        slot = slot + 1 & mask;
      }
    };
  }
  var wordStartCache = /* @__PURE__ */ new WeakMap();
  function wordStartFn(index) {
    let fn = wordStartCache.get(index);
    if (fn) return fn;
    const len = index.phonemes.length;
    let inBounds = true;
    for (let i = 0; i < index.words.length; i++) {
      const s = index.words[i].start;
      if (s < 0 || s > len) {
        inBounds = false;
        break;
      }
    }
    if (inBounds) {
      const mask = new Uint8Array(len + 1);
      for (let i = 0; i < index.words.length; i++) mask[index.words[i].start] = 1;
      fn = (offset) => offset >= 0 && offset <= len && mask[offset] === 1;
    } else {
      const set = new Set(index.words.map((w) => w.start));
      fn = (offset) => set.has(offset);
    }
    wordStartCache.set(index, fn);
    return fn;
  }
  var ayahLayoutCache = /* @__PURE__ */ new WeakMap();
  function ayahLayout(index) {
    let layout = ayahLayoutCache.get(index);
    if (layout) return layout;
    const words = index.words;
    const n = words.length;
    const ayahOf = new Int32Array(n);
    const first = [];
    const last = [];
    let prevSurah = -1;
    let prevAyah = -1;
    let idx = -1;
    for (let i = 0; i < n; i++) {
      const w = words[i];
      if (w.surah !== prevSurah || w.ayah !== prevAyah) {
        prevSurah = w.surah;
        prevAyah = w.ayah;
        idx++;
        first.push(i);
        last.push(i);
      } else {
        last[idx] = i;
      }
      ayahOf[i] = idx;
    }
    layout = { ayahOf, ayahFirst: Int32Array.from(first), ayahLast: Int32Array.from(last) };
    ayahLayoutCache.set(index, layout);
    return layout;
  }
  var fatihaCache = /* @__PURE__ */ new WeakMap();
  function fatihaMeta(index) {
    let meta = fatihaCache.get(index);
    if (meta) return meta;
    const words = index.words;
    let f1First = -1;
    let f1Last = -1;
    let ayah2Start = -1;
    let rabbiWord = -1;
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      if (w.surah === 1) {
        if (w.ayah === 1) {
          if (f1First < 0) f1First = i;
          f1Last = i;
        } else if (w.ayah === 2) {
          if (ayah2Start < 0) ayah2Start = w.start;
          if (w.word === 3 && rabbiWord < 0) rabbiWord = i;
        }
      } else if (f1First >= 0 && ayah2Start >= 0 && rabbiWord >= 0) {
        break;
      }
    }
    meta = {
      basmala: f1First >= 0 ? index.phonemes.slice(words[f1First].start, words[f1Last].end) : "",
      ayah1Start: f1First >= 0 ? words[f1First].start : -1,
      ayah2Start,
      rabbiWord
    };
    fatihaCache.set(index, meta);
    return meta;
  }

  // src/engine/parallel-phrases.ts
  var PHRASE_SWITCH = 4;
  var PHRASE_PEAK = 0.1;
  var PHRASE = 4;
  var MARKS = new Set("\u064E\u064F\u0650\u06EA\u06E6\u06E5\u0627\u0640\u06DC\u0619");
  function letterSkeleton(word) {
    const n = word.length;
    let out = "";
    let dirty = false;
    for (let i = 0; i < n; i++) {
      const c = word.charCodeAt(i);
      if (c === 1600 || c >= 1611 && c <= 1631 || c === 1648 || c >= 1750 && c <= 1773) {
        if (!dirty) {
          out = word.slice(0, i);
          dirty = true;
        }
        continue;
      }
      if (c === 1649 || c === 1571 || c === 1573 || c === 1570) {
        if (!dirty) {
          out = word.slice(0, i);
          dirty = true;
        }
        out += "\u0627";
        continue;
      }
      if (c === 1609) {
        if (!dirty) {
          out = word.slice(0, i);
          dirty = true;
        }
        out += "\u064A";
        continue;
      }
      if (dirty) out += word[i];
    }
    return dirty ? out : word;
  }
  var skelCache = /* @__PURE__ */ new WeakMap();
  function wordSkeletons(index) {
    let hit = skelCache.get(index);
    if (hit !== void 0) return hit;
    const text = index.wordText;
    if (!text || text.length !== index.words.length) {
      skelCache.set(index, null);
      return null;
    }
    const n = text.length;
    const skels = new Array(n);
    const ids = new Int32Array(n);
    const idBySkel = /* @__PURE__ */ new Map();
    const rawCache = /* @__PURE__ */ new Map();
    let nextId = 0;
    for (let i = 0; i < n; i++) {
      const raw = text[i] ?? "";
      let entry = rawCache.get(raw);
      if (entry === void 0) {
        const sk = letterSkeleton(raw);
        let id = idBySkel.get(sk);
        if (id === void 0) {
          id = nextId++;
          idBySkel.set(sk, id);
        }
        entry = { sk, id };
        rawCache.set(raw, entry);
      }
      skels[i] = entry.sk;
      ids[i] = entry.id;
    }
    hit = { skels, ids, uniqueCount: nextId, idBySkel };
    skelCache.set(index, hit);
    return hit;
  }
  function consonants(phonemes) {
    let out = "";
    for (let i = 0; i < phonemes.length; i++) {
      const ch = phonemes[i];
      if (!MARKS.has(ch)) out += ch;
    }
    return out;
  }
  var cache = /* @__PURE__ */ new WeakMap();
  function parallelPaths(index) {
    let hit = cache.get(index);
    if (hit) return hit;
    const map = /* @__PURE__ */ new Map();
    const ws = wordSkeletons(index);
    if (!ws) {
      cache.set(index, map);
      return map;
    }
    const { ids, uniqueCount } = ws;
    const words = index.words;
    const phonemes = index.phonemes;
    const n = words.length;
    const stride = uniqueCount;
    const useIntKey = stride > 0 && 2 * stride * stride * stride < Number.MAX_SAFE_INTEGER;
    const stride2 = stride * stride;
    const groups = /* @__PURE__ */ new Map();
    const multiKeys = [];
    for (let i = 0; i + PHRASE <= n; i++) {
      const w0 = words[i];
      const w3 = words[i + 3];
      if (w0.surah !== w3.surah) continue;
      if (w0.start === w0.end || words[i + 1].start === words[i + 1].end || words[i + 2].start === words[i + 2].end || w3.start === w3.end) continue;
      const id0 = ids[i], id1 = ids[i + 1], id2 = ids[i + 2], id3 = ids[i + 3];
      const k1 = useIntKey ? 2 * (id0 + stride * id2 + stride2 * id3) : `1\0${id0}\0|\0${id2}\0${id3}`;
      const v1 = groups.get(k1);
      if (v1 === void 0) groups.set(k1, i);
      else if (typeof v1 === "number") {
        const arr = [v1, i];
        groups.set(k1, arr);
        multiKeys.push({ j: 1, starts: arr });
      } else v1.push(i);
      const k2 = useIntKey ? 1 + 2 * (id0 + stride * id1 + stride2 * id3) : `2\0${id0}\0${id1}\0|\0${id3}`;
      const v2 = groups.get(k2);
      if (v2 === void 0) groups.set(k2, i);
      else if (typeof v2 === "number") {
        const arr = [v2, i];
        groups.set(k2, arr);
        multiKeys.push({ j: 2, starts: arr });
      } else v2.push(i);
    }
    const wordPhone = (wi) => phonemes.slice(words[wi].start, words[wi].end);
    const seen = /* @__PURE__ */ new Set();
    multiKeys.sort((x, y) => x.starts[0] * 2 + x.j - (y.starts[0] * 2 + y.j));
    for (let g = 0; g < multiKeys.length; g++) {
      const { j, starts } = multiKeys[g];
      const by = /* @__PURE__ */ new Map();
      for (let si = 0; si < starts.length; si++) {
        const s = starts[si];
        const k = ids[s + j];
        const p = wordPhone(s + j);
        const set = by.get(k);
        if (set) set.add(p);
        else by.set(k, /* @__PURE__ */ new Set([p]));
      }
      if (by.size < 2) continue;
      for (let si = 0; si < starts.length; si++) {
        const s = starts[si];
        const ownPhone = wordPhone(s + j);
        const mine = consonants(ownPhone);
        const written = wordPhone(s) + wordPhone(s + 1) + wordPhone(s + 2) + wordPhone(s + 3);
        const prefix = j === 1 ? wordPhone(s) : wordPhone(s) + wordPhone(s + 1);
        const suffix = j === 1 ? wordPhone(s + 2) + wordPhone(s + 3) : wordPhone(s + 3);
        const ownId = ids[s + j];
        for (const [k, forms] of by) {
          if (k === ownId) continue;
          for (const altWord of forms) {
            if (consonants(altWord) === mine || altWord === ownPhone) continue;
            const id = `${s}\0${j}\0${altWord}`;
            if (seen.has(id)) continue;
            seen.add(id);
            const alt = prefix + altWord + suffix;
            const path = { start: s, word: s + j, written, alt, altWord };
            const list = map.get(path.word);
            if (list) list.push(path);
            else map.set(path.word, [path]);
          }
        }
      }
    }
    cache.set(index, map);
    return map;
  }

  // src/engine/slot-spans.ts
  var cache2 = /* @__PURE__ */ new WeakMap();
  function compat(ayahs, ids, i, j) {
    const a = ayahs[i];
    const b = ayahs[j];
    if (!a || !b || a.n !== b.n || a.n === 0) return null;
    const al = a.lo;
    const bl = b.lo;
    let diff = -1;
    for (let k = 0; k < a.n; k++) {
      if (ids[al + k] !== ids[bl + k]) {
        if (diff >= 0) return null;
        diff = k;
      }
    }
    return diff >= 0 ? [diff] : [];
  }
  function consecutive(ayahs, prev, next) {
    const a = ayahs[prev];
    const b = ayahs[next];
    return !!a && !!b && a.surah === b.surah && b.ayah === a.ayah + 1;
  }
  function spanId(span) {
    return `${span.starts.join(",")}:${span.length}`;
  }
  function longestSpanAt(spans, word) {
    let best = null;
    for (const span of spans) {
      if (!span.starts.some((st) => word >= st && word < st + span.length)) continue;
      if (!best || span.length > best.length) best = span;
    }
    return best;
  }
  function slotSpans(index) {
    const hit = cache2.get(index);
    if (hit) return hit;
    const ws = wordSkeletons(index);
    if (!ws) {
      cache2.set(index, []);
      return [];
    }
    const { ids } = ws;
    const { ayahFirst, ayahLast } = ayahLayout(index);
    const words = index.words;
    const ayahs = new Array(ayahFirst.length);
    const lenCounts = /* @__PURE__ */ new Map();
    for (let i = 0; i < ayahFirst.length; i++) {
      const lo = ayahFirst[i];
      const n = ayahLast[i] - lo + 1;
      const w = words[lo];
      ayahs[i] = { surah: w.surah, ayah: w.ayah, lo, n };
      lenCounts.set(n, (lenCounts.get(n) ?? 0) + 1);
    }
    const groups = /* @__PURE__ */ new Map();
    const addGroup = (key, idx) => {
      const list = groups.get(key);
      if (list) list.push(idx);
      else groups.set(key, [idx]);
    };
    for (let i = 0; i < ayahs.length; i++) {
      const a = ayahs[i];
      if ((lenCounts.get(a.n) ?? 0) < 2) continue;
      if (a.n === 1) {
        addGroup("1", i);
        continue;
      }
      const mid = a.n >> 1;
      let left = `${a.n}L`;
      for (let k = 0; k < mid; k++) left += `,${ids[a.lo + k]}`;
      addGroup(left, i);
      let right = `${a.n}R`;
      for (let k = mid; k < a.n; k++) right += `,${ids[a.lo + k]}`;
      addGroup(right, i);
    }
    const runs = /* @__PURE__ */ new Map();
    const N = ayahs.length;
    let maxN = 1;
    for (let i = 0; i < N; i++) if (ayahs[i].n > maxN) maxN = ayahs[i].n;
    const firstMember = /* @__PURE__ */ new Map();
    for (const idxs of groups.values()) {
      if (idxs.length < 2) continue;
      for (let a = 0; a < idxs.length; a++) {
        for (let b = a + 1; b < idxs.length; b++) {
          const diff = compat(ayahs, ids, idxs[a], idxs[b]);
          if (!diff || diff.length !== 1) continue;
          let i = idxs[a];
          let j = idxs[b];
          while (i > 0 && j > 0 && consecutive(ayahs, i - 1, i) && consecutive(ayahs, j - 1, j) && compat(ayahs, ids, i - 1, j - 1)) {
            i--;
            j--;
          }
          const slots = [];
          let wordsN = 0;
          let ii = i;
          let jj = j;
          let ayahsN = 0;
          while (ii < ayahs.length && jj < ayahs.length) {
            if (ayahsN && (!consecutive(ayahs, ii - 1, ii) || !consecutive(ayahs, jj - 1, jj))) break;
            const d = compat(ayahs, ids, ii, jj);
            if (!d) break;
            for (let k = 0; k < d.length; k++) slots.push(wordsN + d[k]);
            wordsN += ayahs[ii].n;
            ayahsN++;
            ii++;
            jj++;
          }
          if (wordsN < 4 || !slots.length) continue;
          const starts = ayahs[i].lo < ayahs[j].lo ? [ayahs[i].lo, ayahs[j].lo] : [ayahs[j].lo, ayahs[i].lo];
          const span = { starts, length: wordsN, slots };
          const p = idxs[a];
          const d0 = diff[0];
          let first = firstMember.get(p * maxN + d0);
          if (first === void 0) {
            first = p;
            for (let c = 0; c < a; c++) {
              const dc = compat(ayahs, ids, idxs[c], p);
              if (dc && (dc.length === 0 || dc[0] === d0)) {
                first = idxs[c];
                break;
              }
            }
            firstMember.set(p * maxN + d0, first);
          }
          const rank = ((first * maxN + d0) * N + p) * N + idxs[b];
          const id = spanId(span);
          const had = runs.get(id);
          runs.set(id, { span, rank: had && had.rank < rank ? had.rank : rank });
        }
      }
    }
    const out = [...runs.values()].sort((x, y) => x.rank - y.rank).map((r) => r.span);
    cache2.set(index, out);
    return out;
  }
  function wordSubstringCost(word, heard, tail = false) {
    if (!word || !heard) return null;
    const n = word.length;
    const m = heard.length;
    let best = Infinity;
    let phones = 0;
    let end = 0;
    for (let s = 0; s < m; s++) {
      const len = m - s;
      let prev = new Float64Array(len + 1).fill(Infinity);
      prev[0] = 0;
      for (let i = 1; i <= n; i++) {
        const cur = new Float64Array(len + 1).fill(Infinity);
        cur[0] = prev[0] + deletionCost(word, i - 1);
        for (let j = 1; j <= len; j++) {
          const h = heard[s + j - 1];
          const sub = prev[j - 1] + subCost(word[i - 1], h);
          const del = prev[j] + deletionCost(word, i - 1);
          const ins = cur[j - 1] + insertionCost(word, i, h, n);
          cur[j] = Math.min(sub, del, ins);
        }
        prev = cur;
      }
      for (let j = 1; j <= len; j++) {
        if ((!tail || s + j >= m - 2) && prev[j] < best) {
          best = prev[j];
          phones = j;
          end = s + j;
        }
      }
    }
    if (!Number.isFinite(best)) return null;
    return { edits: best / UNIT, phones, end };
  }
  function continuationDecision(heard, candidates, current, margin, maxCost) {
    if (heard.length < 4 || candidates.length < 2) return null;
    const scored = [];
    for (const c of candidates) {
      if (!c.phonemes) return null;
      const fit = wordSubstringCost(c.phonemes, heard, true);
      if (!fit) return null;
      scored.push({ id: c.id, edits: fit.edits, phones: fit.phones, per: fit.edits / c.phonemes.length });
    }
    const cur = scored.find((s) => s.id === current);
    if (!cur) return null;
    const beats = (a, b) => a.edits + margin(Math.max(1, a.phones)) <= b.edits;
    if (cur.per <= maxCost && scored.every((s) => s.id === current || !beats(s, cur))) {
      return { id: current, edits: cur.edits, phones: cur.phones };
    }
    const winners = scored.filter((s) => s.id !== current && s.per <= maxCost && beats(s, cur) && scored.every((o) => o.id === s.id || beats(s, o)));
    if (cur.per > maxCost && winners.length === 1) return { id: winners[0].id, edits: winners[0].edits, phones: winners[0].phones };
    return null;
  }

  // src/engine/hypotheses.ts
  var Hypotheses = class {
    list = [];
    k;
    resolveAfter;
    minLeadShare;
    dropAfter;
    constructor(o = {}) {
      this.k = o.k ?? 3;
      this.resolveAfter = o.resolveAfter ?? 2;
      this.minLeadShare = o.minLeadShare ?? 0.5;
      this.dropAfter = o.dropAfter ?? 2;
    }
    get retained() {
      return this.list;
    }
    reset() {
      this.list = [];
    }
    /**
     * One assessment: `pool` ranked best (lowest score) first, distinct locations. Returns whether the leader resolved
     * the ambiguity given the commit margin `required`.
     */
    update(pool, required) {
      const top = pool.slice(0, this.k);
      const seen = /* @__PURE__ */ new Set();
      for (const c of top) {
        const h = this.list.find((x) => !seen.has(x) && x.firstWord <= c.lastWord && c.firstWord <= x.lastWord);
        if (h) {
          h.extended = c.lastWord > h.lastWord;
          h.firstWord = c.firstWord;
          h.lastWord = c.lastWord;
          h.score = c.score;
          h.missed = 0;
          seen.add(h);
        } else {
          const n = { ...c, led: 0, leads: [], missed: 0, extended: true };
          this.list.push(n);
          seen.add(n);
        }
      }
      for (const h of this.list) if (!seen.has(h)) h.missed++, h.extended = false;
      this.list = this.list.filter((h) => h.missed < this.dropAfter).sort((a, b) => Number(a.missed > 0) - Number(b.missed > 0) || a.score - b.score).slice(0, this.k);
      const [leader, runner] = this.list;
      if (!leader || leader.missed) return { resolved: false };
      const lead = runner && !runner.missed ? runner.score - leader.score : Infinity;
      for (const h of this.list) if (h !== leader) h.led = 0, h.leads = [];
      if (lead > 0) {
        leader.led++;
        leader.leads.push(lead);
      } else leader.led = 0, leader.leads = [];
      const steady = leader.leads.every((v, i) => i === 0 || v >= leader.leads[i - 1]);
      const resolved = !!runner && leader.led >= this.resolveAfter && steady && lead >= this.minLeadShare * required && leader.extended && !runner.extended;
      return { resolved };
    }
  };

  // src/engine/multihead.ts
  function mergeBoundaryIntoBlank(row, boundaryId) {
    const out = Float64Array.from(row);
    if (boundaryId <= 0 || boundaryId >= out.length) return out;
    out[0] = logAdd(out[0], out[boundaryId]);
    out[boundaryId] = -Infinity;
    let lse = -Infinity;
    for (let i = 0; i < out.length; i++) lse = logAdd(lse, out[i]);
    if (Number.isFinite(lse) && lse !== 0) for (let i = 0; i < out.length; i++) out[i] -= lse;
    return out;
  }
  function rowEntropy(row) {
    let h = 0;
    for (let i = 0; i < row.length; i++) {
      const lp = row[i];
      if (lp > -Infinity) h -= Math.exp(lp) * lp;
    }
    return h;
  }
  function splitBoundaries(evidence, boundary) {
    if (!boundary || !evidence.phonemes.some((p) => p.p === boundary)) return { evidence, boundaries: [] };
    const phonemes = [];
    const boundaries = [];
    for (const p of evidence.phonemes) p.p === boundary ? boundaries.push(p.start) : phonemes.push(p);
    return { evidence: { ...evidence, phonemes }, boundaries };
  }
  var THREE_CLASS = ["speechState", "tafkheem", "ghunna", "qalqalah"];
  var HeadFrames = class {
    constructor(boundaryId) {
      this.boundaryId = boundaryId;
    }
    boundaryId;
    inter1 = /* @__PURE__ */ new Map();
    inter1Chains = /* @__PURE__ */ new Map();
    snr = /* @__PURE__ */ new Map();
    conf = /* @__PURE__ */ new Map();
    gem = /* @__PURE__ */ new Map();
    boundary = /* @__PURE__ */ new Map();
    timing = /* @__PURE__ */ new Map();
    three = { speechState: /* @__PURE__ */ new Map(), tafkheem: /* @__PURE__ */ new Map(), ghunna: /* @__PURE__ */ new Map(), qalqalah: /* @__PURE__ */ new Map() };
    vocab = 0;
    /** Which heads the session has carried; sticky, so dropping old rows never turns a feature off. */
    seen = { inter1: false, conf: false, snr: false, timing: false, gem: false, speechState: false, articulatory: false };
    /** Latest aux (20 ms) frame + 1 seen; the right edge delayed duration checks wait on. */
    auxEnd = 0;
    end = 0;
    get hasInter1() {
      return this.seen.inter1;
    }
    get hasConf() {
      return this.seen.conf;
    }
    get hasSnr() {
      return this.seen.snr;
    }
    get hasTiming() {
      return this.seen.timing;
    }
    get hasSpeechState() {
      return this.seen.speechState;
    }
    /** Any of the `tafkheem`, `ghunna`, `qalqalah` heads. */
    get hasArticulatory() {
      return this.seen.articulatory;
    }
    get hasAny() {
      return Object.values(this.seen).some(Boolean);
    }
    append(h) {
      if (this.vocab && h.vocab !== this.vocab) throw new EvidenceError(`Head vocab changed from ${this.vocab} to ${h.vocab} within a session`);
      this.vocab = h.vocab;
      const V = h.vocab;
      if (h.inter1?.length) this.seen.inter1 = true;
      if (h.snr?.length) this.seen.snr = true;
      if (h.aux?.conf?.length) this.seen.conf = true;
      if (h.aux?.timing?.length) this.seen.timing = true;
      if (h.aux?.gem?.length) this.seen.gem = true;
      if (h.aux?.speechState?.length) this.seen.speechState = true;
      if (h.aux?.tafkheem?.length || h.aux?.ghunna?.length || h.aux?.qalqalah?.length) this.seen.articulatory = true;
      if (h.inter1 && h.inter1.length !== h.nFrames * V) throw new EvidenceError(`inter1 holds ${h.inter1.length} values, expected nFrames x vocab = ${h.nFrames * V}`);
      for (let t = 0; t < h.nFrames; t++) {
        const f = h.startFrame + t;
        if (h.inter1) {
          if (this.inter1.has(f)) this.inter1Chains.clear();
          const row = new Float64Array(V);
          for (let i = 0; i < V; i++) row[i] = h.inter1[t * V + i];
          this.inter1.set(f, this.boundaryId === void 0 ? row : mergeBoundaryIntoBlank(row, this.boundaryId));
        }
        if (h.snr && t < h.snr.length) this.snr.set(f, h.snr[t]);
      }
      this.end = Math.max(this.end, h.startFrame + h.nFrames);
      const a = h.aux;
      if (!a) return;
      for (let t = 0; t < a.nFrames; t++) {
        const f = a.startFrame + t;
        if (a.conf && t < a.conf.length) this.conf.set(f, a.conf[t]);
        if (a.gem && t < a.gem.length) this.gem.set(f, a.gem[t]);
        if (a.boundary && t < a.boundary.length) this.boundary.set(f, a.boundary[t]);
        if (a.timing && a.timing.length >= (t + 1) * V) {
          const row = new Float64Array(V);
          for (let i = 0; i < V; i++) row[i] = a.timing[t * V + i];
          this.timing.set(f, row);
        }
        for (const k of THREE_CLASS) {
          const v = a[k];
          if (v && v.length >= (t + 1) * 3) this.three[k].set(f, Float32Array.of(v[3 * t], v[3 * t + 1], v[3 * t + 2]));
        }
      }
      this.auxEnd = Math.max(this.auxEnd, a.startFrame + a.nFrames);
    }
    /** Forget 40 ms rows before `frame` (and their 20 ms rows). */
    dropBefore(frame) {
      for (const m of [this.inter1, this.snr]) for (const f of m.keys()) if (f < frame) m.delete(f);
      for (const [k, c] of this.inter1Chains) if (c.from < frame) this.inter1Chains.delete(k);
      for (const m of [this.conf, this.gem, this.boundary, this.timing, ...Object.values(this.three)]) for (const f of m.keys()) if (f < 2 * frame) m.delete(f);
    }
    /** Early-layer row with `|` merged into blank; null when absent. */
    inter1Row(frame) {
      return this.inter1.get(frame) ?? null;
    }
    /** CTC NLL on the early-layer head over `[from, to)`; null when any row is missing. */
    inter1Nll(labels, from, to) {
      const key = `${from} ${to} ${Array.prototype.join.call(labels, ",")}`;
      const known = this.inter1Chains.get(key);
      if (known) return known.nll;
      for (let f = from; f < to; f++) if (!this.inter1.has(f)) return null;
      const nll = ctcNll((f) => this.inter1.get(f), labels, from, to);
      if (this.inter1Chains.size >= 4096) this.inter1Chains.clear();
      this.inter1Chains.set(key, { from, nll });
      return nll;
    }
    timingRow(auxFrame) {
      return this.timing.get(auxFrame) ?? null;
    }
    gemAt(auxFrame) {
      return this.gem.get(auxFrame) ?? null;
    }
    /** P(word boundary / unit onset) at a 20 ms frame. */
    boundaryAt(auxFrame) {
      return this.boundary.get(auxFrame) ?? null;
    }
    /** `[pSilence, pSpeech, pNonSpeech]` at a 20 ms frame. */
    speechStateAt(auxFrame) {
      return this.three.speechState.get(auxFrame) ?? null;
    }
    /** `ref-v3` `aux_schema` class probabilities at a 20 ms frame: tafkheem `[moraqaq, low_mofakham, mofakham]`. */
    tafkheemAt(auxFrame) {
      return this.three.tafkheem.get(auxFrame) ?? null;
    }
    /** `[none, nasal, held]`. */
    ghunnaAt(auxFrame) {
      return this.three.ghunna.get(auxFrame) ?? null;
    }
    /** `[none, sughra, kubra]`. */
    qalqalahAt(auxFrame) {
      return this.three.qalqalah.get(auxFrame) ?? null;
    }
    /**
     * Longest run of contiguous 20 ms frames with `P(silence) >= silenceThreshold` inside the 40 ms frames
     * `[from, to)`, in ms. A frame without a row breaks the run. Null without the `speech_state` head.
     */
    maxSilenceSpanMs(from, to, silenceThreshold = 0.6) {
      if (!this.seen.speechState) return null;
      let best = 0, run = 0;
      for (let f = 2 * from; f < 2 * to; f++) {
        const r = this.three.speechState.get(f);
        run = r && r[0] >= silenceThreshold ? run + 1 : 0;
        best = Math.max(best, run);
      }
      return best * 20;
    }
    /** `conf`, SNR and `speech_state` over the 40 ms frames `[from, to)`; fields stay undefined where the head is absent. */
    stats(from, to) {
      const out = {};
      let n = 0, sum = 0, min = Infinity;
      for (let f = 2 * from; f < 2 * to; f++) {
        const c = this.conf.get(f);
        if (c === void 0) continue;
        n++;
        sum += c;
        min = Math.min(min, c);
      }
      if (n) {
        out.confMean = sum / n;
        out.confMin = min;
      }
      let m = 0, s = 0;
      for (let f = from; f < to; f++) {
        const v = this.snr.get(f);
        if (v === void 0) continue;
        m++;
        s += v;
      }
      if (m) out.snr = s / m;
      let k = 0;
      const ss = [0, 0, 0];
      for (let f = 2 * from; f < 2 * to; f++) {
        const r = this.three.speechState.get(f);
        if (!r) continue;
        k++;
        for (let i = 0; i < 3; i++) ss[i] += r[i];
      }
      if (k) [out.silenceMean, out.speechMean, out.nonSpeechMean] = ss.map((v) => v / k);
      return out;
    }
  };
  var AUX_WIDTH = { timing: "vocab", gem: 1, boundary: 1, conf: 1, speechState: 3, tafkheem: 3, ghunna: 3, qalqalah: 3 };
  var HeadsBuffer = class {
    startFrame = -1;
    vocab = 0;
    inter1 = null;
    snr = null;
    aux = {};
    frames = 0;
    get length() {
      return this.frames;
    }
    add(h) {
      if (this.startFrame < 0) this.startFrame = h.startFrame;
      this.vocab = h.vocab;
      if (h.inter1) (this.inter1 ??= []).push(...Array.from(h.inter1));
      if (h.snr) (this.snr ??= []).push(...Array.from(h.snr));
      if (h.aux) for (const k of Object.keys(AUX_WIDTH)) {
        const v = h.aux[k];
        if (v) (this.aux[k] ??= []).push(...Array.from(v));
      }
      this.frames += h.nFrames;
    }
    /** The first `n` 40 ms frames (fewer if not held), removed from the buffer; null when nothing is held. */
    take(n) {
      if (this.startFrame < 0 || !this.frames) return null;
      n = Math.max(0, Math.min(n, this.frames));
      const V = this.vocab;
      const out = { startFrame: this.startFrame, nFrames: n, vocab: V };
      if (this.inter1) out.inter1 = this.inter1.splice(0, n * V);
      if (this.snr) out.snr = this.snr.splice(0, n);
      const keys = Object.keys(this.aux).filter((k) => this.aux[k]);
      if (keys.length) {
        out.aux = { startFrame: 2 * this.startFrame, nFrames: 2 * n };
        for (const k of keys) {
          const w = AUX_WIDTH[k] === "vocab" ? V : AUX_WIDTH[k];
          const rows = this.aux[k].splice(0, 2 * n * w);
          out.aux[k] = rows;
          out.aux.nFrames = Math.min(out.aux.nFrames, rows.length / w);
        }
      }
      this.startFrame += n;
      this.frames -= n;
      return out;
    }
  };

  // src/engine/tracker.ts
  var MAX_BASMALA_PER = 0.25;
  var MAX_PRIOR_BONUS = UNIT / 2;
  var NATS_PER_EDIT = 3;
  var MIN_LISTED = 0.5;
  var MAX_HISTORY = 96;
  var WEAK_COST = 0.3;
  var LOOKBACK = 6;
  var WINDOW = 48;
  var LOST_AFTER = 24;
  var NEAR_AYAHS = 2;
  var LEAD_AYAHS = NEAR_AYAHS;
  var WEAK_LAG = 8;
  var CONFIRM = 3;
  var CONFIRM_COST = 0.34;
  var DECLARED_MIN = 5;
  var FIT_REACH = 2 * WINDOW;
  var DISTINCT = UNIT / 2;
  var HELD2 = -2;
  var openingsByText = /* @__PURE__ */ new WeakMap();
  function ayahOpenings(index) {
    let sorted = openingsByText.get(index);
    if (sorted) return sorted;
    const openings = [];
    let last = null;
    for (const w of index.words) {
      if (w.end <= w.start || last && last.surah === w.surah && last.ayah === w.ayah) continue;
      last = w;
      openings.push({ offset: w.start, text: index.phonemes.slice(w.start, w.start + FIT_REACH) });
    }
    openings.sort((a, b) => a.text < b.text ? -1 : a.text > b.text ? 1 : a.offset - b.offset);
    openingsByText.set(index, sorted = Int32Array.from(openings, (o) => o.offset));
    return sorted;
  }
  var ADVANCE_MATCHES = 2;
  var CONFIRM_CONSONANTS = ADVANCE_MATCHES;
  var RIVAL_MATCHES = 2 * CONFIRM_CONSONANTS;
  var BREATH_CONFIDENCE = 0.6;
  var FATIHA_BONUS = 2 * UNIT;
  var PHRASE_MAX_COST = 0.3;
  var PHRASE_LOCAL_COST = 0.25;
  var HEARD = 64;
  var PHRASE_PREFIX = 12;
  var RESTART_PREFIX = 6;
  var MIN_REPEAT = 8;
  var MAX_REPEAT = 40;
  var REPEAT_MAX_COST = 0.15;
  var ayahCompare = (a, b) => a.surah - b.surah || a.ayah - b.ayah;
  var refOrder = (a, b) => ayahCompare(a, b) || a.word - b.word;
  var MISFIT_MAX_COST = 0.35;
  var COMMIT_MIN_SEPARATION = 1;
  var COMMIT_SEPARATION_SCALE = 30;
  function commitMargin(n, minSeparation = COMMIT_MIN_SEPARATION, separationScale = COMMIT_SEPARATION_SCALE) {
    return Math.max(minSeparation, separationScale / Math.max(1, n));
  }
  function anchorFitCost(reference, heard) {
    if (!reference || !heard) return null;
    const fit = alignSubstring(reference, 0, reference.length, heard, (offset) => offset === 0, { strictStart: true });
    return fit ? fit.cost : null;
  }
  function issueDropFit(written, edited, heard, maxCost = MISFIT_MAX_COST, minSeparation = COMMIT_MIN_SEPARATION, separationScale = COMMIT_SEPARATION_SCALE) {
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
  function insertionDropFit(reference, heard, kept, maxCost = MISFIT_MAX_COST, minSeparation = COMMIT_MIN_SEPARATION, separationScale = COMMIT_SEPARATION_SCALE) {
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
  function relocationSupport(anchorWords, heard, minSeparation = COMMIT_MIN_SEPARATION, separationScale = COMMIT_SEPARATION_SCALE) {
    const words = heard.filter((h) => h.heard.length > 0 && h.destination.length > 0);
    if (!words.length || !anchorWords.length) return null;
    let best = null;
    for (let ins = 0; ins < words.length; ins++) {
      let ai = 0;
      let total = 0;
      let count = 0;
      let placed = true;
      for (let i = 0; i < words.length; i++) {
        const h = words[i];
        const dest = anchorFitCost(h.destination, h.heard);
        let hyp = null;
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
        const gain = (hyp - dest) / UNIT;
        const margin = commitMargin(h.heard.length, minSeparation, separationScale);
        if (gain >= margin || dest === 0 && gain >= minSeparation) count++;
        total += hyp;
      }
      if (placed && (!best || total < best.total)) best = { count, total };
    }
    return best;
  }
  function trackerInput(evidence) {
    return { ...evidence, posteriors: void 0 };
  }
  var TRACKER_ACQUIRE_MS = 1e3;
  function createTracker(index, options = {}) {
    const maxGramOccurrences = options.maxGramOccurrences ?? 5e3;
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
    const wordAt = (r) => index.words.findIndex((w) => w.surah === r.surah && w.ayah === r.ayah && w.word === r.word);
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
    const bounds = passageWindow && passage && passage.from >= 0 && passage.to >= passage.from ? { from: passage.from, to: passage.to, phonemes: { from: index.words[passage.from].start, to: index.words[passage.to].end } } : null;
    const boundedAt = (offset) => !!bounds && offset >= bounds.phonemes.from && offset <= bounds.phonemes.to;
    const isWordStart = wordStartFn(index);
    const { basmala, ayah1Start: fatihaAyah1, ayah2Start: fatihaAyah2, rabbiWord: fatihaRabbi } = fatihaMeta(index);
    let getGrams = null;
    let observed = "";
    let observedConf = [];
    const observedFrames = [];
    const tokenIds = new Map([...index.tokens].map((t, i) => [t, i + 1]));
    const boundaryToken = index.boundary;
    const boundaryId = boundaryToken ? tokenIds.get(boundaryToken) : void 0;
    const boundaryCost = options.boundaryCost ?? UNIT / 4;
    let boundaryFrames = [];
    const hyps = options.hypotheses === false || !options.hypotheses && !boundaryToken ? null : new Hypotheses(typeof options.hypotheses === "object" ? options.hypotheses : {});
    let posteriors = null;
    let decodedOnly = false;
    let withPosteriors = false;
    let frameMs = null;
    let lastFrame = 0;
    let last = null;
    let local = null;
    let lockedOn = null;
    let lockEvent = null;
    let emittedSinceLock = false;
    let weak = false;
    let pending = null;
    let reacquiring = false;
    let holding = null;
    let everLocked = false;
    let twin = null;
    let excursion = null;
    let arm = false;
    const twinSettled = /* @__PURE__ */ new Set();
    const allSpans = slotSpans(index);
    let heardEnd = -1;
    let breath = false;
    const isPause = (end, start) => frameMs !== null && frameMs > 0 && start - end - 1 >= minGapFrames(frameMs);
    let runWord = -1;
    let weakEntry = false;
    let wordHeard = { word: -1, heard: "" };
    let raw = "";
    let rawConf = [];
    let onsetCut = 0;
    let frozen = null;
    let steady = null;
    const expectedHistory = [];
    const stepCosts = [];
    const phraseList = options.phrases ? [
      ...options.phrases.phrases.map((phrase) => ({ ...phrase, p: normalizePhonemesForReference(phrase.p, index) })),
      // A declared al-Fatiha from 1:1 starts with the basmala as its own first ayah, not a phrase to skip.
      ...passage && passage.from === 0 ? [] : [{ name: "basmala", text: "", p: basmala }]
    ] : [];
    let heard = "";
    let heardCost = [];
    let heardState = [];
    let phraseCut = 0;
    let surahStart = false;
    let basmalaHeard = false;
    let fatihaNext = false;
    let afterBasmala = null;
    let takbirHeard = false;
    let afterPhrase = false;
    let pushes = 0;
    const validate = (e) => {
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
        const id = tokenIds.get(ph.p);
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
    const exactScan = (query) => {
      const found = [];
      for (let at = index.phonemes.indexOf(query); at !== -1 && found.length < maxCandidates; at = index.phonemes.indexOf(query, at + 1)) {
        const path = [...query].map((p, k) => ({ op: "match", ref: p, refAt: k, obsAt: k }));
        found.push({ offset: at, length: query.length, cost: 0, per: 0, votes: 0, path });
      }
      return found;
    };
    const fuzzyMatches = (query, queryConf) => {
      if (query.length < index.gramSize) return exactScan(query);
      const lookup = getGrams ??= gramLookup(index);
      const votes = /* @__PURE__ */ new Map();
      for (let q = 0; q + index.gramSize <= query.length; q++) {
        const hits = lookup(query.slice(q, q + index.gramSize));
        if (!hits || hits.length > maxGramOccurrences) continue;
        for (let h = 0; h < hits.length; h++) {
          const diagonal = Math.max(0, hits[h] - q);
          votes.set(diagonal, (votes.get(diagonal) ?? 0) + 1);
        }
      }
      if (votes.size === 0) return exactScan(query);
      const slack = Math.max(4, Math.ceil(query.length * 0.25));
      const diagonals = [...votes.keys()].sort((a, b) => a - b);
      const prefix = [0];
      for (const d of diagonals) prefix.push(prefix.at(-1) + votes.get(d));
      const firstAtLeast = (x) => {
        let a = 0;
        let b = diagonals.length;
        while (a < b) {
          const mid = a + b >> 1;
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
      const bins = [];
      for (const c of windowed) {
        if (bins.length >= maxCandidates) break;
        const centre = diagonals[c.k];
        if (bins.some((b) => Math.abs(b.centre - centre) <= slack)) continue;
        bins.push({ lo: c.lo, hi: c.hi, votes: c.votes, centre });
      }
      const byStart = /* @__PURE__ */ new Map();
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
    const locate = () => {
      const plain = fuzzyMatches(observed, observedConf);
      const prefix = alignSubstring(observed, 0, observed.length, basmala, (o) => o === 0, { strictStart: true });
      if (!prefix || prefix.per > MAX_BASMALA_PER || observed.length - prefix.end < index.gramSize) return plain;
      const k = prefix.end;
      const after = fuzzyMatches(observed.slice(k), observedConf.slice(k)).filter((m) => m.offset !== fatihaAyah2).map((m) => ({
        ...m,
        cost: m.cost + prefix.cost,
        basmala: true,
        prefixEnd: k,
        prefixCost: prefix.cost,
        path: m.path.map((o) => o.op === "del" ? o : { ...o, obsAt: o.obsAt + k })
      }));
      const byStart = /* @__PURE__ */ new Map();
      for (const m of [...plain, ...after]) if (!byStart.has(m.offset) || byStart.get(m.offset).cost > m.cost) byStart.set(m.offset, m);
      return [...byStart.values()].sort((a, b) => a.cost - b.cost || a.offset - b.offset);
    };
    const toIds = (tokens) => collapseHeld(tokens).map((t) => tokenIds.get(t));
    const posteriorCost = (frames, m, self) => {
      const from = observedFrames[0].start;
      const to = observedFrames.at(-1).end + 1;
      const labels = [];
      const prefixEnd = m.basmala ? m.prefixEnd : 0;
      for (let j = 0; j < prefixEnd; j++) labels.push(observed[j]);
      let edits = (m.basmala ? m.prefixCost : 0) + (isWordStart(m.offset) ? 0 : MID_WORD_START);
      const token = (o) => !o ? void 0 : o.op === "ins" ? o.obs : o.ref;
      m.path.forEach((o, i) => {
        if (o.op === "ins") {
          const lengthens = isHeld(o.obs) && (labels.at(-1) === o.obs || token(m.path[i + 1]) === o.obs);
          if (!lengthens) edits += UNIT * observedConf[o.obsAt];
          labels.push(o.obs);
        } else labels.push(o.ref);
      });
      const nll = frames.nll(toIds(labels), from, to);
      if (!Number.isFinite(nll) || !Number.isFinite(self)) return m.cost;
      return Math.max(0, edits + (nll - self) * UNIT / NATS_PER_EDIT);
    };
    const ref = (i) => {
      const w = index.words[i];
      return { surah: w.surah, ayah: w.ayah, word: w.word };
    };
    const normCost = (m) => m.cost / UNIT / observed.length;
    const fitCost = (m) => Math.min(m.cost, m.decodedCost ?? m.cost) / UNIT / observed.length;
    const firstWord = (m) => index.wordAt(m.offset);
    const lastWord = (m) => index.wordAt(m.offset + Math.max(0, m.length - 1));
    const toCandidate = (m, confidence) => {
      const end = ref(lockWord(m, observedAt));
      return { word: end, span: { start: ref(firstWord(m)), end }, confidence, cost: normCost(m), per: m.per, ...m.basmala ? { prefix: "basmala" } : {} };
    };
    const priorBonus = (m) => {
      const first = index.words[firstWord(m)];
      const opening2 = first.word === 1 && (first.ayah === 1 || first.surah === 1 && first.ayah === 2);
      const nextSurah = afterBasmala && opening2 && first.ayah === 1 && first.surah === afterBasmala.from.surah + 1 ? MAX_PRIOR_BONUS : 0;
      const openingBonus = (surahStart && opening2 ? MAX_PRIOR_BONUS : 0) + nextSurah;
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
        if (inside) bonus = Math.max(bonus, MAX_PRIOR_BONUS * Math.min(1, Math.max(0, priorRange.weight)));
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
    const boundaryObs = () => {
      const out = /* @__PURE__ */ new Set();
      let j = 0;
      for (let k = 1; k < observedFrames.length; k++) {
        const a = observedFrames[k - 1].end, b = observedFrames[k].start;
        while (j < boundaryFrames.length && boundaryFrames[j] <= a) j++;
        if (j < boundaryFrames.length && boundaryFrames[j] <= b) out.add(k);
      }
      return out;
    };
    const boundaryPenalty = (m, heard2) => {
      let n = 0;
      for (const op of m.path) if ((op.op === "match" || op.op === "sub") && heard2.has(op.obsAt) && !isWordStart(m.offset + op.refAt)) n++;
      return n * boundaryCost;
    };
    const hasAcquisitionFlanks = (m, boundaries) => {
      if (!isWordStart(m.offset)) return false;
      let left = 0, right = 0, rightBoundary = false;
      for (const op of m.path) {
        if (op.op !== "match") break;
        left++;
      }
      if (left < index.gramSize) return false;
      for (let i = left + 1; i < m.path.length; i++) {
        const op = m.path[i];
        if (op.op !== "match") {
          right = 0;
          rightBoundary = false;
          continue;
        }
        right++;
        rightBoundary ||= isWordStart(m.offset + op.refAt) && boundaries.has(op.obsAt);
        if (rightBoundary && right >= index.gramSize && left + right >= minPhonemes) return true;
      }
      return false;
    };
    const sameLocation = (a, b) => a.offset <= b.offset + b.length && b.offset <= a.offset + a.length;
    const ayahOrigin = (offset) => {
      let i = index.wordAt(Math.max(0, Math.min(offset, index.phonemes.length - 1)));
      const w = index.words[i];
      while (i > 0) {
        const prev = index.words[i - 1];
        if (prev.surah !== w.surah || prev.ayah !== w.ayah) break;
        i--;
      }
      return index.words[i].start;
    };
    const previousAyahOrigin = (origin) => {
      const i = index.wordAt(origin);
      if (i <= 0) return -1;
      return ayahOrigin(index.words[i - 1].start);
    };
    const onsetSpeech = () => {
      const cut = leadingPhrases(raw.slice(onsetCut), phraseList);
      return { text: raw.slice(onsetCut + cut), conf: rawConf.slice(onsetCut + cut) };
    };
    const phraseLeads = /* @__PURE__ */ new Map();
    const leadEnd = (phrase, rest, hi) => {
      const key = `${phrase}\0${rest.slice(0, hi)}`;
      const known = phraseLeads.get(key);
      if (known !== void 0) return known;
      const n = phrase.length;
      const a = alignSubstring(rest, 0, hi, phrase, () => true);
      const end = !a || a.start !== 0 || a.cost / UNIT / n > PHRASE_MAX_COST || a.path.filter((o) => o.op === "match" && o.obsAt >= n - 2).length < 2 ? 0 : a.end;
      if (phraseLeads.size >= 4096) phraseLeads.clear();
      phraseLeads.set(key, end);
      return end;
    };
    const leadingPhrases = (text, list) => {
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
    const contiguousRunCost = (m, speech, conf) => {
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
        ...conf.length === speech.length ? { conf } : {}
      });
      return a ? a.cost : Infinity;
    };
    const assess = () => {
      const frames = posteriors;
      const self = frames ? frames.nll(toIds([...observed]), observedFrames[0].start, observedFrames.at(-1).end + 1) : 0;
      const matches = frames ? locate().map((m) => ({ ...m, cost: posteriorCost(frames, m, self), decodedCost: m.cost })) : locate();
      const heardBoundaries = boundaryFrames.length ? boundaryObs() : null;
      const scored = matches.map((m) => ({ m, score: m.cost - priorBonus(m) + (heardBoundaries ? boundaryPenalty(m, heardBoundaries) : 0) })).sort((a, b) => a.score - b.score || a.m.offset - b.m.offset);
      const distinct = [];
      for (const c of scored) if (!distinct.some((k) => sameLocation(k.m, c.m))) distinct.push(c);
      let fitting = distinct.filter((c) => c.m.per <= maxPer && fitCost(c.m) <= maxCost);
      const n = observed.length;
      const required = UNIT * Math.max(minSeparation, separationScale / n);
      if (passage) {
        const inPassage = (c) => lastWord(c.m) >= passage.from && firstWord(c.m) <= passage.to;
        const best = fitting.find(inPassage);
        if (best) fitting = fitting.filter((c) => inPassage(c) || Math.abs(c.score - best.score) >= required);
      }
      const decide = (pool, resolved = false) => {
        const lead = (c) => Math.min(...pool.filter((o) => o !== c).map((o) => o.score - c.score), Infinity);
        const top = pool[0];
        const separated = top !== void 0 && (resolved || lead(top) >= required);
        const terms = (c) => {
          const perFit = Math.max(0, 1 - c.m.per / maxPer);
          const flankSupport = !everLocked && heardBoundaries && hasAcquisitionFlanks(c.m, heardBoundaries);
          return {
            // The weighted cost cap still applies. Exact flanks keep one error from shrinking confidence twice.
            fit: perFit * (flankSupport ? 1 : Math.max(0, 1 - fitCost(c.m) / maxCost)),
            separation: Math.min(1, Math.max(0, 0.5 + lead(c) / (2 * required)))
          };
        };
        const confidence = (c) => {
          const t = terms(c);
          return t.fit * t.separation;
        };
        const enough = n >= minPhonemes && top !== void 0 && lastWord(top.m) - firstWord(top.m) + 1 >= minWords && confidence(top) >= minLockConfidence;
        const state2 = !top ? "lost" : !separated ? "ambiguous" : !enough ? "acquiring" : "locked";
        const shown = !top ? [] : separated ? [top] : pool.filter((c) => c.score - top.score < required);
        const candidates = shown.map((c) => toCandidate(c.m, confidence(c)));
        const event = {
          type: "position",
          v: EVENT_SCHEMA_VERSION,
          timeMs: lastFrame * (frameMs ?? 0),
          referenceVersion: index.version,
          expected: state2 === "locked" ? candidates[0].word : null,
          observed: candidates,
          state: state2
        };
        const trace = (from) => ({
          shortlist: scored.map(({ m }) => ({
            span: toCandidate(m, 0).span,
            offset: m.offset,
            length: m.length,
            votes: m.votes,
            cost: normCost(m),
            per: m.per
          })),
          transition: { from, to: state2 },
          path: scored[0]?.m.path ?? null,
          decision: top ? { ...terms(top), leadEdits: lead(top) / UNIT, requiredEdits: required / UNIT } : null
        });
        return { event, lock: state2 === "locked" ? top.m : null, trace, top: top && n >= minPhonemes && confidence(top) > 0 ? top.m : null, state: state2 };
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
      return { event: decision.event, lock: decision.lock, trace: decision.trace, top: decision.top };
    };
    const marked = (event) => arm ? { ...event, spanHold: true } : event;
    const wordOf = (r) => {
      let [lo, hi] = [0, index.words.length - 1];
      while (lo < hi) {
        const mid = lo + hi >> 1;
        if (refOrder(index.words[mid], r) < 0) lo = mid + 1;
        else hi = mid;
      }
      return lo;
    };
    const settled = (event) => {
      if (!event.withdrawn) return event;
      const { withdrawn: _, ...rest } = event;
      return rest;
    };
    const emit = (event, trace) => {
      const from = last?.state ?? null;
      const out = marked(event);
      if (openingContest) pageLit(openingContest, out);
      last = out;
      return options.trace ? { ...out, trace: trace(from) } : out;
    };
    const bare = (event) => {
      const { spanHold: _, timeMs: __, trace: ___, withdrawn: ____, ...rest } = event;
      return JSON.stringify(rest);
    };
    const unchanged = (event) => !!last && bare(last) === bare(event);
    const evaluate = (final) => {
      if (!observed) return [];
      const a = assessOutsidePhrases();
      if (a.lock && !everLocked && longestSpanAt(allSpans, lastWord(a.lock)) !== null) arm = true;
      if (unchanged(a.event) && !final) return [];
      if (a.lock && !final) lockedOn = a.lock;
      const out = emit(a.event, a.trace);
      if (noLostBeforeLock && !everLocked && out.state === "lost" && !final) {
        return [{ ...out, state: "acquiring", ...out.trace && { trace: { ...out.trace, transition: { ...out.trace.transition, to: "acquiring" } } } }];
      }
      return [out];
    };
    const quietTrace = (from, to, shortlist = []) => ({
      shortlist,
      transition: { from, to },
      path: null,
      decision: null
    });
    const observe = (ph) => {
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
    const keepLast = (n) => {
      const drop = observed.length - n;
      if (drop <= 0) return;
      observed = observed.slice(drop);
      observedConf = observedConf.slice(drop);
      observedFrames.splice(0, drop);
    };
    const hear = (p, state2, cost) => {
      if (!phraseList.length) return null;
      heard += p;
      heardCost.push(cost);
      heardState.push(state2);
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
        const heardEnd2 = a.path.filter((o) => o.op === "match" && o.obsAt >= n - 2).length;
        if (heardEnd2 < 2) continue;
        return { name: phrase.name, length: heard.length - a.start };
      }
      return null;
    };
    const phraseInProgress = () => {
      for (const phrase of phraseList) {
        const n = phrase.p.length;
        for (let k = Math.min(n - 2, heard.length); k >= PHRASE_PREFIX; k--) {
          const a = alignSubstring(phrase.p, 0, n - 2, heard.slice(-k), (o) => o === 0, { strictStart: true });
          if (a && a.cost / UNIT / k <= PHRASE_MAX_COST / 2) return true;
        }
      }
      return false;
    };
    const repeatInProgress = () => {
      for (let k = Math.min(MAX_REPEAT, observed.length >> 1); k >= RESTART_PREFIX; k--) {
        const a = alignSubstring(observed, 0, observed.length - k, observed.slice(-k), (o) => o === 0, { strictStart: true });
        if (a && a.cost / UNIT / k <= REPEAT_MAX_COST) return true;
      }
      return false;
    };
    const assessOutsidePhrases = () => {
      const a = assess();
      const phraseJustEnded = phraseCut > 0 && observed.length - phraseCut < minPhonemes;
      if (!a.lock || !phraseList.length || !phraseJustEnded && !phraseInProgress() && !repeatInProgress()) return a;
      const event = { ...a.event, state: "acquiring", expected: null };
      return { ...a, event, lock: null, top: null, trace: (from) => ({ ...a.trace(from), transition: { from, to: "acquiring" } }) };
    };
    const collapseRepeat = () => {
      for (let n = Math.min(MAX_REPEAT, observed.length >> 1); n >= MIN_REPEAT; n--) {
        const tail = observed.slice(-n);
        const before = observed.slice(-2 * n, -n);
        const a = alignSubstring(before, 0, n, tail, (o) => o === 0, { strictStart: true });
        if (a && a.end >= n - 1 && a.cost / UNIT / n <= REPEAT_MAX_COST) {
          const at = observed.length - 2 * n;
          const collapsed = observed.slice(0, at) + tail;
          const conf = [...observedConf.slice(0, at), ...observedConf.slice(-n)];
          const cost = (text, confidence) => Math.min(...fuzzyMatches(text, confidence).map((m) => m.cost));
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
    const dropLast = (n) => {
      const keep = Math.max(0, observed.length - n);
      observed = observed.slice(0, keep);
      observedConf = observedConf.slice(0, keep);
      observedFrames.length = keep;
    };
    const lockEntry = (m, heardAt) => {
      const w = index.words[lastWord(m)];
      const inWord = m.path.filter((o) => o.op !== "ins" && m.offset + o.refAt >= w.start && m.offset + o.refAt < w.end);
      const first = inWord[0];
      let risky = !first || first.op !== "match";
      if (first?.op === "match") {
        const [at, before] = [heardAt(first.obsAt), heardAt(first.obsAt - 1)];
        risky = !!at && !!before && isPause(before.end, at.start) && at.conf < BREATH_CONFIDENCE;
      }
      const once = (refAt, r) => m.offset + refAt === w.start || index.phonemes[m.offset + refAt - 1] !== r;
      const consonants2 = inWord.filter((o) => o.op === "match" && CONSONANTS.has(o.ref) && once(o.refAt, o.ref)).length;
      let weak2 = !first;
      if (first) {
        let heard2 = 0;
        for (let k = m.path.indexOf(first); k >= 0 && heard2 < CONFIRM; k--) {
          const o = m.path[k];
          if (o.op !== "del") heard2++;
          if (o.op !== "match") weak2 = true;
        }
      }
      return { matches: inWord.filter((o) => o.op === "match").length, consonants: consonants2, weak: weak2 || risky };
    };
    const observedAt = (j) => observedFrames[j] ? { ...observedFrames[j], conf: observedConf[j] } : void 0;
    const fitsElsewhere = (wi, heard2, misheard) => {
      if (!heard2) return false;
      const fit = (start) => {
        const f = growingFit(index.phonemes, start, Math.min(index.phonemes.length, start + 2 * heard2.length + 2));
        for (const p of heard2) f.push(p);
        return f.cost();
      };
      const own = fit(index.words[wi].start);
      if (own === null || misheard && own === 0) return false;
      const end = ayahEndOf(wi);
      let last2 = end < index.words.length && index.words[end].surah === index.words[wi].surah ? spoken(end) : -1;
      if (last2 < 0) last2 = end - 1;
      if (boundedAt(index.words[wi].start)) last2 = Math.min(last2, bounds.to);
      for (let k = wi + 1; k <= last2; k++) {
        if (index.words[k].end <= index.words[k].start) continue;
        const cost = fit(index.words[k].start);
        if (cost !== null && cost <= own) return true;
      }
      return false;
    };
    const heardIn = (m, wi) => {
      const w = index.words[wi];
      let heard2 = "";
      for (const op of m.path) {
        if (op.op === "del" || (op.op !== "ins" ? m.offset + op.refAt < w.start : !heard2)) continue;
        heard2 += op.op === "match" ? op.ref : op.obs;
      }
      return heard2;
    };
    const lockWord = (m, heardAt) => {
      const last2 = lastWord(m);
      const before = spokenStep(last2, -1);
      if ((consonantConfirm || rivalHold) && before >= firstWord(m) && !opensAyah(last2) && m.offset + m.length < index.words[last2].end) {
        const { matches, consonants: consonants2, weak: weak2 } = lockEntry(m, heardAt);
        const length = index.words[last2].end - index.words[last2].start;
        const heard2 = heardIn(m, last2);
        if (consonantConfirm && weak2 && consonants2 < Math.min(CONFIRM_CONSONANTS, consonantsOf2(last2)) && fitsElsewhere(last2, heard2, false)) return before;
        if (rivalHold && matches < Math.min(RIVAL_MATCHES, length) && fitsElsewhere(last2, heard2, true)) return before;
      }
      return last2;
    };
    const startLocal = (m, heardAt = observedAt) => {
      openingContest = null;
      rejudge = null;
      const entry = (consonantConfirm || rivalHold) && m.length > 0 ? lockEntry(m, heardAt) : { matches: 0, consonants: 0, weak: false };
      runWord = m.length > 0 ? lastWord(m) : index.wordAt(Math.max(0, m.offset - 1));
      weakEntry = consonantConfirm && entry.weak;
      wordHeard = { word: runWord, heard: (consonantConfirm || rivalHold) && m.length > 0 ? heardIn(m, runWord) : "" };
      local = createLocalSearch(
        index,
        { offset: m.offset + m.length, origin: m.offset, edits: Math.round(m.per * m.length), wordMatches: entry.matches, consonantMatches: entry.consonants },
        {
          countMatches: consonantConfirm || rivalHold,
          countConsonants: consonantConfirm || rivalHold,
          restartNoEntry,
          ...bounds && { passage: bounds.phonemes }
        }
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
      keepLast(0);
    };
    const expectedFor = (word) => frozen ?? word;
    const expectedWhileLost = () => frozen ?? steady;
    const near = (m, offset) => {
      if (boundedAt(offset) && lastWord(m) > bounds.to) return false;
      const a = index.words[lastWord(m)];
      const b = index.words[index.wordAt(Math.max(0, offset - 1))];
      return a.surah === b.surah && Math.abs(a.ayah - b.ayah) <= NEAR_AYAHS;
    };
    const nearWord = (a, b) => a.surah === b.surah && Math.abs(a.ayah - b.ayah) <= NEAR_AYAHS;
    const spokenStep = (wi, dir) => {
      if (wi < 0) return -1;
      for (let k = wi + dir; k >= 0 && k < index.words.length; k += dir) {
        if (index.words[k].end > index.words[k].start) return k;
      }
      return -1;
    };
    const destinationWords = (m) => {
      const groups = [];
      let cur = null;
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
        heard: g.heard
      }));
    };
    const anchorWordsFrom = (wi, n) => {
      const out = [];
      for (let k = wi; k < index.words.length && out.length < n; k++) {
        const w = index.words[k];
        if (w.end > w.start) out.push(index.phonemes.slice(w.start, w.end));
      }
      return out;
    };
    const relocationCommits = (m, anchorWi) => {
      const heard2 = destinationWords(m);
      if (heard2.length < minWords) return false;
      const seeds = [anchorWi, spokenStep(anchorWi, -1), spokenStep(anchorWi, 1), spokenStep(spokenStep(anchorWi, 1), 1)].filter((i) => i >= 0);
      let best = null;
      for (const seed of seeds) {
        const fit = relocationSupport(anchorWordsFrom(seed, heard2.length + 1), heard2, minSeparation, separationScale);
        if (fit && (!best || fit.total < best.total)) best = fit;
      }
      return !!best && best.count >= minWords;
    };
    const beginHold = () => {
      if (twin) {
        twinSettled.add(spanId(twin.span));
        twin = null;
      }
      if (memorization) frozen ??= steady;
      const anchor = settled(last);
      holding = anchor;
      local = null;
      weak = false;
      pending = null;
      reacquiring = true;
      const event = { ...anchor, timeMs: lastFrame * (frameMs ?? 0), hold: "start" };
      return options.trace ? { ...event, trace: quietTrace(anchor.state, "locked") } : event;
    };
    const lostEvent = (timeMs, trace) => emit(
      { type: "position", v: EVENT_SCHEMA_VERSION, timeMs, referenceVersion: index.version, expected: expectedWhileLost(), observed: [], state: "lost" },
      trace
    );
    const spoken = (wi) => {
      let k = wi;
      while (k < index.words.length && index.words[k].end === index.words[k].start) k++;
      return k;
    };
    const ayahStartOf = (wi) => {
      let k = wi;
      const w = index.words[wi];
      while (k > 0 && index.words[k - 1].surah === w.surah && index.words[k - 1].ayah === w.ayah) k--;
      return k;
    };
    const ayahEndOf = (wi) => {
      let k = wi + 1;
      const w = index.words[wi];
      while (k < index.words.length && index.words[k].surah === w.surah && index.words[k].ayah === w.ayah) k++;
      return k;
    };
    const phonesBetween = (from, to) => {
      if (from < 0 || to <= from || to > index.words.length) return "";
      return index.phonemes.slice(index.words[from].start, index.words[to - 1].end);
    };
    const skeleton = (from, to) => {
      let s = "";
      for (let i = from; i < to; i++) s += `${letterSkeleton(index.wordText?.[i] ?? "")}\0`;
      return s;
    };
    const beginExcursion = (fromWi, m) => {
      const destWi = firstWord(m);
      if (fromWi < 0 || destWi < 0) return;
      if (excursion && destWi >= excursion.dest && destWi < excursion.dest + excursion.length) return;
      const at = lastWord(m);
      const span = longestSpanAt(allSpans, destWi);
      if (span) {
        const dest = span.starts.find((st) => destWi >= st && destWi < st + span.length);
        const home = span.starts.find((st) => fromWi >= st && fromWi < st + span.length);
        if (dest !== void 0 && home !== void 0 && dest !== home) {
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
    const finishExcursion = (destWi) => {
      const ex = excursion;
      if (!ex || ex.trimmed || destWi < 0) return null;
      if (destWi >= ex.dest && destWi < ex.dest + ex.length) return null;
      const cont = spoken(ex.home + ex.length);
      if (destWi < cont || destWi >= cont + 4) return null;
      const from = ex.entry;
      const homeText = phonesBetween(ex.home + from, ex.home + ex.length);
      const destText = phonesBetween(ex.dest + from, ex.dest + ex.length);
      const homeCost = anchorFitCost(homeText, ex.phones);
      const destCost = anchorFitCost(destText, ex.phones);
      if (homeCost === null || destCost === null || homeCost > destCost) return null;
      const end = ex.home + ex.length - 1;
      const event = {
        type: "position",
        v: EVENT_SCHEMA_VERSION,
        timeMs: lastFrame * (frameMs ?? 0),
        referenceVersion: index.version,
        expected: expectedFor(ref(ex.home)),
        observed: [{ word: ref(end), span: { start: ref(ex.home), end: ref(end) }, confidence: 1, cost: 0, per: 0 }],
        state: "locked",
        relocated: { from: ref(ex.dest), to: ref(ex.home) }
      };
      return emit(event, (fromState) => quietTrace(fromState, "locked"));
    };
    const takeJump = (fromWi, m) => {
      const closing = finishExcursion(firstWord(m));
      if (closing) {
        excursion = null;
        return closing;
      }
      beginExcursion(fromWi, m);
      return null;
    };
    const considerTwin = (p, pos) => {
      const wi = index.wordAt(Math.max(0, pos.offset - 1));
      const outside = longestSpanAt(allSpans, wi) === null;
      if (!twin && !arm) return null;
      if (!twin) {
        if (outside) {
          arm = false;
          return null;
        }
        const span2 = longestSpanAt(allSpans, wi);
        if (!span2 || twinSettled.has(spanId(span2))) return null;
        const memberStart = span2.starts.find((st) => wi >= st && wi < st + span2.length);
        if (memberStart === void 0) return null;
        const endWi = memberStart + span2.length;
        if (endWi >= index.words.length) return null;
        twin = { span: span2, memberStart, endPhone: index.words[endWi].start, buf: "" };
      }
      if (pos.offset <= twin.endPhone && pos.stepCost < 1) twin.buf = "";
      else {
        twin.buf += p;
        if (twin.buf.length > 96) twin.buf = twin.buf.slice(-96);
      }
      const span = twin.span;
      const candidates = span.starts.map((st) => {
        const w = spoken(st + span.length);
        const word2 = index.words[w];
        return { id: st, phonemes: word2 ? index.phonemes.slice(word2.start, word2.end) : "" };
      });
      const pick = continuationDecision(twin.buf, candidates, twin.memberStart, (n) => commitMargin(n, minSeparation, separationScale), maxCost);
      if (pick) excursion = null;
      if (!pick && wi < twin.memberStart + twin.span.length + 4) return null;
      if (!pick) {
        const fromWi2 = twin.memberStart;
        twinSettled.add(spanId(twin.span));
        twin = null;
        if (outside) arm = false;
        const word2 = ref(wi);
        emittedSinceLock = true;
        return emit({
          type: "position",
          v: EVENT_SCHEMA_VERSION,
          timeMs: lastFrame * (frameMs ?? 0),
          referenceVersion: index.version,
          expected: expectedFor(word2),
          observed: [{ word: word2, span: { start: ref(index.wordAt(pos.origin)), end: word2 }, confidence: 1, cost: pos.recentCost, per: 0 }],
          state: "locked",
          relocated: { from: ref(fromWi2), to: ref(fromWi2) }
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
      const event = {
        type: "position",
        v: EVENT_SCHEMA_VERSION,
        timeMs: lastFrame * (frameMs ?? 0),
        referenceVersion: index.version,
        expected: expectedFor(word),
        observed: [{
          word,
          span: { start: ref(origin), end: word },
          confidence: 1,
          cost: pos.recentCost,
          per: 0
        }],
        state: "locked",
        relocated: { from: ref(fromWi), to: ref(toWi) }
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
    const opensAyah = (wi) => spoken(ayahStartOf(wi)) === wi;
    const consonantsOf2 = (wi) => {
      const w = index.words[wi];
      let n = 0;
      for (let k = w.start; k < w.end; k++) if (CONSONANTS.has(index.phonemes[k]) && (k === w.start || index.phonemes[k - 1] !== index.phonemes[k])) n++;
      return n;
    };
    const unconfirmed = (wi, pos) => consonantConfirm && weakEntry && pos.consonantMatches < Math.min(CONFIRM_CONSONANTS, consonantsOf2(wi)) && wordHeard.word === wi && fitsElsewhere(wi, wordHeard.heard, false);
    const contested = (wi, pos) => rivalHold && pos.wordMatches < Math.min(RIVAL_MATCHES, index.words[wi].end - index.words[wi].start) && wordHeard.word === wi && fitsElsewhere(wi, wordHeard.heard, true);
    const localEvent = (shortlist) => {
      const pos = local.position();
      const at = index.wordAt(pos.offset - 1);
      const shown = Math.min(at, openingContest ? openingContest.shows : Infinity);
      const word = ref(shown);
      const length = pos.offset - pos.origin;
      const per = length ? pos.edits / length : 0;
      const confidence = Math.max(0, 1 - per / maxPer) * Math.max(0, 1 - pos.recentCost / maxCost);
      const candidate = { word, span: { start: ref(index.wordAt(pos.origin)), end: word }, confidence, cost: pos.recentCost, per };
      const prev = last.observed[0];
      if (last.state === "locked" && JSON.stringify([prev.word, prev.span.start]) === JSON.stringify([word, candidate.span.start])) return null;
      const newRun = JSON.stringify(prev.span.start) !== JSON.stringify(candidate.span.start);
      if ((weak || openingContest?.held) && newRun) return null;
      if (newRun && stepCosts.length >= CONFIRM && stepCosts.slice(-CONFIRM).reduce((a, b) => a + b, 0) / CONFIRM > CONFIRM_COST) return null;
      if (at !== runWord) {
        runWord = at;
        weakEntry = consonantConfirm && (breath || pos.stepCost > 0 || stepCosts.some((c) => c > 0));
      }
      const later = !newRun && last.state === "locked" && shown === at && refOrder(word, prev.word) > 0;
      let observed2 = candidate;
      if (later && !opensAyah(at) && pos.offset < index.words[at].end && (unconfirmed(at, pos) || contested(at, pos))) {
        const before = spokenStep(at, -1);
        if (before < 0 || refOrder(ref(before), prev.word) <= 0) return null;
        if (pos.previousMatches < Math.min(ADVANCE_MATCHES, index.words[before].end - index.words[before].start)) return null;
        observed2 = { ...candidate, word: ref(before), span: { ...candidate.span, end: ref(before) } };
      }
      const event = {
        type: "position",
        v: EVENT_SCHEMA_VERSION,
        timeMs: lastFrame * (frameMs ?? 0),
        referenceVersion: index.version,
        expected: expectedFor(observed2.word),
        observed: [observed2],
        state: "locked"
      };
      emittedSinceLock = true;
      return emit(event, (from) => quietTrace(from, "locked", shortlist));
    };
    const reacquire = () => {
      keepLast(WINDOW);
      if (phraseList.length) collapseRepeat();
      const a = assessOutsidePhrases();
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
          return [...released, ...rebind ? [rebind] : [], emit({ ...a.event, expected: expectedFor(a.event.observed[0].word) }, a.trace)];
        }
      }
      if (afterBasmala && ++afterBasmala.held < WINDOW) return [];
      if (a.event.state === "lost") keepLast(LOOKBACK);
      if (holding) {
        const event2 = { ...holding, timeMs: lastFrame * (frameMs ?? 0) };
        return unchanged(event2) ? [] : [emit(event2, (from) => quietTrace(from, "locked"))];
      }
      const event = { ...a.event, expected: expectedWhileLost() };
      return unchanged(event) ? [] : [emit(event, a.trace)];
    };
    const follow = (evidence) => {
      const events = [];
      for (const ph of evidence.phonemes) {
        const onset = heardEnd >= 0 && isPause(heardEnd, ph.start);
        observe(ph);
        if (onset && (rejudge === "after" || openingContest?.held && declaredMove)) {
          if (openingContest?.held) openingContest = null;
          rejudge = "on";
          opening = "";
          openingFrames = [];
          onsets = [];
          onsetFits = [];
          openingEnd = -1;
        }
        if (openingContest) {
          const contest = openingContest;
          const rival = hearContest(ph);
          if (rival !== null) {
            local = null;
            weak = false;
            pending = null;
            reacquiring = true;
            const moved2 = rival >= 0 ? rivalLock(rival, contest) : null;
            if (moved2) {
              events.push(moved2);
              continue;
            }
          }
        }
        if (rejudge === "on" && local) {
          const moved2 = rejudgeOnset(ph);
          if (moved2) {
            events.push(moved2);
            continue;
          }
        }
        if (!local) {
          const heardPhrase2 = hear(ph.p, null, NaN);
          if (heardPhrase2) {
            forget();
            dropLast(heardPhrase2.length);
            if (heardPhrase2.name === "basmala") surahStart = true;
            if (heardPhrase2.name === "takbir") fatihaNext = true;
            continue;
          }
          events.push(...reacquire());
          continue;
        }
        const before = local.save();
        local.step(ph.p);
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
            if (heardPhrase.name === "basmala") {
              afterBasmala = { from: last.observed[0].word, held: 0 };
              if (memorization) steady = last.expected;
              local = null;
              reacquiring = true;
              surahStart = true;
              forget();
              keepLast(0);
              continue;
            }
            local.restore(heardState[from]);
            wordHeard = { word: -1, heard: "" };
            if (heardPhrase.name === "takbir") fatihaNext = true;
            afterPhrase = true;
            forget();
            keepLast(0);
            const e2 = localEvent([]);
            if (e2) events.push(e2);
            continue;
          }
        }
        const pos = local.position();
        const relocated = considerTwin(ph.p, pos);
        if (relocated) {
          events.push(relocated);
          continue;
        }
        if (!weak && pos.recentCost > WEAK_COST) {
          weak = true;
          steady = expectedHistory[0] ?? last.expected;
        } else if (weak && pos.recentCost <= WEAK_COST) {
          weak = false;
          pending = null;
          afterPhrase = false;
        }
        let shortlist = [];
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
            events.push(beginHold());
            continue;
          }
        }
        const e = localEvent(shortlist);
        if (e) events.push(e);
        expectedHistory.push(last.expected);
        if (expectedHistory.length > WEAK_LAG) expectedHistory.shift();
      }
      return events;
    };
    const trimHistory = () => {
      if (phraseCut) {
        if (!everLocked) onsetCut += phraseCut;
        keepLast(observed.length - phraseCut);
        phraseCut = 0;
      }
      if (basmalaHeard) surahStart = true;
      if (takbirHeard) fatihaNext = true;
      const keep = last?.state === "lost" && (!boundaryToken || everLocked) ? LOOKBACK : MAX_HISTORY;
      if (observed.length <= keep) return;
      keepLast(keep);
      if (observedFrames.length) posteriors?.dropBefore(observedFrames[0].start);
    };
    const evaluateSuffix = (fresh) => {
      const keep = Math.max(WINDOW, fresh);
      if (observed.length <= keep) return [];
      const saved = { observed, observedConf, frames: [...observedFrames] };
      keepLast(keep);
      const a = assessOutsidePhrases();
      if (a.lock) {
        lockedOn = a.lock;
        if (!everLocked && longestSpanAt(allSpans, lastWord(a.lock)) !== null) arm = true;
        return [emit(a.event, a.trace)];
      }
      observed = saved.observed;
      observedConf = saved.observedConf;
      observedFrames.splice(0, observedFrames.length, ...saved.frames);
      return [];
    };
    const acquire = (phonemes) => {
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
      const events = evaluate(false);
      if (!lockedOn) events.push(...evaluateSuffix(phonemes.length));
      if (lockedOn) {
        lockEvent = events.at(-1);
        startLocal(lockedOn);
        posteriors = null;
      }
      return events;
    };
    const endLocal = () => {
      const timeMs = lastFrame * (frameMs ?? 0);
      if (holding) {
        holding = null;
        return [lostEvent(timeMs, (from) => quietTrace(from, "lost"))];
      }
      if (local && !emittedSinceLock) {
        const e = { ...settled(lockEvent), timeMs };
        return [e.trace ? { ...e, trace: { ...e.trace, transition: { from: "locked", to: "locked" } } } : e];
      }
      const final = { ...settled(last), timeMs };
      return [options.trace ? { ...final, trace: quietTrace(final.state, final.state) } : final];
    };
    let cell = [];
    let cellAt = 0;
    const declaredOffset = (() => {
      const p = options.passage?.from;
      if (!declaredStart || !p) return -1;
      const w = index.words.find((x) => x.surah === p.surah && x.ayah === p.ayah && x.word === p.word);
      return w && w.end > w.start ? w.start : -1;
    })();
    const openingPhrases = declaredOffset === fatihaAyah1 ? phraseList.filter((ph) => ph.name !== "basmala") : phraseList;
    const longestPhrase = Math.max(0, ...openingPhrases.map((ph) => ph.p.length));
    const declaredAyah = (() => {
      const p = options.passage?.from;
      if (declaredOffset < 0 || !p) return -1;
      return index.words.find((x) => x.surah === p.surah && x.ayah === p.ayah && x.end > x.start)?.start ?? -1;
    })();
    const declaredFirst = declaredOffset < 0 ? -1 : index.wordAt(declaredOffset);
    const declaredFloor = declaredFirst < 0 ? DECLARED_MIN : Math.max(CONFIRM, Math.min(DECLARED_MIN, index.words[declaredFirst].end - index.words[declaredFirst].start));
    let openingContest = null;
    let rejudge = null;
    let moved = { start: -1, word: -1 };
    const hearContest = (ph) => {
      const c = openingContest;
      c.text += ph.p;
      for (let i = 0; i < ph.p.length; i++) c.frames.push({ start: ph.start, end: ph.end, conf: ph.conf });
      const n = c.text.length;
      const grow = (fit, bar = Infinity) => {
        for (let cost2 = fit.cost(); fit.heard < n; cost2 = fit.cost()) {
          if (cost2 === null || cost2 >= bar) return cost2;
          fit.push(c.text[fit.heard]);
        }
        return fit.cost();
      };
      const cost = grow(c.fits.declared);
      const fails = cost === null || cost / UNIT / n > CONFIRM_COST;
      const rival = !fails ? rivalAhead(c.fits, grow, cost, c.text) : declaredMove ? rivalAhead(c.fits, grow, Math.min(cost ?? Infinity, CONFIRM_COST * UNIT * n + minSeparation * UNIT), c.text) : -1;
      c.held = rival === HELD2;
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
    const reachEnd = (offset) => Math.min(index.phonemes.length, offset + FIT_REACH);
    const writtenAs = (wi) => index.wordText?.[wi]?.replace(/[\u0640\u0653\u06D6-\u06ED]/g, "").replace(/\u0670/g, "\u0627");
    const soundsOf = (wi) => index.phonemes.slice(index.words[wi].start, index.words[wi].end);
    const sharedWords = /* @__PURE__ */ new Map();
    const sharedWith = (offset) => {
      let n = sharedWords.get(offset);
      if (n !== void 0) return n;
      const reach = reachEnd(declaredOffset);
      n = 0;
      for (let a = declaredFirst, b = index.wordAt(offset); a >= 0 && b >= 0 && index.words[a].start < reach; a = spokenStep(a, 1), b = spokenStep(b, 1)) {
        const text = writtenAs(a);
        if ((text === void 0 || text !== writtenAs(b)) && soundsOf(a) !== soundsOf(b)) break;
        n++;
      }
      let ours = "";
      let theirs = "";
      for (let a = declaredFirst, b = index.wordAt(offset), k = 0; a >= 0 && index.words[a].start < reach; ) {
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
    const declaredWord = (k) => {
      let wi = declaredFirst;
      for (let i = 0; i < k && spokenStep(wi, 1) >= 0; i++) wi = spokenStep(wi, 1);
      return wi;
    };
    const contestLimit = (fits, grow, cost, text, floor) => {
      const bar = cost + DISTINCT;
      let fewest = Infinity;
      const inPlay = (start, shared) => {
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
    const rivalFit = (fits, start) => {
      let fit = fits.rivals.get(start);
      if (!fit) fits.rivals.set(start, fit = growingFit(index.phonemes, start, reachEnd(start)));
      return fit;
    };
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
    const leadStarts = [];
    if (declaredLeadIn && leadTail) {
      for (let wi = leadTail.from; wi < leadTail.to; wi++) if (index.words[wi].end > index.words[wi].start && !opensAyah(wi)) leadStarts.push(index.words[wi].start);
    }
    const nearEnd = (() => {
      const to = options.passage?.to;
      if (!declaredMove || !to) return -1;
      let end = index.words.findIndex((w) => w.surah === to.surah && w.ayah === to.ayah && w.word === to.word);
      if (end < 0) return -1;
      while (end + 1 < index.words.length && index.words[end + 1].surah === to.surah && index.words[end + 1].ayah <= to.ayah + NEAR_AYAHS) end++;
      return end;
    })();
    const nearDeclared = (offset) => {
      const wi = index.wordAt(offset);
      return !!leadTail && wi >= leadTail.from && wi <= nearEnd;
    };
    const rivalAhead = (fits, grow, cost, text) => {
      const bar = cost - minSeparation * UNIT;
      if (bar <= 0) return -1;
      let found = -1;
      const near2 = [];
      const ahead = (start) => {
        if (start === declaredAyah) return false;
        const rival = grow(rivalFit(fits, start), bar);
        if (rival === null || rival >= bar) return false;
        if (!declaredMove) return true;
        if (found < 0) found = start;
        if (nearDeclared(start)) near2.push({ start, cost: rival });
        return false;
      };
      for (const { start } of fitBounds(index.phonemes, ayahOpenings(index), reachEnd, text, bar)) if (ahead(start)) return start;
      for (const start of leadStarts) if (ahead(start)) return start;
      if (!near2.length) return found;
      const best = Math.min(...near2.map((r) => r.cost));
      const alike = near2.filter((r) => r.cost < best + DISTINCT).map((r) => r.start);
      if (alike.length === 1) return alike[0];
      if (text.length < FIT_REACH) return HELD2;
      const before = alike.filter((start) => start < declaredOffset);
      return before.length ? Math.max(...before) : Math.min(...alike);
    };
    let opening = "";
    let openingFrames = [];
    let onsets = [];
    let onsetFits = [];
    let openingEnd = -1;
    const fitAt = (offset, text) => alignSubstring(index.phonemes, offset, reachEnd(offset), text, (o) => o === offset, { strictStart: true });
    const declaredLock = () => {
      for (let k = 0; k < onsets.length; k++) {
        const said = opening.slice(onsets[k]);
        const cut = leadingPhrases(said, openingPhrases);
        const text = said.slice(cut);
        const n = text.length;
        if (n < declaredFloor || n > WINDOW) continue;
        let fits = onsetFits[k];
        if (!fits || fits.cut !== cut) {
          fits = onsetFits[k] = {
            cut,
            rivals: /* @__PURE__ */ new Map(),
            declared: growingFit(index.phonemes, declaredOffset, reachEnd(declaredOffset)),
            phrases: openingPhrases.map((phrase) => growingFit(phrase.p, 0, phrase.p.length))
          };
        }
        const grow = (fit, bar = Infinity) => {
          for (let c = fit.cost(); fit.heard < n; c = fit.cost()) {
            if (c === null || c >= bar) return c;
            fit.push(text[fit.heard]);
          }
          return fit.cost();
        };
        if (k + 1 < onsets.length && fits.other === void 0) {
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
        const a = fitAt(declaredOffset, text);
        if (!a || a.start !== declaredOffset || a.per > maxPer) continue;
        const shared = contestLimit(fits, grow, cost, text, 0);
        if (shared === 0) continue;
        const contest = shared === Infinity ? null : { fits, text, frames: openingFrames.slice(onsets[k] + cut), shows: declaredWord(shared - 1), lit: /* @__PURE__ */ new Set(), held: false };
        return { m: { offset: a.start, length: a.end - a.start, cost: a.cost, per: a.per, votes: 0, path: a.path }, n, base: onsets[k] + cut, contest };
      }
      return null;
    };
    const hearOpening = (ph) => {
      if (openingEnd < 0 || isPause(openingEnd, ph.start)) {
        onsets.push(opening.length);
        onsetFits.push(void 0);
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
    const openingLock = ({ m, n, base, contest }, midTake = false) => {
      const heardAt = (j) => openingFrames[base + j];
      let word = lockWord(m, heardAt);
      if (word > declaredFirst && word === lastWord(m) && lockEntry(m, heardAt).matches < ADVANCE_MATCHES && spokenStep(word, -1) >= firstWord(m)) {
        word = spokenStep(word, -1);
      }
      const shown = contest ? Math.min(word, contest.shows) : word;
      const end = ref(shown);
      const cost = m.cost / UNIT / n;
      const confidence = Math.max(0, 1 - m.per / maxPer) * Math.max(0, 1 - cost / maxCost);
      const event = {
        type: "position",
        v: EVENT_SCHEMA_VERSION,
        timeMs: lastFrame * (frameMs ?? 0),
        referenceVersion: index.version,
        expected: expectedFor(end),
        observed: [{ word: end, span: { start: ref(firstWord(m)), end }, confidence, cost, per: m.per }],
        state: "locked"
      };
      if (longestSpanAt(allSpans, lastWord(m)) !== null) arm = true;
      hyps?.reset();
      const out = emit(event, (from) => quietTrace(from, "locked"));
      lockEvent = out;
      startLocal(m, heardAt);
      openingContest = contest;
      if (contest) pageLit(contest, out);
      if (!midTake) {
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
    const rivalLock = (offset, contest) => {
      const { text, frames } = contest;
      const a = fitAt(offset, text);
      if (!a || a.start !== offset || a.per > maxPer) return null;
      const m = { offset: a.start, length: a.end - a.start, cost: a.cost, per: a.per, votes: 0, path: a.path };
      const heardAt = (j) => frames[j];
      const word = lockWord(m, heardAt);
      const end = ref(word);
      const cost = m.cost / UNIT / text.length;
      const confidence = Math.max(0, 1 - m.per / maxPer) * Math.max(0, 1 - cost / maxCost);
      const withdrawn = [];
      for (const wi of [...contest.lit].sort((a2, b) => a2 - b)) {
        if (wi >= firstWord(m) && wi <= word) continue;
        withdrawn.push(ref(wi));
      }
      const event = {
        type: "position",
        v: EVENT_SCHEMA_VERSION,
        timeMs: lastFrame * (frameMs ?? 0),
        referenceVersion: index.version,
        expected: expectedFor(end),
        observed: [{ word: end, span: { start: ref(firstWord(m)), end }, confidence, cost, per: m.per }],
        state: "locked",
        ...withdrawn.length && { withdrawn }
      };
      const out = emit(event, (from) => quietTrace(from, "locked"));
      lockEvent = out;
      forget();
      startLocal(m, heardAt);
      rejudge = "after";
      moved = { start: firstWord(m), word };
      return out;
    };
    const rejudgeOnset = (ph) => {
      hearOpening(ph);
      const lock = declaredLock();
      if (!lock && opening.length <= WINDOW) return null;
      rejudge = null;
      const shown = last?.state === "locked" ? last.observed[0] : void 0;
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
    function pageLit(contest, event) {
      const c = event.state === "locked" ? event.observed[0] : void 0;
      if (!c) return;
      for (let wi = wordOf(c.span.start); wi >= 0 && wi <= wordOf(c.word); wi = spokenStep(wi, 1)) contest.lit.add(wi);
    }
    return {
      push: pushPhonemes,
      end: endTake
    };
    function pushPhonemes(evidence) {
      if (boundaryToken) {
        const split = splitBoundaries(evidence, boundaryToken);
        evidence = split.evidence;
        if (split.boundaries.length) boundaryFrames = [...boundaryFrames, ...split.boundaries].slice(-512);
      }
      validate(evidence);
      frameMs = evidence.frameMs;
      if (evidence.posteriors) withPosteriors = true;
      else decodedOnly = true;
      if (local || reacquiring) return follow(evidence);
      if (evidence.posteriors) (posteriors ??= new PosteriorFrames(index.tokens.size, boundaryId)).append(evidence.posteriors);
      const opens = declaredOffset >= 0 && !everLocked;
      const events = [];
      const phs = evidence.phonemes;
      for (let i = 0; i < phs.length; i++) {
        if (options.acquireMs) {
          const at = Math.floor(phs[i].start * frameMs / options.acquireMs);
          while (at > cellAt && !local) {
            events.push(...acquire(cell));
            cell = [];
            cellAt++;
          }
          if (local) return [...events, ...follow({ ...evidence, phonemes: phs.slice(i), posteriors: void 0 })];
        }
        if (opens && !everLocked) {
          hearOpening(phs[i]);
          const lock = declaredLock();
          if (lock) {
            lastFrame = Math.max(lastFrame, phs[i].end + 1);
            const event = openingLock(lock);
            return [...events, event, ...follow({ ...evidence, phonemes: phs.slice(i + 1), posteriors: void 0 })];
          }
        }
        if (options.acquireMs) cell.push(phs[i]);
      }
      if (!options.acquireMs) return acquire(evidence.phonemes);
      const complete = evidence.decodedTo === void 0 ? 0 : Math.floor(evidence.decodedTo * frameMs / options.acquireMs);
      while (complete > cellAt && !local) {
        events.push(...acquire(cell));
        cell = [];
        cellAt++;
      }
      return events;
    }
    function endTake() {
      if (!local && !reacquiring) {
        const events = cell.length ? acquire(cell) : [];
        cell = [];
        return [...events, ...local ? endLocal() : evaluate(true)];
      }
      return endLocal();
    }
  }

  // src/engine/checker-lexical.ts
  var CONSONANT_CHARS = "\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A";
  var CONSONANTS3 = new Set(CONSONANT_CHARS);
  var CONSONANT_MASK = new Uint8Array(64);
  for (let i = 0; i < CONSONANT_CHARS.length; i++) CONSONANT_MASK[CONSONANT_CHARS.charCodeAt(i) - 1568] = 1;
  function isConsonantCode(c) {
    return c >= 1568 && c < 1632 && CONSONANT_MASK[c - 1568] === 1;
  }
  function isHeldCode(c) {
    return c === 65 || c === 73 || c === 85 || c === 1575 || c === 1766 || c === 1765 || c === 1722 || c === 1790;
  }
  function isGhunnaDoubledCode(c) {
    return c === 1606 || c === 1605;
  }
  function isMarkCode(c) {
    return c === 1671 || c === 1756 || c === 1561;
  }
  function form(s) {
    const n = s.length;
    if (n < 2) return s;
    let needs = false;
    for (let i = 0; i < n; ) {
      const c = s.charCodeAt(i);
      let j = i + 1;
      while (j < n && s.charCodeAt(j) === c) j++;
      const run = j - i;
      if (run >= 2 && (isHeldCode(c) || run >= 3 && isGhunnaDoubledCode(c))) {
        needs = true;
        break;
      }
      i = j;
    }
    if (!needs) return s;
    let out = "";
    for (let i = 0; i < n; ) {
      const c = s.charCodeAt(i);
      let j = i + 1;
      while (j < n && s.charCodeAt(j) === c) j++;
      const run = j - i;
      const keep = isHeldCode(c) ? 1 : isGhunnaDoubledCode(c) && run >= 3 ? 2 : run;
      if (keep === run) out += s.slice(i, j);
      else out += keep === 1 ? s[i] : s[i] + s[i];
      i = j;
    }
    return out;
  }
  function norm(s) {
    let hasMark = false;
    for (let i = 0; i < s.length; i++) {
      if (isMarkCode(s.charCodeAt(i))) {
        hasMark = true;
        break;
      }
    }
    if (!hasMark) return form(s);
    let stripped = "";
    for (let i = 0; i < s.length; i++) {
      if (!isMarkCode(s.charCodeAt(i))) stripped += s[i];
    }
    return form(stripped);
  }
  function consonantsOf(s) {
    let out = "";
    for (let i = 0; i < s.length; i++) {
      if (isConsonantCode(s.charCodeAt(i))) out += s[i];
    }
    return out;
  }
  var END = 4;
  function residual(a, b) {
    let i = 0;
    while (i < a.length && i < b.length && a[i] === b[i]) i++;
    const sa = a.slice(i), sb = b.slice(i);
    if (!i || sa.length > END || sb.length > END || i <= sa.length || i <= sb.length) return null;
    return { stem: a.slice(0, i), sa, sb };
  }
  function endSegment(sa, sb) {
    const ca = consonantsOf(sa), cb = consonantsOf(sb);
    if (ca.length === 0 === (cb.length === 0)) return null;
    return ca || cb;
  }
  function endingCost(stem, sa, sb) {
    const ref = stem + sa, base = stem.length, n = sa.length, m = sb.length;
    let row = new Float64Array(m + 1);
    for (let j = 1; j <= m; j++) row[j] = row[j - 1] + insertionCost(ref, base, sb[j - 1], ref.length);
    for (let i = 1; i <= n; i++) {
      const next = new Float64Array(m + 1);
      next[0] = row[0] + deletionCost(ref, base + i - 1);
      for (let j = 1; j <= m; j++) {
        next[j] = Math.min(
          row[j - 1] + subCost(sa[i - 1], sb[j - 1]),
          row[j] + deletionCost(ref, base + i - 1),
          next[j - 1] + insertionCost(ref, base + i, sb[j - 1], ref.length)
        );
      }
      row = next;
    }
    return row[m];
  }
  function hardConsonantEdits(expected, observed) {
    const a = form(expected), b = form(observed);
    const consonants2 = (s) => {
      const out = [];
      let run = -1;
      for (let i = 0; i < s.length; i++) if (CONSONANTS3.has(s[i])) {
        if (!i || s[i - 1] !== s[i]) run++;
        out.push({ at: i, run });
      }
      return out;
    };
    const r = consonants2(a), o = consonants2(b), width = o.length + 1;
    const cell = (i, j, state2) => (i * width + j) * 5 + state2;
    const cost = new Float64Array((r.length + 1) * width * 5).fill(Infinity);
    const closed = new Float64Array(cost.length).fill(Infinity);
    cost[0] = closed[0] = 0;
    for (let i = 0; i <= r.length; i++) for (let j = 0; j <= o.length; j++) for (let state2 = 0; state2 < 5; state2++) {
      const from = cell(i, j, state2);
      if (!Number.isFinite(cost[from])) continue;
      const step = (di, dj, charge) => {
        let activeR = state2 === 1 || state2 >= 3, activeO = state2 === 2 || state2 >= 3;
        let joined = state2 === 4;
        if (charge >= UNIT) {
          if (di) activeR = true;
          if (dj) activeO = true;
          if (di && dj) joined = true;
        }
        const ni = i + di, nj = j + dj;
        const keepR = activeR && ni < r.length && r[ni].run === r[i]?.run;
        const keepO = activeO && nj < o.length && o[nj].run === o[j]?.run;
        const finished = joined ? Number(!keepR && !keepO) : Number(activeR && !keepR) + Number(activeO && !keepO);
        const next = keepR && keepO ? joined ? 4 : 3 : keepR ? 1 : keepO ? 2 : 0;
        const to = cell(ni, nj, next), c = cost[from] + charge, h = closed[from] + finished;
        if (c < cost[to] || c === cost[to] && h < closed[to]) {
          cost[to] = c;
          closed[to] = h;
        }
      };
      if (i < r.length && j < o.length) step(1, 1, subCost(a[r[i].at], b[o[j].at]));
      if (i < r.length) step(1, 0, deletionCost(a, r[i].at));
      if (j < o.length) step(0, 1, insertionCost(a, r[i]?.at ?? a.length, b[o[j].at]));
    }
    return closed[cell(r.length, o.length, 0)];
  }
  var N_ENDINGS = ["U", "I", "A", "ay"];
  var VERB_PREFIXES = ["\u064A", "\u062A", "\u0646", "\u0621"];
  var VERB_PROCLITICS_ATOMIC = ["", "\u0648a", "\u0641a", "\u0644a", "\u0644i", "\u0633a", "\u0648a\u0644a", "\u0641a\u0644a", "\u0648a\u0633a", "\u0641a\u0633a"];
  var PROCLITICS_ATOMIC = [
    "\u0644",
    "\u0621a\u0644",
    "\u0648a",
    "\u0641a",
    "\u0628i",
    "\u0644i",
    "\u0643a",
    "\u0648a\u0644",
    "\u0641a\u0644",
    "\u0628i\u0644",
    "\u0644i\u0644",
    "\u0643a\u0644",
    "\u0648a\u0621a\u0644",
    "\u0641a\u0621a\u0644",
    "\u0648a\u0628i",
    "\u0641a\u0628i",
    "\u0648a\u0644i",
    "\u0641a\u0644i",
    "\u0648a\u0628i\u0644",
    "\u0641a\u0628i\u0644",
    "\u0648a\u0644i\u0644",
    "\u0641a\u0644i\u0644"
  ];
  var PROCLITICS_LEGACY = [
    "\u0644",
    "\u0621\u064E\u0644",
    "\u0648\u064E",
    "\u0641\u064E",
    "\u0628\u0650",
    "\u0644\u0650",
    "\u0643\u064E",
    "\u0648\u064E\u0644",
    "\u0641\u064E\u0644",
    "\u0628\u0650\u0644",
    "\u0644\u0650\u0644",
    "\u0643\u064E\u0644",
    "\u0648\u064E\u0621\u064E\u0644",
    "\u0641\u064E\u0621\u064E\u0644",
    "\u0648\u064E\u0628\u0650",
    "\u0641\u064E\u0628\u0650",
    "\u0648\u064E\u0644\u0650",
    "\u0641\u064E\u0644\u0650",
    "\u0648\u064E\u0628\u0650\u0644",
    "\u0641\u064E\u0628\u0650\u0644",
    "\u0648\u064E\u0644\u0650\u0644",
    "\u0641\u064E\u0644\u0650\u0644"
  ];
  var RE_N_ATOMIC = /^(.*?)(U|I|A|aي)\u0646([aiu])?$/;
  var RE_N_LEGACY = /^(.*?)(\u064f\u06e5+|\u0650\u06e6+|\u064e\u0627+|\u064e\u064a)\u0646([\u064e\u0650\u064f])?$/;
  function endingKind(raw, atomic) {
    if (atomic) return raw === "a\u064A" ? "ay" : raw;
    if (raw === "\u064E\u064A") return "ay";
    return raw[0] === "\u064F" ? "U" : raw[0] === "\u0650" ? "I" : "A";
  }
  function expectedTrailVowel(kind, atomic) {
    return atomic ? kind === "U" || kind === "I" ? "a" : "i" : kind === "U" || kind === "I" ? "\u064E" : "\u0650";
  }
  function matchEnding(s, atomic) {
    const m = (atomic ? RE_N_ATOMIC : RE_N_LEGACY).exec(s);
    if (!m) return null;
    const kind = endingKind(m[2], atomic);
    if (m[3] && m[3] !== expectedTrailVowel(kind, atomic)) return null;
    const maddLen = atomic ? 1 : kind === "ay" ? 2 : m[2].length - 1;
    return { stem: m[1], kind, trail: Boolean(m[3]), maddLen };
  }
  function renderEnding(kind, trail, maddLen, atomic) {
    const core = atomic ? kind === "ay" ? "a\u064A" : kind : kind === "ay" ? "\u064E\u064A" : kind === "U" ? "\u064F" + "\u06E5".repeat(Math.max(1, maddLen)) : kind === "I" ? "\u0650" + "\u06E6".repeat(Math.max(1, maddLen)) : "\u064E" + "\u0627".repeat(Math.max(1, maddLen));
    if (!trail) return `${core}\u0646`;
    return `${core}\u0646${expectedTrailVowel(kind, atomic)}`;
  }
  function stripTrailVowel(s, atomic) {
    if (!s.length) return s;
    const last = s[s.length - 1];
    const isTrail = atomic ? last === "a" || last === "i" || last === "u" : last === "\u064E" || last === "\u0650" || last === "\u064F";
    return isTrail ? s.slice(0, -1) : s;
  }
  var cache3 = /* @__PURE__ */ new WeakMap();
  function build(index) {
    const words = index.words;
    const phonemes = index.phonemes;
    const wordForms = index.wordForms;
    const isolatedWordForms = index.isolatedWordForms;
    const atomic = index.tokens.has("U") || index.tokens.has("I") || index.tokens.has("A");
    const proclitics = atomic ? PROCLITICS_ATOMIC : PROCLITICS_LEGACY;
    const word = (wi) => phonemes.slice(words[wi].start, words[wi].end);
    const formsOf = (wi) => {
      const w = words[wi];
      const out = [];
      const add2 = (raw) => {
        if (!raw) return;
        const f = form(raw);
        if (f && out.indexOf(f) < 0) out.push(f);
      };
      add2(phonemes.slice(w.start, w.end));
      const wf = wordForms?.[wi];
      if (wf) for (let i = 0; i < wf.length; i++) add2(wf[i]);
      return out;
    };
    const wordNormsOf = (wi, includeIso = false) => {
      const own = formsOf(wi);
      const out = [];
      for (let i = 0; i < own.length; i++) {
        const n = norm(own[i]);
        if (n && out.indexOf(n) < 0) out.push(n);
      }
      if (includeIso) {
        const iso = norm(isolatedWordForms?.[wi] ?? "");
        if (iso && out.indexOf(iso) < 0) out.push(iso);
      }
      return out;
    };
    let attestedCache = null;
    let attestedBareCache = null;
    let attestedWordsBareCache = null;
    let stemCache = null;
    let skelCache2 = null;
    let altCache = null;
    const caseSwapCache = /* @__PURE__ */ new Map();
    const prefixSwapCache = /* @__PURE__ */ new Map();
    const getAttested = () => {
      if (attestedCache) return attestedCache;
      const seenRaw = /* @__PURE__ */ new Set();
      const attested = /* @__PURE__ */ new Set();
      for (let i = 0; i < words.length; i++) {
        const w = words[i];
        if (w.end > w.start) {
          const s = phonemes.slice(w.start, w.end);
          if (!seenRaw.has(s)) {
            seenRaw.add(s);
            const f = form(s);
            if (f) attested.add(f);
          }
        }
        const wf = wordForms?.[i];
        if (wf) {
          for (let j = 0; j < wf.length; j++) {
            const raw = wf[j];
            if (raw && !seenRaw.has(raw)) {
              seenRaw.add(raw);
              const f = form(raw);
              if (f) attested.add(f);
            }
          }
        }
      }
      attestedCache = attested;
      return attested;
    };
    const getStemTables = () => {
      if (stemCache) return stemCache;
      const attested = getAttested();
      const rawByForm = /* @__PURE__ */ new Map();
      const seenRaw = /* @__PURE__ */ new Set();
      if (wordForms) {
        for (let i = 0; i < wordForms.length; i++) {
          const list = wordForms[i];
          for (let j = 0; j < list.length; j++) {
            const raw = list[j];
            if (!raw || seenRaw.has(raw)) continue;
            seenRaw.add(raw);
            const key = form(raw);
            const have = rawByForm.get(key);
            if (have) have.push(raw);
            else rawByForm.set(key, [raw]);
          }
        }
      }
      const byStem = /* @__PURE__ */ new Map();
      for (const f of attested) {
        for (let n = 0; n <= END && n < f.length; n++) {
          const stem = f.slice(0, f.length - n);
          if (stem.length <= n) continue;
          const list = byStem.get(stem);
          if (list) list.push(f);
          else byStem.set(stem, [f]);
        }
      }
      stemCache = { byStem, rawByForm };
      return stemCache;
    };
    const getBySkel = () => {
      if (skelCache2) return skelCache2;
      const bySkel = /* @__PURE__ */ new Map();
      const seenNorm = /* @__PURE__ */ new Set();
      for (const f of getAttested()) {
        const n = norm(f);
        if (!n || seenNorm.has(n)) continue;
        seenNorm.add(n);
        const sk = consonantsOf(n);
        if (sk.length < 2) continue;
        const have = bySkel.get(sk);
        if (have) have.push(n);
        else bySkel.set(sk, [n]);
      }
      skelCache2 = bySkel;
      return bySkel;
    };
    const boundary = (text, before) => text.length ? before ? text[text.length - 1] : text[0] : void 0;
    const contextKey = (before, after) => `${before ?? "^"}|${after ?? "$"}`;
    const getAltTables = () => {
      if (altCache) return altCache;
      const isolated = /* @__PURE__ */ new Set();
      if (isolatedWordForms) {
        const seenIso = /* @__PURE__ */ new Set();
        for (let i = 0; i < isolatedWordForms.length; i++) {
          const raw = isolatedWordForms[i];
          if (!raw || seenIso.has(raw)) continue;
          seenIso.add(raw);
          const f = form(raw);
          if (f) isolated.add(f);
        }
      }
      const connected = /* @__PURE__ */ new Map();
      const formMemo = /* @__PURE__ */ new Map();
      const nWords = words.length;
      for (let wi = 0; wi < nWords; wi++) {
        const w = words[wi];
        if (w.start === w.end) continue;
        let prevIdx = wi - 1;
        while (prevIdx >= 0 && words[prevIdx].surah === w.surah && words[prevIdx].ayah === w.ayah && words[prevIdx].start === words[prevIdx].end) prevIdx--;
        const before = prevIdx >= 0 && words[prevIdx].surah === w.surah && words[prevIdx].ayah === w.ayah ? phonemes[words[prevIdx].end - 1] : void 0;
        let nextIdx = wi + 1;
        while (nextIdx < nWords && words[nextIdx].surah === w.surah && words[nextIdx].ayah === w.ayah && words[nextIdx].start === words[nextIdx].end) nextIdx++;
        const after = nextIdx < nWords && words[nextIdx].surah === w.surah && words[nextIdx].ayah === w.ayah ? phonemes[words[nextIdx].start] : void 0;
        const key = `${before ?? "^"}|${after ?? "$"}`;
        const raw = phonemes.slice(w.start, w.end);
        let text = formMemo.get(raw);
        if (text === void 0) {
          text = form(raw);
          formMemo.set(raw, text);
        }
        let contexts = connected.get(text);
        if (!contexts) {
          contexts = /* @__PURE__ */ new Set();
          connected.set(text, contexts);
        }
        contexts.add(key);
      }
      altCache = { isolated, connected };
      return altCache;
    };
    const matches = (wi, heard) => formsOf(wi).includes(form(heard));
    const tajweedVariants = (own) => {
      const out = new Set(own);
      for (const f of own) {
        if (f.includes("\u06BA") || f.includes("\u06FE")) {
          out.add(f.replace(/[ں۾]/g, "\u0646"));
          if (f.includes("\u06FE")) out.add(f.replace(/ں/g, "\u0646").replace(/۾/g, "\u0645"));
        }
      }
      return [...out];
    };
    const ending = (wi, heardRaw) => {
      const heard = form(heardRaw);
      const own = formsOf(wi);
      if (!heard || !own.length) return null;
      const ownAll = tajweedVariants(own);
      if (ownAll.includes(heard)) return null;
      if (ownAll.some((f) => {
        const r = residual(f, heard);
        return !!r && !endSegment(r.sa, r.sb);
      })) return null;
      let written = null;
      for (const f of own) {
        const r = residual(f, heard);
        if (!r || !endSegment(r.sa, r.sb)) continue;
        const cost = endingCost(r.stem, r.sa, r.sb);
        if (!written || cost < written.cost) written = { f, cost };
      }
      if (!written || written.cost < UNIT) return null;
      const { byStem } = getStemTables();
      let best = Infinity;
      const stems = /* @__PURE__ */ new Set();
      for (let n = 0; n <= END && n < written.f.length; n++) {
        const stem = written.f.slice(0, written.f.length - n);
        if (stem.length > n) stems.add(stem);
      }
      for (const stem of stems) for (const alt of byStem.get(stem) ?? []) {
        if (own.includes(alt)) continue;
        const fromWritten = residual(written.f, alt);
        if (!fromWritten || !endSegment(fromWritten.sa, fromWritten.sb)) continue;
        const fromHeard = residual(alt, heard);
        if (!fromHeard) continue;
        best = Math.min(best, endingCost(fromHeard.stem, fromHeard.sa, fromHeard.sb));
      }
      if (written.cost - best < UNIT) return null;
      const difference = residual(written.f, heard);
      return difference ? { observedConsonant: consonantsOf(difference.sb).length > 0 } : null;
    };
    const droppedSuffixes = (wi) => {
      const written = form(word(wi));
      const own = formsOf(wi);
      if (!written || !own.length) return [];
      const { byStem, rawByForm } = getStemTables();
      const stems = /* @__PURE__ */ new Set();
      for (let n = 0; n <= END && n < written.length; n++) {
        const stem = written.slice(0, written.length - n);
        if (stem.length > n) stems.add(stem);
      }
      const out = [];
      const seen = /* @__PURE__ */ new Set();
      for (const stem of stems) for (const alt of byStem.get(stem) ?? []) {
        if (own.includes(alt) || alt.length >= written.length) continue;
        const r = residual(written, alt);
        if (!r || !consonantsOf(r.sa).length || consonantsOf(r.sb).length) continue;
        for (const raw of rawByForm.get(alt) ?? []) {
          if (seen.has(raw)) continue;
          seen.add(raw);
          out.push(raw);
        }
      }
      return out;
    };
    const same = (a, b) => {
      if (a.length !== b.length) return false;
      for (let i = 0; i < a.length; i++) {
        if (a[i] === b[i]) continue;
        if (CONSONANTS3.has(a[i]) || CONSONANTS3.has(b[i]) || subCost(a[i], b[i]) >= UNIT) return false;
      }
      return true;
    };
    const nearIds = (wi) => {
      const before = [], after = [];
      for (let i = wi - 1; i >= 0 && before.length < 3; i--) if (words[i].start !== words[i].end) before.push(i);
      for (let i = wi + 1; i < words.length && after.length < 3; i++) if (words[i].start !== words[i].end) after.push(i);
      const ids = [...before.reverse(), wi, ...after];
      return words[wi].start === words[wi].end ? ids.filter((i) => i !== wi) : ids;
    };
    const explainsSeam = (wi, heard, fragments = false) => {
      const n = norm(heard);
      if (!n) return true;
      const ids = nearIds(wi);
      const lists = ids.map((i) => wordNormsOf(i, fragments));
      const matchesSeam = (f) => {
        if (fragments) {
          for (let a = 0; a + n.length <= f.length; a++) if (same(n, f.slice(a, a + n.length))) return true;
          return false;
        }
        return same(n, f) || n.length < f.length && same(n, f.slice(0, n.length));
      };
      for (const list of lists) for (const f of list) if (matchesSeam(f)) return true;
      for (let a = 0; a < ids.length; a++) {
        let combos = [""];
        for (let b = a; b < ids.length && b < a + 4; b++) {
          const next = [];
          for (const c of combos) for (const f of lists[b]) next.push(c + f);
          const uniq = [...new Set(next)];
          if (b > a) for (const acc of uniq) {
            if (matchesSeam(acc)) return true;
          }
          combos = uniq.slice(0, 8);
        }
      }
      return false;
    };
    const surplusWord = (wi, heard) => {
      const n = norm(heard);
      const sk = consonantsOf(n);
      if (sk.length < 2) return null;
      for (const f of getBySkel().get(sk) ?? []) if (same(n, f)) return explainsSeam(wi, heard) ? null : f;
      return null;
    };
    const hasMismatchedTrail = (raw) => {
      const m = (atomic ? RE_N_ATOMIC : RE_N_LEGACY).exec(raw);
      return Boolean(m?.[3]) && matchEnding(raw, atomic) === null;
    };
    const getAttestedBare = () => {
      if (attestedBareCache) return attestedBareCache;
      const out = /* @__PURE__ */ new Set();
      for (let i = 0; i < words.length; i++) {
        const own = ownRawOf(i);
        if (!own.length) continue;
        if (!own.some((raw) => matchEnding(form(raw), atomic) !== null)) continue;
        if (own.some((raw) => hasMismatchedTrail(form(raw)))) continue;
        for (const raw of own) {
          const m = matchEnding(form(raw), atomic);
          if (m) out.add(m.stem + renderEnding(m.kind, false, 1, atomic));
        }
      }
      attestedBareCache = out;
      return out;
    };
    const ownRawOf = (wi) => {
      const w = words[wi];
      const out = [];
      const add2 = (raw) => {
        if (raw && out.indexOf(raw) < 0) out.push(raw);
      };
      add2(phonemes.slice(w.start, w.end));
      for (const raw of index.waqfForms?.[wi] ?? []) add2(raw);
      add2(index.waslForms?.[wi]);
      for (const raw of wordForms?.[wi] ?? []) add2(raw);
      return out;
    };
    const isCaseAttested = (stem, kind) => {
      const bare = getAttestedBare();
      const fStem = form(stem);
      const tail = renderEnding(kind, false, 1, atomic);
      if (consonantsOf(fStem).length >= 2 && bare.has(fStem + tail)) return true;
      for (const prefix of proclitics) {
        if (!fStem.startsWith(prefix)) continue;
        const rest = fStem.slice(prefix.length);
        if (consonantsOf(rest).length >= 2 && bare.has(rest + tail)) return true;
      }
      return false;
    };
    const caseEndingSwaps = (wi) => {
      if (caseSwapCache.has(wi)) return caseSwapCache.get(wi);
      const ownRaw = ownRawOf(wi);
      if (!ownRaw.length) {
        caseSwapCache.set(wi, null);
        return null;
      }
      const primary = matchEnding(ownRaw[0], atomic);
      if (!primary || consonantsOf(primary.stem).length < 2) {
        caseSwapCache.set(wi, null);
        return null;
      }
      if (ownRaw.some(hasMismatchedTrail)) {
        caseSwapCache.set(wi, null);
        return null;
      }
      const ownBare = new Set(ownRaw.map((raw) => stripTrailVowel(norm(raw), atomic)));
      const swaps = [];
      for (const alt of N_ENDINGS) {
        if (alt === primary.kind) continue;
        const altBare = form(primary.stem) + renderEnding(alt, false, 1, atomic);
        if (ownBare.has(altBare) || !isCaseAttested(primary.stem, alt)) continue;
        const forms = [];
        for (const raw of ownRaw) {
          const m = matchEnding(raw, atomic);
          if (!m || m.kind !== primary.kind) continue;
          const swapped = m.stem + renderEnding(alt, m.trail, m.maddLen, atomic);
          if (forms.indexOf(swapped) < 0) forms.push(swapped);
        }
        if (forms.length) swaps.push({ observed: forms[0], forms });
      }
      const result = swaps.length ? { written: ownRaw, swaps } : null;
      caseSwapCache.set(wi, result);
      return result;
    };
    const caseVowelSwaps = (wi) => {
      const w = words[wi], next = words[wi + 1];
      if (!atomic || !next || next.surah !== w.surah || next.ayah !== w.ayah) return null;
      const raw = word(wi);
      const tanwin = /[\u064b-\u064d\u08f0-\u08f2]/.test(index.wordText?.[wi] ?? "");
      const pos = "aiu".includes(raw.at(-1) ?? "") ? raw.length - 1 : tanwin && raw.length > 2 && "\u0646\u06BA".includes(raw.at(-1)) && "aiu".includes(raw.at(-2)) ? raw.length - 2 : -1;
      if (pos < 0 || consonantsOf(form(raw)).length < 2) return null;
      const written = ownRawOf(wi);
      const swaps = [..."aiu"].filter((v) => v !== raw[pos]).map((v) => raw.slice(0, pos) + v + raw.slice(pos + 1)).filter((f) => !written.includes(f)).map((f) => ({ observed: f, forms: [f] }));
      return swaps.length ? { written, swaps } : null;
    };
    const isExactForm = (wi, heard) => ownRawOf(wi).includes(heard);
    const getAttestedWordsBare = () => {
      if (attestedWordsBareCache) return attestedWordsBareCache;
      const out = /* @__PURE__ */ new Set();
      for (const f of getAttested()) {
        const bare = stripTrailVowel(norm(f), atomic);
        if (bare) out.add(bare);
      }
      attestedWordsBareCache = out;
      return out;
    };
    const prefixSwaps = (wi) => {
      if (!atomic) return null;
      if (prefixSwapCache.has(wi)) return prefixSwapCache.get(wi);
      const ownRaw = ownRawOf(wi);
      if (!ownRaw.length) {
        prefixSwapCache.set(wi, null);
        return null;
      }
      const primary = form(ownRaw[0]);
      let proclitic = "";
      let prefix = "";
      let tail = "";
      for (const p of VERB_PROCLITICS_ATOMIC) {
        if (!primary.startsWith(p)) continue;
        const rest = primary.slice(p.length);
        if (rest.length < 4 || !VERB_PREFIXES.includes(rest[0])) continue;
        const t = rest.slice(1);
        if (!"aiu".includes(t[0]) || consonantsOf(t).length < 2) continue;
        proclitic = p;
        prefix = rest[0];
        tail = t;
        break;
      }
      if (!prefix) {
        prefixSwapCache.set(wi, null);
        return null;
      }
      const ownBare = new Set(ownRaw.map((raw) => stripTrailVowel(norm(raw), true)));
      const attestedBare = getAttestedWordsBare();
      const tailBare = stripTrailVowel(norm(tail), true);
      const swaps = [];
      for (const alt of VERB_PREFIXES) {
        if (alt === prefix) continue;
        const altBareWithProc = proclitic + alt + tailBare;
        const altBareStem = alt + tailBare;
        if (ownBare.has(altBareWithProc)) continue;
        if (!attestedBare.has(altBareWithProc) && !attestedBare.has(altBareStem)) continue;
        const forms = [];
        for (const raw of ownRaw) {
          if (!raw.startsWith(proclitic + prefix)) continue;
          const swapped = proclitic + alt + raw.slice(proclitic.length + 1);
          if (forms.indexOf(swapped) < 0) forms.push(swapped);
        }
        if (forms.length) swaps.push({ observed: forms[0], forms });
      }
      const result = swaps.length ? { written: ownRaw, swaps } : null;
      prefixSwapCache.set(wi, result);
      return result;
    };
    return {
      matches,
      ending,
      caseEndingSwaps,
      caseVowelSwaps,
      isExactForm,
      prefixSwaps,
      droppedSuffixes,
      surplusWord,
      /** A substring of the nearby text can leave enough of its word to beat total omission.
       * Excision must not call that fragment surplus, even when it is itself an attested word. */
      fragmentOfSeam: (wi, heard) => explainsSeam(wi, heard, true),
      alternative(wi, heard, context) {
        const normalized = form(heard);
        const { isolated, connected } = getAltTables();
        const key = context && contextKey(
          context.before === void 0 ? void 0 : boundary(context.before, true),
          context.after === void 0 ? void 0 : boundary(context.after, false)
        );
        const known = isolated.has(normalized) || key !== void 0 && connected.get(normalized)?.has(key);
        if (!known || matches(wi, heard)) return false;
        const own = formsOf(wi);
        return own.length > 0 && own.every((expected) => hardConsonantEdits(expected, normalized) >= 2);
      }
    };
  }
  function lexicalWords(index) {
    let words = cache3.get(index);
    if (!words) {
      words = build(index);
      cache3.set(index, words);
    }
    return words;
  }

  // src/engine/checker-swap-tail.ts
  function swapTailUnion(wrong, added, context) {
    if (!wrong || wrong.cls !== "wrong_word" || added.cls !== "added_word" || added.lexicon || context.nextWord(wrong.last) !== added.word || wrong.obsFrom < 0 || wrong.obsTo <= wrong.obsFrom || added.obsTo <= added.obsFrom || wrong.obsTo > added.obsFrom) return null;
    if (context.visits.some((v) => v.obsFrom < added.obsFrom && v.obsTo > wrong.obsTo)) return null;
    for (let k = wrong.obsTo - 1; k < added.obsFrom; k++) if (context.labelledPause(k)) return null;
    const span = { obsFrom: wrong.obsFrom, obsTo: added.obsTo };
    const observed = context.heard(span);
    return context.spellsWord(wrong.word, observed) === null ? null : { ...span, observed };
  }

  // src/engine/mushaf-marks.ts
  var WAQF = "AAAAAAAAACAAABIAAAAEAAAAQAAAAAAAAAAAAEAgQBAAAABAAAAAAAgAAiARAAQEAAIAgAABAEAACAABAAAgIAAAAAAAACAEAAEBABAAAIAAAAAgBAAAAAAAAAIAAAAAAAAABAAAAIQAAIAAAAAIIQAAACAgCAggAAAAAABAAAAAACABgAAIQAAAAAAAIkBAAAACgUAAAAAAAAgAAAAAAQABAgAEEAAAAAAAAAAAQgCCAAQAAgIAAQAAIAAAIAIAAAEAAAABAQAAgAAEgAAAAABAAAIAAAAEAAQgIEAIIARAAAQAIAQAAgACABAAAACCAAICAAUAAAAAgQAAICAAQsAgCAAgQAABQBAAACAAAAAAQEgAQAAAAAggAAIABAAEgAggAAAAAAAAQQBCAAAAAACCQggAAAAhIEAQABABAAQAAkIAEoIAAYAIAQAQQECBACACQAAAAAAAAARAACAAgAABCAAAAEAAAAEEAAAAAAAAQAgAAAAABAEAAgAAQAAABAAAAAQIAAAAAAggAAAAAAAQJABBAEIAAAAEgACAAAAIQBBEACAEEAAACAEgCCAQACEIAQAACAGIAAiACEgAgAAQIAAAQBAIAAhAABIQQAAEIQABAgAEAAEAAAACAqAAAAAAAVAAAUAAAAAIgAAAAAIAAASAAAIAEAACAhAABAIBiAAgAgQACQAIBBACSCREgEAIRBAQiEAAKASAACCAAAACAAJCQggABEAIACAABABEEAIgAAAIIAIIQQiIAAJAAAABCAAQAAICAgAIEAAAICIAgAAAIACCAAAABAAAAAIAAAgQAAICQAAggBAAACAAAAAgBIAAQAAAACAAAAJAAgIAQAAAAAQQAoEgIBIIARAAARIAAEAAIAAABAkCEAQEACAhAIAAACACAAAAEAAAAgQBAAAQAAAAEAAAAQggBAIBAAECEQAhCAAAAAQAAAAAgRAAISAAAAAAAAgAiAABAIiAAAgAEAEAQYAAAZAQKgAEICEAAQQBIAASQBAIQEAIAAAABAQAAAEACAAhgAAAAQgAEEAIIEAAQgAAEAECAAIAAAACEAACAIIIAQAAAAAAACAAAAAAUAAICAABIAEgEAAAIAFAIAAACAAQAEAAAAJCCEBAAAAAAAEIEAAAAAgAAAAAACAIAAAEgEAgAAACIAAEAAABAAABAAAgAIAAAAAAABACAAAAIAAAAQABAAAgAAAAAAAAAAAgIBAAAEAAAAAAAAAAAAAAAAAAAAEAAIICAAAAAAAAAAAACAAAAAAAAAAIAAQAAAgAAAEAgAgQAAAAIAAAAAIAAAgAAAEABIAAAQAAEAABAIGAAAAABBAIAAAAEABIAAAEAACACAAAEgAEAkAAAggAIAAAEAAAAABBAAIAAAAQAAAAAAQAAAAAAiAAAAAAAAIBASAAAgAgAAAABAAQAKAAAkBAJAAAgABAAIEQCCAAAgQAiAAAAAAJAAAABARCAAEBAgEAEAQAAAAAIQCAACEIAiAAIAAAAAAAAgAAAAgAACEgAAAgBAAIAAkAIIIIAAAAAAAQAAAAhIAAACAAAIAAAAgEAAAAAEAAEAAAAQASAAAIAAgAIAAAgBAAAAAIAiIEACBAQAAAAAAgiBAEAEAAAAAAgCAChAAECAIBCQAEBAIEBAIAAQIkCIAAAAABAEIAAAgAAAQAAlAAAEAAAAABAAAAAACAAEgAAgECAEASAAEQIgAIAAABACQABAAAEBEBIAQAgEBAEAAABCAAgAAABAACAAggAAAAAAAACAAACAAAAgAABAAAAAAgAEAACAACAAAgAACAAAABAAQAEAEAhABAABAAAAAAAAAAAAAAIAAAAAAAgAAAAAAEAgAAAAAAAAQAAAAAAAgQAAAACEAAAAQEQgAIEiAAgAhBAAACIABAgQAQEAAEQCAACAKAAEEAACAIAABAAAQAAUAAAoAAAQAAAAAgIAAAAiIAASAEJAAAAgABAAEAIAAAAEAABAAKAEQABIIAQBCAAACAAAAAAAAEAAAARAABACAAAAACAAEAAAAQAAIAACQAAQAAAAAIQEAAAAAEAACUAABBACAAAQggAAEEAAIACAgBAAAEAAAAAIAAAACQAAAAgBAAAACAAAABAABAAAgAAgAAAAAgAEAACAABCAAAAIAAAABAICAQAAIAACAAAAUAQAAEgABAABUAAAAQABAQABAAkkQABIAAAAIAAAAAAAIgEAgQAgSAAAAASAAgFAAAAFCAAAQAAkBAAQECABAAAAARAAAgAAAABYBAFAAAAAAoABABACAAIECABAAAAgCAAAAAAAQAECQAIgRBAACIAAAAAAAAAAAAAYAAQAAQAAAIABAACAAABCAAAAAIAAAAACEABAAAAAACIAAEgAAAAgAAACFAAAERIBCEAIAAAQACBAAACAIAQAAACAAAIRACUAAAAAIICAAgBAAQAACAAAAAgCAAAAAAAARAAAAAAAEIACAACAABAhBAIIgAAACABIAgAgBAAAEAAAACAAAIAAICEABAAEAAQAIAQAAAAAAgAAEEAAAAgAABAIAAAAAAAQBAAAIABABBKAAAAAAQEAAAAAIAEAAIAAAAEQIgEAAQAAAABAACAAAgAAAACABAAAgCAAAAEAAAAAAAAACQAIgAAIAgACICAAAAAEAAAAAAIEAAAAACEAIEAARBgAAgQAgQAASABAgAAAIAAAAAAAAQAAAAAAAUgQAIAAQEACAAAiCgBAQSAAAAEAAAACBAgEAAgAAAACAAABAJgACAAEJAAACIAABAEAAAAgAAggAEAAAAAAAAAAAAAAIAIAAAAAEAAABBCAAAgAAAAARACAAAAAIAEKIAIIAQAAAAIAACABAAAAAAAAAEIBAACAAAAAQAACEAAAAACAICiIIEIAAAJAAEAEAAQBAEEAIARAAAREAREAgEBAABIABQCABAAEKgAABCAAAAARAAAIAAASCgAAIAASAAAAAABAEIAgEJRAQgIAkAIAIiACAAAAgBAAAAAAAAQgAAgAABEgACAAIAAACCAAEABAEAQAAgAAAgAAABEAABBAABIEAAAAARAAAIEABAAIEAAAKBAEAIAAAQAAgKACAAAAQoICAIAghAAIEABAAAACAAQABAAgAAQEAgAAJACACAKCQgIAAgQiABBAIAAAAAAIBAQAAAQAAAAoAAQAAAEAAQAAQhAAAQAAAAEAAAAEAQAAAgAACAAAAAAAAAAgQAAAAAAAACIAAAABAAAIgAABAQACAIIECAAAAQAAggAAAAAAQBAAAQAEIACAAAQgBAAAAAAEAAAYAAEABCAAAABQBAEAQAAAAAAQBAABAAACAAAIAAAACACAgAAUAAQACCAAAAAAAAAAAAICBAAAAAAAACIAAQAAiAAEAgQAghAAAQAAAgAAAAAAAAAAAEAAEgQIAQAAIAIAQAgAAACAAgACEBAAAABAAEAAAAAAAAAAAgAAACIAABCAAEAAABAAAAAEAAAAAAgABAAAAAgAABAAACABAABARAAAAABAIAAAAAgAAAAAAABAgAgIAAAABABAAIAAAEQIAAAAAAgAAAAIAAIABAAAAAAIAEAgAABAACAAACgACEAIQAIIgAAAAAQAAAAEEAAIAAQgiEAACAAAAAAAABAAQAAAAAACIQAgAAAYAQAAAAAAACAAABAAAAAQQBAARAACAEhAAAECIAABBAgBAiIgAABBAAQCAAAAEAAAFAACGEABAAgAAACAAAAAEBAAAAAECEAAAAAAEAAAAAAAAAAIAgAAAAAAIACAAAAABAIBACACEAAAAAAEAAIACAAAAAAAAAAAQACQAAAAAAAQAIAAgAAgEAEAAAAAEgAAAAIAAQAAACCCAAAAEAAAMABAAgAIAAEAAAAABBAAAACAgAAAAAgAACAAACACAAAQFAAIBAAAAIBAQAQQAABQAACAABABAAARAgAAAIAAEBAAAAAAiBAABAAAABAQACABACgAAgAAIgAAAAgAEAIAQAAAIAAQAAAQAgAgAIAAgAIAAAAIAAAAAAAARAAEAAAQAAAABIUAAAEQAAAAAAEAAACAAAIBEEEAAgAgAgBAAgAAAAAkAEQACAAAAAAAgAAAAAAAIAAIiAAAAgAAEIgAAAAEAAAAAAAAAAAAAAJIAACAAAAAgAAUAABAACCQAVAABAEABAAkAAJAAAIgAFAAgQAgQAAAAAAAAAAAAAEAIAAEIAAAAEACAAAQAAAAAAEgACgAAAgBAAAAAgAEAAAgCACiAAABAAEgBARAAAAAEJBQBAAIgAAAACAAgAIAQEIAQAAAgAEACCQAgBAAQAAAAABAAIQAEAAAABAABAAAAAIAAAAAIAAEAAAAAEAAQAAAAAAAgAAAAKAQAAAQBQIEICEAAAEAQAAAAAAAKAAAABAAAgAAABAABAgCAAgCAAAgAIQAACAAQAABGAAAAAAAAIEgAAAAAAAgAgSACCQAJAAQBACAAAQIEQAACCACIABAgEAAAAAQBACAACCIAABAAAQAAAAAIAAJAgAAACAEAIACEBBAAAAAAAAAEgAAAACAAAAABABCAAAgIABLBACAAAAAAAAABACAAQAAAEAAAAIAAAAAAAJAAAAAEAAAAAAAIACAAAABAAAAAQAAACAAABAAAAAAAAAAKAAAgAEIAAAAACAAACAEEQgBACIAJAAAAQgAAECAAIAIAAAAABAAAAAgAAABIQAAAAAQAAAgAACYQAgAAEAAAACAAAACBAAgACAAAAAAAAEEIAEAAAEAIAAAAABAIAAAAQAAEAAAAAARAAAAAEEACAAAAAEQgAIACAABBgIECAIAAAAABAAAIQCACBAAAgAEAIECCAAAgAAAAEAABAAIAAACGAAgACAAAECAIAACEAAACBIAAAAAACEAkAIECACAACAAIAIABAQBABACCAAEACgAAECAAAIACAAAIECAgABEAABABAAAAQAAABBAQgEIAACAAAgAgAAIAAAECgAAAEAAAAQQAAAAAAAAIAAAgAAAAAAAAAAAAAAAAgAAAQAEEBiAIAABAgABAASAQCIQAIACAAAACAQAFAAgBAAAAIAQACAAEACAJQACACAAQEAAAAQIQAQCAAAAAACIAAAAAAAAAAAAAAAoAACAgAAICAAAJAAEQAAAAIAAAAAAAAAJAAIgIBAAQAQCAKAAAEAAgAAAAAAAAAQABIACIACEQAIAAACAAgAAEAACCgIAAAAAAAAAIAAAgAIEQAAEACAAACAAgAAAgAABCAAACEABAQQAAAAgAAAAAQAgAEIAQAAkAAgAQAEIkAgEACAAAQACAiARAIAAkAAgAAAAggIAAAAAAEABAAABCAAAIEACAAIQIBAYAgAAQAAAAAAEAAAQAAAAEACAAIAAAAAgAARAACAAQAAhACEBAACUAkAggBAgIAAAQICAAACAEIAQQgAAAgAEAACAQACAAAQAAEAAAAIAAAAAIEAAAABAgAEQAIEAAAAAQEBAEQAAAACAEAIAARBAEACAAACAAAABIAQEAAAAAAAIGAAEEAACACAAAAgAAACCAAgAAQAIAAAAAAAAEIAAACAAgAEAAAAAAAAAAAEAAAAAAAAAAAAAAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAJAAAAAAAAAAgAABAAAAAASAAABAggAACAARAAkAAAAAAICAgAAAQCAAQAAAQAAAAAAGAQAAEKEgAEQAAQAgAAAAAQgCAAAEABIAAAAAAABIAECAAAAAAAAAAAAAARAABAgAwQAAAAAgEkAAAggAIAAAAAAAIQAAACAAAgAABBEAAAiAAgAAAAAEAACoAABAABAgAAAAQAAAAAABAAAAAAAAAAAEEAAAgBAAAAgAIAAAQAQAgAAACBEAEAEAAAAAAABAAABAAAAACAAAAAAACAAAAAAAAAAAAAABAAABAAAAQAAAAAAQIAAEIABABAQQQAAAAQAAACAAAAAQAkAAACAAAAACBAEAAAQAIIQAAAAEAAAAACEAAABAAAABAAAAQAAAAAAEkIAAEIAAoAAEIAAIAgAAAAgAAAAACCAAAEAAAAAAAAEBCEAAAESAQQBAAAAACAAgABAEQAAEAAAAAAAAEIAAEACEAAAAAAAAACAAAAAQAAAACQAAIAAAAgAAAgAAABAAAQAAAAAAAAAAAAACAAAAAAAAEEBBQAAAAAAAABAgAAAAAAAACACAAAAAQBAAAgAAAAAAACAEAAAAAAAAAAIAAABBACAAAAACACAEIEQBCEAAAAAAAACIBAERAAAAQAABAJACAAAACAgCCQCAAAAAAIAAAgAAAAAAAAAAAAAgAAAAAAAAACAAAAhAAAAACAABEAAACAgAAAAAAAgAAgEAAgAACIBAAAAAAAAAAgAACAAAAAAAAAIAAAAAAAAAABAAAAhAAAAAAAAAAgAhAAAAAEAAAABAAAAAAAAAAAAAIBAAAQQABAABAAAAAAAAAAAAAAIAAAAAAAACAAAAAAACAAABAIAAAAAAAAAAAQAgAAAAAQAAAAQAIAAAAAAACYAAIBEAAAAAQAAAAAAEAQIQEAACAAIAAAIAAAAgAAIAAgAAAIIAAAAQIgAAAAAAAAAgAAAAAAAQAgAAAgAAAIABAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAgAAAAAAAAAAAEAAAAAAAAAAAAABAAEBAIAAAAAgABACAAAAAAEAAAgAAAAAAAAAIAAAAAEACAAAAARAAAhAAAgAgACAAAACAAAAAAAAIAAAAAAAAgEAAAAAAAAAAEAAAECAAAAAIRAABAAAYAAAQAAAAAQAAAAIAAAAIAAAQAAAAAAAAAAAoAEAAAAQAACAAEAAAgAAAKkgAAAACAAAAABAhAAAAgQAAAABAAAAAAAAACAAAEAAAgAkEAIAAADAAAACABBAAACEEBABAAAAgAAAAAAAARAAEBAEAAAgIAAAEAAAAAAAAAAAAAAAAAAAAAAACAAAACAAEAAEBAAAAIAgAgCBIAAEAAAASAIAAAABAAAAQEAAAIAAAAAAAAAIAAACAAAhAIAAAAIEAAAgAACAAAAAAAAAAAgAAgABAAAAAAAABABACAECAACCAAIAAAAAACAAAAARCCAAAAAAAAAEAAAAAEAAAAAAEAAACAQAAEAAAAAAEIAAAAhIAAQEBAAAQABABEAQAAAQQAAABAAEAAAAAAAAACAACAAgAAAABAAAAABAQABAAAAAIAABAAAIAACRAIAAEAEACAAEIQQEACBgAAEEAAAARIACAgAAAAAAAAAAAAAQAAAAEAAAABAAAAABAAAAAAAAABACAAAAAAAIAAAAAAAAAAAAAACACAIAQAAAAAAQABAAAAIAAAAACACAAAgAAAAAAgABIAAAAAAAAAgAIAAAAAAIAAEACAAgAACAAAACAAAACMAAAAAAAAAAAAAAAAAAAIAAgBAAAAABIAAAAQAQAAAAAAAAAAAACICAQAAAQAAAAAAAAAIACAAAAQEAAQAUBAAAAAAEBEAIAAQEgAIAAkAQAQAAAAAQEAAIBAAAhAEQAAAACEBAJAQAQAAAAAgAABAAEAAAQBACAgAAACAAAEQAIgAAgAQAAAAIAAAAQCQAgiQAAAAgBAAABQAEAAShBAAhAAARAAAAAAAAAQEQAAAICAAARAIAEAAAgAAAAAAAAAIAAABAABAAAAAAAQAAAAABAgAAAAAAEAAACEAEAAAAAAAAQAAIAAAAkAEAAAAAAAEAAQgAQAAAgAAIgAAAAAAAgAAAAAAAIAACAAAAAgAIAAAAAAAAABAAAAAAAQAAAgAAAAAAAAIIAAAAAAAAAAEACAAAKAAAAAAAAAAAAgAACAAAAAAAAAAAAAAAAAAAAAAQCCAAAAAAAAAABCAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAAAAIAAAAABAAAAAIAAAABAAAAAAAAAgAgAAAAEAAAAAAAAAACIAAAAgAAAAQAAAAgEAAAAAgAAAAAAAIAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAIAAAAAAAAAAAAIEAAAAEEAAAEEgAACAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAQAAAASAEAAASAAIEggAAAEAAEQAAAAAAIAAAgACAABCAAACABACQACABAAkAEgAQIAQAAAAAAAAAAAAAAABAEAAAAgAAAAAAAAAEAIAABAEAAAAAASEABAAAABAAAABAAAEgAAQABAACAAAAAAABABAAIQAEAAACAAACAAAAIAAAACBBAAAAQEBAAABCCCAIAAAAAAAAAkQAgEAAACAACAAAAIAAAAAAAIAAAgQAAAAABAAAAAAAAACBAAAACBAAAAAAAAAAABCAAABAQABAACAEAAAAAAoAAQAAACIAgBAAAAIAQAAAAAAAQABAAEIIAQgAEEAAAAAAAAAAIBAAEBAAAAEAQABIABACACAABEBAAAAIQAAAAAAIAAAAgQAAAAAEAAEAAgQAASAEQAABAAAAEABAAAAgAEAAAAAEAAAAAkIAABAAAAAAAAAgAAJAAIAAAIQACAQIAEECAAIAhBAACIAACAAQAEIAAQAAAAACAAQACAACEAAACUAIAAAEQACAAAIACEJCAAAgAAEABIAAAAAAAAAAAAAAACAAAAABQAAIAAABIAAIgCAgAEAAhIAgAgAAAQAABAAgAIAAEAQAAgAQIAAAAAgAEARAAAAAAAEAgAAAACACAAAAAQAAJAACAAIAAAQAAAIAABAAIABAAEhAAAQAIABCAEAAAAAAEQIAABAAEAAEgAAAIAAAAAEABAgBAJAAAQBAAAIAAAAAAAAEAAABAAAiAABBEAAQAAAAAgIAAIAAAIQACAAAAAAAAAgAAAAAAEAAAAIAAAAIAAIQAABABAAIAAAAEIAAAQhEAiAggAAFAAgAICAAAAIAAAAAAAhAAAAAAgAAAAgAIBAAAgQBAiAAAAAABIBAABAAIgAAAAEAAAAAQAAAgAAAEAgAQAAAAAAAAAIAAAAEACAACAQAAgABAAACAQAAAAQAgAAAAAAAQAAQAIEAhAAAQAAAAEAgBCIACAAAAAAKAAEAAAAAEAQAAARAgBAAEAAAAAAAAQAEAAABgAAAAgAIEAQAAAgAAAAAAAAEAEAAAiACFEAEBABABAAIAIAIAgAAAgACAAQAAAAIgAAAAAQoQAEAAAAYAAAAAAACAAAABABAAAIAAAAAAAAAAAAgCABABAAAAABAAEAAgEAgAgBCAAAAggAAAAQAAgAIAYBAgAARIIAIIAACAAEhAAACBIIAICAAAQABAQAAIQCACCAAAAJAQAgAgBAACAAACAAIAAgCAAAEAAEQQAAQQAAAAEAAIEAAAoiAAAAAQAAgIAAgAIIQAgAgAAEAIAAAAAAAAAAAQAAEAAAAAAAAAlAAAAAAAABAAAAAAAIAAAAAABAAAAABAEAAAAAAAAAAAAAAAAAAAAgAAAAAAAAAEAQEAAAAAAAEBAAAAEAAAAAAgAAIAAAQAAAAAAAAgAAAAQAAAAAAAAAgAAAAICAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgBAAEAAAAIAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAQAAAAAAEAAAAAAAAABAAABAiAAAEEAAAEAQAAAAAAEIAAASAAAAAAEAARAAAAgAAAiAAAAKAAABAAACAAAAAAAAQAgBQAACAEAAAACACABEgAAAAAIAAAAAAAAAABAgAAAAAAAAAAAAAAAAQAgAAADAhIBAAQgREBECAgAAAAiACAggCABAAAAAAECgBAAgQgAAIACAABAAEAQAAAQCAACAIAEAAAAUAAAgAAAAgAQAUAACAAAEkAAQEIAEEAABEAEgAAAAAAAAgAAAAgAAAIAIABACAAAAAAAAAAAAAAEAECAAAAAAABAAAABAAAAQAAABAABBAAAEAABAIAIAABCEAAAAAAAAEEQAAAAAIgAEAAAABAkQAIgACAQACAAAAABAABAAAgAAAAAQAgEAAABAACAAAAIAIAAAgCBAAAAAgIAAAACAAAAAAAAAIgAAQQAAAAAAABQAQBAAAAAAABQAAAAAQAIABAAAAIAAAkAAgAAAAAgBAgAABAAABBAAAAEBAAAAgQAAAAAAAIAAAAAAAIBAAAAAAAgAAAACAAAAACAEAAAIAAAEEAAQAIAAAAAAAEAAAAAgAAAAAgAAAARAAAAAAAIAAAABAAAAAEEAAAAgBAAApAAAiAACAAUBAhAIEACAoAAAAEAAACAAAAAAAAAAgABAAABAQEAAAAEABAAAQAIIKAEQgAACIIAAAQQAEkgiUgAAAABCAQAAiAAAEAIAIEQAAIEAgiCAACAAAABQAAIAAABAIAAAAAgAAAAAEAQAAAQAAACAEAAAgABAAgAREAASABEAAAQIAAgABAAAAAAAAAAAAAgAAAAAIAAAAAAQAFCAAAAAAAABAQAAAAAAAAQCBAAAACBAAAAAAAAAAAgIAAAAAAAAQAAACAAAAABAAAQAgAAQBAAQIBAAAAAAABAEAAAAAAIAAACAAAAIAAAAAABIIAABAECBAAIAAAgAAAECAAAAAEAAQAQAAAAAMAAAAAAEAAAAAAAAACAIAAAAAAAAAACAEAAgQAQAgAAAAQAACQAAAQQAAAAhAAAgAAAAAAgAAgBAAAAAAQQAAgABAAAAAAAAAAABABAAAAEAAABAAAAAAAAAUIIAAgAAAABAAKAAAAAAAgRAABAAAACAAAAAACBAAAAAAAAAAAAAACEACAAAAAAAACQAAABAAAAAAAgAAACAAkACMAAAAAAAAgAABBAAAAAAACABAAACAAAAAAgAAAEBAAAEAAAEgAIIAAAIQAAAAAAAAAEAAAAQAQAAAAAAAAAABAAABBEAAAAAABEAIAAQAJBAAAAggAABAGAAAAAAEAQAEJAAgAQBACAAAIAABAAAAAEAAAIAEAAgAAgCAAAAAQgAAIAQBAICCIAIAAABQAAAAACAIAAAAABABAIIAAEAQQAABCEAABBQAGAEAhAgAAABAACQgBACAAQIAAAAAAAAEAEAAgIAAQAABAQAAAAAAAAAAAAAAAABAAAAAAAAAAAAAFAQAQAAAAAAAAAAQAAAgAAEABAAgACAAAAAAAAAAAAAAAAIAAAEIAAAAgAAAAAAAAAAAAAAAAACAAAgAAAAQAAAAAAAQAAIBAAAAIAAQAAAQIAAAAAIAAAAAAAAAAAAAAAAAAQCAAAAACACAAAAgAAABABIAEAAAAAAAAAAAAAAQAAAAAAIAACAIAAAAAAAAAAAAAAAAAAAAAACAAAAAAhAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACBQAAEAAYAQEAABEAAAAEAAQIAAEQAAAEAAAAAAAgAAVAAAAAIIAAAQBABAAAQEAIAgAAACgAAEABAAAkABAAAAhAAAEAAAAgAIgBAEAJAAIIgEABFAAgACAAAEAQAAAEACAAIACAAQAAIAEQAEgAAAAAgAAEgARAAJAEAAAICAgJAAIAAQARABAAIIAAAAAAgAAICAAgAQAACAAAAAAAAAAAAAAAEAiQACAACAAFAABAgACAAJACBAggAAAAAECAAAEAEAAAAAAAIAAgACABQAAAEAEAASCEhAACkAgAAAAACAAAAAQAAAAAAAhAAAABAAQAAAAAAAAAEAEEIAACEQAAAAAAACBAACAQAAEIAAAAABAABAgAAEAAQAQCRSAAAABAAQACAAAAEAAAAEQARAAAIgAAAAChAQQEACAARAgBAQAAFAAASAAIAAAAlAAgEAgAABCCIAAIIAEACAACEBBAQCAAAAQQAABAABAAAAQAIUAAACAQggAAAAAABAAAAAgAAIgAIQAAAAAAAAAAAAAYEAAIAAAUAAAAAAAACAAABAAAAQAEAEAAEQAABAAAAAAAAAABAAIAAAAAAAAAAAAAAAAAAAAAAAAAASAAAAAAAAAAiAQAAAAAAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAAAIAAAAgAAAAAAAAAAAAAAAEAAAAAAQAAAAAAQCAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAIAAAAAAAAAAgAAAAAIAIAAEACAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAgCAAAEQQAgCIgAAoAAAAAABAAAAAAAAAAAAAAEBAEAAAAAAAAAAAAAAIAAgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAgAAAAAAAAEBAAAQQAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAIAAARAAAAAAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAABAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAEAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAEAAAIAQAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAA=";
  var PROCLITIC = "IYAACJClREAAACVhpQhJCgCpEEgQAAMmIhgQYYACiRwAAinGKmACUmgSAMAiAEpIpBVAJGABCJBJANSBgAIEYBEmNSYKkUSKhAAiSQOAfYrlrAoLHyCACIhIAAU1BRBAJKFEghAKkARFCEkFBpIVgAgBEzwIkyOVQrMiSTCAmMAonQAIJIAQEgBIIAII4KTQCGAkKoWCAaAgEAOgQExgxgRAAGBBAQHqFSgIBAJH6AAEBYxEhiFUMIECYRABwKRClgRIUIIZERAgJA0BCgUjOX6GAkAgABBIEA1QZKNUQkIGAA0gQAlAAEAOAiEDAACNQBWQAABgkQRBAgECCEKEFgiimBpAAERDBCBACGADiIBIYiQQh8QFBKZAQYDGAoGGAJEITSgBCMgMkhCAYOIzgJUVhTBoDR5AQIEkAECBiAgEFCQGJCQRSghVAhAkhYggQMKUhKRAU8CGDoYCMnPAgCFCmACEIJxgMCABYEMCIxQXoBigALRQCQpACAcKAKAkRAAGWIsCAAMIBR5iCGDswa0mQwD84sJIAABHCBAoAAQQiCBNAGYMgqpQBB4BC1RxAkCBInHCgAsREQQSEdAUoQUqRSFK6CIQIlCJhECggKgIRgAiLAKCFAKGgEQkREpFQJBQo7ACCggJBAAWAAEhIkQQMwgAEQZAgBEAgC8KjUYLAHFBBAgLAxQQhCMkGGpICKEQgrgEEQWIcSkyQUoCRaIUgBXEhFkACEIUqUABiNLMJERoSQpIGJcQaoAdwYTAkiQTOCEAAgQEBgAUEUEFSAZBKxUkQQGkSABiIEIEwDQAWADAIAZ0EKQCiCEDIARGwpRgSNAAoDQolkxYAA6AhAWAkhAAgAoARYBQESYAejEAAgAAAESSSRABCACAJA0oQACYCAABEEAFAIqEIMChjQJCICVxIEIoMQFQwhBwDCRCQAZVYxBiECQAQIjCRgIEBClMClCAKhIQkFkokgiAgJghIxEANGJAggBwACGp1kSKSMpEAloCIQ+UgAQgAuFOAKAUQwmAAAAAFIJCCAEwAAEAIRIbSQQQFEwYG4IEoBQsPmACIABUlE1ViioZcAAgSECQCAGIJAARkQASQAJAJAAISAqyYAEWEEAIAtU0KgEgAAIEFFAOlAQEIA8MDhAgAAJYDIqA2gMhVa0FxjBMMQIAjsoCFAEQJJxUgECgiADxCSSUEiBUQEUkgMUKFIFVABEVWUEgEgAAQiSCRACBCAcKklDKRAgRYRKJhIQQoRMYEQiNic+AhQRAFIABAQYAggUqA4iCAOAICCLgBhGggAoIUAEACjUA0hTIghLBSQWDAiUCMEYCmqMEAUAykUoBQHaSqIAQAAJMAAAQBLQIEEEskMAAVRYEAYMQNiCQAEWUAEQsIYUlAQ4hEAhI4CsghEhEICigAgAiUkQQFChUAkoRCQAhQFEJIgEITCCiIQWAEAgQiAAIhCgAEgAaAAo6gUQkDOkUQAuqJIBAKagAYCMAABAqA6AoFINAABAmiAwYJASXJhKgCABEICQoCwKQBN5EICI5AUKFZIAEWCg4CFFBBkJD4DKBkpIMsINFIKAB2RIhYACg5AQQABAEQIwmEgLgAJAYg2SAIHEEiEICdYJIkjlaGALCTQAFAEGESANKVUGEAAKqgASqgAQiQkBAkADJICEKUDYACREFQCIgNOgiBAkqRAAwfCUFjAkBIIBBVEKAAIFiRWpAZDiUEAACCAiKCQASIiKQYAJAEJnMAkQEAFWdLgA0mNClYlFAhOCAKIAgEABIDgCIboCmiXcGSCBEAKMGAAIMgAdASgQAYTKGAAIFIAIQhACUSIwACRCDgkAEIaBDWNBiAEABAGEbkgEPDIQOAGGEBAyJQQYwBhAEgFSAUACoQAgIgAAUbUhRAFGGIAJGRIyAAAkkJOgAgEAYBaRQAZoICEBaSUCApCkKIoGwhCIJIiIHYAFEJAIQY0SAAwAASjASRAADESICAJJFJVTACAGEJCtAQAUBkwoEAIgABRCAAJCIQCmGiBgCgEAQgQIFjBpAYHgmEAZEAUAwYKGAkmARkRIIAJOOFBAoTYLihkBEAtFIRAYOIAZoCBoigUPoCwDAYwCoADwAECygICEBBQQgKQAQgMKbABkQBICAwx7AdIAAEEQBEjmGyCowhgDViEEgwoSAoeQAJeoAkfxPEMGCQGwIQDwggLQxgAAQPQQUGTAxqWQKASKPAUBFKBGDDBRAAJAK2ABkDLD6QRSglAkGUoCIgMImAKQJgHIyAJAcoiESQ6ABDEHVAABSBSHSI0GICMQAhUBMJEAgIIEwAhAAI0MoKlCygACUIQEUAIyAIAGgCgANwCIghEgIRBLAkTFBAEgAEESRAMEABEQACCABhAYEVE5IGACJBQCYKADMKAAiaCGpUAAFRYdkSRL+1yZJhDg8kSSFSiAmIxhJAhQUEQJCAgIgQiCIBJACEEAwVBYABApBAWAiCFCGiGYJFogiMCDABBIRJjEkCABJAACGAAOalYQgKAZSAQRiaAKCEMAAICAAqAAQUACIAgJIEDmISAlkAgDIjEAB0gAwEERICQASUAIcAsgotQACRgaFMQIUgQBAoIR0IABbIAUEiGAEAApEAIEqkIIAIADAAAAABIYiKAg4IgigAYIAIIJ5tHYGBghmAAAAFAEA3YAICChAGEEAIgyCQA1AAIQsiEUAQcQEoIQAgBEOwQEhIUUZAkAUAkgYwAIIAFCyNEQAjBMABAQJEEIAEECIIEEASFGQCkFz0ACpQAAIECaQlBBRIQTgJCAIAERIAFCBAACAIMEJGSJAJAwwIAAACJuUIFIAyICIMEAwGeAYAMIkAAACGCIBZgMxCAWZCEgEEEABMgIBAIAAFqYgkEBAhBkJBVAUgAJBAFxGnARMAhEmQBBIRIAApAiKABARSZAqAFgiP4+PHhAKcJUhAAMAIKMQICDVCEAEAgECkQgBEiAEkUEaUTAKRiDIArG5CakyAAxIQJtpACREBlKBmQwCTSIUCCkEhAUHBAEjMgFAADSgAQV0MEECLhMnoSJQFgAAUAIDICBQKAECIwAIISAgAWBRAiHAAiIw1DcaKJiwBCZAApMAoAAJzQIRJISAACASAICBAgAAQGgUgQJAXggAigAwhBSAEuYAVGBQIAlBg0ZIzBCALTEAIiDhKEAAAAAAAARAmEYAIPCwgAgCjBACBsEDAREEQNQkSVQMggYAgKgIABpRBUikiGwQAGhHQWACOSiCAhgACAgBEigIYKgQgAAOAENAAuiKAgkC0KQBAQIAgACAAEAEpUXBSIBEUgAIoCzEkAAICACtMKAAEIIAQQIAAKZQhQEAnAkIQAC4CghBgQCgjRAFKYQAQKCAAwB3JAQIABkUMAAGRCBhAAgiYcUECIBCEwgkASgABVUkKCqOhCCAADBICBCgERAlWAyhCQEKAgBAAQDQBGGBACoOAQYQljBsAAFCgAAmQDaCkiAPAQBIwKEoAYEYEgYGAuGCUFSIiEQqAkFAgRmFJhgIIIkhioFI7jwTKHEEoDSBCBRmgmgABIgACuJQGBlApCRBgJOBnQAUDASaBhAgEEWIEwBoAFXACUAkEApkhQEUIOEZAhKrANAsiR4AIMHDCQsBBZAERRFFBAwJABBKBIAiSAlEAtCCnAAaACCJBoLEECACACAkBZWOBgADDCrFGKNADhArGAgAQyDQAIAgAAgoiAQGpHBIIgJUCQCAA6WUICCBBAknDAAJJADgcsI4AAYuBUAQBGJhBKBgMEwFE2EBgHBkgAAJmeEAJAilSiSAQGpCAaYSAMIGUzABIQAPwEoBUI4SlgABAQTKohECEVhABEIIBUIUISsFhe0wQKClDCEUkAkFEgIY2kKhmJJoEABBICLASE5UIABGohNAACSGECBgiAwESA9EcAAIQACAAAERCAoJkIAQAgQAnISCR6EEImgCUKNQsSIIghAiAVgLCUAEiHiqIAQIIqCDQJYIAKVKBQkCFgK4SAgEoRQBEcAqAqQFBMYQOgCAQAJfgokhCJEAFAmAAIEEAC4MAIVAAAhJAGAQWAQwI8OAjQEABCIJQCiEBEiACABJIAAQxIQIDwIaE4mSYFywIosBiDYMKQYNAQZIIYoYABDgKCWM2gRQIQLBQOBqQiLoE/EB4ABAAEUGAESYCBgogX44MABXZgxTBSAgBMBKIhMkBhyKmHCBEGAAQohIUgciIwCUBIcgCQQvQSoMBJEQLwQgjgASwCBBQACQiAAQJDhGkVgCGCCBIbEgBIhFAxACABQBAIcBUCjHKZKYSUgIAAgggBEAIMDB4DIDMIsxICIooQRCSAeFAQAkQAlAAEIBiiiEwABRGKRAAgAJEUiFGABIAIAIQAoQQAARICAAAAKAtCigEiQYDuyAIAIgkWQCQghBEWgDkAAEBAAAoAEBQqCAEAmGEMgQIACA4EZIFAkEAAMxCAZQphBkBIQJACDEggmBEEAMkRKhAAAAASAAmABAAUIALACZEDK2BRGIQABRACiBgIQJoCBIAAAqAhLagkNDBMEAcx1AEiEAERECECARAEIhghCIBECgwgARCAAAIEFgKYAKEI4yAG4JIE9ACCGMTiIIApApQMqCIaCRLBUUAglgMBUAEkknGCQAEAhChAIQEAFAEgBFAZgQQEABQCCEFAEVWVohALVkRAAAGQChAAECRAEKERGBgECAKUBBCKlgACDACNAUAkIgRAAJWQoQAhAAoAEKBIEAQAF4EAQAAQhQAEBkARREgCJRgBA0QDQQIKAIgNKBAiAFAQGCQpLKBAEAIIkqlSABIAZAWAMVAQBCBggAAAFEYNFACAQQCIoiQEiRCiFAAgQUAAAMACSIKDQDCCkgIgAjRIEA9EAhQCAEBEAIFxGABUgYDACcAMAgQAwQySBHQCQAgACIACApAEAMAJgmICQAEiFFBJMxCSUCwBIAiCDAQEnApgQBJRAQQBhRaCSyJKEBIsBBAABBaYlAiQKKD0jGCgBAiBBYgJFEEghRhgiQAASAcHgyIrFBS4Cok5BCBdWIEKBEhDCBCoAOJhQBAkAAE0wAgCEAiLKQVAARwwAEWYAgAQRAAAQAJyYBBQAAEQQIkAYYECGABAg1wgBIACgAQABQBgIEQADAxCAMkAYAFJBIpSsDkhU8AASIgyAJAFQAYAwQiACyAABYIQClACighEgEoAxQAkBAEoWCCADAAABBCIOQKsRIEBQRAEACMgAItAVgEAIMiAJGwYIACYQABASBQCwAhQFCAIKQgaA0wJCkABAAFQGAQAKCBCEIOQgCBEogkQFgkaUAKwhGMKFSARAgJQHNQwBi6gCmaSIJFjUIPQRQEJIBgUYAYkWiktBSAAFKSAnFCeKAEohEQRcIAAQlyAKEAigiEoCEAABlBGgQhCQTMgAgJBKAUgQIhS0VmIAEEBMCSiADgoDIACIIHUkChkkAqCCNIQrgACMdAJoAABMIKFVDojKSQhoICQ1UAAAYiysKAIEEcIGLJUgCBIAIlCQQCCUAghZCiADBGJdbGwIKGEAVEFAQQAGRSJA4AgSgEEBAgrkkCQA4ARIAD4EArBBQIAIMeCAoMIIEhAOkBNNBSuwtEggIJECxACBgQAWEAE0AEFAJUAFAAiEQgIAYAgKAoACIP0UCBFQAKEnAw7GFEiTIbEAISBoChgVAoSUgIQCQAVEWCoh+RAUk7MH2YgUsIiIFZwgBRQEhkAQICoQIQAgBBAABAUjIQJAAIgAEgJCIKQAUhCBAERIgmAEQRkBoQAQkIHBGgABQKABoIQwkgGMwQQBtAzFJBAiAJIkgBE2EEkwSxoWBTUBMhAUoEACxCAIIJAiKMUQgqhAAISIEEBCNjAAEbAAAKwbUUoyRoAAFKCEJAGIIBCTAiB4nY4QACgAAB5JIhCikAIGIAJQigxBQoQCAeQAEhACFQFNEEAAHgIAQICQALCZWEIDVKAoKABKgQIIQKBSRAAJQAGwg2qwzAQgCEEgBAEEkEAl5sFERkIIEiVJTicgIBghaQhAoBQ4QEbICEYAEJAhQzZAQVCygAiaIQEkgCApMBUIwxCjGIEAAAEFgSBggQZCFASESJACKAKCJAoCABHAYACEgyiBACECBAAAiiksxMIYaAoQgIXYOyBChAEIQQIAwVGQCmEmIClkCCSkFgCIEWiBkSBAcwgEUAUGDASARpgIhCWIgGAEFAAEAgIAkqSIYoFEAwRAASRAmApowiVDFQgQABS4AaaNQFAlKCILADCAgwBhAAMEIEIFYiCAAFCgiRoAQgCqVEkkBABWxBSASAgRBICyEIBQgQgShtBACDMEEBEq0pAwhgAAQAo04ENlBFRARSgBQAQgMhEAdiKgghEZMBCIoGVFAhYCIqEGICSYEmyRChIAAhLkSFYBEBE0gLAEEIQmABAFEQAgACAJKQQIUACiEUCAAAgEJIlDASKDEQI1MCAEIQEIABAgQJGUAALEAAIAoCJgAABAFgghSAgQAhICAVqBCAgAFCgAhBQBASsgQQQgoQRBBACHEZEeUACKDAAYlgpYTQAIouJBiCEAEABSOIwoAAtSMGBggSKACKBQAAhDAgAyiIaSgmRFIaBCQHAEBILKAQcESIAARQIoS7BQCyIUASgEgAoICggEUCkG4ABgpjAEQAgKACChUgFABSTcBEEgQREoTJDAgCCQNsCAFW2ACgxCAAGjBQEEEAgApjyAIKgUwBxgAADgiEgAUAAJAZGIQRhGTVgiIQsCREFwIIECBAAQghBJFiQhQAC4UDAUDEMEBNSQgEiTRjQBSUAAAQDCYKQWqAjMAAIADRMiwHBiBAgACAgIDAiCARCCwAWhQVYhSBBQFIlg1wlEUBZAWJAqKVEyQyEQlAbBQMZQRBGUDJ4AkCGJIASACEDAADkAgEAQrIIgAISAgAwIyEYMIABhAABBQADCAg1IEEiADgkFEHAqCKwAGUACABJMyhAEECAQAMBCEFIFLxwgFYxCSIICEQQQUyAACkYAAIAMEyBpcyahlAAThEUIDWBmWSQQTY4FcCh+CEALASUDeQJdY0CDqAjAkAEBAQBIIEEAADSAAsAiQIgASgwEAQEgjKEABEAB0AJQgSBhEQhAEFSKC5EAMCICAUCAAAByDCOgBAIj8iQwACSAGgIAAMCEQETMU1CUBDYCiJsogIhsRRAQgAqSAKEVCaoGiIQCgIgTCDoIAnRSumkRRMDGCIyJGIFUBQYAACVEJeAUBAKTQEyBKSolIECECASAQKSBiIAswiEgJAEAAgdoEgCAgGEADBAQCKGARCAAUUVMAoQqQSAsAAgAkgYAghJh8jIJPiCaEIACQCGhQOAWBQKIgBAsEBMECQIJQCFiARqgNAAGQBo1TmyCFIAkNEpACQCkRwEIGCIIAgBAAYMRFYyAZkZVoA4A0QpkAqAmgIEAEUaA4CFIAAwhBQYkBAEAQUZIAAgaCQgBPCAIACABEAAIOyDAwKGABEIiglAAjRVSAQAWIgSAGImCBMkQGOCuCBAgVAGGJAYiOQEgIYzAABg4I/KEACAmxcgAYiYhGgYkAAAAAgIaAJCABBCEIiAIhGAkAEAIkB4iGUGBIlAGkCAAAogExWBkACAETELEghABABDqgMSgAIAAMk80UIFQkAShhDChSAShEAEKQAClhSAkEzEBEAAAAAABIgAQcAHDNAAQQAESQDTCZIgWqUgGREQEhCASIABoQYFxAA4AA0AAKAUCgSKUgUEoCIAJMEFAGQwCAQAUobICrDEARggWbi0oAQAAIBAAAIAAKgKQEhIkyFDKBpKAJFCIAEHwwgFUpIEWBQKgBwFAEAgsimBAVoiQYyVBCRAEAoAJQBACMEgBAScIoABAiSEwCCAZBgBhEkKEoRWAMKQMQDZSgU0KIRFEJAIGQQF9uCgRCUwowSjAYAAiooKyIoIcwBAS1AyAjCMWkglGAIA1AmQIoIAJqDIBRQJAGQEQ0eQAA6BgFBGkAACc0IAAGFI2FUYAgDQAkQISQARKMAoQ0AMQiJBAqABoAo4yQDIEQBUIJAAAhqYZBUhQCAgCgAAJKCCCjgYqEAYJEQAEUCAAgAUAIOEMqIEGQcQCAiQDFqIBoKRNEFJMQTAAAhQBgIACAFECUEwbEnEAAggIIAkQtCCAgCgCJACAJEBTAAALihiuBEpaSBBAAGCQMgGMQAMgCAAoABgAgAgAiAICgEQAhQQBEEUUhAMDDBCBQgIWABAwspIDCIgKJAIgJDQBAQmqhLAAcCAgCahqCpJAsEwZIYJBNQuCCQiQTCCSgAIAHkiFJIUECBAG4BBCAAAKADAkCxAIAAACkACASYiAgEACABCIACEEAEgTgUhJQRCkQxBiYUjghRAgBOAUiCZAiAogEJQAIKAOQEQIogEIA0BIWAKEBBCCCgASAUGQECkABAAHZoIhkIRIJBbEAAAIAENJSQUgGoGAIEIQRAAAAKAQgSEDFFYgIIhggaKYBQMAQgAyQCAAUQEIEAMhUUgnVLKYSBgrBiBIVLEEI1JokgACKUwgAAAQAkEoGVZgAAgsAMM0CbIyUIqgICIAIAKBBcIkAQEIRCYvLpGfSECkZgEgAkAyMgcBECJS2iLEEKgAlAAIAR8GOU7FBAjCgAgAJmLCFmASGCMGEQIENCBIgMBUQECUECCAAzKIQgKIZAA0gFAspchHFQUQBiCixWJyDhTGwMICoIGGEAKIEClMAIbCASABAG1RhAqBYjEhEBAIAgMAIIIACBEoJCNIUOAIUCgUEGACFFBEowAAARAIkBiSCFGggIARgNCBBlASBoYCQYIgAAQjWIkMqCBOyImAAAghwAmQAJAhEYlApAAChisIQIIwQQSAAIAFAFBQRBEDBJIoKEAhAFCiCBAAABAADCAEAAAEBgNgIQoAQwFBENJAQWQATQhBQJAEGBYgAEVRkACAABGBIACAFEgRIhhAIJkJkGEGKIADCTsQAkBRIMiSBBBxQCFgCBAABQFQITCAgREACBECgIEqAjQCRZABERAQEdQIESywBkpDDIDQkoYpQQMD/v0k1RGQUoaAIAkAACAgwDJAKoDAMBpw1ZBkADAMhUIUQCEAiICKgCUEkgQCAIFtQSHAhAIAEVFIEIEAQTibhAIqIDECAAiCAAQEoDAQkAkTLAKcgj6FIBCSSgAEkgqSCEIAQAAKCBEQEYAIOSaIJCiA8iAAQABQI0xgGRYGgUMGEUEgQAEDGCAVAQBKAAAwERENAoNAEACIEQEK4EAABVCxoqEBTBABxlBAAUNRAAQCCBIQgQkGKQACDAEFCFIiiQxmlAAkMAKSVAAChQgBRFIJUkUICimIEgSQRQGQEQEBCIkGUUACIGUBgMQQIsJqsSqAAGihwEIARqQkAKEJBQBigNQAwBQIgCoYIAKADElABAQAQCABIAExCAIWhFAhEQiACQpIEhEJACpkA0IMMBuABBAADZgAIADQECCIMqAQQEAABIBgpjASAMqQhhIgYGNIghQhAAQFAACiRAACBEAKAIAEBQEIAIFApVVIghSIg7EoCmECAWBAwhIBBAC2qyIICCIEEACMCKhQJIAwiAgEABYQRFIKKSQAigBARCCCiwoAJUVIAArBQEESIAGlEAAEkYkBFkkgGirICsgAIADoQskBgVBbHJIECRQg5BAgUASYFpkJwIZgEQQZBRokAQ5BsBeKSKkYTAzICAhMCUAgRAAAAyALALECBJEAAnKoABNAClaKIQIm6DcgEkMjAgIJQBkgA6QQ4gokM0hZgcbEdIJOUFg5BA1EcaQABMigUABAQYABIACAoFghQAIgKCAEDSwABA4BJAgIAABAAQ5QAYAAAgojKAEMBALAQAAkIAEEgQAMAFICAIMiQQhAAQAAAQBAEDIYBAAACkiEMEARBAQCAQiBAMLAjIChoMhkSBkAgAIAg4JYEIQQMAJJEgAGQAAoaDIwpAIAAQQQUKAYAABkgAASAAgIo8ASAEYGQBUCiwoRQSQQgqjehAjCAIAASQENFIIFaAAQAQIDkNwEgPXBFiKEoIIDQQVADI6QAgABIIECABGkQQABIC+Ig4xSgIASAGBQAlBQAEAQAIQA4MYCQCYMABEAgARGIlQQBQEAEChXxLACRCBkYBgyIogAARAAQA4WAEmHhDQRwKISsQIQIgIoIABRBWhBACQAgAQBSSJgKACsIIACAEApICBQglAqDKmEKCKAEKabQCgACQJZAKgDoMCgYhlAgdEAIGQoCAbRKAYAFgqQRSUGAcwBRoAJEqcVGAYhQhABCBYgAQAMUAgJFkoQQhCHnA8UThAgAAACCDAgQQomQDAKi0MA2BJEBBAqQAhqhKcIJgACIEAAICUQCaoCADClAkqAEkhACoghKUhFKjQAgAggoiJfCWIgCQoGDGAFCBEhgkKBUQAsBAAGIABCkFCQpE1MkoMQQRFIGhRAYSpBILDG0JIgGIgBJSjIEIICAAAUyAiKmgMAkCRkMFAAGASjCQAQICAEEQZEwyBBOMQkgqhwETiEIARgYAANEAIBAoAoZUABRsAAAECIEGykDGbQJkAIAoYEMfAEgGQoBJoqBQAIACUAh6gCBAFAFb0QSh8KIASAIEIbIKJEAQIqCFgIKCkJBSMpSAIsKVAIAAIABFBABQIEAQAiQQE0ORgAXExMABAGCDhDIYABAAEAkAAACREcAAZQA8EINjARGApAFBEEgVECZRsAkFCyEkwgAAGAACOEBisgpIDICgXEgAAIAhAwCAAikgIAJAkDHlNAIiUTEADALACAEIICIaAEBUBAZIA4EwIGBBGSEIQMSIIUGAqAYBBCAihAgAAARJQBHKMEgAMgAZASAgEIEOwo0BREAJSACAILAEmEGADYAAakMCgCBoEYgIZAilEDaECWgTggCSIggkGkACpQAEMQICSmAACgKZASfQQQAVtKAYAAAcQVIUCgA9EgYIggCBUFZKrCEQqSoAGRQEoDIKCBBF+TKwL8AFEUEFxRECBCR5EolgACEAAIgKAARCYQAkSTAogkMIghQQoGCCAlSQAAglC5hgEQAiyEACEByGEQAAwBdBAAWgKABxhCAIRmYUAioAQkAECAFCQAKwADYAICEBADjAIYMACDAEhAIQEgATglMWMUJeoUESApAABIEYZAEgAABAiQ0iYLgRBQgwEIZIoZaAIEBoBxVbAQAAEAQAJCckSoACLIQLIqAAAIGgUTQcQoAjIiKBPQKRAQiAAh1pCAAgwZDhQIpACBAAKCEAqsKyAFKBEACYA1CIAADAAIgSiEQQkCAAJAh9mhBAcAxBAABABQwBEAEEqQBgMI4EAgCQFQkJQQIQQhFiIAiIDIjREYsYAmAAOsUWQIkAAAAakwJopJkhgQAZIaBAgDwgE6wDAJE5KihmaAAAQiFAGCchIIAwCtoSjJgEBSAwAgDwoAgJAgYAyzSCAo+IBIhCAQIIAEoGCASAsGBgIACChACkoQQQAA4KFEEgoAqChESGAIhKhhASAQIAAohAqAEACAA8NQQACAikQDhghEkMmLSwAcCQCJhMiDKITM7AIQ2SIAAYwAHIQDAADUEkIOFgAhFIQVAMEwjbYDLQIgMQNVAAAGAUAEtZDYcQ8YCp2CACAHDPAEoBEACAGCsoICTQOIJFCIwBoAAhAggCIC8pCAEugfIVCAyQQwQOAFIqgUAJQIQgQDADUAAQFCAwQBgAQiASAAIgiBYggSZAFBBKBAA7gCZQRAWCQRSkcAMARBUaIYoBAQAQCIgUQACATFUAgRAkAAIAACAiAFiQQJilUA5CIYQEawIL6CgQREVQCgAggAgoQAygZmASkACAxEAVYpxAAACkSAAAEAqCCEAwqAQiCATWAQAjgkFAaGAEEAoJAIAbCQGCECAAkCEpEDggIiIJEIgQAHKiAAiiQQQSihEBAAgQ0QHEJIAAhMokQqo4QVTARIxF4AtniE0BECDQGWqAAroDoq4EeAh4AKhRAAyo8SiEAESkAQRIBhQEVpbiACAwCRBAgAkaAAQCAIRQgQpgYYUAJJYAAAEEUAAAAAEIBANYIUIGIQEhIwgNhQwAgABQLFTggIAYAAE4MGKBEGSgAIgIUAQEAAAAgBsAAVABCIQASwAyuiZg2gwUAACQFChAwyICAgQAAAFAkUoASMNSBBaYCDQioArMRoR3A0koNQJYAmalARADBBAIYYAQAChMAJUpDBAqAQfs6ECAgRhA+AJIA4QgHAFoACJtAoQCACoghYAAAAAIFgCAGDI0AAXwDcpAJGASoCQROoEVAgABI4DQMAVKBBEkAokhpEQkiAgYVMqLVJAQwBQUIAAcwAigBBASLAAAAKAhIRQZMKEAYQkgEAA4EgogIAQFQUU4J8jQKYBggHIABAkglBEGKKQIJrIAAEAEFGIAQAASICoAIAgFQBQEBoLICAIkkIVmAGAIwEAgIBoAIIhTBAgdAKUlIAAAoRgBAqwIHYgKCAIAChVgUmSAoESBEYwQgggGIQmrIRRhIIFAwCAShIJG4CqIEAELIYsCDCAQCEAIFQFAAEQBQQUmXFEDGAF5gCVRIgAAABABGERBQEBgCCAAMi3Az4AASBJkiRJoCQCoBVLMAQgCYQYwAIqZACgCgQQggJSAQAAEggKIACgQgAVhBEAwJMHjBFBAgDqEhNADUUagCiIDBAJCoAYCAQBOAACIGJKVBTAJgJ0IIAgoYQAAAKBAEAFREQQA7ADgQBiIIHBiQSECKAUwxAAiWoBAECXAACAR4GTbCsEMTwnSebnB/wAgwE0qCS2VUvBAtpLACiSBIgAAQAgEhmBQQAoAEAAEIAkFSAABACABJJIKAiqjXMBQRGoIqIAAEAiEnpBkAAAIBCyMCAYYYBwAIQQCgYWEIIAgApBCIEAAAE=";
  var ALPHA2 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  function decode(b64) {
    const out = new Uint8Array(b64.length * 3 >> 2);
    let n = 0, buf = 0, bits = 0;
    for (let i = 0; i < b64.length; i++) {
      const v = ALPHA2.indexOf(b64[i]);
      if (v < 0) continue;
      buf = buf << 6 | v;
      bits += 6;
      if (bits >= 8) {
        bits -= 8;
        out[n++] = buf >> bits & 255;
      }
    }
    return out.subarray(0, n);
  }
  var waqfBits = decode(WAQF);
  var procliticBits = decode(PROCLITIC);
  function bit(table, i) {
    if (i < 0) return false;
    const byte = i >> 3;
    if (byte >= table.length) return false;
    return (table[byte] >> (i & 7) & 1) === 1;
  }
  function waqfMarked(word) {
    return bit(waqfBits, word);
  }
  function procliticOnset(word) {
    return bit(procliticBits, word);
  }

  // src/engine/ayah-ledger.ts
  function hypothesis(ayahs, idOf) {
    const ids = [];
    const repeats = [];
    const span = (start) => {
      const end = ids.length - 1;
      if (end >= start) repeats.push([start, end]);
    };
    for (const words of ayahs) {
      const ayahStart = ids.length;
      for (const word of words) {
        if (!word) continue;
        const start = ids.length;
        for (const phone of word) ids.push(idOf(phone));
        if (ids.length > start) span(start);
      }
      if (ids.length > ayahStart) span(ayahStart);
    }
    return { ids, repeats };
  }
  function absenceMargin(frames, idOf, ayahs, drop, from, to) {
    if (drop < 0 || drop >= ayahs.length || to <= from) return null;
    const read = hypothesis(ayahs, idOf);
    const skip = hypothesis(ayahs.filter((_, i) => i !== drop), idOf);
    if (!read.ids.length || !skip.ids.length) return null;
    const readNll = frames.nll(read.ids, from, to, read.repeats);
    const skipNll = frames.nll(skip.ids, from, to, skip.repeats);
    if (!Number.isFinite(skipNll)) return Number.isFinite(readNll) ? -Infinity : null;
    if (!Number.isFinite(readNll)) return Infinity;
    return readNll - skipNll;
  }

  // src/engine/seam-excision.ts
  function surplusNasal(raw) {
    return raw.replace(/([^ۦۥں۾ڇؙۜ])ں+/gu, "$1\u0646");
  }
  function excisedNeighbourMargins(frames, idOf, forms, from, to, cut) {
    if (forms.length !== 3 || forms.some((f) => !f.length) || from < frames.startFrame || to > frames.endFrame || cut[0] < from || cut[1] > to || cut[1] <= cut[0]) return null;
    const best = (drop) => {
      let nll = Infinity;
      const paths = [[]];
      for (let i = 0; i < forms.length; i++) {
        if (i === drop) continue;
        const prev = paths.splice(0);
        for (const path of prev) for (const form2 of forms[i]) paths.push([...path, form2]);
      }
      for (const path of paths) {
        const h = hypothesis(path.map((p) => [p]), idOf);
        nll = Math.min(nll, frames.nll(h.ids, from, to, h.repeats, cut));
      }
      return nll;
    };
    const read = best(-1);
    if (!Number.isFinite(read)) return null;
    return [best(0) - read, best(1) - read];
  }

  // src/engine/madd-drops.ts
  var MADD = /* @__PURE__ */ new Set(["\u0627", "\u06E6", "\u06E5", "A", "I", "U"]);
  var CONSONANTS4 = new Set("\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A");
  var isMaddLetter = (p) => MADD.has(p);
  function isMaddCode(c) {
    return c === 1575 || c === 1766 || c === 1765 || c === 65 || c === 73 || c === 85;
  }
  function stemConsonant(phonemes, start, end) {
    let i = end - 1;
    while (i >= start && MADD.has(phonemes[i])) i--;
    while (i >= start && !CONSONANTS4.has(phonemes[i])) i--;
    return i;
  }
  var cache4 = /* @__PURE__ */ new WeakMap();
  function maddSites(index) {
    const hit = cache4.get(index);
    if (hit) return hit;
    const ws = wordSkeletons(index);
    const empty = { munfasil: /* @__PURE__ */ new Map(), drops: /* @__PURE__ */ new Map() };
    if (!ws) {
      cache4.set(index, empty);
      return empty;
    }
    const { skels, ids, idBySkel } = ws;
    const words = index.words;
    const phonemes = index.phonemes;
    const nWords = words.length;
    const munfasil = /* @__PURE__ */ new Map();
    const drops = /* @__PURE__ */ new Map();
    const byShortId = /* @__PURE__ */ new Map();
    let candidateCount = 0;
    for (let i = 0; i < nWords - 1; i++) {
      const w = words[i];
      if (w.end <= w.start || !isMaddCode(phonemes.charCodeAt(w.end - 1))) continue;
      const n = words[i + 1];
      if (n.surah !== w.surah || n.ayah !== w.ayah || n.end <= n.start || phonemes.charCodeAt(n.start) !== 1569) continue;
      munfasil.set(i, i + 1);
      const sk = skels[i] ?? "";
      if (sk.length < 2) continue;
      const last = sk.charCodeAt(sk.length - 1);
      if (last !== 1575 && last !== 1608 && last !== 1610) continue;
      const shortId = idBySkel.get(sk.slice(0, -1));
      if (shortId === void 0) continue;
      if (i + 3 >= nWords || words[i + 3].surah !== w.surah) continue;
      const cand = { i, surah: w.surah, ayah: w.ayah, s1: ids[i + 1], s2: ids[i + 2], s3: ids[i + 3] };
      const list = byShortId.get(shortId);
      if (list) list.push(cand);
      else byShortId.set(shortId, [cand]);
      candidateCount++;
    }
    if (candidateCount > 0) {
      for (let j = 0; j + 4 <= nWords; j++) {
        const cands = byShortId.get(ids[j]);
        if (!cands) continue;
        const there = words[j];
        if (there.surah !== words[j + 3].surah) continue;
        if (there.end <= there.start || isMaddCode(phonemes.charCodeAt(there.end - 1))) continue;
        const id1 = ids[j + 1], id2 = ids[j + 2], id3 = ids[j + 3];
        for (let c = 0; c < cands.length; c++) {
          const cand = cands[c];
          if (drops.has(cand.i)) continue;
          if (cand.s1 !== id1 || cand.s2 !== id2 || cand.s3 !== id3) continue;
          if (there.surah === cand.surah && there.ayah === cand.ayah) continue;
          drops.set(cand.i, { next: cand.i + 1, alt: phonemes.slice(there.start, there.end) });
        }
      }
    }
    const sites = { munfasil, drops };
    cache4.set(index, sites);
    return sites;
  }

  // src/engine/formula-slots.ts
  var cache5 = /* @__PURE__ */ new WeakMap();
  function formulaSlots(index) {
    const hit = cache5.get(index);
    if (hit) return hit;
    const slots = /* @__PURE__ */ new Map();
    const ws = wordSkeletons(index);
    if (!ws) {
      cache5.set(index, slots);
      return slots;
    }
    const { ids, uniqueCount } = ws;
    const { ayahFirst, ayahLast } = ayahLayout(index);
    const words = index.words;
    const phonemes = index.phonemes;
    const stride = uniqueCount;
    const useIntKey = stride > 0 && stride * stride < Number.MAX_SAFE_INTEGER;
    const groups = /* @__PURE__ */ new Map();
    const multi = [];
    for (let a = 0; a < ayahLast.length; a++) {
      const first = ayahFirst[a];
      const i = ayahLast[a];
      if (i - first < 2) continue;
      if (words[i - 2].start === words[i - 2].end || words[i - 1].start === words[i - 1].end || words[i].start === words[i].end) continue;
      const key = useIntKey ? ids[i - 2] * stride + ids[i - 1] : `${ids[i - 2]}\0${ids[i - 1]}`;
      const v = groups.get(key);
      if (v === void 0) groups.set(key, i);
      else if (typeof v === "number") {
        const arr = [v, i];
        groups.set(key, arr);
        multi.push(arr);
      } else v.push(i);
    }
    multi.sort((x, y) => x[0] - y[0]);
    for (let g = 0; g < multi.length; g++) {
      const group = multi[g];
      for (let a = 0; a < group.length; a++) {
        const i = group[a];
        const ownId = ids[i];
        const forms = /* @__PURE__ */ new Set();
        for (let b = 0; b < group.length; b++) {
          const j = group[b];
          if (ownId === ids[j]) continue;
          const w = words[j];
          forms.add(phonemes.slice(w.start, w.end));
        }
        if (forms.size) slots.set(i, [...forms]);
      }
    }
    cache5.set(index, slots);
    return slots;
  }

  // src/engine/boundary-windows.ts
  function legalForms(index, wi) {
    const own = index.phonemes.slice(index.words[wi].start, index.words[wi].end);
    if (!index.boundary) return [own];
    const wasl = index.waslForms?.[wi];
    return [.../* @__PURE__ */ new Set([own, ...index.waqfForms?.[wi] ?? [], ...wasl ? [wasl] : [], ...index.wordForms?.[wi] ?? []])];
  }
  function legalReadings(index, ws, vary, cap = 12) {
    const base = ws.map((wi) => index.phonemes.slice(index.words[wi].start, index.words[wi].end));
    const out = /* @__PURE__ */ new Set([base.join("")]);
    ws.forEach((wi, i) => {
      if (vary.has(wi)) for (const f of legalForms(index, wi)) out.add(base.map((b, j) => j === i ? f : b).join(""));
    });
    if (ws.length > 1 && vary.has(ws[0]) && vary.has(ws[ws.length - 1])) {
      for (const f of legalForms(index, ws[0])) for (const g of legalForms(index, ws[ws.length - 1])) {
        out.add(base.map((b, j) => j === 0 ? f : j === ws.length - 1 ? g : b).join(""));
      }
    }
    return [...out].slice(0, cap);
  }
  function boundaryWindows(f0, f1, boundaries, snap, max, lo, hi) {
    const to = (f) => {
      let best = f, gap = snap + 1;
      for (const b of boundaries) if (Math.abs(b - f) < gap) gap = Math.abs(b - f), best = b;
      return best;
    };
    const s0 = to(f0), s1 = to(f1);
    const out = [[f0, f1]];
    for (const w of [[s0, s1], [Math.max(f0, s0), Math.min(f1, s1)]]) {
      if (out.length >= max) break;
      if (w[1] - w[0] < 2 || w[0] < lo || w[1] > hi) continue;
      if (!out.some(([a, b]) => a === w[0] && b === w[1])) out.push(w);
    }
    return out;
  }

  // src/engine/gating.ts
  var DEFAULT_ALPHA = {
    wrong_word: 0.5,
    omitted_word: 0.8,
    skipped_passage: 0.8,
    added_word: 0.8
  };
  function ramp(x, good, bad) {
    if (x === void 0 || !Number.isFinite(x) || good === bad) return 0;
    const t = Math.min(1, Math.max(0, (x - good) / (bad - good)));
    return t * t * (3 - 2 * t);
  }
  function uncertainty(stats, cfg = {}, cls) {
    const e = cfg.entropy ?? { clean: 0.5, noisy: 1.5 };
    const c = cfg.conf ?? { clean: 0.85, noisy: 0.45 };
    const s = cfg.snr ?? { clean: 25, noisy: 5 };
    const entropy = ramp(stats.entropy, e.clean, e.noisy);
    const mean = ramp(stats.confMean, c.clean, c.noisy);
    const snr = ramp(stats.snr, s.clean, s.noisy);
    if (cfg.absenceSpanQuality && (cls === "omitted_word" || cls === "skipped_passage")) {
      return Math.max(entropy, Number.isFinite(stats.confMean) ? mean : snr);
    }
    const cm = cfg.confMin ?? { clean: 0.6, noisy: 0.15 };
    const min = ramp(stats.confMin, cm.clean, cm.noisy);
    return 1 - (1 - entropy) * (1 - mean) * (1 - min) * (1 - snr);
  }
  function gate(input, cfg = {}) {
    const alpha = cfg.alpha?.[input.cls] ?? DEFAULT_ALPHA[input.cls];
    const inter1 = input.llrInter1 !== null && Number.isFinite(input.llrInter1) ? input.llrInter1 : null;
    const fused = inter1 === null || !Number.isFinite(input.llrFinal) ? input.llrFinal : alpha * input.llrFinal + (1 - alpha) * inter1;
    const { speechMean, nonSpeechMean } = input.stats;
    const wideGap = input.gapMs === void 0 || input.gapMs >= (cfg.shortOmissionMinGapMs ?? 160);
    const spokenGap = input.cls === "omitted_word" && input.shortWord && wideGap && speechMean !== void 0 && speechMean >= (cfg.shortOmissionSpeechAbove ?? 0.55);
    const u = spokenGap ? Math.max(uncertainty(input.stats, cfg, input.cls), 0.5) : uncertainty(input.stats, cfg, input.cls);
    const nonSpeech = nonSpeechMean !== void 0 && nonSpeechMean >= (cfg.nonSpeechSuppressAbove ?? 0.65);
    const required = input.need * (1 + (cfg.marginGain ?? 1) * u);
    const agree = u <= (cfg.agreeAbove ?? 0.35) || inter1 === null || inter1 >= (cfg.agreeShare ?? 0.5) * input.need;
    const pass = !nonSpeech && u < (cfg.suppressAbove ?? 0.95) && fused >= required && agree;
    return { pass, fused, required, uncertainty: u, agree };
  }

  // src/engine/duration.ts
  var GEM_TIMING_MIN = 0.15;
  var IDGHAM_PAUSE_FRAMES = 8;
  var RunningMedian = class {
    constructor(window = 64) {
      this.window = window;
    }
    window;
    values = [];
    get count() {
      return this.values.length;
    }
    push(v) {
      if (!Number.isFinite(v) || v <= 0) return;
      this.values.push(v);
      if (this.values.length > this.window) this.values.shift();
    }
    median() {
      if (!this.values.length) return null;
      const s = [...this.values].sort((a, b) => a - b);
      const m = s.length >> 1;
      return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
    }
  };
  function occupancy(heads, token, from, to) {
    let n = 0;
    for (let f = from; f < to; f++) {
      const row = heads.timingRow(f);
      if (!row) return null;
      n += Math.exp(row[token]);
    }
    return n;
  }
  function spokenSpan(heads, from, to, silenceThreshold = 0.6) {
    let spoken = 0;
    let silentRun = 0;
    for (let f = from; f < to; f++) {
      const ss = heads.speechStateAt(f);
      if (!ss) return null;
      if (ss[0] >= silenceThreshold) {
        silentRun++;
        if (silentRun >= 2) break;
      } else {
        if (silentRun === 1) spoken++;
        silentRun = 0;
        spoken++;
      }
    }
    return spoken;
  }
  var DelayedDurations = class {
    constructor(heads, cfg = {}) {
      this.heads = heads;
      this.rate = new RunningMedian(cfg.window ?? 64);
      this.tabii = new RunningMedian(cfg.window ?? 64);
      this.rightContext = cfg.rightContext ?? 10;
      this.minVowels = cfg.minVowels ?? 5;
    }
    heads;
    pending = /* @__PURE__ */ new Map();
    done = /* @__PURE__ */ new Set();
    rate;
    tabii;
    results = [];
    rightContext;
    minVowels;
    /** Queue a site; the same reference phoneme at the same onset is queued once. */
    add(site) {
      const key = `${site.ref}@${site.from}`;
      if (this.done.has(key) || this.pending.has(key) || site.to <= site.from) return;
      this.pending.set(key, site);
    }
    /** Median short vowel, in 20 ms frames, so far. */
    get median() {
      return this.rate.count >= this.minVowels ? this.rate.median() : null;
    }
    /** Measure every site whose right context has landed, oldest first. Short vowels update the rate before later sites. */
    flush() {
      const edge = this.heads.auxEnd - this.rightContext;
      const ready = [...this.pending.entries()].filter(([, s]) => s.to <= edge).sort((a, b) => a[1].from - b[1].from);
      const out = [];
      for (const [key, s] of ready) {
        this.pending.delete(key);
        this.done.add(key);
        const frames = s.kind === "madd" ? s.to - s.from : this.heads.hasSpeechState ? spokenSpan(this.heads, s.from, s.to) : occupancy(this.heads, s.token, s.from, s.to);
        if (frames === null || frames <= 0) continue;
        if (s.kind === "short") {
          this.rate.push(frames);
          continue;
        }
        const unit = s.kind === "madd" ? this.tabii : this.rate;
        const median = unit.count >= this.minVowels ? unit.median() : null;
        if (s.kind === "madd" && s.maddClass === 1) this.tabii.push(frames);
        if (median === null) continue;
        const r = { ...s, frames, ratio: frames / median };
        if (s.kind === "gem") {
          let gemFrom = s.from;
          if (s.searchFrom !== void 0 && s.searchFrom < s.from) {
            for (let f = s.from - 1; f >= s.searchFrom; f--) {
              const row = this.heads.timingRow(f);
              if (!row || Math.exp(row[s.token]) < GEM_TIMING_MIN) break;
              gemFrom = f;
            }
          }
          if (s.disconnectedIdgham && this.heads.hasSpeechState && s.searchFrom !== void 0) {
            let silentRun = 0;
            let paused = false;
            for (let f = s.searchFrom; f < gemFrom; f++) {
              const ss = this.heads.speechStateAt(f);
              silentRun = ss && ss[0] >= 0.6 ? silentRun + 1 : 0;
              if (silentRun >= IDGHAM_PAUSE_FRAMES) {
                paused = true;
                break;
              }
            }
            if (paused) continue;
          }
          let n = 0, sum = 0, peak = 0;
          for (let f = gemFrom; f < s.to; f++) {
            if (f > s.from) {
              const ss = this.heads.speechStateAt(f);
              if (ss && ss[0] >= 0.6 && n > 0) break;
            }
            const g = this.heads.gemAt(f);
            if (g !== null) {
              n++;
              sum += g;
              if (g > peak) peak = g;
            }
          }
          if (n) r.gemProb = this.heads.hasSpeechState ? peak : sum / n;
        }
        out.push(r);
        this.results.push(r);
      }
      return out;
    }
    all() {
      return this.results;
    }
  };

  // src/engine/pronunciation.ts
  var MAKHARIJ_TABLE = [
    { sounds: "\u0642\u0643", errorClass: "consonant_qaf_kaf" },
    { sounds: "\u0635\u0633", errorClass: "consonant_sad_sin" },
    { sounds: "\u0636\u062F", errorClass: "consonant_dad_dal" },
    { sounds: "\u0637\u062A", errorClass: "consonant_ta_ta" },
    { sounds: "\u062D\u0647", errorClass: "consonant_h_ha" },
    { sounds: "\u0639\u0621", errorClass: "consonant_ain_hamza" },
    { sounds: "\u0630\u0632\u062F", errorClass: "consonant_dhal_zay" },
    { sounds: "\u062B\u0633\u062A", errorClass: "consonant_tha_sin" },
    { sounds: "\u0638\u0630\u0632\u0636", errorClass: "consonant_zha_dhal" },
    { sounds: "\u062E\u062D\u063A", errorClass: "consonant_kha_ha" },
    { sounds: "\u0634\u0633", errorClass: "consonant_shin_sin" },
    { sounds: "aiu", errorClass: "short_vowel" },
    { sounds: "AIU", errorClass: "long_vowel" },
    { sounds: "Aa", errorClass: "vowel_length" },
    { sounds: "Ii", errorClass: "vowel_length" },
    { sounds: "Uu", errorClass: "vowel_length" }
  ];
  var CONFUSION = /* @__PURE__ */ new Map();
  for (const { sounds, errorClass } of MAKHARIJ_TABLE) {
    for (const a of sounds) {
      for (const b of sounds) {
        if (a !== b && !CONFUSION.has(a + b)) CONFUSION.set(a + b, errorClass);
      }
    }
  }
  var confusionClass = (expected, heard) => CONFUSION.get(expected + heard) ?? null;
  var MADD_HARAKAT = {
    1: { name: "tabii", min: 2, max: 2 },
    2: { name: "munfasil", min: 2, max: 5 },
    3: { name: "muttasil", min: 4, max: 5 },
    4: { name: "lazim", min: 6, max: 6 },
    5: { name: "aarid", min: 2, max: 6 },
    6: { name: "leen", min: 2, max: 6 },
    7: { name: "muttasil_waqf", min: 4, max: 6 }
  };
  var MADD_SHORT_RATIO = {
    3: 1.6,
    4: 2.5,
    5: 0.82,
    7: 1.6
  };
  var ARTICULATORY_CLASSES = {
    tafkheem: ["moraqaq", "low_mofakham", "mofakham"],
    ghunna: ["none", "nasal", "held"],
    qalqalah: ["none", "sughra", "kubra"]
  };
  var state = (conf, cfg) => conf !== void 0 && conf >= (cfg.minConf ?? 0.75) ? "confirmed" : "uncertain";
  var VOWEL_CLASSES = /* @__PURE__ */ new Set(["short_vowel", "long_vowel", "vowel_length"]);
  function scorePhonemeSlip(input, cfg = {}) {
    const { expected, heard } = input;
    if (expected.length !== heard.length) return null;
    const at = [...expected].flatMap((p, i) => p !== heard[i] ? [i] : []);
    if (at.length === 0 || at.length > 2) return null;
    const classes = at.map((i) => confusionClass(expected[i], heard[i]));
    if (classes.some((c) => !c)) return null;
    if (at.length === 2 && !classes.every((c) => VOWEL_CLASSES.has(c))) return null;
    const errorClass = classes[0];
    const alpha = cfg.alpha ?? 0.5, need = cfg.slipNeed ?? 5;
    const inter1 = input.llrInter1 !== null && Number.isFinite(input.llrInter1) ? input.llrInter1 : null;
    const fused = inter1 === null ? input.llrFinal : alpha * input.llrFinal + (1 - alpha) * inter1;
    if (!(fused > 0)) return null;
    const clears = fused >= need && (inter1 === null || inter1 >= (cfg.agreeShare ?? 0.5) * need);
    return {
      errorClass,
      state: clears ? state(input.conf, cfg) : "uncertain",
      confidence: input.conf ?? 0,
      score: fused,
      expected,
      observed: heard
    };
  }
  function scoreDurationSlip(r, conf, cfg = {}) {
    if (r.kind === "madd") {
      if (r.maddClass === void 0) return null;
      const band = cfg.maddHarakat?.[r.maddClass] ?? MADD_HARAKAT[r.maddClass];
      if (!band) return null;
      const override = cfg.maddShortByClass?.[r.maddClass];
      let minRatio;
      if (override !== void 0) {
        minRatio = override;
      } else if (r.maddClass === 5) {
        minRatio = MADD_SHORT_RATIO[5];
      } else if (band.min >= 6) {
        minRatio = MADD_SHORT_RATIO[r.maddClass] ?? MADD_SHORT_RATIO[4];
      } else if (band.min > 2) {
        minRatio = cfg.maddShort ?? MADD_SHORT_RATIO[r.maddClass] ?? MADD_SHORT_RATIO[3];
      } else {
        minRatio = null;
      }
      if (minRatio === null || minRatio <= 0) return null;
      if (!(r.ratio < minRatio)) return null;
      return {
        errorClass: "madd_natural",
        state: state(conf, cfg),
        confidence: conf ?? 0,
        score: r.ratio,
        madd: {
          held: Math.round(r.ratio * 20) / 10,
          expected: { min: band.min, max: band.max },
          direction: "short",
          rule: MADD_HARAKAT[r.maddClass]?.name ?? "madd"
        }
      };
    }
    if (r.kind === "gem" && r.gemProb !== void 0) {
      const dropped = r.gemProb < (cfg.gemProbBelow ?? 0.25) && r.ratio < (cfg.gemRatioBelow ?? 0.85);
      return dropped ? { errorClass: "missing_shadda", state: state(conf, cfg), confidence: conf ?? 0, score: 1 - r.gemProb } : null;
    }
    return null;
  }
  var IDGHAM_GHUNNA = "\u064A\u0646\u0645\u0648";
  function effectiveArticulatoryClass(index, head, wi, refPos, boundary) {
    const aux = index.aux;
    if (!aux) return null;
    const w = index.words[wi];
    if (!w || refPos < w.start || refPos >= w.end) return null;
    const raw = Number(aux[head][refPos]);
    const isWordFirst = refPos === w.start;
    const isWordLast = refPos === w.end - 1;
    const layout = ayahLayout(index);
    const ai = layout.ayahOf[wi];
    const isAyahFirst = wi === layout.ayahFirst[ai];
    const isAyahLast = wi === layout.ayahLast[ai];
    if (head === "ghunna") {
      if (raw === 2) {
        if (!isAyahLast && isWordLast && aux.gem[refPos] !== "1" && boundary.pausedAfter) return null;
        return 2;
      }
      if (isAyahFirst && isWordFirst && !boundary.pausedBefore && wi > 0) {
        const prev = index.words[wi - 1];
        if (prev.surah === w.surah) {
          const prevForm = index.waslForms?.[wi - 1] ?? index.phonemes.slice(prev.start, prev.end);
          const prevLast = prevForm.at(-1);
          const ch = index.phonemes[refPos];
          if (prevLast === "\u0646" && IDGHAM_GHUNNA.includes(ch) || prevLast === "\u0645" && ch === "\u0645") return 2;
        }
      }
      return null;
    }
    if (!raw) return null;
    if (head === "qalqalah" && raw === 2 && isAyahLast && isWordLast) {
      const wasl = index.waslForms?.[wi];
      const connected = index.phonemes.slice(w.start, w.end);
      const expectedVowel = wasl && wasl.startsWith(connected) ? wasl[connected.length] : void 0;
      if (expectedVowel && boundary.waslVowel === expectedVowel) return null;
      if (!boundary.pausedAfter) return wasl && wasl.length > connected.length ? null : 1;
    }
    if (head === "tafkheem" && raw === 2 && isAyahLast && isWordLast && index.phonemes[refPos] === "\u0631") {
      const wasl = index.waslForms?.[wi];
      const connected = index.phonemes.slice(w.start, w.end);
      if (wasl && wasl.startsWith(connected) && wasl[connected.length] === "i" && (boundary.waslVowel === "i" || !boundary.pausedAfter)) {
        return null;
      }
    }
    return raw;
  }
  function isPausalMaddSite(index, wi, refPos) {
    const wm = index.waqfMadd?.[wi];
    if (wm !== 5 && wm !== 7) return false;
    const w = index.words[wi];
    const layout = ayahLayout(index);
    if (!w || wi === layout.ayahLast[layout.ayahOf[wi]]) return false;
    let lastLong = -1;
    for (let i = w.start; i < w.end - 1; i++) if ("AIU".includes(index.phonemes[i])) lastLong = i;
    if (refPos !== lastLong) return false;
    const raw = Number(index.aux?.madd[refPos] ?? 0);
    return wm === 5 && raw === 1 || wm === 7 && raw === 3;
  }
  function effectiveMaddClass(index, wi, refPos, pausedAfter, waslVowel) {
    const raw = Number(index.aux?.madd[refPos] ?? 0);
    if (isPausalMaddSite(index, wi, refPos)) return pausedAfter ? index.waqfMadd[wi] : raw;
    if (raw === 5) {
      const w = index.words[wi];
      const layout = ayahLayout(index);
      if (w && wi === layout.ayahLast[layout.ayahOf[wi]]) {
        const wasl = index.waslForms?.[wi];
        const connected = index.phonemes.slice(w.start, w.end);
        const expectedVowel = wasl && wasl.startsWith(connected) ? wasl[connected.length] : void 0;
        if (!pausedAfter || expectedVowel && waslVowel === expectedVowel) return 1;
      }
    }
    return raw;
  }
  function scoreArticulatorySite(heads, head, expected, from20, to20, cfg = {}) {
    if (to20 <= from20) return null;
    const at = { tafkheem: heads.tafkheemAt, ghunna: heads.ghunnaAt, qalqalah: heads.qalqalahAt }[head].bind(heads);
    const mean = [0, 0, 0];
    let active = 0;
    let peak = 0;
    for (let f = from20; f < to20; f++) {
      const row = at(f);
      if (!row) return null;
      const ss = heads.speechStateAt(f);
      if (ss && ss[0] >= 0.6 && active > 0) break;
      active++;
      if (row[expected] > peak) peak = row[expected];
      for (let i = 0; i < 3; i++) mean[i] += row[i];
    }
    if (!active) return null;
    for (let i = 0; i < 3; i++) mean[i] /= active;
    if (peak >= (cfg.articulatoryBelow ?? 0.2)) return null;
    const heard = mean.indexOf(Math.max(...mean));
    const conf = heads.stats(from20 >> 1, from20 + active + 1 >> 1).confMean;
    const names = ARTICULATORY_CLASSES[head];
    return { errorClass: head, state: state(conf, cfg), confidence: conf ?? 0, score: 1 - peak, expected: names[expected], observed: names[heard] };
  }

  // src/engine/checker.ts
  var JUMP = 2 * UNIT;
  var LEAD = 1;
  var PHRASE2 = 1 / 64;
  var WRONG = 0.3;
  var SOFT = 3;
  var HELD3 = 2;
  var MIN_HARD = 2;
  var MIN_ADDED2 = 3;
  var MIN_COVERAGE = 0.5;
  var ONSET = 3;
  var HISTORY = 160;
  var AFTER_DROP = 24;
  var MAX_WINDOW = 240;
  var KEEP = 120;
  var AHEAD_AYAHS2 = 2;
  var PHRASE_MAX_COST2 = 0.3;
  var JUMP_WORDS = 4;
  var FITS_PASSAGE = 0.35;
  var SUPPORT = 10;
  var UNSURE = 0.8;
  var MANNER = {
    "\u0646": "nasal",
    "\u0645": "nasal",
    "\u06BA": "nasal",
    "\u06FE": "nasal",
    "\u0631": "liquid",
    "\u0644": "liquid",
    "\u0648": "glide",
    "\u064A": "glide",
    "\u0621": "obstruent",
    "\u0628": "obstruent",
    "\u062A": "obstruent",
    "\u062B": "obstruent",
    "\u062C": "obstruent",
    "\u062D": "obstruent",
    "\u062E": "obstruent",
    "\u062F": "obstruent",
    "\u0630": "obstruent",
    "\u0632": "obstruent",
    "\u0633": "obstruent",
    "\u0634": "obstruent",
    "\u0635": "obstruent",
    "\u0636": "obstruent",
    "\u0637": "obstruent",
    "\u0638": "obstruent",
    "\u0639": "obstruent",
    "\u063A": "obstruent",
    "\u0641": "obstruent",
    "\u0642": "obstruent",
    "\u0643": "obstruent",
    "\u0647": "obstruent"
  };
  var PAUSE_TOKEN = new Set("\u06DC\u0619");
  var SUFFIX_HOLD_MS = (1 + 2) * 2 * 40;
  var CASE_NEED = 5;
  var CASE_FINAL_FLOOR = 5;
  var CASE_INTER1_LAG = 4;
  var INF2 = Infinity;
  var OP_START = 0;
  var OP_INS = 1;
  var OP_DIAG = 2;
  var OP_DEL = 3;
  var OP_JUMP = 4;
  var OP_LEAD = 5;
  var copyTextCache = /* @__PURE__ */ new WeakMap();
  function copyTextOf(index) {
    const hit = copyTextCache.get(index);
    if (hit) return hit;
    const { ayahFirst, ayahLast } = ayahLayout(index);
    const words = index.words;
    const ref = index.phonemes;
    const ws = wordSkeletons(index);
    const copyText = /* @__PURE__ */ new Set();
    const skel = new Array(ayahFirst.length);
    const copies = /* @__PURE__ */ new Map();
    for (let a = 0; a < ayahFirst.length; a++) {
      const first = ayahFirst[a];
      const last = ayahLast[a];
      let t = "";
      if (ws) {
        const skels = ws.skels;
        for (let i = first; i <= last; i++) t += `${skels[i]}\0`;
      } else if (index.wordText) {
        for (let i = first; i <= last; i++) t += `${letterSkeleton(index.wordText[i] ?? "")}\0`;
      } else {
        t = ref.slice(words[first].start, words[last].end);
      }
      if (!t) t = ref.slice(words[first].start, words[last].end);
      skel[a] = t;
      copies.set(t, (copies.get(t) ?? 0) + 1);
    }
    for (let a = 0; a < skel.length; a++) {
      if ((copies.get(skel[a]) ?? 0) > 1) {
        for (let w = ayahFirst[a]; w <= ayahLast[a]; w++) copyText.add(w);
      }
    }
    for (const s of slotSpans(index)) {
      const slot = new Set(s.slots);
      for (const st of s.starts) for (let off = 0; off < s.length; off++) if (!slot.has(off)) copyText.add(st + off);
    }
    copyTextCache.set(index, copyText);
    return copyText;
  }
  function createChecker(index, options = {}) {
    const policy = options.policy ?? {};
    const confirm = policy.confirm ?? { after: "delay", ms: 2500 };
    const afterOmissionWords = policy.confirmOmission?.afterWords;
    if (policy.confirmOmission !== void 0 && (afterOmissionWords === void 0 || !Number.isSafeInteger(afterOmissionWords) || afterOmissionWords < 1)) {
      throw new RangeError("confirmOmission.afterWords must be a positive integer");
    }
    const refine = policy.refinements ?? {};
    const omissionDue = refine.omissionDue !== false;
    const minConfidence = policy.minConfidence ?? 0.6;
    const tokenId = new Map([...index.tokens].map((t, i) => [t, i + 1]));
    const boundaryToken = index.boundary;
    const boundaryId = boundaryToken ? tokenId.get(boundaryToken) : void 0;
    const frames = policy.localWindow ?? true ? new PosteriorFrames(index.tokens.size, boundaryId) : null;
    const support = typeof policy.localWindow === "object" ? policy.localWindow.nats : SUPPORT;
    const v2 = options.v2 ?? {};
    const v3 = !!boundaryToken;
    const heads = new HeadFrames(boundaryId);
    const gating = { ...v2.gating, absenceSpanQuality: v2.gating?.absenceSpanQuality ?? v3 };
    const gatingOn = () => gating.enabled === true || (gating.enabled ?? "auto") === "auto" && heads.hasAny;
    const windowsCfg = v2.boundaryWindows ?? v3;
    const snapFrames = typeof windowsCfg === "object" ? windowsCfg.snapFrames ?? 3 : 3;
    const maxWindows = typeof windowsCfg === "object" ? windowsCfg.maxWindows ?? 3 : 3;
    const verifySkips = () => v2.verifySkips ?? (v3 || heads.hasAny);
    const flankAnchor = v2.declaredFlankAnchor ?? v3;
    const occurrencesOn = v2.occurrences ?? v3;
    const durationsCfg = v2.durations ?? v3;
    const durations = durationsCfg && index.aux ? new DelayedDurations(heads, typeof durationsCfg === "object" ? durationsCfg : {}) : null;
    let boundaryFrames = [];
    let occurrence = 1;
    const omissionChannel = channelFromCounts(options.channel ?? LISTENER_CHANNEL);
    const rankOmission = omissionChannel.phones.length > 0;
    const ref = index.phonemes;
    const words = index.words;
    const lexical = lexicalWords(index);
    const insertionEvidence = /* @__PURE__ */ new Map();
    const insertionKey = (word, observed, from, to) => JSON.stringify([word.surah, word.ayah, word.word, observed, from, to]);
    const seamExcisionCache = /* @__PURE__ */ new Map();
    const parallels = parallelPaths(index);
    const madd = maddSites(index);
    const formulas = formulaSlots(index);
    const allSpans = slotSpans(index);
    const spanById = new Map(allSpans.map((s) => [spanId(s), s]));
    const resolvedSpans = /* @__PURE__ */ new Set();
    const watching = /* @__PURE__ */ new Set();
    let cursor = -1;
    const readAyah = /* @__PURE__ */ new Map();
    const lockedAyah = /* @__PURE__ */ new Map();
    let settled = -1;
    let lockSurah = -1;
    let pendingGap = null;
    const ledgerDone = /* @__PURE__ */ new Set();
    const ledgerIssues = /* @__PURE__ */ new Map();
    const ledgerSpans = /* @__PURE__ */ new Map();
    let chunkFrom = 0;
    const frozen = /* @__PURE__ */ new Map();
    const isWordStart = wordStartFn(index);
    const { ayahOf, ayahFirst, ayahLast } = ayahLayout(index);
    const { basmala } = fatihaMeta(index);
    const phrases = [
      ...options.phrases?.phrases.map(({ p }) => normalizePhonemesForReference(p, index)) ?? [],
      basmala
    ];
    const nextWord = (wi) => {
      let k = wi + 1;
      while (k < words.length && words[k].end === words[k].start) k++;
      return k;
    };
    const prevWord = (wi) => {
      let k = wi - 1;
      while (k > 0 && words[k].end === words[k].start) k--;
      return k;
    };
    const wordIndex = (r) => words.findIndex((w) => w.surah === r.surah && w.ayah === r.ayah && w.word === r.word);
    const toRef = (i) => ({ surah: words[i].surah, ayah: words[i].ayah, word: words[i].word });
    const latched = !options.passage;
    let passage = options.passage && { from: wordIndex(options.passage.from), to: wordIndex(options.passage.to) };
    const offPassage = (wi) => !!passage && (ayahOf[wi] < ayahOf[passage.from] - 1 || ayahOf[wi] > ayahOf[passage.to] + 1);
    const fitsPassage = (from, to) => {
      const text = ref.slice(words[from].start, words[to].end);
      const a = alignSubstring(ref, words[passage.from].start, words[passage.to].end, text, isWordStart);
      return !!a && a.cost / UNIT / text.length < FITS_PASSAGE;
    };
    let frameMs = 0;
    let nowMs = 0;
    let trackerLocked = false;
    let declared = !!passage;
    let obs = [];
    const pastMadd = [];
    const labelledPause = (prev) => {
      if (frameMs <= 0 || prev < 0 || prev + 1 >= obs.length) return false;
      let a = obs[prev].end + 1;
      const b = obs[prev + 1].start;
      if (frames && frames.startFrame >= 0 && a >= frames.startFrame && b <= frames.endFrame) {
        const id = tokenId.get(obs[prev].p);
        if (id) while (a < b) {
          const row = frames.row(a);
          let best = 0;
          for (let i = 1; i < row.length; i++) if (row[i] > row[best]) best = i;
          if (best !== id) break;
          a++;
        }
      }
      if (b - a < minGapFrames(frameMs)) return false;
      if (!frames || frames.startFrame < 0 || a < frames.startFrame || b > frames.endFrame) return true;
      const owns = Math.log(0.5);
      for (let f = a; f < b; f++) if (frames.row(f)[0] < owns) return false;
      return true;
    };
    const measureMadd = (aligned) => {
      const exact = /* @__PURE__ */ new Map();
      const seen = /* @__PURE__ */ new Set();
      for (const s of aligned) if (s.op === "diag" && ref[s.ref] === obs[s.obs].p) {
        exact.set(s.ref, s.obs);
        seen.add(index.wordAt(s.ref));
      }
      const out = [];
      for (const wi of seen) {
        const next = madd.munfasil.get(wi);
        if (next === void 0) continue;
        const cons = stemConsonant(ref, words[wi].start, words[wi].end);
        const hamza = words[next].start;
        const consObs = exact.get(cons);
        const hamzaObs = exact.get(hamza);
        if (cons < words[wi].start || consObs === void 0 || hamzaObs === void 0 || hamzaObs <= consObs) continue;
        const span = obs[hamzaObs].start - obs[consObs].start;
        if (span <= 0) continue;
        let pause = false;
        for (let k = consObs; k < hamzaObs && !pause; k++) pause = labelledPause(k);
        let matched = false;
        if (!pause) for (const s of aligned) {
          if (s.op !== "diag" || s.obs <= consObs || s.obs >= hamzaObs) continue;
          if (s.ref < words[wi].start || s.ref >= words[wi].end) continue;
          if (ref[s.ref] === obs[s.obs].p && isMaddLetter(ref[s.ref])) matched = true;
        }
        out.push({ word: wi, frame: obs[consObs].start, span, consObs, hamzaObs, pause, matched });
      }
      return out;
    };
    const maddNow = (aligned) => {
      const hits = measureMadd(aligned).sort((a, b) => a.frame - b.frame);
      const baseline = pastMadd.map((p) => ({ ...p }));
      const flags = [];
      for (const m of hits) {
        const earlier = baseline.filter((b) => b.frame < m.frame);
        const min = earlier.reduce((n, b) => Math.min(n, b.span), Infinity);
        if (madd.drops.has(m.word) && !m.pause && earlier.length > 0 && m.span < min) flags.push(m);
        else if (m.matched && !m.pause && !baseline.some((b) => b.frame === m.frame)) baseline.push({ frame: m.frame, span: m.span });
      }
      return { flags, baseline };
    };
    let anchor = null;
    let lead = 0;
    let fromLock = false;
    let lo = 0;
    let hi = 0;
    let furthest = -1;
    const open = /* @__PURE__ */ new Map();
    const decided = /* @__PURE__ */ new Set();
    const confirmedSkips = [];
    const overlapsConfirmedSkip = (word, last) => confirmedSkips.some((s) => word <= s.last && s.word <= last);
    const emitted = [];
    let seq = 0;
    const event = (o, state2, confidence) => {
      const { issue } = o;
      const conf = confidence ?? clarity(issue);
      const e = {
        type: "checker",
        v: EVENT_SCHEMA_VERSION,
        id: o.id,
        timeMs: nowMs,
        state: state2,
        errorClass: issue.cls,
        location: toRef(issue.word),
        expected: ref.slice(words[issue.word].start, words[issue.last].end),
        ...issue.heardUnion ? { observed: issue.heardUnion.observed } : issue.observed !== void 0 ? { observed: issue.observed } : {},
        confidence: conf,
        ...occurrencesOn ? { occurrence: o.occurrence ?? occurrence } : {},
        ...o.due && state2 === "suspected" && { due: true }
      };
      emitted.push(e);
      return e;
    };
    const clarity = (issue) => {
      const from = Math.max(0, Math.min(issue.obsFrom, obs.length - 1));
      const to = Math.min(obs.length, Math.max(issue.obsTo, from + 1));
      const span = issue.cls === "omitted_word" || issue.cls === "skipped_passage" ? obs.slice(Math.max(0, from - 3), to + 3) : obs.slice(from, to);
      return span.length ? span.reduce((a, p) => a + p.conf, 0) / span.length : 0;
    };
    const decide = (o, out, state2) => {
      open.delete(o.issue.word);
      decided.add(o.issue.word);
      if (o.issue.cls === "skipped_passage" && overlapsConfirmedSkip(o.issue.word, o.issue.last)) {
        out.push(event(o, "resolved"));
        return;
      }
      const finalState = state2 ?? (sureOf(o) ? "confirmed" : "uncertain");
      if (o.issue.cls === "skipped_passage" && finalState === "confirmed") {
        confirmedSkips.push({ word: o.issue.word, last: o.issue.last });
      }
      out.push(event(o, finalState));
    };
    let steps = [];
    const minNll = (fn, forms) => {
      let best = null;
      for (const labels of forms) {
        const v = fn(labels);
        if (v === null) return null;
        best = best === null ? v : Math.min(best, v);
      }
      return best;
    };
    const inter1EndFrame = (obsTo, wordEnd, b0) => {
      const cap = Math.min(heads.end, wordEnd + CASE_INTER1_LAG);
      if (cap <= b0) return Math.min(heads.end, b0);
      let nextCons;
      for (let k = obsTo; k < obs.length && k <= obsTo + 1; k++) {
        if (CONSONANTS.has(obs[k].p)) {
          nextCons = obs[k];
          break;
        }
      }
      if (!nextCons) return cap;
      const nextId = tokenId.get(nextCons.p);
      if (!nextId) return Math.min(cap, nextCons.start);
      const hiFrame = Math.min(heads.end, nextCons.start + CASE_INTER1_LAG + 1);
      for (let f = nextCons.start; f < hiFrame; f++) {
        const row = heads.inter1Row(f);
        if (!row) break;
        let best = 0;
        for (let i = 1; i < row.length; i++) if (row[i] > row[best]) best = i;
        if (best === nextId) return Math.min(cap, f);
      }
      return Math.min(cap, Math.max(b0, nextCons.start));
    };
    const scoreCaseEnding = (issue, requireFinite = false, margin) => {
      const ce = issue.caseEnding;
      if (!ce || !frames || frames.startFrame < 0 || !heads.hasInter1) return null;
      if (issue.obsFrom < 0 || issue.obsTo <= issue.obsFrom || issue.obsTo > obs.length) return null;
      const a0 = obs[issue.obsFrom].start;
      const wordEnd = obs[issue.obsTo - 1].end + 1;
      const b0 = Math.min(frames.endFrame, wordEnd);
      if (a0 < frames.startFrame || b0 <= a0) return null;
      const ids = (s) => [...s].map((p) => tokenId.get(p) ?? 0);
      const written = ce.written.map(ids), swapped = ce.swapped.map(ids);
      const wFinal = minNll((x) => frames.nll(x, a0, b0), written);
      const sFinal = minNll((x) => frames.nll(x, a0, b0), swapped);
      const llrFinal = wFinal - sFinal;
      if (!Number.isFinite(llrFinal)) return requireFinite ? null : { pass: false, score: -Infinity };
      const need = margin ?? CASE_NEED;
      if (clears(issue, written, swapped, a0, b0, llrFinal, need)) return { pass: true, score: llrFinal };
      const b1 = inter1EndFrame(issue.obsTo, wordEnd, b0);
      if (b1 <= a0) return { pass: false, score: llrFinal };
      const wEarly = minNll((x) => heads.inter1Nll(x, a0, b1), written);
      const sEarly = minNll((x) => heads.inter1Nll(x, a0, b1), swapped);
      if (wEarly === null || sEarly === null) return { pass: false, score: llrFinal };
      const llrEarly = wEarly - sEarly;
      if (!Number.isFinite(llrEarly)) return { pass: false, score: llrFinal };
      const stats = { ...heads.stats(a0, b0), entropy: meanEntropy(a0, b0) };
      const nonSpeech = stats.nonSpeechMean !== void 0 && stats.nonSpeechMean >= (gating.nonSpeechSuppressAbove ?? 0.65);
      const u = uncertainty(stats, gating, issue.cls);
      const earlyNeed = need * (1 + 0.5 * (gating.marginGain ?? 1) * u);
      const pass = !nonSpeech && u < (gating.suppressAbove ?? 0.95) && llrEarly >= earlyNeed && llrFinal >= -CASE_FINAL_FLOOR;
      return { pass, score: llrEarly };
    };
    const supported = (issue, requireFinite = false, margin) => {
      if (issue.lexicon) return null;
      if (issue.madd) return null;
      if (issue.caseEnding) return scoreCaseEnding(issue, requireFinite, margin)?.pass ?? null;
      if (!frames || frames.startFrame < 0 || issue.cls === "skipped_passage" && !verifySkips()) return null;
      const heardAt = (wi) => steps.filter((s) => s.op === "diag" && index.wordAt(s.ref) === wi).map((s) => s.obs);
      const before = prevWord(issue.word);
      const after = issue.cls === "added_word" ? issue.word : nextWord(issue.last);
      const left = before < issue.word ? heardAt(before) : [];
      const right = after < words.length ? heardAt(after) : [];
      const from = left.length ? before : issue.word;
      const to = right.length ? after : issue.cls === "added_word" ? issue.word : issue.last;
      const at = (issue.supportRange ? [issue.supportRange[0], issue.supportRange[1] - 1] : [...left, ...right, ...issue.obsTo > issue.obsFrom ? [issue.obsFrom, issue.obsTo - 1] : []]).filter((k) => k >= 0 && k < obs.length);
      if (!at.length && !issue.wordLocal) return null;
      const ids = (s) => [...s].map((p) => tokenId.get(p) ?? 0);
      if (issue.wordLocal && issue.obsTo > issue.obsFrom) {
        const a0 = obs[issue.obsFrom].start, b0 = obs[issue.obsTo - 1].end + 1;
        if (a0 < frames.startFrame || b0 > frames.endFrame) return null;
        const word = ref.slice(words[issue.word].start, words[issue.last].end);
        const need2 = margin ?? supportNeed(issue);
        const expectedNll2 = frames.nll(ids(word), a0, b0), observedNll2 = frames.nll(ids(issue.observed ?? ""), a0, b0);
        if (requireFinite && (!Number.isFinite(expectedNll2) || !Number.isFinite(observedNll2))) return null;
        return clears(issue, [ids(word)], [ids(issue.observed ?? "")], a0, b0, expectedNll2 - observedNll2, need2);
      }
      if (issue.pair && issue.supportRange && issue.supportRange[1] > issue.supportRange[0]) {
        const a0 = obs[issue.supportRange[0]].start, b0 = obs[issue.supportRange[1] - 1].end + 1;
        if (a0 < frames.startFrame || b0 > frames.endFrame) return null;
        const through = nextWord(issue.last);
        const writtenPair = ref.slice(words[issue.word].start, words[through].end);
        const need2 = margin ?? supportNeed(issue);
        const expectedNll2 = frames.nll(ids(writtenPair), a0, b0), observedNll2 = frames.nll(ids(issue.pair), a0, b0);
        if (requireFinite && (!Number.isFinite(expectedNll2) || !Number.isFinite(observedNll2))) return null;
        return clears(issue, [ids(writtenPair)], [ids(issue.pair)], a0, b0, expectedNll2 - observedNll2, need2);
      }
      if (!at.length) return null;
      const f0 = obs[Math.min(...at)].start;
      const f1 = obs[Math.max(...at)].end + 1;
      if (f0 < frames.startFrame || f1 > frames.endFrame) return null;
      if (issue.phrase && issue.supportRange) {
        const collapse2 = (t) => collapseHeld([...t]).join("");
        const altNll = frames.nll(ids(collapse2(issue.phrase.alt)), f0, f1);
        if (!Number.isFinite(altNll)) return requireFinite ? null : false;
        const writtenIds = ids(collapse2(issue.phrase.written));
        return clears(issue, [writtenIds], [ids(collapse2(issue.phrase.alt))], f0, f1, frames.nll(writtenIds, f0, f1) - altNll, issue.phrase.need);
      }
      const span = (a, b) => a < b ? ref.slice(words[a].start, words[b - 1].end) : "";
      const written = ref.slice(words[from].start, words[to].end);
      const observed = issue.observed ?? "";
      const decoded = issue.cls === "added_word" ? span(from, issue.word) + observed + span(issue.word, to + 1) : span(from, issue.word) + (issue.cls === "wrong_word" ? observed : "") + span(issue.last + 1, to + 1);
      const need = margin ?? supportNeed(issue);
      const nll = (labels, a, b) => issue.cls === "skipped_passage" && labels.length > b - a ? Infinity : frames.nll(labels, a, b);
      const expectedNll = nll(ids(written), f0, f1), observedNll = nll(ids(decoded), f0, f1);
      if (requireFinite && (!Number.isFinite(expectedNll) || !Number.isFinite(observedNll))) return null;
      if (!windowsCfg) return clears(issue, [ids(written)], [ids(decoded)], f0, f1, expectedNll - observedNll, need);
      const leftWords = wordRange(from, issue.word);
      const rightWords = issue.cls === "added_word" ? wordRange(issue.word, to + 1) : wordRange(issue.last + 1, to + 1);
      const middle = issue.cls === "added_word" ? [] : wordRange(issue.word, issue.last + 1);
      const writtenForms = legalReadings(index, [...leftWords, ...middle, ...rightWords], /* @__PURE__ */ new Set([...leftWords, ...rightWords, ...middle.length === 1 ? middle : []]), 8).map(ids);
      const leftForms = legalReadings(index, leftWords, new Set(leftWords), 3);
      const rightForms = legalReadings(index, rightWords, new Set(rightWords), 3);
      const middleSaid = issue.cls === "omitted_word" || issue.cls === "skipped_passage" ? "" : observed;
      const decodedForms = [...new Set(leftForms.flatMap((l) => rightForms.map((r) => l + middleSaid + r)))].map(ids);
      for (const [a, b] of boundaryWindows(f0, f1, boundaryFrames, snapFrames, maxWindows, frames.startFrame, frames.endFrame)) {
        const e = Math.min(...writtenForms.map((w) => nll(w, a, b)));
        const o = Math.min(...decodedForms.map((d) => nll(d, a, b)));
        if (!clears(issue, writtenForms, decodedForms, a, b, e - o, need)) return false;
      }
      return true;
    };
    const wordRange = (a, b) => Array.from({ length: Math.max(0, b - a) }, (_, i) => a + i);
    const meanEntropy = (f0, f1) => {
      if (!frames || f1 <= f0) return void 0;
      let h = 0;
      for (let f = f0; f < f1; f++) h += rowEntropy(frames.row(f));
      return h / (f1 - f0);
    };
    const clears = (issue, written, decoded, f0, f1, llr, need) => {
      if (!gatingOn()) return llr >= need;
      const best = (xs) => {
        let m = null;
        for (const x of xs) {
          const v = heads.inter1Nll(x, f0, f1);
          if (v === null) return null;
          m = m === null ? v : Math.min(m, v);
        }
        return m;
      };
      const w = best(written), d = best(decoded);
      const llrInter1 = w !== null && d !== null ? w - d : null;
      const absent = issue.cls === "omitted_word" || issue.cls === "skipped_passage";
      const a = obs[absent ? issue.obsFrom - 1 : issue.obsFrom], b = obs[absent ? issue.obsFrom : issue.obsTo - 1];
      const gapFrom = a && b ? absent ? a.end + 1 : a.start : 0;
      const gapTo = a && b ? absent ? b.start : b.end + 1 : 0;
      const { silenceMean, speechMean, nonSpeechMean } = a && b ? heads.stats(gapFrom, gapTo) : {};
      const stats = { ...heads.stats(f0, f1), entropy: meanEntropy(f0, f1), silenceMean, speechMean, nonSpeechMean };
      const shortWord = issue.cls === "omitted_word" && words[issue.last].end - words[issue.word].start <= 3;
      const gapMs = absent && a && b && frameMs > 0 ? Math.max(0, gapTo - gapFrom) * frameMs : void 0;
      return gate({ cls: issue.cls, llrFinal: llr, llrInter1, need, stats, shortWord, gapMs }, gating).pass;
    };
    const flankHeld = (issue) => {
      if (!flankAnchor || trackerLocked || !declared || !passage) return true;
      const anchored = (wi) => {
        const need = Math.min(ONSET, words[wi].end - words[wi].start);
        let n = 0;
        for (const s of steps) if (s.op === "diag" && index.wordAt(s.ref) === wi && ref[s.ref] === obs[s.obs]?.p) n++;
        return n >= need;
      };
      const before = prevWord(issue.word);
      const after = issue.cls === "added_word" ? issue.word : nextWord(issue.last);
      const inside = (wi) => wi >= passage.from && wi <= passage.to;
      const flanks = [before < issue.word ? before : -1, after < words.length ? after : -1].filter((wi) => wi >= 0 && inside(wi));
      return flanks.length > 0 && flanks.every(anchored);
    };
    const waqfEdge = new Set("\u06E6\u06E5\u06BA\u06FE\u0687\u06DC\u0619");
    const stripEdge = (s) => {
      let a = 0, b = s.length;
      while (a < b && waqfEdge.has(s[a])) a++;
      while (b > a && waqfEdge.has(s[b - 1])) b--;
      return s.slice(a, b);
    };
    const heardSpan = (issue) => {
      const from = Math.max(0, issue.obsFrom);
      const to = Math.min(obs.length, issue.obsTo);
      const live2 = from < to ? obs.slice(from, to).filter((p) => !p.junk).map((p) => p.p).join("") : "";
      return stripEdge(live2 || issue.observed || "");
    };
    const consonantCount = (s) => collapseHeld([...s]).filter((p) => CONSONANTS.has(p)).length;
    const lastManner = (phones) => {
      const bare = stripEdge(phones);
      for (let i = bare.length - 1; i >= 0; i--) {
        const m = MANNER[bare[i]];
        if (m) return m;
      }
      return null;
    };
    const pausalManner = (wi) => lastManner(index.isolatedWordForms?.[wi] || ref.slice(words[wi].start, words[wi].end));
    const heardSure = (issue) => issue.manner === true || clarity(issue) >= minConfidence;
    const supportNeed = (issue) => {
      const weak = issue.cls === "wrong_word" && changedClarity(issue) < UNSURE;
      if (issue.manner) return weak ? 2 * support : support;
      if (issue.stringPath) {
        const heard = heardSpan(issue);
        const written = ref.slice(words[issue.word].start, words[issue.last].end);
        if (consonantCount(heard) <= consonantCount(written) && lexical.surplusWord(issue.word, heard) === null) return 2 * support;
      }
      return weak ? 2 * support : support;
    };
    const changedClarity = (issue) => {
      const heard = obs.slice(Math.max(0, issue.obsFrom), issue.obsTo);
      const changed = align(ref.slice(words[issue.word].start, words[issue.last].end), heard.map((p) => p.p).join("")).flatMap((o) => o.op === "sub" || o.op === "ins" ? [heard[o.obsAt].conf] : []);
      return changed.length ? changed.reduce((a, c) => a + c, 0) / changed.length : 1;
    };
    const continuationFit = (issue, cutAt, to) => {
      const from = words[issue.word]?.start;
      if (from === void 0 || cutAt <= from || from >= hi || cutAt > hi) return null;
      const heard = obs.slice(issue.obsTo, to).map((p) => p.p).join("");
      return issueDropFit(ref.slice(from, hi), ref.slice(cutAt, hi), heard);
    };
    const insertionFit = (issue, to) => {
      const from = words[issue.word]?.start;
      if (from === void 0 || issue.obsTo <= issue.obsFrom || to <= issue.obsTo || from >= hi) return null;
      const heard = obs.slice(issue.obsFrom, to).map((p) => p.p).join("");
      const kept = obs.slice(issue.obsTo, to).map((p) => p.p).join("");
      return insertionDropFit(ref.slice(from, hi), heard, kept);
    };
    const sealAll = (out) => {
      for (const o of [...open.values()]) {
        open.delete(o.issue.word);
        decided.add(o.issue.word);
        out.push(event(o, "uncertain"));
      }
    };
    const sealOpen = (out, skip) => {
      const ordered = [...open.values()].sort((a, b) => a.issue.obsFrom - b.issue.obsFrom);
      const keep = /* @__PURE__ */ new Set();
      for (const o of ordered) {
        const next = ordered.find((x) => x.issue.obsFrom > o.issue.obsTo);
        const to = next ? next.issue.obsFrom : obs.length;
        const fit = continuationFit(o.issue, words[o.issue.word].end, to);
        const inserted = o.issue.cls === "added_word" ? insertionFit(o.issue, to) : null;
        if (fit?.explains || inserted?.explains) keep.add(o.issue.word);
      }
      for (const o of [...open.values()]) {
        if (keep.has(o.issue.word) || skip?.has(o.issue.word)) continue;
        open.delete(o.issue.word);
        decided.add(o.issue.word);
        out.push(event(o, "uncertain"));
      }
    };
    const noteSpan = (wi) => {
      if (wi < 0) return;
      for (const s of allSpans) {
        const id = spanId(s);
        if (resolvedSpans.has(id) || watching.has(id)) continue;
        if (s.starts.some((st) => wi >= st && wi < st + s.length)) watching.add(id);
      }
    };
    const heldSlot = (wi) => {
      for (const id of watching) {
        if (resolvedSpans.has(id)) continue;
        const s = spanById.get(id);
        if (!s) continue;
        for (const st of s.starts) for (const off of s.slots) if (st + off === wi) return true;
      }
      return false;
    };
    const slotWords = () => {
      const out = /* @__PURE__ */ new Set();
      for (const id of watching) {
        if (resolvedSpans.has(id)) continue;
        const s = spanById.get(id);
        if (!s) continue;
        for (const st of s.starts) for (const off of s.slots) out.add(st + off);
      }
      return out;
    };
    const resolveWatching = () => {
      for (const id of watching) resolvedSpans.add(id);
      watching.clear();
    };
    const sureOf = (o) => (declared && !latched || trackerLocked) && heardSure(o.issue) && supported(o.issue) !== false && flankHeld(o.issue);
    const releaseFrozen = (out, drop, from = -1, end = Infinity) => {
      for (const [wi, f] of [...frozen]) {
        if (wi < from || wi >= end) continue;
        frozen.delete(wi);
        decided.add(f.o.issue.word);
        out.push(event(f.o, drop ? "resolved" : f.sure ? "confirmed" : "uncertain"));
      }
    };
    const freezeSlot = (wi, o) => {
      if (frozen.has(wi)) return;
      frozen.set(wi, { o, sure: sureOf(o) });
      open.delete(wi);
    };
    const spanStillOpen = (wi) => {
      for (const id of watching) {
        if (resolvedSpans.has(id)) continue;
        const s = spanById.get(id);
        if (!s) continue;
        if (s.starts.some((st) => wi >= st && wi < st + s.length + 4)) return true;
      }
      return false;
    };
    const rebase = (from, to, out) => {
      const span = allSpans.find((s) => s.starts.includes(from) && s.starts.includes(to));
      if (!span || anchor === null) return;
      const delta = to - from;
      const end = from + span.length;
      const slotAt = new Set(span.slots.map((off) => from + off));
      for (const wi of [...open.keys()]) {
        if (wi < from || wi >= end) continue;
        const o = open.get(wi);
        open.delete(wi);
        if (slotAt.has(wi)) out.push(event(o, "resolved"));
        else {
          const moved = o.issue.word + delta;
          if (decided.has(moved)) {
            decided.add(o.issue.word);
            out.push(event(o, "resolved"));
          } else {
            const issue = { ...o.issue, word: moved, last: o.issue.last + delta };
            open.set(issue.word, { ...o, issue });
          }
        }
      }
      releaseFrozen(out, true, from, end);
      for (const w of [...decided]) if (w >= from && w < end && !slotAt.has(w)) decided.add(w + delta);
      for (const [w, last] of [...ledgerSpans]) {
        if (w < from || w >= end) continue;
        ledgerSpans.delete(w);
        if (!slotAt.has(w)) ledgerSpans.set(w + delta, last + delta);
      }
      for (const sk of [...confirmedSkips]) {
        if (sk.word >= from && sk.word < end && !slotAt.has(sk.word)) {
          confirmedSkips.push({ word: sk.word + delta, last: sk.last + delta });
        }
      }
      if (anchor >= from && anchor <= end) anchor += delta;
      else if (anchor < from) anchor = to;
      if (furthest >= from && furthest < end) furthest += delta;
      if (furthest < anchor) furthest = anchor;
      if (passage) {
        passage.from += delta;
        passage.to = Math.max(passage.from, passage.to + delta);
      }
      clearLedger();
      const ayah = ayahOf[anchor];
      lo = words[ayahFirst[Math.max(0, ayah - 1)]].start;
      const far = ayahOf[Math.max(anchor, furthest)];
      hi = words[ayahLast[Math.min(ayahLast.length - 1, far + AHEAD_AYAHS2)]].end;
    };
    const dropAnchor = (out) => {
      for (const wi of [...ledgerIssues.keys()]) {
        const o = open.get(wi);
        ledgerIssues.delete(wi);
        if (!o) continue;
        open.delete(wi);
        decided.add(wi);
        const finalState = sureOf(o) ? "confirmed" : "uncertain";
        if (o.issue.cls === "skipped_passage" && finalState === "confirmed") {
          confirmedSkips.push({ word: o.issue.word, last: o.issue.last });
        }
        out.push(event(o, finalState));
      }
      sealAll(out);
      anchor = null;
      furthest = -1;
      obs = obs.slice(-AFTER_DROP);
    };
    const clearLedger = () => {
      readAyah.clear();
      lockedAyah.clear();
      settled = -1;
      lockSurah = -1;
      pendingGap = null;
      ledgerIssues.clear();
    };
    const growSpan = (map, ayah, word, frameFrom, frameTo) => {
      const h = map.get(ayah);
      if (!h) map.set(ayah, { wordFrom: word, wordTo: word, frameFrom, frameTo });
      else {
        h.wordFrom = Math.min(h.wordFrom, word);
        h.wordTo = Math.max(h.wordTo, word);
        h.frameFrom = Math.min(h.frameFrom, frameFrom);
        h.frameTo = Math.max(h.frameTo, frameTo);
      }
    };
    const ayahText = (ayah) => {
      const ws = wordSkeletons(index);
      let s = "";
      if (ws) {
        const skels = ws.skels;
        for (let i = ayahFirst[ayah]; i <= ayahLast[ayah]; i++) s += `${skels[i]}\0`;
      } else {
        for (let i = ayahFirst[ayah]; i <= ayahLast[ayah]; i++) s += `${letterSkeleton(index.wordText?.[i] ?? "")}\0`;
      }
      return s || ref.slice(words[ayahFirst[ayah]].start, words[ayahLast[ayah]].end);
    };
    const copyText = copyTextOf(index);
    const wordPhones = (from, to) => {
      const out = [];
      for (let i = from; i <= to; i++) out.push(ref.slice(words[i].start, words[i].end));
      return out;
    };
    const spanFrames = (ayah) => readAyah.get(ayah) ?? lockedAyah.get(ayah);
    const ledgerFloor = () => {
      if (!pendingGap || !frames) return null;
      const span = spanFrames(pendingGap.left);
      return span ? span.frameFrom : null;
    };
    const closeGap = (out, issues, left, right, force) => {
      if (!frames || frames.startFrame < 0 || words[ayahFirst[left]].surah !== words[ayahFirst[right]].surah) return;
      const rightLock = lockedAyah.get(right);
      const rightRead = readAyah.get(right);
      const wordTo = Math.max(rightLock?.wordTo ?? -1, rightRead?.wordTo ?? -1);
      if (!force && wordTo < ayahLast[right] && settled <= right) return;
      if (pendingGap && pendingGap.left === left && pendingGap.right === right) pendingGap = null;
      const leftSpan = spanFrames(left);
      const rightTo = Math.max(rightLock?.frameTo ?? 0, rightRead?.frameTo ?? 0);
      if (!leftSpan || wordTo < ayahFirst[right] || rightTo <= leftSpan.frameFrom) return;
      if (leftSpan.frameFrom < frames.startFrame || rightTo > frames.endFrame) return;
      const leftTo = Math.max(leftSpan.wordTo, lockedAyah.get(left)?.wordTo ?? -1);
      const leftWords = wordPhones(Math.max(ayahFirst[left], leftSpan.wordFrom), Math.min(ayahLast[left], leftTo));
      const rightWords = wordPhones(ayahFirst[right], Math.min(ayahLast[right], wordTo));
      const idOf = (p) => tokenId.get(p) ?? 0;
      let at = 0;
      const boundary = rightLock?.frameFrom ?? rightRead?.frameFrom ?? rightTo;
      for (let i = 0; i < obs.length; i++) if (obs[i].start < boundary) at = i;
      for (let a = left + 1; a < right; a++) {
        if (ayahFinished(a) || ledgerDone.has(a)) continue;
        if (ayahText(a) === ayahText(left) || ayahText(a) === ayahText(right)) continue;
        const n = words.slice(ayahFirst[a], ayahLast[a] + 1).filter((w) => w.end > w.start).length;
        if (n < 3) continue;
        const margin = absenceMargin(frames, idOf, [leftWords, wordPhones(ayahFirst[a], ayahLast[a]), rightWords], 1, leftSpan.frameFrom, rightTo);
        ledgerDone.add(a);
        if (margin === null || margin < PHRASE_SWITCH) continue;
        const wi = ayahFirst[a];
        if (decided.has(wi) || heldSlot(wi) || overlapsConfirmedSkip(wi, ayahLast[a])) continue;
        const openIssue = open.get(wi);
        if (openIssue && openIssue.issue.cls !== "wrong_word" && openIssue.issue.cls !== "omitted_word") {
          if (openIssue.issue.cls === "skipped_passage") ledgerSpans.set(wi, ayahLast[a]);
          continue;
        }
        const existing = issues.get(wi);
        if (existing && existing.cls !== "wrong_word" && existing.cls !== "omitted_word") {
          if (existing.cls === "skipped_passage") ledgerSpans.set(wi, ayahLast[a]);
          continue;
        }
        if (openIssue) {
          open.delete(wi);
          out.push(event(openIssue, "resolved"));
        }
        const issue = { cls: "skipped_passage", word: wi, last: ayahLast[a], obsFrom: at, obsTo: at };
        ledgerIssues.set(wi, issue);
        ledgerSpans.set(wi, issue.last);
        issues.set(wi, issue);
      }
    };
    const keepLedger = (issues) => {
      for (const [wi, issue] of [...ledgerIssues]) {
        if (decided.has(wi) || ayahFinished(ayahOf[wi])) {
          ledgerIssues.delete(wi);
          if (!decided.has(wi)) ledgerSpans.delete(wi);
          continue;
        }
        const now = issues.get(wi);
        if (!now || now.cls === "wrong_word" || now.cls === "omitted_word") issues.set(wi, issue);
      }
    };
    const ayahFinished = (ayah) => (lockedAyah.get(ayah)?.wordTo ?? -1) >= ayahLast[ayah] || (readAyah.get(ayah)?.wordTo ?? -1) >= ayahLast[ayah];
    const noteLock = () => {
      if (cursor < 0 || !obs.length) return;
      const ayah = ayahOf[cursor];
      const surah = words[ayahFirst[ayah]].surah;
      const from = obs[Math.min(chunkFrom, obs.length - 1)];
      const to = obs.at(-1);
      growSpan(lockedAyah, ayah, cursor, from.start, to.end + 1);
      if (surah !== lockSurah) {
        settled = -1;
        lockSurah = surah;
        pendingGap = null;
      }
      if (settled < 0) {
        if (ayahFinished(ayah)) settled = ayah;
        return;
      }
      if (ayah > settled + 1 && pendingGap?.right !== ayah && words[ayahFirst[settled]].surah === surah && ayah - settled <= AHEAD_AYAHS2 + 1) {
        pendingGap = { left: settled, right: ayah };
      }
      if (ayahFinished(ayah) && ayah > settled) settled = ayah;
    };
    const setWindow = () => {
      const a = ayahOf[anchor];
      lo = words[ayahFirst[Math.max(0, a - 1)]].start;
      const cursorAyah = cursor >= 0 && words[cursor].surah === words[anchor].surah && ayahOf[cursor] >= a && ayahOf[cursor] - a <= 6 ? ayahOf[cursor] : a;
      const f = Math.max(ayahOf[Math.max(anchor, furthest)], cursorAyah);
      hi = words[ayahLast[Math.min(ayahLast.length - 1, f + AHEAD_AYAHS2)]].end;
    };
    let costLo = -1;
    let costHi = -1;
    let delCost = new Float64Array(0);
    const rowCosts = /* @__PURE__ */ new Map();
    const dp = {
      lo: -1,
      hi: -1,
      a0: -1,
      lead: -1,
      rows: 0,
      d: new Float64Array(0),
      op: new Uint8Array(0),
      jumpFrom: new Int32Array(0),
      heard: [],
      junk: []
    };
    const costsFor = (p) => {
      let c = rowCosts.get(p);
      if (!c) {
        const n = hi - lo;
        c = { sub: new Float64Array(n), ins: new Float64Array(n + 1) };
        for (let i = 0; i < n; i++) c.sub[i] = subCost(ref[lo + i], p);
        for (let i = 0; i <= n; i++) c.ins[i] = insertionCost(ref, lo + i, p, hi);
        rowCosts.set(p, c);
      }
      return c;
    };
    const align2 = () => {
      if (lo !== costLo || hi !== costHi) {
        costLo = lo;
        costHi = hi;
        rowCosts.clear();
        delCost = new Float64Array(hi - lo);
        for (let i2 = 0; i2 < hi - lo; i2++) {
          const at = lo + i2;
          delCost[i2] = ref[at] === ref[at - 1] || ref[at] === ref[at + 1] ? HELD3 : deletionCost(ref, at);
        }
      }
      const a0 = words[anchor].start - lo;
      const n = hi - lo;
      const m = obs.length;
      const w = n + 1;
      if (dp.lo !== lo || dp.hi !== hi || dp.a0 !== a0 || dp.lead !== lead) {
        dp.lo = lo;
        dp.hi = hi;
        dp.a0 = a0;
        dp.lead = lead;
        dp.rows = 0;
      }
      let kept = Math.min(dp.rows, m);
      for (let j2 = 0; j2 < kept; j2++) {
        const h = obs[j2];
        if (dp.heard[j2] !== h || dp.junk[j2] !== !!h.junk) {
          kept = j2;
          break;
        }
      }
      if ((m + 1) * w > dp.d.length) {
        const size = 2 * (m + 1) * w;
        const d2 = new Float64Array(size);
        const op2 = new Uint8Array(size);
        d2.set(dp.d.subarray(0, (kept + 1) * w));
        op2.set(dp.op.subarray(0, (kept + 1) * w));
        dp.d = d2;
        dp.op = op2;
      }
      if (m + 1 > dp.jumpFrom.length) {
        const jumpFrom2 = new Int32Array(2 * (m + 1));
        jumpFrom2.set(dp.jumpFrom.subarray(0, kept + 1));
        dp.jumpFrom = jumpFrom2;
      }
      const { d, op, jumpFrom } = dp;
      let startCount = 0;
      const starts = new Int32Array(n + 1);
      const between = new Uint8Array(n + 1);
      for (let i2 = 0; i2 <= n; i2++) {
        if (isWordStart(lo + i2)) {
          starts[startCount++] = i2;
          between[i2] = 1;
        }
      }
      between[n] = 1;
      const jumps = (j2) => {
        const row = j2 * w;
        let k = 0;
        let low = d[row];
        for (let i2 = 1; i2 <= n; i2++) {
          const v = d[row + i2];
          if (v < low) {
            low = v;
            k = i2;
          }
        }
        jumpFrom[j2] = k;
        const via = low + JUMP;
        for (let x = 0; x < startCount; x++) {
          const at = row + starts[x];
          if (via < d[at]) {
            d[at] = via;
            op[at] = OP_JUMP;
          }
        }
      };
      if (dp.rows === 0 || kept === 0) {
        d.fill(INF2, 0, w);
        op.fill(OP_START, 0, w);
        d[a0] = 0;
        op[a0] = OP_START;
        for (let i2 = a0 + 1; i2 <= n; i2++) {
          d[i2] = d[i2 - 1] + delCost[i2 - 1];
          op[i2] = OP_DEL;
        }
        jumps(0);
      }
      for (let j2 = kept + 1; j2 <= m; j2++) {
        const p = obs[j2 - 1].p;
        const { sub, ins: insCost } = costsFor(p);
        const noise = p === obs[j2 - 2]?.p ? HELD3 : UNIT;
        const row = j2 * w;
        const prev = row - w;
        const junk = obs[j2 - 1].junk;
        const leadAt = j2 <= lead ? a0 : -1;
        {
          const ins = d[prev] + (junk && between[0] ? PHRASE2 : leadAt === 0 ? LEAD : insCost[0] < noise ? insCost[0] : noise);
          d[row] = ins < INF2 ? ins : INF2;
          op[row] = ins < INF2 && leadAt === 0 ? OP_LEAD : OP_INS;
        }
        let left = d[row];
        for (let i2 = 1; i2 <= n; i2++) {
          let best = d[prev + i2 - 1] + sub[i2 - 1];
          let o = OP_DIAG;
          let extra;
          if (junk && between[i2]) extra = PHRASE2;
          else if (i2 === leadAt) extra = LEAD;
          else {
            const c = insCost[i2];
            extra = c < noise ? c : noise;
          }
          const ins = d[prev + i2] + extra;
          if (ins < best) {
            best = ins;
            o = i2 === leadAt ? OP_LEAD : OP_INS;
          }
          const del = left + delCost[i2 - 1];
          if (del < best) {
            best = del;
            o = OP_DEL;
          }
          d[row + i2] = best;
          op[row + i2] = o;
          left = best;
        }
        jumps(j2);
      }
      dp.heard.length = m;
      dp.junk.length = m;
      for (let j2 = kept; j2 < m; j2++) {
        dp.heard[j2] = obs[j2];
        dp.junk[j2] = !!obs[j2].junk;
      }
      dp.rows = m;
      let i = 0;
      for (let k = 1; k <= n; k++) if (d[m * w + k] < d[m * w + i]) i = k;
      const steps2 = [];
      let j = m;
      for (; ; ) {
        const o = op[j * w + i];
        if (o === OP_START) break;
        if (o === OP_INS) steps2.push({ op: "ins", at: lo + i, obs: --j });
        else if (o === OP_LEAD) steps2.push({ op: "lead", obs: --j });
        else if (o === OP_DIAG) steps2.push({ op: "diag", ref: lo + --i, obs: --j });
        else if (o === OP_DEL) steps2.push({ op: "del", ref: lo + --i });
        else {
          steps2.push({ op: "jump" });
          i = jumpFrom[j];
        }
      }
      return steps2.reverse();
    };
    const markPhrases = (from) => {
      for (let end = from + 1; end <= obs.length; end++) {
        for (const p of phrases) {
          const start = Math.max(0, end - Math.ceil(p.length * 1.6) - 4);
          const tail = obs.slice(start, end).map((x) => x.p).join("");
          const a = alignSubstring(tail, 0, tail.length, p, () => true);
          if (!a || a.end < tail.length - 1 || a.cost / UNIT / p.length > PHRASE_MAX_COST2) continue;
          if (anchor !== null) {
            const text = alignSubstring(ref, lo, hi, tail.slice(a.start), () => true);
            if (text && text.cost <= a.cost) continue;
          }
          for (let k = start + a.start; k < end; k++) obs[k].junk = true;
        }
      }
    };
    const charge = (v, cost) => {
      v.cost += cost;
      if (cost >= UNIT) v.hard++;
    };
    const subCharge = (r, p) => r === p ? 0 : CONSONANTS.has(r) && CONSONANTS.has(p) ? subCost(r, p) : SOFT;
    const delCharge = (at) => ref[at] === ref[at - 1] || ref[at] === ref[at + 1] ? HELD3 : CONSONANTS.has(ref[at]) ? UNIT : SOFT;
    const insCharge = (at, p, prev) => p === ref[at - 1] || p === ref[at] || p === prev ? HELD3 : CONSONANTS.has(p) ? UNIT : SOFT;
    const chargeAlign = (wi, from, to) => {
      const start = words[wi].start;
      const n = words[wi].end - start;
      const m = Math.max(0, to - from);
      const W = m + 1;
      const cost = new Float64Array((n + 1) * W);
      const back = new Int32Array((n + 1) * W);
      const kind = new Uint8Array((n + 1) * W);
      for (let j = 1; j <= m; j++) {
        cost[j] = cost[j - 1] + insCharge(start, obs[from + j - 1].p, obs[from + j - 2]?.p);
        back[j] = j - 1;
        kind[j] = OP_INS;
      }
      for (let i = 1; i <= n; i++) {
        const at = start + i - 1;
        const del = delCharge(at);
        const row = i * W;
        const above = row - W;
        cost[row] = cost[above] + del;
        back[row] = above;
        kind[row] = OP_DEL;
        for (let j = 1; j <= m; j++) {
          const p = obs[from + j - 1].p;
          const sub = subCharge(ref[at], p);
          let best = cost[above + j - 1] + sub;
          let b = above + j - 1;
          let k = OP_DIAG;
          const dcost = cost[above + j] + del;
          if (dcost < best) {
            best = dcost;
            b = above + j;
            k = OP_DEL;
          }
          const icost = cost[row + j - 1] + insCharge(at + 1, p, obs[from + j - 2]?.p);
          if (icost < best) {
            best = icost;
            b = row + j - 1;
            k = OP_INS;
          }
          cost[row + j] = best;
          back[row + j] = b;
          kind[row + j] = k;
        }
      }
      const path = [];
      for (let cell = n * W + m; cell > 0; ) {
        const i = Math.floor(cell / W);
        const j = cell % W;
        const how = kind[cell];
        if (how === OP_DIAG) path.push({ op: "diag", ref: start + i - 1, obs: from + j - 1 });
        else if (how === OP_DEL) path.push({ op: "del", ref: start + i - 1 });
        else path.push({ op: "ins", at: start + i, obs: from + j - 1 });
        cell = back[cell];
      }
      path.reverse();
      return path;
    };
    const wrong = (v, last = v.word) => {
      let weight = 0;
      let consonants2 = 0;
      for (let k = words[v.word].start; k < words[last].end; k++) {
        const hard = CONSONANTS.has(ref[k]);
        weight += hard ? UNIT : SOFT;
        if (hard) consonants2++;
      }
      const length = words[last].end - words[v.word].start;
      return v.cost / (weight * v.covered / length) > WRONG && v.hard >= Math.max(1, Math.min(MIN_HARD, consonants2));
    };
    const skeleton = (wi) => [...ref.slice(words[wi].start, words[wi].end)].filter((p) => CONSONANTS.has(p)).join("");
    const hasConsonant = (wi) => [...ref.slice(words[wi].start, words[wi].end)].some((p) => CONSONANTS.has(p));
    const scoreGap = (from, to, said) => {
      const start = words[from].start;
      const end = words[to].end;
      const v = { word: from, covered: end - start, consumed: said.length, cost: 0, hard: 0, kept: 0, obsFrom: 0, obsTo: 0 };
      const a = alignSubstring(ref, start, end, said.map((p) => p.p).join(""), (o) => o === start, { strictStart: true });
      if (!a) return { ...v, cost: Infinity, hard: Infinity };
      let at = start;
      for (const o of a.path) {
        if (o.op === "ins") charge(v, insCharge(at, o.obs, said[o.obsAt - 1]?.p));
        else {
          at = a.start + o.refAt + 1;
          charge(v, o.op === "del" ? delCharge(at - 1) : subCharge(o.ref, o.op === "sub" ? o.obs : o.ref));
        }
      }
      for (let k = a.end; k < end; k++) charge(v, delCharge(k));
      return v;
    };
    const edgeFit = (wi, heard, after, noise = false) => {
      const w = words[wi];
      const n = w.end - w.start;
      const r = (i) => after ? w.start + i : w.end - 1 - i;
      const pos = (i) => after ? w.start + i : w.end - i;
      const ins = (i, j) => {
        const cost = insertionCost(ref, pos(i), heard[j - 1], w.end);
        return noise ? Math.min(cost, heard[j - 1] === heard[j - 2] ? HELD3 : UNIT) : cost;
      };
      const del = (i) => noise && (ref[r(i)] === ref[r(i) - 1] || ref[r(i)] === ref[r(i) + 1]) ? HELD3 : deletionCost(ref, r(i));
      let row = new Float64Array(heard.length + 1);
      for (let j = 1; j <= heard.length; j++) row[j] = row[j - 1] + ins(0, j);
      for (let i = 1; i <= n; i++) {
        const next = new Float64Array(heard.length + 1);
        next[0] = row[0] + del(i - 1);
        for (let j = 1; j <= heard.length; j++) {
          next[j] = Math.min(
            row[j - 1] + subCost(ref[r(i - 1)], heard[j - 1]),
            row[j] + del(i - 1),
            next[j - 1] + ins(i, j)
          );
        }
        row = next;
      }
      return row;
    };
    const resplit = (issue, v, after) => {
      if (v.obsFrom < 0) return;
      const at = [];
      for (let k = v.obsFrom; k < v.obsTo; k++) if (!obs[k].junk) at.push(k);
      if (!after) at.reverse();
      const heard = at.map((k) => obs[k].p);
      const keep = at.filter((k) => k < issue.obsFrom || k >= issue.obsTo).map((k) => obs[k].p);
      const now = edgeFit(v.word, keep, after)[keep.length];
      const fit = edgeFit(v.word, heard, after);
      let best = -1;
      for (let s = 0; s + MIN_ADDED2 + 1 <= heard.length; s++) {
        if (heard.slice(s).filter((p) => CONSONANTS.has(p)).length < 2) continue;
        if (best < 0 || fit[s] < fit[best]) best = s;
      }
      if (best < 0 || fit[best] > now) return;
      const rest = at.slice(best).sort((a, b) => a - b);
      issue.obsFrom = rest[0];
      issue.obsTo = rest.at(-1) + 1;
      issue.observed = rest.map((k) => obs[k].p).join("");
    };
    const wordSteps = (wi, from, to) => {
      const word = words[wi], n = word.end - word.start, m = to - from, width = m + 1;
      const d = new Float64Array((n + 1) * width);
      const op = new Uint8Array(d.length);
      const ins = (at, j2) => Math.min(insertionCost(ref, at, obs[from + j2 - 1].p, word.end), obs[from + j2 - 1].p === obs[from + j2 - 2]?.p ? HELD3 : UNIT);
      const del = (at) => ref[at] === ref[at - 1] || ref[at] === ref[at + 1] ? HELD3 : deletionCost(ref, at);
      for (let j2 = 1; j2 <= m; j2++) {
        d[j2] = d[j2 - 1] + ins(word.start, j2);
        op[j2] = OP_INS;
      }
      for (let i2 = 1; i2 <= n; i2++) {
        const row = i2 * width, prev = row - width, at = word.start + i2 - 1;
        d[row] = d[prev] + del(at);
        op[row] = OP_DEL;
        for (let j2 = 1; j2 <= m; j2++) {
          const p = obs[from + j2 - 1].p;
          d[row + j2] = d[prev + j2 - 1] + subCost(ref[at], p);
          op[row + j2] = OP_DIAG;
          const deletion = d[prev + j2] + del(at);
          if (deletion < d[row + j2]) {
            d[row + j2] = deletion;
            op[row + j2] = OP_DEL;
          }
          const insertion = d[row + j2 - 1] + ins(at + 1, j2);
          if (insertion < d[row + j2]) {
            d[row + j2] = insertion;
            op[row + j2] = OP_INS;
          }
        }
      }
      const path = [];
      let i = n, j = m;
      while (i || j) {
        const o = op[i * width + j];
        if (o === OP_DIAG) path.push({ op: "diag", ref: word.start + --i, obs: from + --j });
        else if (o === OP_DEL) path.push({ op: "del", ref: word.start + --i });
        else path.push({ op: "ins", at: word.start + i, obs: from + --j });
      }
      return path.reverse();
    };
    const fitSpan = (reference, from, to) => {
      const n = reference.length, m = to - from;
      if (!n || m < 0 || from < 0 || to > obs.length) return null;
      const width = m + 1;
      const d = new Float64Array((n + 1) * width);
      const op = new Uint8Array(d.length);
      const ps = new Array(m + 1);
      const noise = new Float64Array(m + 1);
      const plain = new Float64Array(m + 1);
      for (let j2 = 1; j2 <= m; j2++) {
        const p = obs[from + j2 - 1].p;
        ps[j2] = p;
        noise[j2] = p === obs[from + j2 - 2]?.p ? HELD3 : UNIT;
        const c = insertionCost("", 0, p, 0);
        plain[j2] = c < noise[j2] ? c : noise[j2];
      }
      const ins = (at, j2) => {
        const p = ps[j2];
        if (!(at > 0 && reference[at - 1] === p || at < n && reference[at] === p)) return plain[j2];
        return Math.min(insertionCost(reference, at, p, n), noise[j2]);
      };
      const del = (at) => reference[at] === reference[at - 1] || reference[at] === reference[at + 1] ? HELD3 : deletionCost(reference, at);
      const subRows2 = /* @__PURE__ */ new Map();
      for (let j2 = 1; j2 <= m; j2++) {
        d[j2] = d[j2 - 1] + ins(0, j2);
        op[j2] = OP_INS;
      }
      for (let i2 = 1; i2 <= n; i2++) {
        const row = i2 * width, prev = row - width, at = i2 - 1;
        const r = reference[at];
        let sub = subRows2.get(r);
        if (!sub) {
          sub = new Float64Array(m + 1);
          for (let j2 = 1; j2 <= m; j2++) sub[j2] = subCost(r, ps[j2]);
          subRows2.set(r, sub);
        }
        const removal = del(at);
        d[row] = d[prev] + removal;
        op[row] = OP_DEL;
        for (let j2 = 1; j2 <= m; j2++) {
          let best = d[prev + j2 - 1] + sub[j2];
          let o = OP_DIAG;
          const deletion = d[prev + j2] + removal;
          if (deletion < best) {
            best = deletion;
            o = OP_DEL;
          }
          const insertion = d[row + j2 - 1] + ins(at + 1, j2);
          if (insertion < best) {
            best = insertion;
            o = OP_INS;
          }
          d[row + j2] = best;
          op[row + j2] = o;
        }
      }
      const matches = [];
      let i = n, j = m;
      while (i || j) {
        const o = op[i * width + j];
        if (o === OP_DIAG) matches.push({ refAt: --i, obs: from + --j });
        else if (o === OP_DEL) i--;
        else if (j) j--;
        else break;
      }
      return { cost: d[n * width + m], matches };
    };
    const suffixUnspoken = (formLength, matches) => {
      if (frameMs <= 0) return false;
      let stemEnd = -1, onsetStart = Infinity;
      for (const m of matches) {
        const ph = obs[m.obs];
        if (ph.conf < minConfidence) continue;
        if (m.refAt < formLength) stemEnd = Math.max(stemEnd, ph.end);
        else onsetStart = Math.min(onsetStart, ph.start);
      }
      return stemEnd >= 0 && onsetStart < Infinity && (onsetStart - stemEnd - 1) * frameMs < SUFFIX_HOLD_MS;
    };
    const judge = (steps2, recoverAdditions = true) => {
      const visits = [];
      const added = [];
      let cur = null;
      let block = [];
      let inner = [];
      let head = -1;
      const within = [];
      const flushInner = () => {
        const v = cur;
        if (!v || !inner.length) return void (inner = []);
        if (inner.length >= MIN_ADDED2 + 1 && inner.filter((k) => CONSONANTS.has(obs[k.obs].p)).length >= 2) {
          const w = words[v.word];
          const after = inner[0].at - w.start >= (w.end - w.start) / 2;
          const word = after ? nextWord(v.word) : v.word;
          const text = inner.map((k) => obs[k.obs].p).join("");
          const issue = { cls: "added_word", word, last: word, obsFrom: inner[0].obs, obsTo: inner.at(-1).obs + 1, observed: text };
          added.push(issue);
          within.push({ issue, v, after });
        } else for (const k of inner) charge(v, insCharge(k.at, obs[k.obs].p, obs[k.obs - 1]?.p));
        inner = [];
      };
      let stepAt = 0;
      const close = () => {
        flushInner();
        if (cur) visits.push(cur);
        cur = null;
      };
      for (; stepAt < steps2.length; stepAt++) {
        const s = steps2[stepAt];
        if (s.op === "jump") {
          close();
          block = [];
          continue;
        }
        if (s.op === "lead") continue;
        if (s.op === "ins") {
          const inside = cur && !isWordStart(s.at) && s.at > words[cur.word].start && s.at < words[cur.word].end;
          if (obs[s.obs].junk) continue;
          if (inside) {
            inner.push({ at: s.at, obs: s.obs });
            cur.obsTo = s.obs + 1;
            cur.stepTo = stepAt + 1;
          } else if (cur || visits.length) block.push(s.obs);
          continue;
        }
        const wi = index.wordAt(s.ref);
        if (!cur || cur.word !== wi) {
          const prev = cur;
          close();
          if (block.length >= MIN_ADDED2 && block.filter((k) => CONSONANTS.has(obs[k].p)).length >= 2 && prev && nextWord(prev.word) === wi) {
            const text = block.map((k) => obs[k].p).join("");
            added.push({ cls: "added_word", word: wi, last: wi, obsFrom: block[0], obsTo: block.at(-1) + 1, observed: text });
          }
          block = [];
          cur = { word: wi, covered: 0, consumed: 0, cost: 0, hard: 0, kept: 0, obsFrom: s.op === "diag" ? s.obs : -1, obsTo: -1, stepFrom: stepAt };
        }
        flushInner();
        const v = cur;
        v.stepTo = stepAt + 1;
        v.covered++;
        if (s.op === "diag") {
          if (v.obsFrom < 0) v.obsFrom = s.obs;
          v.obsTo = s.obs + 1;
          v.consumed++;
          charge(v, subCharge(ref[s.ref], obs[s.obs].p));
          if (ref[s.ref] === obs[s.obs].p && CONSONANTS.has(ref[s.ref])) v.kept++;
          head = wi;
        } else charge(v, delCharge(s.ref));
      }
      close();
      for (const x of within) resplit(x.issue, x.v, x.after);
      const length = (wi) => words[wi].end - words[wi].start;
      const counts = (v) => v.consumed > 0 && v.covered / length(v.word) >= MIN_COVERAGE && (hasConsonant(v.word) ? v.kept > 0 && v.consumed >= Math.min(2, length(v.word)) : true);
      const last = /* @__PURE__ */ new Map();
      const right = /* @__PURE__ */ new Set();
      for (const v of visits) {
        if (!counts(v) || v.word < anchor) continue;
        last.set(v.word, v);
        if (!wrong(v)) right.add(v.word);
      }
      for (const v of visits) {
        if (!counts(v) || wrong(v) || v.word < anchor || v.obsFrom < 0 || v.obsTo <= v.obsFrom) continue;
        growSpan(readAyah, ayahOf[v.word], v.word, obs[v.obsFrom].start, obs[v.obsTo - 1].end + 1);
      }
      if (recoverAdditions) {
        const original = visits.filter((v) => counts(v) && !wrong(v));
        const intact2 = original.filter((v) => lexical.matches(v.word, obs.slice(v.obsFrom, v.obsTo).map((p) => p.p).join("")));
        const repairs = [];
        const weight = (wi) => [...ref.slice(words[wi].start, words[wi].end)].reduce((n, p) => n + (CONSONANTS.has(p) ? UNIT : SOFT), 0);
        const pairs = original.slice(1).map((v, i) => [original[i], v, false]);
        for (let i = 1; i < intact2.length; i++) {
          pairs.push([intact2[i - 1], intact2[i], true]);
          if (i >= 2) {
            const left = intact2[i - 2], detour = intact2[i - 1], right2 = intact2[i];
            if (nextWord(left.word) === right2.word && detour.word > nextWord(right2.word) && !visits.some((v) => v.word === detour.word && v.obsTo <= left.obsFrom && v.obsFrom >= 0 && lexical.matches(v.word, obs.slice(v.obsFrom, v.obsTo).map((p) => p.p).join("")))) {
              pairs.push([left, right2, true]);
            }
          }
        }
        for (const [left, right2, strict] of pairs) {
          if (nextWord(left.word) !== right2.word || left.obsTo > right2.obsFrom || left.stepFrom === void 0 || right2.stepTo === void 0) continue;
          if (repairs.some((r2) => left.stepFrom < r2.to && right2.stepTo > r2.from)) continue;
          if (strict && open.get(right2.word)?.issue.cls !== "added_word" && intact2.filter((v) => v.obsFrom >= right2.obsTo).length > 1) continue;
          if (strict && visits.some((v) => v.word === left.word && v.obsFrom >= left.obsTo && v.obsTo <= right2.obsFrom && counts(v) && !wrong(v))) continue;
          if (open.get(right2.word)?.issue.cls === "wrong_word" || visits.some((v) => v.word === right2.word && v.obsFrom >= left.obsTo && v.obsFrom < right2.obsFrom)) continue;
          if (added.some((a2) => a2.word === right2.word && a2.obsFrom >= left.obsFrom && a2.obsTo <= right2.obsTo)) continue;
          const from = left.obsFrom, to = right2.obsTo;
          const represented = steps2.slice(left.stepFrom, right2.stepTo).flatMap((s) => "obs" in s ? [s.obs] : []);
          if (represented.length !== to - from || represented.some((oi, j) => oi !== from + j)) continue;
          const heard2 = obs.slice(from, to);
          if (heard2.some((p) => p.junk)) continue;
          const phones = heard2.map((p) => p.p), n = phones.length;
          const leftLength = words[left.word].end - words[left.word].start, rightLength = words[right2.word].end - words[right2.word].start;
          if (n < leftLength + rightLength + MIN_ADDED2) continue;
          const leftNow = phones.slice(0, left.obsTo - from), rightNow = phones.slice(right2.obsFrom - from).reverse();
          const leftLimit = Math.min(WRONG * weight(left.word), edgeFit(left.word, leftNow, true, true)[leftNow.length]);
          const rightLimit = Math.min(WRONG * weight(right2.word), edgeFit(right2.word, rightNow, false, true)[rightNow.length]);
          const l = edgeFit(left.word, phones, true, true), r = edgeFit(right2.word, [...phones].reverse(), false, true);
          let joined = Infinity;
          for (let a2 = 0; a2 <= n; a2++) joined = Math.min(joined, l[a2] + r[n - a2]);
          const consonants2 = [0];
          for (const p of phones) consonants2.push(consonants2.at(-1) + Number(CONSONANTS.has(p)));
          let best = null;
          for (let a2 = 1; a2 + MIN_ADDED2 < n; a2++) {
            if (l[a2] > leftLimit) continue;
            for (let b2 = a2 + MIN_ADDED2; b2 < n; b2++) {
              if (consonants2[b2] - consonants2[a2] < 2 || r[n - b2] > rightLimit) continue;
              const cost = l[a2] + r[n - b2];
              if (joined - cost < MIN_HARD * UNIT) continue;
              if (!best || cost < best.cost || cost === best.cost && b2 - a2 < best.b - best.a) best = { a: a2, b: b2, cost };
            }
          }
          if (!best || new Set(phones.slice(best.a, best.b).filter((p) => CONSONANTS.has(p))).size < 2) continue;
          const a = from + best.a, b = from + best.b;
          const insertion = Array.from({ length: b - a }, (_, j) => ({ op: "ins", at: words[right2.word].start, obs: a + j }));
          repairs.push({ from: left.stepFrom, to: right2.stepTo, path: [...wordSteps(left.word, from, a), ...insertion, ...wordSteps(right2.word, b, to)] });
        }
        if (repairs.length) {
          const repaired = [...steps2];
          for (const r of repairs.sort((a, b) => b.from - a.from)) repaired.splice(r.from, r.to - r.from, ...r.path);
          return judge(repaired, false);
        }
      }
      const stepEdits = [];
      const seen = [...last.keys()];
      const issues = /* @__PURE__ */ new Map();
      if (!seen.length) return null;
      const first = Math.min(...seen) + (fromLock ? 1 : 0);
      const reached = Math.max(...seen.filter((wi) => right.has(wi)), first);
      let gap = null;
      const flush = (after) => {
        if (!gap) return;
        const said = after ? obs.slice(gap.obsFrom, after.obsFrom) : [];
        const expected = words[gap.last].end - words[gap.word].start;
        if (said.length >= Math.max(MIN_ADDED2, expected / 2) && said.some((p) => CONSONANTS.has(p.p))) {
          if (wrong(scoreGap(gap.word, gap.last, said), gap.last)) {
            issues.set(gap.word, { ...gap, cls: "wrong_word", obsTo: after.obsFrom, observed: said.map((p) => p.p).join(""), stringPath: true });
          }
          gap = null;
          return;
        }
        const was = open.get(gap.word)?.issue.cls;
        if (!(gap.last < head || was === "omitted_word" || was === "skipped_passage")) return void (gap = null);
        if (rankOmission && gap.word === gap.last && after && !said.length && !issues.has(prevWord(gap.word))) {
          const y = gap.word;
          const x = prevWord(y);
          const left = prevWord(x);
          const seg = last.get(x);
          const leftV = last.get(left);
          if (ayahOf[x] === ayahOf[y] && seg && right.has(x) && seg.obsTo === gap.obsFrom && seg.obsFrom >= 0 && seg.stepFrom !== void 0 && seg.stepTo !== void 0 && leftV && right.has(left) && leftV.obsTo >= 0 && after.word === nextWord(y)) {
            const from = leftV.obsTo;
            const to = seg.obsTo;
            const budget = words[x].end - words[x].start + (words[y].end - words[y].start);
            const heard2 = to > from && to - from <= budget ? collapseHeld(obs.slice(from, to).filter((p) => !p.junk).map((p) => p.p)) : [];
            const written = (wi) => collapseHeld([...ref.slice(words[wi].start, words[wi].end)]);
            if (heard2.length && spanLogP(heard2, written(y), omissionChannel) > spanLogP(heard2, written(x), omissionChannel)) {
              const dels = [];
              for (let k = words[x].start; k < words[x].end; k++) dels.push({ op: "del", ref: k });
              let lo2 = seg.stepFrom;
              let hi2 = seg.stepTo;
              for (let k = 0; k < steps2.length; k++) {
                const s = steps2[k];
                const o = s.op === "diag" || s.op === "ins" || s.op === "lead" ? s.obs : -1;
                const at = s.op === "diag" || s.op === "del" ? s.ref : s.op === "ins" ? s.at : -1;
                const w = at >= 0 ? index.wordAt(at) : -1;
                if (o >= from && o < to || w === x || w === y) {
                  lo2 = Math.min(lo2, k);
                  hi2 = Math.max(hi2, k + 1);
                }
              }
              if (hi2 < steps2.length && steps2[hi2].op === "jump") {
                let k = hi2 + 1;
                while (k < steps2.length && (steps2[k].op === "jump" || steps2[k].op === "lead")) k++;
                const s = steps2[k];
                const at = s && (s.op === "diag" || s.op === "del") ? s.ref : s && s.op === "ins" ? s.at : -1;
                if (at >= 0 && index.wordAt(at) === after.word) hi2++;
              }
              stepEdits.push({ lo: lo2, hi: hi2, path: [...dels, ...chargeAlign(y, from, to)] });
              right.delete(x);
              issues.set(x, { cls: "omitted_word", word: x, last: x, obsFrom: from, obsTo: from });
              gap = null;
              return;
            }
          }
        }
        const onStart = (i) => ayahFirst[ayahOf[i.word]] === i.word;
        const alike = (a, b) => {
          const x = skeleton(a), y = skeleton(b);
          if (!x || !y || x === y) return false;
          const [longer, shorter] = x.length >= y.length ? [x, y] : [y, x];
          return longer.length === shorter.length + 1 && longer.endsWith(shorter);
        };
        const slide = (match) => {
          const out = [];
          let r = gap;
          for (let v = after; v && nextWord(r.last) === v.word && match(r.word, v.word); v = last.get(nextWord(v.word))) {
            r = { ...r, word: nextWord(r.word), last: v.word, obsFrom: v.obsTo, obsTo: v.obsTo };
            out.push(r);
          }
          let l = gap;
          for (let v = last.get(prevWord(l.word)); v && match(v.word, l.last); v = last.get(prevWord(v.word))) {
            l = { ...l, word: v.word, last: prevWord(l.last), obsFrom: v.obsFrom, obsTo: v.obsFrom };
            out.push(l);
          }
          return out;
        };
        const blankOwned = (from, to) => {
          if (!frames || frames.startFrame < 0 || from < frames.startFrame || to > frames.endFrame) return true;
          const owns = Math.log(0.5);
          for (let f = from; f < to; f++) if (frames.row(f)[0] < owns) return false;
          return true;
        };
        const anchored = (i) => {
          const at = i.obsFrom;
          if (at > 0 && at < obs.length && frameMs > 0) {
            const a = obs[at - 1].end + 1, b = obs[at].start;
            if (b - a >= minGapFrames(frameMs) && blankOwned(a, b)) return true;
          }
          return visits.some((v) => v.consumed > 0 && v.obsFrom >= 0 && v.covered / length(v.word) < MIN_COVERAGE && v.obsFrom <= at && at <= v.obsTo);
        };
        if (!onStart(gap)) {
          const today = slide((a, b) => skeleton(a) === skeleton(b)).find(onStart) ?? gap;
          const pauseSeam = onStart(today) ? void 0 : slide(alike).find((i) => onStart(i) && anchored(i));
          gap = pauseSeam ?? today;
        }
        const n = words.slice(gap.word, gap.last + 1).filter((x) => x.end > x.start).length;
        issues.set(gap.word, { ...gap, cls: n >= 3 ? "skipped_passage" : "omitted_word" });
        gap = null;
      };
      for (let wi = first, top = Math.max(...seen); wi <= top; wi++) {
        if (length(wi) === 0) continue;
        const v = last.get(wi);
        if (!v) {
          const before = [...last.values()].filter((x) => x.word < wi).reduce((a, x) => Math.max(a, x.obsTo), 0);
          if (gap) gap.last = wi;
          else gap = { cls: "omitted_word", word: wi, last: wi, obsFrom: before, obsTo: before };
          continue;
        }
        flush(v);
        if (wi === head && v.covered < length(wi)) continue;
        if (!right.has(wi)) {
          issues.set(wi, { cls: "wrong_word", word: wi, last: wi, obsFrom: v.obsFrom, obsTo: v.obsTo, observed: obs.slice(v.obsFrom, v.obsTo).map((p) => p.p).join(""), stringPath: true });
        }
      }
      flush();
      for (const a of added) if (a.word >= first && !issues.has(a.word)) issues.set(a.word, a);
      const candidates = [];
      const heard = (v) => obs.slice(v.obsFrom, v.obsTo).map((p) => p.p).join("");
      const complete = (v) => v.covered === length(v.word) && v.obsFrom >= 0 && v.stepFrom !== void 0 && v.stepTo !== void 0 && lexical.matches(v.word, heard(v));
      const intact = visits.filter((v) => counts(v) && !wrong(v) && complete(v));
      for (let i = 1; i < intact.length; i++) {
        const left = intact[i - 1], right2 = intact[i], wi = nextWord(left.word);
        if (wi < first || nextWord(wi) !== right2.word || left.obsTo >= right2.obsFrom || issues.has(wi)) continue;
        if ([left.obsTo, right2.obsFrom].some((at) => obs[at - 1]?.p === obs[at]?.p)) continue;
        if (visits.some((v) => v.word === wi && complete(v))) continue;
        if (added.some((a) => a.obsFrom < right2.obsTo && a.obsTo > left.obsFrom)) continue;
        const path = steps2.slice(left.stepFrom, right2.stepTo);
        if (path.some((s) => s.op === "jump" || s.op === "lead" || "ref" in s && (index.wordAt(s.ref) < left.word || index.wordAt(s.ref) > right2.word))) continue;
        const represented = path.flatMap((s) => "obs" in s ? [s.obs] : []);
        if (represented.length !== right2.obsTo - left.obsFrom || represented.some((oi, j) => oi !== left.obsFrom + j)) continue;
        if (obs.slice(left.obsFrom, right2.obsTo).some((p) => p.junk)) continue;
        const observed = obs.slice(left.obsTo, right2.obsFrom).map((p) => p.p).join("");
        if (lexical.alternative(wi, observed, {
          before: ayahOf[left.word] === ayahOf[wi] ? heard(left) : void 0,
          after: ayahOf[right2.word] === ayahOf[wi] ? heard(right2) : void 0
        })) candidates.push({
          cls: "wrong_word",
          word: wi,
          last: wi,
          obsFrom: left.obsTo,
          obsTo: right2.obsFrom,
          observed,
          supportRange: [left.obsFrom, right2.obsTo]
        });
      }
      const settled2 = visits.filter((v) => counts(v) && !wrong(v) && v.word >= first && v.obsFrom >= 0 && v.stepFrom !== void 0 && v.stepTo !== void 0);
      for (let i = 0; i < settled2.length - 1; i++) {
        const left = settled2[i], right2 = settled2[i + 1];
        if (nextWord(left.word) !== right2.word || left.obsTo > right2.obsFrom || right2.stepFrom < left.stepTo) continue;
        if (issues.has(left.word)) continue;
        if (settled2.some((v) => v !== left && v.word === left.word && lexical.matches(v.word, heard(v)))) continue;
        const between = steps2.slice(left.stepTo, right2.stepFrom);
        if (between.some((s) => s.op !== "ins")) continue;
        const gap2 = between.flatMap((s) => s.op === "ins" ? [s.obs] : []);
        if (gap2.length !== right2.obsFrom - left.obsTo || gap2.some((oi, j) => oi !== left.obsTo + j)) continue;
        if (obs.slice(left.obsFrom, right2.obsFrom).some((p) => p.junk)) continue;
        if (added.some((a) => a.obsFrom < right2.obsFrom && a.obsTo > left.obsFrom)) continue;
        const observed = obs.slice(left.obsFrom, right2.obsFrom).map((p) => p.p).join("");
        const ending = lexical.ending(left.word, observed);
        if (!ending?.observedConsonant) continue;
        candidates.push({
          cls: "wrong_word",
          word: left.word,
          last: left.word,
          obsFrom: left.obsFrom,
          obsTo: right2.obsFrom,
          observed,
          wordLocal: true
        });
      }
      if (heads.hasInter1) for (let i = 0; i < settled2.length; i++) {
        const v = settled2[i], wi = v.word;
        if (v.covered !== length(wi) || v.obsTo <= v.obsFrom || decided.has(wi) || issues.has(wi) || candidates.some((c) => c.word === wi)) continue;
        if (obs.slice(v.obsFrom, v.obsTo).some((p) => p.junk)) continue;
        if (settled2.some((o) => o !== v && o.word === wi && lexical.matches(wi, heard(o)))) continue;
        for (const group of [lexical.caseEndingSwaps(wi), lexical.caseVowelSwaps(wi), lexical.prefixSwaps(wi)]) {
          if (!group) continue;
          for (const swap of group.swaps) {
            candidates.push({
              cls: "wrong_word",
              word: wi,
              last: wi,
              obsFrom: v.obsFrom,
              obsTo: v.obsTo,
              observed: swap.observed,
              caseEnding: { written: group.written, swapped: swap.forms }
            });
          }
        }
      }
      for (let i = 0; i < settled2.length - 1; i++) {
        const left = settled2[i], right2 = settled2[i + 1];
        if (nextWord(left.word) !== right2.word || left.obsTo > right2.obsFrom || right2.stepFrom < left.stepTo) continue;
        if (issues.has(left.word) || candidates.some((c) => c.word === left.word)) continue;
        if (settled2.some((v) => v !== left && v.word === left.word && lexical.matches(v.word, heard(v)))) continue;
        const alts = lexical.droppedSuffixes(left.word);
        if (!alts.length) continue;
        const from = left.obsFrom, to = right2.obsTo;
        if (to <= from || obs.slice(from, to).some((p) => p.junk)) continue;
        if (visits.some((v) => v !== left && v !== right2 && v.obsFrom < to && v.obsTo > from)) continue;
        if (added.some((a) => a.obsFrom < to && a.obsTo > from)) continue;
        const next = ref.slice(words[right2.word].start, words[right2.word].end);
        const written = fitSpan(ref.slice(words[left.word].start, words[left.word].end) + next, from, to);
        if (!written) continue;
        let best = null;
        for (const form2 of alts) {
          const fit = fitSpan(form2 + next, from, to);
          if (fit && (!best || fit.cost < best.cost)) best = { form: form2, cost: fit.cost, matches: fit.matches };
        }
        if (!best || written.cost - best.cost < UNIT) continue;
        if (!suffixUnspoken(best.form.length, best.matches)) continue;
        candidates.push({
          cls: "wrong_word",
          word: left.word,
          last: left.word,
          obsFrom: from,
          obsTo: right2.obsFrom > from ? right2.obsFrom : left.obsTo,
          observed: best.form,
          supportRange: [from, to],
          pair: best.form + next
        });
      }
      for (const left of settled2) {
        if (left.covered !== length(left.word)) continue;
        if (issues.has(left.word) || candidates.some((c) => c.word === left.word)) continue;
        if (settled2.some((v) => v !== left && v.word === left.word && lexical.matches(v.word, heard(v)))) continue;
        const partner = nextWord(left.word);
        if (partner >= words.length || settled2.some((v) => v.word === partner)) continue;
        const alts = lexical.droppedSuffixes(left.word);
        if (!alts.length) continue;
        const later = settled2.find((v) => v.obsFrom >= left.obsTo && v.word > left.word);
        const from = left.obsFrom, to = later ? later.obsFrom : left.obsTo;
        if (to <= from || obs.slice(from, to).some((p) => p.junk)) continue;
        if (visits.some((v) => v !== left && v.word !== partner && v.obsFrom < to && v.obsTo > from && counts(v))) continue;
        if (added.some((a) => a.obsFrom < to && a.obsTo > from)) continue;
        const next = ref.slice(words[partner].start, words[partner].end);
        if (!next) continue;
        const written = fitSpan(ref.slice(words[left.word].start, words[left.word].end) + next, from, to);
        if (!written) continue;
        let best = null;
        for (const form2 of alts) {
          const fit = fitSpan(form2 + next, from, to);
          if (fit && (!best || fit.cost < best.cost)) best = { form: form2, cost: fit.cost, matches: fit.matches };
        }
        if (!best || written.cost - best.cost < UNIT) continue;
        const seq2 = best.form + next;
        let need = 0, got = 0;
        for (let k = 0; k < next.length; k++) if (CONSONANTS.has(next[k])) {
          need++;
          const at = best.form.length + k;
          if (best.matches.some((m) => m.refAt === at && obs[m.obs].p === seq2[at])) got++;
        }
        if (!need || got < need) continue;
        if (!suffixUnspoken(best.form.length, best.matches)) continue;
        let onsetObs = to;
        for (const m of best.matches) if (m.refAt >= best.form.length) onsetObs = Math.min(onsetObs, m.obs);
        candidates.push({
          cls: "wrong_word",
          word: left.word,
          last: left.word,
          obsFrom: from,
          obsTo: onsetObs > from ? onsetObs : left.obsTo,
          observed: best.form,
          supportRange: [from, to],
          pair: seq2,
          pairOnset: true
        });
      }
      const phraseSpan = (s) => phrases.some((p) => {
        if (Math.abs(p.length - s.length) > Math.ceil(p.length * 0.6) + 4) return false;
        const hit = alignSubstring(s, 0, s.length, p, () => true);
        return !!hit && hit.start === 0 && hit.end >= s.length - 1 && hit.cost / UNIT / p.length <= PHRASE_MAX_COST2;
      });
      for (const w1 of new Set(visits.map((v) => v.word))) {
        if (w1 < first || words[w1].end === words[w1].start || ayahFirst[ayahOf[w1]] !== w1) continue;
        const prev = prevWord(w1);
        if (prev < 0 || ayahOf[prev] === ayahOf[w1]) continue;
        const lefts = visits.filter((v) => v.word === prev && complete(v));
        const rights = visits.filter((v) => v.word === w1 && complete(v));
        let best = null;
        for (const right2 of rights) for (const left of lefts) {
          if (left.obsTo > right2.obsFrom) continue;
          if (left.stepTo !== void 0 && right2.stepFrom !== void 0 && right2.stepFrom < left.stepTo) continue;
          if (!best || right2.obsFrom < best.right.obsFrom || right2.obsFrom === best.right.obsFrom && left.obsTo > best.left.obsTo) best = { left, right: right2 };
        }
        if (!best || best.right.obsFrom <= best.left.obsTo) continue;
        const raw = obs.slice(best.left.obsTo, best.right.obsFrom).filter((p) => !p.junk).map((p) => p.p).join("");
        const said = stripEdge(raw);
        if (!said || phraseSpan(said)) continue;
        const spelled = lexical.surplusWord(w1, said);
        if (!spelled) continue;
        const existing = issues.get(w1);
        if (existing && existing.cls !== "added_word") continue;
        issues.set(w1, {
          cls: "added_word",
          word: w1,
          last: w1,
          obsFrom: best.left.obsTo,
          obsTo: best.right.obsFrom,
          observed: said,
          lexicon: true
        });
      }
      const formed = (s) => collapseHeld([...s]).join("");
      const vowel = new Set("\u064E\u064F\u0650\u0627\u06E6\u06E5\u06EA");
      const residueConsonant = /* @__PURE__ */ new Set([...CONSONANTS, "\u0687", "\u06BA", "\u06FE"]);
      const inventory = [...index.tokens];
      const gapBlank = (from, to) => {
        if (!frames || frames.startFrame < 0 || from < frames.startFrame || to > frames.endFrame) return true;
        const owns = Math.log(0.5);
        for (let f = from; f < to; f++) if (frames.row(f)[0] < owns) return false;
        return true;
      };
      const argmax = (frame) => {
        const row = frames.row(frame);
        let best = 0;
        for (let i = 1; i < row.length; i++) if (row[i] > row[best]) best = i;
        return best;
      };
      const runEndPause = (prev) => {
        if (frameMs <= 0 || prev < 0 || prev + 1 >= obs.length) return false;
        let a = obs[prev].end + 1;
        const b = obs[prev + 1].start;
        if (frames && frames.startFrame >= 0 && a >= frames.startFrame && b <= frames.endFrame) {
          const id = tokenId.get(obs[prev].p);
          if (id) while (a < b && argmax(a) === id) a++;
        }
        return b - a >= minGapFrames(frameMs) && gapBlank(a, b);
      };
      const pausalVisit = (v) => {
        const iso = index.isolatedWordForms?.[v.word];
        if (!iso || v.obsFrom < 0 || v.obsTo <= v.obsFrom || v.stepFrom === void 0 || v.stepTo === void 0) return false;
        return formed(heard(v)) === formed(iso) || formed(stripEdge(heard(v))) === formed(stripEdge(iso));
      };
      const residueClear = (at) => {
        if (!frames || frames.startFrame < 0) return true;
        const a = obs[at].start, b = obs[at].end + 1;
        if (a < frames.startFrame || b > frames.endFrame) return true;
        for (let f = a; f < b; f++) {
          const id = argmax(f);
          if (id !== 0 && residueConsonant.has(inventory[id - 1] ?? "")) return false;
        }
        return true;
      };
      const procliticCut = (v) => {
        if (!procliticOnset(v.word) || v.obsFrom < 0 || v.obsTo <= v.obsFrom || v.stepFrom === void 0 || v.stepTo === void 0) return null;
        const heardRaw = heard(v);
        const tails = [];
        for (const full of [ref.slice(words[v.word].start, words[v.word].end), index.isolatedWordForms?.[v.word] ?? ""]) {
          if (full && "\u0648\u0641\u0628\u0643\u0644".includes(full[0]) && formed(heardRaw) !== formed(full)) tails.push(full.slice(1));
        }
        for (const tail of tails) {
          const stem = vowel.has(tail[0] ?? "") ? tail.slice(1) : tail;
          const wantTail = formed(tail), wantStem = formed(stem);
          if (!wantStem) continue;
          for (let i = 0; i < heardRaw.length; i++) {
            const suf = formed(heardRaw.slice(i));
            if (suf !== wantTail && suf !== wantStem) continue;
            const keepsVowel = suf === wantTail && vowel.has(tail[0] ?? "");
            if (keepsVowel && !residueClear(v.obsFrom + i)) return null;
            return v.obsFrom + i;
          }
        }
        return null;
      };
      for (const rightWord of new Set(visits.map((v) => v.word))) {
        if (rightWord < first || words[rightWord].end === words[rightWord].start || ayahFirst[ayahOf[rightWord]] === rightWord) continue;
        const prev = prevWord(rightWord);
        if (prev < 0 || ayahOf[prev] !== ayahOf[rightWord] || !waqfMarked(prev)) continue;
        const lefts = visits.filter((v) => v.word === prev && (complete(v) || pausalVisit(v)));
        const rights = visits.filter((v) => v.word === rightWord && (complete(v) || procliticCut(v) !== null));
        let best = null;
        for (const right2 of rights) for (const left of lefts) {
          if (left.obsTo > right2.obsFrom) continue;
          if (left.stepTo !== void 0 && right2.stepFrom !== void 0 && right2.stepFrom < left.stepTo) continue;
          if (!best || right2.obsFrom < best.right.obsFrom || right2.obsFrom === best.right.obsFrom && left.obsTo > best.left.obsTo) best = { left, right: right2 };
        }
        if (!best) continue;
        const cut = complete(best.right) ? best.right.obsFrom : procliticCut(best.right);
        let pauseAt = best.left.obsTo - 1;
        while (pauseAt + 1 < cut && waqfEdge.has(obs[pauseAt + 1].p)) pauseAt++;
        if (cut <= best.left.obsTo || !runEndPause(pauseAt)) continue;
        const raw = obs.slice(best.left.obsTo, cut).filter((p) => !p.junk).map((p) => p.p).join("");
        const said = stripEdge(raw);
        if (!said || phraseSpan(said)) continue;
        const spelled = lexical.surplusWord(rightWord, said);
        if (!spelled) continue;
        const existing = issues.get(rightWord);
        if (existing && existing.cls !== "added_word") continue;
        issues.set(rightWord, {
          cls: "added_word",
          word: rightWord,
          last: rightWord,
          obsFrom: best.left.obsTo,
          obsTo: cut,
          observed: said,
          lexicon: true
        });
      }
      const inspectSeams = !!options.seamInsertion || insertionEvidence.size > 0;
      const seamPauses = [0], seamJunk = [0];
      const seamUtterances = [];
      let utteranceFrom = -1;
      for (const [key, value] of seamExcisionCache) if (value.until < obs[0].start) seamExcisionCache.delete(key);
      if (inspectSeams && frames && frames.startFrame >= 0) for (let i = 0; i < obs.length; i++) {
        seamPauses.push(seamPauses[i] + Number(runEndPause(i)));
        seamJunk.push(seamJunk[i] + Number(!!obs[i].junk));
        if (seamPauses[i + 1] > seamPauses[i]) {
          if (utteranceFrom >= 0) seamUtterances.push({ from: utteranceFrom, to: i + 1 });
          utteranceFrom = i + 1;
        }
      }
      seamUtterances.sort((a, b) => b.to - b.from - (a.to - a.from) || a.from - b.from);
      if (inspectSeams && frames && frames.startFrame >= 0) for (const w1 of new Set(visits.map((v) => v.word))) {
        if (w1 < first || !length(w1) || decided.has(w1) || issues.get(w1)?.lexicon) continue;
        const prev = prevWord(w1), w2 = nextWord(w1);
        if (prev < 0 || w2 >= words.length || words[prev].surah !== words[w1].surah) continue;
        const inner2 = ayahOf[prev] === ayahOf[w1];
        if (inner2 ? !waqfMarked(prev) : ayahFirst[ayahOf[w1]] !== w1) continue;
        const lefts = visits.filter((v) => v.word === prev && v.obsFrom >= 0 && v.obsTo > v.obsFrom);
        const ends = visits.filter((v) => v.word === w2 && v.obsFrom >= 0 && v.obsTo > v.obsFrom);
        let found;
        for (const left of lefts) for (const end of ends) {
          if (found || left.obsTo > end.obsFrom) continue;
          const from = left.obsFrom, to = end.obsTo;
          const f0 = obs[from].start, f1 = obs[to - 1].end + 1;
          if (f0 < frames.startFrame || f1 > frames.endFrame) continue;
          if (inner2 && seamPauses[end.obsFrom] === seamPauses[from]) continue;
          if (!seamUtterances.some((s) => s.from >= from && s.to <= end.obsFrom)) continue;
          const key = JSON.stringify([w1, f0, f1, obs.slice(from, end.obsFrom).map((p) => [p.p, p.start, p.end, !!p.junk])]);
          const cached = seamExcisionCache.get(key);
          if (cached) {
            if (cached.span) found = {
              cls: "added_word",
              word: w1,
              last: w1,
              obsFrom: from + cached.span.from,
              obsTo: from + cached.span.to,
              observed: cached.span.said,
              lexicon: true
            };
            continue;
          }
          const forms = [prev, w1, w2].map((wi) => [...new Set([
            ref.slice(words[wi].start, words[wi].end),
            index.isolatedWordForms?.[wi] ?? ""
          ].filter(Boolean))]);
          for (const { from: a, to: b } of seamUtterances) {
            if (found) break;
            if (a < from || b > end.obsFrom) continue;
            if (seamJunk[b] !== seamJunk[a]) continue;
            const said = stripEdge(surplusNasal(obs.slice(a, b).map((p) => p.p).join("")));
            if (!said || !lexical.surplusWord(w1, said) || phraseSpan(said)) continue;
            if (lexical.fragmentOfSeam(w1, said)) continue;
            const margins = excisedNeighbourMargins(
              frames,
              (p) => tokenId.get(p) ?? 0,
              forms,
              f0,
              f1,
              [obs[a].start, obs[b - 1].end + 1]
            );
            if (!margins || margins.some((m) => m < PHRASE_SWITCH)) continue;
            const preceding = prevWord(prev);
            const prefix = visits.filter((v) => v.word === preceding && ayahOf[preceding] === ayahOf[prev] && v.obsFrom >= 0 && v.obsTo <= left.obsFrom).sort((a2, b2) => b2.obsTo - a2.obsTo)[0];
            const candidate = {
              word: w1,
              said,
              fromFrame: obs[a].start,
              toFrame: obs[b - 1].end + 1,
              seamFromFrame: f0,
              seamToFrame: f1,
              prefixFrame: prefix && obs[prefix.obsFrom].start
            };
            const permitted = options.seamInsertion ? options.seamInsertion(candidate) : (insertionEvidence.get(insertionKey(words[w1], said, candidate.fromFrame, candidate.toFrame)) ?? 0) > 0.5;
            if (!permitted) continue;
            found = { cls: "added_word", word: w1, last: w1, obsFrom: a, obsTo: b, observed: said, lexicon: true };
            break;
          }
          seamExcisionCache.set(key, { until: f1, span: found ? {
            from: found.obsFrom - from,
            to: found.obsTo - from,
            said: found.observed
          } : null });
        }
        if (found) issues.set(w1, found);
      }
      for (const e of stepEdits.sort((a, b) => b.lo - a.lo)) steps2.splice(e.lo, e.hi - e.lo, ...e.path);
      if (rankOmission && trackerLocked) for (const slot of visits) {
        const wi = slot.word;
        const fillers = formulas.get(wi);
        if (!fillers || slot.obsFrom < 0 || slot.obsTo <= slot.obsFrom || slot.stepFrom === void 0) continue;
        if (wi < first || decided.has(wi)) continue;
        if (cursor !== wi && (lockedAyah.get(ayahOf[wi])?.wordTo ?? -1) < wi) continue;
        const left = visits.find((v) => v.word === wi - 1 && v.obsTo <= slot.obsFrom && counts(v) && !wrong(v));
        const lead2 = left && visits.find((v) => v.word === wi - 2 && v.obsTo <= left.obsFrom && counts(v) && !wrong(v));
        if (!left || !lead2) continue;
        const from = slot.obsFrom;
        const next = visits.find((v) => v.obsFrom >= slot.obsTo && v.word > wi);
        const limit = next?.obsFrom ?? obs.length;
        let to = slot.obsTo;
        while (to < limit && !labelledPause(to - 1)) to++;
        if (!labelledPause(to - 1)) continue;
        if (obs.slice(from, to).some((p) => p.junk)) continue;
        const path = steps2.slice(slot.stepFrom).filter((s) => "obs" in s && s.obs >= from && s.obs < to);
        if (path.length !== to - from || path.some((s) => s.op !== "diag" && s.op !== "ins" || index.wordAt(s.op === "ins" ? s.at : s.ref) !== wi)) continue;
        const said = stripEdge(obs.slice(from, to).map((p) => p.p).join(""));
        const phones = (s) => collapseHeld([...stripEdge(s)]);
        if (!said) continue;
        const written = ref.slice(words[wi].start, words[wi].end);
        let best = spanLogP(phones(said), phones(written), omissionChannel);
        let alternative = null;
        for (const filler of fillers) {
          const score = spanLogP(phones(said), phones(filler), omissionChannel);
          if (score > best) {
            best = score;
            alternative = filler;
          }
        }
        if (!alternative) continue;
        candidates.push({
          cls: "wrong_word",
          word: wi,
          last: wi,
          obsFrom: from,
          obsTo: to,
          observed: said
        });
      }
      for (const m of maddNow(steps2).flags) {
        if (issues.has(m.word) || decided.has(m.word)) continue;
        const drop = madd.drops.get(m.word);
        const visit = visits.find((v) => v.word === m.word && v.obsFrom >= 0 && v.obsFrom <= m.consObs && v.obsTo > m.consObs);
        issues.set(m.word, {
          cls: "wrong_word",
          word: m.word,
          last: m.word,
          obsFrom: visit?.obsFrom ?? m.consObs,
          obsTo: m.hamzaObs,
          observed: drop.alt,
          madd: true
        });
        right.delete(m.word);
      }
      const closingSlot = (wi, fallbackFrom) => {
        if (ayahLast[ayahOf[wi]] !== wi) return null;
        const ayah = ayahOf[wi];
        const prev = prevWord(wi);
        let anchored = -1;
        for (const v of visits) {
          if (v.word !== prev || v.obsFrom < 0 || v.obsTo <= anchored) continue;
          if (visits.some((u) => u.obsFrom >= 0 && u.word > prev && u.obsTo > 0 && u.obsTo <= v.obsFrom)) continue;
          anchored = v.obsTo;
        }
        const start = anchored >= 0 ? anchored : fallbackFrom;
        if (start < 0 || start > obs.length) return null;
        let limit = obs.length;
        for (const v of visits) {
          if (v.obsFrom < start || ayahOf[v.word] === ayah) continue;
          if (v.obsFrom < limit) limit = v.obsFrom;
        }
        if (limit <= start) return null;
        let to = -1;
        for (let i = start; i < limit; i++) {
          if (PAUSE_TOKEN.has(obs[i].p)) {
            to = i;
            break;
          }
          if (i + 1 < obs.length && runEndPause(i)) {
            to = i + 1;
            break;
          }
        }
        return to > start ? { from: start, to } : null;
      };
      const slotText = (from, to) => obs.slice(from, to).filter((p) => !p.junk && !PAUSE_TOKEN.has(p.p)).map((p) => p.p);
      const mannerContradicts = (wi, phones) => {
        const heard2 = lastManner(phones.join(""));
        const written = pausalManner(wi);
        return !!heard2 && !!written && heard2 !== written;
      };
      for (const [wi, issue] of [...issues]) {
        if (issue.phrase || issue.word !== wi) continue;
        if (issue.cls !== "wrong_word" && issue.cls !== "omitted_word") continue;
        const slot = closingSlot(wi, issue.obsFrom);
        if (!slot) continue;
        const phones = slotText(slot.from, slot.to);
        if (!mannerContradicts(wi, phones)) continue;
        if (issue.cls === "wrong_word" && issue.last === wi) {
          issue.manner = true;
          continue;
        }
        if (issue.cls !== "omitted_word" || issue.word !== wi) continue;
        const consonant = phones.some((p) => CONSONANTS.has(p) || MANNER[p] === "nasal");
        if (phones.length < 2 || !consonant) continue;
        issues.set(wi, {
          cls: "wrong_word",
          word: wi,
          last: wi,
          obsFrom: slot.from,
          obsTo: slot.to,
          observed: phones.join(""),
          stringPath: true,
          manner: true
        });
      }
      return { issues, lexical: candidates, head, furthest: reached, steps: steps2, right, bound: new Set(last.keys()), visits: visits.filter(counts) };
    };
    const onset = (steps2, issue) => {
      if (issue.phrase) return true;
      const next = nextWord(issue.last);
      if (next >= words.length) return false;
      let n = 0;
      for (const s of steps2) if (s.op === "diag" && s.obs >= issue.obsTo && index.wordAt(s.ref) === next && ref[s.ref] === obs[s.obs].p) n++;
      return n >= Math.min(ONSET, words[next].end - words[next].start);
    };
    const readOnPast = (o, visits, minimumWords = 2) => {
      const skip = o.issue.cls === "skipped_passage";
      const tail = visits.at(-1);
      if (!tail || tail.word <= o.issue.last) return false;
      const after = /* @__PURE__ */ new Set();
      const afterSince = /* @__PURE__ */ new Set();
      for (const v of visits) {
        if (v.word <= o.issue.last || v.obsFrom < 0 || wrong(v)) continue;
        after.add(v.word);
        if (obs[v.obsFrom].start * frameMs >= o.sinceMs) afterSince.add(v.word);
      }
      const trackerPast = trackerLocked && cursor > o.issue.last;
      if (skip) {
        const delay2 = confirm.after === "delay" && !trackerPast ? Math.min(confirm.ms, 500) : 0;
        if (nowMs - o.sinceMs < delay2) return false;
        return after.size >= minimumWords && sureOf(o);
      }
      const delay = confirm.after === "delay" ? Math.min(confirm.ms, 300) : 0;
      if (nowMs - o.sinceMs < delay) return false;
      return after.size >= minimumWords && (afterSince.size >= 1 || trackerPast) && sureOf(o);
    };
    const parallelCandidates = (aligned) => {
      if (!frames || frames.startFrame < 0 || !parallels.size) return [];
      let loW = Infinity;
      let hiW = -1;
      for (const s of aligned) if (s.op === "diag") {
        const wi = index.wordAt(s.ref);
        if (wi < loW) loW = wi;
        if (wi > hiW) hiW = wi;
      }
      if (hiW < loW) return [];
      const ids = (s) => [...s].map((p) => tokenId.get(p) ?? 0);
      const covered = (start, length) => {
        const w0 = words[start].start;
        const w1 = words[start + length - 1].end;
        const entry = start;
        const exit = start + length - 1;
        let from = -1;
        let to = -1;
        let entryDiag = false;
        let exitDiag = false;
        let run = false;
        const reset = () => {
          from = -1;
          to = -1;
          entryDiag = false;
          exitDiag = false;
          run = false;
        };
        for (const s of aligned) {
          if (s.op === "jump" || s.op === "lead") {
            if (exitDiag) break;
            reset();
            continue;
          }
          const refAt = s.op === "ins" ? s.at : s.ref;
          if (refAt < w0 || refAt >= w1) {
            if (exitDiag) break;
            if (run) reset();
            continue;
          }
          run = true;
          const wi = index.wordAt(Math.min(refAt, w1 - 1));
          if (s.op === "diag" && wi === entry) entryDiag = true;
          if (s.op === "diag" && wi === exit) exitDiag = true;
          if ("obs" in s && entryDiag) {
            if (from < 0) from = s.obs;
            to = s.obs + 1;
          }
        }
        return entryDiag && exitDiag && to > from ? { from, to } : null;
      };
      const collapse2 = (t) => collapseHeld([...t]).join("");
      const switchedClarity = (path, span) => {
        const heard = obs.slice(span.from, span.to);
        const said = heard.map((p) => p.p).join("");
        const wCol = collapse2(path.written), aCol = collapse2(path.alt), sCol = collapse2(said);
        const off = new Set(align(path.written, said).flatMap((o) => o.op === "sub" || o.op === "ins" ? [o.obsAt] : []));
        const on = align(path.alt, said).flatMap((o) => o.op === "match" && off.has(o.obsAt) ? [heard[o.obsAt].conf] : []);
        if (on.length) return on.reduce((a, c) => a + c, 0) / on.length;
        const edits = (a, b) => align(a, b).filter((o) => o.op !== "match").length;
        return edits(aCol, sCol) < edits(wCol, sCol) ? 1 : 0;
      };
      const out = [];
      const taken = /* @__PURE__ */ new Set();
      for (let w = loW; w <= hiW; w++) {
        const paths = parallels.get(w);
        if (!paths || taken.has(w) || decided.has(w)) continue;
        let best = null;
        for (const path of paths) {
          const span = covered(path.start, 4);
          if (!span) continue;
          const f0 = obs[span.from].start;
          const f1 = obs[span.to - 1].end + 1;
          if (f1 - f0 < 4 || f0 < frames.startFrame || f1 > frames.endFrame) continue;
          const altNll = frames.nll(ids(collapse2(path.alt)), f0, f1);
          if (!Number.isFinite(altNll)) continue;
          let speech = 0;
          let heard = 0;
          const blankOwns = Math.log(0.5);
          for (let f = f0; f < f1; f++) {
            const row = frames.row(f);
            if (row[0] >= blankOwns) continue;
            let top = row[1];
            for (let i = 2; i < row.length; i++) if (row[i] > top) top = row[i];
            speech += Math.exp(top);
            heard++;
          }
          if (heard < 4 || speech / heard < PHRASE_PEAK) continue;
          const margin = frames.nll(ids(collapse2(path.written)), f0, f1) - altNll;
          const need = switchedClarity(path, span) < UNSURE ? 2 * support : PHRASE_SWITCH;
          if (!(margin >= need) || best && margin <= best.margin) continue;
          best = { path, span, margin, need };
        }
        if (!best) continue;
        taken.add(w);
        out.push({
          cls: "wrong_word",
          word: w,
          last: w,
          obsFrom: best.span.from,
          obsTo: best.span.to,
          observed: best.path.altWord,
          supportRange: [best.span.from, best.span.to],
          phrase: { written: best.path.written, alt: best.path.alt, need: best.need }
        });
      }
      return out;
    };
    const evaluate = (out, final) => {
      if (watching.size && (final || cursor >= 0 && !spanStillOpen(cursor))) {
        resolveWatching();
        releaseFrozen(out, false);
      }
      if (anchor === null || !obs.length) return;
      setWindow();
      steps = align2();
      const judged = judge(steps);
      const beforeGap = pendingGap;
      noteLock();
      const issues = judged?.issues ?? /* @__PURE__ */ new Map();
      if (beforeGap && (!pendingGap || beforeGap.left !== pendingGap.left || beforeGap.right !== pendingGap.right)) {
        closeGap(out, issues, beforeGap.left, beforeGap.right, true);
      }
      if (pendingGap) closeGap(out, issues, pendingGap.left, pendingGap.right, final);
      keepLedger(issues);
      const bound = judged?.bound ?? /* @__PURE__ */ new Set();
      if (ledgerSpans.size) for (const [wi, issue] of [...issues]) {
        if (issue.cls !== "skipped_passage" || ledgerSpans.has(wi)) continue;
        for (const [, last] of ledgerSpans) {
          if (issue.word <= last) continue;
          let same = true;
          for (let w = last + 1; w < issue.word; w++) {
            if (words[w].end === words[w].start) continue;
            if (!bound.has(w) || !copyText.has(w)) {
              same = false;
              break;
            }
          }
          if (same) {
            issues.delete(wi);
            break;
          }
        }
      }
      if (!judged && !issues.size) return;
      if (judged) steps = judged.steps;
      const head = judged?.head ?? cursor;
      const reached = judged?.furthest ?? cursor;
      const right = judged?.right ?? /* @__PURE__ */ new Set();
      if (judged) {
        const bestCaseScore = /* @__PURE__ */ new Map();
        for (const candidate of judged.lexical) {
          if (candidate.caseEnding) {
            const r = scoreCaseEnding(candidate, true);
            if (!r?.pass || r.score <= (bestCaseScore.get(candidate.word) ?? -Infinity)) continue;
            bestCaseScore.set(candidate.word, r.score);
          } else if (supported(candidate, true) !== true) {
            continue;
          }
          issues.set(candidate.word, candidate);
          right.delete(candidate.word);
        }
      }
      for (const candidate of parallelCandidates(steps)) {
        const existing = [...issues.values()].find((i) => i.word <= candidate.word && candidate.word <= i.last);
        if (existing && !(existing.cls === "omitted_word" && existing.word === candidate.word && existing.last === candidate.word)) continue;
        if (supported(candidate, true) !== true) continue;
        issues.set(candidate.word, candidate);
        right.delete(candidate.word);
      }
      if (judged) for (const [wi, added] of [...issues]) {
        if (added.cls !== "added_word" || added.lexicon || decided.has(wi)) continue;
        const wrong2 = issues.get(prevWord(wi));
        if (!wrong2 || wrong2.cls !== "wrong_word") continue;
        const location = toRef(wrong2.word);
        const confirmed = decided.has(wrong2.word) ? emitted.find((e) => e.state === "confirmed" && e.errorClass === "wrong_word" && e.location.surah === location.surah && e.location.ayah === location.ayah && e.location.word === location.word) : void 0;
        if (decided.has(wrong2.word) && !confirmed) continue;
        const union = swapTailUnion(wrong2, added, {
          nextWord,
          visits: judged.visits,
          labelledPause,
          heard: (span) => heardSpan({ ...wrong2, ...span }),
          spellsWord: lexical.surplusWord
        });
        if (!union) continue;
        issues.set(wrong2.word, { ...wrong2, heardUnion: union });
        issues.delete(wi);
        if (confirmed) confirmed.observed = union.observed;
      }
      for (const wi of [...issues.keys()]) if (wi >= words.length) issues.delete(wi);
      furthest = Math.max(furthest, reached);
      for (const [wi, o] of [...open]) {
        const now = issues.get(wi);
        if (!now) {
          if (heldSlot(wi) && wi < anchor) {
            freezeSlot(wi, o);
            continue;
          }
          open.delete(wi);
          out.push(event(o, "resolved"));
          ledgerSpans.delete(wi);
        } else {
          const moved = now.cls !== o.issue.cls;
          o.issue = now;
          if (moved) out.push(event(o, "suspected"));
        }
      }
      for (const [wi, issue] of issues) {
        if (open.has(wi) || decided.has(wi)) continue;
        if (issue.cls === "skipped_passage" && (overlapsConfirmedSkip(issue.word, issue.last) || [...open.values()].some((o2) => o2.issue.cls === "skipped_passage" && issue.word <= o2.issue.last && o2.issue.word <= issue.last))) {
          continue;
        }
        const o = { id: `${words[wi].surah}:${words[wi].ayah}:${words[wi].word}#${++seq}`, issue, sinceMs: nowMs, ...occurrencesOn ? { occurrence } : {} };
        open.set(wi, o);
        out.push(event(o, "suspected"));
      }
      for (const o of [...open.values()]) {
        const { issue } = o;
        const omission = issue.cls === "omitted_word" || issue.cls === "skipped_passage";
        const followed = issue.pairOnset || onset(steps, issue);
        const past = head !== issue.word || issue.pairOnset === true && final;
        const due = omission ? final || ayahOf[reached] >= ayahOf[issue.last] + 2 : past && followed && (confirm.after === "next-word" || nowMs - o.sinceMs >= confirm.ms || final && declared && (!latched || (policy.finaliseFree ?? true)) && [...right].some((wi) => wi > issue.last));
        if (heldSlot(issue.word)) continue;
        if (due) decide(o, out);
        else if (final) decide(o, out, "uncertain");
        else if (omission && declared && !latched && judged) {
          if (afterOmissionWords !== void 0 && readOnPast(o, judged.visits, afterOmissionWords)) {
            decide(o, out);
          } else if (omissionDue && !o.due && readOnPast(o, judged.visits)) {
            o.due = true;
            out.push(event(o, "suspected"));
          }
        }
      }
      if (latched && passage) {
        passage.from = Math.max(passage.from, ayahFirst[Math.max(0, ayahOf[anchor] - 1)]);
        passage.to = Math.max(passage.to, furthest, anchor);
      }
      if (!final && obs.length > MAX_WINDOW) commit(steps, out);
    };
    const commit = (steps2, out) => {
      const limit = obs.length - KEEP;
      let cut = -1;
      let at = -1;
      for (let k = 0; k < steps2.length; k++) {
        const s = steps2[k];
        if (s.op !== "diag" || s.obs >= limit) continue;
        const next = steps2[k + 1];
        if (isWordStart(s.ref + 1) && next?.op === "diag" && next.ref === s.ref + 1) {
          cut = s.obs + 1;
          at = s.ref + 1;
        }
      }
      if (cut < 0) return;
      const floor = obs[cut].start;
      for (const b of maddNow(steps2).baseline) if (b.frame < floor && !pastMadd.some((p) => p.frame === b.frame)) pastMadd.push(b);
      const word = index.wordAt(at);
      for (const o of [...open.values()]) if (o.issue.word < word && heldSlot(o.issue.word)) freezeSlot(o.issue.word, o);
      for (const o of [...open.values()]) if (o.issue.word < word && !heldSlot(o.issue.word)) decide(o, out);
      for (const o of open.values()) {
        const range = o.issue.supportRange;
        const union = o.issue.heardUnion;
        o.issue = {
          ...o.issue,
          obsFrom: Math.max(0, o.issue.obsFrom - cut),
          obsTo: Math.max(0, o.issue.obsTo - cut),
          ...union ? { heardUnion: { ...union, obsFrom: Math.max(0, union.obsFrom - cut), obsTo: Math.max(0, union.obsTo - cut) } } : {},
          ...range ? { supportRange: [Math.max(0, range[0] - cut), Math.max(0, range[1] - cut)] } : {}
        };
      }
      obs = obs.slice(cut);
      anchor = word;
      lead = 0;
      fromLock = false;
    };
    const track = (events, out) => {
      let next = null;
      for (const e of events) {
        if (e.type !== "position") continue;
        const p = e;
        if (p.relocated) {
          trackerLocked = true;
          const from = wordIndex(p.relocated.from);
          const to = wordIndex(p.relocated.to);
          resolveWatching();
          if (from >= 0 && to >= 0 && from !== to) rebase(from, to, out);
          else releaseFrozen(out, false);
          continue;
        }
        if (p.state === "locked" && p.observed[0]) {
          cursor = wordIndex(p.observed[0].word);
          if (p.spanHold) {
            noteSpan(cursor);
            noteSpan(wordIndex(p.observed[0].span.start));
          }
        }
        if (p.hold === "start") {
          const skip = slotWords();
          resolveWatching();
          releaseFrozen(out, false);
          sealOpen(out, skip);
        }
        if (p.state !== "locked") {
          trackerLocked = false;
          if (latched && passage) {
            passage = void 0;
            declared = false;
          }
          if (declared) continue;
          if (anchor !== null) dropAnchor(out);
          next = null;
          continue;
        }
        trackerLocked = true;
        const start = wordIndex(p.observed[0].span.start);
        const end = wordIndex(p.observed[0].word);
        if (latched && !passage) {
          passage = { from: start, to: end };
          declared = true;
          next = start;
          continue;
        }
        if (declared) {
          if (end - start + 1 < JUMP_WORDS || !offPassage(start) || !offPassage(end) || fitsPassage(start, end)) continue;
          if (latched) passage = { from: start, to: end };
          else declared = false;
          if (anchor !== null) dropAnchor(out);
          next = start;
          continue;
        }
        if (passage && !offPassage(end)) {
          declared = true;
          if (anchor !== null) dropAnchor(out);
          next = start;
          continue;
        }
        if (anchor === null) next ??= start;
        else if (words[end].start < lo || words[end].start >= hi) {
          dropAnchor(out);
          next = start;
        }
      }
      return next;
    };
    const newOccurrencePass = (from) => {
      let again = false;
      for (const wi of [...decided]) if (wi >= from) decided.delete(wi), again = true;
      if (!again) return;
      occurrence++;
      for (let i = confirmedSkips.length - 1; i >= 0; i--) if (confirmedSkips[i].last >= from) confirmedSkips.splice(i, 1);
      for (const a of [...ledgerDone]) if (a >= ayahOf[from]) ledgerDone.delete(a);
    };
    const isPausedBetween = (alignedObs, fromObs, toObs, minSilMs, minGapMs) => {
      const a = alignedObs[fromObs], b = alignedObs[toObs];
      if (!a || !b || toObs <= fromObs) return false;
      let prevEnd = a.end + 1;
      let maxGap = 0;
      for (let k = fromObs + 1; k <= toObs; k++) {
        const p = alignedObs[k];
        if (p.p === "|" || p.junk) continue;
        const gap = (p.start - prevEnd) * frameMs;
        if (gap > maxGap) maxGap = gap;
        prevEnd = p.end + 1;
      }
      const silMs = heads.maxSilenceSpanMs(a.end + 1, b.start);
      return silMs !== null ? silMs >= minSilMs && maxGap >= minGapMs : maxGap >= minGapMs;
    };
    const waslVowelAfter = (alignedObs, lastObs) => {
      const a = alignedObs[lastObs];
      if (!a) return void 0;
      let next = lastObs + 1;
      while (next < alignedObs.length && (alignedObs[next].p === "|" || alignedObs[next].junk)) next++;
      const b = alignedObs[next];
      if (!b || !"aiu".includes(b.p)) return void 0;
      if ((b.start - (a.end + 1)) * frameMs > 80) return void 0;
      const silMs = heads.maxSilenceSpanMs(a.end + 1, b.start);
      return silMs !== null && silMs >= 80 ? void 0 : b.p;
    };
    const stepWordSpans = (alignedObs) => {
      const diagSteps = [];
      const wordSpans = /* @__PURE__ */ new Map();
      let prevWi = -1;
      let prevLastObs = -1;
      for (const s of steps) {
        if (s.op !== "diag" || s.obs >= alignedObs.length) continue;
        const wi = index.wordAt(s.ref);
        diagSteps.push({ ref: s.ref, obs: s.obs, wi });
        let span = wordSpans.get(wi);
        if (!span) {
          if (prevWi >= 0 && prevWi < wi) {
            const prev = wordSpans.get(prevWi);
            if (prev && prev.nextFirstObs < 0) prev.nextFirstObs = s.obs;
          }
          span = { firstObs: s.obs, lastObs: s.obs, lastRef: s.ref, prevLastObs: prevWi === wi - 1 ? prevLastObs : -1, nextFirstObs: -1 };
          wordSpans.set(wi, span);
        } else {
          span.lastObs = s.obs;
          if (s.ref > span.lastRef) span.lastRef = s.ref;
        }
        prevWi = wi;
        prevLastObs = s.obs;
      }
      return { diagSteps, wordSpans };
    };
    const articulatoryWindowStart = (alignedObs, obsIdx) => {
      const from = 2 * alignedObs[obsIdx].start;
      let prevObs = obsIdx - 1;
      while (prevObs >= 0 && (alignedObs[prevObs].p === "|" || alignedObs[prevObs].junk)) prevObs--;
      if (prevObs < 0) return from;
      const prevEnd = 2 * (alignedObs[prevObs].end + 1);
      if (prevEnd >= from) return from;
      const mid = prevEnd + from >> 1;
      if (!heads.hasSpeechState) return from - prevEnd <= 8 ? mid : from;
      let winFrom = from;
      while (winFrom > mid) {
        const ss = heads.speechStateAt(winFrom - 1);
        if (!ss || ss[0] >= 0.6) break;
        winFrom--;
      }
      return winFrom;
    };
    const measureDurations = (alignedObs, final = false) => {
      if (!durations || !heads.hasTiming || !index.aux) return [];
      const aux = index.aux;
      const { wordSpans } = stepWordSpans(alignedObs);
      for (let k = 0; k < steps.length; k++) {
        const s = steps[k];
        if (s.op !== "diag" || ref[s.ref] !== alignedObs[s.obs]?.p || s.obs + 1 >= alignedObs.length) continue;
        let nextObs = s.obs + 1;
        while (nextObs < alignedObs.length && (alignedObs[nextObs].p === "|" || alignedObs[nextObs].junk)) nextObs++;
        if (nextObs >= alignedObs.length) continue;
        const p = ref[s.ref];
        const token = tokenId.get(p);
        if (!token) continue;
        const wi = index.wordAt(s.ref);
        const from = 2 * alignedObs[s.obs].start, to = 2 * alignedObs[nextObs].start;
        const madd2 = "AIU".includes(p) && aux.madd[s.ref] !== "0" && s.ref !== words[wi].end - 1;
        const kind = "aiu".includes(p) && aux.madd[s.ref] === "0" ? "short" : madd2 ? "madd" : aux.gem[s.ref] === "1" ? "gem" : null;
        if (!kind) continue;
        if (kind === "gem") {
          let prevObs = s.obs - 1;
          while (prevObs >= 0 && (alignedObs[prevObs].p === "|" || alignedObs[prevObs].junk)) prevObs--;
          const crossWordIdgham = s.ref === words[wi].start && (index.isolatedWordForms?.[wi]?.startsWith(p) ?? false);
          if (crossWordIdgham && prevObs < 0) continue;
          let pk = k - 1;
          while (pk >= 0) {
            const ps = steps[pk];
            if (ps.op !== "ins" || !alignedObs[ps.obs]?.junk) break;
            pk--;
          }
          const prevStep = pk >= 0 ? steps[pk] : void 0;
          const prevConnected = prevObs >= 0 && prevStep?.op === "diag" && prevStep.ref === s.ref - 1 && prevStep.obs === prevObs && ref[s.ref - 1] === alignedObs[prevObs].p;
          const searchFrom = prevObs >= 0 ? Math.min(from, 2 * (alignedObs[prevObs].end + 1)) : 0;
          durations.add({ kind, ref: s.ref, token, from, to, searchFrom, ...crossWordIdgham && !prevConnected ? { disconnectedIdgham: true } : {} });
        } else if (kind === "madd") {
          let pausedAfter = true;
          let waslVowel;
          if (isPausalMaddSite(index, wi, s.ref)) {
            const span = wordSpans.get(wi);
            if (!span) continue;
            if (span.lastRef >= words[wi].end - 1) {
              pausedAfter = false;
            } else if (span.nextFirstObs < 0) {
              if (!final) continue;
            } else {
              pausedAfter = isPausedBetween(alignedObs, span.lastObs, span.nextFirstObs, 160, 200);
            }
          } else if (aux.madd[s.ref] === "5" && wi === ayahLast[ayahOf[wi]]) {
            const span = wordSpans.get(wi);
            if (span) {
              waslVowel = waslVowelAfter(alignedObs, span.lastObs);
              if (span.nextFirstObs >= 0) {
                pausedAfter = isPausedBetween(alignedObs, span.lastObs, span.nextFirstObs, 80, 160);
              } else if (!final && heads.auxEnd < 2 * (alignedObs[span.lastObs].end + 1) + 10) {
                continue;
              }
            }
          }
          durations.add({ kind, ref: s.ref, token, from, to, maddClass: effectiveMaddClass(index, wi, s.ref, pausedAfter, waslVowel) });
        } else {
          durations.add({ kind, ref: s.ref, token, from, to });
        }
      }
      return durations.flush();
    };
    const pronunciationCfg = options.mode === "pronunciation" ? options.pronunciation ?? {} : null;
    const externalPronVerifier = !!(pronunciationCfg && options.externalPronunciationVerifier);
    const allowedPronunciation = pronunciationCfg?.classes ? new Set(pronunciationCfg.classes) : null;
    const vowelIds = [..."aiuAIU"].map((ch) => tokenId.get(ch) ?? 0);
    const minDropMargin = 2;
    const internalVowelDrops = (wi, from, to) => {
      if (!heads.hasInter1 || vowelIds.includes(0) || allowedPronunciation && !allowedPronunciation.has("short_vowel")) return;
      const { start, end } = words[wi];
      const text = ref.slice(start, end);
      const drops = [];
      for (let i = 2; i + 2 < text.length; i++) {
        if (!"aiu".includes(text[i]) || !"aiu".includes(text[i - 2]) || !"aiu".includes(text[i + 2])) continue;
        if (!CONSONANTS.has(text[i - 1]) || !CONSONANTS.has(text[i + 1])) continue;
        if (index.aux?.gem[start + i - 1] === "1" || index.aux?.gem[start + i + 1] === "1") continue;
        const ids = [...text].map((ch) => tokenId.get(ch) ?? 0);
        if (ids.includes(0)) continue;
        const dropped = heads.inter1Nll(ids.filter((_, j) => j !== i), from, to);
        if (dropped === null || !Number.isFinite(dropped)) continue;
        const written = heads.inter1Nll(ids, from, to);
        if (written === null || !Number.isFinite(written) || written - dropped < minDropMargin) continue;
        const alternatives = vowelIds.filter((id) => id !== ids[i]).map((id) => ids.map((v, j) => j === i ? id : v));
        const other = minNll((form2) => heads.inter1Nll(form2, from, to), alternatives);
        if (other === null || !Number.isFinite(other)) continue;
        const llr = Math.min(written, other) - dropped;
        if (llr >= minDropMargin) drops.push({ position: i, llr });
      }
      return drops.length ? drops : void 0;
    };
    const judgedSites = /* @__PURE__ */ new Set();
    const queuedPronWords = /* @__PURE__ */ new Set();
    const pendingPronWords = [];
    const emitPronJudgment = (out, wi, occ, key, j) => {
      const fullKey = `${occ}:${key}`;
      if (judgedSites.has(fullKey) || open.has(wi) || decided.has(wi)) return;
      judgedSites.add(fullKey);
      if (!j || allowedPronunciation && !allowedPronunciation.has(j.errorClass)) return;
      const e = {
        type: "checker",
        v: EVENT_SCHEMA_VERSION,
        id: `${words[wi].surah}:${words[wi].ayah}:${words[wi].word}#${++seq}`,
        timeMs: nowMs,
        state: j.state,
        errorClass: j.errorClass,
        location: toRef(wi),
        expected: j.expected ?? ref.slice(words[wi].start, words[wi].end),
        ...j.observed !== void 0 ? { observed: j.observed } : {},
        confidence: j.confidence,
        ...occurrencesOn ? { occurrence: occ } : {},
        ...j.madd ? { madd: j.madd } : {}
      };
      emitted.push(e);
      out.push(e);
    };
    const judgePronunciation = (out, measured, final, alignedObs) => {
      const cfg = pronunciationCfg;
      const report = (wi, key, judge2) => {
        const fullKey = `${occurrence}:${key}`;
        if (judgedSites.has(fullKey) || open.has(wi) || decided.has(wi)) return;
        emitPronJudgment(out, wi, occurrence, key, judge2());
      };
      for (const r of measured) {
        if (externalPronVerifier && r.kind !== "madd") continue;
        report(index.wordAt(r.ref), `d${r.ref}@${r.from}`, () => scoreDurationSlip(r, heads.stats(r.from >> 1, r.to + 1 >> 1).confMean, cfg));
      }
      const heardAt = /* @__PURE__ */ new Map();
      const broken = /* @__PURE__ */ new Set();
      let reached = -1;
      for (const s of steps) {
        if (s.op === "diag") {
          const wi = index.wordAt(s.ref);
          (heardAt.get(wi) ?? heardAt.set(wi, []).get(wi)).push(s.obs);
          reached = Math.max(reached, s.ref);
        } else if (s.op === "del") broken.add(index.wordAt(s.ref));
        else if (s.op === "ins" && s.at < ref.length && words[index.wordAt(s.at)].start < s.at) broken.add(index.wordAt(s.at));
      }
      if (externalPronVerifier) {
        const { wordSpans: wordSpans2 } = stepWordSpans(alignedObs);
        for (const [wi, at] of heardAt) {
          if (!at.length || open.has(wi) || decided.has(wi)) continue;
          const nextWordReady = wi + 1 < words.length && words[wi + 1].surah === words[wi].surah && heardAt.has(wi + 1) && reached >= words[wi + 1].end - 1;
          if (!final && !nextWordReady && reached < words[wi].end + 2) continue;
          const qk = `${occurrence}:wv:${wi}`;
          if (queuedPronWords.has(qk)) continue;
          const span = wordSpans2.get(wi);
          if (!span) continue;
          const ai = ayahOf[wi];
          const isAyahFirst = wi === ayahFirst[ai];
          const isAyahLast = wi === ayahLast[ai];
          const boundary = {
            pausedBefore: span.prevLastObs < 0 || isPausedBetween(alignedObs, span.prevLastObs, span.firstObs, isAyahFirst ? 80 : 160, isAyahFirst ? 160 : 200),
            pausedAfter: span.nextFirstObs < 0 ? final : isPausedBetween(alignedObs, span.lastObs, span.nextFirstObs, isAyahLast ? 80 : 160, isAyahLast ? 160 : 200),
            waslVowel: waslVowelAfter(alignedObs, span.lastObs)
          };
          const prevAt = !boundary.pausedBefore && wi > 0 && words[wi - 1].surah === words[wi].surah ? heardAt.get(wi - 1) : void 0;
          const nextAt = !boundary.pausedAfter && wi + 1 < words.length && words[wi + 1].surah === words[wi].surah ? heardAt.get(wi + 1) : void 0;
          const prevWi = prevAt?.length ? wi - 1 : null;
          const nextWi = nextAt?.length ? wi + 1 : null;
          const firstObsIdx = prevAt?.length ? prevAt[0] : at[0];
          const lastObsIdx = nextAt?.length ? nextAt[nextAt.length - 1] : at[at.length - 1];
          const cropStartFrame40 = alignedObs[firstObsIdx].start;
          const cropEndFrame40 = alignedObs[lastObsIdx + 1]?.start ?? alignedObs[lastObsIdx].end + 1;
          const f0 = alignedObs[at[0]].start, f1 = alignedObs[at.at(-1) + 1]?.start ?? alignedObs[at.at(-1)].end + 1;
          const confidence = heads.stats(f0, f1).confMean ?? at.reduce((a, k) => a + alignedObs[k].conf, 0) / at.length;
          queuedPronWords.add(qk);
          pendingPronWords.push({
            wi,
            prevWi,
            nextWi,
            cropStartFrame40,
            cropEndFrame40,
            confidence,
            boundary,
            occurrence,
            internalVowelDrops: internalVowelDrops(wi, f0, f1),
            isExactForm: (heard) => lexical.isExactForm(wi, heard)
          });
        }
        return;
      }
      const ids = (t) => [...t].map((p) => tokenId.get(p) ?? 0);
      for (const [wi, at] of heardAt) {
        const expected = ref.slice(words[wi].start, words[wi].end);
        const heard = at.map((k) => alignedObs[k].p).join("");
        if (!frames || broken.has(wi) || at.length !== expected.length || !(final || reached >= words[wi].end)) continue;
        const f0 = alignedObs[at[0]].start, f1 = alignedObs[at.at(-1) + 1]?.start ?? alignedObs[at.at(-1)].end + 1;
        if (f0 < frames.startFrame || f1 > frames.endFrame) continue;
        if (heard !== expected && !lexical.isExactForm(wi, heard)) {
          report(wi, `w${wi}`, () => {
            const e = heads.inter1Nll(ids(expected), f0, f1), h = heads.inter1Nll(ids(heard), f0, f1);
            const conf = heads.stats(f0, f1).confMean ?? at.reduce((a, k) => a + alignedObs[k].conf, 0) / at.length;
            return scorePhonemeSlip({
              expected,
              heard,
              conf,
              llrFinal: frames.nll(ids(expected), f0, f1) - frames.nll(ids(heard), f0, f1),
              llrInter1: e !== null && h !== null ? e - h : null
            }, cfg);
          });
        } else if (heads.hasInter1 && (!allowedPronunciation || allowedPronunciation.has("short_vowel"))) {
          report(wi, `w${wi}`, () => {
            const conf = heads.stats(f0, f1).confMean ?? at.reduce((a, k) => a + alignedObs[k].conf, 0) / at.length;
            if (conf < (cfg.minConf ?? 0.75)) return null;
            const b1 = Math.min(heads.end, f1 + CASE_INTER1_LAG);
            if (b1 <= f0) return null;
            const wEarly = heads.inter1Nll(ids(expected), f0, b1);
            if (wEarly === null || !Number.isFinite(wEarly)) return null;
            const wFinal = frames.nll(ids(expected), f0, f1);
            if (!Number.isFinite(wFinal)) return null;
            const need = cfg.slipNeed ?? 5;
            let best = null;
            for (let pos = 1; pos < expected.length - 1; pos++) {
              const ch = expected[pos];
              if (ch !== "a" && ch !== "i" && ch !== "u") continue;
              for (const v of ["a", "i", "u"]) {
                if (v === ch) continue;
                const alt = expected.slice(0, pos) + v + expected.slice(pos + 1);
                const altIds = ids(alt);
                const sEarly = heads.inter1Nll(altIds, f0, b1);
                if (sEarly === null || !Number.isFinite(sEarly)) continue;
                const llrEarly = wEarly - sEarly;
                if (llrEarly < need) continue;
                const sFinal = frames.nll(altIds, f0, f1);
                if (!Number.isFinite(sFinal) || wFinal - sFinal < -CASE_FINAL_FLOOR) continue;
                if (!best || llrEarly > best.llrEarly) best = { alt, llrEarly };
              }
            }
            if (!best) return null;
            return {
              errorClass: "short_vowel",
              state: "confirmed",
              confidence: conf,
              score: best.llrEarly,
              expected,
              observed: best.alt
            };
          });
        }
      }
      if (!heads.hasArticulatory || !index.aux) return;
      const edge = final ? Infinity : heads.auxEnd - 10;
      const { diagSteps, wordSpans } = stepWordSpans(alignedObs);
      for (let k = 0; k < diagSteps.length; k++) {
        const s = diagSteps[k];
        if (ref[s.ref] !== alignedObs[s.obs]?.p) continue;
        const nextDiagObs = k + 1 < diagSteps.length ? diagSteps[k + 1].obs : -1;
        const to = nextDiagObs >= 0 ? 2 * alignedObs[nextDiagObs].start : final ? heads.auxEnd : -1;
        if (to < 0 || to > edge) continue;
        const winFrom = articulatoryWindowStart(alignedObs, s.obs);
        const span = wordSpans.get(s.wi);
        const ai = ayahOf[s.wi];
        const isAyahFirst = s.wi === ayahFirst[ai];
        const isAyahLast = s.wi === ayahLast[ai];
        const boundary = {
          pausedBefore: span.prevLastObs < 0 || isPausedBetween(alignedObs, span.prevLastObs, span.firstObs, isAyahFirst ? 80 : 160, isAyahFirst ? 160 : 200),
          pausedAfter: span.nextFirstObs < 0 ? final : isPausedBetween(alignedObs, span.lastObs, span.nextFirstObs, isAyahLast ? 80 : 160, isAyahLast ? 160 : 200),
          waslVowel: waslVowelAfter(alignedObs, span.lastObs)
        };
        for (const head of ["tafkheem", "ghunna", "qalqalah"]) {
          const label = effectiveArticulatoryClass(index, head, s.wi, s.ref, boundary);
          if (label) report(s.wi, `${head}${s.ref}`, () => scoreArticulatorySite(heads, head, label, winFrom, to, cfg));
        }
      }
    };
    const anchorOn = (next, events) => {
      if (anchor === null && next === null && declared && obs.length) {
        anchor = passage.from;
        lead = obs.length;
        fromLock = false;
        furthest = -1;
      } else if (anchor === null && next !== null) {
        if (occurrencesOn) newOccurrencePass(next);
        anchor = next;
        const end = events.filter((e) => e.type === "position").at(-1).observed[0].word;
        const endWord = wordIndex(end);
        const span = words[endWord].end - words[next].start;
        lead = Math.max(0, obs.length - span - 4);
        fromLock = true;
        furthest = v3 ? Math.max(next, endWord) : -1;
      }
    };
    return {
      push(evidence, events) {
        if (boundaryToken) {
          const split = splitBoundaries(evidence, boundaryToken);
          evidence = split.evidence;
          if (split.boundaries.length) boundaryFrames = [...boundaryFrames, ...split.boundaries].slice(-512);
        }
        if (evidence.heads) heads.append(evidence.heads);
        for (const p of evidence.phonemes) for (const m of p.seamInsertions ?? []) {
          if (Number.isFinite(m.marginal) && m.marginal >= 0 && m.marginal <= 1 && Number.isInteger(m.fromFrame) && m.toFrame > m.fromFrame) {
            const key = insertionKey(m.word, m.observed, m.fromFrame, m.toFrame);
            insertionEvidence.set(key, Math.max(insertionEvidence.get(key) ?? 0, m.marginal));
          }
        }
        const out = [];
        frameMs = evidence.frameMs;
        if (frames && evidence.posteriors) frames.append(evidence.posteriors);
        const next = track(events, out);
        const before = obs.length;
        obs.push(...evidence.phonemes.map((p) => ({ ...p })));
        chunkFrom = before;
        markPhrases(before);
        const lastPh = obs.at(-1);
        if (lastPh) nowMs = Math.max(nowMs, (lastPh.end + 1) * frameMs);
        anchorOn(next, events);
        if (anchor === null) {
          if (obs.length > HISTORY) obs = obs.slice(-HISTORY);
        } else {
          const window = obs;
          evaluate(out, false);
          const measured = measureDurations(window);
          if (pronunciationCfg) judgePronunciation(out, measured, false, window);
        }
        if (frames && obs.length) {
          const floor = ledgerFloor();
          frames.dropBefore(floor === null ? obs[0].start : Math.min(obs[0].start, floor));
          if (heads.hasAny) heads.dropBefore(floor === null ? obs[0].start : Math.min(obs[0].start, floor));
        }
        return out;
      },
      end(events = []) {
        const out = [];
        const next = track(events, out);
        anchorOn(next, events);
        const window = obs;
        evaluate(out, true);
        const measured = anchor !== null && window.length ? measureDurations(window, true) : [];
        if (pronunciationCfg && anchor !== null && window.length) judgePronunciation(out, measured, true, window);
        return out;
      },
      mistakes() {
        return emitted.filter((e) => e.state === "confirmed" || policy.countResolved && e.state === "resolved");
      },
      durations() {
        return durations?.all() ?? [];
      },
      drainPronunciationWords() {
        return pendingPronWords.splice(0, pendingPronWords.length);
      },
      applyPronunciationJudgments(judgments) {
        const out = [];
        for (const item of judgments) emitPronJudgment(out, item.wi, item.occurrence, item.siteKey, item.judgment);
        return out;
      }
    };
  }

  // src/engine/seam-insertion.ts
  var add = (a, b) => a === -Infinity ? b : b === -Infinity ? a : Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
  function seamInsertionMarginal(frames, before, candidate, after, from, to, insertionCost2, repeats = true) {
    if (!before.length || !after.length || !candidate.length || !Number.isFinite(insertionCost2) || from < frames.startFrame || to > frames.endFrame || to <= from) return null;
    const groups = [...before, candidate, ...after];
    if (groups.some((g) => !g.length || g.some((f) => !f.length || f.some((p) => !Number.isInteger(p) || p <= 0)))) return null;
    const labels = [0];
    const arcs = [];
    const seen = /* @__PURE__ */ new Set();
    const state2 = (label) => {
      labels.push(label);
      return labels.length - 1;
    };
    const arc = (src, dst, cost = 0, insertion = false) => {
      const key = `${src}:${dst}:${cost}:${insertion}`;
      if (!seen.has(key)) {
        seen.add(key);
        arcs.push({ src, dst, cost, insertion });
      }
    };
    const connect = (sources, first, cost = 0, insertion = false, repeat = false) => {
      for (const src of sources) for (const dst of first) {
        if (src !== dst && (repeat || labels[src] === 0 || labels[src] !== labels[dst])) arc(src, dst, cost, insertion);
      }
    };
    const word = (forms, sources, inserted = false) => {
      const blank = state2(0), first = [], last = [];
      const unique = new Map(forms.map((f) => [JSON.stringify(f), f]));
      for (const form2 of unique.values()) {
        let prev = -1;
        for (let i = 0; i < form2.length; i++) {
          const current = state2(form2[i]);
          if (!i) first.push(current);
          else {
            const between = state2(0);
            arc(prev, between);
            arc(between, current);
            if (labels[prev] !== labels[current]) arc(prev, current);
          }
          prev = current;
        }
        last.push(prev);
        arc(prev, blank);
      }
      connect(sources, first, inserted ? insertionCost2 : 0, inserted);
      if (repeats) connect([...last, blank], first, 0, false, true);
      return { first, last, blank };
    };
    const side = (forms, sources) => {
      let first = [], tail;
      for (const variants of forms) {
        tail = word(variants, sources);
        if (!first.length) first = tail.first;
        sources = [...tail.last, tail.blank];
      }
      if (repeats) connect(sources, first, 0, false, true);
      return tail;
    };
    const left = side(before, [0]);
    const boundary = [...left.last, left.blank];
    const extra = word(candidate, boundary, true);
    const right = side(after, [...boundary, ...extra.last, extra.blank]);
    const finals = [...right.last, right.blank];
    for (let s = 0; s < labels.length; s++) arc(s, s);
    const S = labels.length, T = to - from;
    const alpha = [new Float64Array(S).fill(-Infinity)];
    alpha[0][0] = 0;
    for (let t = 0; t < T; t++) {
      const prev = alpha[t], next = new Float64Array(S).fill(-Infinity), row = frames.row(from + t);
      if (labels.some((p) => p >= row.length)) return null;
      for (const a of arcs) next[a.dst] = add(next[a.dst], prev[a.src] - a.cost + row[labels[a.dst]]);
      alpha.push(next);
    }
    let z = -Infinity;
    for (const s of finals) z = add(z, alpha[T][s]);
    if (!Number.isFinite(z)) return null;
    let beta = new Float64Array(S).fill(-Infinity), used = -Infinity;
    for (const s of finals) beta[s] = 0;
    for (let t = T - 1; t >= 0; t--) {
      const prev = new Float64Array(S).fill(-Infinity), row = frames.row(from + t);
      for (const a of arcs) {
        const b = -a.cost + row[labels[a.dst]] + beta[a.dst];
        prev[a.src] = add(prev[a.src], b);
        if (a.insertion) used = add(used, alpha[t][a.src] + b);
      }
      beta = prev;
    }
    return Math.max(0, Math.min(1, Math.exp(used - z)));
  }

  // src/runtime/word-verifier.ts
  var MEL_BINS = 80;
  var VOCAB_SIZE = 38;
  var MIN_CROP_10MS = 16;
  var MAX_CROP_10MS = 380;
  var CROP_PAD_10MS = 6;
  var DEFAULT_SHIFT_10MS = 8;
  var GEM_SPAN_PAD_20MS = 4;
  var MAX_DROP_GAP_20MS = 20;
  var DROP_VOWEL_LOGP = -2.5;
  var MIN_LOCAL_DROP_LLR = 2;
  var WAW_FA_NEED = 5;
  var ATTESTED_SWAP_NEED = 9;
  var CONSONANTS5 = [..."\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A"];
  var SHORT_VOWELS2 = /* @__PURE__ */ new Set(["a", "i", "u"]);
  var ALL_VOWELS = /* @__PURE__ */ new Set(["a", "i", "u", "A", "I", "U"]);
  var NASALS = /* @__PURE__ */ new Set(["\u0646", "\u0645", "\u06BA"]);
  var QALQALAH_LETTERS = /* @__PURE__ */ new Set(["\u0642", "\u0637", "\u0628", "\u062C", "\u062F"]);
  var sigmoid = (x) => 1 / (1 + Math.exp(-x));
  function softmax3At(logits, frame) {
    const o = frame * 3;
    const a = logits[o], b = logits[o + 1], c = logits[o + 2];
    const m = Math.max(a, b, c);
    const ea = Math.exp(a - m), eb = Math.exp(b - m), ec = Math.exp(c - m);
    const z = ea + eb + ec;
    return [ea / z, eb / z, ec / z];
  }
  function normalizeCropFbank(raw, t10) {
    const out = new Float32Array(t10 * MEL_BINS);
    for (let m = 0; m < MEL_BINS; m++) {
      let sum = 0;
      for (let t = 0; t < t10; t++) sum += raw[t * MEL_BINS + m];
      const mean = sum / t10;
      let sq = 0;
      for (let t = 0; t < t10; t++) {
        const d = raw[t * MEL_BINS + m] - mean;
        sq += d * d;
      }
      const invStd = 1 / (Math.sqrt(sq / t10) + 1e-5);
      for (let t = 0; t < t10; t++) {
        out[t * MEL_BINS + m] = (raw[t * MEL_BINS + m] - mean) * invStd;
      }
    }
    return out;
  }
  function ctcViterbiAlign20ms(logProbs, t20, targetIds, vocabSize = VOCAB_SIZE) {
    const L = targetIds.length;
    if (L === 0 || t20 < L) return null;
    const M = 2 * L + 1;
    const S = new Int32Array(M);
    for (let i = 0; i < L; i++) S[2 * i + 1] = targetIds[i];
    const NEG_INF = -1e30;
    let prev = new Float64Array(M).fill(NEG_INF);
    let curr = new Float64Array(M).fill(NEG_INF);
    const back = new Int8Array(t20 * M);
    prev[0] = logProbs[S[0]];
    if (M > 1) prev[1] = logProbs[S[1]];
    for (let t = 1; t < t20; t++) {
      curr.fill(NEG_INF);
      const rowOff = t * vocabSize;
      const bpOff = t * M;
      for (let s2 = 0; s2 < M; s2++) {
        let best = prev[s2];
        let step = 0;
        if (s2 > 0 && prev[s2 - 1] > best) {
          best = prev[s2 - 1];
          step = 1;
        }
        if (s2 > 1 && S[s2] !== 0 && S[s2] !== S[s2 - 2] && prev[s2 - 2] > best) {
          best = prev[s2 - 2];
          step = 2;
        }
        if (best > NEG_INF * 0.5) {
          curr[s2] = best + logProbs[rowOff + S[s2]];
          back[bpOff + s2] = step;
        }
      }
      const tmp = prev;
      prev = curr;
      curr = tmp;
    }
    let s = M - 1;
    if (M >= 2 && prev[M - 2] > prev[M - 1]) s = M - 2;
    if (!(prev[s] > NEG_INF * 0.5)) return null;
    const path = new Int32Array(t20);
    path[t20 - 1] = s;
    for (let t = t20 - 1; t > 0; t--) {
      s -= back[t * M + s];
      path[t - 1] = s;
    }
    const spans = Array.from({ length: L }, () => [-1, -1]);
    for (let t = 0; t < t20; t++) {
      const st = path[t];
      if ((st & 1) === 1) {
        const k = st >> 1;
        if (spans[k][0] < 0) spans[k][0] = t;
        spans[k][1] = t + 1;
      }
    }
    for (let k = 0; k < L; k++) {
      if (spans[k][0] < 0) return null;
    }
    return spans;
  }
  function wordCtcPhoneLlr(logProbs, t20, a20, b20, expectedId, vocabSize = VOCAB_SIZE) {
    const a = Math.max(0, Math.min(t20 - 1, a20));
    const b = Math.max(a + 1, Math.min(t20, b20));
    let expPeak = -1e30;
    let bestId = -1;
    let bestPeak = -1e30;
    const maxValid = vocabSize - 2;
    for (let j = 2; j <= maxValid; j++) {
      let peak = -1e30;
      for (let t = a; t < b; t++) {
        const v = logProbs[t * vocabSize + j];
        if (v > peak) peak = v;
      }
      if (j === expectedId) {
        expPeak = peak;
      } else if (peak > bestPeak) {
        bestPeak = peak;
        bestId = j;
      }
    }
    return { llr: bestPeak - expPeak, bestId };
  }
  var swapCache = /* @__PURE__ */ new WeakMap();
  function consonantSwaps(index, word) {
    let cache6 = swapCache.get(index);
    if (!cache6) {
      cache6 = { words: new Set(index.words.map((w) => index.phonemes.slice(w.start, w.end))), swaps: /* @__PURE__ */ new Map() };
      swapCache.set(index, cache6);
    }
    let swaps = cache6.swaps.get(word);
    if (!swaps) {
      swaps = [];
      for (let at = 0; at < word.length; at++) {
        const ch = word[at];
        if (!CONSONANTS5.includes(ch) || word[at - 1] === ch || word[at + 1] === ch) continue;
        for (const letter of CONSONANTS5) {
          if (letter === ch || confusionClass(ch, letter)) continue;
          const heard = word.slice(0, at) + letter + word.slice(at + 1);
          const wawFa = at === 0 && (ch + letter === "\u0648\u0641" || ch + letter === "\u0641\u0648");
          if (wawFa || cache6.words.has(heard)) {
            swaps.push({ word: heard, at, letter, need: wawFa ? WAW_FA_NEED : ATTESTED_SWAP_NEED });
          }
        }
      }
      cache6.swaps.set(word, swaps);
    }
    return swaps;
  }
  function createWordVerifier(spec, backend) {
    const charToId = /* @__PURE__ */ new Map();
    const idToChar = [""];
    for (let i = 0; i < spec.tokens.length; i++) {
      const ch = spec.tokens[i];
      charToId.set(ch, i + 1);
      idToChar.push(ch);
    }
    const vowelIds = [...ALL_VOWELS].map((v) => charToId.get(v));
    const shift10 = spec.streamShift10ms ?? DEFAULT_SHIFT_10MS;
    const wordText = (index, wi) => index.phonemes.slice(index.words[wi].start, index.words[wi].end);
    const encodeWord = (text) => {
      const ids = [];
      for (const ch of text) {
        const id = charToId.get(ch);
        if (id === void 0 || id <= 1) return null;
        ids.push(id);
      }
      return ids;
    };
    return {
      spec,
      backend,
      async verifyWord(site, fbankSlice, totalFrames10ms, index, cfg) {
        const curText = wordText(index, site.wi);
        if (!curText.length) return [];
        const prevText = site.prevWi !== null ? wordText(index, site.prevWi) : "";
        const nextText = site.nextWi !== null ? wordText(index, site.nextWi) : "";
        const ids = encodeWord(prevText + curText + nextText);
        if (!ids || !ids.length) return [];
        const s10 = Math.max(0, site.cropStartFrame40 * 4 - shift10 - CROP_PAD_10MS);
        const e10 = Math.min(totalFrames10ms, site.cropEndFrame40 * 4 - shift10 + CROP_PAD_10MS);
        const t10 = e10 - s10;
        if (t10 < MIN_CROP_10MS || t10 > MAX_CROP_10MS) return [];
        const raw = fbankSlice(s10, e10);
        if (!raw || raw.length !== t10 * MEL_BINS) return [];
        const norm2 = normalizeCropFbank(raw, t10);
        const out = await backend.run({
          fbank: { type: "float32", data: norm2, dims: [1, t10, MEL_BINS] },
          lengths: { type: "int64", data: BigInt64Array.from([BigInt(t10)]), dims: [1] }
        });
        const logProbs = out.log_probs?.data;
        const gemLogits = out.gem_logits?.data;
        const tafLogits = out.tafkheem_logits?.data;
        const ghLogits = out.ghunna_logits?.data;
        const qalLogits = out.qalqalah_logits?.data;
        const l20Arr = out.lengths_20ms?.data;
        if (!logProbs) return [];
        const t20 = l20Arr ? Number(l20Arr[0]) : Math.floor(logProbs.length / VOCAB_SIZE);
        const spans = ctcViterbiAlign20ms(logProbs, t20, ids, VOCAB_SIZE);
        if (!spans) return [];
        const minConf = cfg.minConf ?? 0.75;
        const judgeState = site.confidence >= minConf ? "confirmed" : "uncertain";
        const curStart = prevText.length;
        const wordInfo = index.words[site.wi];
        const results = [];
        let bestSlip = null;
        for (let ci = 0; ci < curText.length; ci++) {
          const ch = curText[ci];
          const expId = ids[curStart + ci];
          if (ci === curText.length - 1 && SHORT_VOWELS2.has(ch) && site.boundary.pausedAfter) continue;
          const [a20, b20] = spans[curStart + ci];
          const { llr, bestId } = wordCtcPhoneLlr(logProbs, t20, a20, b20, expId, VOCAB_SIZE);
          if (bestId < 0) continue;
          const obsCh = idToChar[bestId];
          if (!obsCh) continue;
          const errClass = confusionClass(ch, obsCh);
          if (!errClass) continue;
          const need = cfg.slipNeed ?? (errClass === "short_vowel" ? 6 : 6.8);
          if (llr < need) continue;
          const candidateWord = curText.slice(0, ci) + obsCh + curText.slice(ci + 1);
          if (site.isExactForm(candidateWord)) continue;
          if (!bestSlip || llr > bestSlip.llr) {
            bestSlip = { llr, errorClass: errClass, observed: candidateWord };
          }
        }
        if (!bestSlip && site.internalVowelDrops && (!cfg.classes || cfg.classes.includes("short_vowel"))) {
          const row = (t) => logProbs.subarray(t * VOCAB_SIZE, (t + 1) * VOCAB_SIZE);
          const written = ctcNll(row, ids, 0, t20);
          for (const { position, llr: early } of site.internalVowelDrops) {
            if (position < 2 || position + 2 >= curText.length || !SHORT_VOWELS2.has(curText[position])) continue;
            const k = curStart + position;
            if (spans[k + 1][0] - spans[k - 1][1] > MAX_DROP_GAP_20MS) continue;
            const from = spans[k - 1][0], to = spans[k + 1][1];
            let peak = -Infinity;
            for (let t = from; t < to; t++) {
              for (const id of vowelIds) peak = Math.max(peak, logProbs[t * VOCAB_SIZE + id]);
            }
            if (!Number.isFinite(peak) || peak >= DROP_VOWEL_LOGP) continue;
            const local = written - ctcNll(row, ids.filter((_, j) => j !== k), 0, t20);
            const llr = local + early;
            if (local < MIN_LOCAL_DROP_LLR || !Number.isFinite(llr) || llr < (cfg.slipNeed ?? 5)) continue;
            const observed = curText.slice(0, position) + curText.slice(position + 1);
            if (site.isExactForm(observed)) continue;
            if (!bestSlip || llr > bestSlip.llr) bestSlip = { llr, errorClass: "short_vowel", observed };
          }
        }
        const swaps = bestSlip || cfg.classes && !cfg.classes.includes("consonant_other") ? [] : consonantSwaps(index, curText);
        if (swaps.length) {
          const row = (t) => logProbs.subarray(t * VOCAB_SIZE, (t + 1) * VOCAB_SIZE);
          const written = ctcNll(row, ids, 0, t20);
          const alone = index.isolatedWordForms?.[site.wi] ?? curText;
          let bestOver = 0;
          for (const swap of swaps) {
            const need = cfg.slipNeed ?? swap.need;
            if (written < need) continue;
            if (alone[swap.at] === swap.letter || alone[swap.at - curText.length + alone.length] === swap.letter) continue;
            if (site.isExactForm(swap.word)) continue;
            const heard = ids.slice();
            heard[curStart + swap.at] = charToId.get(swap.letter);
            const llr = written - ctcNll(row, heard, 0, t20);
            if (llr < need || bestSlip && llr - need <= bestOver) continue;
            bestOver = llr - need;
            bestSlip = { llr, errorClass: "consonant_other", observed: swap.word };
          }
        }
        if (bestSlip) {
          results.push({
            wi: site.wi,
            occurrence: site.occurrence,
            siteKey: `w${site.wi}`,
            judgment: {
              errorClass: bestSlip.errorClass,
              state: judgeState,
              confidence: site.confidence,
              score: bestSlip.llr,
              expected: curText,
              observed: bestSlip.observed
            }
          });
        }
        const aux = index.aux;
        if (!aux) return results;
        const artBelow = cfg.articulatoryBelow ?? 0.2;
        for (let ci = 0; ci < curText.length; ci++) {
          const ch = curText[ci];
          const refPos = wordInfo.start + ci;
          const [a20Raw, b20Raw] = spans[curStart + ci];
          const a20 = Math.max(0, Math.min(t20 - 1, a20Raw));
          const b20 = Math.max(a20 + 1, Math.min(t20, b20Raw));
          const nF = b20 - a20;
          if (gemLogits && !ALL_VOWELS.has(ch) && aux.gem[refPos] === "1") {
            const pausedIdgham = ci === 0 && site.boundary.pausedBefore && index.isolatedWordForms?.[site.wi]?.startsWith(ch);
            const k = curStart + ci;
            const left = k > 0 ? Math.floor((a20 + spans[k - 1][1]) / 2) : 0;
            const right = k + 1 < spans.length ? Math.ceil((b20 + spans[k + 1][0]) / 2) : t20;
            const start = Math.max(left, a20 - GEM_SPAN_PAD_20MS);
            const end = Math.min(right, b20 + GEM_SPAN_PAD_20MS);
            let pGem = 0;
            for (let t = start; t < end; t++) {
              pGem = Math.max(pGem, sigmoid(gemLogits[t * 2 + 1] - gemLogits[t * 2]));
            }
            const gemBelow = cfg.gemProbBelow ?? (ci > 0 && end - start <= 5 ? 0.12 : 5e-3);
            if (!pausedIdgham && pGem < gemBelow) {
              results.push({
                wi: site.wi,
                occurrence: site.occurrence,
                siteKey: `gem${refPos}`,
                judgment: {
                  errorClass: "missing_shadda",
                  state: judgeState,
                  confidence: site.confidence,
                  score: 1 - pGem
                }
              });
            }
          }
          if (tafLogits && (ch === "\u0631" || ch === "\u0644")) {
            const expectedTaf = effectiveArticulatoryClass(index, "tafkheem", site.wi, refPos, site.boundary);
            const rawTaf = Number(aux.tafkheem[refPos]);
            let sumHeavy = 0;
            for (let t = a20; t < b20; t++) sumHeavy += softmax3At(tafLogits, t)[2];
            const pHeavy = sumHeavy / nF;
            if (expectedTaf === 2 && pHeavy < artBelow) {
              results.push({
                wi: site.wi,
                occurrence: site.occurrence,
                siteKey: `tafkheem${refPos}`,
                judgment: {
                  errorClass: "tafkheem",
                  state: judgeState,
                  confidence: site.confidence,
                  score: 1 - pHeavy,
                  expected: ARTICULATORY_CLASSES.tafkheem[2],
                  observed: ARTICULATORY_CLASSES.tafkheem[0]
                }
              });
            } else if (expectedTaf === null && rawTaf === 0 && pHeavy > 1 - Math.min(artBelow, 0.15)) {
              results.push({
                wi: site.wi,
                occurrence: site.occurrence,
                siteKey: `tafkheem${refPos}`,
                judgment: {
                  errorClass: "tafkheem",
                  state: judgeState,
                  confidence: site.confidence,
                  score: pHeavy,
                  expected: ARTICULATORY_CLASSES.tafkheem[0],
                  observed: ARTICULATORY_CLASSES.tafkheem[2]
                }
              });
            }
          }
          if (ghLogits && NASALS.has(ch)) {
            const expectedGh = effectiveArticulatoryClass(index, "ghunna", site.wi, refPos, site.boundary);
            if (expectedGh === 2) {
              let sumHeld = 0;
              for (let t = a20; t < b20; t++) sumHeld += softmax3At(ghLogits, t)[2];
              const pHeld = sumHeld / nF;
              if (pHeld < artBelow) {
                results.push({
                  wi: site.wi,
                  occurrence: site.occurrence,
                  siteKey: `ghunna${refPos}`,
                  judgment: {
                    errorClass: "ghunna",
                    state: judgeState,
                    confidence: site.confidence,
                    score: 1 - pHeld,
                    expected: ARTICULATORY_CLASSES.ghunna[2],
                    observed: ARTICULATORY_CLASSES.ghunna[1]
                  }
                });
              }
            }
          }
          if (qalLogits && QALQALAH_LETTERS.has(ch)) {
            const expectedQal = effectiveArticulatoryClass(index, "qalqalah", site.wi, refPos, site.boundary);
            if (expectedQal === 1 || expectedQal === 2) {
              let sumPresent = 0;
              for (let t = a20; t < b20; t++) sumPresent += 1 - softmax3At(qalLogits, t)[0];
              const pQal = sumPresent / nF;
              if (pQal < Math.min(artBelow, 0.18)) {
                results.push({
                  wi: site.wi,
                  occurrence: site.occurrence,
                  siteKey: `qalqalah${refPos}`,
                  judgment: {
                    errorClass: "qalqalah",
                    state: judgeState,
                    confidence: site.confidence,
                    score: 1 - pQal,
                    expected: ARTICULATORY_CLASSES.qalqalah[expectedQal],
                    observed: ARTICULATORY_CLASSES.qalqalah[0]
                  }
                });
              }
            }
          }
        }
        return results;
      },
      release: () => backend.release()
    };
  }

  // src/engine/phrases-v1.json
  var phrases_v1_default = {
    version: "phrases-v1",
    profile: {
      rewaya: "hafs",
      madd_monfasel_len: 4,
      madd_mottasel_len: 4,
      madd_mottasel_waqf: 4,
      madd_aared_len: 2
    },
    phrases: [
      {
        name: "istiadha",
        text: "\u0623\u064E\u0639\u064F\u0648\u0630\u064F \u0628\u0650\u0671\u0644\u0644\u0651\u064E\u0647\u0650 \u0645\u0650\u0646\u064E \u0671\u0644\u0634\u0651\u064E\u064A\u0652\u0637\u064E\u0640\u0670\u0646\u0650 \u0671\u0644\u0631\u0651\u064E\u062C\u0650\u064A\u0645\u0650",
        p: "\u0621\u064E\u0639\u064F\u06E5\u06E5\u0630\u064F\u0628\u0650\u0644\u0644\u064E\u0627\u0627\u0647\u0650\u0645\u0650\u0646\u064E\u0634\u0634\u064E\u064A\u0637\u064E\u0627\u0627\u0646\u0650\u0631\u0631\u064E\u062C\u0650\u06E6\u06E6\u0645"
      },
      {
        name: "takbir",
        text: "\u0671\u0644\u0644\u0651\u064E\u0647\u064F \u0623\u064E\u0643\u0652\u0628\u064E\u0631\u064F",
        p: "\u0621\u064E\u0644\u0644\u064E\u0627\u0627\u0647\u064F\u0621\u064E\u0643\u0628\u064E\u0631"
      },
      {
        name: "tasmi",
        text: "\u0633\u064E\u0645\u0650\u0639\u064E \u0671\u0644\u0644\u0651\u064E\u0647\u064F \u0644\u0650\u0645\u064E\u0646\u0652 \u062D\u064E\u0645\u0650\u062F\u064E\u0647\u064F\u06E5",
        p: "\u0633\u064E\u0645\u0650\u0639\u064E\u0644\u0644\u064E\u0627\u0627\u0647\u064F\u0644\u0650\u0645\u064E\u0646\u062D\u064E\u0645\u0650\u062F\u064E\u0647"
      },
      {
        name: "tahmid",
        text: "\u0631\u064E\u0628\u0651\u064E\u0646\u064E\u0627 \u0648\u064E\u0644\u064E\u0643\u064E \u0671\u0644\u0652\u062D\u064E\u0645\u0652\u062F\u064F",
        p: "\u0631\u064E\u0628\u0628\u064E\u0646\u064E\u0627\u0627\u0648\u064E\u0644\u064E\u0643\u064E\u0644\u062D\u064E\u0645\u062F\u0687"
      },
      {
        name: "ruku",
        text: "\u0633\u064F\u0628\u0652\u062D\u064E\u0640\u0670\u0646\u064E \u0631\u064E\u0628\u0651\u0650\u0649\u064E \u0671\u0644\u0652\u0639\u064E\u0638\u0650\u064A\u0645\u0650",
        p: "\u0633\u064F\u0628\u0687\u062D\u064E\u0627\u0627\u0646\u064E\u0631\u064E\u0628\u0628\u0650\u064A\u064E\u0644\u0639\u064E\u0638\u0650\u06E6\u06E6\u0645"
      },
      {
        name: "sujud",
        text: "\u0633\u064F\u0628\u0652\u062D\u064E\u0640\u0670\u0646\u064E \u0631\u064E\u0628\u0651\u0650\u0649\u064E \u0671\u0644\u0652\u0623\u064E\u0639\u0652\u0644\u064E\u0649\u0670",
        p: "\u0633\u064F\u0628\u0687\u062D\u064E\u0627\u0627\u0646\u064E\u0631\u064E\u0628\u0628\u0650\u064A\u064E\u0644\u0621\u064E\u0639\u0644\u064E\u0627\u0627"
      },
      {
        name: "taslim",
        text: "\u0671\u0644\u0633\u0651\u064E\u0644\u064E\u0640\u0670\u0645\u064F \u0639\u064E\u0644\u064E\u064A\u0652\u0643\u064F\u0645\u0652 \u0648\u064E\u0631\u064E\u062D\u0652\u0645\u064E\u0629\u064F \u0671\u0644\u0644\u0651\u064E\u0647\u0650",
        p: "\u0621\u064E\u0633\u0633\u064E\u0644\u064E\u0627\u0627\u0645\u064F\u0639\u064E\u0644\u064E\u064A\u0643\u064F\u0645\u0648\u064E\u0631\u064E\u062D\u0645\u064E\u062A\u064F\u0644\u0644\u064E\u0627\u0627\u0647"
      },
      {
        name: "amin",
        text: "\u0621\u064E\u0627\u0645\u0650\u064A\u0646\u064E",
        p: "\u0621\u064E\u0627\u0627\u0645\u0650\u06E6\u06E6\u0646"
      }
    ]
  };

  // src/runtime/models-v1.json
  var models_v1_default = {
    schema: 1,
    tiers: [
      {
        tier: "lite",
        id: "spliced-clean-lite",
        version: "1-int8",
        base: "models/spliced-clean-lite/1-int8/",
        bytes: 24650054,
        sha256: "4974de78d3c35d2542e7a24d99b747e1160d6e31e366fb68492b74a789890f1b",
        supported: [
          "wrong_word",
          "omitted_word",
          "added_word",
          "skipped_passage"
        ],
        manifest: {
          schema: 1,
          id: "spliced-clean-lite",
          format: "onnx-int8",
          arch: "zipformer2-streaming-ctc",
          inventory: "muaalem-v3_2-phonemes",
          tokens: "\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A\u0627\u06E6\u06E5\u064E\u064F\u0650\u06EA\u0640\u0672\u0687\u06BA\u06FE\u06DC\u0619",
          blank: 0,
          sampleRate: 16e3,
          frameMs: 40,
          fbank: {
            mels: 80,
            frameShiftMs: 10,
            frameLengthMs: 25,
            highFreq: -400,
            snipEdges: true,
            padValue: -23.0259
          },
          window: 45,
          shift: 32,
          chunk: 16,
          leftContext: 128,
          states: [
            {
              name: "cached_key_0",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_0",
              shape: [
                1,
                1,
                128,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_0",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_0",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_1",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_1",
              shape: [
                1,
                1,
                128,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_1",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_1",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_2",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_2",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_2",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_2",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_3",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_3",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_3",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_3",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_4",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_4",
              shape: [
                1,
                1,
                32,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_4",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_4",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_4",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_4",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_5",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_5",
              shape: [
                1,
                1,
                32,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_5",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_5",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_5",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_5",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_6",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_6",
              shape: [
                1,
                1,
                16,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_6",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_6",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_6",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_6",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_7",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_7",
              shape: [
                1,
                1,
                16,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_7",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_7",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_7",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_7",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_8",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_8",
              shape: [
                1,
                1,
                32,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_8",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_8",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_8",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_8",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_9",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_9",
              shape: [
                1,
                1,
                32,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_9",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_9",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_9",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_9",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_10",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_10",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_10",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_10",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_10",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_10",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_11",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_11",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_11",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_11",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_11",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_11",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "embed_states",
              shape: [
                1,
                128,
                3,
                19
              ],
              dtype: "float32"
            },
            {
              name: "processed_lens",
              shape: [
                1
              ],
              dtype: "int64"
            }
          ],
          file: "model.onnx",
          bytes: 24650054,
          sha256: "4974de78d3c35d2542e7a24d99b747e1160d6e31e366fb68492b74a789890f1b",
          trainStep: 30287,
          supported: [
            "wrong_word",
            "omitted_word",
            "added_word",
            "skipped_passage"
          ],
          quantizedFrom: "3af366b9ae5c2587293748b2a09ea664c531206112829bfcd88ca84edcb544ab"
        },
        note: "spliced-clean-lite, dynamic int8 MatMul; gold PER 5.74%"
      },
      {
        tier: "full",
        id: "spliced-clean",
        version: "1-int8",
        base: "models/spliced-clean/1-int8/",
        bytes: 67759744,
        sha256: "714e98addee73b1b8781ad7d99b6d3c745acd9116638baf4e12891f53a15af1b",
        supported: [
          "wrong_word",
          "omitted_word",
          "added_word",
          "skipped_passage"
        ],
        manifest: {
          schema: 1,
          id: "spliced-clean",
          format: "onnx-int8",
          arch: "zipformer2-streaming-ctc",
          inventory: "muaalem-v3_2-phonemes",
          tokens: "\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A\u0627\u06E6\u06E5\u064E\u064F\u0650\u06EA\u0640\u0672\u0687\u06BA\u06FE\u06DC\u0619",
          blank: 0,
          sampleRate: 16e3,
          frameMs: 40,
          fbank: {
            mels: 80,
            frameShiftMs: 10,
            frameLengthMs: 25,
            highFreq: -400,
            snipEdges: true,
            padValue: -23.0259
          },
          window: 45,
          shift: 32,
          chunk: 16,
          leftContext: 128,
          states: [
            {
              name: "cached_key_0",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_0",
              shape: [
                1,
                1,
                128,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_0",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_0",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_1",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_1",
              shape: [
                1,
                1,
                128,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_1",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_1",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_2",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_2",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_2",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_2",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_3",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_3",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_3",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_3",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_4",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_4",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_4",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_4",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_4",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_4",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_5",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_5",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_5",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_5",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_5",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_5",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_6",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_6",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_6",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_6",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_6",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_6",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_7",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_7",
              shape: [
                1,
                1,
                16,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_7",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_7",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_7",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_7",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_8",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_8",
              shape: [
                1,
                1,
                16,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_8",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_8",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_8",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_8",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_9",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_9",
              shape: [
                1,
                1,
                16,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_9",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_9",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_9",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_9",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_10",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_10",
              shape: [
                1,
                1,
                16,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_10",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_10",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_10",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_10",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_11",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_11",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_11",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_11",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_11",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_11",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_12",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_12",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_12",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_12",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_12",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_12",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_13",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_13",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_13",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_13",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_13",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_13",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_14",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_14",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_14",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_14",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_14",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_14",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_15",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_15",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_15",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_15",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_15",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_15",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "embed_states",
              shape: [
                1,
                128,
                3,
                19
              ],
              dtype: "float32"
            },
            {
              name: "processed_lens",
              shape: [
                1
              ],
              dtype: "int64"
            }
          ],
          file: "model.onnx",
          bytes: 67759744,
          sha256: "714e98addee73b1b8781ad7d99b6d3c745acd9116638baf4e12891f53a15af1b",
          trainStep: 30287,
          supported: [
            "wrong_word",
            "omitted_word",
            "added_word",
            "skipped_passage"
          ],
          quantizedFrom: "a8552d517fa1393b91c9fe00145fafe0c80166e2aa408aeda08b2685930c71a8"
        },
        note: "Ticket 10: spliced-clean, dynamic int8 (MatMul weights), 67.8 MB. Gold PER 4.82% vs 4.80% fp32 ONNX."
      }
    ]
  };

  // src/runtime/registry.ts
  var MODEL_REGISTRY = { ...models_v1_default, auxiliary: [{
    id: "muaalem-v3_2-insertion",
    purpose: "seam-insertion",
    precision: "float32",
    inventory: "muaalem-v3_2-phonemes",
    file: "teacher.onnx",
    bytes: 11342825,
    sha256: "5ee50c2b14d7e8e4808ee4adc33e6114f73481b607291136992a5d45444a1e18",
    externalData: [{
      file: "teacher.onnx.data",
      bytes: 2422885632,
      sha256: "d3f24efba836219f0c556ad25e3a1046f9caf36b2ed639cd283f795c78da58b4"
    }]
  }] };
  function withBase(r, base) {
    const root = base.endsWith("/") ? base : `${base}/`;
    const resolve = (u) => /^[a-z]+:/.test(u) ? u : root + u;
    return {
      ...r,
      tiers: r.tiers.map((t) => ({ ...t, base: resolve(t.base) })),
      ...r.verifier ? { verifier: { ...r.verifier, base: resolve(r.verifier.base) } } : {}
    };
  }

  // src/models-v2.json
  var models_v2_default = {
    schema: 1,
    tiers: [
      {
        tier: "lite",
        id: "tilawa-v2-lite-c16-l128-int8",
        version: "1",
        base: "models/tilawa-v2-lite-c16-l128-int8/1/",
        bytes: 24684101,
        sha256: "46a9eb19dd20174dd7236364202f98d6f35027c6aba9e1c550d4ad69f34557af",
        supported: [
          "wrong_word",
          "omitted_word",
          "added_word",
          "skipped_passage"
        ],
        manifest: {
          schema: 2,
          id: "tilawa-v2-lite-c16-l128-int8",
          profile: "lite",
          format: "onnx-int8-full",
          arch: "zipformer2-streaming-v2-multihead",
          vocab: "tilawa-atomic-v3",
          inventory: "tilawa-atomic-v3",
          vocabSize: 38,
          tokens: "|\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A\u06BAaiuAIU~",
          symbols: [
            "blank",
            "|",
            "\u0621",
            "\u0628",
            "\u062A",
            "\u062B",
            "\u062C",
            "\u062D",
            "\u062E",
            "\u062F",
            "\u0630",
            "\u0631",
            "\u0632",
            "\u0633",
            "\u0634",
            "\u0635",
            "\u0636",
            "\u0637",
            "\u0638",
            "\u0639",
            "\u063A",
            "\u0641",
            "\u0642",
            "\u0643",
            "\u0644",
            "\u0645",
            "\u0646",
            "\u0647",
            "\u0648",
            "\u064A",
            "\u06BA",
            "a",
            "i",
            "u",
            "aa",
            "ii",
            "uu",
            "foreign"
          ],
          blank: 0,
          wordBoundary: 1,
          sampleRate: 16e3,
          frameMs: 40,
          auxFrameMs: 20,
          fbank: {
            mels: 80,
            frameShiftMs: 10,
            frameLengthMs: 25,
            highFreq: -400,
            snipEdges: true,
            padValue: -23.0259
          },
          window: 45,
          shift: 32,
          chunkSize: 16,
          chunk: 16,
          leftContext: 128,
          heads: {
            log_probs: {
              name: "log_probs",
              shape: [
                1,
                8,
                38
              ],
              dtype: "float32",
              frameMs: 40,
              kind: "log_probs"
            },
            inter1_log_probs: {
              name: "inter1_log_probs",
              shape: [
                1,
                8,
                38
              ],
              dtype: "float32",
              frameMs: 40,
              kind: "log_probs"
            },
            timing_log_probs: {
              name: "timing_log_probs",
              shape: [
                1,
                16,
                38
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "log_probs"
            },
            gem: {
              name: "gem",
              shape: [
                1,
                16,
                2
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits"
            },
            boundary: {
              name: "boundary",
              shape: [
                1,
                16
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logit"
            },
            conf: {
              name: "conf",
              shape: [
                1,
                16
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logit"
            }
          },
          states: [
            {
              name: "cached_key_0",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_0",
              shape: [
                1,
                1,
                128,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_0",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_0",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_1",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_1",
              shape: [
                1,
                1,
                128,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_1",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_1",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_2",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_2",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_2",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_2",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_3",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_3",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_3",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_3",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_4",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_4",
              shape: [
                1,
                1,
                32,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_4",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_4",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_4",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_4",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_5",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_5",
              shape: [
                1,
                1,
                32,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_5",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_5",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_5",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_5",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_6",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_6",
              shape: [
                1,
                1,
                16,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_6",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_6",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_6",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_6",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_7",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_7",
              shape: [
                1,
                1,
                16,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_7",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_7",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_7",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_7",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_8",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_8",
              shape: [
                1,
                1,
                32,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_8",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_8",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_8",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_8",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_9",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_9",
              shape: [
                1,
                1,
                32,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_9",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_9",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_9",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_9",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_10",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_10",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_10",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_10",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_10",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_10",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_11",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_11",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_11",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_11",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_11",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_11",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "embed_states",
              shape: [
                1,
                128,
                3,
                19
              ],
              dtype: "float32"
            },
            {
              name: "processed_lens",
              shape: [
                1
              ],
              dtype: "int64"
            }
          ],
          file: "model.onnx",
          bytes: 24684101,
          sha256: "46a9eb19dd20174dd7236364202f98d6f35027c6aba9e1c550d4ad69f34557af",
          trainStep: 4080,
          supported: [
            "wrong_word",
            "omitted_word",
            "added_word",
            "skipped_passage"
          ],
          trainingSources: [
            {
              id: "Salama1429/tarteel-ai-everyayah-Quran",
              license: "mit",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "azizbekphd/ikhlas_recitations",
              license: "mit",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "fawazahmed0/quran-audio",
              license: "cc0-1.0",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "field-dev-v2",
              license: "consented",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "help/v1",
              license: "consented",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "obadx/muaalem-annotated-v3",
              license: "mit",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "obadx/qdat",
              license: "mit",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "rabah2026/Quran-Ayah-Corpus",
              license: "apache-2.0",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "sobolev210/quran-recitation-errors",
              license: "mit",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "tarteel-ai/tlog",
              license: "cc-by-4.0",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "zaibihassan/Quranic-Recitation-Data",
              license: "apache-2.0",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            }
          ],
          quantizedFrom: "f9157f92866206d1117cf5bb19af3316411c7b7839545efd07a4cb8c1cfa356e",
          excludedNodes: []
        },
        note: "Tilawa v2 lite, 16-frame chunks, dynamic int8. Phase 5 holdout (p5-tilawa-v2-final)."
      },
      {
        tier: "full",
        id: "tilawa-v2-full-c16-l128-int8",
        version: "1",
        base: "models/tilawa-v2-full-c16-l128-int8/1/",
        bytes: 67805289,
        sha256: "755f72bd74d7a1867823ad1a5849c04439454a0fbf571713a49168a01c157f8a",
        supported: [
          "wrong_word",
          "omitted_word",
          "added_word",
          "skipped_passage"
        ],
        manifest: {
          schema: 2,
          id: "tilawa-v2-full-c16-l128-int8",
          profile: "full",
          format: "onnx-int8-full",
          arch: "zipformer2-streaming-v2-multihead",
          vocab: "tilawa-atomic-v3",
          inventory: "tilawa-atomic-v3",
          vocabSize: 38,
          tokens: "|\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A\u06BAaiuAIU~",
          symbols: [
            "blank",
            "|",
            "\u0621",
            "\u0628",
            "\u062A",
            "\u062B",
            "\u062C",
            "\u062D",
            "\u062E",
            "\u062F",
            "\u0630",
            "\u0631",
            "\u0632",
            "\u0633",
            "\u0634",
            "\u0635",
            "\u0636",
            "\u0637",
            "\u0638",
            "\u0639",
            "\u063A",
            "\u0641",
            "\u0642",
            "\u0643",
            "\u0644",
            "\u0645",
            "\u0646",
            "\u0647",
            "\u0648",
            "\u064A",
            "\u06BA",
            "a",
            "i",
            "u",
            "aa",
            "ii",
            "uu",
            "foreign"
          ],
          blank: 0,
          wordBoundary: 1,
          sampleRate: 16e3,
          frameMs: 40,
          auxFrameMs: 20,
          fbank: {
            mels: 80,
            frameShiftMs: 10,
            frameLengthMs: 25,
            highFreq: -400,
            snipEdges: true,
            padValue: -23.0259
          },
          window: 45,
          shift: 32,
          chunkSize: 16,
          chunk: 16,
          leftContext: 128,
          heads: {
            log_probs: {
              name: "log_probs",
              shape: [
                1,
                8,
                38
              ],
              dtype: "float32",
              frameMs: 40,
              kind: "log_probs"
            },
            inter1_log_probs: {
              name: "inter1_log_probs",
              shape: [
                1,
                8,
                38
              ],
              dtype: "float32",
              frameMs: 40,
              kind: "log_probs"
            },
            timing_log_probs: {
              name: "timing_log_probs",
              shape: [
                1,
                16,
                38
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "log_probs"
            },
            gem: {
              name: "gem",
              shape: [
                1,
                16,
                2
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits"
            },
            boundary: {
              name: "boundary",
              shape: [
                1,
                16
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logit"
            },
            conf: {
              name: "conf",
              shape: [
                1,
                16
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logit"
            }
          },
          states: [
            {
              name: "cached_key_0",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_0",
              shape: [
                1,
                1,
                128,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_0",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_0",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_1",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_1",
              shape: [
                1,
                1,
                128,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_1",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_1",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_2",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_2",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_2",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_2",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_3",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_3",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_3",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_3",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_4",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_4",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_4",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_4",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_4",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_4",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_5",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_5",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_5",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_5",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_5",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_5",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_6",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_6",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_6",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_6",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_6",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_6",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_7",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_7",
              shape: [
                1,
                1,
                16,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_7",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_7",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_7",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_7",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_8",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_8",
              shape: [
                1,
                1,
                16,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_8",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_8",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_8",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_8",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_9",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_9",
              shape: [
                1,
                1,
                16,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_9",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_9",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_9",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_9",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_10",
              shape: [
                16,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_10",
              shape: [
                1,
                1,
                16,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_10",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_10",
              shape: [
                16,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_10",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_10",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_11",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_11",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_11",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_11",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_11",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_11",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_12",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_12",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_12",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_12",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_12",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_12",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_13",
              shape: [
                32,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_13",
              shape: [
                1,
                1,
                32,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_13",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_13",
              shape: [
                32,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_13",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_13",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_14",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_14",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_14",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_14",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_14",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_14",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_15",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_15",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_15",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_15",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_15",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_15",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "embed_states",
              shape: [
                1,
                128,
                3,
                19
              ],
              dtype: "float32"
            },
            {
              name: "processed_lens",
              shape: [
                1
              ],
              dtype: "int64"
            }
          ],
          file: "model.onnx",
          bytes: 67805289,
          sha256: "755f72bd74d7a1867823ad1a5849c04439454a0fbf571713a49168a01c157f8a",
          trainStep: 4080,
          supported: [
            "wrong_word",
            "omitted_word",
            "added_word",
            "skipped_passage"
          ],
          trainingSources: [
            {
              id: "Salama1429/tarteel-ai-everyayah-Quran",
              license: "mit",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "azizbekphd/ikhlas_recitations",
              license: "mit",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "fawazahmed0/quran-audio",
              license: "cc0-1.0",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "field-dev-v2",
              license: "consented",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "help/v1",
              license: "consented",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "obadx/muaalem-annotated-v3",
              license: "mit",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "obadx/qdat",
              license: "mit",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "rabah2026/Quran-Ayah-Corpus",
              license: "apache-2.0",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "sobolev210/quran-recitation-errors",
              license: "mit",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "tarteel-ai/tlog",
              license: "cc-by-4.0",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            },
            {
              id: "zaibihassan/Quranic-Recitation-Data",
              license: "apache-2.0",
              manifestSha256: "e9b535995dc1807e18edd5a6dbb372e566ef4c704265faf29aa5cbe228150110"
            }
          ],
          quantizedFrom: "f004240242a8fa24d901ce61b11d2b5ee9f1eba82a6fc2a43256c92e0f7e3be1",
          excludedNodes: []
        },
        note: "Tilawa v2 full, 16-frame chunks, dynamic int8. Phase 5 holdout (p5-tilawa-v2-final)."
      }
    ]
  };

  // src/models-v3.json
  var models_v3_default = {
    schema: 1,
    tiers: [
      {
        tier: "lite",
        id: "tilawa-v3-lite-c16-l256-int8",
        version: "1",
        base: "models/tilawa-v3-lite-c16-l256-int8/1/",
        bytes: 24869045,
        sha256: "532f6195f75e4801ce4f99797de891debc5dc6bde27d9cfc4d9a8ab87409533a",
        supported: [
          "wrong_word",
          "omitted_word",
          "added_word",
          "skipped_passage"
        ],
        manifest: {
          schema: 2,
          id: "tilawa-v3-lite-c16-l256-int8",
          profile: "lite",
          format: "onnx-int8-full",
          arch: "zipformer2-streaming-v2-multihead",
          vocab: "tilawa-atomic-v3",
          inventory: "tilawa-atomic-v3",
          vocabSize: 38,
          tokens: "|\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A\u06BAaiuAIU~",
          symbols: [
            "blank",
            "|",
            "\u0621",
            "\u0628",
            "\u062A",
            "\u062B",
            "\u062C",
            "\u062D",
            "\u062E",
            "\u062F",
            "\u0630",
            "\u0631",
            "\u0632",
            "\u0633",
            "\u0634",
            "\u0635",
            "\u0636",
            "\u0637",
            "\u0638",
            "\u0639",
            "\u063A",
            "\u0641",
            "\u0642",
            "\u0643",
            "\u0644",
            "\u0645",
            "\u0646",
            "\u0647",
            "\u0648",
            "\u064A",
            "\u06BA",
            "a",
            "i",
            "u",
            "aa",
            "ii",
            "uu",
            "foreign"
          ],
          blank: 0,
          wordBoundary: 1,
          sampleRate: 16e3,
          frameMs: 40,
          auxFrameMs: 20,
          fbank: {
            mels: 80,
            frameShiftMs: 10,
            frameLengthMs: 25,
            highFreq: -400,
            snipEdges: true,
            padValue: -23.0259
          },
          window: 45,
          shift: 32,
          chunkSize: 16,
          chunk: 16,
          leftContext: 256,
          heads: {
            log_probs: {
              name: "log_probs",
              shape: [
                1,
                8,
                38
              ],
              dtype: "float32",
              frameMs: 40,
              kind: "log_probs"
            },
            inter1_log_probs: {
              name: "inter1_log_probs",
              shape: [
                1,
                8,
                38
              ],
              dtype: "float32",
              frameMs: 40,
              kind: "log_probs"
            },
            timing_log_probs: {
              name: "timing_log_probs",
              shape: [
                1,
                16,
                38
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "log_probs"
            },
            gem: {
              name: "gem",
              shape: [
                1,
                16,
                2
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits"
            },
            boundary: {
              name: "boundary",
              shape: [
                1,
                16
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logit"
            },
            conf: {
              name: "conf",
              shape: [
                1,
                16
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logit"
            },
            speech_state: {
              name: "speech_state",
              shape: [
                1,
                16,
                3
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits",
              labels: [
                "silence",
                "speech",
                "non_speech"
              ]
            },
            tafkheem: {
              name: "tafkheem",
              shape: [
                1,
                16,
                3
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits"
            },
            ghunna: {
              name: "ghunna",
              shape: [
                1,
                16,
                3
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits"
            },
            qalqalah: {
              name: "qalqalah",
              shape: [
                1,
                16,
                3
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits"
            }
          },
          states: [
            {
              name: "cached_key_0",
              shape: [
                256,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_0",
              shape: [
                1,
                1,
                256,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_0",
              shape: [
                256,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_0",
              shape: [
                256,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_1",
              shape: [
                256,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_1",
              shape: [
                1,
                1,
                256,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_1",
              shape: [
                256,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_1",
              shape: [
                256,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_2",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_2",
              shape: [
                1,
                1,
                128,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_2",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_2",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_3",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_3",
              shape: [
                1,
                1,
                128,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_3",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_3",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_4",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_4",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_4",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_4",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_4",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_4",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_5",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_5",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_5",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_5",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_5",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_5",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_6",
              shape: [
                32,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_6",
              shape: [
                1,
                1,
                32,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_6",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_6",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_6",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_6",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_7",
              shape: [
                32,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_7",
              shape: [
                1,
                1,
                32,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_7",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_7",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_7",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_7",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_8",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_8",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_8",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_8",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_8",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_8",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_9",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_9",
              shape: [
                1,
                1,
                64,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_9",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_9",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_9",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_9",
              shape: [
                1,
                256,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_10",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_10",
              shape: [
                1,
                1,
                128,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_10",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_10",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_10",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_10",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_11",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_11",
              shape: [
                1,
                1,
                128,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_11",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_11",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_11",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_11",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "embed_states",
              shape: [
                1,
                128,
                3,
                19
              ],
              dtype: "float32"
            },
            {
              name: "processed_lens",
              shape: [
                1
              ],
              dtype: "int64"
            }
          ],
          file: "model.onnx",
          bytes: 24869045,
          sha256: "532f6195f75e4801ce4f99797de891debc5dc6bde27d9cfc4d9a8ab87409533a",
          trainStep: 4303,
          supported: [
            "wrong_word",
            "omitted_word",
            "added_word",
            "skipped_passage"
          ],
          trainingSources: [
            {
              id: "Salama1429/tarteel-ai-everyayah-Quran",
              license: "mit",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "azizbekphd/ikhlas_recitations",
              license: "mit",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "fawazahmed0/quran-audio",
              license: "cc0-1.0",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "field-dev-v2",
              license: "consented",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "help/v1",
              license: "consented",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "obadx/muaalem-annotated-v3",
              license: "mit",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "obadx/qdat",
              license: "mit",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "rabah2026/Quran-Ayah-Corpus",
              license: "apache-2.0",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "sobolev210/quran-recitation-errors",
              license: "mit",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "tarteel-ai/tlog",
              license: "cc-by-4.0",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "tarteel-ai/tlog:reclaimed-v3",
              license: "cc-by-4.0",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "zaibihassan/Quranic-Recitation-Data",
              license: "apache-2.0",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            }
          ],
          quantizedFrom: "89766f821f2e43e410e5edf9b8513fb5075783d04aa1c04ed6504a40a48911cd",
          excludedNodes: []
        },
        note: "Tilawa v3 lite, 16-frame chunks, left context 256, 10 heads, dynamic int8. Phase 5 holdout (p5-tilawa-v3-final)."
      },
      {
        tier: "full",
        id: "tilawa-v3-full-c16-l256-int8",
        version: "1",
        base: "models/tilawa-v3-full-c16-l256-int8/1/",
        bytes: 68114094,
        sha256: "411d8e8b2767953c456bb0fe1daa937b7de8631f8e88e8fbed647c3b09c4f6b0",
        supported: [
          "wrong_word",
          "omitted_word",
          "added_word",
          "skipped_passage"
        ],
        manifest: {
          schema: 2,
          id: "tilawa-v3-full-c16-l256-int8",
          profile: "full",
          format: "onnx-int8-full",
          arch: "zipformer2-streaming-v2-multihead",
          vocab: "tilawa-atomic-v3",
          inventory: "tilawa-atomic-v3",
          vocabSize: 38,
          tokens: "|\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A\u06BAaiuAIU~",
          symbols: [
            "blank",
            "|",
            "\u0621",
            "\u0628",
            "\u062A",
            "\u062B",
            "\u062C",
            "\u062D",
            "\u062E",
            "\u062F",
            "\u0630",
            "\u0631",
            "\u0632",
            "\u0633",
            "\u0634",
            "\u0635",
            "\u0636",
            "\u0637",
            "\u0638",
            "\u0639",
            "\u063A",
            "\u0641",
            "\u0642",
            "\u0643",
            "\u0644",
            "\u0645",
            "\u0646",
            "\u0647",
            "\u0648",
            "\u064A",
            "\u06BA",
            "a",
            "i",
            "u",
            "aa",
            "ii",
            "uu",
            "foreign"
          ],
          blank: 0,
          wordBoundary: 1,
          sampleRate: 16e3,
          frameMs: 40,
          auxFrameMs: 20,
          fbank: {
            mels: 80,
            frameShiftMs: 10,
            frameLengthMs: 25,
            highFreq: -400,
            snipEdges: true,
            padValue: -23.0259
          },
          window: 45,
          shift: 32,
          chunkSize: 16,
          chunk: 16,
          leftContext: 256,
          heads: {
            log_probs: {
              name: "log_probs",
              shape: [
                1,
                8,
                38
              ],
              dtype: "float32",
              frameMs: 40,
              kind: "log_probs"
            },
            inter1_log_probs: {
              name: "inter1_log_probs",
              shape: [
                1,
                8,
                38
              ],
              dtype: "float32",
              frameMs: 40,
              kind: "log_probs"
            },
            timing_log_probs: {
              name: "timing_log_probs",
              shape: [
                1,
                16,
                38
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "log_probs"
            },
            gem: {
              name: "gem",
              shape: [
                1,
                16,
                2
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits"
            },
            boundary: {
              name: "boundary",
              shape: [
                1,
                16
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logit"
            },
            conf: {
              name: "conf",
              shape: [
                1,
                16
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logit"
            },
            speech_state: {
              name: "speech_state",
              shape: [
                1,
                16,
                3
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits",
              labels: [
                "silence",
                "speech",
                "non_speech"
              ]
            },
            tafkheem: {
              name: "tafkheem",
              shape: [
                1,
                16,
                3
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits"
            },
            ghunna: {
              name: "ghunna",
              shape: [
                1,
                16,
                3
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits"
            },
            qalqalah: {
              name: "qalqalah",
              shape: [
                1,
                16,
                3
              ],
              dtype: "float32",
              frameMs: 20,
              kind: "logits"
            }
          },
          states: [
            {
              name: "cached_key_0",
              shape: [
                256,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_0",
              shape: [
                1,
                1,
                256,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_0",
              shape: [
                256,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_0",
              shape: [
                256,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_0",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_1",
              shape: [
                256,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_1",
              shape: [
                1,
                1,
                256,
                144
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_1",
              shape: [
                256,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_1",
              shape: [
                256,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_1",
              shape: [
                1,
                192,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_2",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_2",
              shape: [
                1,
                1,
                128,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_2",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_2",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_2",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_3",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_3",
              shape: [
                1,
                1,
                128,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_3",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_3",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_3",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_4",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_4",
              shape: [
                1,
                1,
                64,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_4",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_4",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_4",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_4",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_5",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_5",
              shape: [
                1,
                1,
                64,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_5",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_5",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_5",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_5",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_6",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_6",
              shape: [
                1,
                1,
                64,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_6",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_6",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_6",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_6",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_7",
              shape: [
                32,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_7",
              shape: [
                1,
                1,
                32,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_7",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_7",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_7",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_7",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_8",
              shape: [
                32,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_8",
              shape: [
                1,
                1,
                32,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_8",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_8",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_8",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_8",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_9",
              shape: [
                32,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_9",
              shape: [
                1,
                1,
                32,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_9",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_9",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_9",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_9",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_10",
              shape: [
                32,
                1,
                256
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_10",
              shape: [
                1,
                1,
                32,
                384
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_10",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_10",
              shape: [
                32,
                1,
                96
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_10",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_10",
              shape: [
                1,
                512,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_11",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_11",
              shape: [
                1,
                1,
                64,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_11",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_11",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_11",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_11",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_12",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_12",
              shape: [
                1,
                1,
                64,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_12",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_12",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_12",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_12",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_13",
              shape: [
                64,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_13",
              shape: [
                1,
                1,
                64,
                288
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_13",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_13",
              shape: [
                64,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_13",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_13",
              shape: [
                1,
                384,
                7
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_14",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_14",
              shape: [
                1,
                1,
                128,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_14",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_14",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_14",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_14",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_key_15",
              shape: [
                128,
                1,
                128
              ],
              dtype: "float32"
            },
            {
              name: "cached_nonlin_attn_15",
              shape: [
                1,
                1,
                128,
                192
              ],
              dtype: "float32"
            },
            {
              name: "cached_val1_15",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_val2_15",
              shape: [
                128,
                1,
                48
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv1_15",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "cached_conv2_15",
              shape: [
                1,
                256,
                15
              ],
              dtype: "float32"
            },
            {
              name: "embed_states",
              shape: [
                1,
                128,
                3,
                19
              ],
              dtype: "float32"
            },
            {
              name: "processed_lens",
              shape: [
                1
              ],
              dtype: "int64"
            }
          ],
          file: "model.onnx",
          bytes: 68114094,
          sha256: "411d8e8b2767953c456bb0fe1daa937b7de8631f8e88e8fbed647c3b09c4f6b0",
          trainStep: 4303,
          supported: [
            "wrong_word",
            "omitted_word",
            "added_word",
            "skipped_passage"
          ],
          trainingSources: [
            {
              id: "Salama1429/tarteel-ai-everyayah-Quran",
              license: "mit",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "azizbekphd/ikhlas_recitations",
              license: "mit",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "fawazahmed0/quran-audio",
              license: "cc0-1.0",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "field-dev-v2",
              license: "consented",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "help/v1",
              license: "consented",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "obadx/muaalem-annotated-v3",
              license: "mit",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "obadx/qdat",
              license: "mit",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "rabah2026/Quran-Ayah-Corpus",
              license: "apache-2.0",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "sobolev210/quran-recitation-errors",
              license: "mit",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "tarteel-ai/tlog",
              license: "cc-by-4.0",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "tarteel-ai/tlog:reclaimed-v3",
              license: "cc-by-4.0",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            },
            {
              id: "zaibihassan/Quranic-Recitation-Data",
              license: "apache-2.0",
              manifestSha256: "ac11af68c10428cf377991e43eeaca8c348fbb343f072e151fced267f5d72ab9"
            }
          ],
          quantizedFrom: "d8bd1bc46a0372ae32bbf92a030a0e391c676582088673deecebaf6107ec903c",
          excludedNodes: []
        },
        note: "Tilawa v3 full, 16-frame chunks, left context 256, 10 heads, dynamic int8. Phase 5 holdout (p5-tilawa-v3-final)."
      }
    ],
    verifier: {
      id: "tilawa-v5-word-microscope-int8",
      version: "1",
      base: "models/tilawa-v5-word-microscope-int8/1/",
      file: "model.onnx",
      bytes: 2293351,
      sha256: "419d9d508b8898e015043e64611961d63cbcee956f963f965b62f63827058013",
      inventory: "tilawa-atomic-v3",
      tokens: "|\u0621\u0628\u062A\u062B\u062C\u062D\u062E\u062F\u0630\u0631\u0632\u0633\u0634\u0635\u0636\u0637\u0638\u0639\u063A\u0641\u0642\u0643\u0644\u0645\u0646\u0647\u0648\u064A\u06BAaiuAIU~",
      streamShift10ms: 8
    }
  };

  // src/registry.ts
  var MODEL_REGISTRY2 = models_v3_default;
  var MODEL_REGISTRY_V2 = models_v2_default;
  var V2_REFERENCES = Object.freeze({
    "tilawa-atomic-v3": Object.freeze({
      version: "ref-v3",
      path: "reference/ref-v3.json",
      bytes: 8517218,
      sha256: "e99a307aec4fd5d5d5bf8f3ad0d9dcb7f6f92c92f3e98c56a0ece874482d1c37"
    })
  });
  var MODEL_SETS = Object.freeze({
    v3: { registry: MODEL_REGISTRY2, assetBase: "https://tilawa.dev/v3/" },
    v2: { registry: MODEL_REGISTRY_V2, assetBase: "https://tilawa.dev/v2/", references: V2_REFERENCES },
    v1: { registry: MODEL_REGISTRY, assetBase: "https://tilawa.dev/v1/" }
  });

  // src/defaults.ts
  var REFERENCES = Object.freeze({
    "tilawa-atomic-v3": Object.freeze({
      version: "ref-v3",
      path: "reference/ref-v3.json",
      bytes: 8517268,
      sha256: "9e9cdfa8e6cf394306b0980d9a0db33040aa187fbb1ad2c797271eaf555ed077"
    }),
    "muaalem-v3_2-phonemes": Object.freeze({
      version: "ref-v2",
      path: "reference/ref-v2.json",
      bytes: 4749281,
      sha256: "f236384ea91e81ad554ba2777bc4073c3ff41e34120343a8a474571c577b7727"
    })
  });
  var REFERENCE = REFERENCES["tilawa-atomic-v3"];
  var DEFAULTS = Object.freeze({
    /** Models at `models/<id>/<version>/model.onnx`, the reference at `reference/ref-v3.json`, ORT wasm at `runtime/ort/<ortVersion>/`. */
    assetBase: "https://tilawa.dev/v3/",
    /** `"v2"` loads the 2.0 models from `https://tilawa.dev/v2/`; `"v1"` loads the 1.0 models from `https://tilawa.dev/v1/`. */
    models: "v3",
    tier: "auto",
    /** Cache API cache (web) holding model and reference bytes. */
    cacheName: "tilawa-models",
    /** `listen()` gates audio with the VAD only when asked. */
    vad: false,
    policy: Object.freeze({
      countSelfCorrections: false,
      confirm: Object.freeze({ after: "delay", ms: 2500 }),
      minConfidence: 0.6
    })
  });

  // src/runtime/audio.ts
  var Resampler = class _Resampler {
    constructor(from, to) {
      this.from = from;
      this.to = to;
      this.ratio = from / to;
      this.cutoff = Math.min(1, to / from) * 0.95;
    }
    from;
    to;
    ratio;
    cutoff;
    history = new Float32Array(0);
    /** Input position of the next output sample, relative to `history[0]`. */
    pos = 0;
    static TAPS = 16;
    push(input) {
      if (this.from === this.to) return input;
      const buf = new Float32Array(this.history.length + input.length);
      buf.set(this.history);
      buf.set(input, this.history.length);
      const taps = Math.ceil(_Resampler.TAPS / this.cutoff);
      const out = [];
      for (; this.pos + taps < buf.length; this.pos += this.ratio) {
        const c = Math.floor(this.pos);
        let s = 0;
        let norm2 = 0;
        for (let k = c - taps + 1; k <= c + taps; k++) {
          const x = (k - this.pos) * this.cutoff;
          const w = 0.5 + 0.5 * Math.cos(Math.PI * (k - this.pos) / (taps + 1));
          const h = (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x)) * w;
          norm2 += h;
          if (k >= 0) s += buf[k] * h;
        }
        out.push(s / norm2);
      }
      const keep = Math.max(0, Math.floor(this.pos) - taps);
      this.history = buf.slice(keep);
      this.pos -= keep;
      return Float32Array.from(out);
    }
    /** The samples still held back for the filter's right side. */
    flush() {
      const taps = Math.ceil(_Resampler.TAPS / this.cutoff);
      return this.from === this.to ? new Float32Array(0) : this.push(new Float32Array(taps + 1));
    }
  };

  // src/runtime/seam-insertion.ts
  function insertionCells(chunks) {
    if (!chunks.length || chunks.some((c) => !c.posteriors)) return [];
    const phones = chunks.flatMap((c) => c.phonemes), k = chunks[0].posteriors.k;
    const ids = chunks.flatMap((c) => Array.from(c.posteriors.ids)), probs = chunks.flatMap((c) => Array.from(c.posteriors.probs));
    const first = chunks[0].posteriors.startFrame, end = first + ids.length / k;
    const out = [];
    let p = 0;
    for (let a = first; a < end; ) {
      let b = a + 1;
      const phonemes = [];
      while (p < phones.length && phones[p].start < b) {
        phonemes.push(phones[p]);
        b = Math.max(b, phones[p++].end + 1);
      }
      b = Math.min(b, end);
      out.push({
        inventory: chunks[0].inventory,
        frameMs: chunks[0].frameMs,
        phonemes,
        decodedTo: b,
        posteriors: { startFrame: a, nFrames: b - a, k, ids: ids.slice((a - first) * k, (b - first) * k), probs: probs.slice((a - first) * k, (b - first) * k) }
      });
      a = b;
    }
    return out;
  }
  function carryInsertionEvidence(chunks, metadata) {
    if (!metadata.length) return chunks;
    const at = chunks.findIndex((c) => c.phonemes.length);
    return chunks.map((c, i) => i !== at ? c : { ...c, phonemes: c.phonemes.map((p, j) => j ? p : { ...p, seamInsertions: metadata }) });
  }
  async function addInsertionEvidence(model, audio, chunks, index, phrases) {
    if (!model.insertionTeacher || !audio.length) return chunks;
    if (model.manifest.sampleRate !== 16e3) throw new Error("Insertion teacher requires 16 kHz audio");
    const cells = insertionCells(chunks);
    if (!cells.length) return chunks;
    const candidates = [];
    const seen = /* @__PURE__ */ new Set();
    const tracker = createTracker(index, { mode: "free", phrases });
    const checker = createChecker(index, { phrases, seamInsertion(c) {
      const key = JSON.stringify(c);
      if (!seen.has(key)) {
        seen.add(key);
        candidates.push(c);
      }
      return true;
    } });
    for (const e of cells) checker.push(e, tracker.push(trackerInput(e)));
    checker.end(tracker.end());
    const lex = lexicalWords(index);
    const frameMs = cells[0].frameMs, ids = new Map([...index.tokens].map((p, i) => [p, i + 1]));
    const forms = (wi) => [...new Set([
      index.phonemes.slice(index.words[wi].start, index.words[wi].end),
      index.isolatedWordForms?.[wi] ?? ""
    ].filter(Boolean).map(collapse))];
    const cache6 = /* @__PURE__ */ new Map();
    const metadata = [];
    for (const c of candidates) {
      const prev = previousWord(index, c.word), prev2 = previousWord(index, prev), next = followingWord(index, c.word);
      if (prev < 0 || next >= index.words.length) continue;
      const before = prev2 >= 0 && index.words[prev2].ayah === index.words[prev].ayah && index.words[prev2].surah === index.words[prev].surah ? [prev2, prev] : [prev];
      if (before.length === 2 && c.prefixFrame === void 0) continue;
      const from = c.prefixFrame ?? c.seamFromFrame;
      const start = Math.max(0, from - Math.round(4e3 / frameMs));
      const end = c.seamToFrame + Math.round(300 / frameMs), key = `${start}:${end}`;
      let crop = cache6.get(key);
      if (!crop) {
        const offset = Math.round(start * frameMs * 16), limit = Math.min(audio.length, Math.round(end * frameMs * 16));
        if (limit <= offset) continue;
        const e = await model.insertionTeacher.decode(audio.subarray(offset, limit), index.tokens.size + 1);
        if (e.inventory !== index.inventoryId || e.frameMs !== frameMs || !e.posteriors) throw new Error("Insertion teacher clock or inventory differs from primary evidence");
        const frames = new PosteriorFrames(index.tokens.size);
        frames.append({ ...e.posteriors, startFrame: e.posteriors.startFrame + start });
        crop = { frames, shift: start };
        cache6.set(key, crop);
      }
      const map = (ws) => ws.map((w) => forms(w).map((f) => [...f].map((p) => ids.get(p))));
      const spelling = lex.surplusWord(c.word, c.said);
      if (!spelling) continue;
      const candidateForms = /* @__PURE__ */ new Set([spelling]);
      const norm2 = (s) => collapseHeld([...s].filter((p) => !"\u0687\u06DC\u0619".includes(p))).join("");
      for (const list of index.wordForms ?? []) for (const f of list)
        if (norm2(f) === spelling) candidateForms.add(collapse(f));
      const candidate = [...candidateForms].map((f) => [...f].map((p) => ids.get(p)));
      const marginal = seamInsertionMarginal(
        crop.frames,
        map(before),
        candidate,
        map([c.word, next]),
        from,
        Math.min(end, crop.frames.endFrame),
        PHRASE_SWITCH
      );
      if (marginal !== null) metadata.push({
        word: { surah: index.words[c.word].surah, ayah: index.words[c.word].ayah, word: index.words[c.word].word },
        observed: c.said,
        fromFrame: c.fromFrame,
        toFrame: c.toFrame,
        marginal
      });
    }
    return carryInsertionEvidence(chunks, metadata);
  }
  function collapse(s) {
    return collapseHeld([...s]).join("");
  }
  function previousWord(index, at) {
    do {
      at--;
    } while (at >= 0 && index.words[at].end === index.words[at].start);
    return at;
  }
  function followingWord(index, at) {
    do {
      at++;
    } while (at < index.words.length && index.words[at].end === index.words[at].start);
    return at;
  }

  // src/runtime/fbank.ts
  var SAMPLE_RATE = 16e3;
  var WIN = 400;
  var HOP = 160;
  var NFFT = 512;
  var MELS = 80;
  var EPS = 11920928955078125e-23;
  var mel = (hz) => 1127 * Math.log(1 + hz / 700);
  var povey = Float64Array.from({ length: WIN }, (_, i) => Math.pow(0.5 - 0.5 * Math.cos(2 * Math.PI * i / (WIN - 1)), 0.85));
  var makeMelBank = (highFrequency) => {
    const lo = mel(20);
    const hi = mel(highFrequency);
    const step = (hi - lo) / (MELS + 1);
    return Array.from({ length: MELS }, (_, m) => {
      const [l, c, r] = [lo + m * step, lo + (m + 1) * step, lo + (m + 2) * step];
      const bins = [];
      const weights = [];
      for (let k = 0; k < NFFT / 2; k++) {
        const f = mel(k * SAMPLE_RATE / NFFT);
        const v = Math.min((f - l) / (c - l), (r - f) / (r - c));
        if (v > 0) {
          bins.push(k);
          weights.push(v);
        }
      }
      return { start: bins[0] ?? 0, weights: Float64Array.from(weights) };
    });
  };
  var melBank = makeMelBank(SAMPLE_RATE / 2 - 400);
  var cos = Float64Array.from({ length: NFFT / 2 }, (_, k) => Math.cos(-2 * Math.PI * k / NFFT));
  var sin = Float64Array.from({ length: NFFT / 2 }, (_, k) => Math.sin(-2 * Math.PI * k / NFFT));
  var reversed = Uint16Array.from({ length: NFFT }, (_, i) => {
    let r = 0;
    for (let b = 1, x = i; b < NFFT; b <<= 1, x >>= 1) r = r << 1 | x & 1;
    return r;
  });
  function fft(re, im) {
    for (let i = 0; i < NFFT; i++) {
      const j = reversed[i];
      if (i < j) {
        const r = re[i];
        re[i] = re[j];
        re[j] = r;
      }
    }
    for (let a = 0; a < NFFT; a += 2) {
      const xr = re[a + 1];
      re[a + 1] = re[a] - xr;
      re[a] += xr;
    }
    {
      const wr = cos[NFFT / 4];
      const wi = sin[NFFT / 4];
      for (let a = 0; a < NFFT; a += 4) {
        const b = a + 2;
        const xr = re[b];
        re[b] = re[a] - xr;
        re[a] += xr;
        const c = a + 1, e = a + 3;
        const yr = re[e] * wr;
        const yi = re[e] * wi;
        re[e] = re[c] - yr;
        im[e] = -yi;
        re[c] += yr;
        im[c] = yi;
      }
    }
    for (let len = 8; len < NFFT; len <<= 1) {
      const half2 = len >> 1;
      const stride = NFFT / len;
      for (let a = 0; a < NFFT; a += len) {
        const b = a + half2;
        const xr = re[b];
        const xi = im[b];
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
      for (let k = 1; k < half2; k++) {
        const wr = cos[k * stride];
        const wi = sin[k * stride];
        for (let a = k; a < NFFT; a += len) {
          const b = a + half2;
          const xr = re[b] * wr - im[b] * wi;
          const xi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - xr;
          im[b] = im[a] - xi;
          re[a] += xr;
          im[a] += xi;
        }
      }
    }
    const half = NFFT >> 1;
    re[0] += re[half];
    im[0] += im[half];
    for (let a = 1; a < half; a++) {
      const b = a + half;
      const wr = cos[a];
      const wi = sin[a];
      re[a] += re[b] * wr - im[b] * wi;
      im[a] += re[b] * wi + im[b] * wr;
    }
  }
  var Fbank = class {
    bank;
    /** The bank's weights end to end, and each filter's first and last-plus-one bin: one array read a weight. */
    flat;
    constructor(options = {}) {
      this.bank = options.highFrequency === void 0 ? melBank : makeMelBank(options.highFrequency);
      const starts = Int32Array.from(this.bank, (b) => b.start);
      const ends = Int32Array.from(this.bank, (b) => b.start + b.weights.length);
      const weights = new Float64Array(this.bank.reduce((n, b) => n + b.weights.length, 0));
      let at = 0;
      for (const b of this.bank) {
        weights.set(b.weights, at);
        at += b.weights.length;
      }
      this.flat = { starts, ends, weights };
    }
    pending = new Float32Array(0);
    re = new Float64Array(NFFT);
    im = new Float64Array(NFFT);
    /** Accepts 16 kHz float samples in [-1, 1]; returns every newly complete frame. */
    push(samples) {
      const buf = new Float32Array(this.pending.length + samples.length);
      buf.set(this.pending);
      buf.set(samples, this.pending.length);
      const { re, im } = this;
      const out = [];
      let off = 0;
      for (; off + WIN <= buf.length; off += HOP) {
        re.fill(0, WIN);
        im.fill(0);
        let mean = 0;
        for (let i = 0; i < WIN; i++) mean += buf[off + i];
        mean /= WIN;
        let prev = buf[off] - mean;
        for (let i = 0; i < WIN; i++) {
          const x = buf[off + i] - mean;
          re[i] = (x - 0.97 * prev) * povey[i];
          prev = x;
        }
        fft(re, im);
        const frame = new Float32Array(MELS);
        const { starts, ends, weights } = this.flat;
        for (let m = 0, w = 0; m < MELS; m++) {
          let e = 0;
          for (let k = starts[m], end = ends[m]; k < end; k++, w++) e += weights[w] * (re[k] * re[k] + im[k] * im[k]);
          frame[m] = Math.log(Math.max(e, EPS));
        }
        out.push(frame);
      }
      this.pending = buf.slice(off);
      return out;
    }
  };

  // src/runtime/snr.ts
  var DB = 10 / Math.LN10;
  var SnrEstimator = class {
    constructor(riseDb = 0.02, maxDb = 60) {
      this.riseDb = riseDb;
      this.maxDb = maxDb;
    }
    riseDb;
    maxDb;
    floor = Infinity;
    /** One fbank frame (natural-log mel energies); returns its SNR in dB. */
    push(logMel) {
      let m = -Infinity;
      for (let i = 0; i < logMel.length; i++) m = Math.max(m, logMel[i]);
      let s = 0;
      for (let i = 0; i < logMel.length; i++) s += Math.exp(logMel[i] - m);
      const db = DB * (m + Math.log(s / logMel.length));
      this.floor = Math.min(db, this.floor + this.riseDb);
      return Math.min(this.maxDb, Math.max(0, db - this.floor));
    }
  };

  // src/runtime/listener.ts
  var V2_HEADS = ["inter1_log_probs", "timing_log_probs", "gem", "boundary", "conf", "speech_state", "tafkheem", "ghunna", "qalqalah"];
  var isMultiHead = (outputs) => V2_HEADS.some((h) => h in outputs);
  var sigmoid2 = (x) => 1 / (1 + Math.exp(-x));
  var round4 = (x) => Math.round(x * 1e4) / 1e4;
  function createListener(model, options = {}) {
    const m = model.manifest;
    const k = options.topK ?? 5;
    const fbank = new Fbank();
    const vocab = m.tokens.length + 1;
    let resampler = null;
    let states = Object.fromEntries(
      m.states.map((s) => {
        const n = s.shape.reduce((a, b) => a * b, 1);
        return [s.name, { type: s.dtype, data: s.dtype === "int64" ? new BigInt64Array(n) : new Float32Array(n), dims: s.shape }];
      })
    );
    let feats = [];
    let consumed = 0;
    let fbankFrames = 0;
    const keepFbank = !!options.keepFbank;
    const maxHistory = options.fbankHistoryFrames ?? 2e3;
    let fbankRing = [];
    let fbankRingStart = 0;
    const pushFbankHistory = (frames) => {
      if (!keepFbank || !frames.length) return;
      for (const f of frames) fbankRing.push(f);
      const excess = fbankRing.length - maxHistory;
      if (excess > 256) {
        fbankRing = fbankRing.slice(excess);
        fbankRingStart += excess;
      }
    };
    let outFrames = 0;
    let emitted = 0;
    let prev = 0;
    let open = null;
    let carried = false;
    let done = [];
    let ids = [];
    let probs = [];
    const wantHeads = options.heads ?? !!options.posteriors;
    let multi = false;
    const heads = new HeadsBuffer();
    const snr = new SnrEstimator();
    let snrFrames = [];
    let snrFrom = 0;
    function collectHeads(out, n, at) {
      const h = { startFrame: at, nFrames: n, vocab };
      const rows = (name, w, frames, map) => {
        const t = out[name];
        if (!t) return void 0;
        const d = t.data.subarray(0, frames * w);
        return map ? map(d) : Array.from(d);
      };
      h.inter1 = rows("inter1_log_probs", vocab, n);
      h.snr = Array.from({ length: n }, (_, t) => {
        const a = 4 * (at + t) - snrFrom;
        const xs = snrFrames.slice(Math.max(0, a), Math.max(0, a + 4));
        return xs.length ? xs.reduce((x, y) => x + y, 0) / xs.length : 0;
      });
      const drop = 4 * (at + n) - snrFrom;
      if (drop > 0) snrFrames = snrFrames.slice(drop), snrFrom += drop;
      const nAux = 2 * n;
      const softmax3 = (d) => {
        const o = [];
        for (let i = 0; i + 3 <= d.length; i += 3) {
          const m2 = Math.max(d[i], d[i + 1], d[i + 2]);
          const e = [Math.exp(d[i] - m2), Math.exp(d[i + 1] - m2), Math.exp(d[i + 2] - m2)];
          const z = e[0] + e[1] + e[2];
          o.push(e[0] / z, e[1] / z, e[2] / z);
        }
        return o;
      };
      const aux = { startFrame: 2 * at, nFrames: nAux };
      aux.timing = rows("timing_log_probs", vocab, nAux);
      aux.gem = rows("gem", 2, nAux, (d) => {
        const o = [];
        for (let i = 0; i + 2 <= d.length; i += 2) o.push(sigmoid2(d[i + 1] - d[i]));
        return o;
      });
      aux.boundary = rows("boundary", 1, nAux, (d) => Array.from(d, sigmoid2));
      aux.conf = rows("conf", 1, nAux, (d) => Array.from(d, sigmoid2));
      aux.speechState = rows("speech_state", 3, nAux, softmax3);
      aux.tafkheem = rows("tafkheem", 3, nAux, softmax3);
      aux.ghunna = rows("ghunna", 3, nAux, softmax3);
      aux.qalqalah = rows("qalqalah", 3, nAux, softmax3);
      for (const k2 of Object.keys(aux)) if (aux[k2] === void 0) delete aux[k2];
      if (Object.keys(aux).length > 2) h.aux = aux;
      if (!h.inter1) delete h.inter1;
      heads.add(h);
    }
    async function step(window, keep) {
      const x = new Float32Array(m.window * m.fbank.mels);
      window.forEach((f, i) => x.set(f, i * m.fbank.mels));
      const out = await model.backend.run({ x: { type: "float32", data: x, dims: [1, m.window, m.fbank.mels] }, ...states });
      states = Object.fromEntries(m.states.map((s) => [s.name, out[`new_${s.name}`]]));
      const lp = out.log_probs.data;
      const n = Math.min(keep, lp.length / vocab);
      multi ||= isMultiHead(out);
      if (multi && wantHeads) collectHeads(out, n, outFrames);
      else snrFrames = [];
      for (let t = 0; t < n; t++) {
        const row = lp.subarray(t * vocab, (t + 1) * vocab);
        const top = topK(row, k);
        if (options.posteriors) for (const [id2, p2] of top) ids.push(id2), probs.push(round4(p2));
        const [id, p] = top[0];
        const frame = outFrames + t;
        if (id !== 0 && id === prev && open) {
          open.end = frame;
          open.conf = Math.max(open.conf, round4(p));
        } else if (!(id !== 0 && id === prev && carried)) {
          if (open) done.push(open);
          open = id !== 0 ? { p: m.tokens[id - 1], start: frame, end: frame, conf: round4(p) } : null;
          carried = false;
        }
        if (id !== prev) carried = false;
        prev = id;
      }
      outFrames += n;
      if (open) {
        done.push(open);
        open = null;
        carried = true;
      }
    }
    function flush(final) {
      if (final && open) {
        done.push(open);
        open = null;
      }
      const until = open ? open.start : outFrames;
      if (until <= emitted && !done.length) return null;
      const e = { inventory: m.inventory, frameMs: m.frameMs, phonemes: done };
      if (options.posteriors) {
        const n = until - emitted;
        e.posteriors = { k, startFrame: emitted, nFrames: n, ids: ids.slice(0, n * k), probs: probs.slice(0, n * k) };
        ids = ids.slice(n * k);
        probs = probs.slice(n * k);
      }
      if (multi && wantHeads) {
        const h = heads.take(until - emitted);
        if (h) e.heads = h;
      }
      done = [];
      emitted = until;
      return e;
    }
    const outputsFor = (frames) => Math.floor((Math.floor((frames - 7) / 2) + 1) / 2);
    async function drain() {
      while (feats.length - consumed >= m.window) {
        await step(feats.slice(consumed, consumed + m.window), Infinity);
        consumed += m.shift;
      }
      if (consumed > 4 * m.window) {
        feats = feats.slice(consumed);
        consumed = 0;
      }
    }
    return {
      get frames() {
        return fbankFrames;
      },
      get decoded() {
        return emitted;
      },
      fbankSlice(startFrame10ms, endFrame10ms) {
        if (!keepFbank) return null;
        const a = Math.floor(startFrame10ms);
        const b = Math.floor(endFrame10ms);
        if (b <= a || a < fbankRingStart || b > fbankRingStart + fbankRing.length) return null;
        const mels = m.fbank.mels;
        const out = new Float32Array((b - a) * mels);
        const base = a - fbankRingStart;
        for (let i = 0; i < b - a; i++) out.set(fbankRing[base + i], i * mels);
        return out;
      },
      async push(samples, sampleRate) {
        if (sampleRate !== m.sampleRate) {
          if (!resampler || resampler.from !== sampleRate) resampler = new Resampler(sampleRate, m.sampleRate);
          samples = resampler.push(samples);
        }
        const f = fbank.push(samples);
        fbankFrames += f.length;
        feats.push(...f);
        pushFbankHistory(f);
        if (wantHeads && (multi || outFrames === 0)) for (const x of f) snrFrames.push(snr.push(x));
        await drain();
        return flush(false);
      },
      async end() {
        if (resampler) {
          const f = fbank.push(resampler.flush());
          fbankFrames += f.length;
          feats.push(...f);
          pushFbankHistory(f);
          if (wantHeads && (multi || outFrames === 0)) for (const x of f) snrFrames.push(snr.push(x));
        }
        const total = outputsFor(fbankFrames);
        const pad = new Float32Array(m.fbank.mels).fill(m.fbank.padValue);
        while (outFrames < total) {
          while (feats.length - consumed < m.window) feats.push(pad);
          await step(feats.slice(consumed, consumed + m.window), total - outFrames);
          consumed += m.shift;
        }
        return flush(true);
      }
    };
  }
  function topK(row, k) {
    const best = [];
    for (let i = 0; i < row.length; i++) {
      const v = row[i];
      if (best.length < k || v > best[best.length - 1][1]) {
        let j = best.length < k ? best.length : k - 1;
        if (best.length < k) best.push([i, v]);
        while (j > 0 && best[j - 1][1] < v) {
          best[j] = best[j - 1];
          j--;
        }
        best[j] = [i, v];
      }
    }
    return best.map(([i, v]) => [i, Math.exp(v)]);
  }

  // src/runtime/gap-decode.ts
  function flatten(chunks) {
    if (!chunks.length || chunks.some((c) => !c.posteriors)) return null;
    const frameMs = chunks[0].frameMs;
    const k = chunks[0].posteriors.k;
    if (chunks.some((c) => c.frameMs !== frameMs || c.posteriors.k !== k)) return null;
    const phonemes = chunks.flatMap((c) => c.phonemes);
    const ids = [];
    const probs = [];
    let nFrames = 0;
    for (const c of chunks) {
      const p = c.posteriors;
      const rows = Math.min(p.nFrames, Math.floor(p.ids.length / k));
      for (let i = 0; i < rows * k; i++) {
        ids.push(Number(p.ids[i]));
        probs.push(Number(p.probs[i]));
      }
      nFrames += rows;
    }
    return { inventory: chunks[0].inventory, frameMs, phonemes, k, ids, probs, nFrames };
  }
  async function decodeIsolated(model, samples, sampleRate, k) {
    const listener = createListener(model, { posteriors: true, topK: k });
    const out = [];
    const step = Math.max(1, Math.round(sampleRate * 0.02));
    for (let i = 0; i < samples.length; i += step) {
      const e = await listener.push(samples.subarray(i, Math.min(samples.length, i + step)), sampleRate);
      if (e) out.push(e);
    }
    const tail = await listener.end();
    if (tail) out.push(tail);
    const posts = out.flatMap((c) => c.posteriors ? [c.posteriors] : []);
    return {
      phonemes: out.flatMap((c) => c.phonemes),
      k: posts[0]?.k ?? k,
      ids: posts.flatMap((p) => Array.from(p.ids)),
      probs: posts.flatMap((p) => Array.from(p.probs))
    };
  }
  function gapsFor(index, locks, obs, frameMs) {
    const runs = [];
    let cur = [];
    for (const lock of locks) {
      if (cur.length && lock.wi <= cur.at(-1).wi) {
        runs.push(cur);
        cur = [];
      }
      cur.push(lock);
    }
    if (cur.length) runs.push(cur);
    const minFrames = minGapFrames(frameMs);
    const seen = /* @__PURE__ */ new Set();
    const gaps = [];
    const wordText = (wi) => {
      const w = index.words[wi];
      return w ? index.phonemes.slice(w.start, w.end) : "";
    };
    for (const run of runs) {
      for (let i = 0; i < run.length; i += 39) {
        const window = run.slice(i, i + 40);
        if (window.length < 2) continue;
        const first = index.words[window[0].wi];
        const last = index.words[window.at(-1).wi];
        if (!first || !last || last.end <= first.start) continue;
        const t0 = window[0].timeMs - 3e3;
        const t1 = window.at(-1).timeMs + 1e3;
        const slice = obs.filter((p) => p.end * frameMs >= t0 && p.start * frameMs <= t1);
        for (const gap of interWordGaps({
          phonemes: index.phonemes,
          from: first.start,
          to: last.end,
          wordAt: (offset) => index.wordAt(offset),
          wordText,
          obs: slice,
          minFrames
        })) {
          const key = `${gap.fromFrame}:${gap.toFrame}`;
          if (seen.has(key)) continue;
          seen.add(key);
          gaps.push(gap);
        }
      }
    }
    return gaps;
  }
  async function spliceContextFreeGaps(model, audio, sampleRate, chunks, locks, index) {
    const flat = flatten(chunks);
    if (!flat || !locks.length || !audio.length) return chunks;
    const gaps = gapsFor(index, locks, flat.phonemes, flat.frameMs);
    if (!gaps.length) return chunks;
    const frameS = flat.frameMs / 1e3;
    let phonemes = flat.phonemes;
    const ids = flat.ids.slice();
    const probs = flat.probs.slice();
    let changed = false;
    for (const gap of gaps) {
      const t0 = Math.max(0, gap.fromFrame * frameS - GAP_PAD_S);
      const t1 = Math.min(audio.length / sampleRate, gap.toFrame * frameS + GAP_PAD_S);
      const i0 = Math.floor(t0 * sampleRate);
      const i1 = Math.min(audio.length, Math.ceil(t1 * sampleRate));
      if (t1 - t0 > 8) continue;
      if (i1 - i0 < sampleRate * 0.2) continue;
      const crop = await decodeIsolated(model, audio.subarray(i0, i1), sampleRate, flat.k);
      if (crop.k !== flat.k) continue;
      const shift = Math.round(t0 / frameS);
      const shifted = crop.phonemes.map((p) => ({ ...p, start: p.start + shift, end: p.end + shift }));
      const kept = recoverGapPhonemes(shifted, gap.fromFrame, gap.toFrame, gap.left, gap.right);
      if (!gapCarriesAddition(kept)) continue;
      phonemes = placeGap(phonemes, gap, kept);
      for (let f = gap.fromFrame; f < gap.toFrame && f < flat.nFrames; f++) {
        const src = f - shift;
        if (src < 0 || (src + 1) * crop.k > crop.ids.length) continue;
        for (let c = 0; c < flat.k; c++) {
          ids[f * flat.k + c] = crop.ids[src * crop.k + c];
          probs[f * flat.k + c] = crop.probs[src * crop.k + c];
        }
      }
      changed = true;
    }
    if (!changed) return chunks;
    return [{
      inventory: flat.inventory,
      frameMs: flat.frameMs,
      phonemes,
      posteriors: { k: flat.k, startFrame: 0, nFrames: flat.nFrames, ids, probs }
    }];
  }

  // src/runtime/session.ts
  function createEngine(options) {
    const { reference: index, phrases, model } = options;
    if (model.manifest.inventory !== index.inventoryId)
      throw new Error(`Model inventory ${model.manifest.inventory} does not match reference ${index.inventoryId}`);
    const caps = {
      type: "capabilities",
      v: EVENT_SCHEMA_VERSION,
      modelVersion: model.manifest.id,
      referenceVersion: index.version,
      ...capabilities(model.supported)
    };
    function declare(p) {
      const legacy = "surah" in p;
      const { from, to } = legacy ? {
        from: { surah: p.surah, ayah: p.fromAyah },
        to: { surah: p.surah, ayah: p.toAyah }
      } : p;
      if (!from || !to) throw new RangeError("A memorization range needs both ayah endpoints");
      const words = (ayah) => index.words.filter((w) => w.surah === ayah.surah && w.ayah === ayah.ayah && w.end > w.start);
      const first = words(from)[0];
      const last = words(to).at(-1);
      if (!first || !last || to.surah < from.surah || to.surah === from.surah && to.ayah < from.ayah) {
        const label = legacy ? `${p.surah}:${p.fromAyah}-${p.toAyah}` : `${from.surah}:${from.ayah}-${to.surah}:${to.ayah}`;
        throw new RangeError(`No passage ${label}`);
      }
      const ref = (w) => ({ surah: w.surah, ayah: w.ayah, word: w.word });
      return { from: ref(first), to: ref(last) };
    }
    function start(mode, passage, policy = {}) {
      const trackerOptions = { mode, phrases, acquireMs: TRACKER_ACQUIRE_MS, refinements: policy.refinements, ...passage && { passage } };
      const tracker = createTracker(index, trackerOptions);
      const recordLegacyGaps = options.recordEvidence && !index.boundary;
      const useWordVerifier = !!(policy.pronunciation && model.wordVerifier && model.wordVerifier.spec.inventory === index.inventoryId);
      const pronCfg = typeof policy.pronunciation === "object" ? policy.pronunciation : {};
      const checkerOptions = {
        phrases,
        policy: {
          countResolved: policy.countSelfCorrections ?? false,
          confirm: policy.confirm,
          minConfidence: policy.minConfidence,
          refinements: policy.refinements,
          confirmOmission: policy.confirmOmission
        },
        ...passage && { passage },
        ...policy.pronunciation ? {
          mode: "pronunciation",
          ...typeof policy.pronunciation === "object" && { pronunciation: policy.pronunciation },
          ...useWordVerifier && { externalPronunciationVerifier: true }
        } : {}
      };
      const checker = createChecker(index, checkerOptions);
      const listener = createListener(model, { posteriors: true, ...useWordVerifier && { keepFbank: true }, ...options.listener });
      const wordIndex = recordLegacyGaps ? new Map(index.words.map((w, i) => [`${w.surah}:${w.ayah}:${w.word}`, i])) : null;
      const locks = [];
      const noteLocks = (events) => {
        if (!wordIndex) return;
        for (const ev of events) {
          if (ev.type !== "position" || ev.state !== "locked" || !ev.expected) continue;
          const wi = wordIndex.get(`${ev.expected.surah}:${ev.expected.ayah}:${ev.expected.word}`);
          if (wi !== void 0 && locks.at(-1)?.wi !== wi) locks.push({ wi, timeMs: ev.timeMs });
        }
      };
      const rate = model.manifest.sampleRate;
      const pcmParts = [];
      let pcmResampler = null;
      const keepAudio = (samples, sampleRate) => {
        if (!recordLegacyGaps && !model.insertionTeacher) return;
        let pcm = samples;
        if (sampleRate !== rate) {
          if (!pcmResampler || pcmResampler.from !== sampleRate) pcmResampler = new Resampler(sampleRate, rate);
          pcm = pcmResampler.push(samples);
        }
        if (pcm.length) pcmParts.push(Float32Array.from(pcm));
      };
      const subscribers = /* @__PURE__ */ new Set();
      let queue = Promise.resolve();
      const emit = (events) => {
        for (const e of events) for (const s of subscribers) s(e);
        return events;
      };
      const recorded = [];
      const auxiliaryMistakes = [];
      const cells = evidenceGrid(policy.evidenceMs ?? model.manifest.frameMs);
      const feed = (ready) => ready.flatMap(step);
      const step = (e) => {
        if (options.recordEvidence || model.insertionTeacher) recorded.push(e);
        const out = tracker.push(trackerInput(e));
        if (recordLegacyGaps) noteLocks(out);
        return emit([...out, ...checker.push(e, out)]);
      };
      const finish2 = () => {
        const out = tracker.end();
        if (recordLegacyGaps) noteLocks(out);
        return emit([...out, ...checker.end(out)]);
      };
      const verifyQueuedWords = async () => {
        if (!useWordVerifier || !model.wordVerifier) return [];
        const words = checker.drainPronunciationWords();
        if (!words.length) return [];
        const emittedVerified = [];
        for (const site of words) {
          const judgments = await model.wordVerifier.verifyWord(
            site,
            listener.fbankSlice,
            listener.frames,
            index,
            pronCfg
          );
          if (judgments.length) {
            emittedVerified.push(...emit(checker.applyPronunciationJudgments(judgments)));
          }
        }
        return emittedVerified;
      };
      const serial = (f) => {
        const run = queue.then(f);
        queue = run.then(() => void 0, () => void 0);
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
        pushAudio: (samples, sampleRate) => serial(async () => {
          keepAudio(samples, sampleRate);
          const e = await listener.push(samples, sampleRate);
          if (e) cells.add(e);
          const out = feed(cells.ready(listener.decoded));
          const verified = await verifyQueuedWords();
          return verified.length ? [...out, ...verified] : out;
        }),
        end: () => serial(async () => {
          if (pcmResampler) {
            const tail = pcmResampler.flush();
            if (tail.length) pcmParts.push(Float32Array.from(tail));
          }
          const e = await listener.end();
          if (e) cells.add(e);
          const events = [...feed(cells.rest()), ...finish2()];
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
            const spliced = recordLegacyGaps && locks.length > 1 ? await spliceContextFreeGaps(model, audio, rate, recorded, locks, index) : recorded;
            const enriched = await addInsertionEvidence(model, audio, spliced, index, phrases);
            recorded.splice(0, recorded.length, ...enriched);
            if (model.insertionTeacher) {
              const reviewTracker = createTracker(index, trackerOptions);
              const review = createChecker(index, checkerOptions);
              for (const e2 of insertionCells(enriched)) review.push(e2, reviewTracker.push(trackerInput(e2)));
              review.end(reviewTracker.end());
              const known = new Set(checker.mistakes().filter((e2) => e2.errorClass === "added_word").map((e2) => JSON.stringify(e2.location)));
              const certificates = enriched.flatMap((e2) => e2.phonemes.flatMap((p) => p.seamInsertions ?? []));
              for (const e2 of review.mistakes()) {
                if (e2.errorClass !== "added_word" || known.has(JSON.stringify(e2.location)) || !certificates.some((c) => c.marginal > 0.5 && c.observed === e2.observed && c.word.surah === e2.location.surah && c.word.ayah === e2.location.ayah && c.word.word === e2.location.word)) continue;
                auxiliaryMistakes.push(e2);
                known.add(JSON.stringify(e2.location));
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
        endEvidence: () => [...feed(cells.rest()), ...finish2()],
        mistakes: () => [...checker.mistakes(), ...auxiliaryMistakes],
        evidence: () => options.recordEvidence ? recorded : []
      };
    }
    return {
      startMemorization: (p, policy) => start("memorization", declare(p), policy),
      startFreeRecitation: (policy) => start("free", null, policy)
    };
  }
  function evidenceGrid(ms) {
    let held = [];
    let frameMs = 0;
    let inventory = "";
    let post = null;
    const heads = new HeadsBuffer();
    const cellOf = (frame) => Math.floor(frame * frameMs / ms);
    const cut = (n, until, decodedTo) => {
      const e = { inventory, frameMs, phonemes: held.slice(0, n), ...decodedTo !== void 0 && { decodedTo } };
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
      add(e) {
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
      ready(decoded) {
        const out = [];
        while (held.length) {
          const c = cellOf(held[0].start);
          const n = held.findIndex((p) => cellOf(p.start) > c);
          if (n < 0 && !(decoded !== void 0 && cellOf(decoded) > c)) break;
          const end = Math.ceil((c + 1) * ms / frameMs);
          out.push(cut(n < 0 ? held.length : n, n < 0 ? end : held[n].start, end));
        }
        return out;
      },
      rest() {
        const out = this.ready();
        if (held.length || post?.ids.length) out.push(cut(held.length, Infinity));
        return out;
      }
    };
  }

  // src/util.ts
  function uuid() {
    const c = globalThis.crypto;
    if (typeof c?.randomUUID === "function") {
      try {
        return c.randomUUID();
      } catch {
      }
    }
    const b = new Uint8Array(16);
    if (typeof c?.getRandomValues === "function") c.getRandomValues(b);
    else for (let i = 0; i < 16; i++) b[i] = Math.floor(Math.random() * 256);
    b[6] = b[6] & 15 | 64;
    b[8] = b[8] & 63 | 128;
    const h = Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
    return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
  }

  // src/version.ts
  var SDK_VERSION = "2.5.1";

  // src/session.ts
  var internals = /* @__PURE__ */ new WeakMap();
  function resolvePolicy(p = {}, frameMs) {
    return {
      countSelfCorrections: p.countSelfCorrections ?? DEFAULTS.policy.countSelfCorrections,
      confirm: p.confirm ? { ...p.confirm } : { ...DEFAULTS.policy.confirm },
      ...p.confirmOmission && { confirmOmission: { ...p.confirmOmission } },
      minConfidence: p.minConfidence ?? DEFAULTS.policy.minConfidence,
      evidenceMs: p.evidenceMs ?? frameMs
    };
  }
  function createEngine2(options) {
    const inner = createEngine(options);
    const { model } = options;
    const info = options.info ?? {};
    const backend = info.backend ?? model.backend.name;
    const modelSha256 = info.modelSha256 ?? model.manifest.sha256;
    let caps = null;
    const capsOf = (s) => caps ??= {
      ...s.capabilities,
      sdkVersion: SDK_VERSION,
      ...info.modelRelease && { modelRelease: info.modelRelease },
      ...modelSha256 && { modelSha256 },
      ...info.tier && { tier: info.tier },
      ...backend && { backend }
    };
    const frameMs = model.manifest.frameMs;
    const rate = model.manifest.sampleRate;
    const engine = {
      get capabilities() {
        return caps ?? capsOf(inner.startFreeRecitation());
      },
      startMemorization(passage, policy) {
        const s = inner.startMemorization(passage, policy);
        const { from, to } = s.passage;
        const declared = {
          surah: from.surah,
          fromAyah: from.ayah,
          toAyah: to.ayah,
          from,
          to,
          ...from.surah !== to.surah && { toSurah: to.surah }
        };
        return wrap(s, declared, resolvePolicy(policy, frameMs), capsOf(s), rate);
      },
      startFreeRecitation(policy) {
        const s = inner.startFreeRecitation(policy);
        return wrap(s, null, resolvePolicy(policy, frameMs), capsOf(s), rate);
      }
    };
    return engine;
  }
  var raise = (e) => queueMicrotask(() => {
    throw e;
  });
  function wrap(research, passage, policy, capabilities2, rate) {
    let inner = research;
    let state2 = "active";
    let failed = false;
    let vad = false;
    let startedAt = null;
    let delivered = 0;
    const subscribers = /* @__PURE__ */ new Set();
    const taps = /* @__PURE__ */ new Set();
    const closers = [];
    const jobs = [];
    let running = false;
    const idlers = [];
    let ending = null;
    let onFail = () => {
    };
    let attached = false;
    research.subscribe((e) => {
      if (!attached) return;
      for (const s of [...subscribers]) {
        try {
          s(e);
        } catch (err) {
          raise(err);
        }
      }
    });
    attached = true;
    let resampler = null;
    const tapIn = (samples, sampleRate) => {
      let pcm = samples;
      if (sampleRate !== rate) {
        if (!resampler || resampler.from !== sampleRate) resampler = new Resampler(sampleRate, rate);
        pcm = resampler.push(samples);
      }
      deliver(pcm);
    };
    const deliver = (pcm) => {
      const startMs = delivered * 1e3 / rate;
      delivered += pcm.length;
      if (!taps.size || !pcm.length) return;
      const copy = Float32Array.from(pcm);
      for (const t of [...taps]) {
        try {
          t(copy, startMs);
        } catch (err) {
          raise(err);
        }
      }
    };
    const close = () => {
      for (const f of closers.splice(0)) f();
    };
    const pump = async () => {
      if (running) return;
      running = true;
      while (jobs.length) {
        const job = jobs.shift();
        try {
          job.resolve(await job.run());
        } catch (e) {
          job.reject(e);
        }
      }
      running = false;
      for (const f of idlers.splice(0)) f();
    };
    const enqueue = (run) => new Promise((resolve, reject) => {
      jobs.push({ run, resolve, reject });
      void pump();
    });
    const ended = (why) => new SessionEndedError(why);
    const session = {
      id: uuid(),
      mode: research.mode,
      passage,
      policy: Object.freeze(policy),
      capabilities: capabilities2,
      get state() {
        return state2;
      },
      get startedAt() {
        return startedAt;
      },
      get vad() {
        return vad;
      },
      now: () => delivered * 1e3 / rate,
      subscribe(fn) {
        if (state2 === "disposed") return () => {
        };
        subscribers.add(fn);
        fn(capabilities2);
        return () => void subscribers.delete(fn);
      },
      onAudio(fn) {
        if (state2 === "disposed") return () => {
        };
        taps.add(fn);
        return () => void taps.delete(fn);
      },
      pushAudio(samples, sampleRate) {
        if (state2 !== "active") return Promise.reject(ended(`pushAudio after the session ${state2 === "disposed" ? "was disposed" : "ended"}`));
        if (startedAt === null && samples.length) startedAt = (/* @__PURE__ */ new Date()).toISOString();
        return enqueue(async () => {
          if (failed || !inner) throw ended("The session ended after an earlier inference failure");
          tapIn(samples, sampleRate);
          try {
            return await inner.pushAudio(samples, sampleRate);
          } catch (e) {
            failed = true;
            if (state2 !== "disposed") state2 = "ended";
            onFail(e);
            close();
            throw e;
          }
        });
      },
      end() {
        if (ending) return ending;
        if (state2 === "disposed") return Promise.reject(ended("end() after the session was disposed"));
        if (state2 === "ended") return ending = Promise.resolve([]);
        state2 = "ending";
        ending = enqueue(async () => {
          if (failed || !inner) return [];
          if (resampler) deliver(resampler.flush());
          try {
            return await inner.end();
          } catch (e) {
            onFail(e);
            throw e;
          }
        });
        ending.then(
          () => {
            if (state2 !== "disposed") state2 = "ended";
            close();
          },
          () => {
            if (state2 !== "disposed") state2 = "ended";
            close();
          }
        );
        return ending;
      },
      dispose() {
        if (state2 === "disposed") return;
        state2 = "disposed";
        subscribers.clear();
        taps.clear();
        for (const job of jobs.splice(0)) job.reject(ended("The session was disposed"));
        if (!running) for (const f of idlers.splice(0)) f();
        inner = null;
        close();
      },
      pushEvidence(e) {
        if (state2 !== "active" || !inner) throw ended("pushEvidence after the session ended");
        return inner.pushEvidence(e);
      },
      endEvidence() {
        if (state2 !== "active" || !inner) throw ended("endEvidence after the session ended");
        const events = inner.endEvidence();
        state2 = "ended";
        ending = Promise.resolve(events);
        close();
        return events;
      },
      idle: () => running || jobs.length ? new Promise((r) => void idlers.push(r)) : Promise.resolve(),
      onEnded(fn) {
        if (state2 === "ended" || state2 === "disposed") {
          fn();
          return () => {
          };
        }
        let on = true;
        closers.push(() => on && fn());
        return () => void (on = false);
      },
      mistakes: () => inner?.mistakes() ?? [],
      evidence: () => inner?.evidence() ?? []
    };
    internals.set(session, {
      setVad: (on) => void (vad = on),
      onClose: (fn) => state2 === "ended" || state2 === "disposed" ? fn() : void closers.push(fn),
      onFail: (fn) => void (onFail = fn)
    });
    return session;
  }

  // src/telemetry.ts
  var TELEMETRY_ENDPOINT = "https://tilawa.dev/api/v1/telemetry";
  var ID_KEY = "tilawa.telemetry.installId";
  var UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
  var MAX_EVENTS = 100;
  var OFF = { model: null, send() {
  }, error() {
  }, close() {
  } };
  var memoryId = null;
  var envOf = () => globalThis.process?.env ?? {};
  function createTelemetry(option, defaults) {
    try {
      if (option === false) return OFF;
      const env = envOf();
      if (/^(0|false|off|no)$/i.test(env.TILAWA_TELEMETRY ?? "")) return OFF;
      const quiet = !!env.CI || !!env.VITEST || env.NODE_ENV === "test";
      const doFetch = option?.fetch ?? (quiet ? void 0 : globalThis.fetch?.bind(globalThis));
      if (typeof doFetch !== "function") return OFF;
      const d = defaults();
      return live(doFetch, option?.endpoint ?? TELEMETRY_ENDPOINT, {
        platform: clip(option?.platform || d.platform, 32),
        app: clip(option?.app || d.app, 128) || "unknown",
        store: option?.store ?? d.store
      });
    } catch {
      return OFF;
    }
  }
  function live(doFetch, endpoint, d) {
    let installId = null;
    let queue = [];
    let soon = false;
    const flush = () => {
      if (!queue.length) return;
      const events = queue;
      queue = [];
      const model = t.model;
      void (installId ??= readId(d.store)).then((id) => {
        const payload = { installId: id, app: d.app, platform: d.platform, sdkVersion: SDK_VERSION, model, events };
        return doFetch(endpoint, {
          method: "POST",
          headers: { "content-type": "text/plain" },
          body: JSON.stringify(payload),
          keepalive: true,
          signal: globalThis.AbortSignal?.timeout?.(1e4)
        });
      }).catch(() => {
      });
    };
    const doc = globalThis.document;
    const onHide = () => doc?.visibilityState === "hidden" && flush();
    doc?.addEventListener?.("visibilitychange", onHide);
    const t = {
      model: null,
      send(event) {
        try {
          if (queue.length >= MAX_EVENTS) queue.shift();
          queue.push(event);
          if (!soon) {
            soon = true;
            void Promise.resolve().then(() => {
              soon = false;
              flush();
            });
          }
        } catch {
        }
      },
      error(e) {
        try {
          t.send({ type: "error", ...describeError(e) });
        } catch {
        }
      },
      close() {
        try {
          doc?.removeEventListener?.("visibilitychange", onHide);
          flush();
        } catch {
        }
      }
    };
    return t;
  }
  async function readId(store) {
    if (!store) return memoryId ??= uuid();
    try {
      const kept = await store.get(ID_KEY);
      if (kept && UUID.test(kept)) return kept;
      const id = uuid();
      await store.set(ID_KEY, id);
      return id;
    } catch {
      return memoryId ??= uuid();
    }
  }
  var clip = (s, n) => s.length > n ? s.slice(0, n) : s;
  var SCRUB = /([A-Za-z][A-Za-z0-9+.-]*):\/\/([^\s/?#'"`()<>]*)([^\s?#'"`()<>]*)(?:\?[^\s#'"`()<>]*)?(?:#[^\s'"`()<>]*)?|(['"`])((?:file:\/\/)?(?:[A-Za-z]:)?[\\/][^'"`\r\n]*)\4|(^|[\s(=,[@])((?:[A-Za-z]:)?(?:[\\/][^\s\\/()'"`<>]+(?: +[^\s\\/()'"`<>]+)*(?=[\\/]))*[\\/][^\s\\/()'"`<>]*)/g;
  function scrubPath(path) {
    const body = path.replace(/^file:\/\/[^/]*/, "").replace(/^[\\/]?[A-Za-z]:/, "");
    const dirs = body.split(/[\\/]+/).filter(Boolean);
    const last = /[\\/]$/.test(body) ? "" : dirs.pop();
    return dirs.length >= 2 || last === "" ? `\u2026/${last}` : "\u2026";
  }
  var scrubPaths = (s) => s.replace(SCRUB, (m, scheme, host, urlPath, quote, quoted, lead, path) => {
    if (quote) return quote + scrubPath(quoted) + quote;
    if (path !== void 0) return /[^\\/:]/.test(path.replace(/^[A-Za-z]:/, "")) ? lead + scrubPath(path) : m;
    if (scheme.toLowerCase() === "file") return scrubPath(m);
    const segs = urlPath.split("/").filter(Boolean);
    const last = segs.pop();
    return `${scheme}://${host.replace(/^.*@/, "")}${last === void 0 ? "" : segs.length ? `/\u2026/${last}` : `/${last}`}`;
  });
  function describeError(e) {
    const err = e instanceof Error ? e : null;
    const detail = e?.stage ?? e?.reason;
    const name = err?.name || typeof e;
    const code = clip(typeof detail === "string" ? `${name}:${detail}` : name, 100);
    const message = clip(scrubPaths(err ? err.message : String(e)), 500);
    const source = err?.cause instanceof Error ? err.cause : err;
    const lines = source?.stack?.split("\n").filter((l) => /^\s*at |@/.test(l)).slice(0, 10).map((l) => l.trim());
    const stack = lines?.length ? clip(scrubPaths(lines.join("\n")), 2e3) : void 0;
    return stack ? { code, message, stack } : { code, message };
  }

  // src/tilawa.ts
  var BUNDLED_PHRASES = phrases_v1_default;
  var passThrough = (e) => isAbortError(e) || e instanceof ModelIntegrityError || e instanceof ModelBudgetError || e instanceof TilawaLoadError;
  var asLoadError = (stage, e) => passThrough(e) ? e : new TilawaLoadError(stage, e);
  function infoFor(model, registry, fallbacks = []) {
    const t = [registry, ...Object.values(MODEL_SETS).map((s) => s.registry)].flatMap((r) => r.tiers).find((x) => x.id === model.manifest.id && x.sha256 === model.manifest.sha256);
    return {
      id: model.manifest.id,
      version: t?.version ?? null,
      sha256: model.manifest.sha256 ?? null,
      tier: t?.tier ?? null,
      backend: model.backend.name,
      fallbacks,
      ...model.wordVerifier ? {
        wordVerifier: {
          id: model.wordVerifier.spec.id,
          version: model.wordVerifier.spec.version,
          sha256: model.wordVerifier.spec.sha256
        }
      } : {}
    };
  }
  async function createTilawaWith(platform2, o) {
    const telemetry = createTelemetry(o.telemetry, () => platform2.telemetry?.(o) ?? { platform: "unknown", app: "unknown" });
    try {
      return await load(platform2, o, telemetry);
    } catch (e) {
      if (!isAbortError(e)) telemetry.error(e);
      telemetry.close();
      throw e;
    }
  }
  async function load(platform2, o, telemetry) {
    const signal = o.signal;
    if (signal?.aborted) throw abortError(signal);
    const set = MODEL_SETS[o.models ?? DEFAULTS.models];
    if (!set) throw new TypeError(`Unknown models "${o.models}": use "v3", "v2" or "v1"`);
    const assetBase = (o.assetBase ?? set.assetBase).replace(/\/?$/, "/");
    const requested = o.tier ?? DEFAULTS.tier;
    const ctx = {
      assetBase,
      registry: withBase(set.registry, assetBase),
      tier: requested === "auto" ? platform2.autoTier() : requested,
      signal,
      fetch: (url) => fetch(url, signal ? { signal } : void 0),
      progress: (stage2, loaded, total, fromCache) => o.onProgress?.({ stage: stage2, loaded, total, fraction: total > 0 ? Math.min(1, loaded / total) : 1, fromCache })
    };
    const stage = async (name, f) => {
      try {
        return await f();
      } catch (e) {
        throw asLoadError(name, e);
      }
    };
    const loadReference = (inventory) => o.reference ? Promise.resolve(o.reference) : stage("reference", async () => {
      const ref = inventory === void 0 ? void 0 : set.references?.[inventory] ?? REFERENCES[inventory];
      if (!ref) throw new Error(`No reference for model inventory ${inventory}`);
      return platform2.loadReference(o, ctx, ref);
    });
    const expected = o.model?.manifest.inventory ?? ctx.registry.tiers.find((t) => t.tier === ctx.tier)?.manifest.inventory;
    if (o.reference && expected && o.reference.inventory.id !== expected)
      throw new TilawaLoadError("reference", new Error(`The reference is for ${o.reference.inventory.id}, the model for ${expected}: pass the matching reference, or models: "v1" for ref-v2`));
    const [m, first] = await Promise.allSettled([
      o.model ? Promise.resolve({ model: o.model, info: infoFor(o.model, ctx.registry) }) : stage("model", () => platform2.loadModel(o, ctx)),
      loadReference(expected)
    ]);
    const owned = !o.model && m.status === "fulfilled" ? m.value.model : null;
    const ownsVerifier = Boolean(owned && owned.wordVerifier && owned.wordVerifier !== o.wordVerifier);
    const fail = async (e) => {
      if (ownsVerifier) await owned?.wordVerifier?.release().catch(() => {
      });
      await owned?.backend.release().catch(() => {
      });
      throw e;
    };
    if (m.status === "rejected") return fail(m.reason);
    const { model: loadedModel, info: rawInfo } = m.value;
    const model = o.wordVerifier && typeof o.wordVerifier === "object" ? { ...loadedModel, wordVerifier: o.wordVerifier } : loadedModel;
    const info = model.wordVerifier && !rawInfo.wordVerifier ? {
      ...rawInfo,
      wordVerifier: {
        id: model.wordVerifier.spec.id,
        version: model.wordVerifier.spec.version,
        sha256: model.wordVerifier.spec.sha256
      }
    } : rawInfo;
    const r = model.manifest.inventory === expected ? first : (await Promise.allSettled([loadReference(model.manifest.inventory)]))[0];
    if (r.status === "rejected") return fail(r.reason);
    if (signal?.aborted) return fail(abortError(signal));
    let engine;
    try {
      engine = createEngine2({
        reference: loadReferenceIndex(r.value),
        phrases: o.phrases ?? BUNDLED_PHRASES,
        model,
        recordEvidence: o.recordEvidence,
        info: {
          backend: info.backend,
          ...info.tier && { tier: info.tier },
          ...info.version && { modelRelease: info.version },
          ...info.sha256 && { modelSha256: info.sha256 }
        }
      });
    } catch (e) {
      return fail(new TilawaLoadError("reference", e));
    }
    telemetry.model = { id: info.id, version: info.version };
    const sessions = /* @__PURE__ */ new Set();
    let disposed = false;
    const track = (s) => {
      sessions.add(s);
      telemetry.send({ type: "session_start", mode: s.mode });
      const hooks = internals.get(s);
      hooks.onFail((e) => telemetry.error(e));
      hooks.onClose(() => {
        sessions.delete(s);
        telemetry.send({ type: "session_end", mode: s.mode, durationMs: Math.round(s.now()) });
      });
      return s;
    };
    const live2 = () => {
      if (disposed) throw new Error("This Tilawa instance was disposed");
    };
    return {
      startFreeRecitation: (policy) => (live2(), track(engine.startFreeRecitation(policy))),
      startMemorization: (passage, policy) => (live2(), track(engine.startMemorization(passage, policy))),
      listen: (session, options) => platform2.listen(session, options).catch((e) => {
        if (!(e instanceof SessionEndedError)) telemetry.error(e);
        throw e;
      }),
      get capabilities() {
        return engine.capabilities;
      },
      model: info,
      async dispose() {
        if (disposed) return;
        disposed = true;
        for (const s of [...sessions]) s.dispose();
        telemetry.close();
        if (ownsVerifier) await owned?.wordVerifier?.release().catch(() => {
        });
        if (owned) await owned.backend.release();
      }
    };
  }
  var tierKey = (t) => `${t.id}@${t.version}/${t.manifest.file}`;

  // src/report/crypto.ts
  async function sha256Hex(bytes) {
    const subtle = globalThis.crypto?.subtle;
    const digest = subtle ? new Uint8Array(await subtle.digest("SHA-256", bytes)) : sha256(bytes);
    return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
  }
  var K = new Uint32Array([
    1116352408,
    1899447441,
    3049323471,
    3921009573,
    961987163,
    1508970993,
    2453635748,
    2870763221,
    3624381080,
    310598401,
    607225278,
    1426881987,
    1925078388,
    2162078206,
    2614888103,
    3248222580,
    3835390401,
    4022224774,
    264347078,
    604807628,
    770255983,
    1249150122,
    1555081692,
    1996064986,
    2554220882,
    2821834349,
    2952996808,
    3210313671,
    3336571891,
    3584528711,
    113926993,
    338241895,
    666307205,
    773529912,
    1294757372,
    1396182291,
    1695183700,
    1986661051,
    2177026350,
    2456956037,
    2730485921,
    2820302411,
    3259730800,
    3345764771,
    3516065817,
    3600352804,
    4094571909,
    275423344,
    430227734,
    506948616,
    659060556,
    883997877,
    958139571,
    1322822218,
    1537002063,
    1747873779,
    1955562222,
    2024104815,
    2227730452,
    2361852424,
    2428436474,
    2756734187,
    3204031479,
    3329325298
  ]);
  function sha256(bytes) {
    const n = bytes.length;
    const blocks = Math.ceil((n + 9) / 64);
    const m = new Uint8Array(blocks * 64);
    m.set(bytes);
    m[n] = 128;
    const tail = new DataView(m.buffer, m.length - 8);
    tail.setUint32(0, Math.floor(n / 536870912));
    tail.setUint32(4, n << 3 >>> 0);
    const h = new Uint32Array([1779033703, 3144134277, 1013904242, 2773480762, 1359893119, 2600822924, 528734635, 1541459225]);
    const w = new Uint32Array(64);
    const view = new DataView(m.buffer);
    const rotr = (x, r) => x >>> r | x << 32 - r;
    for (let off = 0; off < m.length; off += 64) {
      for (let i = 0; i < 16; i++) w[i] = view.getUint32(off + i * 4);
      for (let i = 16; i < 64; i++) {
        const a2 = w[i - 15], b2 = w[i - 2];
        w[i] = w[i - 16] + (rotr(a2, 7) ^ rotr(a2, 18) ^ a2 >>> 3) + w[i - 7] + (rotr(b2, 17) ^ rotr(b2, 19) ^ b2 >>> 10);
      }
      let [a, b, c, d, e, f, g, hh] = h;
      for (let i = 0; i < 64; i++) {
        const t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + (e & f ^ ~e & g) + K[i] + w[i] | 0;
        const t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + (a & b ^ a & c ^ b & c) | 0;
        hh = g, g = f, f = e, e = d + t1 | 0, d = c, c = b, b = a, a = t1 + t2 | 0;
      }
      h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
    }
    const out = new Uint8Array(32);
    const ov = new DataView(out.buffer);
    for (let i = 0; i < 8; i++) ov.setUint32(i * 4, h[i]);
    return out;
  }

  // src/report/types.ts
  var REPORT_SCHEMA = "tilawa.report/1";
  var REPORT_LIMITS = {
    maxIncidents: 100,
    maxNoteChars: 2e3,
    maxJsonBytes: 4 * 1024 * 1024,
    maxAudioMs: 3e5,
    maxContributorChars: 64,
    sampleRate: 16e3
  };

  // src/report/wav.ts
  var WAV_HEADER_BYTES = 44;
  var WAV_FMT = [16, 1, 1, 16e3, 32e3, 2, 16];
  function encodeWav(pcm) {
    const dataBytes = pcm.length * 2;
    const out = new Uint8Array(WAV_HEADER_BYTES + dataBytes);
    const view = new DataView(out.buffer);
    const ascii = (at, s) => {
      for (let i = 0; i < s.length; i++) out[at + i] = s.charCodeAt(i);
    };
    ascii(0, "RIFF");
    view.setUint32(4, 36 + dataBytes, true);
    ascii(8, "WAVE");
    ascii(12, "fmt ");
    view.setUint32(16, WAV_FMT[0], true);
    view.setUint16(20, WAV_FMT[1], true);
    view.setUint16(22, WAV_FMT[2], true);
    view.setUint32(24, WAV_FMT[3], true);
    view.setUint32(28, WAV_FMT[4], true);
    view.setUint16(32, WAV_FMT[5], true);
    view.setUint16(34, WAV_FMT[6], true);
    ascii(36, "data");
    view.setUint32(40, dataBytes, true);
    for (let i = 0; i < pcm.length; i++) view.setInt16(WAV_HEADER_BYTES + 2 * i, pcm[i], true);
    return out;
  }

  // src/report/validate.ts
  var UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
  var ISO_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$/;
  var SCHEMA_RE = /^tilawa\.report\/(\d+)(\.\d+)?$/;
  var SHA_RE = /^[0-9a-f]{64}$/;
  var CONTRIBUTOR_RE = /^[A-Za-z0-9_-]{1,64}$/;
  var MAX_SOURCE_CHARS = 128;
  var INCIDENT_KINDS = /* @__PURE__ */ new Set(["warning", "false_warning", "missed_mistake", "wrong_position", "stumble", "unflagged_sample", "other"]);
  var ANSWERS = /* @__PURE__ */ new Set(["yes", "no", "unsure", "skipped"]);
  var isObj = (v) => typeof v === "object" && v !== null && !Array.isArray(v);
  var isNum = (v) => typeof v === "number" && Number.isFinite(v);
  var isStr = (v, max = Infinity) => typeof v === "string" && v.length > 0 && v.length <= max;
  var isInt = (v, min) => isNum(v) && Number.isInteger(v) && v >= min;
  function reportProblems(r) {
    const e = [];
    if (!isObj(r)) return ["report.json is not an object"];
    const schema = typeof r.schema === "string" ? SCHEMA_RE.exec(r.schema) : null;
    if (!schema) e.push("schema is not tilawa.report/<major>");
    else if (schema[1] !== "1") e.push(`unsupported report schema major ${schema[1]}`);
    if (typeof r.reportId !== "string" || !UUID_RE.test(r.reportId)) e.push("reportId is not a uuid");
    if (typeof r.sessionId !== "string" || !UUID_RE.test(r.sessionId)) e.push("sessionId is not a uuid");
    if (typeof r.createdAt !== "string" || !ISO_RE.test(r.createdAt)) e.push("createdAt is not an ISO timestamp");
    if (!isStr(r.source, MAX_SOURCE_CHARS)) e.push(`source must be 1-${MAX_SOURCE_CHARS} chars`);
    if (r.contributor !== void 0 && (typeof r.contributor !== "string" || !CONTRIBUTOR_RE.test(r.contributor)))
      e.push("contributor must be 1-64 chars of [A-Za-z0-9_-]");
    const engine = r.engine;
    if (!isObj(engine)) e.push("engine is missing");
    else {
      for (const k of ["sdkVersion", "modelId", "modelVersion", "referenceVersion"])
        if (!isStr(engine[k])) e.push(`engine.${k} is missing`);
      if (engine.modelSha256 !== null && (typeof engine.modelSha256 !== "string" || !SHA_RE.test(engine.modelSha256)))
        e.push("engine.modelSha256 must be null or a sha256 hex digest");
      if (engine.eventSchema !== 1) e.push("engine.eventSchema must be 1");
      for (const k of ["tier", "backend"])
        if (engine[k] !== void 0 && typeof engine[k] !== "string") e.push(`engine.${k} must be a string`);
    }
    const session = r.session;
    if (!isObj(session)) e.push("session is missing");
    else {
      if (session.mode !== "free" && session.mode !== "memorization") e.push("session.mode must be free or memorization");
      const p = session.passage;
      if (p !== null) {
        if (!isObj(p) || !isInt(p.surah, 1) || p.surah > 114 || !isInt(p.fromAyah, 1) || !isInt(p.toAyah, 1) || (p.toSurah === void 0 ? p.toAyah < p.fromAyah : !isInt(p.toSurah, p.surah + 1) || p.toSurah > 114))
          e.push("session.passage must be null or contain a forward ayah range");
      }
      if (!isObj(session.policy)) e.push("session.policy must be an object");
      if (typeof session.startedAt !== "string" || !ISO_RE.test(session.startedAt)) e.push("session.startedAt is not an ISO timestamp");
      if (typeof session.vad !== "boolean") e.push("session.vad must be a boolean");
    }
    const audio = r.audio;
    let span = null;
    if (!isObj(audio)) e.push("audio is missing");
    else {
      if (audio.format !== "pcm_s16le" || audio.sampleRate !== 16e3 || audio.channels !== 1)
        e.push("audio must be pcm_s16le, 16000 Hz, mono");
      const okStart = isNum(audio.startMs) && audio.startMs >= 0;
      const okDur = isNum(audio.durationMs) && audio.durationMs > 0 && audio.durationMs <= REPORT_LIMITS.maxAudioMs;
      if (!okStart) e.push("audio.startMs must be a non-negative number");
      if (!okDur) e.push(`audio.durationMs must be in (0, ${REPORT_LIMITS.maxAudioMs}]`);
      if (typeof audio.sha256 !== "string" || !SHA_RE.test(audio.sha256)) e.push("audio.sha256 is not a sha256 hex digest");
      const q = audio.requested;
      if (!isObj(q) || !isNum(q.startMs) || !isNum(q.endMs) || q.endMs < q.startMs) e.push("audio.requested must be {startMs <= endMs}");
      const okFlags = typeof audio.truncatedStart === "boolean" && typeof audio.truncatedEnd === "boolean";
      if (!okFlags) e.push("audio.truncatedStart and audio.truncatedEnd must be booleans");
      if (okStart && okDur && okFlags)
        span = {
          start: audio.startMs,
          end: audio.startMs + audio.durationMs,
          truncatedStart: audio.truncatedStart,
          truncatedEnd: audio.truncatedEnd
        };
    }
    const incidents = r.incidents;
    if (!Array.isArray(incidents)) e.push("incidents must be an array");
    else {
      if (incidents.length > REPORT_LIMITS.maxIncidents) e.push(`at most ${REPORT_LIMITS.maxIncidents} incidents`);
      incidents.forEach((inc, i) => {
        const at = `incidents[${i}]`;
        if (!isObj(inc)) return void e.push(`${at} is not an object`);
        if (typeof inc.id !== "string" || !UUID_RE.test(inc.id)) e.push(`${at}.id is not a uuid`);
        if (typeof inc.kind !== "string" || !INCIDENT_KINDS.has(inc.kind)) e.push(`${at}.kind is unknown`);
        if (!isNum(inc.startMs) || !isNum(inc.endMs) || inc.endMs < inc.startMs) e.push(`${at} needs startMs <= endMs`);
        else if (span) {
          if (!span.truncatedStart && inc.startMs < span.start) e.push(`${at} starts before the audio`);
          if (!span.truncatedEnd && inc.endMs > span.end) e.push(`${at} ends after the audio`);
        }
        if (!Array.isArray(inc.eventIds) || inc.eventIds.some((x) => typeof x !== "string")) e.push(`${at}.eventIds must be strings`);
        const m = inc.markedAt;
        if (!isObj(m) || !isNum(m.sessionMs) || !isNum(m.wallMs)) e.push(`${at}.markedAt must be {sessionMs, wallMs}`);
        const c = inc.claim;
        if (!isObj(c)) return void e.push(`${at}.claim is missing`);
        if (!(c.answer === null || typeof c.answer === "string" && ANSWERS.has(c.answer))) e.push(`${at}.claim.answer is unknown`);
        for (const k of ["question", "text"])
          if (c[k] !== void 0 && typeof c[k] !== "string") e.push(`${at}.claim.${k} must be a string`);
        if (c.note !== void 0 && (typeof c.note !== "string" || c.note.length > REPORT_LIMITS.maxNoteChars))
          e.push(`${at}.claim.note must be at most ${REPORT_LIMITS.maxNoteChars} chars`);
        if (c.text !== void 0 && (typeof c.text !== "string" || c.text.length > REPORT_LIMITS.maxNoteChars))
          e.push(`${at}.claim.text must be at most ${REPORT_LIMITS.maxNoteChars} chars`);
      });
    }
    const obs = r.observations;
    if (!isObj(obs) || !Array.isArray(obs.events)) e.push("observations.events must be an array");
    else {
      if (obs.events.some((ev) => !isObj(ev) || typeof ev.type !== "string")) e.push("observations.events entries need a type");
      if (obs.evidence !== void 0 && !Array.isArray(obs.evidence)) e.push("observations.evidence must be an array");
    }
    const consent = r.consent;
    if (!isObj(consent)) e.push("consent is missing");
    else {
      if (!isStr(consent.policy) || !isStr(consent.version)) e.push("consent.policy and consent.version are required");
      if (consent.send !== true) e.push("consent.send must be true");
      if (typeof consent.training !== "boolean" || typeof consent.publicDataset !== "boolean")
        e.push("consent.training and consent.publicDataset must be booleans");
    }
    return e;
  }
  function utf8Length(s) {
    let n = 0;
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i);
      if (c < 128) n += 1;
      else if (c < 2048) n += 2;
      else if (c >= 55296 && c < 56320 && (s.charCodeAt(i + 1) & 64512) === 56320) n += 4, i++;
      else n += 3;
    }
    return n;
  }

  // src/report/artifact.ts
  var audioOf = /* @__PURE__ */ new WeakMap();
  function attachAudio(report, wav) {
    audioOf.set(report, wav);
    return report;
  }
  function encodeReport(report) {
    const wav = audioOf.get(report);
    if (!wav) throw new TypeError("This report has no audio attached; use the object createRecorder or decodeReport returned");
    return { json: JSON.stringify(report), wav };
  }
  var ReportValidationError = class extends Error {
    constructor(errors) {
      super(`Invalid Tilawa report: ${errors.join("; ")}`);
      this.errors = errors;
      this.name = "ReportValidationError";
    }
    errors;
  };

  // src/report/pcm-store.ts
  var PcmStore = class {
    constructor(mode, capacity) {
      this.mode = mode;
      this.capacity = capacity;
      this.buf = new Int16Array(mode === "ring" ? capacity : Math.min(capacity, 16e3 * 30));
    }
    mode;
    capacity;
    buf;
    /** Session sample index of the first sample ever written; null before any. */
    first = null;
    /** One past the last written session sample index. */
    end = 0;
    overflowed = false;
    get empty() {
      return this.first === null;
    }
    /** Expected session sample index of the next chunk, or null before the first one. */
    get next() {
      return this.first === null ? null : this.end;
    }
    /** Retained `[start, end)` in session samples. */
    get range() {
      if (this.first === null) return { start: 0, end: 0 };
      if (this.mode === "take") return { start: this.first, end: Math.min(this.end, this.first + this.capacity) };
      return { start: Math.max(this.first, this.end - this.capacity), end: this.end };
    }
    /** True once take mode has filled its cap: no later audio will be kept. */
    get full() {
      return this.mode === "take" && this.first !== null && this.end >= this.first + this.capacity;
    }
    /** Allocated bytes (the memory bound tests read this). */
    get bytes() {
      return this.buf.byteLength;
    }
    /** Appends contiguous samples starting at session sample `at` (the caller checks contiguity). */
    write(samples, at) {
      if (this.first === null) {
        this.first = at;
        this.end = at;
      }
      const n = samples.length;
      if (this.mode === "take") {
        const room = this.first + this.capacity - this.end;
        const keep = Math.max(0, Math.min(n, room));
        if (keep < n) this.overflowed = true;
        const offset = this.end - this.first;
        if (offset + keep > this.buf.length) {
          let size = this.buf.length;
          while (size < offset + keep) size *= 2;
          const grown = new Int16Array(Math.min(size, this.capacity));
          grown.set(this.buf.subarray(0, offset));
          this.buf = grown;
        }
        for (let i = 0; i < keep; i++) this.buf[offset + i] = toInt16(samples[i]);
        this.end += n;
        return;
      }
      const skip = Math.max(0, n - this.capacity);
      for (let i = skip; i < n; i++) this.buf[(this.end + i) % this.capacity] = toInt16(samples[i]);
      this.end += n;
    }
    /** Copies session samples `[from, to)`, which must lie inside `range`. */
    read(from, to) {
      const out = new Int16Array(Math.max(0, to - from));
      if (this.first === null) return out;
      for (let s = from, i = 0; s < to; s++, i++)
        out[i] = this.mode === "take" ? this.buf[s - this.first] : this.buf[s % this.capacity];
      return out;
    }
    release() {
      this.buf = new Int16Array(0);
      this.first = null;
      this.end = 0;
    }
  };
  function toInt16(x) {
    if (!(x === x)) return 0;
    const c = x < -1 ? -1 : x > 1 ? 1 : x;
    return c < 0 ? Math.round(c * 32768) : Math.round(c * 32767);
  }

  // src/report/recorder.ts
  var RATE = REPORT_LIMITS.sampleRate;
  var PER_MS = RATE / 1e3;
  var SLACK_MS = 3e4;
  var DEFAULT_BEFORE_MS = 1e4;
  var DEFAULT_AFTER_MS = 5e3;
  var DEFAULT_TAKE_MS = 3e5;
  var DEFAULT_RETAIN_AFTER_END_MS = 10 * 6e4;
  var END_POLL_MS = 250;
  var CONTIGUITY_SAMPLES = PER_MS;
  var MAX_CHECKER_EVENTS = 4e3;
  var MAX_TIMED_EVENTS = 5e4;
  var RecorderError = class extends Error {
    constructor(message, reason, options) {
      super(message);
      this.reason = reason;
      this.name = "RecorderError";
      if (options?.cause !== void 0) this.cause = options.cause;
    }
    reason;
  };
  var ConsentError = class extends Error {
    constructor(message = "Reporting needs consent with send: true") {
      super(message);
      this.name = "ConsentError";
    }
  };
  var CONTRIBUTOR_RE2 = /^[A-Za-z0-9_-]{1,64}$/;
  function finiteNonNeg(v, name) {
    if (typeof v !== "number" || !Number.isFinite(v) || v < 0) throw new RangeError(`${name} must be a finite number >= 0`);
    return v;
  }
  function createRecorder(session, options) {
    if (!options || typeof options.source !== "string" || !options.source) throw new TypeError("createRecorder needs options.source (app tag)");
    if (options.source.length > 128) throw new RangeError("options.source must be at most 128 chars");
    if (options.contributor !== void 0 && !CONTRIBUTOR_RE2.test(options.contributor))
      throw new RangeError("options.contributor must be 1-64 chars of [A-Za-z0-9_-]");
    const retain = options.retain ?? {};
    const take = "take" in retain && retain.take === true;
    const beforeMs = finiteNonNeg(retain.beforeMs ?? DEFAULT_BEFORE_MS, "retain.beforeMs");
    const afterMs = finiteNonNeg(retain.afterMs ?? DEFAULT_AFTER_MS, "retain.afterMs");
    if (beforeMs + afterMs > REPORT_LIMITS.maxAudioMs) throw new RangeError("retain.beforeMs + retain.afterMs must be at most 300 s");
    const maxMs = take ? finiteNonNeg(retain.maxMs ?? DEFAULT_TAKE_MS, "retain.maxMs") : 0;
    if (take && (maxMs <= 0 || maxMs > REPORT_LIMITS.maxAudioMs)) throw new RangeError("retain.maxMs must be in (0, 300000]");
    const retainAfterEndMs = finiteNonNeg(options.retainAfterEndMs ?? DEFAULT_RETAIN_AFTER_END_MS, "retainAfterEndMs");
    const clock = options.clock ?? Date.now;
    const capacityMs = take ? maxMs : beforeMs + afterMs + SLACK_MS;
    const capacity = Math.ceil(capacityMs * PER_MS);
    let store = new PcmStore(take ? "take" : "ring", capacity);
    let state2 = "recording";
    let error = null;
    let seq = 0;
    let capabilities2 = session.capabilities;
    let checkerEvents = [];
    let timedEvents = [];
    const marked = [];
    let waiters = [];
    let expiry = null;
    let poll = null;
    const offAudio = session.onAudio(onAudio);
    const offEvents = session.subscribe(onEvent);
    let offEnded = null;
    if (session.onEnded) offEnded = session.onEnded(sessionEnded);
    else if (session.state !== void 0) {
      poll = setInterval(() => {
        if (session.state === "ended" || session.state === "disposed") sessionEnded();
      }, END_POLL_MS);
      unref(poll);
    }
    if (session.state === "ended" || session.state === "disposed") sessionEnded();
    function onAudio(pcm, startMs, sampleRate) {
      if (state2 !== "recording" || !store) return;
      try {
        if (sampleRate !== void 0 && sampleRate !== RATE)
          throw new RecorderError(`The audio tap delivered ${sampleRate} Hz; it must deliver 16 kHz`, "misuse");
        if (!(pcm instanceof Float32Array)) throw new RecorderError("The audio tap must deliver a Float32Array", "misuse");
        if (typeof startMs !== "number" || !Number.isFinite(startMs) || startMs < 0)
          throw new RecorderError("The audio tap must deliver a session-clock startMs", "misuse");
        const at = Math.round(startMs * PER_MS);
        const next = store.next;
        if (next !== null && Math.abs(at - next) > CONTIGUITY_SAMPLES)
          throw new RecorderError(
            `Audio tap clock jumped: expected ${next / PER_MS} ms, got ${startMs} ms. The tap must deliver contiguous 16 kHz audio`,
            "misuse"
          );
        store.write(pcm, next ?? at);
        flushWaiters(false);
      } catch (e) {
        fail(e instanceof Error ? e : new Error(String(e)));
      }
    }
    function onEvent(event) {
      if (state2 === "disposed" || state2 === "expired" || state2 === "failed") return;
      if (event.type === "capabilities") {
        capabilities2 = event;
        return;
      }
      const s = { seq: seq++, event };
      if (event.type === "checker") {
        checkerEvents.push(s);
        if (checkerEvents.length > MAX_CHECKER_EVENTS) checkerEvents = checkerEvents.slice(-MAX_CHECKER_EVENTS);
        return;
      }
      if (take && store && store.full && event.timeMs > store.range.end / PER_MS) return;
      timedEvents.push(s);
      if (!take && store && !store.empty) {
        const from = store.range.start / PER_MS;
        let old = 0;
        while (old < timedEvents.length && timedEvents[old].event.timeMs < from) old++;
        if (old > 64 || old > 0 && old === timedEvents.length) timedEvents.splice(0, old);
      }
      if (timedEvents.length > MAX_TIMED_EVENTS) timedEvents = timedEvents.slice(-MAX_TIMED_EVENTS);
    }
    function flushWaiters(ended) {
      if (!waiters.length) return;
      const end = store ? store.range.end : 0;
      const full = store?.full ?? false;
      const keep = [];
      for (const w of waiters) {
        if (ended || full || end >= w.untilSample) w.resolve();
        else keep.push(w);
      }
      waiters = keep;
    }
    function rejectWaiters(e) {
      const ws = waiters;
      waiters = [];
      for (const w of ws) w.reject(e);
    }
    function sessionEnded() {
      if (state2 !== "recording") return;
      state2 = "ended";
      stopWatching();
      offAudio();
      flushWaiters(true);
      expiry = setTimeout(expire, retainAfterEndMs);
      unref(expiry);
    }
    function stopWatching() {
      if (poll) clearInterval(poll);
      poll = null;
      offEnded?.();
      offEnded = null;
    }
    function release() {
      store?.release();
      store = null;
      checkerEvents = [];
      timedEvents = [];
    }
    function expire() {
      if (state2 !== "ended") return;
      state2 = "expired";
      offEvents();
      release();
      rejectWaiters(new RecorderError("The recorder's retention after session end expired", "expired"));
    }
    function fail(e) {
      if (state2 !== "recording") return;
      state2 = "failed";
      error = e;
      stopWatching();
      offAudio();
      offEvents();
      release();
      rejectWaiters(new RecorderError(`The recorder stopped: ${e.message}`, "failed", { cause: e }));
    }
    function unusable() {
      if (state2 === "disposed") return new RecorderError("The recorder is disposed", "disposed");
      if (state2 === "expired") return new RecorderError("The recorder's retention after session end expired", "expired");
      if (state2 === "failed") return new RecorderError(`The recorder stopped: ${error?.message}`, "failed", { cause: error });
      return null;
    }
    function wallMs() {
      return clock();
    }
    function claimOf(c) {
      const claim = { answer: c?.answer ?? null };
      if (c?.question !== void 0) claim.question = c.question;
      if (c?.note !== void 0) claim.note = c.note;
      if (c?.text !== void 0) claim.text = c.text;
      if (claim.note !== void 0 && claim.note.length > REPORT_LIMITS.maxNoteChars)
        throw new RangeError(`claim.note must be at most ${REPORT_LIMITS.maxNoteChars} chars`);
      return claim;
    }
    function addIncident(inc) {
      if (marked.length >= REPORT_LIMITS.maxIncidents)
        throw new RecorderError(`A recorder holds at most ${REPORT_LIMITS.maxIncidents} incidents`, "limit");
      marked.push(inc);
    }
    function linkedSpan(ids) {
      let start = Infinity;
      let end = -Infinity;
      for (const s of checkerEvents) {
        const e = s.event;
        if (ids.includes(e.id)) {
          start = Math.min(start, e.timeMs);
          end = Math.max(end, e.timeMs);
        }
      }
      return Number.isFinite(start) ? { start, end } : null;
    }
    function newIncident(input, ids) {
      const nowMs = session.now();
      let span;
      if (input.startMs !== void 0 || input.endMs !== void 0) {
        const start = input.startMs ?? input.endMs;
        span = { start, end: input.endMs ?? start };
      } else if ("atMs" in input && input.atMs !== void 0) span = { start: input.atMs, end: input.atMs };
      else span = ("eventId" in input || ids.length ? linkedSpan(ids) : null) ?? { start: nowMs, end: nowMs };
      if (!Number.isFinite(span.start) || !Number.isFinite(span.end) || span.start < 0 || span.end < span.start)
        throw new RangeError("An incident needs 0 <= startMs <= endMs");
      return {
        id: uuid(),
        kind: input.kind,
        startMs: span.start,
        endMs: span.end,
        eventIds: ids,
        markedAt: { sessionMs: nowMs, wallMs: wallMs() },
        claim: claimOf(input.claim)
      };
    }
    function consentOf(c) {
      const consent = c ?? options.consent;
      if (!consent || consent.send !== true) throw new ConsentError();
      if (typeof consent.policy !== "string" || !consent.policy || typeof consent.version !== "string" || !consent.version)
        throw new ConsentError("Consent needs a policy and a version");
      return {
        policy: consent.policy,
        version: consent.version,
        send: true,
        training: consent.training === true,
        publicDataset: consent.publicDataset === true
      };
    }
    function waitForSample(untilSample) {
      const bad = unusable();
      if (bad) return Promise.reject(bad);
      const end = store ? store.range.end : 0;
      if (state2 !== "recording" || end >= untilSample || store?.full) return Promise.resolve();
      return new Promise((resolve, reject) => waiters.push({ untilSample, resolve, reject }));
    }
    async function settle() {
      if (session.idle && state2 === "recording") await session.idle();
    }
    async function build2(requested, incidents, consent) {
      const bad = unusable();
      if (bad || !store) throw bad ?? new RecorderError("The recorder holds no audio", "empty");
      const range = store.range;
      let startMs = Math.max(requested.startMs, Math.ceil(range.start / PER_MS));
      const endMs = Math.min(requested.endMs, Math.floor(range.end / PER_MS));
      if (store.empty || endMs <= startMs) throw new RecorderError("No retained audio in the requested span", "empty");
      if (endMs - startMs > REPORT_LIMITS.maxAudioMs) startMs = endMs - REPORT_LIMITS.maxAudioMs;
      const pcm = store.read(startMs * PER_MS, endMs * PER_MS);
      const wav = encodeWav(pcm);
      const linked = new Set(incidents.flatMap((i) => i.eventIds));
      const events = collectEvents(startMs, endMs, linked);
      const evidence = options.evidence ? clipEvidence(session.evidence?.() ?? [], startMs, endMs) : void 0;
      const report = {
        schema: REPORT_SCHEMA,
        reportId: uuid(),
        sessionId: session.id,
        createdAt: new Date(wallMs()).toISOString(),
        source: options.source,
        ...options.contributor !== void 0 ? { contributor: options.contributor } : {},
        engine: engineOf(capabilities2, options.engine),
        session: {
          mode: session.mode,
          passage: passageOf(session.passage),
          policy: { ...session.policy ?? {} },
          startedAt: session.startedAt ?? new Date(wallMs() - session.now()).toISOString(),
          vad: options.vad ?? session.vad ?? false
        },
        audio: {
          format: "pcm_s16le",
          sampleRate: 16e3,
          channels: 1,
          startMs,
          durationMs: endMs - startMs,
          sha256: await sha256Hex(wav),
          requested: { ...requested },
          truncatedStart: startMs > requested.startMs,
          truncatedEnd: endMs < requested.endMs
        },
        incidents: incidents.map((i) => structuredCloneIncident(i)),
        observations: evidence ? { events, evidence } : { events },
        consent
      };
      fitJson(report);
      const problems = reportProblems(report);
      if (problems.length) throw new ReportValidationError(problems);
      return attachAudio(report, wav);
    }
    function collectEvents(startMs, endMs, linked) {
      const picked = [];
      for (const s of checkerEvents) {
        const e = s.event;
        if (e.timeMs >= startMs && e.timeMs <= endMs || linked.has(e.id)) picked.push(s);
      }
      for (const s of timedEvents) {
        const t = s.event.timeMs;
        if (t >= startMs && t <= endMs) picked.push(s);
      }
      picked.sort((a, b) => a.seq - b.seq);
      return [capabilities2, ...picked.map((s) => s.event)];
    }
    const recorder = {
      get state() {
        return state2;
      },
      get error() {
        return error;
      },
      mark(input) {
        const bad = unusable();
        if (bad) throw bad;
        const inc = newIncident(input, [...input.eventIds ?? []]);
        addIncident(inc);
        return inc;
      },
      async report(input) {
        const consent = consentOf(input.consent);
        const bad = unusable();
        if (bad) throw bad;
        const ids = [.../* @__PURE__ */ new Set([...input.eventId !== void 0 ? [input.eventId] : [], ...input.eventIds ?? []])];
        const inc = newIncident(input, ids);
        addIncident(inc);
        const requested = {
          startMs: Math.max(0, Math.floor(inc.startMs - beforeMs)),
          endMs: Math.ceil(inc.endMs + afterMs)
        };
        try {
          await waitForSample(requested.endMs * PER_MS);
          await settle();
          return await build2(requested, [inc], consent);
        } catch (e) {
          const at = marked.indexOf(inc);
          if (at >= 0) marked.splice(at, 1);
          throw e;
        }
      },
      async contribution(input = {}) {
        const consent = consentOf(input.consent);
        const bad = unusable();
        if (bad) throw bad;
        const incidents = input.incidents ?? [];
        if (incidents.length > REPORT_LIMITS.maxIncidents)
          throw new ReportValidationError([`at most ${REPORT_LIMITS.maxIncidents} incidents`]);
        await settle();
        const end = store && !store.empty ? Math.max(session.now(), store.range.end / PER_MS) : session.now();
        const endMs = incidents.some((i) => i.endMs > Math.floor(end) && i.endMs <= end) ? Math.ceil(end) : Math.floor(end);
        return build2({ startMs: 0, endMs }, incidents, consent);
      },
      incidents() {
        return marked.map(structuredCloneIncident);
      },
      stats() {
        const range = store?.range ?? { start: 0, end: 0 };
        return {
          state: state2,
          capacityBytes: store?.bytes ?? 0,
          boundBytes: capacity * 2,
          retainedFromMs: range.start / PER_MS,
          retainedToMs: range.end / PER_MS,
          events: checkerEvents.length + timedEvents.length
        };
      },
      dispose() {
        if (state2 === "disposed") return;
        const wasRecording = state2 === "recording";
        state2 = "disposed";
        stopWatching();
        if (wasRecording) offAudio();
        offEvents();
        if (expiry) clearTimeout(expiry);
        expiry = null;
        release();
        rejectWaiters(new RecorderError("The recorder is disposed", "disposed"));
      }
    };
    return recorder;
  }
  function structuredCloneIncident(i) {
    return { ...i, eventIds: [...i.eventIds], markedAt: { ...i.markedAt }, claim: { ...i.claim } };
  }
  function unref(t) {
    t?.unref?.();
  }
  function passageOf(p) {
    if (!p) return null;
    const { surah, fromAyah, toAyah, toSurah } = "surah" in p ? p : {
      surah: p.from.surah,
      fromAyah: p.from.ayah,
      toAyah: p.to.ayah,
      toSurah: p.to.surah
    };
    return { surah, fromAyah, toAyah, ...toSurah !== void 0 && toSurah !== surah && { toSurah } };
  }
  function engineOf(caps, override = {}) {
    const at = caps.modelVersion.lastIndexOf("@");
    const modelId = at > 0 ? caps.modelVersion.slice(0, at) : caps.modelVersion;
    const modelVersion = caps.modelRelease ?? (at > 0 ? caps.modelVersion.slice(at + 1) : "unknown");
    const engine = {
      sdkVersion: override.sdkVersion ?? caps.sdkVersion ?? "unknown",
      modelId: override.modelId ?? modelId,
      modelVersion: override.modelVersion ?? modelVersion,
      modelSha256: override.modelSha256 !== void 0 ? override.modelSha256 : caps.modelSha256 ?? null,
      referenceVersion: override.referenceVersion ?? caps.referenceVersion,
      eventSchema: 1
    };
    const tier = override.tier ?? caps.tier;
    const backend = override.backend ?? caps.backend;
    if (tier !== void 0) engine.tier = tier;
    if (backend !== void 0) engine.backend = backend;
    return engine;
  }
  function clipEvidence(chunks, startMs, endMs) {
    const out = [];
    for (const c of chunks) {
      const ms = c.frameMs;
      const phonemes = c.phonemes.filter((p) => p.start * ms < endMs && (p.end + 1) * ms > startMs).map((p) => ({ ...p }));
      let posteriors;
      if (c.posteriors) {
        const q = c.posteriors;
        const from = Math.max(q.startFrame, Math.ceil(startMs / ms));
        const to = Math.min(q.startFrame + q.nFrames, Math.ceil(endMs / ms));
        if (to > from) {
          const a = (from - q.startFrame) * q.k;
          const b = (to - q.startFrame) * q.k;
          posteriors = {
            k: q.k,
            startFrame: from,
            nFrames: to - from,
            ids: Array.from({ length: b - a }, (_, i) => q.ids[a + i]),
            probs: Array.from({ length: b - a }, (_, i) => q.probs[a + i])
          };
        }
      }
      if (!phonemes.length && !posteriors) continue;
      const clipped = { inventory: c.inventory, frameMs: ms, phonemes };
      if (posteriors) clipped.posteriors = posteriors;
      if (c.decodedTo !== void 0) clipped.decodedTo = c.decodedTo;
      out.push(clipped);
    }
    return out;
  }
  function fitJson(report) {
    const size = () => utf8Length(JSON.stringify(report));
    if (size() <= REPORT_LIMITS.maxJsonBytes) return;
    const ev = report.observations.evidence;
    if (ev) report.observations.evidence = ev.map(({ posteriors: _p, ...rest }) => rest);
    if (size() <= REPORT_LIMITS.maxJsonBytes) return;
    report.observations.events = report.observations.events.map((e) => {
      if (e.type !== "position" || !e.trace) return e;
      const { trace: _t, ...rest } = e;
      return rest;
    });
    if (size() <= REPORT_LIMITS.maxJsonBytes) return;
    delete report.observations.evidence;
    if (size() > REPORT_LIMITS.maxJsonBytes) throw new ReportValidationError(["report.json is larger than 4 MiB"]);
  }

  // src/embedded.ts
  var version = SDK_VERSION;
  globalThis.queueMicrotask ??= (f) => void Promise.resolve().then(f);
  async function create(options, host) {
    const tilawa = await createTilawaWith(platform(host), withHostTelemetry(options ?? {}, host));
    void tilawa.capabilities;
    return tilawa;
  }
  function platform(host) {
    return {
      // Contract §2: mobile without WebGPU runs the lite tier. A desktop host passes `tier: "full"`.
      autoTier: () => "lite",
      telemetry: () => ({ platform: host.platform ?? "embedded", app: host.app ?? "unknown" }),
      async loadModel(o, ctx) {
        const tier = o.manifest ? void 0 : ctx.registry.tiers.find((t) => t.tier === ctx.tier);
        const manifest = o.manifest ?? tier?.manifest;
        if (!manifest) throw new Error(`No ${ctx.tier} tier in the model registry`);
        const key = tier ? tierKey(tier) : `${manifest.id}/${manifest.file}`;
        const file = { url: tier ? tier.base + manifest.file : ctx.assetBase + key, key, bytes: manifest.bytes, sha256: manifest.sha256 };
        if (o.threads !== void 0) file.threads = o.threads;
        if (o.providers) file.providers = o.providers;
        const backend = hostBackend(host, await host.loadModel(file));
        const model = { manifest, backend, supported: tier?.supported ?? o.manifest?.supported ?? MEMORIZATION_CLASSES };
        const vSpec = !o.manifest && o.wordVerifier === void 0 ? ctx.registry.verifier : void 0;
        if (vSpec && vSpec.inventory === manifest.inventory) {
          try {
            const vFile = {
              url: vSpec.base + vSpec.file,
              key: verifierKey(vSpec),
              bytes: vSpec.bytes,
              sha256: vSpec.sha256,
              ...o.threads !== void 0 && { threads: o.threads },
              ...o.providers && { providers: o.providers }
            };
            model.wordVerifier = createWordVerifier(vSpec, hostBackend(host, await host.loadModel(vFile)));
          } catch {
          }
        }
        return { model, info: infoFor(model, ctx.registry) };
      },
      loadReference: async (_o, ctx, ref) => JSON.parse(await host.loadText({ url: ctx.assetBase + ref.path, key: ref.path, bytes: ref.bytes, sha256: ref.sha256 })),
      async listen() {
        throw new MicrophoneError("unavailable", "The host records audio: push it with session.pushAudio(samples, sampleRate)");
      }
    };
  }
  var ARRAYS = {
    float32: Float32Array,
    int64: BigInt64Array
  };
  var bytesOf = (a) => a.byteOffset === 0 && a.byteLength === a.buffer.byteLength ? a.buffer : a.buffer.slice(a.byteOffset, a.byteOffset + a.byteLength);
  function hostBackend(host, model) {
    return {
      name: host.backend ?? "onnxruntime-native",
      async run(feeds) {
        const out = await host.run(model, Object.entries(feeds).map(([name, t]) => ({ name, type: t.type, dims: [...t.dims], data: bytesOf(t.data) })));
        const res = {};
        for (const t of out) res[t.name] = { type: t.type, dims: t.dims, data: new (ARRAYS[t.type] ?? Uint8Array)(t.data) };
        return res;
      },
      release: async () => void await host.release(model)
    };
  }
  function withHostTelemetry(o, host) {
    const extra = { ...host.store !== void 0 && { store: host.store }, ...host.fetch && { fetch: fetchVia(host.fetch) } };
    const t = o.telemetry;
    if (!Object.keys(extra).length || t !== void 0 && (typeof t !== "object" || t === null)) return o;
    return { ...o, telemetry: { ...t, ...extra } };
  }
  function fetchVia(send) {
    return async (url, init = {}) => {
      const body = init.body === void 0 || init.body === null ? null : typeof init.body === "string" ? init.body : JSON.stringify(init.body);
      const r = await send({ url, method: init.method ?? "GET", headers: { ...init.headers }, body });
      const text = r.body ?? "";
      return { ok: r.status >= 200 && r.status < 300, status: r.status, text: async () => text, json: async () => JSON.parse(text) };
    };
  }
  return __toCommonJS(embedded_exports);
})();
