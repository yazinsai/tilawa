/**
 * The mushaf hero (?hero=mushaf): an open Madani mushaf. While Tilawa searches it riffles through the pages toward
 * the engine's best guess, a lock settles on the page, and following lights each word on the page itself. Two pages
 * side by side on a wide stage, one on a phone. Readers can turn the pages themselves: drag, tap or arrow keys.
 *
 * Each page holds the ayahs of the printed Madani page (page starts from Tanzil, public/mushaf.json); the line
 * breaks are the browser's, set to fit. Until the full text loads (Start, or the reader turning pages), only the
 * pages the example visits have text; the rest are drawn as lines of text, which is all a riffled page shows anyway.
 */

import "./mushaf.css";
import { AR } from "./i18n";
import { ayahKey, splitDisplayWords, type QuranText } from "./lib/quran-words";

type Data = { pages: number[]; juz: number[]; verses: Record<string, string> };
type Meta = { names: string[]; namesAr: string[]; ayahs: number[] };

export interface Mushaf {
  /** Ayahs in the Quran. */
  readonly total: number;
  /** Surah names in the page's language, by surah number - 1. */
  readonly names: string[];
  /** Ayah index (0-based, mushaf order) for a surah and ayah. */
  index(surah: number, ayah: number): number;
  /** At rest: clears what a take lit. */
  survey(): void;
  /** Searching: turns toward the first (best) candidate. Call as candidates arrive. */
  search(candidates: number[]): void;
  /** Found: turns to this ayah's page and lights it. Resolves on arrival. */
  lock(index: number): Promise<void>;
  /** Loading: the ribbon lengthens. */
  progress(fraction: number): void;
  /** After a take: these ayahs stay lit. */
  lit(indexes: number[]): void;
  /** The reciter is on this word (0-based display word); the words before it in the take are said. */
  follow(surah: number, ayah: number, word: number): void;
  /** A confirmed mistake on this word, or (on = false) one taken back. */
  mark(surah: number, ayah: number, word: number, on: boolean): void;
  /** The whole text: every page can be set. */
  setText(text: QuranText): void;
  /** Called with the page each turn lands on. */
  onTurn: ((page: number) => void) | null;
  /** Called when the reader turns a page themselves. */
  onUser: (() => void) | null;
}

const PAGES = 604;
const RATIO = 0.66; // page width / height
const BASMALA = "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ";
const digits = (n: number) => String(n).replace(/\d/g, (d) => "٠١٢٣٤٥٦٧٨٩"[+d]);
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const lerp = (a: number, b: number, q: number) => a + (b - a) * q;
const EASE = "cubic-bezier(0.42, 0.06, 0.2, 1)";

function el(tag: string, cls: string, text?: string): HTMLElement {
  const e = document.createElement(tag);
  e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

export async function createMushaf(stage: HTMLElement): Promise<Mushaf> {
  const [data, meta] = await Promise.all([
    fetch("/mushaf.json").then((r) => r.json() as Promise<Data>),
    fetch("/field.json").then((r) => r.json() as Promise<Meta>),
  ]);
  await document.fonts.load('24px "Amiri Quran"', "بسم").catch(() => {});
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const names = AR ? meta.namesAr : meta.names;

  const surahStart: number[] = [], surahOf: number[] = [];
  meta.ayahs.forEach((n, s) => {
    surahStart.push(surahOf.length);
    for (let a = 0; a < n; a++) surahOf.push(s);
  });
  const total = surahOf.length;
  const pageStart = [...data.pages, total];
  const last = <T,>(xs: T[], ok: (x: T) => boolean) => { let i = xs.length - 1; while (i > 0 && !ok(xs[i])) i--; return i; };
  const pageOf = (i: number) => last(data.pages, (p) => p <= i) + 1;
  const juzOf = (i: number) => last(data.juz, (p) => p <= i) + 1;
  const index = (s: number, a: number) => Math.min(total - 1, (surahStart[s - 1] ?? 0) + a - 1);
  let full: QuranText | null = null;
  const wordsOf = (i: number): string[] | null => {
    const s = surahOf[i] + 1, a = i - surahStart[s - 1] + 1;
    if (full) return full.get(ayahKey(s, a))?.words ?? null;
    const text = data.verses[`${s}:${a}`];
    return text ? splitDisplayWords(text, s, a) : null;
  };

  // ------------------------------------------------------------------------------------------- The book
  const root = el("div", "mushaf");
  root.tabIndex = 0;
  const book = el("div", "book");
  const [stackR, stackL] = [el("div", "stack r"), el("div", "stack l")];
  const [baseR, baseL] = [el("div", "base r"), el("div", "base l")];
  const ribbon = el("div", "ribbon");
  book.append(stackR, stackL, baseR, baseL, ribbon);
  root.append(book);
  stage.append(root);

  let spread = true, pw = 0;
  let at = 1; // the page in view (the right-hand, odd page of a spread)
  let goal = 1, running = false, dragging = false;
  let waiters: (() => void)[] = [];
  const fits = new Map<number, number>();
  const step = () => (spread ? 2 : 1);
  const norm = (p: number) => { p = Math.max(1, Math.min(PAGES, p)); return spread ? p - ((p + 1) % 2) : p; };

  // What a take has lit: word keys "s:a:w" → said / current; mistakes; ayahs "s:a" lit after a take.
  const state = new Map<string, "said" | "current">();
  const marks = new Set<string>();
  const lits = new Set<string>();
  let current: string | null = null;

  function wordClass(span: HTMLElement) {
    const k = span.dataset.k!;
    span.className = `w${state.has(k) ? ` ${state.get(k)}` : ""}${marks.has(k) ? " mark" : ""}${lits.has(span.dataset.a!) ? " lit" : ""}`;
  }

  // ------------------------------------------------------------------------------------------- A page
  function pageEl(p: number, ghost = false): HTMLElement {
    const pg = el("div", `pg ${p % 2 ? "odd" : "even"}`);
    pg.dataset.page = String(p);
    if (p < 1 || p > PAGES) return pg; // the inside of a cover
    const first = pageStart[p - 1], end = pageStart[p];
    const ayahs: [number, string[]][] = [];
    for (let i = first; i < end && !ghost; i++) {
      const w = wordsOf(i);
      if (w) ayahs.push([i, w]);
      else ghost = true;
    }
    const s0 = surahOf[first];
    const head = el("div", "pg-head");
    head.append(el("span", "", `سورة ${meta.namesAr[s0]}`), el("span", "", `الجزء ${digits(juzOf(first))}`));
    const frame = el("div", `pg-frame${p <= 2 ? " opening" : ""}`);
    for (const c of ["tl", "tr", "bl", "br"]) frame.append(el("span", `star ${c}`, "۞"));
    const body = el("div", `pg-body${ghost ? " ghost" : ""}`);
    frame.append(body);
    const num = el("div", "pg-num", digits(p));
    pg.append(head, frame, num);
    if (ghost) {
      for (let n = 0; n < 15; n++) body.appendChild(el("i", "")).style.setProperty("--o", `${(p * 37 + n * 61) % 100}%`);
      return pg;
    }
    let run: HTMLElement | null = null;
    for (const [i, words] of ayahs) {
      const s = surahOf[i] + 1, a = i - surahStart[s - 1] + 1;
      if (a === 1) {
        const banner = el("div", "sura");
        banner.append(el("span", "", `سورة ${meta.namesAr[s - 1]}`));
        body.append(banner);
        if (s !== 1 && s !== 9) body.append(el("p", "basmala", BASMALA));
        run = null;
      }
      run ??= body.appendChild(el("p", "run"));
      words.forEach((text, w) => {
        const span = el("span", "w", text);
        span.dataset.k = `${s}:${a}:${w}`;
        span.dataset.a = `${s}:${a}`;
        span.style.setProperty("--j", String(w));
        wordClass(span);
        run!.append(span, " ");
      });
      run.append(el("span", "end", `۝${digits(a)}`), " ");
    }
    return pg;
  }

  /** Shrinks a page's text until it fits (once per page per size). The page must be in the document. */
  function fit(pg: HTMLElement) {
    const body = pg.querySelector<HTMLElement>(".pg-body:not(.ghost)");
    if (!body) return;
    const p = Number(pg.dataset.page);
    let f = fits.get(p);
    if (f === undefined) {
      const over = (k: number) => (body.style.setProperty("--fit", String(k)), body.scrollHeight > body.clientHeight + 1);
      f = 1;
      if (over(1)) {
        let lo = 0.5, hi = 1;
        for (let n = 0; n < 7; n++) { const mid = (lo + hi) / 2; over(mid) ? (hi = mid) : (lo = mid); }
        f = lo;
      }
      fits.set(p, f);
    }
    body.style.setProperty("--fit", String(f));
  }

  function put(base: HTMLElement, pg: HTMLElement) {
    base.replaceChildren(pg);
    fit(pg);
  }

  function paint() {
    put(baseR, pageEl(at));
    if (spread) put(baseL, pageEl(at + 1));
    edges();
  }

  /** The page block on either side thickens and thins as the reader moves through the book. */
  function edges() {
    const k = (at - 1) / (PAGES - 1);
    stackR.style.setProperty("--n", String(k));
    stackL.style.setProperty("--n", String(1 - k));
    root.setAttribute("aria-label", AR ? `مصحف، صفحة ${digits(at)}. استخدم الأسهم لتقليب الصفحات.` : `Mushaf, page ${at}. Use the arrow keys to turn the pages.`);
  }

  // ------------------------------------------------------------------------------------------- Turning
  /**
   * One leaf turning from the spread (or page) `from` to `to`. Forward in an Arabic mushaf the left page turns over
   * to the right. The page it uncovers is set at once; the page it lands as is set when it lands.
   */
  function leaf(from: number, to: number, dir: 1 | -1, ghost: boolean, z: number) {
    const lf = el("div", `leaf ${dir > 0 ? "f" : "b"}`);
    lf.style.setProperty("--z", `${1 + z * 0.4}px`);
    const front = el("div", "face front"), back = el("div", "face back");
    lf.append(front, back);
    let land: () => void, undo: () => void;
    if (spread) {
      // Forward: the left page of `from` lifts; its back is the right page of `to`; under it, the left page of `to`.
      const [lifted, under, base, over] = dir > 0 ? [from + 1, to + 1, baseL, baseR] : [from, to, baseR, baseL];
      const old = base.firstElementChild as HTMLElement | null;
      front.append(pageEl(lifted, ghost));
      back.append(pageEl(dir > 0 ? to : to + 1, ghost));
      put(base, pageEl(under, ghost));
      land = () => { over.replaceChildren(back.firstElementChild!); };
      undo = () => { if (old) base.replaceChildren(old); };
    } else {
      // One page: forward, the page lifts away to the right; back, the earlier page swings in from the right.
      const old = baseR.firstElementChild as HTMLElement | null;
      back.append(el("div", "pg verso"));
      if (dir > 0) { front.append(pageEl(from, ghost)); put(baseR, pageEl(to, ghost)); }
      else front.append(pageEl(to, ghost));
      land = () => { if (dir < 0) baseR.replaceChildren(front.firstElementChild!); };
      undo = () => { if (old && dir > 0) baseR.replaceChildren(old); };
    }
    book.append(lf);
    for (const pg of lf.querySelectorAll<HTMLElement>(".pg")) fit(pg);
    // Back, on one page, the leaf starts turned away and comes in.
    const [t0, t1] = !spread && dir < 0 ? [1, 0] : [0, 1];
    lf.style.setProperty("--t", String(t0));
    return {
      lf,
      t0, t1,
      async turn(duration: number, fromT = t0) {
        await lf.animate([{ "--t": fromT }, { "--t": t1 }], { duration, easing: EASE, fill: "forwards" }).finished;
        land();
        lf.remove();
        at = to;
        edges();
        api.onTurn?.(to);
      },
      async back(duration: number, fromT: number) {
        await lf.animate([{ "--t": fromT }, { "--t": t0 }], { duration, easing: "cubic-bezier(.3,.6,.3,1)", fill: "forwards" }).finished;
        undo();
        lf.remove();
      },
    };
  }

  /** Turns to page p: one turn to the next spread, a riffle (fast, then slowing onto the page) to a far one. */
  function seek(p: number): Promise<void> {
    goal = norm(p);
    const arrived = new Promise<void>((r) => waiters.push(r));
    if (!running && !dragging) void drive();
    return arrived;
  }

  async function drive() {
    running = true;
    root.classList.add("turning");
    while (goal !== at && !dragging) {
      const d = Math.abs(goal - at) / step(), dir = goal > at ? 1 : -1, origin = at;
      if (reduced) { at = goal; paint(); api.onTurn?.(at); break; }
      // n leaves; leaf k lands k/n of the way along an ease-out, so the far pages fly past and the last few settle.
      const n = d === 1 ? 1 : Math.min(d, Math.round(3 + Math.log2(d) * 1.8));
      const stops: number[] = [];
      for (let k = 1, prev = 0; k <= n; k++) {
        const x = Math.max(prev + 1, Math.min(Math.round(d * (1 - (1 - k / n) ** 2.4)), d - (n - k)));
        stops.push(origin + dir * step() * x);
        prev = x;
      }
      const flights: Promise<void>[] = [];
      let from = origin;
      for (let k = 0; k < n; k++) {
        const q = n === 1 ? 1 : k / (n - 1);
        const real = k >= n - 2;
        flights.push(leaf(from, stops[k], dir as 1 | -1, !real, k).turn(n === 1 ? 1050 : lerp(520, 1050, q ** 1.4)));
        from = stops[k];
        if (k < n - 1) await sleep(lerp(45, 290, q ** 1.7));
      }
      await Promise.all(flights);
      at = from;
    }
    root.classList.remove("turning");
    running = false;
    if (at === goal) { const w = waiters; waiters = []; w.forEach((r) => r()); }
  }

  // ------------------------------------------------------------------------------------------- The reader's hands
  let press: { x: number; y: number; id: number; t: number } | null = null;
  let held: ReturnType<typeof leaf> | null = null;
  let heldT = 0, lastX = 0, lastTime = 0, speed = 0;

  root.addEventListener("pointerdown", (e) => {
    if (running || e.button > 0) return;
    press = { x: e.clientX, y: e.clientY, id: e.pointerId, t: performance.now() };
    lastX = e.clientX; lastTime = press.t; speed = 0;
  });
  root.addEventListener("pointermove", (e) => {
    if (!press) return tilt(e);
    const dx = e.clientX - press.x;
    if (!held) {
      if (Math.abs(dx) < 8 || Math.abs(dx) < Math.abs(e.clientY - press.y)) return;
      const dir = dx > 0 ? 1 : -1, to = at + dir * step();
      if (to < 1 || to > PAGES) return;
      root.setPointerCapture(press.id);
      dragging = true;
      api.onUser?.();
      held = leaf(at, to, dir, false, 0);
    }
    const now = performance.now();
    speed = (e.clientX - lastX) / Math.max(1, now - lastTime);
    lastX = e.clientX; lastTime = now;
    const q = Math.max(0, Math.min(1, Math.abs(dx) / (spread ? 2 * pw : 1.5 * pw)));
    heldT = held.t0 === 0 ? q : 1 - q;
    held.lf.style.setProperty("--t", String(heldT));
  });
  const release = async (e: PointerEvent) => {
    const p = press;
    press = null;
    if (!p) return;
    if (!held) {
      // A tap: the left side turns forward, the right side back.
      if (Math.hypot(e.clientX - p.x, e.clientY - p.y) > 8 || e.type === "pointercancel") return;
      const r = book.getBoundingClientRect();
      const x = (e.clientX - r.left) / r.width;
      if (!spread && x > 0.35 && x < 0.65) return;
      api.onUser?.();
      return void seek(at + (x < 0.5 ? 1 : -1) * step());
    }
    const h = held, done = Math.abs(h.t0 - heldT), flick = Math.abs(speed) > 0.5 && Math.sign(speed) === Math.sign(e.clientX - p.x);
    held = null;
    if (done > 0.33 || flick) await h.turn(Math.max(260, 700 * (1 - done)), heldT);
    else await h.back(380, heldT);
    dragging = false;
    goal = at;
  };
  root.addEventListener("pointerup", release);
  root.addEventListener("pointercancel", release);
  root.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    api.onUser?.();
    // Arabic reads right to left: the next page is to the left.
    void seek((running ? goal : at) + (e.key === "ArrowLeft" ? 1 : -1) * step());
  });

  // The book leans a little toward the pointer.
  function tilt(e: PointerEvent) {
    if (reduced || e.pointerType !== "mouse") return;
    const r = root.getBoundingClientRect();
    root.style.setProperty("--rx", `${((e.clientY - r.top) / r.height - 0.5) * -3}deg`);
    root.style.setProperty("--ry", `${((e.clientX - r.left) / r.width - 0.5) * 4}deg`);
  }
  root.addEventListener("pointerleave", () => { root.style.removeProperty("--rx"); root.style.removeProperty("--ry"); });

  // ------------------------------------------------------------------------------------------- Size
  function layout() {
    const W = root.clientWidth, H = root.clientHeight;
    if (!W || !H) return;
    const two = W >= 620 && W > H * 0.95;
    pw = Math.floor(two ? Math.min((W - 56) / 2, (H - 36) * RATIO) : Math.min(W - 36, (H - 28) * RATIO));
    root.style.setProperty("--pw", `${pw}px`);
    root.style.setProperty("--ph", `${Math.floor(pw / RATIO)}px`);
    root.classList.toggle("single", !two);
    fits.clear();
    if (two !== spread) { spread = two; at = goal = norm(at); }
    if (!running && !dragging) paint();
  }
  let resizeTimer = 0;
  new ResizeObserver(() => { clearTimeout(resizeTimer); resizeTimer = window.setTimeout(layout, 60); }).observe(root);
  layout();

  // ------------------------------------------------------------------------------------------- Highlighting
  const spans = (sel: string) => root.querySelectorAll<HTMLElement>(sel);
  const refresh = (k: string) => spans(`[data-k="${k}"]`).forEach(wordClass);
  const inView = (p: number) => (spread ? norm(p) === at : p === at);
  let mode: "rest" | "search" | "lock" = "rest";

  /** The ayah lights up, word after word, on arrival. */
  function glow(i: number) {
    const s = surahOf[i] + 1, a = i - surahStart[s - 1] + 1;
    for (const span of spans(`[data-a="${s}:${a}"]`)) {
      span.classList.remove("glow");
      void span.offsetWidth;
      span.classList.add("glow");
      setTimeout(() => span.classList.remove("glow"), 2400);
    }
  }

  function clear() {
    state.clear(); marks.clear(); lits.clear(); current = null;
    spans(".w").forEach(wordClass);
  }

  const api: Mushaf = {
    total,
    names,
    index,
    survey() { mode = "rest"; root.classList.remove("searching", "loading"); clear(); },
    search(candidates) {
      if (mode === "lock") clear();
      mode = "search";
      root.classList.add("searching");
      if (candidates.length) void seek(pageOf(candidates[0]));
    },
    lock(i) {
      const first = mode !== "lock";
      mode = "lock";
      root.classList.remove("searching", "loading");
      const arrived = seek(pageOf(i));
      if (first) void arrived.then(() => mode === "lock" && glow(i));
      return arrived;
    },
    progress(f) {
      root.classList.add("loading");
      ribbon.style.setProperty("--progress", String(f));
    },
    lit(indexes) {
      mode = "rest";
      root.classList.remove("searching");
      state.clear(); current = null;
      for (const i of indexes) lits.add(`${surahOf[i] + 1}:${i - surahStart[surahOf[i]] + 1}`);
      spans(".w").forEach(wordClass);
      if (indexes.length) void seek(pageOf(indexes[0]));
    },
    follow(s, a, w) {
      const p = pageOf(index(s, a));
      if (!inView(p)) void seek(p);
      const changed: string[] = [];
      if (current) { state.set(current, "said"); changed.push(current); }
      for (let j = 0; j < w; j++) {
        const k = `${s}:${a}:${j}`;
        if (state.get(k) !== "said") { state.set(k, "said"); changed.push(k); }
      }
      current = `${s}:${a}:${w}`;
      state.set(current, "current");
      changed.push(current);
      changed.forEach(refresh);
    },
    mark(s, a, w, on) {
      const k = `${s}:${a}:${w}`;
      on ? marks.add(k) : marks.delete(k);
      refresh(k);
    },
    setText(text) {
      if (full) return;
      full = text;
      if (!running && !dragging) paint();
    },
    onTurn: null,
    onUser: null,
  };
  return api;
}
