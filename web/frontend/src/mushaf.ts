/**
 * The mushaf hero: an open Madani mushaf, drawn in WebGL (mushaf/gl.ts) with pages set on canvases
 * (mushaf/page.ts). While Tilawa searches it riffles toward the engine's best guess; a lock settles on the page and
 * lights the ayah; following lights each word on the page itself. A wide stage shows the spread; a phone frames one
 * page of it, pulling back to watch the search and diving in on the page it finds. Readers can turn the pages
 * themselves: drag, tap or the arrow keys.
 *
 * Each page holds the ayahs of the printed Madani page (page starts from Tanzil, public/mushaf.json), set in fifteen
 * lines of our own breaking. The opening spread is drawn from data in the bundle (mushaf/opening.ts) as soon as the
 * font is in; the rest of the book opens when mushaf.json arrives. The full text (public/quran-text.txt) loads after
 * the first frame; until then pages outside the example's are drawn as lines of text.
 */

import "./mushaf.css";
import { fetchFieldData } from "./field";
import { AR } from "./i18n";
import { ayahKey, splitDisplayWords, type QuranText } from "./lib/quran-words";
import { surahWords } from "./lib/transliteration";
import { BookGL, gutter, sheet, FLAT, NX, NY, type Pose, type SheetDraw } from "./mushaf/gl";
import { arabicDigits, blank as paper, FONT, inkPage, LATIN, layoutPage, measureWords, PageArt, PH, PW, type Ayah, type Lights } from "./mushaf/page";
import { OPENING } from "./mushaf/opening";
import type { PageRequest } from "./mushaf/pages.worker";

type Data = { pages: number[]; juz: number[]; lines?: number[][]; verses: Record<string, string> };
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
  /** Loading the engine. */
  progress(fraction: number): void;
  /** After a take: these ayahs stay lit. */
  lit(indexes: number[]): void;
  /** The reciter is on this word (0-based display word); the words before it in the take are said. */
  follow(surah: number, ayah: number, word: number): void;
  /** A confirmed mistake on this word, or (on = false) one taken back. */
  mark(surah: number, ayah: number, word: number, on: boolean): void;
  /** The whole text, from the engine's display text. */
  setText(text: QuranText): void;
  /** Sets the spread an ayah is on ahead of time, so a turn to it lands sharp. */
  preload(index: number): void;
  /** The Transliteration book switch: each word's Latin under it on the pages. Fetches the surahs it draws, and redraws the pages when they arrive. */
  setBook(on: boolean): void;
  /** The book's text size: how much larger than the first size the Latin is set (1: the first size). Redraws the pages when it changes. */
  setBookZoom(zoom: number): void;
  /** Called with the page each turn lands on. */
  onTurn: ((page: number) => void) | null;
  /** Called when the reader turns a page themselves. */
  onUser: (() => void) | null;
  /** A take is under way: on a wide stage the camera comes in on the page being read and follows its lines. */
  reading(on: boolean): void;
}

const PAGES = 604;
const RATIO = PW / PH;
const clamp = (v: number, a: number, b: number) => Math.max(a, Math.min(b, v));
const lerp = (a: number, b: number, q: number) => a + (b - a) * q;
const easeOut = (t: number) => 1 - (1 - t) ** 3;

/** cubic-bezier(x1, y1, x2, y2) as a function of time. */
function bezier(x1: number, y1: number, x2: number, y2: number) {
  const f = (a: number, b: number, t: number) => 3 * a * t * (1 - t) ** 2 + 3 * b * t * t * (1 - t) + t ** 3;
  return (x: number) => {
    let lo = 0, hi = 1;
    for (let i = 0; i < 22; i++) { const m = (lo + hi) / 2; f(x1, x2, m) < x ? (lo = m) : (hi = m); }
    return f(y1, y2, (lo + hi) / 2);
  };
}
/** A page turning on its own: it lifts slowly, crosses the spine fast and settles softly. */
const TURN = bezier(0.38, 0.0, 0.24, 1);

// A turning page's curl: the bottom corner leads as it lifts, the edge trails as it falls.
const LEADS = (yn: number) => 0.62 + 0.76 * yn;

type Leaf = {
  front: number; back: number; mirror: boolean; lo: boolean;
  start: number; dur: number; whip: number; lift: number;
  /** Set while a hand holds it, or while it settles after the hand lets go. */
  held?: { u: number; bend: number; weight: (yn: number) => number };
  settle?: { u0: number; u1: number; b0: number; start: number; dur: number; weight: (yn: number) => number };
  launch: () => void;
  land: () => void;
  done: () => void;
  launched: boolean;
};

export async function createMushaf(stage: HTMLElement): Promise<Mushaf> {
  const root = document.createElement("div");
  root.className = "mushaf";
  root.tabIndex = 0;
  root.setAttribute("role", "img");
  const canvas = document.createElement("canvas");
  root.append(canvas);
  const book = new BookGL(canvas); // throws without WebGL2: the caller shows the field instead
  const book$: Promise<[Data, Meta]> = Promise.all([fetch("/mushaf.json").then((r) => r.json() as Promise<Data>), fetchFieldData()]);
  // Pages are set and drawn in workers (two where there are cores to spare), so a riffle doesn't stutter while they're
  // drawn. Replies from before the last forget (a resize, the full text arriving) are dropped.
  const pool: { worker: Worker; busy: number }[] = [];
  for (let n = navigator.hardwareConcurrency >= 4 ? 2 : 1; pool.length < n; ) {
    try { pool.push({ worker: new Worker(new URL("./mushaf/pages.worker.ts", import.meta.url), { type: "module" }), busy: 0 }); } catch { break; }
  }
  await Promise.all([
    document.fonts.load(`100px ${FONT}`, "بسم").catch(() => {}),
    // The Latin font, with the marks transliteration needs (ā and ḥ are in its extended subset, ʿ too).
    document.fonts.load(`100px ${LATIN}`, "aāḥʿ").catch(() => {}),
  ]);
  stage.append(root);
  // The recitation header wraps to several rows on a phone. Its measured bottom is where the book may start (--head, see mushaf.css).
  const headRow = stage.querySelector<HTMLElement>("#recitation .place-row");
  if (headRow) {
    const measure = () => {
      const h = headRow.getBoundingClientRect();
      stage.style.setProperty("--head", h.height ? `${Math.ceil(h.bottom - stage.getBoundingClientRect().top)}px` : "0px");
    };
    new ResizeObserver(measure).observe(headRow);
    measure();
  }
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ------------------------------------------------------------------------------------------- The text
  // The opening spread until the whole book's data arrives; the book has only the pages its data covers.
  let data: Data, meta: Meta, total = 0;
  let surahStart: number[] = [], surahOf: number[] = [], pageStart: number[] = [];
  function read(d: Data, m: Meta) {
    data = d; meta = m; surahStart = []; surahOf = [];
    m.ayahs.forEach((n, s) => { surahStart.push(surahOf.length); for (let a = 0; a < n; a++) surahOf.push(s); });
    total = surahOf.length;
    pageStart = [...d.pages, total];
  }
  read(OPENING.data, OPENING.meta);
  const last = () => data.pages.length;
  const lastAtOrBefore = (xs: number[], i: number) => { let lo = 0, hi = xs.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; xs[m] <= i ? (lo = m) : (hi = m - 1); } return lo; };
  const pageOf = (i: number) => lastAtOrBefore(data.pages, i) + 1;
  const index = (s: number, a: number) => Math.min(total - 1, (surahStart[s - 1] ?? 0) + a - 1);
  const ref = (i: number) => [surahOf[i] + 1, i - surahStart[surahOf[i]] + 1] as const;
  let full: QuranText | null = null;
  let lines: string[] | null = null;
  const split: (string[] | undefined)[] = [];
  const wordsOf = (i: number): string[] | null => {
    const [s, a] = ref(i);
    if (full) return full.get(ayahKey(s, a))?.words ?? null;
    if (split[i]) return split[i];
    const text = lines?.[i] ?? data.verses[`${s}:${a}`];
    return text ? (split[i] = splitDisplayWords(text, s, a)) : null;
  };
  const ayahsOf = (p: number, lo = false): Ayah[] | null => {
    const out: Ayah[] = [];
    for (let i = pageStart[p - 1]; i < pageStart[p]; i++) {
      const words = wordsOf(i);
      if (!words) return null;
      const [surah, ayah] = ref(i);
      const ayahRef: Ayah = { surah, ayah, index: i, words, name: meta.namesAr[surah - 1] };
      const tr = bookOn ? bookLines(surah, !lo)?.[ayah - 1] : undefined;
      if (tr?.length === words.length) ayahRef.tr = tr;
      out.push(ayahRef);
    }
    return out;
  };
  // The Transliteration book: lines by surah once they arrive. A page asked for while its surah is on the way is drawn
  // without them and drawn again on arrival (forget(false) drops every page, so a redraw is the same as a first draw).
  let bookOn = false;
  let bookZoom = 1; // how much larger than the first size the Latin is set
  const trLines = new Map<number, string[][]>();
  const trAsked = new Set<number>();
  // Blurry riffle pages (lo) use what has arrived but fetch nothing: a riffle flies past surahs nobody stops to read.
  function bookLines(surah: number, fetchIt: boolean): string[][] | undefined {
    const got = trLines.get(surah);
    if (got || trAsked.has(surah) || !fetchIt) return got;
    trAsked.add(surah); // a failure isn't retried until the switch is turned off and on again
    surahWords(surah).then((words) => {
      trLines.set(surah, words);
      if (bookOn) { forget(false); wake(); }
    }, (e) => console.warn("transliteration:", e));
    return undefined;
  }
  // The surah after the page's last ayah: its title can close the page.
  const nextOf = (p: number) => meta.namesAr[surahOf[pageStart[p] - 1] + 1] ?? "";
  const headOf = (p: number): [string, string] => {
    const i = pageStart[p - 1];
    return [`سورة ${meta.namesAr[surahOf[i]]}`, `الجزء ${arabicDigits(lastAtOrBefore(data.juz, i) + 1)}`];
  };

  // ------------------------------------------------------------------------------------------- Pages as textures
  const lights: Lights = { said: new Set(), marks: new Set(), lits: new Set(), current: null, from: null, since: 0, glows: new Map(), hover: null };
  let version = 0; // bumps whenever the lights change
  type Art = { art: PageArt; tex: WebGLTexture | null; drawn: number; moving: boolean; used: number };
  const arts = new Map<string, Art>();
  let scale = 0;
  let now = performance.now();

  const keyOf = (p: number, lo: boolean) => `${p}:${lo ? "lo" : "hi"}`;
  const scaleOf = (lo: boolean) => (lo ? scale * 0.42 : scale);
  function keep(key: string, page: PageArt): Art {
    // A page set ahead of time is kept a few seconds even unused, so a riffle finds it.
    const a: Art = { art: page, tex: null, drawn: -1, moving: false, used: performance.now() + 4000 };
    arts.set(key, a);
    return a;
  }
  /** At the end of a frame, the pages least recently shown go, beyond 20 (12 on a phone, whose pages are set larger). */
  function trim() {
    const cap = wide ? 20 : 12;
    if (arts.size <= cap) return;
    const old = [...arts.entries()].filter(([, v]) => v.used < now).sort((x, y) => x[1].used - y[1].used);
    for (const [k, v] of old.slice(0, arts.size - cap)) { if (v.tex) book.drop(v.tex); v.art.close(); arts.delete(k); }
  }
  /** Page p's art, drawn here and now if a worker hasn't sent it yet. */
  function art(p: number, lo: boolean): Art {
    const key = keyOf(p, lo);
    const a = arts.get(key);
    if (a) return a;
    const lay = layoutPage(p, ayahsOf(p, lo), headOf(p), data.lines?.[p - 1], nextOf(p), bookZoom), { base, inked } = inkPage(lay, scaleOf(lo));
    return keep(key, new PageArt(lay, scaleOf(lo), base, inked));
  }
  /** The texture of page p, drawn with this take's lights. */
  function texture(p: number, lo = false): WebGLTexture | null {
    if (p < 1 || p > last()) return null;
    const a = art(p, lo);
    a.used = Math.max(a.used, now);
    if (a.drawn !== version || a.moving || !a.tex) {
      const { moving, dirty, patch } = a.art.draw(lights, now);
      a.tex ??= book.texture(a.art.inked, lo);
      if (dirty) book.patch(a.tex, patch, dirty[0], dirty[1]);
      // Mipmaps wait until the lights settle.
      if (!moving) book.finalizeMip(a.tex);
      a.moving = moving;
      a.drawn = version;
    }
    return a.tex;
  }
  /** A resting page: sharp if it's ready, else whatever is (the sharp one is set a few frames later). */
  function best(p: number): WebGLTexture | null {
    if (arts.has(`${p}:hi`) || !arts.has(`${p}:lo`)) return texture(p, !arts.has(`${p}:hi`) && leaves.length > 0);
    if (!leaves.length) prepare(p, false);
    return texture(p, true);
  }
  const ready = (p: number, lo: boolean) => p < 1 || p > last() || arts.has(keyOf(p, lo));
  /**
   * Asks for a page ahead of time (one already set is kept a while longer): from the least busy worker, or (without
   * one) drawn a few milliseconds a frame.
   */
  function prepare(p: number, lo: boolean) {
    const key = keyOf(p, lo), a = arts.get(key);
    if (a) a.used = Math.max(a.used, performance.now() + 4000);
    if (ready(p, lo) || asked.has(key)) return;
    if (!pool.length) return void (queue.some(([q, l]) => q === p && l === lo) || queue.push([p, lo]));
    asked.add(key);
    const req: PageRequest = { id: generation, page: p, ayahs: ayahsOf(p, lo), head: headOf(p), printed: data.lines?.[p - 1] ?? null, next: nextOf(p), scale: scaleOf(lo), bare: !lo, latinZoom: bookZoom };
    const w = pool.reduce((x, y) => (y.busy < x.busy ? y : x));
    w.busy++;
    w.worker.postMessage(req);
  }
  function forget(ghostsOnly: boolean) {
    generation++;
    asked.clear();
    for (const [k, v] of arts) if (!ghostsOnly || v.art.lay.lines.some((l) => l.kind === "ghost")) { if (v.tex) book.drop(v.tex); v.art.close(); arts.delete(k); }
  }
  /** Pages a riffle will show, when there's no worker: set ahead of time a few milliseconds a frame. */
  const queue: [number, boolean][] = [];

  let generation = 0;
  const asked = new Set<string>();
  const arrived: [number, boolean][] = []; // pages from the workers whose textures aren't uploaded yet
  for (const w of pool) w.worker.onmessage = (e: MessageEvent) => {
    const r = e.data as { id: number; unsupported?: boolean; lay: PageArt["lay"]; inked: ImageBitmap; base: ImageBitmap | null };
    if (r.unsupported) { for (const { worker } of pool) worker.terminate(); pool.length = 0; asked.clear(); return; }
    w.busy--;
    const lo = !r.base, key = keyOf(r.lay.page, lo);
    if (r.id !== generation || arts.has(key)) { r.inked.close(); r.base?.close(); return; }
    asked.delete(key);
    keep(key, new PageArt(r.lay, scaleOf(lo), r.base ?? r.inked, r.inked));
    arrived.push([r.lay.page, lo]);
    wake();
  };

  // The full text, as soon as the book is on screen.
  const idle = (cb: () => void) => ("requestIdleCallback" in window ? requestIdleCallback(cb, { timeout: 2500 }) : setTimeout(cb, 1200));
  const loadText = () => void fetch("/quran-text.txt").then((r) => (r.ok ? r.text() : Promise.reject(r.status))).then((t) => {
    if (full) return;
    lines = t.split("\n");
    forget(true);
    wake();
    // Without a worker, measure every word ahead of time in idle moments, so setting a page mid-riffle is quick.
    if (pool.length) return;
    let i = 0;
    const warm = (d?: IdleDeadline) => {
      for (const end = performance.now() + (d ? Math.min(8, d.timeRemaining()) : 6); i < total && performance.now() < end; i++) measureWords(wordsOf(i) ?? []);
      if (i < total) idle(warm as () => void);
    };
    idle(warm as () => void);
  }, () => {});

  // ------------------------------------------------------------------------------------------- The book's state
  let wide = true; // the spread fits: show both pages
  let pw = 400, ph = 600, W = 0, H = 0, lift = 0;
  let at = 1; // the spread in view, by its right-hand (odd) page
  let baseR = 1, baseL = 2; // what the two resting pages show (they change under turning leaves)
  let focus: "r" | "l" = "r"; // on a phone, the page the camera frames
  let overview = false; // pulled back to watch a search
  let goal = 1, running = false;
  let waiters: (() => void)[] = [];
  const leaves: Leaf[] = [];
  let mode: "rest" | "search" | "lock" = "rest";
  let TL = 0, TR = 0; // displayed block thickness
  const cam = { x: 0, y: 0, zoom: 1, tilt: 0.14, yaw: 0 };
  let readingOn = false;
  /** On a phone, reading in close: the text block (776 of the page's 1000 wide) fills the screen's width. */
  const closeZoom = () => (W - 28) / (pw * 0.776);
  /** Where the reciter is on the page, if it's set. */
  const currentWord = () => {
    const k = lights.current;
    if (!k) return null;
    const [s, a] = k.split(":").map(Number);
    return arts.get(keyOf(pageOf(index(s, a)), false))?.art.lay.words.get(k) ?? null;
  };
  let pan: { base: number; dx: number } | null = null;
  let pointer: { x: number; y: number } | null = null;

  const norm = (p: number) => { p = clamp(p, 1, last()); return p - ((p + 1) % 2); };
  const thickness = (pagesOnSide: number) => Math.max(1.5, (pagesOnSide / PAGES) * pw * 0.065);

  function edges() {
    root.setAttribute("aria-label", AR ? `مصحف مفتوح على الصفحتين ${arabicDigits(at)} و${arabicDigits(at + 1)}. استخدم الأسهم لتقليب الصفحات.` : `A mushaf open at pages ${at} and ${at + 1}. Use the arrow keys to turn the pages.`);
  }

  // ------------------------------------------------------------------------------------------- Turning
  /** One leaf turning from spread `from` to spread `to`. Forward, the left page turns over to the right. */
  let stacked = 0; // leaves in the air stack upward in the order they lift
  // Which leaf (by launch order) last set each resting page. A leaf landing after a later-launched one already set
  // that side (a quick leaf overtook it, or the riffle turned back) leaves it be.
  let launches = 0;
  const setBy = { l: 0, r: 0 };
  function leaf(from: number, to: number, dir: 1 | -1, lo: boolean, start: number, dur: number, whip: number): Leaf {
    if (!leaves.length) stacked = 0;
    let seq = 0;
    const l: Leaf = {
      front: dir > 0 ? from + 1 : from, back: dir > 0 ? to : to + 1, mirror: dir < 0, lo,
      start, dur, whip, lift: 0.5 + stacked++ * 0.22, launched: false,
      launch() {
        seq = ++launches;
        head = to;
        if (dir > 0) { baseL = to + 1; setBy.l = seq; } else { baseR = to; setBy.r = seq; }
      },
      land() {
        const side = dir > 0 ? "r" : "l";
        if (seq < setBy[side]) return;
        setBy[side] = seq;
        if (dir > 0) baseR = to; else baseL = to + 1;
        at = to;
        edges();
        api.onTurn?.(to);
      },
      done() {},
    };
    leaves.push(l);
    for (const p of [l.front, l.back, dir > 0 ? to + 1 : to]) prepare(p, lo);
    wake();
    return l;
  }

  function seek(p: number): Promise<void> {
    goal = norm(p);
    const arrived = new Promise<void>((r) => waiters.push(r));
    if (!running) void drive();
    wake();
    return arrived;
  }

  const frameDone = () => new Promise(requestAnimationFrame);
  let head = 1; // the spread the book will show once the leaves already in the air have landed
  async function drive() {
    running = true;
    while (goal !== head && !leaves.some((l) => l.held || l.settle)) {
      const target = goal, origin = head, d = Math.abs(target - origin) / 2, dir = target > origin ? 1 : -1;
      if (reduced) { at = head = baseR = target; baseL = target + 1; edges(); api.onTurn?.(at); break; }
      // n leaves; leaf k lands k/n of the way along an ease-out: the far pages fly past, the last few settle.
      const n = d === 1 ? 1 : Math.min(d, Math.round(3 + Math.log2(d) * 1.8));
      if (n > 2) overview = true;
      const stops: number[] = [];
      for (let k = 1, prev = 0; k <= n; k++) {
        const x = Math.max(prev + 1, Math.min(Math.round(d * (1 - (1 - k / n) ** 2.3)), d - (n - k)));
        stops.push(origin + dir * 2 * x);
        prev = x;
      }
      // The first few leaves' pages are set before the thumb lets go; the rest are set while they fly.
      const pages = (k: number, f: number) => (dir > 0 ? [f + 1, stops[k], stops[k] + 1] : [f, stops[k] + 1, stops[k]]);
      for (let k = 0, f = origin; k < Math.min(n, 3); f = stops[k++]) for (const p of pages(k, f)) prepare(p, k < n - 2);
      // Then where it lands, sharp, well before it gets there.
      for (let k = Math.max(0, n - 2); k < n; k++) for (const p of pages(k, k ? stops[k - 1] : origin)) prepare(p, false);
      // A frame or two for the first leaf's pages (usually set already, at rest), a few more for a riffle's.
      for (let n0 = 0; n0 < (n === 1 ? 2 : 6) && pages(0, origin).some((p) => !ready(p, n > 2)); n0++) await frameDone();
      const mine: Leaf[] = [];
      let from = origin, t = performance.now() + (n === 1 ? 0 : 30);
      for (let k = 0; k < n; k++) {
        const q = n === 1 ? 1 : k / (n - 1);
        const dur = n === 1 ? 1000 : lerp(520, 950, q ** 1.3);
        mine.push(leaf(from, stops[k], dir as 1 | -1, k < n - 2, t, dur, n === 1 ? 0.95 : lerp(1.35, 1.0, q)));
        from = stops[k];
        t += lerp(45, 270, q ** 1.6);
      }
      // Until they land, unless the place moves: then the leaves still waiting are dropped, and the riffle is planned
      // again from where the ones in the air will leave the book.
      while (mine.some((l) => leaves.includes(l))) {
        await frameDone();
        if (goal !== target) {
          for (const l of mine) if (!l.launched && leaves.includes(l)) leaves.splice(leaves.indexOf(l), 1);
          break;
        }
      }
    }
    while (leaves.some((l) => !l.held && !l.settle)) await frameDone();
    running = false;
    if (at === goal) {
      if (mode !== "search") overview = false;
      const w = waiters; waiters = []; w.forEach((r) => r());
    }
    wake();
  }

  /** A page the reader turned (or put back) has landed: go on to where the book was asked to go, if anywhere. */
  function afterHand() {
    if (running) return;
    head = at;
    if (goal !== at && waiters.length) return void drive();
    goal = at;
    const w = waiters; waiters = []; w.forEach((r) => r());
  }

  /** A step as the reader means it: on a phone, to the facing page first, then over the leaf. */
  function step(dir: 1 | -1) {
    api.onUser?.();
    if (!wide) {
      if (dir > 0 && focus === "r") return void ((focus = "l"), wake());
      if (dir < 0 && focus === "l") return void ((focus = "r"), wake());
      const to = at + dir * 2;
      if (to < 1 || to > last()) return;
      focus = dir > 0 ? "r" : "l";
      return void seek(to);
    }
    void seek((running ? goal : at) + dir * 2);
  }

  // ------------------------------------------------------------------------------------------- The reader's hands
  let press: { x: number; y: number; id: number; t: number; world: [number, number] } | null = null;
  let held: Leaf | null = null, heldDir: 1 | -1 = 1, grab = { s: 0.8, yn: 0.8 };
  let lastX = 0, lastT = 0, speed = 0;

  const local = (e: PointerEvent) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top] as const; };
  const pageZ = () => Math.max(TL, TR);

  /** Where a held leaf's grabbed point is, across the page, for a turn of u. */
  function grabbedX(u: number, bend: number, weight: (yn: number) => number, mirror: boolean): number {
    const ds = pw / NX, w = weight(grab.yn), g = (s: number, T: number) => gutter(s, T, pw);
    const [t0, t1] = mirror ? [TR, TL] : [TL, TR];
    let x = 0;
    for (let s = ds / 2; s < grab.s * pw; s += ds) x += Math.cos((1 - u) * g(s, t0) + u * (Math.PI - g(s, t1)) + bend * w * (s / pw) ** 1.6) * ds;
    return mirror ? x : -x;
  }

  root.addEventListener("pointerdown", (e) => {
    if (e.button > 0 || leaves.length || running || press) return;
    const [x, y] = local(e);
    press = { x: e.clientX, y: e.clientY, id: e.pointerId, t: performance.now(), world: book.unproject(x, y, pageZ()) };
    lastX = e.clientX; lastT = press.t; speed = 0;
  });
  root.addEventListener("pointermove", (e) => {
    const [x, y] = local(e);
    // A press let go off the canvas (no pointerup here) is over.
    if (press && press.id === e.pointerId && e.pointerType === "mouse" && !e.buttons && !held && !pan) press = null;
    if (!press) return hover(e, x, y);
    if (e.pointerId !== press.id) return; // one hand at a time
    const dx = e.clientX - press.x, nowT = performance.now();
    speed = (e.clientX - lastX) / Math.max(1, nowT - lastT); lastX = e.clientX; lastT = nowT;
    if (!held && !pan) {
      if (Math.abs(dx) < 8 || Math.abs(dx) < Math.abs(e.clientY - press.y)) return;
      if (running || leaves.length) return void (press = null); // the book is turning on its own
      const dir: 1 | -1 = dx > 0 ? 1 : -1;
      root.setPointerCapture(press.id);
      api.onUser?.();
      if (!wide && ((dir > 0 && focus === "r") || (dir < 0 && focus === "l"))) { pan = { base: cam.x, dx: 0 }; return; }
      const to = at + dir * 2;
      if (to < 1 || to > last()) return;
      heldDir = dir;
      const [wx, wy] = press.world;
      grab = { s: clamp((dir > 0 ? -wx : wx) / pw, 0.35, 1), yn: clamp((ph / 2 - wy) / ph, 0.05, 0.95) };
      held = leaf(at, to, dir, false, performance.now(), 1, 0);
      held.held = { u: 0, bend: 0, weight: (yn) => 0.5 + 0.9 * Math.exp(-((yn - grab.yn) ** 2) / 0.09) };
      held.launch(); held.launched = true;
    }
    if (pan) { pan.dx = dx; wake(); return; }
    if (held?.held) {
      // The grabbed point stays under the finger: solve the turn for it.
      const [wx] = book.unproject(x, y, pageZ());
      const h = held.held, mirror = heldDir < 0;
      let lo = 0, hi = 1;
      for (let i = 0; i < 18; i++) {
        const u = (lo + hi) / 2, bend = 0.75 * (1 - u) ** 1.3;
        const gx = grabbedX(u, bend, h.weight, mirror);
        (mirror ? gx > wx : gx < wx) ? (lo = u) : (hi = u);
      }
      h.u = (lo + hi) / 2; h.bend = 0.75 * (1 - h.u) ** 1.3;
      wake();
    }
  });
  const release = (e: PointerEvent) => {
    const p = press;
    if (!p || e.pointerId !== p.id) return;
    press = null;
    if (pan) {
      const moved = pan.dx / (pw * cam.zoom), flick = Math.abs(speed) > 0.45;
      if (Math.abs(moved) > 0.22 || flick) focus = focus === "r" ? "l" : "r";
      pan = null;
      return wake();
    }
    if (held?.held) {
      const l = held, h = l.held!, flick = Math.abs(speed) > 0.45 && Math.sign(speed) === heldDir;
      held = null;
      const complete = h.u > 0.5 || flick;
      l.held = undefined;
      l.settle = { u0: h.u, u1: complete ? 1 : 0, b0: h.bend, start: performance.now(), dur: complete ? 280 + 420 * (1 - h.u) : 260 + 300 * h.u, weight: h.weight };
      if (!complete) {
        // Put back: the page under it shows again when it lands back.
        const back = heldDir > 0 ? at + 1 : at;
        l.land = () => { if (heldDir > 0) baseL = back; else baseR = back; head = at; };
      } else if (!wide) focus = heldDir > 0 ? "r" : "l";
      return wake();
    }
    // A tap: on a wide stage the left page turns forward and the right back; on a phone, the side of the screen.
    if (Math.hypot(e.clientX - p.x, e.clientY - p.y) > 8 || e.type === "pointercancel") return;
    const [x] = local(e);
    step(wide ? (p.world[0] < 0 ? 1 : -1) : x < W / 2 ? 1 : -1);
  };
  root.addEventListener("pointerup", release);
  root.addEventListener("pointercancel", release);
  root.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    step(e.key === "ArrowLeft" ? 1 : -1); // Arabic reads right to left: the next page is to the left
  });

  // Hovering a word lights it faintly, and the book leans a little toward the pointer.
  function hover(e: PointerEvent, x: number, y: number) {
    if (e.pointerType !== "mouse" || reduced) return;
    pointer = { x: x / W - 0.5, y: (y - lift) / H - 0.5 };
    let found: string | null = null;
    if (!leaves.length) {
      const [wx, wy] = book.unproject(x, y, pageZ() * 0.7);
      const p = wx < 0 ? baseL : baseR, ux = (wx < 0 ? 1 + wx / pw : wx / pw) * PW, uy = ((ph / 2 - wy) / ph) * PH;
      const a = arts.get(`${p}:hi`);
      if (a && Math.abs(wx) <= pw) for (const w of a.art.lay.words.values()) if (!w.end && ux >= w.x0 && ux <= w.x1 && Math.abs(uy - (w.y - a.art.lay.u * 0.2)) < a.art.lay.u * 0.75) { found = w.k; break; }
    }
    root.style.cursor = found ? "pointer" : "";
    if (found !== lights.hover) { lights.hover = found; version++; }
    wake();
  }
  root.addEventListener("pointerleave", () => { pointer = null; if (lights.hover) { lights.hover = null; version++; } wake(); });

  // ------------------------------------------------------------------------------------------- Size
  function layout() {
    const r = root.getBoundingClientRect();
    W = r.width; H = r.height; // the stage's box: the book sits in it
    if (!W || !H) return;
    wide = W >= 620 && W > H * 0.9;
    pw = Math.floor(wide ? Math.min((W - 90) / 2, (H - 90) * RATIO) : Math.min(W - 34, (H - 50) * RATIO));
    ph = Math.round(pw / RATIO);
    book.pw = pw; book.ph = ph;
    const dpr = Math.min(devicePixelRatio || 1, 2);
    // The canvas reaches above the box, so a page standing up as it turns isn't cut off at the top.
    lift = Math.round(Math.min(pw * 0.6, 300));
    root.style.setProperty("--lift", `${lift}px`);
    book.resize(W, H + lift, dpr);
    // Sharp enough for the reading camera's zoom. Small changes in size keep the pages already set.
    const next = clamp((pw * dpr * 1.12 * (wide ? 1.45 : closeZoom())) / PW, 0.45, 1.3);
    if (next > scale * 1.1 || next < scale * 0.75) { scale = next; forget(false); }
    // The bare paper at both sizes, before a riffle needs it.
    if (pool.length) for (const { worker } of pool) worker.postMessage({ warm: [scale, scale * 0.42] });
    else idle(() => { paper(scale, false); paper(scale * 0.42, false); });
    TL = thickness(PAGES - at); TR = thickness(at);
    wake();
  }
  let resizeTimer = 0;
  new ResizeObserver(() => { clearTimeout(resizeTimer); resizeTimer = window.setTimeout(layout, 50); }).observe(root);
  let visible = true;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; wake(); }).observe(root);

  // ------------------------------------------------------------------------------------------- Frames
  let raf = 0, prevT = performance.now(), painted = false;
  const buffers: Float32Array[] = [], restKeys: string[] = [];
  function wake() { if (!raf && visible) raf = requestAnimationFrame(frame); }

  function frame(t: number) {
    raf = 0;
    now = t;
    const dt = Math.min(64, t - prevT); prevT = t;
    let busy = false;

    // Leaves: launch the due ones, pose them, land the finished ones.
    const poses: { pose: Pose; leaf: Leaf }[] = [];
    for (const l of [...leaves]) {
      if (!l.launched) { if (t < l.start) { busy = true; continue; } l.launched = true; l.launch(); }
      let u: number, bend: number, weight = LEADS;
      if (l.held) ({ u, bend, weight } = l.held);
      else if (l.settle) {
        const s = l.settle, q = clamp((t - s.start) / s.dur, 0, 1), e = easeOut(q);
        u = s.u0 + (s.u1 - s.u0) * e;
        bend = s.b0 * (1 - q) ** 2 - (s.u1 > s.u0 ? 0.28 * Math.sin(Math.PI * q) * (1 - s.u0) : 0);
        weight = s.weight;
        if (q >= 1) { l.land(); leaves.splice(leaves.indexOf(l), 1); l.done(); afterHand(); continue; }
      } else {
        const q = clamp((t - l.start) / l.dur, 0, 1);
        u = TURN(q);
        bend = l.whip * Math.sin(2 * Math.PI * q ** 0.85) * (1 - q * 0.2);
        if (q >= 1) { l.land(); leaves.splice(leaves.indexOf(l), 1); l.done(); continue; }
      }
      const [t0, t1] = l.mirror ? [TR, TL] : [TL, TR];
      poses.push({ leaf: l, pose: { u, bend, weight, p: 1.6, t0, t1, lift: l.lift, mirror: l.mirror } });
      busy = true;
    }

    // The blocks thicken and thin as pages cross the spine.
    const tl = thickness(PAGES - baseL + 1), tr = thickness(baseR);
    const kT = 1 - Math.exp(-dt / 140);
    TL += (tl - TL) * kT; TR += (tr - TR) * kT;
    if (Math.abs(tl - TL) + Math.abs(tr - TR) > 0.02) busy = true;
    else { TL = tl; TR = tr; }

    // Pages from the worker: into textures, two a frame.
    for (let n = 0; n < 2 && arrived.length; n++) { const [p, lo] = arrived.shift()!; texture(p, lo); }
    if (arrived.length) busy = true;
    // Pages a riffle is about to show (without a worker), a few milliseconds' worth a frame.
    for (let t0 = performance.now(), spent = 0; queue.length && spent < 4; ) {
      const [p, lo] = queue.shift()!;
      texture(p, lo);
      const took = performance.now() - t0 - spent;
      spent += took;
      if (spent + took > 6) break; // the next one would run the frame long
    }
    if (queue.length) busy = true;

    // The camera: frames the spread (or, on a phone, one page of it); pulls back to watch a search.
    const searching = mode === "search" || overview;
    let tx = 0, zoom = 1;
    if (!wide) {
      if (searching) zoom = Math.min(1, (W - 20) / (2 * pw + pw * 0.08));
      else tx = focus === "r" ? pw / 2 : -pw / 2;
      if (held?.held) tx = (heldDir > 0 ? -1 : 1) * (pw / 2) * (1 - 2 * held.held.u);
    } else if (searching) zoom = 0.93;
    let ty = 0;
    // Reading: in on the page being read, its current line kept in view. A wide stage leans in for a take; a phone
    // comes in whenever words are being followed (the example too), so the lines are large enough to read.
    // Turned on at a page's last word: the new page is read from its top, not where that word sat.
    const w = turnedFor ? null : currentWord();
    const leaning = !searching && !leaves.length && (wide ? readingOn : !!w || !!turnedFor);
    if (leaning) {
      // Wide: as large as the stage allows. Phone: line by line across the screen, the current one a little above
      // the middle, so more of what comes next shows than of what went before.
      zoom = wide ? Math.max(1, Math.min(1.6, (1.32 * H) / ph, (0.7 * W) / pw)) : closeZoom();
      tx = focus === "r" ? pw / 2 : -pw / 2;
      const room = Math.max(0, ph / 2 + 28 - H / (2 * zoom));
      ty = w ? clamp(ph / 2 - (w.y / PH) * ph - (wide ? 0 : (0.12 * H) / zoom), -room, room) : room;
    }
    root.classList.toggle("leaning", leaning);
    const tilt = (leaning ? (wide ? 0.1 : 0.04) : wide ? 0.22 : 0.12) + (searching ? 0.09 : 0) + (pointer ? pointer.y * 0.04 : 0);
    const yaw = pointer ? pointer.x * -0.05 : 0;
    const kc = reduced ? 1 : 1 - Math.exp(-dt / (searching ? 420 : 300));
    if (pan) cam.x = clamp(pan.base - pan.dx / cam.zoom, -pw / 2, pw / 2);
    else cam.x += (tx - cam.x) * kc;
    cam.zoom += (zoom - cam.zoom) * kc;
    cam.y += (ty - cam.y) * (reduced ? 1 : 1 - Math.exp(-dt / 520)); // lines go by slower than pages
    cam.tilt += (tilt - cam.tilt) * kc;
    cam.yaw += (yaw - cam.yaw) * kc;
    if (Math.abs(tx - cam.x) > 0.3 || Math.abs(ty - cam.y) > 0.3 || Math.abs(zoom - cam.zoom) > 0.001 || Math.abs(tilt - cam.tilt) > 0.0005 || Math.abs(yaw - cam.yaw) > 0.0005) busy = true;

    // While Tilawa listens for a place, the next page's corner lifts, ready to turn.
    const peel = mode === "search" && !leaves.length && !reduced ? 0.16 + 0.1 * Math.sin(t / 480) : 0;
    if (peel) busy = true;

    const sheets: SheetDraw[] = [];
    let b = 0;
    const geom = (pose: Pose) => sheet((buffers[b] = buffers[b] ?? new Float32Array((NX + 1) * (NY + 1) * 8), buffers[b++]), pose, pw, ph);
    const blank = (tex: WebGLTexture | null) => tex as WebGLTexture;
    // A resting page lying flat keeps its geometry (and its buffer on the GPU) until the block under it changes.
    const rest = (mirror: boolean, page: number, T: number, bend = 0) => {
      const key = bend ? "" : `${T}|${pw}x${ph}`, slot = b, fresh = !key || restKeys[slot] !== key;
      const data = fresh ? geom({ u: 0, bend, weight: bend ? (yn) => yn ** 6 : FLAT, p: 5, t0: T, t1: T, lift: 0, mirror }) : buffers[b++];
      restKeys[slot] = key;
      sheets.push({ data, fresh, mirror, front: blank(best(page)), back: null });
    };
    rest(false, baseL, TL, peel);
    rest(true, baseR, TR);
    if (!leaves.length) {
      prepare(baseL, false); prepare(baseR, false);
      // At rest, the spreads either side, so a turn by hand starts at once.
      if (!running) for (const p of [at + 2, at + 3, at - 2, at - 1]) prepare(p, false);
    }
    for (const { leaf: l, pose } of poses) sheets.push({ data: geom(pose), fresh: true, mirror: l.mirror, front: blank(texture(l.front, l.lo)), back: texture(l.back, l.lo) });
    for (const a of arts.values()) if (a.moving && a.used === t) busy = true;

    // The book stays centred in the box, below the headroom.
    book.render({ ...cam, y: cam.y + lift / 2 / cam.zoom }, sheets, TL, TR);
    if (!painted) { painted = true; stage.classList.add("mushaf-ready"); loadText(); }
    trim();
    if (busy || pan) wake();
  }

  // ------------------------------------------------------------------------------------------- The take's lights
  const bump = () => { version++; wake(); };
  function clear() {
    lights.said.clear(); lights.marks.clear(); lights.lits.clear(); lights.glows.clear();
    lights.current = lights.from = null;
    turnedFor = null;
    bump();
  }
  // Turning on at a page's last word. Until the reciter moves on, that word doesn't pull the book back.
  const END_TURN = 600;
  let endTimer = 0, turnedFor: string | null = null;
  /** Frames the page an ayah is on (on a phone), turning to it first if it's elsewhere. */
  function show(i: number): Promise<void> {
    const p = pageOf(i);
    focus = p % 2 ? "r" : "l";
    if (norm(p) === at && !running) { overview = mode === "search"; wake(); return Promise.resolve(); }
    return seek(p);
  }

  const api: Mushaf = {
    get total() { return total; },
    get names() { return AR ? meta.namesAr : meta.names; },
    index,
    survey() { mode = "rest"; overview = false; clear(); },
    search(candidates) {
      if (mode === "lock") clear();
      mode = "search";
      wake();
      if (candidates.length) void seek(pageOf(candidates[0]));
    },
    lock(i) {
      const first = mode !== "lock";
      mode = "lock";
      const arrived = show(i);
      if (first) void arrived.then(() => {
        if (mode !== "lock") return;
        overview = false;
        const [s, a] = ref(i);
        lights.glows.set(`${s}:${a}`, performance.now() + 250);
        bump();
      });
      return arrived;
    },
    progress() { wake(); },
    lit(indexes) {
      mode = "rest"; overview = false;
      lights.said.clear(); lights.current = lights.from = null;
      for (const i of indexes) { const [s, a] = ref(i); lights.lits.add(`${s}:${a}`); }
      bump();
      if (indexes.length) void show(indexes[0]);
    },
    follow(s, a, w) {
      const i = index(s, a), p = pageOf(i), k = `${s}:${a}:${w}`;
      if (k !== turnedFor && (norm(p) !== at || focus !== (p % 2 ? "r" : "l"))) void show(i);
      if (lights.current) lights.said.add(lights.current);
      for (let j = 0; j < w; j++) lights.said.add(`${s}:${a}:${j}`);
      if (k !== lights.current) {
        lights.from = lights.current; lights.current = k; lights.since = performance.now();
        // The page's last word: once it's under way, turn to the next page so the reciter can read on.
        clearTimeout(endTimer); turnedFor = null;
        if (p < last() && i === pageStart[p] - 1 && w === (wordsOf(i)?.length ?? 0) - 1)
          endTimer = setTimeout(() => { if (lights.current === k) { turnedFor = k; void show(i + 1); } }, END_TURN);
      }
      bump();
    },
    mark(s, a, w, on) {
      const k = `${s}:${a}:${w}`;
      on ? lights.marks.add(k) : lights.marks.delete(k);
      bump();
    },
    setText(text) {
      if (full) return;
      full = text;
      forget(true);
      wake();
    },
    preload(i) {
      const p = norm(pageOf(i));
      prepare(p, false); prepare(p + 1, false);
    },
    setBook(on) {
      if (on === bookOn) return;
      bookOn = on;
      if (!on) trAsked.clear();
      forget(false);
      wake();
    },
    setBookZoom(zoom) {
      if (zoom === bookZoom) return;
      bookZoom = zoom;
      if (!bookOn) return; // pages drawn without the book don't change
      forget(false);
      wake();
    },
    onTurn: null,
    onUser: null,
    reading(on) { readingOn = on; wake(); },
  };

  edges();
  layout();
  read(...(await book$));
  wake();
  return api;
}
