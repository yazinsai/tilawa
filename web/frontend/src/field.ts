/**
 * The field: every ayah of the Quran drawn as a mark (length = its word count, right to left, in mushaf order,
 * alternating shade by surah). The demo drives it: candidates flash while Tilawa searches, and a lock dives the view
 * to that place. The example on the idle page and the live session use the same calls.
 */

import { AR } from "./i18n";

type Data = { names: string[]; namesAr: string[]; ayahs: number[]; words: number[] };

export interface Field {
  readonly total: number;
  /** Surah names in the page's language, by surah number - 1. */
  readonly names: string[];
  /** Ayah index (0-based, mushaf order) for a surah and ayah. */
  index(surah: number, ayah: number): number;
  /** The whole Quran, at rest. */
  survey(): void;
  /** Searching: flash these places. Call repeatedly while candidates arrive. */
  search(candidates: number[]): void;
  /** Found: dive to this place and stay there, dim, behind the verse. */
  lock(index: number): void;
  /** Loading: fill the field up to this fraction. */
  progress(fraction: number): void;
  /** At rest, with these places lit (where a take went). */
  lit(indexes: number[]): void;
}

const ZOOM = 9;
let dataPromise: Promise<Data> | null = null;
/** field.json, fetched once for the whole page (the mushaf hero reads it too). */
export const fetchFieldData = () => (dataPromise ??= fetch("/field.json").then((r) => r.json() as Promise<Data>));

export async function createField(canvas: HTMLCanvasElement, tip?: HTMLElement, INK = "#fcfbf7"): Promise<Field> {
  const data = await fetchFieldData();
  const words = data.words, names = AR ? data.namesAr : data.names;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const ctx = canvas.getContext("2d")!;
  const base = document.createElement("canvas");
  const box = canvas; // sized by CSS

  const cum: number[] = []; // words before each ayah
  const surahStart: number[] = []; // index of each surah's first ayah
  const surahOf: number[] = []; // surah (0-based) of each ayah
  let total = 0;
  data.ayahs.forEach((n, s) => {
    surahStart.push(surahOf.length);
    for (let a = 0; a < n; a++) surahOf.push(s);
  });
  for (const n of words) { cum.push(total); total += n; }

  let W = 0, H = 0, pitch = 6, unit = 1;
  let mode: "survey" | "search" | "lock" | "progress" | "lit" = "survey";
  let target = 0, zoom = 1, alpha = 1, flare = 0, fraction = 0, hover = -1;
  let litList: number[] = [];
  const flashes = new Map<number, number>();

  /** Segments (x, y, w) an ayah covers; rows run right to left and wrap. */
  function segments(i: number): [number, number, number][] {
    const out: [number, number, number][] = [];
    let pos = cum[i] * unit, left = words[i] * unit;
    while (left > 0.01) {
      const row = Math.floor(pos / W + 1e-6), x = pos - row * W, w = Math.min(left, W - x);
      out.push([W - x - w, row * pitch, w]);
      pos += w; left -= w;
    }
    return out;
  }

  function layout() {
    const dpr = Math.min(devicePixelRatio || 1, 3);
    W = box.clientWidth; H = box.clientHeight;
    if (!W || !H) return;
    pitch = W < 700 ? 4 : 6;
    unit = (W * Math.floor(H / pitch)) / total;
    for (const c of [canvas, base]) { c.width = W * dpr; c.height = H * dpr; }
    const b = base.getContext("2d")!;
    b.setTransform(dpr, 0, 0, dpr, 0, 0);
    b.fillStyle = INK;
    for (let i = 0; i < words.length; i++) {
      b.globalAlpha = surahOf[i] % 2 ? 0.34 : 0.62;
      for (const [x, y, w] of segments(i)) b.fillRect(x + 0.5, y, Math.max(w - 1, 0.6), pitch - 2);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function mark(i: number, a: number) {
    ctx.globalAlpha = a;
    for (const [x, y, w] of segments(i)) ctx.fillRect(x - 1, y - 1, w + 2, pitch);
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    if (!W) return;
    const [tx, ty, tw] = segments(target)[0];
    const ox = tx + tw / 2, oy = ty + pitch / 2;
    ctx.save();
    // Zoom about the target while easing it to the centre, clamped so the field always covers the stage.
    const k = (zoom - 1) / (ZOOM - 1);
    const clamp = (v: number, size: number) => Math.min(0, Math.max(size - size * zoom, v));
    ctx.translate(clamp(ox + (W / 2 - ox) * k - ox * zoom, W), clamp(oy + (H / 2 - oy) * k - oy * zoom, H));
    ctx.scale(zoom, zoom);
    ctx.globalAlpha = alpha;
    ctx.drawImage(base, 0, 0, W, H);
    if (mode === "progress" && fraction > 0) {
      // Fill in reading order: whole rows, then the current row from the right.
      const pos = fraction * total * unit, rows = Math.floor(pos / W), x = pos - rows * W;
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, W, rows * pitch);
      ctx.rect(W - x, rows * pitch, x, pitch);
      ctx.clip();
      ctx.globalAlpha = 1;
      ctx.drawImage(base, 0, 0, W, H);
      ctx.drawImage(base, 0, 0, W, H);
      ctx.restore();
    }
    ctx.fillStyle = INK;
    if (!reduced) for (const [i, s] of flashes) mark(i, Math.min(1, s * 1.2));
    if (mode === "lit") for (const i of litList) mark(i, 1);
    if (hover >= 0) mark(hover, 1);
    if (flare > 0.02) {
      mark(target, flare);
      ctx.globalAlpha = flare * 0.9;
      ctx.strokeStyle = INK;
      ctx.lineWidth = 1.5 / zoom;
      ctx.beginPath();
      ctx.arc(ox, oy, (10 + (1 - flare) * 26) / Math.sqrt(zoom), 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Locked, the field fades out: the verse's own words take over from the marks.
  const REST = { survey: 1, search: 0.5, lock: 0, progress: 0.3, lit: 0.42 } as const;
  let last = 0, visible = true;
  function frame(now: number) {
    requestAnimationFrame(frame);
    const dt = Math.min(now - last, 100);
    last = now;
    if (!visible) return;
    const k = reduced ? 1 : 1 - Math.exp(-dt / 170);
    zoom += ((mode === "lock" ? ZOOM : 1) - zoom) * k;
    alpha += (REST[mode] - alpha) * (reduced ? 1 : 1 - Math.exp(-dt / (mode === "lock" ? 330 : 170)));
    flare *= Math.exp(-dt / 220);
    for (const [i, s] of flashes) s < 0.04 ? flashes.delete(i) : flashes.set(i, s * Math.exp(-dt / 260));
    draw();
  }

  // Touch or hover a mark to see which ayah it is (only while the whole Quran is in view).
  function probe(ev: PointerEvent) {
    if (!tip || zoom > 1.05) return leave();
    const r = canvas.getBoundingClientRect();
    const x = ev.clientX - r.left, y = ev.clientY - r.top;
    const pos = (Math.floor(y / pitch) * W + (W - x)) / unit;
    let lo = 0, hi = words.length - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; cum[mid] <= pos ? (lo = mid) : (hi = mid - 1); }
    if (pos < 0 || pos >= total) return leave();
    hover = lo;
    const s = surahOf[lo];
    const ref = `${names[s]} ${s + 1}:${lo - surahStart[s] + 1}`;
    tip.textContent = AR ? `${ref}، ${words[lo]} كلمة` : `${ref}, ${words[lo]} ${words[lo] === 1 ? "word" : "words"}`;
    tip.hidden = false;
    tip.style.transform = `translate(${Math.max(8, Math.min(W - tip.offsetWidth - 8, x - tip.offsetWidth / 2))}px, ${Math.max(4, y - 44)}px)`;
  }
  function leave() { hover = -1; if (tip) tip.hidden = true; }
  canvas.addEventListener("pointermove", probe);
  canvas.addEventListener("pointerdown", probe);
  canvas.addEventListener("pointerleave", leave);
  canvas.addEventListener("pointercancel", leave);

  new ResizeObserver(layout).observe(box);
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(canvas);
  layout();
  requestAnimationFrame(frame);

  return {
    total,
    names,
    index: (surah, ayah) => Math.min(words.length - 1, (surahStart[surah - 1] ?? 0) + ayah - 1),
    survey() { mode = "survey"; },
    search(candidates) {
      mode = "search";
      for (const i of candidates) flashes.set(i, 1);
    },
    lock(i) {
      if (mode !== "lock") flare = 1;
      mode = "lock";
      target = i;
      leave();
    },
    progress(f) { mode = "progress"; fraction = f; },
    lit(indexes) {
      mode = "lit";
      litList = indexes;
      if (indexes.length) { target = indexes[0]; flare = 1; } // a ring marks the place
    },
  };
}
