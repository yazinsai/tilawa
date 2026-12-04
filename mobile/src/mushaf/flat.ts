/**
 * Flat pages for plain reading: the same Madani pages the book shows (page.ts sets and inks them), as images to lay
 * on screen, with no 3D book around them.
 */
import { PixelRatio } from 'react-native';
import type { SkImage } from '@shopify/react-native-skia';
import { splitDisplayWords } from '@tilawa-web/lib/quran-words';
import { disposeCanvas, SkiaCanvas } from './canvas';
import { arabicDigits, inkPage, layoutPage, PW, PH, type Ayah } from './page';
import { loadBookData, meta, mushafData as data } from './data';

export { PW, PH };

// The text, by ayah index (as in book.ts).
const surahStart: number[] = [], surahOf: number[] = [];
meta.ayahs.forEach((n, s) => { surahStart.push(surahOf.length); for (let a = 0; a < n; a++) surahOf.push(s); });
const total = surahOf.length;
const pageStart = [...data.pages, total];
const lastAtOrBefore = (xs: number[], i: number) => { let lo = 0, hi = xs.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; xs[m] <= i ? (lo = m) : (hi = m - 1); } return lo; };
const ref = (i: number) => [surahOf[i] + 1, i - surahStart[surahOf[i]] + 1] as const;

let lines: string[] | null = null;
let ready: Promise<void> | null = null;
/** Fonts and the whole text, once. */
function prepare() {
  return (ready ??= (async () => {
    const { text } = await loadBookData();
    lines = (await text).split('\n');
  })());
}

function ayahsOf(p: number): Ayah[] {
  const out: Ayah[] = [];
  for (let i = pageStart[p - 1]; i < pageStart[p]; i++) {
    const [surah, ayah] = ref(i);
    const text = lines?.[i] ?? data.verses[`${surah}:${ayah}`] ?? '';
    out.push({ surah, ayah, index: i, words: splitDisplayWords(text, surah, ayah), name: meta.namesAr[surah - 1] });
  }
  return out;
}
const nextOf = (p: number) => meta.namesAr[surahOf[pageStart[p] - 1] + 1] ?? '';
const headOf = (p: number): [string, string] => {
  const i = pageStart[p - 1];
  return [`سورة ${meta.namesAr[surahOf[i]]}`, `الجزء ${arabicDigits(lastAtOrBefore(data.juz, i) + 1)}`];
};

/** Page p as an image `width` points wide (sharp at the screen's pixel density). Free it with image.dispose(). */
export async function flatPage(p: number, width: number): Promise<SkImage> {
  await prepare();
  const scale = (width * PixelRatio.get()) / PW;
  const lay = layoutPage(p, ayahsOf(p), headOf(p), data.lines?.[p - 1], nextOf(p));
  const { base, inked } = inkPage(lay, scale);
  const surface = (inked as unknown as SkiaCanvas).surface;
  surface.flush();
  const image = surface.makeImageSnapshot();
  disposeCanvas(base);
  disposeCanvas(inked);
  return image;
}
