import { meta, mushafData } from '@/mushaf/data';

/** Surahs and juz for the index, from the demo's data (Tanzil's page and juz starts). */

export interface SurahInfo {
  number: number;
  name: string;
  nameAr: string;
  ayahs: number;
  /** The page it starts on. */
  page: number;
}

export interface JuzInfo {
  number: number;
  /** Where it starts. */
  surah: number;
  ayah: number;
  page: number;
}

export const PAGES = 604;

const surahStart: number[] = [];
const surahOf: number[] = [];
meta.ayahs.forEach((n, s) => {
  surahStart.push(surahOf.length);
  for (let a = 0; a < n; a++) surahOf.push(s);
});

/** Ayah index (0-based, in mushaf order). */
export const ayahIndex = (surah: number, ayah: number) => surahStart[surah - 1] + ayah - 1;
/** Surah and ayah (1-based) of an index. */
export const ayahRef = (i: number) => ({ surah: surahOf[i] + 1, ayah: i - surahStart[surahOf[i]] + 1 });

/** The page an ayah index is on. */
export function pageOfIndex(i: number): number {
  const ps = mushafData.pages;
  let lo = 0, hi = ps.length - 1;
  while (lo < hi) {
    const m = (lo + hi + 1) >> 1;
    if (ps[m] <= i) lo = m;
    else hi = m - 1;
  }
  return lo + 1;
}

export const surahs: SurahInfo[] = meta.ayahs.map((ayahs, s) => ({
  number: s + 1,
  name: meta.names[s],
  nameAr: meta.namesAr[s],
  ayahs,
  page: pageOfIndex(surahStart[s]),
}));

export const juzs: JuzInfo[] = mushafData.juz.map((i, j) => ({ number: j + 1, ...ayahRef(i), page: pageOfIndex(i) }));

/** The juz a page is in. */
export function juzOfPage(page: number): number {
  let j = 0;
  while (j + 1 < juzs.length && juzs[j + 1].page <= page) j++;
  return j + 1;
}

/** The surah at the top of a page. */
export function surahOfPage(page: number): SurahInfo {
  const i = mushafData.pages[page - 1];
  return surahs[surahOf[i]];
}

export const arabicDigits = (n: number) => String(n).replace(/\d/g, (d) => '٠١٢٣٤٥٦٧٨٩'[Number(d)]);
