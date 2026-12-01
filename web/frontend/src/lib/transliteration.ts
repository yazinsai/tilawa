/** The transliteration switch (saved in localStorage) and the per-surah lines the page fetches when it is on. */

/** A saved on/off choice: off until the reader turns it on, and blocked or failing storage reads as off. */
function switchOf(key: string) {
  let state: boolean | undefined;
  return {
    get(): boolean {
      if (state === undefined) {
        try {
          state = localStorage.getItem(key) === "1";
        } catch {
          state = false;
        }
      }
      return state;
    },
    /** Applies at once, and is saved when storage allows it. */
    set(on: boolean): void {
      state = on;
      try {
        localStorage.setItem(key, on ? "1" : "0");
      } catch {
        /* storage blocked: the choice lasts for this visit */
      }
    },
  };
}

const lines = switchOf("tilawa.transliteration");
const book = switchOf("tilawa.transliterationBook");

/** The Transliteration switch: word pairs on the field stage, the lyrics subtitle on the mushaf stage. */
export const isOn = lines.get;
export const setOn = lines.set;
/** The Transliteration book switch: each word's Latin drawn under it on the mushaf pages. Independent of the first. */
export const isBookOn = book.get;
export const setBookOn = book.set;

/** The book's text sizes: how much larger than the first size the Latin is set, by step (1 is the page as it always was). */
export const BOOK_SCALES = [1, 1.2, 1.4, 1.6, 1.8] as const;
export const BOOK_MAX_STEP = BOOK_SCALES.length;
const BOOK_SIZE_KEY = "tilawa.transliterationBookSize";
let bookStep: number | undefined;
const clampStep = (n: number) => (Number.isInteger(n) ? Math.min(BOOK_MAX_STEP, Math.max(1, n)) : 1);

/** The book's text size step, 1 to BOOK_MAX_STEP: 1 until the reader changes it; blocked or unreadable storage reads as 1. */
export function bookSize(): number {
  if (bookStep === undefined) {
    try {
      bookStep = clampStep(Number(localStorage.getItem(BOOK_SIZE_KEY) ?? 1));
    } catch {
      bookStep = 1;
    }
  }
  return bookStep;
}
/** Applies at once (kept within the bounds), and is saved when storage allows it. */
export function setBookSize(step: number): void {
  bookStep = clampStep(step);
  try {
    localStorage.setItem(BOOK_SIZE_KEY, String(bookStep));
  } catch {
    /* storage blocked: the choice lasts for this visit */
  }
}
/** How much larger than the first size the Latin is set at a step. */
export const bookScale = (step: number): number => BOOK_SCALES[clampStep(step) - 1];

const cache = new Map<number, Promise<string[][]>>();

/** One surah's lines, words[ayah - 1][displayWord]. Fetched once per visit; a failure is forgotten so the next call retries. */
export function surahWords(surah: number): Promise<string[][]> {
  let found = cache.get(surah);
  if (!found) {
    const request: Promise<string[][]> = fetch(`/api/transliteration/${surah}`).then(async (r) => {
      if (!r.ok) throw new Error(`transliteration ${surah}: HTTP ${r.status}`);
      return ((await r.json()) as { words: string[][] }).words;
    });
    found = request;
    cache.set(surah, request);
    request.catch(() => {
      if (cache.get(surah) === request) cache.delete(surah);
    });
  }
  return found;
}
