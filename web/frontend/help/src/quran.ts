// Display text by surah/ayah from the site's public quran.json (display only; the engine has its own reference).
export interface Ayah {
  surah: number;
  ayah: number;
  text: string;
  /** Displayed words (leading non-Fatiha/Tawba basmalas and ۞ stripped; pause marks stay on their word). Map engine word refs with {@link displayIndex}. */
  words: string[];
}

export interface Surah {
  number: number;
  nameAr: string;
  nameEn: string;
  ayahs: number;
}

export interface QuranText {
  ayah(surah: number, ayah: number): Ayah | null;
  surahs: Surah[];
}

interface Row {
  surah: number;
  ayah: number;
  text_uthmani: string;
  surah_name: string;
  surah_name_en: string;
}

const LETTER = /[\u0621-\u064A\u066E-\u06D3\u06FA-\u06FF]/;
const RUB_EL_HIZB = "\u06DE";
const BISMILLAH_WORDS = 4;

/** Splits on spaces, drops ۞, glues stand-alone pause marks onto the preceding word, and strips the prefixed basmala on opening ayahs. */
export function splitWords(text: string, surah = 0, ayah = 0): string[] {
  const words: string[] = [];
  for (const tok of text.replace(/\uFEFF/g, "").trim().split(/\s+/)) {
    if (!tok || tok === RUB_EL_HIZB) continue;
    if (!LETTER.test(tok) && words.length) words[words.length - 1] += ` ${tok}`;
    else words.push(tok);
  }
  // quran.json prefixes the basmala to the first ayah of every surah except 1 and 9; ref-v6-45 does not.
  if (ayah === 1 && surah !== 1 && surah !== 9 && words.length > BISMILLAH_WORDS) return words.slice(BISMILLAH_WORDS);
  return words;
}

// Engine ref-v6-45 splits بَعْدَمَا into two tokens at these three positions where text_uthmani has one word.
const MERGED: Record<string, number> = { "2:181": 3, "8:6": 4, "13:37": 8 };

/** Maps a 1-based engine word ref to its 0-based index in `Ayah.words`. */
export function displayIndex(surah: number, ayah: number, word: number): number {
  const merged = MERGED[`${surah}:${ayah}`];
  return merged !== undefined && word > merged ? word - 2 : word - 1;
}

export function indexQuran(rows: Row[]): QuranText {
  const byKey = new Map<string, Ayah>();
  const surahs: Surah[] = [];
  for (const r of rows) {
    const text = r.text_uthmani.replace(/^\uFEFF/, "");
    byKey.set(`${r.surah}:${r.ayah}`, { surah: r.surah, ayah: r.ayah, text, words: splitWords(text, r.surah, r.ayah) });
    const s = surahs[r.surah - 1];
    if (s) s.ayahs = Math.max(s.ayahs, r.ayah);
    else surahs[r.surah - 1] = { number: r.surah, nameAr: r.surah_name, nameEn: r.surah_name_en, ayahs: r.ayah };
  }
  return { ayah: (s, a) => byKey.get(`${s}:${a}`) ?? null, surahs: surahs.filter(Boolean) };
}

let loading: Promise<QuranText> | null = null;

export function loadQuran(url = "/quran.json"): Promise<QuranText> {
  loading ??= fetch(url)
    .then((r) => {
      if (!r.ok) throw new Error(`quran.json: HTTP ${r.status}`);
      return r.json() as Promise<Row[]>;
    })
    .then(indexQuran)
    .catch((e) => {
      loading = null;
      throw e;
    });
  return loading;
}
