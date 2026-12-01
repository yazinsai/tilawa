import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { fileURLToPath } from "node:url";

/** One surah. Index i is ayah i + 1. Each ayah lists one string per display word. */
export type SurahTransliteration = {
  surah: number; // 1–114
  words: string[][]; // words[ayah - 1][displayWord]
};

export const DEFAULT_DB_PATH = fileURLToPath(new URL("../data/english-wbw-transliteration.db", import.meta.url));

/**
 * Ayahs where the source's rows don't match the display words (`splitDisplayWords`). Keyed "surah:ayah"; each value is the
 * ayah's full word list. The source file stays as QUL ships it, so these live in code.
 */
export const CORRECTIONS: Record<string, string[]> = {
  // The second "baʿdamā" is a duplicate, and "سَمِعَهُۥ" has no row.
  "2:181": ["faman", "baddalahu", "baʿdamā", "samiʿahu", "fa-innamā", "ith'muhu", "ʿalā", "alladhīna", "yubaddilūnahu", "inna", "l-laha", "samīʿun", "ʿalīmun"],
  // The second "baʿdamā" is a duplicate, and "يَنظُرُونَ" has no row.
  "8:6": ["yujādilūnaka", "fī", "l-ḥaqi", "baʿdamā", "tabayyana", "ka-annamā", "yusāqūna", "ilā", "l-mawti", "wahum", "yanẓurūna"],
  // "هَٰذَا" (word 7) has no row.
  "36:52": ["qālū", "yāwaylanā", "man", "baʿathanā", "min", "marqadinā", "hādhā", "ma", "wa'ada", "l-raḥmānu", "waṣadaqa", "al-mur'saluna"],
  // "il yāsīna" is one row, and the screen shows two words.
  "37:130": ["salāmun", "ʿalā", "il", "yāsīna"],
};

const dbs = new Map<string, DatabaseSync>();

function open(path: string): DatabaseSync {
  let db = dbs.get(path);
  if (!db) {
    db = new DatabaseSync(path, { readOnly: true });
    dbs.set(path, db);
  }
  return db;
}

/** One surah's transliteration as display words, or null when `surah` is not 1–114. */
export function getSurahTransliteration(surah: number, dbPath: string = DEFAULT_DB_PATH): SurahTransliteration | null {
  if (!Number.isInteger(surah) || surah < 1 || surah > 114) return null;
  const rows = open(dbPath)
    .prepare("SELECT ayah_number AS ayah, text FROM word_transliteration WHERE surah_number = ? ORDER BY ayah_number, CAST(word_number AS INTEGER)")
    .all(surah) as { ayah: number; text: string }[];
  const words: string[][] = [];
  for (const r of rows) (words[r.ayah - 1] ??= []).push(r.text);
  return { surah, words: words.map((w, i) => CORRECTIONS[`${surah}:${i + 1}`] ?? w) };
}

let etag: string | undefined;

/** A strong ETag from the database file's hash, computed once. */
function dbEtag(): string {
  etag ??= `"${createHash("sha256").update(readFileSync(DEFAULT_DB_PATH)).digest("hex").slice(0, 32)}"`;
  return etag;
}

export type TransliterationReply = { status: 200 | 304 | 404; headers: Record<string, string>; body: string };

/** The answer to `GET /api/transliteration/:surah`, shared by the app and the Vite dev server. */
export function transliterationReply(surahParam: string, ifNoneMatch?: string | null): TransliterationReply {
  const data = /^\d+$/.test(surahParam) ? getSurahTransliteration(Number(surahParam)) : null;
  if (!data) return { status: 404, headers: { "Content-Type": "text/plain; charset=utf-8" }, body: "Not found" };
  const headers = { "Cache-Control": "public, max-age=86400", ETag: dbEtag() };
  const tags = (ifNoneMatch ?? "").split(",").map((t) => t.trim().replace(/^W\//, ""));
  if (tags.includes(headers.ETag) || tags.includes("*")) return { status: 304, headers, body: "" };
  return { status: 200, headers: { ...headers, "Content-Type": "application/json; charset=utf-8" }, body: JSON.stringify(data) };
}
