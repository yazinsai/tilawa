import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { expect, it } from "vitest";
import { splitDisplayWords, type QuranVerse } from "../src/lib/quran-words";
import { CORRECTIONS, DEFAULT_DB_PATH, getSurahTransliteration } from "../server/transliteration";

const verses = JSON.parse(readFileSync(new URL("../public/quran.json", import.meta.url), "utf8")) as QuranVerse[];
const display = (s: number, a: number) => splitDisplayWords(verses.find((v) => v.surah === s && v.ayah === a)!.text_uthmani, s, a);

const rawDb = new DatabaseSync(DEFAULT_DB_PATH, { readOnly: true });
const raw = (s: number, a: number) =>
  (
    rawDb
      .prepare("SELECT text FROM word_transliteration WHERE surah_number = ? AND ayah_number = ? ORDER BY CAST(word_number AS INTEGER)")
      .all(s, a) as { text: string }[]
  ).map((r) => r.text);

it("gives every ayah of every surah as many transliteration words as the page shows Arabic words", () => {
  const mismatches: string[] = [];
  let ayahs = 0;
  for (let s = 1; s <= 114; s++) {
    const { words } = getSurahTransliteration(s)!;
    words.forEach((w, i) => {
      ayahs++;
      const shown = display(s, i + 1).length;
      if (w.length !== shown) mismatches.push(`${s}:${i + 1} has ${w.length} transliteration words, the page shows ${shown}`);
    });
    expect(words.filter((w) => !w || w.some((x) => !x))).toEqual([]);
  }
  expect(ayahs).toBe(6236);
  expect(mismatches).toEqual([]);
});

it("corrects the four ayahs whose source rows differ from the display words", () => {
  expect(getSurahTransliteration(2)!.words[180]).toEqual(["faman", "baddalahu", "baʿdamā", "samiʿahu", "fa-innamā", "ith'muhu", "ʿalā", "alladhīna", "yubaddilūnahu", "inna", "l-laha", "samīʿun", "ʿalīmun"]);
  expect(getSurahTransliteration(8)!.words[5]).toEqual(["yujādilūnaka", "fī", "l-ḥaqi", "baʿdamā", "tabayyana", "ka-annamā", "yusāqūna", "ilā", "l-mawti", "wahum", "yanẓurūna"]);
  expect(getSurahTransliteration(36)!.words[51]).toEqual(["qālū", "yāwaylanā", "man", "baʿathanā", "min", "marqadinā", "hādhā", "ma", "wa'ada", "l-raḥmānu", "waṣadaqa", "al-mur'saluna"]);
  expect(getSurahTransliteration(37)!.words[129]).toEqual(["salāmun", "ʿalā", "il", "yāsīna"]);
});

it("still needs every correction: each differs from the source rows", () => {
  for (const key of Object.keys(CORRECTIONS)) {
    const [s, a] = key.split(":").map(Number);
    expect(getSurahTransliteration(s)!.words[a - 1], key).toEqual(CORRECTIONS[key]);
    expect(raw(s, a), `${key} no longer needs its correction`).not.toEqual(CORRECTIONS[key]);
  }
});

it("serves the right number of ayahs and rejects surahs outside 1–114", () => {
  expect(getSurahTransliteration(36)!.words).toHaveLength(83);
  expect(getSurahTransliteration(0)).toBeNull();
  expect(getSurahTransliteration(115)).toBeNull();
  expect(getSurahTransliteration(1)!.words[0]).toEqual(["bis'mi", "l-lahi", "l-raḥmāni", "l-raḥīmi"]);
});
