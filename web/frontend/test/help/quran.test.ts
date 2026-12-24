import { readFileSync } from "node:fs";
import { describe, expect, test } from "vitest";
import { displayIndex, indexQuran, splitWords } from "../../help/src/quran";

type RawRow = { surah: number; ayah: number; text_uthmani: string; surah_name: string; surah_name_en: string };
type RefAyah = { s: number; a: number; w: string[] };
type PackedRef = { ayahs?: RefAyah[]; packedAyahs?: [number, number, number[], ...unknown[]][]; dict?: [string, ...unknown[]][] };

const rows = JSON.parse(readFileSync(new URL("../../public/quran.json", import.meta.url), "utf8")) as RawRow[];
const rawRef = JSON.parse(readFileSync(new URL("../../../../packages/tilawa-core/assets/ref-v6-45.json", import.meta.url), "utf8")) as PackedRef;
const refAyahs: RefAyah[] = rawRef.ayahs ?? (rawRef.packedAyahs ?? []).map((row) => ({
  s: row[0],
  a: row[1],
  w: row[2].map((idx) => rawRef.dict![idx][0]),
}));
const quran = indexQuran(rows);

describe("/help quran indexing", () => {
  test("glues pause marks onto their preceding word", () => {
    expect(splitWords("ذَٰلِكَ ٱلْكِتَٰبُ لَا رَيْبَ ۛ فِيهِ ۛ", 2, 2)).toEqual(["ذَٰلِكَ", "ٱلْكِتَٰبُ", "لَا", "رَيْبَ ۛ", "فِيهِ ۛ"]);
  });

  test("strips the prefixed basmala on opening ayahs except Al-Fatiha and At-Tawba", () => {
    expect(quran.ayah(1, 1)!.words).toHaveLength(4);
    expect(quran.ayah(2, 1)!.words).toEqual(["الٓمٓ"]);
    const raw = (s: number, a: number) => rows.find((r) => r.surah === s && r.ayah === a)!.text_uthmani.trim().split(/\s+/);
    expect(quran.ayah(9, 1)!.words[0]).toBe(raw(9, 1)[0]);
    expect(quran.ayah(36, 1)!.words).toEqual([raw(36, 1)[4]]);
  });

  test("drops the Rub el Hizb sign so it does not shift word indices", () => {
    const raw = rows.find((r) => r.surah === 2 && r.ayah === 26)!.text_uthmani.trim().split(/\s+/);
    expect(raw[0]).toBe("\u06DE");
    expect(quran.ayah(2, 26)!.words[0]).toBe(raw[1]);
  });

  test("maps merged ref words via displayIndex across all 6,236 ayahs", () => {
    expect(displayIndex(2, 181, 3)).toBe(2);
    expect(displayIndex(2, 181, 4)).toBe(2);
    expect(displayIndex(2, 181, 5)).toBe(3);
    expect(quran.ayah(2, 181)!.words[displayIndex(2, 181, 14)]).toBe("عَلِيمٌۭ");

    for (const entry of refAyahs) {
      const ayah = quran.ayah(entry.s, entry.a);
      expect(ayah, `${entry.s}:${entry.a}`).not.toBeNull();
      expect(displayIndex(entry.s, entry.a, entry.w.length), `${entry.s}:${entry.a}`).toBe(ayah!.words.length - 1);
    }
  });
});
