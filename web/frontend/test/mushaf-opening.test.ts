// The opening spread inlined in the bundle (src/mushaf/opening.ts) is pages 1 and 2 of the public data.
import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { OPENING } from "../src/mushaf/opening";

const json = (path: string) => JSON.parse(readFileSync(new URL(`../public/${path}`, import.meta.url), "utf8"));

test("opening.ts matches public/mushaf.json and public/field.json for pages 1 and 2", () => {
  const mushaf = json("mushaf.json"), field = json("field.json");
  const ayahs = mushaf.pages[2];
  expect(OPENING.data.pages).toEqual(mushaf.pages.slice(0, 2));
  expect(OPENING.data.juz).toEqual([mushaf.juz[0]]);
  expect(OPENING.data.lines).toEqual(mushaf.lines.slice(0, 2));
  expect(Object.entries(OPENING.data.verses)).toEqual(Object.entries(mushaf.verses).slice(0, ayahs));
  expect(OPENING.meta.ayahs.reduce((n, a) => n + a, 0)).toBe(ayahs);
  expect(OPENING.meta.namesAr).toEqual(field.namesAr.slice(0, 3));
  expect(OPENING.meta.names).toEqual(field.names.slice(0, 3));
});
