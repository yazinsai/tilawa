// Builds the mushaf hero's data (?hero=mushaf). public/mushaf.json: where each of the 604 Madani pages and 30 juz
// start (Tanzil's metadata), how each page's 15 lines are set in the printed Madani mushaf (Quran.com's word
// positions for the King Fahd 1405 mushaf), and the text of the pages the idle example turns to, for the first paint.
// public/quran-text.txt: every ayah's Uthmani text, one a line in mushaf order, loaded when the page is idle (the
// 3 MB quran.json carries much more than the pages need). Run: node scripts/build-mushaf.mjs
import { readFileSync, writeFileSync } from "node:fs";

const SOURCE = "https://tanzil.net/res/text/metadata/quran-data.js";
// The places src/example.ts visits (and the opening spread). Pages within two spreads of each are included.
const VISITS = [[1, 1], [20, 25], [94, 5], [55, 2]];

const js = await (await fetch(SOURCE)).text();
const table = (name) => JSON.parse(js.match(new RegExp(`QuranData\\.${name} = (\\[[\\s\\S]*?\\n\\]);`))[1].replace(/\/\/.*$/gm, "").replace(/,\s*\]$/, "]").replace(/\[\],/, ""));
const field = JSON.parse(readFileSync("public/field.json", "utf8"));
const start = [0];
for (const n of field.ayahs) start.push(start.at(-1) + n);
const index = ([s, a]) => start[s - 1] + a - 1;

const pages = table("Page").filter((r) => r.length && r[0] <= 114).map(index);
const juz = table("Juz").filter((r) => r.length && r[0] <= 114).map(index);
if (pages.length !== 604 || juz.length !== 30) throw new Error(`unexpected table sizes ${pages.length} ${juz.length}`);

// Each page's lines: the code of the line's first token (ayah index × 256 + the word's position, or + 255 for the
// ayah's end marker), or 0 for a line without words (a surah's title, the basmala). See src/mushaf/page.ts.
const LINES = "https://api.quran.com/api/v4/verses/by_page/{page}?words=true&word_fields=line_number&per_page=50&mushaf=2";
async function printed(page) {
  const verses = [];
  for (let n = 1; ; n++) {
    const r = await fetch(`${LINES.replace("{page}", page)}&page=${n}`);
    if (!r.ok) throw new Error(`page ${page}: ${r.status}`);
    const d = await r.json();
    verses.push(...d.verses);
    if (!d.pagination.next_page) break;
  }
  const lines = Array(page <= 2 ? 8 : 15).fill(0);
  for (const v of verses) {
    const i = index(v.verse_key.split(":").map(Number));
    for (const w of v.words) if (!lines[w.line_number - 1]) lines[w.line_number - 1] = i * 256 + (w.char_type_name === "end" ? 255 : w.position);
  }
  return lines;
}
const lines = [];
for (let p = 1; p <= 604; p += 6) lines.push(...(await Promise.all([0, 1, 2, 3, 4, 5].filter((k) => p + k <= 604).map((k) => printed(p + k)))));

const pageOf = (i) => pages.findLastIndex((p) => p <= i) + 1;
const keep = new Set();
for (const v of VISITS) {
  const p = pageOf(index(v)), first = p - ((p + 1) % 2); // a spread is an odd page and the even one after it
  for (let q = first - 4; q <= first + 5; q++) if (q >= 1 && q <= 604) keep.add(q);
}
const verses = {}, quran = JSON.parse(readFileSync("public/quran.json", "utf8"));
writeFileSync("public/quran-text.txt", quran.map((v) => v.text_uthmani.replace(/\uFEFF/g, "")).join("\n"));
for (const v of quran)
  if (keep.has(pageOf(index([v.surah, v.ayah])))) verses[`${v.surah}:${v.ayah}`] = v.text_uthmani;

writeFileSync("public/mushaf.json", JSON.stringify({ source: SOURCE, lineSource: LINES, pages, juz, lines, verses }));
console.log(`${keep.size} pages, ${Object.keys(verses).length} ayahs`);
