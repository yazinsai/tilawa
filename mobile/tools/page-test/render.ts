// Sets and inks a few mushaf pages with page.ts through the Skia canvas shim, and writes them as PNGs, to compare
// with the demo's own pages in a browser (tools/oracle). Run: npm run page-test -- 3 50 582
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { registerFontBytes, type SkiaCanvas } from '../../src/mushaf/canvas';
import { splitDisplayWords } from '@tilawa-web/lib/quran-words';
import { inkPage, layoutPage, PageArt, FONT, type Ayah } from '@tilawa-web/mushaf/page';

const root = new URL('../../../../web/frontend/public/', import.meta.url);
const data = JSON.parse(readFileSync(new URL('mushaf.json', root), 'utf8'));
const meta = JSON.parse(readFileSync(new URL('field.json', root), 'utf8'));
const lines = readFileSync(new URL('quran-text.txt', root), 'utf8').split('\n');
registerFontBytes(FONT.replace(/"/g, ''), new Uint8Array(readFileSync(new URL('../../../node_modules/@expo-google-fonts/amiri-quran/400Regular/AmiriQuran_400Regular.ttf', import.meta.url))));

const surahStart: number[] = [], surahOf: number[] = [];
meta.ayahs.forEach((n: number, s: number) => { surahStart.push(surahOf.length); for (let a = 0; a < n; a++) surahOf.push(s); });
const pageStart = [...data.pages, surahOf.length];
const ref = (i: number) => [surahOf[i] + 1, i - surahStart[surahOf[i]] + 1] as const;

const out = new URL('./', import.meta.url);
mkdirSync(out, { recursive: true });
for (const p of process.argv.slice(2).map(Number)) {
  const ayahs: Ayah[] = [];
  for (let i = pageStart[p - 1]; i < pageStart[p]; i++) { const [s, a] = ref(i); ayahs.push({ surah: s, ayah: a, index: i, words: splitDisplayWords(lines[i], s, a), name: meta.namesAr[s - 1] }); }
  const i0 = pageStart[p - 1];
  const lay = layoutPage(p, ayahs, [`سورة ${meta.namesAr[surahOf[i0]]}`, 'الجزء ١'], data.lines?.[p - 1], meta.namesAr[surahOf[pageStart[p] - 1] + 1] ?? '');
  const t0 = performance.now();
  const { base, inked } = inkPage(lay, 0.8);
  const ms = performance.now() - t0;
  // Light the third word and mark the fifth, as a take would.
  const art = new PageArt(lay, 0.8, base, inked);
  const keys = [...lay.words.keys()];
  art.draw({ said: new Set(keys.slice(0, 2)), marks: new Set([keys[4]]), lits: new Set(), current: keys[2], from: null, since: -1e9, glows: new Map(), hover: null }, 0);
  const png = ((art.canvas ?? inked) as unknown as SkiaCanvas).image().encodeToBytes();
  writeFileSync(new URL(`page-${p}.png`, out), png);
  console.log(`page ${p}: ${lay.lines.length} lines, f=${lay.f.toFixed(1)}, inked in ${ms.toFixed(0)} ms`);
}
