import { Asset } from 'expo-asset';
import { File } from 'expo-file-system';
import { FONT } from '@/mushaf/page';
import mushafJson from '@tilawa-data/mushaf.json';
import fieldJson from '@tilawa-data/field.json';
import type { Data, Meta } from './book';
import { registerFont } from './canvas';

/** The demo's page plan (Tanzil page starts, juz starts, printed line starts) and surah names and lengths. */
export const mushafData = mushafJson as unknown as Data;
export const meta = fieldJson as unknown as Meta;

let text: Promise<string> | null = null;
/** The whole Uthmani text, one ayah a line (web/frontend/public/quran-text.txt, from Tanzil). */
export function quranText(): Promise<string> {
  return (text ??= (async () => {
    const [asset] = await Asset.loadAsync(require('@tilawa-data/quran-text.txt'));
    return new File(asset.localUri ?? asset.uri).text();
  })());
}

let fonts: Promise<void> | null = null;
/** Amiri Quran, for setting the pages (the same font the demo uses). */
export function pageFonts(): Promise<void> {
  return (fonts ??= (async () => {
    const [asset] = await Asset.loadAsync(require('@expo-google-fonts/amiri-quran/400Regular/AmiriQuran_400Regular.ttf'));
    await registerFont(FONT.replace(/"/g, ''), asset.localUri ?? asset.uri);
  })());
}

/** Everything the book needs before it opens, the whole text included: first pages set from part of it were set again. */
export async function loadBookData() {
  const [, textNow] = await Promise.all([pageFonts(), quranText()]);
  return { data: mushafData, meta, text: Promise.resolve(textNow), textNow };
}
