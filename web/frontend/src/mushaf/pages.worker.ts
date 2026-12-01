/**
 * Sets and draws mushaf pages off the main thread, so a riffle doesn't stutter while its pages are drawn. Replies with
 * the page's layout and bitmaps of the printed page (and, when asked, the bare page). A `warm` message draws the bare
 * paper at those scales ahead of the first page, without a reply. Replies `unsupported` where a worker can't draw text
 * (no OffscreenCanvas or no fonts in workers); the main thread draws pages itself then.
 */

import fontUrl from "@fontsource/amiri-quran/files/amiri-quran-arabic-400-normal.woff2?url";
import latinUrl from "@fontsource-variable/bricolage-grotesque/files/bricolage-grotesque-latin-standard-normal.woff2?url";
import latinExtUrl from "@fontsource-variable/bricolage-grotesque/files/bricolage-grotesque-latin-ext-standard-normal.woff2?url";
import { blank, FONT, LATIN, inkPage, layoutPage, type Ayah, type Printed } from "./page";

export type PageRequest = { id: number; page: number; ayahs: Ayah[] | null; head: [string, string]; printed: Printed | null; next: string; scale: number; bare: boolean; latinZoom: number };

const ready = (async () => {
  const fonts = (self as unknown as { fonts?: FontFaceSet }).fonts;
  if (typeof OffscreenCanvas === "undefined" || !fonts) throw new Error("unsupported");
  fonts.add(await new FontFace(FONT.replace(/"/g, ""), `url(${fontUrl})`).load());
  // The transliteration's Latin font, in the two subsets the page's CSS uses (ā, ḥ and ʿ are in the extended one). A worker
  // doesn't see the page's @font-face rules. If it fails to load the Latin falls back to a system font; the page still draws.
  const latin = LATIN.replace(/"/g, "");
  const subsets: [string, string][] = [
    [latinUrl, "U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD"],
    [latinExtUrl, "U+0100-02BA,U+02BD-02C5,U+02C7-02CC,U+02CE-02D7,U+02DD-02FF,U+0304,U+0308,U+0329,U+1D00-1DBF,U+1E00-1E9F,U+1EF2-1EFF,U+2020,U+20A0-20AB,U+20AD-20C0,U+2113,U+2C60-2C7F,U+A720-A7FF"],
  ];
  await Promise.all(subsets.map(async ([url, unicodeRange]) => {
    try { fonts.add(await new FontFace(latin, `url(${url})`, { weight: "200 800", unicodeRange }).load()); } catch { /* system font */ }
  }));
})();

self.onmessage = async (e: MessageEvent<PageRequest | { warm: number[] }>) => {
  try {
    await ready;
  } catch {
    return postMessage({ unsupported: true });
  }
  if ("warm" in e.data) return void e.data.warm.forEach((s) => blank(s, false));
  const { id, page, ayahs, head, printed, next, scale, bare, latinZoom } = e.data;
  const lay = layoutPage(page, ayahs, head, printed, next, latinZoom);
  const { base, inked } = inkPage(lay, scale);
  const out = { id, lay, inked: (inked as OffscreenCanvas).transferToImageBitmap(), base: bare ? (base as OffscreenCanvas).transferToImageBitmap() : null };
  postMessage(out, { transfer: out.base ? [out.inked, out.base] : [out.inked] });
};
