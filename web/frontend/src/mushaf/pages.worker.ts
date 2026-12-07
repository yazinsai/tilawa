/**
 * Sets and draws mushaf pages off the main thread, so a riffle doesn't stutter while its pages are drawn. Replies with
 * the page's layout and bitmaps of the printed page (and, when asked, the bare page). A `warm` message draws the bare
 * paper at those scales ahead of the first page, without a reply. Replies `unsupported` where a worker can't draw text
 * (no OffscreenCanvas or no fonts in workers); the main thread draws pages itself then.
 */

import fontUrl from "@fontsource/amiri-quran/files/amiri-quran-arabic-400-normal.woff2?url";
import { blank, FONT, inkPage, layoutPage, type Ayah, type Printed } from "./page";

export type PageRequest = { id: number; page: number; ayahs: Ayah[] | null; head: [string, string]; printed: Printed | null; next: string; scale: number; bare: boolean };

const ready = (async () => {
  const fonts = (self as unknown as { fonts?: FontFaceSet }).fonts;
  if (typeof OffscreenCanvas === "undefined" || !fonts) throw new Error("unsupported");
  fonts.add(await new FontFace(FONT.replace(/"/g, ""), `url(${fontUrl})`).load());
})();

self.onmessage = async (e: MessageEvent<PageRequest | { warm: number[] }>) => {
  try {
    await ready;
  } catch {
    return postMessage({ unsupported: true });
  }
  if ("warm" in e.data) return void e.data.warm.forEach((s) => blank(s, false));
  const { id, page, ayahs, head, printed, next, scale, bare } = e.data;
  const lay = layoutPage(page, ayahs, head, printed, next);
  const { base, inked } = inkPage(lay, scale);
  const out = { id, lay, inked: (inked as OffscreenCanvas).transferToImageBitmap(), base: bare ? (base as OffscreenCanvas).transferToImageBitmap() : null };
  postMessage(out, { transfer: out.base ? [out.inked, out.base] : [out.inked] });
};
