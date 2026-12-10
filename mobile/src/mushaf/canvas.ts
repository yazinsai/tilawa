/**
 * Enough of the browser's 2D canvas, drawn with Skia, for the demo's page setter (web/frontend/src/mushaf/page.ts) to
 * run unchanged on the phone. page.ts makes its canvases with `new OffscreenCanvas(w, h)` when there's no document;
 * installCanvas() puts this one there.
 *
 * Paths are kept in device pixels (each point goes through the transform as it's added, as in the browser), and drawn
 * under the transform current at fill or stroke time, so line widths scale with it. Text is shaped by Skia's
 * paragraph layout (HarfBuzz), which joins Arabic letters and places its marks; plain drawText would not.
 */

import {
  AlphaType, ClipOp, ColorType, FilterMode, MipmapMode, PaintStyle, Skia, StrokeCap, TextAlign, TextDirection, TileMode,
  type SkCanvas, type SkImage, type SkPaint, type SkParagraph, type SkPath, type SkShader, type SkSurface, type SkTypefaceFontProvider,
} from '@shopify/react-native-skia';

type M = [number, number, number, number, number, number]; // a b c d e f, as the browser's DOMMatrix
const ID: M = [1, 0, 0, 1, 0, 0];
const mul = (m: M, n: M): M => [
  m[0] * n[0] + m[2] * n[1], m[1] * n[0] + m[3] * n[1],
  m[0] * n[2] + m[2] * n[3], m[1] * n[2] + m[3] * n[3],
  m[0] * n[4] + m[2] * n[5] + m[4], m[1] * n[4] + m[3] * n[5] + m[5],
];
const inv = (m: M): M => {
  const d = m[0] * m[3] - m[1] * m[2];
  return [m[3] / d, -m[1] / d, -m[2] / d, m[0] / d, (m[2] * m[5] - m[3] * m[4]) / d, (m[1] * m[4] - m[0] * m[5]) / d];
};
const sk = (m: M) => [m[0], m[2], m[4], m[1], m[3], m[5], 0, 0, 1];

/**
 * Skia objects hold native memory the JS engine can't see, so it never hurries to collect them: a page lit word by
 * word would make thousands a minute and run the phone out of memory. Everything made for one draw is freed after it.
 */
type Native = { dispose?: () => void } | null | undefined;
const free = (...xs: Native[]) => { for (const x of xs) try { x?.dispose?.(); } catch { /* already gone */ } };

// ----------------------------------------------------------------------------------------------- Fonts
let fonts: SkTypefaceFontProvider | null = null;
/** Registers a font for `font = "<n>px <family>"`. Call (and await) before the first page is set. */
export async function registerFont(family: string, uri: string) {
  registerFontBytes(family, await Skia.Data.fromURI(uri));
}
export function registerFontBytes(family: string, data: Uint8Array | ReturnType<typeof Skia.Data.fromBytes>) {
  const face = Skia.Typeface.MakeFreeTypeFaceFromData(data instanceof Uint8Array ? Skia.Data.fromBytes(data) : data);
  if (!face) throw new Error(`Couldn't load the font ${family}`);
  fonts ??= Skia.TypefaceFontProvider.Make();
  fonts.registerFont(face, family);
}

const parseFont = (font: string) => {
  const m = /([\d.]+)px\s+(.+)$/.exec(font);
  return { size: m ? Number(m[1]) : 10, family: m ? m[2].replace(/["']/g, '').split(',')[0].trim() : 'serif' };
};

// Shaped text is kept: a page sets the same words again as it's lit.
// Skia tells the JS engine every paragraph (and builder) holds 1 MB, whatever its real size, and the engine counts that
// against its heap: 3000 of them ran it out of memory at launch. A few hundred still cover a page's words.
const MAX_SHAPED = 240;
const paragraphs = new Map<string, { p: SkParagraph; width: number; baseline: number }>();
function shaped(text: string, font: string, color: string) {
  const key = `${font}|${color}|${text}`;
  let s = paragraphs.get(key);
  if (s) {
    paragraphs.delete(key);
    paragraphs.set(key, s);
    return s;
  }
  const { size, family } = parseFont(font);
  const b = Skia.ParagraphBuilder.Make({ textDirection: TextDirection.RTL, textAlign: TextAlign.Left, maxLines: 1 }, fonts ?? undefined);
  b.pushStyle({ fontFamilies: [family], fontSize: size, color: Skia.Color(color) });
  b.addText(text);
  const p = b.build();
  free(b);
  p.layout(1e5);
  const width = p.getMaxIntrinsicWidth();
  p.layout(Math.ceil(width) + 2);
  s = { p, width, baseline: p.getLineMetrics()[0]?.baseline ?? size };
  paragraphs.set(key, s);
  if (paragraphs.size > MAX_SHAPED) {
    const oldest = paragraphs.keys().next().value!;
    free(paragraphs.get(oldest)?.p);
    paragraphs.delete(oldest);
  }
  return s;
}

// Widths alone (page.ts measures every word ahead of time): the paragraph goes at once, so measuring doesn't push
// the words a page is drawing out of the cache above, or keep 1 MB a word on the JS engine's books.
const widths = new Map<string, number>();
function measured(text: string, font: string) {
  const key = `${font}|${text}`;
  const hit = paragraphs.get(`${font}|#000|${text}`)?.width ?? widths.get(key);
  if (hit !== undefined) return hit;
  const { size, family } = parseFont(font);
  const b = Skia.ParagraphBuilder.Make({ textDirection: TextDirection.RTL, textAlign: TextAlign.Left, maxLines: 1 }, fonts ?? undefined);
  b.pushStyle({ fontFamilies: [family], fontSize: size, color: Skia.Color('#000') });
  b.addText(text);
  const p = b.build();
  p.layout(1e5);
  const width = p.getMaxIntrinsicWidth();
  free(p, b);
  widths.set(key, width);
  return width;
}

// ----------------------------------------------------------------------------------------------- Styles
class Gradient {
  stops: { at: number; color: string }[] = [];
  constructor(private readonly a: [number, number, number, number, number, number]) {}
  addColorStop(at: number, color: string) { this.stops.push({ at, color }); }
  shader(): SkShader {
    const [x0, y0, r0, x1, y1, r1] = this.a;
    return Skia.Shader.MakeTwoPointConicalGradient(
      { x: x0, y: y0 }, r0, { x: x1, y: y1 }, r1,
      this.stops.map((s) => Skia.Color(s.color)), this.stops.map((s) => s.at), TileMode.Clamp,
    );
  }
}
class Pattern {
  // The canvas, not a snapshot of it: a snapshot is freed when its canvas is drawn on again.
  constructor(private readonly src: SkiaCanvas) {}
  shader(): SkShader { return this.src.image().makeShaderOptions(TileMode.Repeat, TileMode.Repeat, FilterMode.Linear, MipmapMode.None); }
}
type Style = string | Gradient | Pattern;

export class ImageDataShim {
  readonly data: Uint8ClampedArray;
  constructor(readonly width: number, readonly height: number, data?: Uint8Array | Uint8ClampedArray) {
    this.data = data ? new Uint8ClampedArray(data.buffer, data.byteOffset, data.byteLength) : new Uint8ClampedArray(width * height * 4);
  }
}

type State = {
  m: M; fillStyle: Style; strokeStyle: Style; lineWidth: number; font: string; textAlign: string; globalAlpha: number;
  shadowColor: string; shadowBlur: number; shadowOffsetY: number; dash: number[]; lineCap: string;
};

// ----------------------------------------------------------------------------------------------- The canvas
export class SkiaCanvas {
  readonly surface: SkSurface;
  /** Bumps on every draw: a snapshot of this canvas is good until it changes. */
  version = 0;
  private snap: { v: number; image: SkImage } | null = null;
  private ctx: Context2D | null = null;
  constructor(readonly width: number, readonly height: number) {
    const s = Skia.Surface.Make(Math.max(1, width), Math.max(1, height));
    if (!s) throw new Error('Skia surface');
    this.surface = s;
  }
  getContext(_kind: '2d', _opts?: unknown): Context2D { return (this.ctx ??= new Context2D(this)); }
  private disposed = false;
  image(): SkImage {
    if (this.disposed) throw new Error('canvas used after dispose');
    if (!this.snap || this.snap.v !== this.version) {
      this.surface.flush();
      free(this.snap?.image);
      this.snap = { v: this.version, image: this.surface.makeImageSnapshot() };
    }
    return this.snap.image;
  }
  /** Frees the canvas's pixels now (a page the book has let go of), rather than whenever the JS engine collects it. */
  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    free(this.snap?.image, this.surface);
    this.snap = null;
  }
  /** RGBA bytes (not premultiplied), rows top first: what a GL texture upload wants. */
  pixels(x = 0, y = 0, w = this.width, h = this.height): Uint8Array {
    if (this.disposed) throw new Error('canvas used after dispose');
    this.surface.flush();
    const out = this.surface.getCanvas().readPixels(x, y, { width: w, height: h, colorType: ColorType.RGBA_8888, alphaType: AlphaType.Unpremul });
    if (!out) throw new Error('readPixels');
    return out as Uint8Array;
  }
}

export class Context2D {
  private readonly c: SkCanvas;
  private s: State = {
    m: ID, fillStyle: '#000', strokeStyle: '#000', lineWidth: 1, font: '10px serif', textAlign: 'start', globalAlpha: 1,
    shadowColor: 'rgba(0,0,0,0)', shadowBlur: 0, shadowOffsetY: 0, dash: [], lineCap: 'butt',
  };
  private stack: State[] = [];
  private path: SkPath = Skia.Path.Make();
  private open = false; // the path has a current point
  direction = 'rtl';
  textBaseline = 'alphabetic';

  constructor(readonly canvas: SkiaCanvas) { this.c = canvas.surface.getCanvas(); }

  // State
  get fillStyle() { return this.s.fillStyle; } set fillStyle(v: Style) { this.s.fillStyle = v; }
  get strokeStyle() { return this.s.strokeStyle; } set strokeStyle(v: Style) { this.s.strokeStyle = v; }
  get lineWidth() { return this.s.lineWidth; } set lineWidth(v: number) { this.s.lineWidth = v; }
  get font() { return this.s.font; } set font(v: string) { this.s.font = v; }
  get textAlign() { return this.s.textAlign; } set textAlign(v: string) { this.s.textAlign = v; }
  get globalAlpha() { return this.s.globalAlpha; } set globalAlpha(v: number) { this.s.globalAlpha = v; }
  get shadowColor() { return this.s.shadowColor; } set shadowColor(v: string) { this.s.shadowColor = v; }
  get shadowBlur() { return this.s.shadowBlur; } set shadowBlur(v: number) { this.s.shadowBlur = v; }
  get shadowOffsetY() { return this.s.shadowOffsetY; } set shadowOffsetY(v: number) { this.s.shadowOffsetY = v; }
  get lineCap() { return this.s.lineCap; } set lineCap(v: string) { this.s.lineCap = v; }
  setLineDash(d: number[]) { this.s.dash = d; }
  save() { this.stack.push({ ...this.s }); this.c.save(); }
  restore() { const s = this.stack.pop(); if (s) { this.s = s; this.c.restore(); } }

  // Transform
  scale(x: number, y: number) { this.s.m = mul(this.s.m, [x, 0, 0, y, 0, 0]); }
  translate(x: number, y: number) { this.s.m = mul(this.s.m, [1, 0, 0, 1, x, y]); }
  setTransform(a: number, b: number, c: number, d: number, e: number, f: number) { this.s.m = [a, b, c, d, e, f]; }

  // Paths (device pixels)
  private pt(x: number, y: number) { const m = this.s.m; return [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]] as const; }
  private add(user: SkPath) { user.transform(sk(this.s.m)); this.path.addPath(user); free(user); this.open = true; }
  beginPath() { free(this.path); this.path = Skia.Path.Make(); this.open = false; }
  moveTo(x: number, y: number) { const [a, b] = this.pt(x, y); this.path.moveTo(a, b); this.open = true; }
  lineTo(x: number, y: number) {
    const [a, b] = this.pt(x, y);
    // With no current point, the browser starts the path here (Skia would start it at 0, 0).
    if (!this.open) this.path.moveTo(a, b); else this.path.lineTo(a, b);
    this.open = true;
  }
  quadraticCurveTo(cx: number, cy: number, x: number, y: number) {
    const [a, b] = this.pt(cx, cy), [p, q] = this.pt(x, y);
    if (!this.open) this.path.moveTo(a, b);
    this.path.quadTo(a, b, p, q);
    this.open = true;
  }
  closePath() { this.path.close(); }
  rect(x: number, y: number, w: number, h: number) { this.add(Skia.Path.Make().addRect(Skia.XYWHRect(x, y, w, h))); }
  roundRect(x: number, y: number, w: number, h: number, r: number) {
    const rr = Math.max(0, Math.min(r, Math.abs(w) / 2, Math.abs(h) / 2));
    this.add(Skia.Path.Make().addRRect(Skia.RRectXY(Skia.XYWHRect(x, y, w, h), rr, rr)));
  }
  arc(x: number, y: number, r: number, a0: number, a1: number) {
    const p = Skia.Path.Make();
    const sweep = a1 - a0;
    if (Math.abs(sweep) >= Math.PI * 2 - 1e-6) p.addCircle(x, y, r);
    else p.addArc(Skia.XYWHRect(x - r, y - r, 2 * r, 2 * r), (a0 * 180) / Math.PI, (sweep * 180) / Math.PI);
    this.add(p);
  }

  // Painting
  /** Made for the draw in hand; freed once it's done (see free). */
  private temp: Native[] = [];
  private done() { free(...this.temp); this.temp.length = 0; }
  private paint(style: Style, stroke: boolean): SkPaint {
    const p = Skia.Paint();
    this.temp.push(p);
    p.setAntiAlias(true);
    if (typeof style === 'string') p.setColor(Skia.Color(style));
    else { const shader = style.shader(); this.temp.push(shader); p.setShader(shader); }
    p.setAlphaf((typeof style === 'string' ? Skia.Color(style)[3] : 1) * this.s.globalAlpha);
    if (stroke) {
      p.setStyle(PaintStyle.Stroke);
      p.setStrokeWidth(this.s.lineWidth);
      if (this.s.lineCap === 'round') p.setStrokeCap(StrokeCap.Round);
      if (this.s.dash.length) { const e = Skia.PathEffect.MakeDash(this.s.dash, 0); this.temp.push(e); p.setPathEffect(e); }
    }
    if (this.s.shadowBlur > 0 && Skia.Color(this.s.shadowColor)[3] > 0) {
      // Shadows are in device pixels, as in the browser; blur is twice the sigma.
      const sigma = this.s.shadowBlur / 2 / Math.hypot(this.s.m[0], this.s.m[1]);
      const dy = this.s.shadowOffsetY / Math.hypot(this.s.m[2], this.s.m[3]);
      const f = Skia.ImageFilter.MakeDropShadow(0, dy, sigma, sigma, Skia.Color(this.s.shadowColor));
      this.temp.push(f);
      p.setImageFilter(f);
    }
    return p;
  }
  /** Draws a device-pixel path under the current transform (so stroke widths, shaders and shadows follow it). */
  private drawDevice(path: SkPath, paint: SkPaint) {
    this.c.save();
    this.c.concat(sk(this.s.m));
    const user = path.copy().transform(sk(inv(this.s.m)));
    this.c.drawPath(user, paint);
    this.c.restore();
    free(user);
    this.done();
    this.canvas.version++;
  }
  fill() { this.drawDevice(this.path, this.paint(this.s.fillStyle, false)); }
  stroke() { this.drawDevice(this.path, this.paint(this.s.strokeStyle, true)); }
  clip() { this.c.clipPath(this.path, ClipOp.Intersect, true); }
  fillRect(x: number, y: number, w: number, h: number) {
    this.c.save(); this.c.concat(sk(this.s.m));
    this.c.drawRect(Skia.XYWHRect(x, y, w, h), this.paint(this.s.fillStyle, false));
    this.c.restore(); this.done(); this.canvas.version++;
  }
  strokeRect(x: number, y: number, w: number, h: number) {
    this.c.save(); this.c.concat(sk(this.s.m));
    this.c.drawRect(Skia.XYWHRect(x, y, w, h), this.paint(this.s.strokeStyle, true));
    this.c.restore(); this.done(); this.canvas.version++;
  }
  createRadialGradient(x0: number, y0: number, r0: number, x1: number, y1: number, r1: number) { return new Gradient([x0, y0, r0, x1, y1, r1]); }
  createPattern(src: SkiaCanvas, _repeat: string) { return new Pattern(src); }

  // Text: right-to-left, on the alphabetic baseline
  measureText(text: string) { return { width: measured(text, this.s.font) }; }
  fillText(text: string, x: number, y: number) {
    const color = typeof this.s.fillStyle === 'string' ? this.s.fillStyle : '#000';
    const { p, width, baseline } = shaped(text, this.s.font, color);
    const align = this.s.textAlign, rtl = this.direction === 'rtl';
    const right = align === 'right' || (align === 'start' && rtl) || (align === 'end' && !rtl);
    const left = align === 'center' ? x - width / 2 : right ? x - width : x;
    this.c.save();
    this.c.concat(sk(this.s.m));
    const alpha = this.s.globalAlpha;
    const lp = alpha < 1 ? Skia.Paint() : null;
    if (lp) { lp.setAlphaf(alpha); this.c.saveLayer(lp); }
    p.paint(this.c, left, y - baseline);
    if (lp) { this.c.restore(); free(lp); }
    this.c.restore();
    this.canvas.version++;
  }

  // Images and pixels (device pixels, ignoring the transform, as the browser does for putImageData)
  drawImage(src: SkiaCanvas, ...a: number[]) {
    const img = src.image();
    this.c.save(); this.c.concat(sk(this.s.m));
    const paint = Skia.Paint();
    paint.setAlphaf(this.s.globalAlpha);
    if (a.length === 2) this.c.drawImage(img, a[0], a[1], paint);
    else if (a.length === 4) this.c.drawImageRect(img, Skia.XYWHRect(0, 0, src.width, src.height), Skia.XYWHRect(a[0], a[1], a[2], a[3]), paint);
    else this.c.drawImageRect(img, Skia.XYWHRect(a[0], a[1], a[2], a[3]), Skia.XYWHRect(a[4], a[5], a[6], a[7]), paint);
    this.c.restore(); free(paint); this.canvas.version++;
  }
  createImageData(w: number, h: number) { return new ImageDataShim(w, h); }
  getImageData(x: number, y: number, w: number, h: number) { return new ImageDataShim(w, h, this.canvas.pixels(x, y, w, h)); }
  putImageData(img: ImageDataShim, x: number, y: number) {
    const bytes = new Uint8Array(img.data.buffer, img.data.byteOffset, img.data.byteLength);
    const data = Skia.Data.fromBytes(bytes);
    const image = Skia.Image.MakeImage(
      { width: img.width, height: img.height, colorType: ColorType.RGBA_8888, alphaType: AlphaType.Unpremul },
      data, img.width * 4,
    );
    if (!image) return free(data);
    this.c.save();
    // putImageData replaces pixels: clear the region, then draw them (src-over on transparent is a copy).
    this.c.clipRect(Skia.XYWHRect(x, y, img.width, img.height), ClipOp.Intersect, false);
    this.c.clear(Skia.Color('transparent'));
    this.c.drawImage(image, x, y);
    this.c.restore();
    free(image, data);
    this.canvas.version++;
  }
}

/** Frees a page canvas as soon as it's let go of (anything else passed in is left alone). */
export function disposeCanvas(c: unknown) { if (c instanceof SkiaCanvas) c.dispose(); }

/** page.ts makes its canvases with `new OffscreenCanvas(w, h)` where there's no document: this is that canvas. */
export function installCanvas() {
  (globalThis as unknown as { OffscreenCanvas: typeof SkiaCanvas }).OffscreenCanvas = SkiaCanvas;
}
installCanvas();

