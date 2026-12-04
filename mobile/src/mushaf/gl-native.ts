/**
 * The demo's WebGL book (web/frontend/src/mushaf/gl.ts) on expo-gl. Its renderer runs unchanged; only the page
 * uploads differ: expo-gl takes pixels as a typed array, not a canvas, and can't read a texture's parameters back.
 */

import type { ExpoWebGLRenderingContext } from 'expo-gl';
import { BookGL } from '@tilawa-web/mushaf/gl';
import type { SkiaCanvas } from './canvas';

/** What BookGL needs of its canvas: the context, and a size to set. */
class GLHost {
  width: number;
  height: number;
  constructor(readonly gl: ExpoWebGLRenderingContext) {
    this.width = gl.drawingBufferWidth;
    this.height = gl.drawingBufferHeight;
  }
  getContext() { return this.gl; }
}

export class NativeBookGL extends BookGL {
  private readonly mipmapped = new WeakSet<WebGLTexture>();
  readonly expo: ExpoWebGLRenderingContext;

  constructor(gl: ExpoWebGLRenderingContext) {
    super(new GLHost(gl) as unknown as HTMLCanvasElement);
    this.expo = gl;
  }

  override texture(src: TexImageSource, fast = false): WebGLTexture {
    const page = src as unknown as SkiaCanvas;
    const gl = this.gl;
    const tex = gl.createTexture();
    // No texture to be had (the GL context is gone, or out of memory): the page is tried again next frame.
    if (!tex) return null as unknown as WebGLTexture;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, page.width, page.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, page.pixels());
    if (!fast) { gl.generateMipmap(gl.TEXTURE_2D); this.mipmapped.add(tex); }
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, fast ? gl.LINEAR : gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  override patch(tex: WebGLTexture, pixels: ImageData, x: number, y: number) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    const bytes = new Uint8Array(pixels.data.buffer, pixels.data.byteOffset, pixels.data.byteLength);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, pixels.width, pixels.height, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
    if (this.mipmapped.has(tex)) gl.generateMipmap(gl.TEXTURE_2D);
  }

  /** Sizes the drawing buffer's viewport. expo-gl's buffer is the view's size in pixels: the dpr is fixed by it. */
  override resize(w: number, h: number, _dpr: number) {
    const host = this.canvas as unknown as GLHost;
    super.resize(w, h, this.expo.drawingBufferWidth / Math.max(1, w));
    host.width = this.expo.drawingBufferWidth;
    host.height = this.expo.drawingBufferHeight;
  }

  /** Shows the frame (expo-gl doesn't present on its own). */
  present() { this.expo.endFrameEXP(); }
}
