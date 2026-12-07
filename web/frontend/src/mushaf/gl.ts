/**
 * The book in WebGL2: sheets of paper that bend as they turn, the page blocks on either side, the cover and the
 * ribbon, lit by one soft key light with contact-hardening shadows (PCSS). World units are CSS pixels: the spine
 * runs along x = 0, y is up, z comes toward the viewer, and the cover's top is z = 0.
 */

export const NX = 48, NY = 18;
const VERTS = (NX + 1) * (NY + 1);

/** How a sheet lies: u turns it over the spine (0 on the left, 1 on the right). */
export interface Pose {
  u: number;
  /** Curl in radians at the free edge: positive leads (the edge lifted first), negative trails. */
  bend: number;
  /** Curl weight down the page (0 top, 1 bottom): which corner leads. */
  weight: (yn: number) => number;
  /** How near the free edge the curl sits (1 even, higher toward the edge). */
  p: number;
  /** Block thickness under the sheet where it starts (left) and where it lands (right). */
  t0: number;
  t1: number;
  /** Lifted off the block a little, so leaves in flight stack above the page beneath. */
  lift: number;
  /** Mirrored: the sheet starts on the right and turns to the left. */
  mirror: boolean;
}

export const FLAT = (_: number) => 1;

// ----------------------------------------------------------------------------------------------- Geometry
/**
 * The angle of a resting page's surface at distance s from the spine, on a block of thickness T: it rises steeply out
 * of the gutter, then bows gently over the page and falls a little toward the outer edge, as an open book's pages do.
 */
export const gutter = (s: number, T: number, pw: number) => {
  const lambda = pw * 0.11;
  return Math.atan((T / lambda) * Math.exp(-s / lambda)) + 0.07 * (1 - (2 * s) / pw) * Math.min(1, s / (pw * 0.15));
};

// The sheet's profile across and down the page, reused by every sheet() call.
const px = new Float32Array(VERTS), pz = new Float32Array(VERTS);

/** Positions and normals (interleaved with uv: 8 floats a vertex) of a sheet in this pose. */
export function sheet(out: Float32Array, pose: Pose, pw: number, ph: number): Float32Array {
  const ds = pw / NX, dir = pose.mirror ? 1 : -1;
  for (let j = 0; j <= NY; j++) {
    const yn = j / NY, w = pose.weight(yn);
    let x = 0, z = 0;
    px[j * (NX + 1)] = 0; pz[j * (NX + 1)] = 0;
    for (let i = 0; i < NX; i++) {
      const s = (i + 0.5) * ds, q = s / pw;
      const phi = (1 - pose.u) * gutter(s, pose.t0, pw) + pose.u * (Math.PI - gutter(s, pose.t1, pw)) + pose.bend * w * q ** pose.p;
      x += Math.cos(phi) * ds; z += Math.sin(phi) * ds;
      px[j * (NX + 1) + i + 1] = x; pz[j * (NX + 1) + i + 1] = z;
    }
  }
  const P = (i: number, j: number, k: number) => {
    const v = j * (NX + 1) + i;
    return k === 0 ? dir * px[v] : k === 1 ? ph / 2 - (j / NY) * ph : pz[v] + pose.lift;
  };
  const sign = pose.mirror ? -1 : 1;
  for (let j = 0; j <= NY; j++)
    for (let i = 0; i <= NX; i++) {
      const o = (j * (NX + 1) + i) * 8;
      const i0 = Math.max(0, i - 1), i1 = Math.min(NX, i + 1), j0 = Math.max(0, j - 1), j1 = Math.min(NY, j + 1);
      const ax = P(i1, j, 0) - P(i0, j, 0), ay = P(i1, j, 1) - P(i0, j, 1), az = P(i1, j, 2) - P(i0, j, 2);
      const bx = P(i, j1, 0) - P(i, j0, 0), by = P(i, j1, 1) - P(i, j0, 1), bz = P(i, j1, 2) - P(i, j0, 2);
      let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
      const n = Math.hypot(nx, ny, nz) * sign || 1;
      nx /= n; ny /= n; nz /= n;
      out[o] = P(i, j, 0); out[o + 1] = P(i, j, 1); out[o + 2] = P(i, j, 2);
      out[o + 3] = nx; out[o + 4] = ny; out[o + 5] = nz;
      out[o + 6] = i / NX; out[o + 7] = j / NY;
    }
  return out;
}

/** The height of the block's top surface at distance s from the spine. */
function blockTop(T: number, pw: number): number[] {
  const ds = pw / NX, h = [0];
  let z = 0;
  for (let i = 0; i < NX; i++) { z += Math.sin(gutter((i + 0.5) * ds, T, pw)) * ds; h.push(z); }
  return h;
}

/** The page block's visible sides (the outer edge and the bottom edge), for the side x sign. */
function block(T: number, side: 1 | -1, pw: number, ph: number): Float32Array {
  const h = blockTop(T, pw), ds = pw / NX, v: number[] = [];
  const quad = (a: number[], b: number[], c: number[], d: number[]) => v.push(...a, ...b, ...c, ...a, ...c, ...d);
  const vert = (x: number, y: number, z: number, n: [number, number, number], u: number, w: number) => [x, y, z, ...n, u, w];
  // Bottom edge (faces the viewer, who looks down at the book from a little in front).
  for (let i = 0; i < NX; i++) {
    const x0 = side * i * ds, x1 = side * (i + 1) * ds, y = -ph / 2;
    quad(vert(x0, y, 0, [0, -1, 0], 0, 0), vert(x1, y, 0, [0, -1, 0], 0, 0), vert(x1, y, h[i + 1], [0, -1, 0], 0, h[i + 1]), vert(x0, y, h[i], [0, -1, 0], 0, h[i]));
  }
  // Outer edge.
  const x = side * pw, H = h[NX];
  quad(vert(x, -ph / 2, 0, [side, 0, 0], 0, 0), vert(x, ph / 2, 0, [side, 0, 0], 0, 0), vert(x, ph / 2, H, [side, 0, 0], 0, H), vert(x, -ph / 2, H, [side, 0, 0], 0, H));
  // Top edge, for the shadow.
  quad(vert(0, ph / 2, 0, [0, 1, 0], 0, 0), vert(side * pw, ph / 2, 0, [0, 1, 0], 0, 0), vert(side * pw, ph / 2, H, [0, 1, 0], 0, H), vert(0, ph / 2, 0.1, [0, 1, 0], 0, 0));
  return new Float32Array(v);
}

function box(x0: number, x1: number, y0: number, y1: number, z0: number, z1: number): Float32Array {
  const v: number[] = [];
  const face = (n: [number, number, number], c: number[][]) => { for (const k of [0, 1, 2, 0, 2, 3]) v.push(...c[k], ...n, 0, 0); };
  face([0, 0, 1], [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]);
  face([0, -1, 0], [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]);
  face([1, 0, 0], [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]);
  face([-1, 0, 0], [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]]);
  face([0, 1, 0], [[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]]);
  return new Float32Array(v);
}

/** The ribbon: tucked into the gutter, its tail hanging out over the bottom edge of the book. */
function ribbon(TR: number, pw: number, ph: number, cover: number): Float32Array {
  const w = 10, n = 24, v: number[] = [];
  const h = blockTop(TR, pw)[1] * 0.5;
  const pts: [number, number, number][] = [];
  for (let k = 0; k <= n; k++) {
    const t = k / n, y = -ph / 2 + 26 - t * 82;
    const over = Math.max(0, -ph / 2 - y); // past the edge it falls away
    const z = y > -ph / 2 ? h : h - over * 0.9 - over * over * 0.012;
    pts.push([9 + t * 7, y, Math.max(z, -cover - 3)]);
  }
  for (let k = 0; k < n; k++) {
    const [a, b] = [pts[k], pts[k + 1]];
    const tx = b[0] - a[0], ty = b[1] - a[1], tz = b[2] - a[2];
    // Normal: across the ribbon (x) crossed with along it.
    let nx = 0 * tz - 0 * ty, ny = 0 * tx - 1 * tz, nz = 1 * ty - 0 * tx;
    const l = Math.hypot(nx, ny, nz) || 1; nx /= -l; ny /= -l; nz /= -l;
    const q = (p: number[], side: number, t: number) => [p[0] + side * w / 2, p[1], p[2], nx, ny, nz, side > 0 ? 1 : 0, t];
    const A = q(a, -1, k / n), B = q(a, 1, k / n), C = q(b, 1, (k + 1) / n), D = q(b, -1, (k + 1) / n);
    v.push(...A, ...B, ...C, ...A, ...C, ...D);
  }
  return new Float32Array(v);
}

// ----------------------------------------------------------------------------------------------- Matrices
type M = Float32Array<ArrayBuffer>;
const mul = (a: M, b: M): M => {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; }
  return o;
};
function lookAt(e: number[], t: number[], up: number[]): M {
  let zx = e[0] - t[0], zy = e[1] - t[1], zz = e[2] - t[2];
  let l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  l = Math.hypot(xx, xy, xz); xx /= l; xy /= l; xz /= l;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return new Float32Array([xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0, -(xx * e[0] + xy * e[1] + xz * e[2]), -(yx * e[0] + yy * e[1] + yz * e[2]), -(zx * e[0] + zy * e[1] + zz * e[2]), 1]);
}
function perspective(fovy: number, aspect: number, n: number, f: number): M {
  const t = 1 / Math.tan(fovy / 2);
  return new Float32Array([t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, (2 * f * n) / (n - f), 0]);
}
function ortho(l: number, r: number, b: number, t: number, n: number, f: number): M {
  return new Float32Array([2 / (r - l), 0, 0, 0, 0, 2 / (t - b), 0, 0, 0, 0, -2 / (f - n), 0, -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n), 1]);
}
function invert(m: M): M {
  const inv = new Float32Array(16);
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12, b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const d = 1 / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
  inv.set([
    (a11 * b11 - a12 * b10 + a13 * b09) * d, (a02 * b10 - a01 * b11 - a03 * b09) * d, (a31 * b05 - a32 * b04 + a33 * b03) * d, (a22 * b04 - a21 * b05 - a23 * b03) * d,
    (a12 * b08 - a10 * b11 - a13 * b07) * d, (a00 * b11 - a02 * b08 + a03 * b07) * d, (a32 * b02 - a30 * b05 - a33 * b01) * d, (a20 * b05 - a22 * b02 + a23 * b01) * d,
    (a10 * b10 - a11 * b08 + a13 * b06) * d, (a01 * b08 - a00 * b10 - a03 * b06) * d, (a30 * b04 - a31 * b02 + a33 * b00) * d, (a21 * b02 - a20 * b04 - a23 * b00) * d,
    (a11 * b07 - a10 * b09 - a12 * b06) * d, (a00 * b09 - a01 * b07 + a02 * b06) * d, (a31 * b01 - a30 * b03 - a32 * b00) * d, (a20 * b03 - a21 * b01 + a22 * b00) * d,
  ]);
  return inv;
}

// ----------------------------------------------------------------------------------------------- Shaders
const VS = `#version 300 es
in vec3 aPos; in vec3 aNorm; in vec2 aUV;
uniform mat4 uVP, uLight;
out vec3 vPos; out vec3 vNorm; out vec2 vUV; out vec4 vLS;
void main() { vPos = aPos; vNorm = aNorm; vUV = aUV; vLS = uLight * vec4(aPos, 1.0); gl_Position = uVP * vec4(aPos, 1.0); }`;

// The shadow pass also packs depth into a colour target: the soft-shadow blocker search reads that, so the depth
// texture is only ever sampled with comparison (one texture under two samplers is slow on ANGLE's Metal backend).
const FS_DEPTH = `#version 300 es
precision highp float; out vec4 o;
void main() { float z = gl_FragCoord.z; vec2 e = vec2(z, fract(z * 255.0)); e.x -= e.y / 255.0; o = vec4(e, 0.0, 1.0); }`;

const FS = `#version 300 es
precision highp float;
precision highp sampler2DShadow;
in vec3 vPos; in vec3 vNorm; in vec2 vUV; in vec4 vLS;
uniform sampler2D uFront, uBack, uDepth;
uniform sampler2DShadow uShadow;
uniform int uMode;
uniform bool uShadows, uReceive;
uniform float uMirror, uTexel, uRange, uWorldTexel;
uniform vec3 uL, uEye;
uniform vec2 uCover;
out vec4 o;

const vec2 DISK[16] = vec2[](vec2(-0.94,-0.40), vec2(0.95,-0.77), vec2(-0.09,-0.93), vec2(0.34,0.29), vec2(-0.92,0.46),
  vec2(-0.82,-0.09), vec2(0.97,0.20), vec2(0.18,-0.81), vec2(-0.29,-0.53), vec2(0.70,0.68), vec2(0.13,0.70), vec2(-0.45,0.88),
  vec2(0.53,-0.44), vec2(-0.66,-0.80), vec2(0.40,0.95), vec2(-0.40,0.18));

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}

// Soft shadows that harden where the shadow meets what casts it.
float shadow(vec3 n) {
  if (!uShadows || !uReceive) return 1.0;
  vec3 p = vLS.xyz / vLS.w * 0.5 + 0.5;
  if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) return 1.0;
  float bias = 0.0006 + 0.0012 * (1.0 - abs(dot(n, uL)));
  float rot = hash(gl_FragCoord.xy) * 6.2831;
  mat2 R = mat2(cos(rot), sin(rot), -sin(rot), cos(rot));
  float sum = 0.0, count = 0.0;
  // The blocker search uses the disk unturned, so the estimate (and the penumbra) varies smoothly across the page.
  for (int i = 0; i < 16; i += 2) {
    float d = dot(texture(uDepth, p.xy + DISK[i] * uTexel * 15.0).rg, vec2(1.0, 1.0 / 255.0));
    if (d < p.z - bias) { sum += d; count += 1.0; }
  }
  if (count < 0.5) return 1.0;
  float dz = (p.z - sum / count) * uRange;
  float radius = clamp(dz * 0.34 / uWorldTexel, 2.0, 24.0) * uTexel;
  float s = 0.0;
  // Hardware-filtered taps on a disk turned per pixel keep a wide penumbra smooth.
  for (int i = 0; i < 16; i++) s += texture(uShadow, vec3(p.xy + R * DISK[i] * radius, p.z - bias));
  return smoothstep(0.0, 1.0, s / 16.0);
}

float light(vec3 n, float sh) {
  float ndl = max(dot(n, uL), 0.0);
  return (0.7 * mix(0.9, 1.0, sh) + 0.3 * ndl * sh) / (0.7 + 0.3 * uL.z);
}

void main() {
  vec3 V = normalize(uEye - vPos);
  vec3 n = normalize(vNorm);
  if (uMode == 0 && !gl_FrontFacing) n = -n;
  if (uMode == 1 || uMode == 3) n = faceforward(n, -V, n);
  float sh = shadow(n);
  if (uMode == 0) {
    // Paper: front or back of the sheet, darker deep in the gutter.
    float uf = uMirror > 0.5 ? vUV.x : 1.0 - vUV.x;
    vec3 c = gl_FrontFacing ? texture(uFront, vec2(uf, vUV.y)).rgb : texture(uBack, vec2(1.0 - uf, vUV.y)).rgb;
    float ao = mix(0.78, 1.0, smoothstep(0.0, 0.09, vUV.x));
    // Paper lets a little light through when it stands against the light.
    float sheen = pow(max(dot(reflect(-uL, n), V), 0.0), 12.0) * 0.05;
    o = vec4(c * light(n, sh) * ao + sheen, 1.0);
  } else if (uMode == 1) {
    // The edges of the pages: fine lines, one a leaf.
    float lines = 0.5 + 0.5 * sin(vPos.z * 7.0 + noise(vPos.xy * 0.05) * 4.0);
    vec3 c = mix(vec3(0.93, 0.88, 0.76), vec3(0.80, 0.72, 0.55), lines * 0.45 + noise(vPos.xz * vec2(0.02, 2.0)) * 0.25);
    o = vec4(c * light(n, sh), 1.0);
  } else if (uMode == 2) {
    // The cover: cobalt cloth, with a gilt rule tooled near its edge.
    float grain = noise(vPos.xy * 1.3) * 0.5 + noise(vPos.xy * 0.18) * 0.5;
    vec3 c = vec3(0.07, 0.10, 0.50) * (0.85 + grain * 0.3);
    float edge = min(uCover.x - abs(vPos.x), uCover.y - abs(vPos.y));
    float rule = (1.0 - smoothstep(0.35, 0.9, abs(edge - 3.4))) * step(0.5, n.z);
    c = mix(c, vec3(0.80, 0.62, 0.28), rule);
    float spec = pow(max(dot(reflect(-uL, n), V), 0.0), 24.0) * (0.12 + rule * 0.6);
    o = vec4(c * light(n, sh) + spec, 1.0);
  } else if (uMode == 3) {
    // The ribbon: satin, with a swallowtail end.
    if (1.0 - vUV.y < 0.09 * (1.0 - abs(vUV.x * 2.0 - 1.0))) discard;
    float across = abs(vUV.x * 2.0 - 1.0);
    vec3 c = vec3(0.82, 0.38, 0.07) * (0.82 + 0.22 * (1.0 - across * across));
    float spec = pow(max(dot(reflect(-uL, n), V), 0.0), 30.0) * 0.35;
    o = vec4(c * light(n, sh) + spec, 1.0);
  } else {
    // The surface the book rests on is the stage itself: only shadow shows. The book's own is soft and falls away
    // from the light; a turning leaf's comes from the shadow map.
    vec2 q = vPos.xy - uL.xy / uL.z * 7.0;
    float d = max(abs(q.x) - uCover.x, abs(q.y) - uCover.y);
    float ground = (1.0 - smoothstep(-6.0, 32.0, d)) * 0.28 + (1.0 - smoothstep(-2.0, 8.0, d)) * 0.16;
    float a = (1.0 - sh) * 0.2 + ground;
    o = vec4(0.0, 0.01, 0.12, 1.0) * a;
  }
}`;

// ----------------------------------------------------------------------------------------------- The renderer
/** A sheet to draw: `fresh` when its data changed since it was last drawn (else its buffer is drawn as it is). */
export interface SheetDraw { data: Float32Array; fresh: boolean; mirror: boolean; front: WebGLTexture; back: WebGLTexture | null }
export interface Camera { x: number; y: number; zoom: number; tilt: number; yaw: number }

export class BookGL {
  readonly gl: WebGL2RenderingContext;
  private readonly prog: WebGLProgram;
  private readonly depthProg: WebGLProgram;
  private readonly sheetIndex: WebGLBuffer;
  private readonly buffers = new Map<Float32Array, { buf: WebGLBuffer; size: number }>();
  private readonly fixed = new Map<string, { key: string; data: Float32Array }>();
  private warmed = false;
  private readonly shadowTex: WebGLTexture;
  private readonly shadowColor: WebGLTexture;
  private readonly shadowFb: WebGLFramebuffer;
  private readonly cmpSampler: WebGLSampler;
  private readonly rawSampler: WebGLSampler;
  private readonly blank: WebGLTexture;
  private readonly aniso: number;
  // Textures with mipmaps, and those of them whose mipmaps are behind their pixels (patched while something moves).
  private readonly mipmapped = new WeakSet<WebGLTexture>();
  private readonly staleMip = new WeakSet<WebGLTexture>();
  private light = { key: "", vp: new Float32Array(16) };
  private u: Record<string, WebGLUniformLocation | null> = {};
  private du: Record<string, WebGLUniformLocation | null> = {};
  private W = 1; private H = 1; private dpr = 1;
  pw = 400; ph = 600;
  private vp = new Float32Array(16);
  private static readonly SHADOW = 1024;
  readonly L = (() => { const v = [-0.42, 0.52, 0.9], l = Math.hypot(...v); return v.map((x) => x / l); })();

  readonly canvas: HTMLCanvasElement;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: true, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL2 is not available");
    this.gl = gl;
    this.prog = this.program(VS, FS);
    this.depthProg = this.program(VS, FS_DEPTH);
    for (const n of ["uVP", "uLight", "uFront", "uBack", "uDepth", "uShadow", "uShadows", "uReceive", "uMode", "uMirror", "uTexel", "uRange", "uWorldTexel", "uL", "uEye", "uCover"]) this.u[n] = gl.getUniformLocation(this.prog, n);
    for (const n of ["uVP", "uLight"]) this.du[n] = gl.getUniformLocation(this.depthProg, n);
    const idx: number[] = [];
    for (let j = 0; j < NY; j++)
      for (let i = 0; i < NX; i++) {
        const a = j * (NX + 1) + i, b = a + 1, c = a + NX + 1, d = c + 1;
        idx.push(a, b, c, b, d, c);
      }
    this.sheetIndex = gl.createBuffer()!;
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.sheetIndex);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(idx), gl.STATIC_DRAW);

    const S = BookGL.SHADOW;
    this.shadowTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, S, S);
    this.shadowColor = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.shadowColor);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, S, S);
    this.shadowFb = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.shadowColor, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.cmpSampler = gl.createSampler()!;
    gl.samplerParameteri(this.cmpSampler, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    gl.samplerParameteri(this.cmpSampler, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
    for (const s of [this.cmpSampler]) { gl.samplerParameteri(s, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.samplerParameteri(s, gl.TEXTURE_MAG_FILTER, gl.LINEAR); }
    this.rawSampler = gl.createSampler()!;
    gl.samplerParameteri(this.rawSampler, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.samplerParameteri(this.rawSampler, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    for (const s of [this.cmpSampler, this.rawSampler]) { gl.samplerParameteri(s, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.samplerParameteri(s, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); }

    const ext = gl.getExtension("EXT_texture_filter_anisotropic");
    this.aniso = ext ? Math.min(8, gl.getParameter(ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT)) : 0;
    this.blank = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.blank);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([245, 237, 217, 255]));
  }

  private program(vs: string, fs: string): WebGLProgram {
    const gl = this.gl, p = gl.createProgram()!;
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
      gl.attachShader(p, s);
    }
    gl.bindAttribLocation(p, 0, "aPos"); gl.bindAttribLocation(p, 1, "aNorm"); gl.bindAttribLocation(p, 2, "aUV");
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) ?? "link");
    return p;
  }

  /** A texture from a page canvas. A page only seen in flight (fast) needs no mipmaps. */
  texture(src: TexImageSource, fast = false): WebGLTexture {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
    if (!fast) { gl.generateMipmap(gl.TEXTURE_2D); this.mipmapped.add(tex); }
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, fast ? gl.LINEAR : gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (this.aniso) gl.texParameterf(gl.TEXTURE_2D, 0x84fe, this.aniso);
    return tex;
  }

  /**
   * Uploads one region of a page (drawn on src, placed at x, y) into the page's texture. Its mipmaps are left behind
   * (sampled without them) until finalizeMip, so a moving cursor doesn't rebuild them every frame.
   */
  patch(tex: WebGLTexture, src: TexImageSource, x: number, y: number) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, gl.RGBA, gl.UNSIGNED_BYTE, src);
    if (!this.mipmapped.has(tex) || this.staleMip.has(tex)) return;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    this.staleMip.add(tex);
  }

  /** Brings a patched texture's mipmaps up to date, once what was moving on it has settled. */
  finalizeMip(tex: WebGLTexture) {
    if (!this.staleMip.delete(tex)) return;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  }

  drop(tex: WebGLTexture) {
    this.mipmapped.delete(tex); this.staleMip.delete(tex);
    this.gl.deleteTexture(tex);
  }

  resize(w: number, h: number, dpr: number) {
    this.W = w; this.H = h; this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(h * dpr);
  }

  private camera(c: Camera) {
    const D = Math.max(this.ph * 4.2, 2200); // a reading distance: depth shows without warping the page
    const fovy = 2 * Math.atan(this.H / c.zoom / 2 / D);
    const t = [c.x, c.y, 0];
    const eye = [c.x + Math.sin(c.yaw) * D * Math.cos(c.tilt), c.y - Math.sin(c.tilt) * D, Math.cos(c.yaw) * Math.cos(c.tilt) * D];
    this.vp = mul(perspective(fovy, this.W / this.H, D * 0.3, D * 2.5), lookAt(eye, t, [0, 1, 0]));
    return eye;
  }

  /** The point on the page plane (z) under a canvas pixel (CSS px from the top left). */
  unproject(cssX: number, cssY: number, z = 0): [number, number] {
    const inv = invert(this.vp);
    const nx = (cssX / this.W) * 2 - 1, ny = 1 - (cssY / this.H) * 2;
    const p = (w: number) => {
      const v = [nx, ny, w, 1], r = [0, 0, 0, 0];
      for (let i = 0; i < 4; i++) r[i] = inv[i] * v[0] + inv[4 + i] * v[1] + inv[8 + i] * v[2] + inv[12 + i] * v[3];
      return [r[0] / r[3], r[1] / r[3], r[2] / r[3]];
    };
    const a = p(-1), b = p(1), t = (z - a[2]) / (b[2] - a[2]);
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  }

  render(cam: Camera, sheets: SheetDraw[], TL: number, TR: number) {
    const gl = this.gl, pw = this.pw, ph = this.ph;
    const margin = Math.max(6, pw * 0.018), cover = Math.max(4, pw * 0.012);
    const eye = this.camera(cam);
    // The light looks at the book from its own direction, orthographically.
    const L = this.L, D = 3000;
    const ex = pw * 1.25 + 80, ey = ph * 0.62 + 80;
    if (this.light.key !== `${pw}x${ph}`) this.light = { key: `${pw}x${ph}`, vp: mul(ortho(-ex, ex, -ey, ey, D - 900, D + 900), lookAt([L[0] * D, L[1] * D, L[2] * D], [0, 0, 0], [0, 1, 0])) };
    const lightVP = this.light.vp;

    // The book's fixed parts, rebuilt only when their size or the blocks' thickness changes.
    const tl = Math.round(TL * 4) / 4, tr = Math.round(TR * 4) / 4;
    const fixed = (key: string, make: () => Float32Array) => {
      const c = this.fixed.get(key.split("|")[0]);
      if (c && c.key === key) return c.data;
      const old = c && this.buffers.get(c.data);
      if (old) { gl.deleteBuffer(old.buf); this.buffers.delete(c!.data); }
      const data = make();
      this.fixed.set(key.split("|")[0], { key, data });
      return data;
    };
    const size = `${pw}x${ph}`;
    type Mesh = { data: Float32Array; mode: number; indexed: boolean; fresh?: boolean; mirror?: boolean; front?: WebGLTexture; back?: WebGLTexture | null };
    const meshes: Mesh[] = [
      { data: fixed(`cover|${size}`, () => box(-pw - margin, pw + margin, -ph / 2 - margin, ph / 2 + margin, -cover, 0)), mode: 2, indexed: false },
      { data: fixed(`left|${size}|${tl}`, () => block(tl, -1, pw, ph)), mode: 1, indexed: false },
      { data: fixed(`right|${size}|${tr}`, () => block(tr, 1, pw, ph)), mode: 1, indexed: false },
      { data: fixed(`ribbon|${size}|${tr}`, () => ribbon(tr, pw, ph, cover)), mode: 3, indexed: false },
      ...sheets.map((s) => ({ data: s.data, mode: 0, indexed: true, fresh: s.fresh, mirror: s.mirror, front: s.front, back: s.back })),
    ];
    const ground: Mesh = { data: fixed(`ground|${size}`, () => box(-pw - 160, pw + 160, -ph / 2 - 160, ph / 2 + 160, -cover - 0.6, -cover - 0.5)), mode: 4, indexed: false };
    // Only a turning leaf casts a shadow worth a shadow map; at rest the pass (and its taps) are skipped.
    // meshes: cover, two blocks, ribbon, the two resting pages, then the leaves. The first frame also runs the
    // shadow pass (on the resting pages), so its shaders are ready before the first leaf lifts.
    const casters = this.warmed ? meshes.slice(6) : meshes.slice(4, 6);
    this.warmed = true;

    // One buffer per array: an array already uploaded this frame (or, unless it's fresh, ever) isn't sent again.
    const sent = new Set<Float32Array>();
    const bind = (m: { data: Float32Array; indexed: boolean; fresh?: boolean }) => {
      let b = this.buffers.get(m.data);
      if (!b) { b = { buf: gl.createBuffer()!, size: 0 }; this.buffers.set(m.data, b); }
      gl.bindBuffer(gl.ARRAY_BUFFER, b.buf);
      if ((m.fresh || !b.size) && !sent.has(m.data)) {
        if (b.size === m.data.byteLength) gl.bufferSubData(gl.ARRAY_BUFFER, 0, m.data);
        else { gl.bufferData(gl.ARRAY_BUFFER, m.data, gl.DYNAMIC_DRAW); b.size = m.data.byteLength; }
      }
      sent.add(m.data);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
      if (m.indexed) gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.sheetIndex);
    };
    const draw = (m: { data: Float32Array; indexed: boolean }) =>
      m.indexed ? gl.drawElements(gl.TRIANGLES, NX * NY * 6, gl.UNSIGNED_SHORT, 0) : gl.drawArrays(gl.TRIANGLES, 0, m.data.length / 8);

    // Shadow pass: the leaves in flight (sheets after the two resting pages).
    const S = BookGL.SHADOW;
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.disable(gl.BLEND);
    if (casters.length) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFb);
      gl.viewport(0, 0, S, S);
      gl.clearColor(1, 1, 1, 1);
      gl.clear(gl.DEPTH_BUFFER_BIT | gl.COLOR_BUFFER_BIT);
      gl.useProgram(this.depthProg);
      gl.uniformMatrix4fv(this.du.uVP, false, lightVP);
      for (const m of casters) { bind(m); draw(m); }
    }

    // Main pass.
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(this.u.uVP, false, this.vp);
    gl.uniformMatrix4fv(this.u.uLight, false, lightVP);
    gl.uniform3fv(this.u.uL, L);
    gl.uniform3fv(this.u.uEye, eye);
    gl.uniform2f(this.u.uCover, pw + margin, ph / 2 + margin);
    gl.uniform1f(this.u.uTexel, 1 / S);
    gl.uniform1i(this.u.uShadows, casters.length ? 1 : 0);
    gl.uniform1f(this.u.uRange, 1800);
    gl.uniform1f(this.u.uWorldTexel, (2 * ex) / S);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.shadowTex); gl.bindSampler(2, this.cmpSampler);
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.shadowColor); gl.bindSampler(3, this.rawSampler);
    gl.uniform1i(this.u.uFront, 0); gl.uniform1i(this.u.uBack, 1); gl.uniform1i(this.u.uShadow, 2); gl.uniform1i(this.u.uDepth, 3);

    // The shadow on the stage first, blended, without writing depth.
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
    gl.uniform1i(this.u.uMode, 4);
    bind(ground); draw(ground);
    gl.disable(gl.BLEND); gl.depthMask(true);
    // Nearest first, so the depth test spares the pages a leaf covers. Leaves move too fast to need shadows on them.
    const leaves = meshes.slice(6);
    for (const m of [...leaves.reverse(), ...meshes.slice(0, 6).reverse()]) {
      gl.uniform1i(this.u.uReceive, leaves.includes(m) ? 0 : 1);
      gl.uniform1i(this.u.uMode, m.mode);
      gl.uniform1f(this.u.uMirror, m.mirror ? 1 : 0);
      gl.frontFace(m.mirror ? gl.CW : gl.CCW);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, m.front ?? this.blank);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, m.back ?? this.blank);
      bind(m); draw(m);
    }
    void this.dpr;
  }
}
