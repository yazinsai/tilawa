/**
 * `pnpm --filter @tilawa/sdk listener-compare --out <dir>`: the raw greedy phonemes of the 1.0 full listener and of v6
 * Lite over the same everyayah recitations. No tracker, checker or verifier. Score with `tools/listener_compare/score.py`.
 */
import { execFileSync, fork } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import * as ort from "onnxruntime-node";
import { Fbank } from "../fbank.js";
import type { InferenceBackend, Tensor } from "../model.js";
import { ortBackend } from "../ort.js";
import type { OrtModule } from "../ort.js";
import { createV6StreamListener } from "../v6-listener.js";
import type { V6StreamManifest } from "../v6-listener.js";

type Decoded = [phoneme: string, frame40ms: number][];
type Listen = (pcm: Float32Array) => Promise<Decoded>;
interface V1Manifest {
  tokens: string;
  window: number;
  shift: number;
  fbank: { mels: number; padValue: number };
  states: { name: string; shape: number[]; dtype: "float32" | "int64" }[];
}

const { values: args } = parseArgs({ options: {
  out: { type: "string" },
  conditions: { type: "string", default: "passages,lookalikes,pink,behind" },
  listeners: { type: "string", default: "v1,v6" }, // also v6-reset: v6 with resetOnPauseMs 400
  snr: { type: "string", default: "10" }, // dB, for pink and behind
  workers: { type: "string", default: "4" },
  worker: { type: "string" },
} });
if (!args.out) throw new Error("--out is required");
const out = resolve(args.out);
const workers = Number(args.workers);
const SR = 16_000;
const PUSH = 2_560;
const MODELS = {
  v1: { base: "https://tilawa.dev/v1/models/spliced-clean/1-int8/", sha256: "714e98addee73b1b8781ad7d99b6d3c745acd9116638baf4e12891f53a15af1b" },
  v6: { base: "https://tilawa.dev/v6/models/tilawa-v6-lite-int8/2/", sha256: "fa3afec750979740f4477cee9837f9fbe07290eea239e11743baddb06f19d8a0" },
};
const REF_V2 = "https://tilawa.dev/v1/reference/ref-v2.json";
const set = JSON.parse(readFileSync(new URL("../../../../tools/listener_compare/set.json", import.meta.url), "utf8")) as {
  passages: string[][];
  lookalikes: string[][];
  noisy: number[];
  behind: string[][];
};

async function download(url: string, file: string): Promise<string> {
  if (existsSync(file)) return file;
  for (let attempt = 1; ; attempt++) {
    try {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      const part = `${file}.${process.pid}.part`;
      writeFileSync(part, new Uint8Array(await r.arrayBuffer()));
      renameSync(part, file);
      return file;
    } catch (e) {
      if (attempt === 4) throw e;
      await new Promise((ok) => setTimeout(ok, 1000 * 2 ** attempt));
    }
  }
}

const audioFile = (reciter: string, key: string) => {
  const name = key.split(":").map((n) => n.padStart(3, "0")).join("");
  return { url: `https://everyayah.com/data/${reciter}/${name}.mp3`, file: resolve(out, "audio", `${reciter}-${name}.mp3`) };
};

function pcmOf(reciter: string, key: string): Float32Array {
  const raw = execFileSync("ffmpeg", ["-v", "error", "-i", audioFile(reciter, key).file, "-f", "f32le", "-ac", "1", "-ar", String(SR), "pipe:1"], { maxBuffer: 1 << 29 });
  return new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
}

function join(parts: Float32Array[]): Float32Array {
  const all = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    all.set(p, at);
    at += p.length;
  }
  return all;
}
const silence = (seconds: number) => new Float32Array(Math.round(seconds * SR));
const power = (x: Float32Array) => x.reduce((a, v) => a + v * v, 0) / x.length;

/** 0.3 s of silence, the ayahs 0.6 s apart, then 2 s of silence. */
const passage = ([reciter, ...ayahs]: string[]) =>
  join([silence(0.3), ...ayahs.flatMap((a, i) => (i ? [silence(0.6), pcmOf(reciter, a)] : [pcmOf(reciter, a)])), silence(2)]);

/** Two minutes of eight recitations at once, each at the same loudness. */
function eightBehind(): Float32Array {
  const mix = silence(120);
  for (const list of set.behind) {
    const voice = join(list.map((k) => k.split(" ")).map(([r, a]) => pcmOf(r, a)));
    const gain = 1 / Math.sqrt(power(voice));
    for (let i = 0; i < mix.length; i++) mix[i] += gain * voice[i % voice.length];
  }
  return mix;
}

/** Two minutes of pink noise (Paul Kellet's filter), the same samples on every run. */
function pink(): Float32Array {
  const x = silence(120);
  const [a, w] = [[0.99765, 0.963, 0.57], [0.099046, 0.2965164, 1.0526913]];
  const b = [0, 0, 0];
  let s = 1;
  for (let i = 0; i < x.length; i++) {
    s = (Math.imul(s, 1_103_515_245) + 12_345) & 0x7fffffff;
    const white = s / 0x3fffffff - 1;
    for (let k = 0; k < 3; k++) b[k] = a[k] * b[k] + w[k] * white;
    x[i] = b[0] + b[1] + b[2] + 0.1848 * white;
  }
  return x;
}

function mix(voice: Float32Array, noise: Float32Array): Float32Array {
  const gain = Math.sqrt(power(voice) / power(noise) / 10 ** (Number(args.snr) / 10));
  return voice.map((v, i) => v + gain * noise[i % noise.length]);
}

/** The 1.0 streaming listener: 45-frame windows every 32 frames, greedy CTC. 3.0.0 removed it from the runtime. */
function v1Listener(m: V1Manifest, backend: InferenceBackend): Listen {
  const vocab = m.tokens.length + 1;
  const { mels, padValue } = m.fbank;
  return async (pcm) => {
    const frames = new Fbank().push(pcm);
    let states = Object.fromEntries(m.states.map((s): [string, Tensor] => {
      const n = s.shape.reduce((a, b) => a * b, 1);
      return [s.name, { type: s.dtype, data: s.dtype === "int64" ? new BigInt64Array(n) : new Float32Array(n), dims: s.shape }];
    }));
    const total = Math.floor((Math.floor((frames.length - 7) / 2) + 1) / 2);
    const heard: Decoded = [];
    let prev = 0;
    for (let at = 0, done = 0; done < total; at += m.shift) {
      const x = new Float32Array(m.window * mels).fill(padValue);
      for (let i = 0; i < m.window && at + i < frames.length; i++) x.set(frames[at + i], i * mels);
      const r = await backend.run({ x: { type: "float32", data: x, dims: [1, m.window, mels] }, ...states });
      states = Object.fromEntries(m.states.map((s) => [s.name, r[`new_${s.name}`]]));
      const lp = r.log_probs.data as Float32Array;
      const n = Math.min(total - done, lp.length / vocab);
      for (let t = 0; t < n; t++) {
        const row = lp.subarray(t * vocab, (t + 1) * vocab);
        const id = row.indexOf(Math.max(...row));
        if (id && id !== prev) heard.push([m.tokens[id - 1], done + t]);
        prev = id;
      }
      done += n;
    }
    return heard;
  };
}

function v6Listener(m: V6StreamManifest, backend: InferenceBackend, resetOnPauseMs?: number): Listen {
  return async (pcm) => {
    const listener = createV6StreamListener(m, backend, { resetOnPauseMs });
    const chunks = [];
    for (let i = 0; i < pcm.length; i += PUSH) chunks.push(...(await listener.pushAudio(pcm.subarray(i, i + PUSH), SR)));
    chunks.push(...(await listener.end()));
    return chunks.flatMap((c) => c.evidence.phonemes.map((p): [string, number] => [p.p, p.start]));
  };
}

async function openListener(name: string): Promise<Listen> {
  const family = name === "v1" ? "v1" : "v6";
  const model = readFileSync(resolve(out, "models", `${family}.onnx`));
  if (createHash("sha256").update(model).digest("hex") !== MODELS[family].sha256) throw new Error(`${family}.onnx is not the published model`);
  const manifest = JSON.parse(readFileSync(resolve(out, "models", `${family}.json`), "utf8"));
  const backend = await ortBackend(ort as unknown as OrtModule, model, "cpu", { intraOpNumThreads: 1 });
  return name === "v1" ? v1Listener(manifest, backend) : v6Listener(manifest, backend, name === "v6-reset" ? 400 : undefined);
}

const conditions = args.conditions.split(",");
const listeners = args.listeners.split(",");
const itemsOf = (condition: string) =>
  condition === "passages" ? set.passages : condition === "lookalikes" ? set.lookalikes : set.noisy.map((i) => set.passages[i]);

if (args.worker === undefined) {
  mkdirSync(resolve(out, "audio"), { recursive: true });
  mkdirSync(resolve(out, "models"), { recursive: true });
  for (const [name, m] of Object.entries(MODELS)) {
    await download(`${m.base}manifest.json`, resolve(out, "models", `${name}.json`));
    await download(`${m.base}model.onnx`, resolve(out, "models", `${name}.onnx`));
  }
  await download(REF_V2, resolve(out, "ref-v2.json"));
  const wanted = new Map<string, string>();
  const want = (reciter: string, key: string) => wanted.set(audioFile(reciter, key).file, audioFile(reciter, key).url);
  for (const c of conditions) for (const [reciter, ...ayahs] of itemsOf(c)) for (const a of ayahs) want(reciter, a);
  if (conditions.includes("behind")) for (const k of set.behind.flat()) want(...(k.split(" ") as [string, string]));
  const queue = [...wanted];
  await Promise.all(Array.from({ length: 8 }, async () => {
    for (let next = queue.pop(); next; next = queue.pop()) await download(next[1], next[0]);
  }));
  console.log(`${wanted.size} ayah recordings ready`);
  await Promise.all(Array.from({ length: workers }, (_, w) => new Promise<void>((ok, fail) => {
    fork(fileURLToPath(import.meta.url), [...process.argv.slice(2), "--worker", String(w)]).on("exit", (code) => (code ? fail(new Error(`worker ${w} failed`)) : ok()));
  })));
  for (const c of conditions) for (const l of listeners) {
    const parts = Array.from({ length: workers }, (_, w) => JSON.parse(readFileSync(resolve(out, `${c}.${l}.${w}.json`), "utf8")));
    writeFileSync(resolve(out, `${c}.${l}.json`), JSON.stringify(Object.assign({}, ...parts)));
  }
  console.log(`decoded into ${out}; now: uv run tools/listener_compare/score.py ${args.out}`);
} else {
  const w = Number(args.worker);
  const heard = new Map(await Promise.all(listeners.map(async (l) => [l, await openListener(l)] as const)));
  for (const c of conditions) {
    const noise = c === "pink" ? pink() : c === "behind" ? eightBehind() : null;
    const results = new Map(listeners.map((l) => [l, {} as Record<string, Decoded>]));
    for (const [i, item] of itemsOf(c).entries()) {
      if (i % workers !== w) continue;
      const clean = passage(item);
      const pcm = noise ? mix(clean, noise) : clean;
      for (const [l, listen] of heard) results.get(l)![item.join(" ")] = await listen(pcm);
    }
    for (const [l, r] of results) writeFileSync(resolve(out, `${c}.${l}.${w}.json`), JSON.stringify(r));
    if (w === 0) console.log(`${c}: worker 0 done`);
  }
}
