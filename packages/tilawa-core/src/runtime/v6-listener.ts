/**
 * Tilawa v6 Streaming Listener (`V6-005`, `V6-006`, `V6-009`).
 *
 * Streams 16 kHz audio through a `schema: 3` (`tilawa.v6.stream/1`) ONNX model
 * (`c16_l128_r0`, 4 independently designed output heads:
 * `stream_phonemes`, `vad_probs`, `prosody_holds`, `signal_quality`) and maintains a
 * synchronized `RunningCmvnBuffer` (82-dim speech-only running CMVN) for `TilawaV6Verifier`.
 */

import type { DecodedPhoneme, PhonemeEvidence } from "../engine/index.js";
import { Resampler } from "./audio.js";
import { Fbank, SAMPLE_RATE } from "./fbank.js";
import type { InferenceBackend, Tensor } from "./model.js";
import { RunningCmvnBuffer } from "./v6-cmvn.js";

export interface V6StreamManifest {
  schema: 3;
  id: string;
  file: string;
  inventory: string;
  vocabSize: number;
  tokens: string; // compact_tokens (length vocabSize - 1)
  sampleRate: number;
  frameMs: 40;
  auxFrameMs: 20;
  chunkFrames20ms: number;      // e.g. 16 (320 ms hop)
  leftContextFrames20ms: number; // e.g. 128 (2.56 s)
  rightContextFrames20ms: number; // e.g. 8 (160 ms lookahead)
  inputWindow10ms: number;      // (chunk + right) * 2 + 13
  stride10ms: number;           // chunk * 2
  inputNames: string[];
  outputNames: string[];
  stateShapes: number[][];
  stateDtypes: string[];
  /** Calibrated 10 ms offset mapping 40 ms stream frames to audio-aligned CMVN frames (default -8 for c16_l128_r0). */
  shift10ms?: number;
  bytes?: number;
  sha256?: string;
  trainingManifestSha256?: string;
  augNoiseSha256?: string;
  augRirSha256?: string;
  trainingSources?: (string | { id: string; license?: string; manifestSha256?: string | null })[];
}

export interface V6StreamChunk {
  /** Standard `PhonemeEvidence` (40 ms greedy phonemes + top-k posteriors) for tracker & checker. */
  evidence: PhonemeEvidence;
  /** 20 ms VAD probabilities `[T_20 * 3]` (pause, recitation, non_speech). */
  vadProbs20ms: Float32Array;
  /** 20 ms overlapping prosodic holds `[T_20 * 3]` (geminated, nasal_hold, vowel_elongated). */
  prosodyHolds20ms: Float32Array;
  /** 40 ms physical signal quality `[T_40 * 2]` (snr_norm, clean_channel_prob). */
  signalQuality40ms: Float32Array;
  startFrame20ms: number;
  nFrames20ms: number;
}

export interface V6StreamListener {
  readonly manifest: V6StreamManifest;
  readonly cmvn: RunningCmvnBuffer;
  pushAudio(samples: Float32Array, sampleRate: number): Promise<V6StreamChunk[]>;
  end(): Promise<V6StreamChunk[]>;
  reset(): void;
}

function makeZeroTensor(shape: number[], dtype: string): Tensor {
  const n = shape.reduce((a, b) => a * b, 1);
  if (dtype === "int64") return { type: "int64", data: new BigInt64Array(n), dims: shape };
  return { type: "float32", data: new Float32Array(n), dims: shape };
}

export function createV6StreamListener(
  manifest: V6StreamManifest,
  backend: InferenceBackend,
  options: { topK?: number; resetOnPauseMs?: number } = {},
): V6StreamListener {
  const topK = options.topK ?? 5;
  const resetOnPauseMs = options.resetOnPauseMs ?? 0;
  const pauseFrames40 = resetOnPauseMs > 0 ? Math.max(4, Math.round(resetOnPauseMs / 40)) : 0;
  const blankFallbackFrames40 = resetOnPauseMs > 0 ? Math.max(16, pauseFrames40 + 6) : 0;
  const V = manifest.vocabSize;
  const win10 = manifest.inputWindow10ms;
  const stride10 = manifest.stride10ms;
  const chunk20 = manifest.chunkFrames20ms;
  const chunk40 = chunk20 >> 1;

  const idToChar: string[] = [""];
  let nsId = -1;
  for (let i = 0; i < manifest.tokens.length; i++) {
    const ch = manifest.tokens[i];
    idToChar.push(ch);
    if (ch === "§") nsId = i + 1;
  }

  let fbank = new Fbank();
  let resampler: Resampler | null = null;
  let cmvn = new RunningCmvnBuffer();
  let states: Tensor[] = [];
  let pending10: number[] = []; // flat float32 buffer of 80-dim 10 ms fbank frames
  let pendingCount = 0;
  let frame40 = 0;
  let frame20 = 0;
  let prevTok = 0;
  let prevStart = 0;
  let prevPeak = 0;
  let consecPause40 = 0;
  let consecBlank40 = 0;
  let speechSinceReset = false;

  const initStates = () => {
    states = manifest.stateShapes.map((sh, i) => makeZeroTensor(sh, manifest.stateDtypes[i] ?? "float32"));
  };
  initStates();

  const reset = () => {
    fbank = new Fbank();
    resampler = null;
    cmvn = new RunningCmvnBuffer();
    pending10 = [];
    pendingCount = 0;
    frame40 = 0;
    frame20 = 0;
    prevTok = 0;
    prevStart = 0;
    prevPeak = 0;
    consecPause40 = 0;
    consecBlank40 = 0;
    speechSinceReset = false;
    initStates();
  };

  async function runOneChunk(window80: Float32Array, emit40 = chunk40): Promise<V6StreamChunk> {
    const emit20 = emit40 * 2;
    const emit10 = Math.min(stride10, emit40 * 4);
    const feeds: Record<string, Tensor> = {
      fbank: { type: "float32", data: window80, dims: [1, win10, 80] },
    };
    for (let i = 0; i < states.length; i++) {
      feeds[manifest.inputNames[i + 1]] = states[i];
    }
    const out = await backend.run(feeds);

    const streamLp = out.stream_phonemes.data as Float32Array;
    const vadLp = out.vad_probs.data as Float32Array;
    const holds = out.prosody_holds.data as Float32Array;
    const sigQ = out.signal_quality.data as Float32Array;

    // Advance cached streaming states
    for (let i = 0; i < states.length; i++) {
      states[i] = out[manifest.outputNames[i + 4]];
    }

    // Convert 20 ms VAD log-probs -> probabilities and update speech-only RunningCmvnBuffer for the committed stride!
    const vadProbs = new Float32Array(emit20 * 3);
    const speechMask10 = new Uint8Array(emit10);
    for (let t = 0; t < emit20; t++) {
      const p0 = Math.exp(vadLp[t * 3 + 0]);
      const p1 = Math.exp(vadLp[t * 3 + 1]);
      const p2 = Math.exp(vadLp[t * 3 + 2]);
      vadProbs[t * 3 + 0] = p0;
      vadProbs[t * 3 + 1] = p1;
      vadProbs[t * 3 + 2] = p2;
      const isRec = p1 >= 0.5 ? 1 : 0;
      if (t * 2 < emit10) speechMask10[t * 2] = isRec;
      if (t * 2 + 1 < emit10) speechMask10[t * 2 + 1] = isRec;
    }
    cmvn.push(window80.subarray(0, emit10 * 80), speechMask10);

    // Greedy CTC collapse + top-k posteriors on `stream_phonemes`
    const phonemes: DecodedPhoneme[] = [];
    const ids = new Uint16Array(emit40 * topK);
    const probs = new Float32Array(emit40 * topK);

    for (let t = 0; t < emit40; t++) {
      const off = t * V;
      let bestId = 0;
      let bestLp = streamLp[off];
      // Simple top-k scan (V <= 45)
      const topIds = new Int32Array(topK).fill(0);
      const topLps = new Float32Array(topK).fill(-Infinity);
      for (let v = 0; v < V; v++) {
        const lp = streamLp[off + v];
        if (lp > bestLp) {
          bestLp = lp;
          bestId = v;
        }
        if (lp > topLps[topK - 1]) {
          let pos = topK - 1;
          while (pos > 0 && lp > topLps[pos - 1]) {
            topLps[pos] = topLps[pos - 1];
            topIds[pos] = topIds[pos - 1];
            pos--;
          }
          topLps[pos] = lp;
          topIds[pos] = v;
        }
      }
      for (let k = 0; k < topK; k++) {
        ids[t * topK + k] = topIds[k];
        probs[t * topK + k] = Math.exp(topLps[k]);
      }

      const absF = frame40 + t;
      const prob = Math.exp(bestLp);
      // Treat non-speech sink `<ns>` (`§`) as silence so breaths/coughs never pollute the phoneme stream.
      const effId = bestId === nsId ? 0 : bestId;
      const vadRec = 0.5 * (vadProbs[t * 6 + 1] + vadProbs[t * 6 + 4]);
      if (effId === 0) {
        consecBlank40++;
        if (vadRec < 0.35) consecPause40++;
        else consecPause40 = 0;
      } else {
        consecBlank40 = 0;
        consecPause40 = 0;
        speechSinceReset = true;
      }
      if (effId !== prevTok) {
        if (prevTok !== 0) {
          phonemes.push({ p: idToChar[prevTok], start: prevStart, end: absF - 1, conf: prevPeak });
        }
        prevTok = effId;
        prevStart = absF;
        prevPeak = prob;
      } else if (effId !== 0 && prob > prevPeak) {
        prevPeak = prob;
      }
    }

    // Reset Zipformer2 encoder attention caches across genuine inter-ayah pauses (>=400ms VAD silence
    // or >=640ms blank) while preserving fbank, timestamps, and RunningCmvnBuffer. Eliminates multi-ayah
    // end-of-utterance blank suppression without ever resetting mid-word or mid-madd.
    if (
      pauseFrames40 > 0 &&
      speechSinceReset &&
      (consecPause40 >= pauseFrames40 || consecBlank40 >= blankFallbackFrames40)
    ) {
      initStates();
      consecPause40 = 0;
      consecBlank40 = 0;
      speechSinceReset = false;
    }

    const evidence: PhonemeEvidence = {
      inventory: manifest.inventory,
      frameMs: 40,
      phonemes,
      posteriors: { k: topK, startFrame: frame40, nFrames: emit40, ids: Array.from(ids), probs: Array.from(probs) },
    };

    const chunk: V6StreamChunk = {
      evidence,
      vadProbs20ms: vadProbs,
      prosodyHolds20ms: Float32Array.from(holds.subarray(0, emit20 * 3)),
      signalQuality40ms: Float32Array.from(sigQ.subarray(0, emit40 * 2)),
      startFrame20ms: frame20,
      nFrames20ms: emit20,
    };

    frame40 += emit40;
    frame20 += emit20;
    return chunk;
  }

  async function drainAvailable(flushAll: boolean): Promise<V6StreamChunk[]> {
    const out: V6StreamChunk[] = [];
    while (pendingCount >= win10) {
      const win = Float32Array.from(pending10.slice(0, win10 * 80));
      pending10 = pending10.slice(stride10 * 80);
      pendingCount -= stride10;
      out.push(await runOneChunk(win, chunk40));
    }
    if (flushAll) {
      // Drain all remaining buffered 10ms frames in chunks of stride10 so zero tail audio is dropped
      // and total emitted duration matches the recording duration within 1 frame (40 ms).
      while (pendingCount > 0) {
        const padded = new Float32Array(win10 * 80).fill(-15.0);
        const take = Math.min(pendingCount, win10);
        padded.set(pending10.slice(0, take * 80));
        const emit40 = pendingCount >= stride10 ? chunk40 : Math.max(1, Math.round(pendingCount / 4));
        if (pendingCount > stride10) {
          pending10 = pending10.slice(stride10 * 80);
          pendingCount -= stride10;
        } else {
          pending10 = [];
          pendingCount = 0;
        }
        out.push(await runOneChunk(padded, emit40));
      }
      if (prevTok !== 0) {
        const last = out.at(-1);
        if (last) {
          last.evidence.phonemes.push({ p: idToChar[prevTok], start: prevStart, end: Math.max(prevStart, frame40 - 1), conf: prevPeak });
        } else {
          out.push({
            evidence: {
              inventory: manifest.inventory,
              frameMs: 40,
              phonemes: [{ p: idToChar[prevTok], start: prevStart, end: Math.max(prevStart, frame40 - 1), conf: prevPeak }],
            },
            vadProbs20ms: new Float32Array(0),
            prosodyHolds20ms: new Float32Array(0),
            signalQuality40ms: new Float32Array(0),
            startFrame20ms: frame20,
            nFrames20ms: 0,
          });
        }
        prevTok = 0;
      }
    }
    return out;
  }

  return {
    manifest,
    get cmvn() {
      return cmvn;
    },
    async pushAudio(samples: Float32Array, sampleRate: number) {
      let pcm = samples;
      if (sampleRate !== SAMPLE_RATE) {
        if (!resampler || resampler.from !== sampleRate) resampler = new Resampler(sampleRate, SAMPLE_RATE);
        pcm = resampler.push(samples);
      }
      const frames = fbank.push(pcm);
      for (const f of frames) {
        for (let m = 0; m < 80; m++) pending10.push(f[m]);
        pendingCount++;
      }
      return drainAvailable(false);
    },
    async end() {
      if (resampler) {
        const tail = resampler.flush();
        if (tail.length) {
          const frames = fbank.push(tail);
          for (const f of frames) {
            for (let m = 0; m < 80; m++) pending10.push(f[m]);
            pendingCount++;
          }
        }
      }
      // Append 120 ms (12 fbank frames) of trailing silence at end-of-clip so delayed causal
      // CTC spikes (~80 ms latency) of the final word flush cleanly before tracker.end().
      if (pendingCount > 0 || frame40 > 0) {
        for (let t = 0; t < 12; t++) {
          for (let m = 0; m < 80; m++) pending10.push(-15.0);
          pendingCount++;
        }
      }
      return drainAvailable(true);
    },
    reset,
  };
}
