/**
 * Microphone → session on Node, through a recorder the user already has (FFmpeg by default): nothing is bundled or
 * downloaded. The approach and the FFmpeg arguments follow smashah/quran.sh, `src/features/capture/ffmpeg-source.ts`
 * (MIT, Copyright (c) 2026 smashah; see NOTICE.md).
 */
import { spawn } from "node:child_process";
import { Vad } from "./runtime/audio.js";
import { DEFAULTS } from "./defaults.js";
import { MicrophoneError, SessionEndedError, abortError } from "./errors.js";
import { internals } from "./session.js";
import type { EngineEvent, TilawaSession } from "./session.js";
import type { Microphone, MicrophoneOptions } from "./tilawa.js";

export interface NodeMicrophoneOptions extends Omit<MicrophoneOptions, "prepared"> {
  /** The recorder: a name on the PATH, or a path. Default `"ffmpeg"`. It is run directly, never through a shell. */
  command?: string;
  /**
   * The input device as FFmpeg names it: an AVFoundation audio device (macOS), a PulseAudio source (Linux) or a
   * DirectShow audio device (Windows). Default: the system's default input. Required on Windows, which has none.
   */
  device?: string;
  /**
   * Replaces all of FFmpeg's arguments (`device` is then unused), for another input or another recorder. The command
   * must write raw 32-bit little-endian float PCM, mono, 16 kHz, to its standard output.
   */
  args?: readonly string[];
  /** Cancels the start: `startMicrophone` then stops the recorder and rejects with an `AbortError`. */
  signal?: AbortSignal;
}

const RATE = 16000;
/** A recorder that ignores the polite signal this long is killed. */
const KILL_MS = 2000;
/** An open microphone never stops sending samples, even in silence: this long without any means the device is gone. */
const LOST_SECONDS = 5;

/**
 * Microphone → session on Node. Resolves once the first audio arrives. Rejects with `MicrophoneError` (`unavailable`:
 * no recorder, no device; `denied`: the system refused access), `SessionEndedError`, or an `AbortError`. If the
 * recorder stops later (a device unplugged), `onError` gets a `MicrophoneError`; call `stop()` to end the session.
 */
export async function startMicrophone(session: TilawaSession, o: NodeMicrophoneOptions = {}): Promise<Microphone> {
  const { signal } = o;
  if (session.state !== "active") throw new SessionEndedError("startMicrophone() on a session that has ended");
  if (signal?.aborted) throw abortError(signal);
  const command = o.command ?? "ffmpeg";
  const args = o.args ?? ffmpegArgs(process.platform, o.device);
  const vadOptions = o.vad === true ? {} : o.vad ?? DEFAULTS.vad;
  const vad = vadOptions === false ? null : new Vad(vadOptions);
  const onError = o.onError ?? ((e: unknown) => {
    if (!(e instanceof SessionEndedError)) console.error("@tilawa/core: microphone failed", e);
  });

  const child = spawnRecorder(command, args);
  const closed = new Promise<void>((resolve) => child.once("close", () => resolve()));
  let stderr = "";
  child.stderr.setEncoding("utf8").on("data", (s: string) => void (stderr = (stderr + s).slice(-2000)));

  let state: "starting" | "running" | "stopped" = "starting";
  let pending: Promise<unknown> = Promise.resolve();
  let rest: Uint8Array = new Uint8Array(0);
  let levelAcc = 0, levelN = 0;
  const push = (chunk: Uint8Array) => {
    // A pipe cuts anywhere, also inside a sample: keep the tail for the next chunk.
    const size = rest.length + chunk.length;
    const whole = new Uint8Array(size);
    whole.set(rest);
    whole.set(chunk, rest.length);
    const used = size - (size % 4);
    rest = whole.slice(used);
    const pcm = new Float32Array(whole.buffer, 0, used / 4);
    if (o.onLevel) {
      for (const x of pcm) {
        levelAcc += x * x;
        if (++levelN < RATE / 50) continue;
        o.onLevel(10 * Math.log10(levelAcc / levelN + 1e-12));
        levelAcc = levelN = 0;
      }
    }
    const gated = vad ? vad.push(pcm) : pcm;
    if (!gated.length || session.state !== "active") return;
    pending = session.pushAudio(gated, RATE).then((events) => events.length && o.onEvents?.(events), onError);
  };

  let watch: NodeJS.Timeout | undefined;
  /** Stops the recorder and resolves once its process is gone. */
  const halt = () => {
    if (state !== "stopped") {
      state = "stopped";
      clearInterval(watch);
      child.stdout.destroy();
      child.stderr.destroy();
      child.kill();
      const force = setTimeout(() => child.kill("SIGKILL"), KILL_MS);
      void closed.then(() => clearTimeout(force));
    }
    return closed;
  };

  await new Promise<void>((resolve, reject) => {
    const cancel = () => fail(abortError(signal));
    const fail = (e: unknown) => {
      if (state === "stopped") return;
      const starting = state === "starting";
      signal?.removeEventListener("abort", cancel);
      void halt();
      if (starting) reject(e);
      else onError(e);
    };
    signal?.addEventListener("abort", cancel, { once: true });
    session.onEnded(() => {
      if (state === "starting") fail(new SessionEndedError("The session ended while the microphone was starting"));
      else void halt();
    });
    child.on("error", (e) => fail(spawnError(command, e)));
    child.once("close", (code, sig) => fail(exitError(command, code, sig, stderr)));
    let quiet = 0;
    child.stdout.on("data", (chunk: Buffer) => {
      if (state === "stopped") return;
      quiet = 0;
      if (state === "starting") {
        state = "running";
        signal?.removeEventListener("abort", cancel);
        internals.get(session)?.setVad(vad !== null);
        // Counts ticks rather than elapsed time, so a blocked event loop or a sleeping laptop isn't a lost device.
        watch = setInterval(() => {
          if (++quiet >= LOST_SECONDS)
            fail(new MicrophoneError("unavailable", `No audio from ${command} for ${LOST_SECONDS} seconds: the microphone may be unplugged`));
        }, 1000);
        resolve();
      }
      push(chunk);
    });
  });

  let stopping: Promise<EngineEvent[]> | null = null;
  return {
    sampleRate: RATE,
    get speaking() {
      return vad?.active ?? true;
    },
    stop() {
      stopping ??= (async () => {
        await halt();
        await pending;
        const events = session.state === "disposed" ? [] : await session.end();
        if (events.length) o.onEvents?.(events);
        return events;
      })();
      return stopping;
    },
  };
}

/** FFmpeg's arguments for one platform's microphone: raw 16 kHz mono floats on stdout, written as they come. */
export function ffmpegArgs(platform: string, device?: string): string[] {
  let input: string[];
  if (platform === "darwin") input = ["-f", "avfoundation", "-i", `:${device ?? "default"}`];
  else if (platform === "linux") input = ["-f", "pulse", "-i", device ?? "default"];
  else if (platform === "win32") {
    if (device === undefined)
      throw new MicrophoneError("unavailable", "Windows needs a device name: pass `device`. `ffmpeg -list_devices true -f dshow -i dummy` lists them");
    input = ["-f", "dshow", "-i", `audio=${device}`];
  } else throw new MicrophoneError("unavailable", `No default microphone input on ${platform}: pass \`args\``);
  return ["-nostdin", "-hide_banner", "-loglevel", "error", ...input, "-ac", "1", "-ar", String(RATE), "-f", "f32le", "-flush_packets", "1", "pipe:1"];
}

function spawnRecorder(command: string, args: readonly string[]) {
  try {
    return spawn(command, args, { stdio: ["ignore", "pipe", "pipe"], windowsHide: true });
  } catch (e) {
    throw spawnError(command, e);
  }
}

function spawnError(command: string, e: unknown): MicrophoneError {
  const missing = (e as NodeJS.ErrnoException)?.code === "ENOENT";
  return new MicrophoneError("unavailable", missing
    ? `${command} was not found: install FFmpeg, or pass its path as \`command\``
    : `Could not run ${command}: ${e instanceof Error ? e.message : String(e)}`, { cause: e });
}

/** Recorders only report a refused microphone in words. "Cannot use" is AVFoundation's text for an unauthorized app. */
const DENIED = /permission denied|access (is )?denied|not authorized|not permitted|cannot use /i;

function exitError(command: string, code: number | null, sig: string | null, stderr: string): MicrophoneError {
  const said = stderr.trim();
  return new MicrophoneError(DENIED.test(said) ? "denied" : "unavailable",
    `${command} stopped (${sig ?? `exit code ${code}`})${said ? `: ${said}` : ""}`);
}
