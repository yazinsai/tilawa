import { spawn } from "node:child_process";
import type { ChildProcess } from "node:child_process";
import { fileURLToPath } from "node:url";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MicrophoneError, SessionEndedError } from "../src/index.js";
import type { TilawaSession } from "../src/index.js";
import { ffmpegArgs } from "../src/node-microphone.js";
import { startMicrophone } from "../src/node.js";
import type { NodeMicrophoneOptions } from "../src/node.js";
import { tinyTilawa } from "./helpers.js";

vi.mock("node:child_process", async (original) => {
  const real = await original<typeof import("node:child_process")>();
  return { ...real, spawn: vi.fn(real.spawn) };
});
const spawned = vi.mocked(spawn);
const lastChild = () => spawned.mock.results.at(-1)!.value as ChildProcess;
const gone = (c: ChildProcess) => c.exitCode !== null || c.signalCode !== null;

const fake = fileURLToPath(new URL("./fixtures/fake-recorder.mjs", import.meta.url));
const recorder = (mode: string, arg?: string): NodeMicrophoneOptions => ({
  command: process.execPath, args: [fake, mode, ...(arg === undefined ? [] : [arg])],
});
const ramp = (n: number) => Array.from({ length: n }, (_, i) => Math.fround((i % 1000) / 1000));

const tilawa = await tinyTilawa();
/** A session and every sample its listener receives. */
function heard() {
  const session = tilawa.startFreeRecitation();
  const samples: number[] = [];
  session.onAudio((pcm) => void samples.push(...pcm));
  return { session, samples };
}
const rejection = (session: TilawaSession, o: NodeMicrophoneOptions) =>
  startMicrophone(session, o).then(() => { throw new Error("started"); }, (e: unknown) => e);

afterEach(async () => {
  vi.useRealTimers();
  // Whatever the test did, no recorder outlives it.
  await vi.waitFor(() => expect(spawned.mock.results.every((r) => r.type !== "return" || gone(r.value as ChildProcess) || !(r.value as ChildProcess).pid)).toBe(true), { timeout: 10_000 });
  spawned.mockClear();
});

describe("startMicrophone on Node, with a fake recorder", () => {
  it("streams the recorder's PCM into the session, and stop() ends both", async () => {
    const { session, samples } = heard();
    const levels: number[] = [];
    const mic = await startMicrophone(session, { ...recorder("stream", "4000"), onLevel: (db) => levels.push(db) });
    expect(mic).toMatchObject({ sampleRate: 16000, speaking: true });
    await vi.waitFor(() => expect(samples).toHaveLength(4000), { timeout: 10_000 });
    expect(samples).toEqual(ramp(4000));
    expect(levels).toHaveLength(12); // one per 20 ms
    const stopping = mic.stop();
    expect(mic.stop()).toBe(stopping);
    await stopping;
    expect(gone(lastChild())).toBe(true);
    expect(session.state).toBe("ended");
    expect(spawned.mock.calls[0]![2]).not.toHaveProperty("shell");
  });

  it("joins a sample cut between two chunks", async () => {
    const { session, samples } = heard();
    const mic = await startMicrophone(session, recorder("split", "40"));
    await vi.waitFor(() => expect(samples).toHaveLength(40), { timeout: 10_000 });
    expect(samples).toEqual(ramp(40));
    await mic.stop();
  });

  it("gates with the VAD when asked", async () => {
    const { session } = heard();
    const mic = await startMicrophone(session, { ...recorder("stream"), vad: true });
    expect(session.vad).toBe(true);
    await mic.stop();
  });

  it("says when the recorder isn't installed, and leaves the session usable", async () => {
    const { session } = heard();
    const e = await rejection(session, { command: "no-such-recorder-tilawa", args: [] });
    expect(e).toBeInstanceOf(MicrophoneError);
    expect(e).toMatchObject({ reason: "unavailable", message: expect.stringContaining("was not found: install FFmpeg") });
    expect(session.state).toBe("active");
    session.dispose();
  });

  it.each([
    ["denied", "[avfoundation] Failed to create AV capture input device: Cannot use Built-in Microphone"],
    ["denied", "cannot open audio device default (Permission denied)"],
    ["unavailable", "Audio device not found"],
  ])("rejects with %s when the recorder fails with: %s", async (reason, stderr) => {
    const { session } = heard();
    const e = await rejection(session, recorder("fail", stderr));
    expect(e).toBeInstanceOf(MicrophoneError);
    expect(e).toMatchObject({ reason, message: expect.stringContaining(`(exit code 1): ${stderr}`) });
    expect(session.state).toBe("active");
    session.dispose();
  });

  it("reports a recorder that stops later through onError, once; stop() still ends the session", async () => {
    const { session, samples } = heard();
    const onError = vi.fn();
    const mic = await startMicrophone(session, { ...recorder("unplug"), onError });
    await vi.waitFor(() => expect(onError).toHaveBeenCalled(), { timeout: 10_000 });
    expect(onError.mock.calls[0]![0]).toMatchObject({ name: "MicrophoneError", reason: "unavailable", message: expect.stringContaining("Input/output error") });
    expect(session.state).toBe("active");
    await mic.stop();
    expect(session.state).toBe("ended");
    expect(samples).toHaveLength(1600);
    expect(onError).toHaveBeenCalledTimes(1);
  });

  it("reports a recorder that goes quiet without exiting", async () => {
    vi.useFakeTimers({ toFake: ["setInterval", "clearInterval"] });
    const { session, samples } = heard();
    const onError = vi.fn();
    const mic = await startMicrophone(session, { ...recorder("stream"), onError });
    while (samples.length < 1600) await new Promise((r) => setTimeout(r, 10));
    vi.advanceTimersByTime(4000);
    expect(onError).not.toHaveBeenCalled();
    vi.advanceTimersByTime(1000);
    expect(onError).toHaveBeenCalledTimes(1);
    expect(onError.mock.calls[0]![0]).toMatchObject({ reason: "unavailable", message: expect.stringContaining("No audio") });
    vi.useRealTimers();
    await mic.stop();
  });

  it("can be cancelled while starting, by the signal or by the session ending", async () => {
    const a = heard().session;
    const abort = new AbortController();
    const cancelled = rejection(a, { ...recorder("silent"), signal: abort.signal });
    abort.abort();
    expect(await cancelled).toMatchObject({ name: "AbortError" });
    expect(a.state).toBe("active");
    a.dispose();

    const b = heard().session;
    const ended = rejection(b, recorder("silent"));
    b.dispose();
    expect(await ended).toBeInstanceOf(SessionEndedError);
  });

  it("runs nothing for an aborted signal or an ended session", async () => {
    const { session } = heard();
    expect(await rejection(session, { ...recorder("stream"), signal: AbortSignal.abort() })).toMatchObject({ name: "AbortError" });
    session.dispose();
    expect(await rejection(session, recorder("stream"))).toBeInstanceOf(SessionEndedError);
    expect(spawned).not.toHaveBeenCalled();
  });

  it("stops the recorder when the session ends without stop()", async () => {
    const { session } = heard();
    const onError = vi.fn();
    await startMicrophone(session, { ...recorder("stream"), onError });
    session.dispose();
    await vi.waitFor(() => expect(gone(lastChild())).toBe(true), { timeout: 10_000 });
    expect(onError).not.toHaveBeenCalled();
  });

  it.skipIf(process.platform === "win32")("kills a recorder that ignores SIGTERM", async () => {
    const { session } = heard();
    const mic = await startMicrophone(session, recorder("stubborn"));
    await mic.stop();
    expect(lastChild().signalCode).toBe("SIGKILL");
  });
});

describe("FFmpeg arguments", () => {
  const input = (platform: string, device?: string) => {
    const a = ffmpegArgs(platform, device);
    return a.slice(a.indexOf("-f"), a.indexOf("-i") + 2);
  };
  it("picks each platform's input, with one argument per device name", () => {
    expect(input("darwin")).toEqual(["-f", "avfoundation", "-i", ":default"]);
    expect(input("darwin", "MacBook Pro Microphone")).toEqual(["-f", "avfoundation", "-i", ":MacBook Pro Microphone"]);
    expect(input("linux")).toEqual(["-f", "pulse", "-i", "default"]);
    expect(input("win32", "Microphone (USB; Audio)")).toEqual(["-f", "dshow", "-i", "audio=Microphone (USB; Audio)"]);
    expect(ffmpegArgs("linux").slice(-9)).toEqual(["-ac", "1", "-ar", "16000", "-f", "f32le", "-flush_packets", "1", "pipe:1"]);
  });
  it("asks for a device on Windows and for args elsewhere", () => {
    expect(() => ffmpegArgs("win32")).toThrow(/pass `device`/);
    expect(() => ffmpegArgs("freebsd")).toThrow(/pass `args`/);
  });
});
