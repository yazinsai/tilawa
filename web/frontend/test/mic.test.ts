import type { Microphone, PreparedMicrophone } from "@tilawa/core/web";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { waitForMicrophone } from "../src/lib/mic";

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

const microphone = (): Microphone => ({
  sampleRate: 16_000,
  speaking: false,
  stop: vi.fn().mockResolvedValue([]),
});

describe("waitForMicrophone", () => {
  let permission: ReturnType<typeof deferred<PermissionStatus>>;

  beforeEach(() => {
    vi.useFakeTimers();
    permission = deferred<PermissionStatus>();
    vi.stubGlobal("window", globalThis);
    vi.stubGlobal("navigator", { permissions: { query: () => permission.promise } });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("returns a successful microphone even when the permission query is pending", async () => {
    const mic = microphone();
    await expect(waitForMicrophone(Promise.resolve(mic), null)).resolves.toBe(mic);

    const status = Object.assign(new EventTarget(), { state: "granted" });
    const addListener = vi.spyOn(status, "addEventListener");
    permission.resolve(status as PermissionStatus);
    await vi.advanceTimersByTimeAsync(15_000);
    expect(addListener).not.toHaveBeenCalled();
    expect(mic.stop).not.toHaveBeenCalled();
  });

  it("returns microphone errors even when the permission query is pending", async () => {
    const denied = new Error("Permission denied");
    await expect(waitForMicrophone(Promise.reject(denied), null)).rejects.toBe(denied);
  });

  it("times out after the stream arrives if the rest of startup stalls", async () => {
    const startup = deferred<Microphone>();
    const stream = deferred<MediaStream>();
    const release = vi.fn();
    const prepared: PreparedMicrophone = { context: {} as AudioContext, stream: stream.promise, release };
    const result = waitForMicrophone(startup.promise, prepared);

    await vi.advanceTimersByTimeAsync(20_000);
    expect(release).not.toHaveBeenCalled();
    stream.resolve({} as MediaStream);
    await vi.advanceTimersByTimeAsync(14_999);
    expect(release).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(1);
    await expect(result).resolves.toBeNull();
    expect(release).toHaveBeenCalledOnce();

    const late = microphone();
    startup.resolve(late);
    await vi.advanceTimersByTimeAsync(0);
    expect(late.stop).toHaveBeenCalledOnce();
  });
});
