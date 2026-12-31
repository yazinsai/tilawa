import { afterAll, afterEach, describe, expect, it, vi } from "vitest";
import { MicrophoneError, SessionEndedError, type ReferenceAssetV6 } from "../src/index.js";
import { loadNodeModel } from "../src/node.js";
import { createTilawa, prepareMicrophone } from "../src/web.js";
import { asset, tinyV6Dir } from "./helpers.js";

const model = await loadNodeModel(tinyV6Dir);
const reference = asset<ReferenceAssetV6>("ref-v6-45.json");
const tilawa = await createTilawa({ model, reference, telemetry: false });

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

afterAll(async () => {
  await tilawa.dispose();
  await model.backend.release();
});

function stubCapture() {
  const stop = vi.fn();
  const close = vi.fn(async () => {});
  const addModule = vi.fn(async () => {});
  const createAudioContext = vi.fn();
  const connectToOutput = vi.fn();
  const port = { onmessage: null };
  const track = Object.assign(new EventTarget(), { stop, readyState: "live" });
  vi.stubGlobal("navigator", {
    mediaDevices: { getUserMedia: async () => ({ getTracks: () => [track] }) },
  });
  vi.stubGlobal("AudioContext", class {
    state = "running";
    sampleRate = 48000;
    destination = {};
    audioWorklet = { addModule };
    resume = async () => {};
    close = close;

    constructor() {
      createAudioContext();
    }

    createMediaStreamSource() { return { connect: vi.fn() }; }
    createGain() { return { gain: { value: 1 }, connect: connectToOutput }; }
  });
  vi.stubGlobal("AudioWorkletNode", class {
    port = port;
    connect(node: unknown) { return node; }
  });
  const createUrl = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mic-worklet");
  const revokeUrl = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
  return { track, stop, close, addModule, createAudioContext, connectToOutput, port, createUrl, revokeUrl };
}

describe.each([
  ["direct", (): undefined => undefined],
  ["prepared", prepareMicrophone],
] as const)("%s microphone capture", (_path, prepare) => {
  it.each(["worklet load", "graph connection"] as const)("cleans up after a failed %s and allows retry", async (phase) => {
    const capture = stubCapture();
    const cause = new Error(phase);
    if (phase === "worklet load") capture.addModule.mockRejectedValueOnce(cause);
    else capture.connectToOutput.mockImplementationOnce(() => { throw cause; });
    const session = tilawa.startFreeRecitation();

    try {
      const startup = tilawa.listen(session, { prepared: prepare(), vad: true });
      await expect(startup).rejects.toBeInstanceOf(MicrophoneError);
      await expect(startup).rejects.toMatchObject({ cause, reason: "unavailable" });
      expect(capture.stop).toHaveBeenCalledTimes(1);
      expect(capture.close).toHaveBeenCalledTimes(1);
      expect(capture.revokeUrl).toHaveBeenCalledExactlyOnceWith("blob:mic-worklet");
      expect(capture.port.onmessage).toBeNull();
      expect(session.state).toBe("active");
      expect(session.vad).toBe(false);

      const mic = await tilawa.listen(session, { prepared: prepare() });
      expect(capture.stop).toHaveBeenCalledTimes(1);
      await mic.stop();
      expect(session.state).toBe("ended");
      expect(capture.stop).toHaveBeenCalledTimes(2);
      expect(capture.close).toHaveBeenCalledTimes(2);
      expect(capture.revokeUrl).toHaveBeenCalledTimes(2);
    } finally {
      session.dispose();
    }
  });

  it("rejects and releases capture if the session ends while a worklet is loading", async () => {
    const capture = stubCapture();
    const session = tilawa.startFreeRecitation();
    capture.addModule.mockImplementationOnce(async () => { await session.end(); });

    await expect(tilawa.listen(session, { prepared: prepare() })).rejects.toBeInstanceOf(SessionEndedError);
    expect(capture.stop).toHaveBeenCalledTimes(1);
    expect(capture.close).toHaveBeenCalledTimes(1);
    expect(capture.revokeUrl).toHaveBeenCalledExactlyOnceWith("blob:mic-worklet");
    expect(capture.connectToOutput).not.toHaveBeenCalled();
  });
});

it("stops the acquired track if constructing the audio context fails", async () => {
  const capture = stubCapture();
  const cause = new Error("Cannot construct the AudioContext");
  capture.createAudioContext.mockImplementationOnce(() => { throw cause; });
  const session = tilawa.startFreeRecitation();
  try {
    await expect(tilawa.listen(session)).rejects.toMatchObject({ name: "MicrophoneError", cause });
    expect(capture.stop).toHaveBeenCalledTimes(1);
    expect(capture.createUrl).not.toHaveBeenCalled();
  } finally {
    session.dispose();
  }
});

describe("a microphone that goes away (unplugged, or its permission withdrawn)", () => {
  it("tells the app once, releases the capture and leaves the take open", async () => {
    const capture = stubCapture();
    const onError = vi.fn();
    const session = tilawa.startFreeRecitation();
    try {
      await tilawa.listen(session, { onError });
      capture.track.dispatchEvent(new Event("ended"));
      capture.track.dispatchEvent(new Event("ended"));

      expect(onError).toHaveBeenCalledTimes(1);
      expect(onError.mock.calls[0][0]).toBeInstanceOf(MicrophoneError);
      expect(onError.mock.calls[0][0]).toMatchObject({ reason: "unavailable" });
      expect(capture.close).toHaveBeenCalledTimes(1);
      expect(capture.port.onmessage).toBeNull();
      expect(session.state).toBe("active");

      const mic = await tilawa.listen(session, { onError });
      await mic.stop();
      expect(session.state).toBe("ended");
    } finally {
      session.dispose();
    }
  });

  it("reports nothing once the take has stopped", async () => {
    const capture = stubCapture();
    const onError = vi.fn();
    const session = tilawa.startFreeRecitation();
    const mic = await tilawa.listen(session, { onError });
    await mic.stop();
    capture.track.dispatchEvent(new Event("ended"));
    expect(onError).not.toHaveBeenCalled();
  });

  it("rejects when a prepared microphone was lost before listen()", async () => {
    const capture = stubCapture();
    const session = tilawa.startFreeRecitation();
    try {
      const prepared = prepareMicrophone();
      capture.track.readyState = "ended";
      await expect(tilawa.listen(session, { prepared })).rejects.toMatchObject({ name: "MicrophoneError", reason: "unavailable" });
      expect(capture.close).toHaveBeenCalledTimes(1);
      expect(session.state).toBe("active");
    } finally {
      session.dispose();
    }
  });
});
