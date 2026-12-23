import type { Microphone, PreparedMicrophone } from "@tilawa/core/web";

/**
 * `prepareMicrophone()` from @tilawa/core/web, available before the SDK chunk loads. Call it synchronously in the
 * Start tap: iOS Safari only runs audio created or resumed inside the gesture, and the first download can take long
 * enough to lose it. Null without a microphone API; `listen()` then reports why. Same constraints as the SDK.
 */
export function prepareMic(): PreparedMicrophone | null {
  if (typeof AudioContext === "undefined" || !navigator.mediaDevices?.getUserMedia) return null;
  const context = new AudioContext();
  void context.resume().catch(() => {});
  const stream = navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  stream.catch(() => {});
  let released = false;
  return {
    context,
    stream,
    release() {
      if (released) return;
      released = true;
      void stream.then((s) => s.getTracks().forEach((t) => t.stop()), () => {});
      void context.close().catch(() => {});
    },
  };
}

/** Some browsers leave capture pending even with permission already granted; give up after 15 s so the reader can retry. */
export async function waitForMicrophone(
  listening: Promise<Microphone>,
  prepared: PreparedMicrophone | null,
): Promise<Microphone | null> {
  const watching = new AbortController();
  const { signal } = watching;
  let timer: number | undefined;
  const timeout = new Promise<null>((resolve) => {
    const start = () => {
      if (signal.aborted || timer !== undefined) return;
      timer = window.setTimeout(() => resolve(null), 15_000);
    };

    // The stream itself proves access was granted, even if the permissions query is still pending.
    void prepared?.stream.then(start, () => {});
    const query = async () => navigator.permissions?.query({ name: "microphone" as PermissionName });
    void query().then((permission) => {
      if (signal.aborted) return;
      if (!permission) return start(); // The browser cannot tell us whether there is a prompt.
      const check = () => {
        if (permission.state === "granted") start();
      };
      permission.addEventListener("change", check, { signal });
      check();
    }, start); // Browsers that cannot query microphone permission still offer a retry.
  });
  try {
    const mic = await Promise.race([listening, timeout]);
    if (!mic) {
      // getUserMedia can't be aborted. Release this attempt and stop any mic that arrives after it timed out.
      prepared?.release();
      void listening.then((late) => late.stop()).catch(() => {});
    }
    return mic;
  } finally {
    watching.abort();
    window.clearTimeout(timer);
  }
}
