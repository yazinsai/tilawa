import { Fbank } from "../../../../sdk/src/fbank.ts";

function checkFrame(actual, expected, index) {
  if (actual.length !== 80 || expected.length !== 80) throw new Error(`Wrong width at frame ${index}`);
  for (let m = 0; m < 80; m++) {
    if (!Number.isFinite(actual[m]) || actual[m] !== expected[m]) {
      throw new Error(`Frame ${index}, mel ${m}: got ${actual[m]}, expected ${expected[m]}`);
    }
  }
}

globalThis.checkFbank = (_, pcm) => {
  const samples = new Float32Array(pcm);
  const native = globalThis.__fbank;
  if (typeof native !== "function") throw new Error("Missing QuickJS fbank binding");
  globalThis.__fbank = undefined;
  const expected = new Fbank().push(samples);
  const custom = { highFrequency: 6000 };
  const customExpected = new Fbank(custom).push(samples.subarray(0, 400));

  // Check the binding's own output as well as the SDK's streaming frames. A JS-only run must fail.
  let nativeFrames = 0;
  globalThis.__fbank = (...args) => {
    const result = native(...args);
    const flat = new Float32Array(result);
    for (let i = 0; i < flat.length; i += 80) {
      checkFrame(flat.subarray(i, i + 80), expected[nativeFrames], nativeFrames);
      nativeFrames++;
    }
    return result;
  };
  const bank = new Fbank();
  let start = 0, frames = 0;
  // Just before and on the first two frame boundaries, then uneven multi-frame chunks.
  for (const [end, count] of [[399, 0], [400, 1], [559, 1], [560, 2], [1367, 7], [16000, 98]]) {
    for (const frame of bank.push(samples.subarray(start, end))) {
      checkFrame(frame, expected[frames], frames);
      frames++;
    }
    if (frames !== count || nativeFrames !== count) {
      throw new Error(`At sample ${end}: SDK ${frames}, native ${nativeFrames}, expected ${count} frames`);
    }
    start = end;
  }
  if (frames !== expected.length) throw new Error(`JavaScript emitted ${expected.length} frames, SDK emitted ${frames}`);

  globalThis.__fbank = () => { throw new Error("Custom highFrequency must use JavaScript"); };
  const actual = new Fbank(custom).push(samples.subarray(0, 400));
  checkFrame(actual[0], customExpected[0], 0);
};
