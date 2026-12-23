/** Stands in for FFmpeg in node-microphone.test.ts: writes raw f32le PCM to stdout, one behaviour per mode. No microphone. */
import { writeSync } from "node:fs";

const [mode, samples = "1600"] = process.argv.slice(2);
/** A ramp, so a lost, repeated or misaligned sample shows. */
const pcm = Buffer.from(Float32Array.from({ length: Number(samples) }, (_, i) => (i % 1000) / 1000).buffer);
const wait = () => setInterval(() => {}, 1000);

if (mode === "stream") {
  process.stdout.write(pcm);
  wait();
} else if (mode === "split") {
  // Cuts at 5 bytes (inside the 2nd sample), then at 1, 2 and 3 bytes past a sample.
  const cuts = [0, 5, 13, 22, 31, pcm.length];
  for (let i = 1; i < cuts.length; i++) {
    process.stdout.write(pcm.subarray(cuts[i - 1], cuts[i]));
    await new Promise((r) => setTimeout(r, 60));
  }
  wait();
} else if (mode === "fail") {
  writeSync(2, process.argv[3] + "\n");
  process.exit(1);
} else if (mode === "unplug") {
  process.stdout.write(pcm);
  setTimeout(() => {
    writeSync(2, "Input/output error\n");
    process.exit(1);
  }, 100);
} else if (mode === "stubborn") {
  process.on("SIGTERM", () => {});
  process.stdout.write(pcm);
  process.stdout.on("error", () => {});
  wait();
} else if (mode === "silent") {
  writeSync(2, "ready\n");
  wait();
}
