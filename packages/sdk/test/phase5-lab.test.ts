import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";
import { expect, it } from "vitest";
import { loadReferenceIndex } from "@tilawa/core";
import type { SessionEvidence } from "../../core/src/bench/sessions.js";
import { buildSession } from "../../core/src/bench/lab-fixture.js";
import { decodeWav, loadNodeModel } from "../src/node.js";
import { runHelpBench } from "../src/bench/help.js";

it("runs the Phase 5 Node CLI on synthetic inputs for each of the six replay suites", async () => {
  const tmp = await mkdtemp(join(tmpdir(), "tilawa-replay-contract-"));
  try {
    const engineDir = new URL("../../..", import.meta.url).pathname;
    for (const suite of ["juz-1-13", "field-eval-v2", "gold-per-v1", "zaibihassan", "qdat-bench", "qud-alignment"]) {
      const config = join(tmp, "config.json"), output = join(tmp, "result.json");
      await writeFile(config, JSON.stringify({ engineDir,
        modelDir: new URL("./fixtures/tiny-v2", import.meta.url).pathname,
        audio: new URL("./fixtures/tlog-clean-00010-630.wav", import.meta.url).pathname,
        job: { id: "synthetic", suite, mode: suite === "field-eval-v2" ? "memorization" : "free",
          passage: { surah: 1, fromAyah: 1, toAyah: 7 } } }));
      await promisify(execFile)(process.execPath, [join(engineDir, "tools/v2_phase5_replay.mjs"), config, output]);
      const result = JSON.parse(await readFile(output, "utf8"));
      expect(result).toMatchObject({ schema: "tilawa.v2.phase5-replay/1", suite, id: "synthetic" });
      expect(typeof result.decoded).toBe("string");
      expect(result.events.length).toBeGreaterThan(0);
    }
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }
}, 30_000);

it("decodes actual lab variant paths and preserves v2 heads, without opening the other split", async () => {
  const tmp = await mkdtemp(join(tmpdir(), "tilawa-lab-contract-"));
  try {
    const fixture = new URL("./fixtures/", import.meta.url).pathname;
    const root = new URL("../../..", import.meta.url).pathname;
    const audio = join(fixture, "tlog-clean-00010-630.wav");
    const wav = decodeWav(await readFile(audio));
    const ref = loadReferenceIndex(JSON.parse(await readFile(join(root, "packages/core/assets/ref-v3.json"), "utf8")));
    const session = buildSession(ref, "exam", [{ from: { surah: 1, ayah: 1, word: 1 }, to: { surah: 1, ayah: 1, word: 2 } }]);
    session.durationS = wav.samples.length / wav.sampleRate;
    const manifest = join(tmp, "source.json");
    await writeFile(manifest, JSON.stringify({ version: 1, testSet: "synthetic", sessions: [
      { id: "exam", split: "exam", session, audio: { phone: audio } },
      { id: "practice", split: "practice", session: "DO-NOT-OPEN.json", audio: { phone: "DO-NOT-OPEN.wav" } },
    ] }));
    await promisify(execFile)(process.execPath, [new URL("../../../tools/v2_phase5_lab.mjs", import.meta.url).pathname,
      manifest, join(fixture, "tiny-v2"), "v2-test", tmp], { timeout: 30_000 });
    const derived = JSON.parse(await readFile(join(tmp, "manifest.json"), "utf8"));
    expect(derived.sessions.map((r: { id: string }) => r.id)).toEqual(["exam"]);
    const evidence: SessionEvidence = JSON.parse(await readFile(join(tmp, derived.sessions[0].evidence["v2-test"].phone), "utf8"));
    let next = 0;
    for (const cell of evidence.cells ?? []) {
      const post = cell.posteriors!;
      expect(cell.inventory).toBe(ref.inventoryId);
      expect(post.startFrame).toBe(next);
      expect(post.ids).toHaveLength(post.nFrames * evidence.posteriors.k);
      expect(cell.heads).toMatchObject({ startFrame: next, nFrames: post.nFrames });
      expect(cell.heads?.inter1).toHaveLength(post.nFrames * 38);
      next += post.nFrames;
    }
    expect(next).toBeGreaterThan(0);
    expect(next).toBe(evidence.nFrames);
    const score = join(tmp, "score.json");
    await promisify(execFile)("pnpm", ["--filter", "@tilawa/core", "lab", "--manifest", join(tmp, "manifest.json"),
      "--listener", "v2-test", "--teacher", "none", "--out", score], { cwd: root, timeout: 30_000 });
    expect(JSON.parse(await readFile(score, "utf8"))).toMatchObject({
      reference: "ref-v3", sessions: { scored: 1, exam: 1, excluded: [] },
    });
  } finally {
    await rm(tmp, { recursive: true, force: true });
  }
}, 30_000);

it("help calibration reads train clips only and retains their heads", async () => {
  const tmp = await mkdtemp(join(tmpdir(), "tilawa-help-contract-"));
  const model = await loadNodeModel(new URL("./fixtures/tiny-v2", import.meta.url).pathname);
  try {
    const label = { id: "dev", kind: "none", ayahs: ["1:1"], scored: true, events: [], non_errors: [],
      split: "train", wav: new URL("./fixtures/tlog-clean-00010-630.wav", import.meta.url).pathname };
    await writeFile(join(tmp, "labels.jsonl"), [label, { ...label, id: "held", split: "eval", wav: "DO-NOT-OPEN.wav" }].map(r => JSON.stringify(r)).join("\n"));
    const reference = loadReferenceIndex(JSON.parse(await readFile(new URL("../../core/assets/ref-v3.json", import.meta.url), "utf8")));
    const phrases = JSON.parse(await readFile(new URL("../../core/assets/phrases-v1.json", import.meta.url), "utf8"));
    const result = await runHelpBench({ helpDir: tmp, model, reference, split: "train", phrases });
    expect(result.clips.map(c => c.id)).toEqual(["dev"]);
    expect(result.clips[0].cells!.every(c => c.heads!.inter1!.length === c.heads!.nFrames * 38)).toBe(true);
  } finally {
    await model.backend.release();
    await rm(tmp, { recursive: true, force: true });
  }
});
