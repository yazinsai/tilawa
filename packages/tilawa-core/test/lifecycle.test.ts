import { describe, expect, it, vi } from "vitest";
import { loadReferenceIndex, SDK_VERSION, SessionEndedError } from "../src/index.js";
import type { EngineEvent, MemorizationRange, PositionEvent, ReferenceAssetV3, SessionPolicy, WordRef } from "../src/index.js";
import { loadNodeModel } from "../src/node.js";
import { syntheticFixture } from "./fixtures/synthetic.js";
import { asset, tinyDir, tinyTilawa, tinyV2Dir, wav } from "./helpers.js";

const tilawa = await tinyTilawa();
const clip = await wav();
const second = clip.samples.subarray(0, 16000);

describe("session lifecycle (contract §3)", () => {
  it("has a uuid v4 id, a wall clock at the first sample and a session clock", async () => {
    const s = tilawa.startFreeRecitation();
    expect(s.id).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    expect(s.id).not.toBe(tilawa.startFreeRecitation().id);
    expect(s.startedAt).toBeNull();
    expect(s.now()).toBe(0);
    const before = Date.now();
    await s.pushAudio(second, 16000);
    expect(Date.parse(s.startedAt!)).toBeGreaterThanOrEqual(before - 1);
    expect(s.now()).toBe(1000);
    // At 8 kHz, half the input samples' duration in 16 kHz samples.
    await s.pushAudio(new Float32Array(8000), 8000);
    expect(s.now()).toBeGreaterThan(1900);
    expect(s.now()).toBeLessThanOrEqual(2000);
    await s.end();
  });

  it("goes active → ending → ended; end() is idempotent and later pushes reject", async () => {
    const s = tilawa.startFreeRecitation();
    expect(s.state).toBe("active");
    const p = s.pushAudio(second, 16000);
    const e1 = s.end();
    expect(s.state).toBe("ending");
    expect(s.end()).toBe(e1);
    await expect(s.pushAudio(second, 16000)).rejects.toBeInstanceOf(SessionEndedError);
    await p;
    await e1;
    expect(s.state).toBe("ended");
    expect(s.end()).toBe(e1);
    expect(() => s.pushEvidence({ inventory: "x", frameMs: 40, phonemes: [] })).toThrow(SessionEndedError);
  });

  it("runs pushes and end in call order without awaits, and returns the same events subscribers get", async () => {
    const s = tilawa.startMemorization({ surah: 1, fromAyah: 1, toAyah: 7 });
    const seen: EngineEvent[] = [];
    s.subscribe((e) => seen.push(e));
    const calls = [];
    for (let a = 0; a < clip.samples.length; a += 3000) calls.push(s.pushAudio(clip.samples.subarray(a, a + 3000), clip.sampleRate));
    calls.push(s.end());
    const returned = (await Promise.all(calls)).flat();
    expect(seen[0]).toEqual(s.capabilities);
    expect(seen.slice(1)).toEqual(returned);
  });

  it("delivers capabilities first, with the V1 fields", () => {
    const s = tilawa.startFreeRecitation();
    const seen: EngineEvent[] = [];
    s.subscribe((e) => seen.push(e));
    expect(seen).toHaveLength(1);
    expect(seen[0]).toMatchObject({
      type: "capabilities", v: 1, modelVersion: "tiny-random", referenceVersion: "ref-v2", sdkVersion: SDK_VERSION, backend: "onnxruntime-node",
    });
    expect(tilawa.capabilities).toEqual(seen[0]);
    s.dispose();
  });

  it("resolves the policy with every default filled in", () => {
    expect(tilawa.startFreeRecitation().policy).toEqual({
      countSelfCorrections: false, confirm: { after: "delay", ms: 2500 }, minConfidence: 0.6, evidenceMs: 40,
    });
    const s = tilawa.startMemorization({ surah: 18, fromAyah: 60, toAyah: 70 }, { confirm: { after: "next-word" } });
    expect(s.policy.confirm).toEqual({ after: "next-word" });
    expect(s.mode).toBe("memorization");
    expect(s.passage).toMatchObject({ surah: 18, fromAyah: 60, toAyah: 70, from: { surah: 18, ayah: 60, word: 1 } });
    expect(tilawa.startFreeRecitation().passage).toBeNull();
  });

  it("declares inclusive ayah endpoints across surahs while preserving the single-surah shape", () => {
    const range: MemorizationRange = { from: { surah: 112, ayah: 4 }, to: { surah: 113, ayah: 1 } };
    const s = tilawa.startMemorization(range);
    expect(s.passage).toMatchObject({
      surah: 112, fromAyah: 4, toSurah: 113, toAyah: 1,
      from: { surah: 112, ayah: 4, word: 1 }, to: { surah: 113, ayah: 1 },
    });
    const single = tilawa.startMemorization({ surah: 112, fromAyah: 4, toAyah: 4 });
    expect(single.passage).toMatchObject({ surah: 112, fromAyah: 4, toAyah: 4 });
    expect(single.passage).not.toHaveProperty("toSurah");
    expect(() => tilawa.startMemorization({ from: range.to, to: range.from })).toThrow(RangeError);
    s.dispose();
    single.dispose();
  });

  it("forwards optional omission confirmation to the checker through a public session", async () => {
    const t = await tinyTilawa({ modelDir: tinyV2Dir });
    const index = loadReferenceIndex(asset<ReferenceAssetV3>("ref-v3.json"));
    const from = { surah: 2, ayah: 255, word: 1 };
    const target = { surah: 2, ayah: 255, word: 23 };
    const to = { surah: 2, ayah: 257, word: 5 };
    const locate = (r: WordRef) => index.words.find(w => w.surah === r.surah && w.ayah === r.ayah && w.word === r.word)!;
    const word = locate(target);
    const { evidence } = syntheticFixture(index, {
      id: "public-confirm-omission", from, to, chunkSize: 2,
      edits: [{ kind: "del", at: word.start - locate(from).start, count: word.end - word.start }],
    });
    const passage = { surah: 2, fromAyah: 255, toAyah: 257 };
    const confirmation = (policy?: SessionPolicy) => {
      const s = t.startMemorization(passage, policy);
      for (const chunk of evidence) s.pushEvidence(chunk);
      s.endEvidence();
      const mistake = s.mistakes().find(e => e.errorClass === "omitted_word");
      s.dispose();
      expect(mistake?.location).toEqual(target);
      return mistake!.timeMs;
    };
    try {
      expect(confirmation({ confirmOmission: { afterWords: 2 } })).toBeLessThan(confirmation());
      expect(() => t.startMemorization(passage, { confirmOmission: { afterWords: 0 } })).toThrow(RangeError);
    } finally {
      await t.dispose();
    }
  });

  it("locks on a declared opening word by default and distinguishes the wider search's cursor from its span start", async () => {
    const t = await tinyTilawa({ modelDir: tinyV2Dir });
    const passage = { surah: 1, fromAyah: 1, toAyah: 7 };
    const opening = { surah: 1, ayah: 1, word: 1 };
    const index = loadReferenceIndex(asset<ReferenceAssetV3>("ref-v3.json"));
    const { evidence } = syntheticFixture(index, {
      id: "declared-opening", from: opening, to: { surah: 1, ayah: 2, word: 4 },
    });
    const firstLock = (policy?: SessionPolicy) => {
      const s = t.startMemorization(passage, policy);
      const events = [...evidence.flatMap((chunk) => s.pushEvidence(chunk)), ...s.endEvidence()];
      s.dispose();
      return events.find((e): e is PositionEvent => e.type === "position" && e.state === "locked")?.observed[0];
    };

    try {
      expect(firstLock()).toMatchObject({ word: opening, span: { start: opening, end: opening } });
      const widerSearch = firstLock({ refinements: { declaredStart: false } });
      expect(widerSearch?.word).toMatchObject({ surah: 1, ayah: 1 });
      expect(widerSearch?.word.word).toBeGreaterThan(opening.word);
      expect(widerSearch?.span.start).toEqual(opening);
      expect(widerSearch?.span.end).toEqual(widerSearch?.word);
    } finally {
      await t.dispose();
    }
  });

  it("dispose() drops subscribers and rejects queued pushes", async () => {
    const s = tilawa.startFreeRecitation();
    const seen: EngineEvent[] = [];
    s.subscribe((e) => seen.push(e));
    const running = s.pushAudio(second, 16000);
    const queued = [s.pushAudio(second, 16000), s.pushAudio(second, 16000), s.end()];
    let ended = 0;
    s.onEnded(() => ended++);
    s.dispose();
    expect(s.state).toBe("disposed");
    expect(ended).toBe(1);
    for (const q of queued) await expect(q).rejects.toBeInstanceOf(SessionEndedError);
    await running;
    await s.idle();
    expect(seen).toHaveLength(1);
    await expect(s.pushAudio(second, 16000)).rejects.toBeInstanceOf(SessionEndedError);
    await expect(s.end()).rejects.toBeInstanceOf(SessionEndedError);
    expect(s.mistakes()).toEqual([]);
    s.dispose();
  });

  it("an inference failure rejects that push with the backend error and ends the session", async () => {
    const err = new Error("backend exploded");
    const loaded = await loadNodeModel(tinyDir);
    await loaded.backend.release();
    loaded.backend = { name: "broken", run: async () => { throw err; }, release: async () => {} };
    const broken = await tinyTilawa({ model: loaded });
    const b = broken.startFreeRecitation();
    let ended = 0;
    b.onEnded(() => ended++);
    const first = b.pushAudio(second, 16000);
    const next = b.pushAudio(second, 16000);
    await expect(first).rejects.toBe(err);
    await expect(next).rejects.toBeInstanceOf(SessionEndedError);
    expect(b.state).toBe("ended");
    expect(ended).toBe(1);
    await expect(b.end()).resolves.toEqual([]);
    await broken.dispose();
  });

  it("idle() resolves once queued work is done; onEnded fires once when end() completes", async () => {
    const s = tilawa.startFreeRecitation();
    await s.idle();
    let done = 0;
    s.pushAudio(second, 16000).then(() => done++);
    s.pushAudio(second, 16000).then(() => done++);
    await s.idle();
    expect(done).toBe(2);
    let ended = 0;
    s.onEnded(() => ended++);
    const off = s.onEnded(() => ended += 100);
    off();
    await s.end();
    expect(ended).toBe(1);
    s.dispose();
    expect(ended).toBe(1);
    s.onEnded(() => ended++);
    expect(ended).toBe(2);
  });

  it("a throwing subscriber doesn't stop other subscribers or the session", async () => {
    // Subscriber errors are rethrown from a microtask; catch them here instead of failing the run.
    const errors: unknown[] = [];
    const spy = vi.spyOn(globalThis, "queueMicrotask").mockImplementation((f) => {
      try {
        f();
      } catch (e) {
        errors.push(e);
      }
    });
    const s = tilawa.startFreeRecitation();
    let first = true;
    s.subscribe(() => {
      if (first) return void (first = false);
      throw new Error("subscriber bug");
    });
    const seen: EngineEvent[] = [];
    s.subscribe((e) => seen.push(e));
    const out: EngineEvent[] = [];
    for (let a = 0; a < clip.samples.length; a += 8000) out.push(...(await s.pushAudio(clip.samples.subarray(a, a + 8000), clip.sampleRate)));
    out.push(...(await s.end()));
    spy.mockRestore();
    expect(out.length).toBeGreaterThan(0);
    expect(seen.slice(1)).toEqual(out);
    expect(errors).toHaveLength(out.length);
  });

  it("tilawa.dispose() disposes open sessions and refuses new ones", async () => {
    const t = await tinyTilawa();
    const s = t.startFreeRecitation();
    await t.dispose();
    expect(s.state).toBe("disposed");
    expect(() => t.startFreeRecitation()).toThrow();
    await t.dispose();
  });
});
