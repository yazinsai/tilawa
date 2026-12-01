import { afterEach, beforeEach, expect, it, vi } from "vitest";

const load = async () => {
  vi.resetModules();
  return import("../src/lib/transliteration");
};

const reply = (words: string[][]) => new Response(JSON.stringify({ surah: 1, words }), { status: 200 });

function storage(initial: Record<string, string> = {}) {
  const data = new Map(Object.entries(initial));
  vi.stubGlobal("localStorage", { getItem: (k: string) => data.get(k) ?? null, setItem: (k: string, v: string) => void data.set(k, v) });
  return data;
}

beforeEach(() => storage());
afterEach(() => vi.unstubAllGlobals());

it("starts off, and the choice is saved and read back on the next visit", async () => {
  const data = storage();
  let m = await load();
  expect(m.isOn()).toBe(false);
  m.setOn(true);
  expect(m.isOn()).toBe(true);
  expect(data.get("tilawa.transliteration")).toBe("1");
  m = await load();
  expect(m.isOn()).toBe(true);
  m.setOn(false);
  m = await load();
  expect(m.isOn()).toBe(false);
});

it("with storage blocked it starts off and still toggles for the visit", async () => {
  const blocked = () => {
    throw new DOMException("blocked", "SecurityError");
  };
  vi.stubGlobal("localStorage", { getItem: blocked, setItem: blocked });
  const m = await load();
  expect(m.isOn()).toBe(false);
  m.setOn(true);
  expect(m.isOn()).toBe(true);
  m.setOn(false);
  expect(m.isOn()).toBe(false);
});

it("fetches each surah once and shares the answer", async () => {
  const fetchMock = vi.fn(async (url: string) => reply([[url]]));
  vi.stubGlobal("fetch", fetchMock);
  const m = await load();
  const [a, b] = await Promise.all([m.surahWords(36), m.surahWords(36)]);
  expect(a).toEqual([["/api/transliteration/36"]]);
  expect(b).toBe(a);
  expect(await m.surahWords(36)).toBe(a);
  await m.surahWords(1);
  expect(fetchMock.mock.calls.map((c) => c[0])).toEqual(["/api/transliteration/36", "/api/transliteration/1"]);
});

it("retries a failed surah on the next call, and keeps the first success", async () => {
  const fetchMock = vi
    .fn()
    .mockRejectedValueOnce(new TypeError("offline"))
    .mockResolvedValueOnce(new Response("nope", { status: 500 }))
    .mockImplementation(async () => reply([["al-ḥamdu"]]));
  vi.stubGlobal("fetch", fetchMock);
  const m = await load();
  await expect(m.surahWords(1)).rejects.toThrow();
  await expect(m.surahWords(1)).rejects.toThrow("HTTP 500");
  expect(await m.surahWords(1)).toEqual([["al-ḥamdu"]]);
  await m.surahWords(1);
  expect(fetchMock).toHaveBeenCalledTimes(3);
});

it("keeps the book switch apart from the first: off by default, its own saved choice", async () => {
  const data = storage();
  let m = await load();
  expect(m.isBookOn()).toBe(false);
  m.setBookOn(true);
  expect(m.isBookOn()).toBe(true);
  expect(m.isOn()).toBe(false);
  expect(data.get("tilawa.transliterationBook")).toBe("1");
  expect(data.has("tilawa.transliteration")).toBe(false);
  m = await load();
  expect(m.isBookOn()).toBe(true);
  expect(m.isOn()).toBe(false);
  m.setOn(true);
  m.setBookOn(false);
  m = await load();
  expect([m.isOn(), m.isBookOn()]).toEqual([true, false]);
});

it("reads the book switch as off when storage throws", async () => {
  vi.stubGlobal("localStorage", { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } });
  const m = await load();
  expect(m.isBookOn()).toBe(false);
  m.setBookOn(true);
  expect(m.isBookOn()).toBe(true);
});

it("book text size: starts at step 1, stays within its bounds, and is saved for the next visit", async () => {
  const tr = await load();
  expect(tr.bookSize()).toBe(1);
  expect(tr.bookScale(1)).toBe(1);
  tr.setBookSize(3);
  expect(tr.bookSize()).toBe(3);
  tr.setBookSize(99);
  expect(tr.bookSize()).toBe(tr.BOOK_MAX_STEP);
  tr.setBookSize(0);
  expect(tr.bookSize()).toBe(1);
  tr.setBookSize(2);
  expect(tr.bookScale(2)).toBeGreaterThan(1);
  expect((await load()).bookSize()).toBe(2);
});

it("book text size: junk in storage reads as step 1, and blocked storage still steps for the visit", async () => {
  vi.stubGlobal("localStorage", { getItem: () => "banana", setItem: () => {} });
  expect((await load()).bookSize()).toBe(1);
  const blocked = () => { throw new Error("blocked"); };
  vi.stubGlobal("localStorage", { getItem: blocked, setItem: blocked });
  const tr = await load();
  expect(tr.bookSize()).toBe(1);
  tr.setBookSize(4);
  expect(tr.bookSize()).toBe(4);
});
