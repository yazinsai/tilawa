import { expect, test } from "vitest";
import { createApp } from "../server/app";

const { app } = createApp({ ...process.env });

test("surah 36 returns its 83 ayahs with caching headers", async () => {
  const res = await app.request("/api/transliteration/36");
  expect(res.status).toBe(200);
  expect(res.headers.get("cache-control")).toBe("public, max-age=86400");
  expect(res.headers.get("etag")).toMatch(/^"[0-9a-f]{32}"$/);
  const body = await res.json();
  expect(body.surah).toBe(36);
  expect(body.words).toHaveLength(83);
  expect(body.words[0].length).toBeGreaterThan(0);
});

test.each(["0", "115", "abc", "1.5", "-1", "1e1"])("surah %s is a 404", async (s) => {
  expect((await app.request(`/api/transliteration/${s}`)).status).toBe(404);
});

test("a repeat request with the ETag returns 304", async () => {
  const first = await app.request("/api/transliteration/1");
  const etag = first.headers.get("etag")!;
  const again = await app.request("/api/transliteration/1", { headers: { "If-None-Match": etag } });
  expect(again.status).toBe(304);
  expect(await again.text()).toBe("");
  expect((await app.request("/api/transliteration/1", { headers: { "If-None-Match": '"other"' } })).status).toBe(200);
});
