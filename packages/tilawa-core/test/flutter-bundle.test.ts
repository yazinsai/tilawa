import { readFileSync } from "node:fs";
import { expect, it } from "vitest";

const { bundle } = (await import(new URL("../scripts/build-browser.mjs", import.meta.url).href)) as { bundle(): Promise<string> };

it("the Flutter plugin's web host ships this build of @tilawa/core/web", async () => {
  const shipped = readFileSync(new URL("../../tilawa-flutter/assets/tilawa-web.js", import.meta.url), "utf8");
  expect(shipped === (await bundle()), "packages/tilawa-flutter has a stale web bundle: run `npm run sync-flutter` here").toBe(true);
});
