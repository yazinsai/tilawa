import { readFileSync } from "node:fs";
import { expect, it } from "vitest";

const { bundle } = (await import(new URL("../scripts/build-embedded.mjs", import.meta.url).href)) as { bundle(): Promise<string> };

it("the Swift SDK ships this build of @tilawa/core/embedded", async () => {
  const shipped = readFileSync(new URL("../../tilawa-swift/Sources/Tilawa/Resources/tilawa-embedded.js", import.meta.url), "utf8");
  expect(shipped === (await bundle()), "packages/tilawa-swift has a stale engine: run `npm run sync-swift` here").toBe(true);
});
