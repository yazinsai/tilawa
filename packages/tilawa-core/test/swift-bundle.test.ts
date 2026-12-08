import { readFileSync } from "node:fs";
import { expect, it } from "vitest";

const { bundle } = (await import(new URL("../scripts/build-embedded.mjs", import.meta.url).href)) as { bundle(): Promise<string> };

it("the Swift SDK ships this build of @tilawa/core/embedded", async () => {
  const shipped = readFileSync(new URL("../../tilawa-swift/Sources/Tilawa/Resources/tilawa-embedded.js", import.meta.url), "utf8");
  expect(shipped === (await bundle()), "packages/tilawa-swift has a stale engine: run `npm run sync-swift` here").toBe(true);
});

it("the native SDKs send reports to TILAWA_REPORTS_ENDPOINT by default", async () => {
  const { TILAWA_REPORTS_ENDPOINT } = await import("../src/report/index.js");
  for (const file of ["tilawa-swift/Sources/Tilawa/Report.swift", "tilawa-android/tilawa/src/main/kotlin/dev/tilawa/Tilawa.kt", "tilawa-flutter/lib/tilawa_sdk.dart"])
    expect(readFileSync(new URL(`../../${file}`, import.meta.url), "utf8"), file).toContain(`"${TILAWA_REPORTS_ENDPOINT}"`.replace(/"/g, file.endsWith(".dart") ? "'" : '"'));
});
