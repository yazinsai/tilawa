import { describe, expect, it } from "vitest";
import { existsSync } from "node:fs";
import { APPS, createApps } from "../server/apps";

describe("/apps", () => {
  it("lists every app with its screenshot and icon on disk", async () => {
    const html = await (await createApps().request("/apps")).text();
    for (const a of APPS) {
      expect(html).toContain(`id="${a.slug}"`);
      expect(existsSync(`public${a.shot}`)).toBe(true);
      if (a.icon) expect(existsSync(`public${a.icon}`)).toBe(true);
    }
  });
});
