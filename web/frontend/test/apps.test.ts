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

  it("serves the Arabic page right to left, linked to the English one", async () => {
    const html = await (await createApps().request("/ar/apps")).text();
    expect(html).toContain('<html lang="ar" dir="rtl">');
    expect(html).toContain(APPS[0].ar);
    expect(html).toContain('href="/apps" lang="en"');
  });

  it("lists Tilawa for Android with a localized web app link and no X post", async () => {
    const app = createApps();
    const pages = [["/apps", "Open web app", "On X"], ["/ar/apps", "افتح تطبيق الويب", "على X"]] as const;
    for (const [path, webApp, onX] of pages) {
      const html = await (await app.request(path)).text();
      expect(html).toContain('id="tilawa-android"');
      expect(html).toContain('href="https://0br19n.github.io/tilawa-web/"');
      expect(html).toContain(`href="https://0br19n.github.io/tilawa-web/app/" target="_blank" rel="noopener">${webApp}</a>`);
      expect(html).toContain('href="https://github.com/0Br19n/tilawa-web"');
      expect(html).not.toContain(`aria-label="تلاوة (Tilawa for Android) ${onX}"`);
    }
  });
});
