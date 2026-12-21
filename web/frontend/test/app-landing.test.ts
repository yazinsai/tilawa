import { existsSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { createApp } from "../server/app";
import { LINKS } from "../server/app-landing";

const tmp = mkdtempSync(join(tmpdir(), "tilawa-app-landing-"));
const { app } = createApp({ HELP_DATA_DIR: join(tmp, "help"), STORAGE_DIR: join(tmp, "reports") });
const get = (path: string) => app.request(path);
const html = async (path: string) => (await get(path)).text();

const meta = (doc: string, key: string) => doc.match(new RegExp(`<meta (?:name|property)="${key}" content="([^"]*)"`))?.[1];
const link = (doc: string, rel: string, hreflang?: string) =>
  doc.match(new RegExp(`<link rel="${rel}"${hreflang ? ` hreflang="${hreflang}"` : ""} href="([^"]*)"`))?.[1];
const jsonLd = (doc: string) => JSON.parse(doc.match(/<script type="application\/ld\+json">(.*?)<\/script>/s)![1]);
const pngSize = (file: string) => {
  const b = readFileSync(file);
  expect(b.subarray(1, 4).toString()).toBe("PNG");
  return [b.readUInt32BE(16), b.readUInt32BE(20)];
};

describe.each([
  { path: "/app", lang: "en", dir: "ltr", other: "/ar/app", og: "/app/og-app.png", locale: "en_US" },
  { path: "/ar/app", lang: "ar", dir: "rtl", other: "/app", og: "/app/og-app-ar.png", locale: "ar_AR" },
])("$path", ({ path, lang, dir, other, og, locale }) => {
  it("is served by the site with cross-origin isolation, and its trailing slash redirects", async () => {
    const res = await get(path);
    expect(res.status).toBe(200);
    expect(res.headers.get("cross-origin-embedder-policy")).toBe("require-corp");
    const doc = await res.text();
    expect(doc).toContain(`<html lang="${lang}" dir="${dir}">`);
    expect(doc).toContain(`href="${other}" lang="${lang === "en" ? "ar" : "en"}"`); // the language switch
    const slash = await get(`${path}/`);
    expect(slash.status).toBe(301);
    expect(slash.headers.get("location")).toBe(path);
  });

  it("links every install step to its exact store, TestFlight or Google page", async () => {
    const doc = await html(path);
    for (const url of Object.values(LINKS)) expect(doc).toContain(`href="${url}"`);
    expect(doc).toContain(lang === "en" ? "14 days" : "١٤ يومًا");
    expect(doc).toContain('data-track="tilawa-app-android-steps"');
  });

  it("has complete search and share metadata", async () => {
    const doc = await html(path);
    const url = `https://tilawa.dev${path}`;
    expect(doc).toMatch(/<title>[^<]{20,70}<\/title>/);
    expect(meta(doc, "description")!.length).toBeGreaterThan(80);
    expect(meta(doc, "robots")).toMatch(/^index, follow/);
    expect(link(doc, "canonical")).toBe(url);
    expect(link(doc, "alternate", "en")).toBe("https://tilawa.dev/app");
    expect(link(doc, "alternate", "ar")).toBe("https://tilawa.dev/ar/app");
    expect(link(doc, "alternate", "x-default")).toBe("https://tilawa.dev/app");
    expect(meta(doc, "og:type")).toBe("website");
    expect(meta(doc, "og:site_name")).toBe("Tilawa");
    expect(meta(doc, "og:url")).toBe(url);
    expect(meta(doc, "og:title")).toBeTruthy();
    expect(meta(doc, "og:description")).toBeTruthy();
    expect(meta(doc, "og:image")).toBe(`https://tilawa.dev${og}`);
    expect(meta(doc, "og:image:type")).toBe("image/png");
    expect(meta(doc, "og:image:width")).toBe("1200");
    expect(meta(doc, "og:image:height")).toBe("630");
    expect(meta(doc, "og:image:alt")).toBeTruthy();
    expect(meta(doc, "og:locale")).toBe(locale);
    expect(meta(doc, "og:locale:alternate")).toBe(locale === "en_US" ? "ar_AR" : "en_US");
    expect(meta(doc, "twitter:card")).toBe("summary_large_image");
    expect(meta(doc, "twitter:title")).toBe(meta(doc, "og:title"));
    expect(meta(doc, "twitter:description")).toBe(meta(doc, "og:description"));
    expect(meta(doc, "twitter:image")).toBe(`https://tilawa.dev${og}`);
    expect(meta(doc, "twitter:image:alt")).toBe(meta(doc, "og:image:alt"));
    expect(pngSize(`public${og}`)).toEqual([1200, 630]);
  });

  it("describes the app and its FAQ in structured data that matches the page", async () => {
    const doc = await html(path);
    const graph: Record<string, any>[] = jsonLd(doc)["@graph"];
    const sw = graph.find((n) => n["@type"] === "SoftwareApplication")!;
    expect(sw.operatingSystem).toMatch(/iOS.*Android/);
    expect(sw.offers).toMatchObject({ price: "0" });
    expect(sw.featureList.length).toBeGreaterThan(4);
    expect(sw.downloadUrl).toEqual([LINKS.appStore, LINKS.play]);
    for (const s of [sw.image, ...sw.screenshot]) expect(existsSync(`public${new URL(s).pathname}`)).toBe(true);
    const faq = graph.find((n) => n["@type"] === "FAQPage")!;
    const questions = [...doc.matchAll(/<summary>(.*?)<\/summary>/g)].map((m) => m[1]);
    expect(questions.length).toBeGreaterThanOrEqual(5);
    expect(faq.mainEntity.map((q: { name: string }) => q.name)).toEqual(questions);
    for (const q of faq.mainEntity) expect(q.acceptedAnswer.text).not.toMatch(/</);
  });

  it("only references /app assets that exist on disk", async () => {
    const doc = await html(path);
    const refs = new Set([...doc.matchAll(/(?:src|href|content)="(?:https:\/\/tilawa\.dev)?(\/app\/[^"#?]+)"/g)].map((m) => m[1]));
    expect(refs.size).toBeGreaterThanOrEqual(8); // screenshots, icon, QR codes, share card
    for (const r of refs) expect(existsSync(`public${r}`), r).toBe(true);
  });
});

describe("finding the app from the rest of the site", () => {
  it("lists both pages in the sitemap", async () => {
    const sitemap = await html("/sitemap.xml");
    expect(sitemap).toContain("<loc>https://tilawa.dev/app</loc>");
    expect(sitemap).toContain("<loc>https://tilawa.dev/ar/app</loc>");
    expect(sitemap).toContain("<loc>https://tilawa.dev/help/</loc>");
  });

  it("links to it from the header of the home pages and the server-rendered pages", async () => {
    expect(readFileSync("index.html", "utf8")).toContain('<a class="nav-app" href="/app">');
    expect(readFileSync("ar/index.html", "utf8")).toContain('<a class="nav-app" href="/ar/app">');
    expect(await html("/apps")).toContain('<a class="nav-app" href="/app">');
    expect(await html("/ar/apps")).toContain('<a class="nav-app" href="/ar/app">');
  });
});
