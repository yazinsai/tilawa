import { createHmac } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { createBlog, faqFromMarkdown, renderMarkdown, renderMarkdownWithWidgets, verifySignature } from "../server/blog";
import { LOCAL_POSTS } from "../server/blog-posts";
import { type LocalArticle, WIDGET_IDS, wordCount } from "../server/blog-posts/types";
import { WIDGET_CSS } from "../server/blog-widgets-css";
import { REGISTRY } from "../src/blog-widgets";

const article = {
  slug: "memorize-faster",
  headline: "How to memorize faster",
  excerpt: "A short guide.",
  coverImage: "https://cdn.example/cover.png",
  publishedAt: "2026-11-27T09:00:00.000Z",
  updatedAt: "2026-11-27T09:00:00.000Z",
  content: "# How to memorize faster\n\nIntro <script>alert(1)</script>\n\n![a rehal](A photo of a rehal)\n\n![missing](never generated)\n\n## Step one",
  images: [{ url: "https://cdn.example/rehal.png", alt: "Rehal", originalPrompt: "A photo of a rehal", status: "ready" }],
};

function fakeApi(localPosts?: ReadonlyMap<string, LocalArticle>) {
  const calls: string[] = [];
  const fetch = (async (url: string) => {
    calls.push(url);
    if (url.endsWith("/articles?limit=200")) return Response.json({ items: [article] });
    if (url.endsWith("/articles/memorize-faster")) return Response.json(article);
    return new Response("{}", { status: 404 });
  }) as typeof globalThis.fetch;
  return { calls, app: createBlog({ apiKey: "k", webhookSecret: "s", apiUrl: "https://rf/api/v1", fetch, localPosts }) };
}

describe("renderMarkdown", () => {
  const html = renderMarkdown(article);
  it("swaps image prompts for generated URLs and drops failed ones", () => {
    expect(html).toContain('src="https://cdn.example/rehal.png"');
    expect(html).not.toContain("never generated");
  });
  it("escapes raw HTML and drops the duplicate leading headline", () => {
    expect(html).not.toContain("<script>");
    expect(html).not.toContain("<h1>");
    expect(html).toContain(`<h2 id="step-one">Step one<a class="anchor"`);
  });
});

describe("technical posts", () => {
  const content = [
    "# Title", "", "Intro.", "",
    "![A pipeline](/blog/x/pipeline.svg \"Audio in, phonemes out.\")", "",
    "## What it is", "", "Text.", "",
    "## The numbers", "", "| a | b |", "|---|---|", "| 1 | 2 |", "",
    "## How it *works*", "", "```ts", "const x = 1;", "```", "",
    "## FAQ", "", "### Is it free?", "", "Yes, MIT.", "", "### Does it work [offline](https://x)?", "", "Yes.", "", "It never uploads.", "", "---", "", "Try it.", "",
    "## The numbers", "", "Again.",
  ].join("\n");
  const html = renderMarkdown({ content });
  it("turns a lone image into a captioned figure and keeps site-relative images", () => {
    expect(html).toContain('<figure><img src="/blog/x/pipeline.svg" alt="A pipeline" loading="lazy" decoding="async" /><figcaption>Audio in, phonemes out.</figcaption></figure>');
  });
  it("gives headings unique ids and a contents list before the first section", () => {
    expect(html).toContain('<h2 id="how-it-works">How it <em>works</em><a class="anchor" href="#how-it-works"');
    expect(html).toContain('id="the-numbers-2"');
    expect(html.indexOf('<nav class="toc"')).toBeLessThan(html.indexOf("<h2"));
    expect(html).toContain('<li><a href="#how-it-works">How it <em>works</em></a></li>');
  });
  it("skips the contents list on short posts", () => {
    expect(renderMarkdown({ content: "Intro\n\n## One\n\nx" })).not.toContain('class="toc"');
  });
  it("reads FAQ pairs from the FAQ section only", () => {
    expect(faqFromMarkdown(content)).toEqual([
      { q: "Is it free?", a: "Yes, MIT." },
      { q: "Does it work offline?", a: "Yes. It never uploads." },
    ]);
  });
});

describe("verifySignature", () => {
  const sign = (ts: string) => "sha256=" + createHmac("sha256", "s").update(`${ts}.d1.{}`).digest("hex");
  it("accepts RankFirst's signature and rejects tampering or stale timestamps", () => {
    const now = Date.now();
    expect(verifySignature("s", "{}", sign(String(now)), String(now), "d1", now)).toBe(true);
    expect(verifySignature("s", "{ }", sign(String(now)), String(now), "d1", now)).toBe(false);
    expect(verifySignature("s", "{}", sign(String(now - 600_000)), String(now - 600_000), "d1", now)).toBe(false);
  });
});

describe("blog routes", () => {
  it("links matching v5 translations and sets Arabic reading direction", async () => {
    const app = createBlog({});
    const ar = await (await app.request("/blog/tilawa-v5-ar")).text();
    expect(ar).toContain('<html lang="ar" dir="rtl">');
    expect(ar).toContain('href="/blog/tilawa-v5" lang="en"');
    expect(ar).toContain('data-widget="v5-results-ar"');
    expect(ar).not.toContain('class="release"');
    const en = await (await app.request("/blog/tilawa-v5")).text();
    expect(en).toContain('href="/blog/tilawa-v5-ar" lang="ar"');
    expect(en).not.toContain('class="release"');
  });

  it("lists posts, renders a post with JSON-LD, 404s unknown slugs", async () => {
    const { app } = fakeApi();
    expect(await (await app.request("/blog")).text()).toContain('href="/blog/memorize-faster"');
    const post = await (await app.request("/blog/memorize-faster")).text();
    expect(post).toContain('"@type":"BlogPosting"');
    expect(post).not.toContain('"@type":"FAQPage"');
    expect(post).toContain('<link rel="canonical" href="https://tilawa.dev/blog/memorize-faster" />');
    expect(post).toContain('<img class="cover" src="https://cdn.example/cover.png"');
    expect(post).toContain('href="/ar/"'); // the site header, not a blog-only one
    expect(post).toContain('class="cta"');
    expect(post).toContain('href="/blog/tilawa-v5"'); // release banner
    expect((await app.request("/blog/nope")).status).toBe(404);
    expect(await (await app.request("/sitemap.xml")).text()).toContain("<loc>https://tilawa.dev/blog/memorize-faster</loc>");
  });

  it("caches API reads until a signed webhook arrives", async () => {
    const { app, calls } = fakeApi();
    await app.request("/blog");
    await app.request("/blog");
    expect(calls).toHaveLength(1);
    expect((await app.request("/api/rankfirst/webhook", { method: "POST", body: "{}" })).status).toBe(401);
    const ts = String(Date.now());
    const sig = "sha256=" + createHmac("sha256", "s").update(`${ts}.d1.{}`).digest("hex");
    const res = await app.request("/api/rankfirst/webhook", { method: "POST", body: "{}", headers: { "x-rankfirst-signature": sig, "x-rankfirst-timestamp": ts, "x-rankfirst-delivery-id": "d1" } });
    expect(res.status).toBe(200);
    await app.request("/blog");
    expect(calls).toHaveLength(2);
  });
});

describe("widgets", () => {
  const content = [
    "Intro.", "",
    "## One", "", ":::widget hifz-pace-calculator", "",
    "## Two", "", ":::widget hifz-pace-calculator", "",
    "## Three", "", ":::widget evil-script", "", ":::widget <img src=x onerror=alert(1)>", "",
    "```md", ":::widget hifz-readiness-check", "```", "",
    "## FAQ", "", "### How long?", "", "About two years.", "", ":::widget tilawa-model-picker",
  ].join("\n");
  const { html, widgets } = renderMarkdownWithWidgets({ content });
  it("renders a known widget's frame with a no-JS fallback, outside the contents list", () => {
    expect(widgets).toEqual(["hifz-pace-calculator", "hifz-pace-calculator", "tilawa-model-picker"]);
    expect(html).toContain('<section class="tw-widget" data-widget="hifz-pace-calculator" aria-labelledby="tw-title-hifz-pace-calculator"><header class="tw-head"><p class="tw-kicker">');
    expect(html).toContain('id="tw-title-hifz-pace-calculator-2"');
    expect(html).toMatch(/<div class="tw-mount"><\/div><noscript><p class="tw-note">Turn on JavaScript/);
    const toc = html.slice(html.indexOf('<nav class="toc"'), html.indexOf("</nav>"));
    expect(toc).toContain('href="#one"');
    expect(toc).not.toContain("tw-");
    expect(faqFromMarkdown(content)).toEqual([{ q: "How long?", a: "About two years." }]);
  });
  it("leaves unknown ids and code blocks as text", () => {
    expect(html).toContain("<p>:::widget evil-script</p>");
    expect(html).not.toContain('data-widget="evil-script"');
    expect(html).not.toContain("<img src=x");
    expect(html).toContain(":::widget hifz-readiness-check\n</code></pre>");
    expect(html.match(/data-widget=/g)).toHaveLength(3);
  });
  it("counts words without widget lines or code", () => {
    expect(wordCount("Two words.\n\n:::widget hifz-pace-calculator\n\n```ts\nconst x = 1;\n```\n\n## And — more")).toBe(4);
  });
});

describe("local posts", () => {
  const local = (slug: string, publishedAt: string, extra: Partial<LocalArticle> = {}): LocalArticle => ({
    slug, headline: `Local ${slug}`, excerpt: `Local excerpt ${slug}`, coverImage: null, publishedAt, updatedAt: publishedAt, keyword: null, content: "Hello there.", ...extra,
  });
  const posts = new Map([
    ["memorize-faster", local("memorize-faster", "2026-12-01T00:00:00.000Z", { coverImage: "/blog/memorize-faster/cover.png", content: "Intro.\n\n:::widget hifz-pace-calculator" })],
    ["old-local", local("old-local", "2025-01-01T00:00:00.000Z")],
  ]);
  const count = (s: string, sub: string) => s.split(sub).length - 1;

  it("serves a local post in place of RankFirst's, with absolute share images and its widget assets", async () => {
    const { app, calls } = fakeApi(posts);
    const post = await (await app.request("/blog/memorize-faster")).text();
    expect(post).toContain("<h1>Local memorize-faster</h1>");
    expect(post).not.toContain("How to memorize faster");
    expect(calls.some((u) => u.endsWith("/articles/memorize-faster"))).toBe(false);
    expect(post).toContain('<img class="cover" src="/blog/memorize-faster/cover.png"');
    expect(post).toContain('<meta property="og:image" content="https://tilawa.dev/blog/memorize-faster/cover.png" />');
    expect(post).toContain('"image":"https://tilawa.dev/blog/memorize-faster/cover.png"');
    expect(post).toContain('"wordCount":1');
    expect(post).toContain('<script type="module" src="/blog/widgets.js"></script>');
    expect(post).toContain(WIDGET_CSS);

    const plain = await (await app.request("/blog/old-local")).text();
    expect(plain).toContain("<h1>Local old-local</h1>");
    expect(plain).not.toContain("widgets.js");
    expect(plain).not.toContain(".tw-widget{");
  });

  it("lists each slug once, newest first, in the index, RSS and sitemap", async () => {
    const { app } = fakeApi(posts);
    const index = await (await app.request("/blog")).text();
    expect(count(index, 'href="/blog/memorize-faster"')).toBe(1);
    expect(index).toContain("Local excerpt memorize-faster");
    expect(index).not.toContain("How to memorize faster");
    expect(index.indexOf('href="/blog/memorize-faster"')).toBeLessThan(index.indexOf('href="/blog/old-local"'));
    const rss = await (await app.request("/blog/rss.xml")).text();
    expect(count(rss, "<link>https://tilawa.dev/blog/memorize-faster</link>")).toBe(1);
    expect(rss).toContain("<title>Local memorize-faster</title>");
    const sitemap = await (await app.request("/sitemap.xml")).text();
    expect(count(sitemap, "<loc>https://tilawa.dev/blog/memorize-faster</loc>")).toBe(1);
    expect(sitemap).toContain("<loc>https://tilawa.dev/blog/old-local</loc>");
  });

  it("leaves /blog/widgets.js to the static files", async () => {
    const { app, calls } = fakeApi(posts);
    await app.request("/blog/widgets.js");
    expect(calls.some((u) => u.includes("widgets"))).toBe(false);
  });
});

describe("curated published posts", () => {
  const publicDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../public");
  const expectedSlugs = [
    "5-online-hifz-programs-that-actually-build-retention",
    "7-best-learn-quran-apps-compared-tajweed-hifz",
    "7-best-quran-memorization-apps-compared-retention",
    "how-long-does-it-take-memorize-quran-find-your-pace",
    "how-read-quran-5-simple-steps",
    "how-recite-quran-fluently-5-simple-steps",
    "tilawa-v2",
    "tilawa-v5",
    "tilawa-v5-ar",
    "what-hifz-how-know-if-youre-ready-start",
  ];

  it("includes all published posts and registers a mounter for every widget", () => {
    expect([...LOCAL_POSTS.keys()].sort()).toEqual(expectedSlugs);
    for (const id of WIDGET_IDS) expect(typeof REGISTRY[id]).toBe("function");
  });

  it("uses existing assets, valid widgets, clean prose and FAQ schema across every post", async () => {
    const app = createBlog({});
    const usedWidgets = new Set<string>();
    const slop = /\b(crucial|delve|enhance|foster|landscape|pivotal|showcase|testament|underscore|vibrant|additionally|leverage|utilize|boasts|serves as)\b/i;

    for (const post of LOCAL_POSTS.values()) {
      expect(post.coverImage).toBeTruthy();
      expect(post.coverImage, `${post.slug} cover should be a raster image for social previews`).toMatch(/\.(png|jpe?g|webp)$/i);
      const coverPath = path.join(publicDir, post.coverImage!.replace(/^\//, ""));
      expect(existsSync(coverPath), `missing cover for ${post.slug}: ${coverPath}`).toBe(true);

      const { html, widgets } = renderMarkdownWithWidgets(post);
      expect(widgets.length, `${post.slug} should embed at least one widget`).toBeGreaterThanOrEqual(1);
      for (const w of widgets) usedWidgets.add(w);

      // No unrendered widget lines or em-dashes in prose.
      expect(html, `${post.slug} has unrendered widget directive`).not.toContain(":::widget");
      expect(post.content, `${post.slug} contains an em-dash`).not.toContain("—");
      expect(slop.test(post.content), `${post.slug} contains banned AI buzzword`).toBe(false);

      // Every inline image path exists on disk, never duplicates the cover, and SVGs have accessible metadata.
      const imgs = [...html.matchAll(/<img[^>]+src="([^"]+)"/g)].map((m) => m[1]);
      expect(imgs.length, `${post.slug} should include inline illustrations`).toBeGreaterThanOrEqual(2);
      for (const src of imgs) {
        expect(src, `${post.slug} repeats its cover inside the body`).not.toBe(post.coverImage);
        expect(src.startsWith("/blog/"), `${post.slug} uses external image ${src}`).toBe(true);
        const filePath = path.join(publicDir, src.replace(/^\//, ""));
        expect(existsSync(filePath), `missing inline asset for ${post.slug}: ${filePath}`).toBe(true);
        if (filePath.endsWith(".svg")) {
          const svg = readFileSync(filePath, "utf8");
          expect(svg).toContain('role="img"');
          expect(svg).toContain("<title>");
          expect(svg).toContain("prefers-reduced-motion");
        }
      }

      // FAQ schema present and post route returns 200 with widget bundle.
      const faq = faqFromMarkdown(post.content);
      expect(faq.length, `${post.slug} should have at least 4 FAQ items`).toBeGreaterThanOrEqual(4);
      const res = await app.request(`/blog/${post.slug}`);
      expect(res.status).toBe(200);
      const pageHtml = await res.text();
      expect(pageHtml).toContain('"@type":"FAQPage"');
      expect(pageHtml).toContain('<script type="module" src="/blog/widgets.js"></script>');
    }

    expect([...usedWidgets].sort()).toEqual([...WIDGET_IDS].sort());
  });
});

describe("llms.txt", () => {
  it("serves an llmstxt.org index as UTF-8 text, with the SDK version and every blog post", async () => {
    const { app } = fakeApi();
    const res = await app.request("/llms.txt");
    expect(res.headers.get("content-type")).toMatch(/^text\/plain; ?charset=utf-8$/i);
    const text = await res.text();
    expect(text).toMatch(/^# Tilawa\n\n> \S/);
    expect(text).toMatch(/`@tilawa\/core` on npm, version \d+\.\d+\.\d+\./);
    expect(text).toContain("## SDK docs");
    expect(text).toContain("- [How to memorize faster](https://tilawa.dev/blog/memorize-faster): A short guide.");
    expect(text).toContain("(https://tilawa.dev/blog/tilawa-v2)"); // a local post
  });

  it("serves the full text with the latest release notes and the README, headings under its own H1", async () => {
    const { app } = fakeApi();
    const res = await app.request("/llms-full.txt");
    expect(res.headers.get("content-type")).toMatch(/^text\/plain; ?charset=utf-8$/i);
    const text = await res.text();
    expect(text.match(/^# /gm)).toHaveLength(1);
    expect(text).toMatch(/^## Latest release: @tilawa\/core \d+\.\d+\.\d+$/m);
    expect(text).toContain("### Install");
    expect(text).toContain('import { createTilawa } from "@tilawa/core/web";');
    expect(text).not.toContain("[!IMPORTANT]");
  });
});
