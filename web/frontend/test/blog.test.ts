import { createHmac } from "node:crypto";
import { describe, expect, it } from "vitest";
import { createBlog, faqFromMarkdown, renderMarkdown, verifySignature } from "../server/blog";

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

function fakeApi() {
  const calls: string[] = [];
  const fetch = (async (url: string) => {
    calls.push(url);
    if (url.endsWith("/articles?limit=200")) return Response.json({ items: [article] });
    if (url.endsWith("/articles/memorize-faster")) return Response.json(article);
    return new Response("{}", { status: 404 });
  }) as typeof globalThis.fetch;
  return { calls, app: createBlog({ apiKey: "k", webhookSecret: "s", apiUrl: "https://rf/api/v1", fetch }) };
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
    expect(post).toContain('href="/blog/tilawa-v2"'); // release banner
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
