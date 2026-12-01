import { createHmac, timingSafeEqual } from "node:crypto";
import { Hono } from "hono";
import { Marked } from "marked";

/**
 * /blog: articles written and published by RankFirst (rankfirst.co), fetched from its v1 API and rendered here.
 * RankFirst calls POST /api/rankfirst/webhook when it publishes, which drops the cache.
 */

const SITE = "https://tilawa.dev";
const TTL_MS = 10 * 60 * 1000;

type Summary = { slug: string; headline: string; excerpt: string; coverImage: string | null; publishedAt: string | null };
type Article = Summary & { content: string; images?: { url?: string; alt?: string; originalPrompt?: string; status?: string }[]; updatedAt: string };

export type BlogConfig = { apiKey?: string; webhookSecret?: string; apiUrl?: string; fetch?: typeof fetch };

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

// Raw HTML in the model's markdown is shown as text, never run.
const marked = new Marked({ renderer: { html: ({ text }) => esc(text) } });

/** RankFirst writes image prompts as markdown image sources; swap each for its generated URL. */
export function renderMarkdown(article: Pick<Article, "content" | "images">): string {
  const urls = new Map((article.images ?? []).filter((i) => i.url && i.originalPrompt && (!i.status || i.status === "ready")).map((i) => [i.originalPrompt!.trim(), i]));
  const md = article.content
    .replace(/^\s*# .*\n+/, "") // the page renders the headline itself
    .replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (m, alt: string, src: string) => {
      if (/^(https?:|\/)/.test(src.trim())) return m;
      const img = urls.get(src.trim());
      return img ? `![${img.alt || alt}](${img.url})` : ""; // drop images that failed to generate
    });
  return marked.parse(md, { async: false });
}

/** Same scheme as RankFirst's hmac.ts: sha256 over `${timestamp}.${deliveryId}.${body}`, 5-minute skew. */
export function verifySignature(secret: string, body: string, sig: string | undefined, ts: string | undefined, id: string | undefined, now = Date.now()): boolean {
  if (!sig?.startsWith("sha256=") || !ts || !id || !(Math.abs(now - Number(ts)) <= 5 * 60 * 1000)) return false;
  const expected = createHmac("sha256", secret).update(`${ts}.${id}.${body}`).digest();
  const given = Buffer.from(sig.slice(7), "hex");
  return given.length === expected.length && timingSafeEqual(given, expected);
}

const date = (iso: string | null) => (iso ? new Date(iso).toLocaleDateString("en-GB", { year: "numeric", month: "long", day: "numeric" }) : "");

function page(o: { title: string; description: string; path: string; image?: string | null; body: string; jsonLd?: object }): string {
  const url = SITE + o.path;
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>${esc(o.title)}</title>
<meta name="description" content="${esc(o.description)}" />
<link rel="canonical" href="${url}" /><link rel="icon" href="/icon-192.png" />
<link rel="alternate" type="application/rss+xml" title="Tilawa blog" href="${SITE}/blog/rss.xml" />
<meta property="og:type" content="${o.jsonLd ? "article" : "website"}" /><meta property="og:site_name" content="Tilawa" />
<meta property="og:title" content="${esc(o.title)}" /><meta property="og:description" content="${esc(o.description)}" />
<meta property="og:url" content="${url}" /><meta property="og:image" content="${esc(o.image ?? `${SITE}/meta-image.png`)}" />
<meta name="twitter:card" content="summary_large_image" />
${o.jsonLd ? `<script type="application/ld+json">${JSON.stringify(o.jsonLd).replace(/</g, "\\u003c")}</script>` : ""}
<style>
@font-face{font-family:"Bricolage Grotesque Variable";font-style:normal;font-display:swap;font-weight:200 800;font-stretch:75% 100%;src:url(/fonts/bricolage-grotesque-latin.woff2) format("woff2-variations")}
:root{--paper:#fcfbf7;--ink:#14151a;--muted:#55565e;--rule:#cfcfca;--surface:#efefeb;--link:#1b29e0;color-scheme:light dark}
@media (prefers-color-scheme:dark){:root{--paper:#101114;--ink:#fcfbf7;--muted:#a5a6ad;--rule:#2a2b32;--surface:#1d1e24;--link:#8f97ff}}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.7 "Bricolage Grotesque Variable",system-ui,sans-serif;-webkit-font-smoothing:antialiased}
a{color:var(--link);text-underline-offset:4px}header.top,main,footer{max-width:720px;margin:0 auto;padding:0 20px}
header.top{display:flex;justify-content:space-between;align-items:center;height:64px;font-size:15px;font-weight:500}
header.top a{color:inherit;text-decoration:none}header.top nav a{margin-left:22px}header.top nav a:hover{text-decoration:underline}
.mark{font-size:24px;font-weight:700;letter-spacing:-.04em;font-stretch:85%}
h1,h2,h3{font-weight:650;font-stretch:86%;letter-spacing:-.02em;text-wrap:balance}
h1{font-size:clamp(32px,6vw,48px);line-height:1.05;margin:32px 0 12px}
h2{font-size:26px;line-height:1.2;margin:40px 0 8px}h3{font-size:20px;margin:28px 0 4px}
.meta{color:var(--muted);font-size:14px}.prose img,.cover{width:100%;height:auto;border-radius:14px;display:block;margin:24px 0}
.prose table{border-collapse:collapse;width:100%;font-size:15px;display:block;overflow-x:auto}.prose th,.prose td{border-bottom:1px solid var(--rule);padding:8px;text-align:left}
.prose blockquote{margin:24px 0;padding:4px 16px;border-left:3px solid var(--rule);color:var(--muted)}
.prose code{background:var(--surface);padding:1px 5px;border-radius:4px;font-size:.9em}
.cta{margin:48px 0;padding:20px;background:var(--surface);border-radius:14px}.cta a{font-weight:600}
ul.posts{list-style:none;padding:0;margin-top:28px}ul.posts li{border-top:1px solid var(--rule)}ul.posts a{display:block;padding:20px 0;color:inherit;text-decoration:none}
ul.posts h2{margin:0 0 4px;font-size:clamp(21px,2.2vw,28px);line-height:1.12}ul.posts a:hover h2{text-decoration:underline}ul.posts p{margin:4px 0;color:var(--muted);font-size:15px}
footer{padding-top:32px;padding-bottom:48px;color:var(--muted);font-size:14px;border-top:1px solid var(--rule)}
</style>
</head>
<body>
<header class="top"><a class="mark" href="/">tilawa</a><nav><a href="/blog">Blog</a><a href="/">Try it</a></nav></header>
<main>${o.body}</main>
<footer>Tilawa follows your Quran recitation word by word, on your device. <a href="/">Try it free</a>.</footer>
</body>
</html>`;
}

const CTA = `<aside class="cta"><strong>Recite and be followed, word by word.</strong><br />Tilawa listens on your device, finds your place anywhere in the Quran and notes missed, added or different words. Nothing is uploaded. <a href="/">Try it in your browser</a>.</aside>`;

export function createBlog(cfg: BlogConfig) {
  const app = new Hono();
  const apiUrl = cfg.apiUrl ?? "https://rankfirst.co/api/v1";
  const doFetch = cfg.fetch ?? fetch;
  const cache = new Map<string, { at: number; value: unknown }>();

  async function api<T>(path: string): Promise<T | null> {
    const hit = cache.get(path);
    if (hit && Date.now() - hit.at < TTL_MS) return hit.value as T;
    if (!cfg.apiKey) return null;
    try {
      const res = await doFetch(apiUrl + path, { headers: { authorization: `Bearer ${cfg.apiKey}` }, signal: AbortSignal.timeout(10_000) });
      const value = res.status === 404 ? null : res.ok ? ((await res.json()) as T) : undefined;
      if (value === undefined) return (hit?.value as T) ?? null; // RankFirst down: serve stale
      cache.set(path, { at: Date.now(), value });
      return value;
    } catch {
      return (hit?.value as T) ?? null;
    }
  }
  const list = async () => (await api<{ items: Summary[] }>("/articles?limit=200"))?.items ?? [];

  app.get("/blog", async (c) => {
    const items = await list();
    const body = `<h1>Blog</h1><p class="meta">Notes on memorizing the Quran, reciting with confidence and the technology that listens.</p>
${items.length ? "" : `<p>The first posts are on their way.</p>`}<ul class="posts">${items.map((a) => `<li><a href="/blog/${encodeURIComponent(a.slug)}"><h2>${esc(a.headline)}</h2><p>${esc(a.excerpt)}</p><span class="meta">${date(a.publishedAt)}</span></a></li>`).join("")}</ul>`;
    return c.html(page({ title: "Blog · Tilawa", description: "Guides on Quran memorization, recitation practice and on-device recitation tracking.", path: "/blog", body }));
  });

  app.get("/blog/rss.xml", async (c) => {
    const items = await list();
    c.header("Content-Type", "application/rss+xml; charset=utf-8");
    return c.body(`<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Tilawa blog</title><link>${SITE}/blog</link><description>Quran memorization and recitation guides</description>${items
      .map((a) => `<item><title>${esc(a.headline)}</title><link>${SITE}/blog/${esc(a.slug)}</link><guid>${SITE}/blog/${esc(a.slug)}</guid><description>${esc(a.excerpt)}</description>${a.publishedAt ? `<pubDate>${new Date(a.publishedAt).toUTCString()}</pubDate>` : ""}</item>`)
      .join("")}</channel></rss>`);
  });

  app.get("/blog/:slug", async (c) => {
    const a = await api<Article>(`/articles/${encodeURIComponent(c.req.param("slug"))}`);
    if (!a) return c.html(page({ title: "Not found · Tilawa", description: "", path: c.req.path, body: `<h1>Not found</h1><p><a href="/blog">All posts</a></p>` }), 404);
    const path = `/blog/${encodeURIComponent(a.slug)}`;
    const body = `<article><h1>${esc(a.headline)}</h1><p class="meta">${date(a.publishedAt)}</p>${a.coverImage ? `<img class="cover" src="${esc(a.coverImage)}" alt="" />` : ""}<div class="prose">${renderMarkdown(a)}</div>${CTA}</article>`;
    const jsonLd = {
      "@context": "https://schema.org",
      "@type": "BlogPosting",
      headline: a.headline,
      description: a.excerpt,
      image: a.coverImage ?? undefined,
      datePublished: a.publishedAt ?? undefined,
      dateModified: a.updatedAt,
      mainEntityOfPage: SITE + path,
      author: { "@type": "Organization", name: "Tilawa", url: SITE },
      publisher: { "@type": "Organization", name: "Tilawa", url: SITE, logo: { "@type": "ImageObject", url: `${SITE}/icon-512.png` } },
    };
    return c.html(page({ title: `${a.headline} · Tilawa`, description: a.excerpt, path, image: a.coverImage, body, jsonLd }));
  });

  app.get("/sitemap.xml", async (c) => {
    const urls = [`${SITE}/`, `${SITE}/ar/`, `${SITE}/blog`, ...(await list()).map((a) => `${SITE}/blog/${encodeURIComponent(a.slug)}`)];
    c.header("Content-Type", "application/xml; charset=utf-8");
    return c.body(`<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${urls.map((u) => `<url><loc>${esc(u)}</loc></url>`).join("")}</urlset>`);
  });

  app.get("/robots.txt", (c) => c.text(`User-agent: *\nDisallow: /admin\nDisallow: /api/\n\nSitemap: ${SITE}/sitemap.xml\n`));

  app.post("/api/rankfirst/webhook", async (c) => {
    const body = await c.req.text();
    if (!cfg.webhookSecret || !verifySignature(cfg.webhookSecret, body, c.req.header("x-rankfirst-signature"), c.req.header("x-rankfirst-timestamp"), c.req.header("x-rankfirst-delivery-id"))) {
      return c.json({ ok: false }, 401);
    }
    cache.clear();
    return c.json({ ok: true });
  });

  return app;
}
