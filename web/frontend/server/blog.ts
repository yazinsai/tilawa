import { createHmac, timingSafeEqual } from "node:crypto";
import { Hono } from "hono";
import { Marked } from "marked";
import { LOCAL_POSTS } from "./blog-posts/index.js";
import { type LocalArticle, type WidgetId, wordCount } from "./blog-posts/types.js";
import { WIDGET_CSS } from "./blog-widgets-css.js";
import { isWidgetId, WIDGET_META } from "./blog-widgets-meta.js";
import { llmsFullTxt, llmsTxt } from "./llms.js";

/**
 * /blog: articles written and published by RankFirst (rankfirst.co), fetched from its v1 API and rendered here.
 * RankFirst calls POST /api/rankfirst/webhook when it publishes, which drops the cache.
 * Posts in blog-posts/ are written here and replace RankFirst's article of the same slug.
 */

const SITE = "https://tilawa.dev";
const TTL_MS = 10 * 60 * 1000;

type Summary = { slug: string; headline: string; excerpt: string; coverImage: string | null; publishedAt: string | null };
type Article = Summary & { content: string; images?: { url?: string; alt?: string; originalPrompt?: string; status?: string }[]; updatedAt: string; keyword?: string | null; wordCount?: number | null };

export type BlogConfig = { apiKey?: string; webhookSecret?: string; apiUrl?: string; fetch?: typeof fetch; localPosts?: ReadonlyMap<string, LocalArticle> };

const WIDGET_LINE = /^:::widget\s+([a-z0-9-]+)$/;
const WIDGETS_SCRIPT = `<script type="module" src="/blog/widgets.js"></script>`;

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

export const slugify = (s: string) =>
  s.toLowerCase().replace(/<[^>]+>|&[#\w]+;/g, "").replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "") || "section";

/**
 * RankFirst writes image prompts as markdown image sources; swap each for its generated URL. Raw HTML in the markdown is
 * shown as text, never run. h2/h3 get ids and a link, an image alone in its paragraph becomes a figure (its title is the
 * caption), and a post with four or more h2 sections gets a contents list before the first one. A paragraph that is just
 * `:::widget <id>` becomes that widget's frame, which /blog/widgets.js fills in; an unknown id stays plain text.
 */
export function renderMarkdown(article: Pick<Article, "content" | "images">): string {
  return renderMarkdownWithWidgets(article).html;
}

export function renderMarkdownWithWidgets(article: Pick<Article, "content" | "images">): { html: string; widgets: WidgetId[] } {
  const urls = new Map((article.images ?? []).filter((i) => i.url && i.originalPrompt && (!i.status || i.status === "ready")).map((i) => [i.originalPrompt!.trim(), i]));
  const md = article.content
    .replace(/^\s*# .*\n+/, "") // the page renders the headline itself
    .replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (m, alt: string, src: string) => {
      if (/^(https?:|\/)/.test(src.trim())) return m;
      const img = urls.get(src.trim());
      return img ? `![${img.alt || alt}](${img.url})` : ""; // drop images that failed to generate
    });
  const seen = new Map<string, number>();
  const sections: { id: string; html: string }[] = [];
  const widgets: WidgetId[] = [];
  const img = (href: string, alt: string) => `<img src="${esc(href)}" alt="${esc(alt)}" loading="lazy" decoding="async" />`;
  const marked = new Marked({
    renderer: {
      html: ({ text }) => esc(text),
      heading({ tokens, depth, text }) {
        const inner = this.parser.parseInline(tokens);
        if (depth > 3) return `<h${depth}>${inner}</h${depth}>`;
        const base = slugify(text);
        const n = seen.get(base) ?? 0;
        seen.set(base, n + 1);
        const id = n ? `${base}-${n + 1}` : base;
        if (depth === 2) sections.push({ id, html: inner });
        return `<h${depth} id="${id}">${inner}<a class="anchor" href="#${id}" aria-label="Link to this section">#</a></h${depth}>`;
      },
      paragraph({ tokens, text }) {
        const id = WIDGET_LINE.exec(text.trim())?.[1];
        if (id && isWidgetId(id)) return widget(id);
        const only = tokens.filter((t) => !(t.type === "text" && !t.raw.trim()));
        if (only.length === 1 && only[0].type === "image") {
          const { href, text, title } = only[0] as { href: string; text: string; title?: string | null };
          return `<figure>${img(href, text)}${title ? `<figcaption>${esc(title)}</figcaption>` : ""}</figure>`;
        }
        return `<p>${this.parser.parseInline(tokens)}</p>`;
      },
      image: ({ href, text }) => img(href, text),
    },
  });
  const widget = (id: WidgetId) => {
    widgets.push(id);
    const n = widgets.filter((w) => w === id).length;
    const titleId = n > 1 ? `tw-title-${id}-${n}` : `tw-title-${id}`;
    const m = WIDGET_META[id];
    return `<section class="tw-widget" data-widget="${id}" aria-labelledby="${titleId}"><header class="tw-head"><p class="tw-kicker">${esc(m.kicker)}</p><h3 class="tw-title" id="${titleId}">${esc(m.title)}</h3><p class="tw-sub">${esc(m.subtitle)}</p></header><div class="tw-mount"></div><noscript><p class="tw-note">${esc(m.fallback)}</p></noscript></section>`;
  };
  const html = marked.parse(md, { async: false });
  if (sections.length < 4) return { html, widgets };
  const toc = `<nav class="toc" aria-label="Contents"><p>Contents</p><ol>${sections.map((s) => `<li><a href="#${s.id}">${s.html.replace(/<a [^>]*>|<\/a>/g, "")}</a></li>`).join("")}</ol></nav>`;
  const at = html.indexOf("<h2");
  return { html: html.slice(0, at) + toc + html.slice(at), widgets };
}

/** Question/answer pairs from a "## FAQ" (or "Frequently asked questions") section, up to the next h2 or rule: each h3 a question, the text under it the answer. */
export function faqFromMarkdown(content: string): { q: string; a: string }[] {
  const out: { q: string; a: string }[] = [];
  let inFaq = false;
  let cur: { q: string; a: string[] } | null = null;
  const flush = () => cur && cur.a.length && out.push({ q: cur.q, a: cur.a.join(" ") });
  for (const t of new Marked().lexer(content)) {
    if (t.type === "hr" || (t.type === "heading" && t.depth <= 2)) {
      flush();
      cur = null;
      inFaq = t.type === "heading" && t.depth === 2 && /^(faq\b|frequently asked questions\b|أسئلة شائعة$)/i.test(t.text);
    } else if (inFaq && t.type === "heading" && t.depth === 3) {
      flush();
      cur = { q: plain(t.text), a: [] };
    } else if (inFaq && cur && t.type !== "space" && !(t.type === "paragraph" && WIDGET_LINE.test(t.text.trim()))) cur.a.push(plain(t.raw));
  }
  flush();
  return out;
}

const plain = (md: string) => md.replace(/```[\s\S]*?```/g, " ").replace(/!\[[^\]]*\]\([^)]*\)/g, "").replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/[*_`#>]/g, "").replace(/\s+/g, " ").trim();

/** Same scheme as RankFirst's hmac.ts: sha256 over `${timestamp}.${deliveryId}.${body}`, 5-minute skew. */
export function verifySignature(secret: string, body: string, sig: string | undefined, ts: string | undefined, id: string | undefined, now = Date.now()): boolean {
  if (!sig?.startsWith("sha256=") || !ts || !id || !(Math.abs(now - Number(ts)) <= 5 * 60 * 1000)) return false;
  const expected = createHmac("sha256", secret).update(`${ts}.${id}.${body}`).digest();
  const given = Buffer.from(sig.slice(7), "hex");
  return given.length === expected.length && timingSafeEqual(given, expected);
}

const date = (iso: string | null, locale = "en-GB") => (iso ? new Date(iso).toLocaleDateString(locale, { year: "numeric", month: "long", day: "numeric" }) : "");

const GITHUB = "https://github.com/yazinsai/tilawa";

// The look of tilawa.dev (src/site.css): a cobalt hero with the site header, then a paper column, then the black colophon.
// Paper turns ink-dark when the reader's system is dark; the hero and the CTA stay cobalt either way.
const CSS = `
@font-face{font-family:"Bricolage Grotesque Variable";font-style:normal;font-display:swap;font-weight:200 800;font-stretch:75% 100%;src:url(/fonts/bricolage-grotesque-latin.woff2) format("woff2-variations")}
@font-face{font-family:"IBM Plex Sans Arabic";font-style:normal;font-display:swap;font-weight:500;src:url(/fonts/ibm-plex-sans-arabic-arabic-500.woff2) format("woff2");unicode-range:U+0600-06FF,U+0750-077F,U+0870-08FF,U+FB50-FDFF,U+FE70-FEFF}
${[400, 600, 700].map((w) => `@font-face{font-family:"IBM Plex Sans Arabic";font-style:normal;font-display:swap;font-weight:${w};src:url(/fonts/ibm-plex-sans-arabic-arabic-${w}.woff2) format("woff2");unicode-range:U+0600-06FF,U+0750-077F,U+0870-08FF,U+FB50-FDFF,U+FE70-FEFF}`).join("\n")}
html[lang=ar]{--sans:"IBM Plex Sans Arabic","Bricolage Grotesque Variable",system-ui,sans-serif}
html[lang=ar] :is(h1,h2,h3){letter-spacing:0;font-weight:700}html[lang=ar] .hero h1{line-height:1.2}
:root{--blue:#1b29e0;--blue-lit:#2536f5;--blue-deep:#0f1899;--white:#fcfbf7;--black:#101114;--paper:var(--white);--ink:#14151a;--ink-2:#55565e;--rule:#cfcfca;--panel:#efefeb;--link:var(--blue);--pad:clamp(20px,5vw,72px);--sans:"Bricolage Grotesque Variable",system-ui,sans-serif;--mono:ui-monospace,SFMono-Regular,Menlo,monospace;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--paper:var(--black);--ink:#f1f0ec;--ink-2:#a5a6ad;--rule:#2a2b32;--panel:#1d1e24;--link:#9aa1ff;color-scheme:dark}.prose pre{background:var(--panel)!important}}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{-webkit-text-size-adjust:100%}
body{background:var(--black);color:var(--white);font:16px/1.5 var(--sans);-webkit-font-smoothing:antialiased}
a{color:inherit;text-decoration:none}
:focus-visible{outline:2px solid currentColor;outline-offset:3px}
h1,h2,h3{font-weight:650;font-stretch:86%;letter-spacing:-.02em;text-wrap:balance}
.release{display:flex;justify-content:center;align-items:baseline;gap:14px;background:var(--white);color:var(--blue);padding:9px var(--pad);font-size:13px;font-weight:600;line-height:1.3;text-align:center}
.release-more{display:none;text-decoration:underline;text-underline-offset:3px;font-weight:500}
.hero{background:radial-gradient(130% 900px at 50% 0,var(--blue-lit) 0,var(--blue) 380px,var(--blue-deep) 900px) var(--blue-deep);padding:0 var(--pad) clamp(48px,7vw,96px)}
.top{display:flex;align-items:center;justify-content:space-between;height:64px}
.wordmark{display:flex;align-items:baseline;gap:10px}
.wordmark>:first-child{font-size:24px;font-weight:700;letter-spacing:-.04em;font-stretch:85%}
.wordmark [lang=ar]{font:500 20px/1 "IBM Plex Sans Arabic",sans-serif;opacity:.7}
nav{display:flex;gap:22px;font-size:15px;font-weight:500}nav a{padding-block:10px}
nav a:hover,.release:hover .release-more,.kicker a:hover{text-decoration:underline;text-underline-offset:4px}
nav .nav-app{align-self:center;white-space:nowrap;padding:6px 14px;border-radius:999px;box-shadow:inset 0 0 0 1.5px rgb(252 251 247/.55)}nav .nav-app:hover{text-decoration:none;background:rgb(252 251 247/.12)}
@media (max-width:379px){nav .nav-blog{display:none}}
.wide-only{display:none}
.hero-body{max-width:1040px;margin:0 auto;padding-top:clamp(32px,6vw,72px)}
.kicker{font-size:14px;font-weight:500;opacity:.85;font-variant-numeric:tabular-nums}
.kicker a,.hero .lede a{text-decoration:underline;text-underline-offset:4px}
.hero h1{font-size:clamp(36px,6.4vw,80px);line-height:.98;max-width:14em;padding-block:14px 18px}
.hero .lede{font-size:clamp(17px,1.6vw,21px);line-height:1.45;max-width:36em;opacity:.88}
.with-cover .hero{padding-bottom:clamp(110px,16vw,220px)}
.paper{background:var(--paper);color:var(--ink);padding:clamp(40px,7vw,96px) var(--pad)}
.cover{display:block;width:100%;max-width:1040px;aspect-ratio:16/9;object-fit:cover;margin:calc(clamp(110px,16vw,220px)*-1 - clamp(40px,7vw,96px) + 24px) auto clamp(40px,6vw,72px);border-radius:clamp(14px,2vw,24px);background:var(--blue-deep);box-shadow:0 30px 60px -30px rgb(15 24 153/.55)}
.prose{max-width:680px;margin:0 auto;font-size:18px;line-height:1.7}
.prose>*+*{margin-top:1.1em}
.prose h2{font-size:clamp(26px,3vw,34px);line-height:1.1;margin-top:2em}
.prose h3{font-size:22px;line-height:1.2;margin-top:1.6em}
.prose h2+*,.prose h3+*{margin-top:.6em}
.prose a{color:var(--link);text-decoration:underline;text-underline-offset:4px;font-weight:550}
.prose ul,.prose ol{padding-inline-start:1.3em}.prose li+li{margin-top:.35em}.prose li::marker{color:var(--blue)}
.prose img{display:block;width:100%;height:auto;border-radius:16px;margin-block:1.8em;background:var(--panel)}
.prose figure{margin-block:2em}.prose figure img{margin:0}
.prose figcaption{margin-top:12px;font-size:14px;line-height:1.5;color:var(--ink-2);text-align:center;text-wrap:balance}
.prose h2,.prose h3{scroll-margin-top:24px}
.anchor{margin-inline-start:.3em;color:var(--ink-2)!important;font-weight:500!important;text-decoration:none!important;opacity:0;transition:opacity .15s}
.prose :is(h2,h3):hover .anchor,.anchor:focus-visible{opacity:1}
.toc{display:block;border:1px solid var(--rule);border-radius:14px;padding:18px 22px;margin-top:2em}
.toc p{font-size:13px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--ink-2)}
.toc ol{margin-top:8px;padding-inline-start:1.4em;font-size:16px;line-height:1.5;columns:2 15em;column-gap:32px}
.toc li{break-inside:avoid}.toc a{color:var(--ink)!important;text-decoration:none!important;font-weight:500!important}.toc a:hover{text-decoration:underline!important}
.prose blockquote{border-inline-start:3px solid var(--blue);padding:2px 0 2px 18px;color:var(--ink-2)}
.prose code{font-family:var(--mono);font-size:.86em;background:var(--panel);padding:2px 6px;border-radius:6px}
.prose pre{background:#14151a;color:#ececf0;border-radius:14px;padding:18px 20px;overflow-x:auto;font-size:14px;line-height:1.7;tab-size:2}.prose pre code{background:none;padding:0}
.prose table{width:100%;border-collapse:collapse;font-size:16px;display:block;overflow-x:auto}
.prose th,.prose td{padding:12px 16px 12px 0;border-top:1px solid var(--rule);text-align:start;vertical-align:top;font-variant-numeric:tabular-nums}
.prose thead th{border-top:0;font-size:14px;font-weight:600;color:var(--ink-2)}
.prose hr{border:0;border-top:1px solid var(--rule);margin-block:2.4em}
.cta{max-width:1040px;margin:clamp(56px,8vw,112px) auto 0;padding:clamp(28px,5vw,56px);border-radius:clamp(16px,2vw,24px);color:var(--white);background:radial-gradient(120% 140% at 0 0,var(--blue-lit),var(--blue) 45%,var(--blue-deep));display:grid;gap:14px;justify-items:start}
.cta h2{font-size:clamp(28px,4vw,52px);line-height:1;max-width:14em}
.cta p{max-width:34em;opacity:.88}
.btn{display:inline-flex;align-items:center;gap:10px;height:56px;border-radius:999px;padding-inline:28px;background:var(--white);color:var(--blue);font-size:17px;font-weight:650;margin-top:8px;transition:transform .15s}.btn:hover{transform:scale(1.03)}
.posts{list-style:none;display:grid;gap:clamp(40px,5vw,56px) clamp(24px,3vw,48px);max-width:1040px;margin:0 auto}
.posts a{display:grid;gap:10px;align-content:start}
.thumb{display:block;width:100%;aspect-ratio:16/9;object-fit:cover;border-radius:14px;background:radial-gradient(120% 140% at 0 0,var(--blue-lit),var(--blue-deep))}
.posts time{font-size:13px;color:var(--ink-2);font-variant-numeric:tabular-nums;padding-top:6px}
.posts h2{font-size:clamp(22px,2.2vw,28px);line-height:1.1}
.posts p{color:var(--ink-2);font-size:15px;display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:3;overflow:hidden}
.posts a:hover h2{text-decoration:underline;text-underline-offset:4px}
.empty{max-width:1040px;margin:0 auto;color:var(--ink-2)}
.colophon{display:grid;gap:14px;padding:40px var(--pad) max(40px,env(safe-area-inset-bottom));background:var(--black);border-top:1px solid #2a2b32;font-size:14px}
.colophon nav{flex-wrap:wrap;gap:4px 22px;font-size:14px}.colophon p{opacity:.8}
@media (min-width:800px){
.release{font-size:14px}.release-more,.wide-only{display:inline}.top{height:84px}
.posts{grid-template-columns:repeat(3,minmax(0,1fr))}
.posts li:first-child{grid-column:1/-1}.posts li:first-child a{grid-template-columns:minmax(0,7fr) minmax(0,5fr);gap:12px 48px;align-items:center}
.posts li:first-child .thumb{grid-row:1/span 4}.posts li:first-child h2{font-size:clamp(30px,3.4vw,46px);line-height:1}.posts li:first-child p{font-size:17px}
.colophon{grid-template-columns:auto 1fr auto;align-items:center;gap:32px}
}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
`;

/** `head` adds tags to <head>; `release: false` drops the release bar. */
export function page(o: { title: string; description: string; path: string; image?: string | null; hero: string; body: string; cover?: boolean; jsonLd?: object; cta?: boolean; css?: string; scripts?: string; lang?: Lang; alt?: string; head?: string; release?: boolean }): string {
  const url = SITE + o.path;
  const t = UI[o.lang ?? "en"];
  const release = t.lang === "ar" ? "/ar/#developers" : "/#developers";
  return `<!doctype html>
<html lang="${t.lang}" dir="${t.dir}">
<head>
<meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<title>${esc(o.title)}</title>
<meta name="description" content="${esc(o.description)}" />
<meta name="theme-color" content="#1B29E0" />
<link rel="canonical" href="${url}" />${o.alt ? `<link rel="alternate" hreflang="${t.lang}" href="${url}" /><link rel="alternate" hreflang="${t.other.lang}" href="${SITE + o.alt}" />` : ""}<link rel="icon" href="/icon-192.png" />
<link rel="preload" href="/fonts/bricolage-grotesque-latin.woff2" as="font" type="font/woff2" crossorigin />
<link rel="alternate" type="application/rss+xml" title="Tilawa blog" href="${SITE}/blog/rss.xml" />
<meta property="og:type" content="${o.jsonLd ? "article" : "website"}" /><meta property="og:site_name" content="Tilawa" />
<meta property="og:title" content="${esc(o.title)}" /><meta property="og:description" content="${esc(o.description)}" />
<meta property="og:url" content="${url}" /><meta property="og:image" content="${esc(o.image ?? `${SITE}/meta-image.png`)}" />
<meta name="twitter:card" content="summary_large_image" />
${o.jsonLd ? `<script type="application/ld+json">${JSON.stringify(o.jsonLd).replace(/</g, "\\u003c")}</script>` : ""}${o.head ?? ""}
<style>${CSS}${o.css ?? ""}</style>
</head>
<body${o.cover ? ` class="with-cover"` : ""}>
${o.path === release || o.release === false ? "" : `<a class="release" href="${release}"><span>${t.release}</span><span class="release-more">${t.releaseMore}</span></a>`}
<header class="hero">
<div class="top">
<a class="wordmark" href="/" aria-label="Tilawa"><span>tilawa</span><span lang="ar">تلاوة</span></a>
<nav aria-label="${t.mainNav}"><a class="nav-app" href="${t.app}">${t.appLabel}</a><a class="wide-only" href="${t.home}#developers">${t.developers}</a><a class="wide-only" href="${t.apps}">${t.appsLabel}</a><a class="nav-blog" href="/blog">${t.blog}</a><a class="wide-only" href="${GITHUB}" target="_blank" rel="noopener">GitHub</a><a href="${o.alt ?? t.other.home}" lang="${t.other.lang}" hreflang="${t.other.lang}">${t.other.name}</a></nav>
</div>
<div class="hero-body">${o.hero}</div>
</header>
<main class="paper">${o.body}${o.cta === false ? "" : t.cta}</main>
<footer class="colophon">
<a class="wordmark" href="/" aria-label="Tilawa"><span>tilawa</span><span lang="ar">تلاوة</span></a>
<p>${t.colophon}</p>
<nav aria-label="${t.footerNav}"><a href="${t.app}">${t.appLabel}</a><a href="/help/">${t.help}</a><a href="${t.apps}">${t.appsLabel}</a><a href="/blog">${t.blog}</a><a href="https://www.npmjs.com/package/@tilawa/core" target="_blank" rel="noopener">npm</a><a href="${GITHUB}" target="_blank" rel="noopener">GitHub</a>${t.lang === "en" ? `<a href="/support">Support</a><a href="/privacy">Privacy</a>` : ""}</nav>
</footer>
${o.scripts ?? ""}
</body>
</html>`;
}


const cta = (h: string, p: string, btn: string, href: string) => `<aside class="cta"><h2>${h}</h2><p>${p}</p><a class="btn" href="${href}">${btn}</a></aside>`;

// The shell's words in each language. Arabic strings match ar/index.html.
export type Lang = "en" | "ar";
const UI = {
  en: {
    lang: "en", dir: "ltr", home: "/", app: "/app", appLabel: "Get the app", apps: "/apps", appsLabel: "Apps", developers: "Developers", blog: "Blog", mainNav: "Main navigation", footerNav: "Footer",
    release: "Tilawa v6 (@tilawa/core 3.0) runs our new standalone Quran acoustic stack offline.", releaseMore: "See the SDK",
    colophon: "Free and open source. Runs on your device; your audio is never uploaded.", help: "Help improve Tilawa",
    cta: cta("Recite, and be followed word by word.", "Tilawa listens on your device, finds your place anywhere in the Quran and notes missed, added or different words. Nothing is uploaded.", "Start reciting", "/"),
    other: { lang: "ar", name: "العربية", home: "/ar/" },
  },
  ar: {
    lang: "ar", dir: "rtl", home: "/ar/", app: "/ar/app", appLabel: "حمّل التطبيق", apps: "/ar/apps", appsLabel: "التطبيقات", developers: "للمطورين", blog: "المدونة", mainNav: "التنقل الرئيسي", footerNav: "روابط التذييل",
    release: "تلاوة v6 (@tilawa/core 3.0) يعمل بحزمة صوتية مستقلة جديدة دون إنترنت.", releaseMore: "تعرّف على الحزمة",
    colophon: "مجاني ومفتوح المصدر. يعمل على جهازك، وصوتك لا يُرفع أبدًا.", help: "ساعدنا في تحسين تلاوة",
    cta: cta("رتّل، ويتابعك كلمة بكلمة.", "تلاوة يستمع على جهازك، ويجد موضعك في أي مكان من القرآن، وينبّهك إلى الكلمات الناقصة أو الزائدة أو المختلفة. لا يُرفع شيء.", "ابدأ التلاوة", "/ar/"),
    other: { lang: "en", name: "English", home: "/" },
  },
} as const;

export function createBlog(cfg: BlogConfig) {
  const app = new Hono();
  const apiUrl = cfg.apiUrl ?? "https://rankfirst.co/api/v1";
  const doFetch = cfg.fetch ?? fetch;
  const cache = new Map<string, { at: number; value: unknown }>();
  const localPosts = cfg.localPosts ?? LOCAL_POSTS;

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
  // Local posts replace RankFirst's of the same slug. Newest first, undated last.
  const list = async (): Promise<Summary[]> => {
    const remote = ((await api<{ items: Summary[] }>("/articles?limit=200"))?.items ?? []).filter((a) => !localPosts.has(a.slug));
    const time = (a: Summary) => (a.publishedAt ? Date.parse(a.publishedAt) : -Infinity);
    return [...localPosts.values(), ...remote].sort((a, b) => time(b) - time(a));
  };

  app.get("/blog", async (c) => {
    const items = await list();
    const hero = `<p class="kicker">Blog</p><h1>Notes on reciting and memorizing the Quran.</h1><p class="lede">Guides on hifz and revision, and how the technology that listens to you works.</p>`;
    const body = items.length
      ? `<ol class="posts">${items.map((a) => `<li><a${localPosts.get(a.slug)?.lang === "ar" ? ' lang="ar" dir="rtl"' : ""} href="/blog/${encodeURIComponent(a.slug)}">${a.coverImage ? `<img class="thumb" src="${esc(a.coverImage)}" alt="" loading="lazy" />` : `<span class="thumb"></span>`}<time${a.publishedAt ? ` datetime="${esc(a.publishedAt)}"` : ""}>${date(a.publishedAt)}</time><h2>${esc(a.headline)}</h2><p>${esc(a.excerpt)}</p></a></li>`).join("")}</ol>`
      : `<p class="empty">The first posts are on their way.</p>`;
    return c.html(page({ title: "Blog · Tilawa", description: "Guides on Quran memorization, recitation practice and on-device recitation tracking.", path: "/blog", hero, body }));
  });

  app.get("/blog/rss.xml", async (c) => {
    const items = await list();
    c.header("Content-Type", "application/rss+xml; charset=utf-8");
    return c.body(`<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel><title>Tilawa blog</title><link>${SITE}/blog</link><description>Quran memorization and recitation guides</description>${items
      .map((a) => `<item><title>${esc(a.headline)}</title><link>${SITE}/blog/${esc(a.slug)}</link><guid>${SITE}/blog/${esc(a.slug)}</guid><description>${esc(a.excerpt)}</description>${a.publishedAt ? `<pubDate>${new Date(a.publishedAt).toUTCString()}</pubDate>` : ""}</item>`)
      .join("")}</channel></rss>`);
  });

  // No dot in a slug, so files under /blog (widgets.js) fall through to the static files.
  app.get("/blog/:slug{[^/.]+}", async (c) => {
    const slug = c.req.param("slug");
    const local = localPosts.get(slug);
    const a: Article | null = local ? { ...local, wordCount: wordCount(local.content) } : await api<Article>(`/articles/${encodeURIComponent(slug)}`);
    if (!a) return c.html(page({ title: "Not found · Tilawa", description: "", path: c.req.path, hero: `<p class="kicker"><a href="/blog">Blog</a></p><h1>This post isn't here.</h1><p class="lede">It may have moved. <a href="/blog">See all posts</a>.</p>`, body: "" }), 404);
    const path = `/blog/${encodeURIComponent(a.slug)}`;
    const lang = local?.lang ?? "en";
    const alt = local?.alternateSlug ? `/blog/${local.alternateSlug}` : undefined;
    const hero = `<p class="kicker"><a href="/blog">${UI[lang].blog}</a>${a.publishedAt ? ` · <time datetime="${esc(a.publishedAt)}">${date(a.publishedAt, lang === "ar" ? "ar" : "en-GB")}</time>` : ""}</p><h1>${esc(a.headline)}</h1>`; // the excerpt is the first paragraph, so the hero leaves it to the post
    const { html, widgets } = renderMarkdownWithWidgets(a);
    const body = `<article>${a.coverImage ? `<img class="cover" src="${esc(a.coverImage)}" alt="" />` : ""}<div class="prose">${html}</div></article>`;
    const rawImage = a.coverImage?.startsWith("/") ? SITE + a.coverImage : a.coverImage; // share cards need an absolute URL
    const image = rawImage && /\.svg(?:$|\?)/i.test(rawImage) ? `${SITE}/meta-image.png` : rawImage; // social platforms ignore SVG og:image
    const posting = {
      "@type": "BlogPosting",
      headline: a.headline,
      description: a.excerpt,
      image: image ?? undefined,
      datePublished: a.publishedAt ?? undefined,
      dateModified: a.updatedAt,
      keywords: a.keyword ?? undefined,
      wordCount: a.wordCount ?? undefined,
      mainEntityOfPage: SITE + path,
      author: { "@type": "Organization", name: "Tilawa", url: SITE },
      publisher: { "@type": "Organization", name: "Tilawa", url: SITE, logo: { "@type": "ImageObject", url: `${SITE}/icon-512.png` } },
    };
    const faq = faqFromMarkdown(a.content);
    const faqPage = faq.length > 1 && { "@type": "FAQPage", mainEntity: faq.map((f) => ({ "@type": "Question", name: f.q, acceptedAnswer: { "@type": "Answer", text: f.a } })) };
    const jsonLd = { "@context": "https://schema.org", "@graph": faqPage ? [posting, faqPage] : [posting] };
    return c.html(page({ title: `${a.headline} · Tilawa`, description: a.excerpt, path, image, hero, body, lang, alt, cover: !!a.coverImage, jsonLd, ...(widgets.length ? { css: WIDGET_CSS, scripts: WIDGETS_SCRIPT } : {}) }));
  });

  app.get("/sitemap.xml", async (c) => {
    const urls = [`${SITE}/`, `${SITE}/ar/`, `${SITE}/app`, `${SITE}/ar/app`, `${SITE}/help/`, `${SITE}/blog`, ...(await list()).map((a) => `${SITE}/blog/${encodeURIComponent(a.slug)}`)];
    c.header("Content-Type", "application/xml; charset=utf-8");
    return c.body(`<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${urls.map((u) => `<url><loc>${esc(u)}</loc></url>`).join("")}</urlset>`);
  });

  app.get("/llms.txt", async (c) => c.text(llmsTxt(await list())));
  app.get("/llms-full.txt", (c) => c.text(llmsFullTxt()));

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
