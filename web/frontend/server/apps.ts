import { Hono } from "hono";
import { page } from "./blog.js";

/**
 * /apps: apps built on Tilawa, from the running thread at https://x.com/yazinsai/status/2108073614545170558.
 * Screenshots and icons live in public/apps/<slug>.* (self-hosted: the site sends COEP require-corp).
 */

type Link = "web" | "appStore" | "googlePlay" | "testflight" | "github";
type App = { slug: string; name: string; by: string; blurb: string; platforms: string[]; links: Partial<Record<Link, string>>; shot: string; icon?: string; tweet: string };

const LINK_LABEL: Record<Link, string> = { appStore: "App Store", googlePlay: "Google Play", testflight: "TestFlight", web: "Website", github: "GitHub" };
const LINK_ORDER: Link[] = ["appStore", "googlePlay", "testflight", "web", "github"];

const X = "https://x.com/";
export const APPS: App[] = [
  { slug: "sahab-hifz", name: "Sahab Hifz", by: "Sahab", blurb: "Recite from memory and see every mistake, with scheduled revision and tafsir.", platforms: ["iPhone", "iPad"], links: { appStore: "https://apps.apple.com/app/id6751061436", web: "https://sahabhifz.com" }, tweet: `${X}yazinsai/status/2108073619251138574` },
  { slug: "nuqta", name: "Nuqta", by: "Nuqta", blurb: "Learn Quranic and classical Arabic through grammar taught from the Quran, real texts and daily review.", platforms: ["iPhone", "Android"], links: { appStore: "https://apps.apple.com/app/id6761494826", googlePlay: "https://play.google.com/store/apps/details?id=co.nuqta.app", web: "https://nuqta.co" }, tweet: `${X}yazinsai/status/2108227919432593454` },
  { slug: "khatm", name: "Khatm", by: "@khatmapp", blurb: "Blocks distracting apps and sites until you read or recite a verse of the Quran.", platforms: ["iPhone", "Android", "Chrome"], links: { appStore: "https://apps.apple.com/app/id6742319173", googlePlay: "https://play.google.com/store/apps/details?id=com.codeturnal.Khatm", web: "https://khatm.app" }, tweet: `${X}yazinsai/status/2109937390387093947` },
  { slug: "rusukh", name: "Rusūkh", by: "@mouchi6167", blurb: "A hifz planner that fits your week. Recite from memory and it follows you word by word, offline.", platforms: ["iPhone", "iPad"], links: { appStore: "https://apps.apple.com/app/id6784409889" }, tweet: `${X}mouchi6167/status/2113662114481217551` },
  { slug: "al-quran-app", name: "Al Quran", by: "@al_quran_app", blurb: "Ad-free Quran with 50+ offline reciters. Recite any ayah aloud to jump straight to it.", platforms: ["iPhone", "Android"], links: { appStore: "https://apps.apple.com/app/id6804399573", googlePlay: "https://play.google.com/store/apps/details?id=com.quran.holyquran.app", web: "https://quran.huzaifasaeed.com" }, tweet: `${X}al_quran_app/status/2125095006650425818` },
  { slug: "quran-pencil", name: "Quran Pencil", by: "@ruqqq", blurb: "A page-for-page printed mushaf that follows along as you recite. Free, no ads, no account.", platforms: ["iPhone", "Android"], links: { googlePlay: "https://play.google.com/store/apps/details?id=sg.ruqqq.quranpencil", testflight: "https://testflight.apple.com/join/RfNmkCSt", web: "https://quranpencil.pages.dev" }, tweet: `${X}ruqqq/status/2125122498522124741` },
  { slug: "ansit", name: "Ansit", by: "Abdollah Kandrani", blurb: "Names the reciter playing nearby and follows along in the mushaf. 240+ reciters, tafsir and hifz tests.", platforms: ["iPhone", "iPad", "Mac"], links: { appStore: "https://apps.apple.com/app/id6821129228" }, tweet: `${X}yazinsai/status/2125575455075905914` },
  { slug: "islameco", name: "Islam Eco", by: "@RichKlear", blurb: "Hide the verses and recite from memory with hints on wrong words, or count adhkar by voice.", platforms: ["Web"], links: { web: "https://islameco.com" }, tweet: `${X}RichKlear/status/2126031804264309097` },
  { slug: "quranreel", name: "Quran Reel", by: "@Yiidiir", blurb: "Captions recitation clips word by word, with translation, as each ayah is recited. All in the browser.", platforms: ["Web"], links: { web: "https://quran-reel.com" }, tweet: `${X}yazinsai/status/2126914717017145589` },
  { slug: "laqta", name: "Laqta", by: "@yaseentolba", blurb: "Swaps endless scrolling for short Quran moments, and follows along as you recite from memory.", platforms: ["iPhone", "iPad"], links: { appStore: "https://apps.apple.com/app/id6829483602", web: "https://getlaqta.app" }, tweet: `${X}yaseentolba/status/2127579274433438160` },
  { slug: "quran-tajweed", name: "Quran Tajweed", by: "@_ksa402", blurb: "Open-source offline mushaf with colour-coded tajweed that scrolls along as you recite.", platforms: ["Android"], links: { github: "https://github.com/ksa402/Quran-Tajweed-Android" }, tweet: `${X}_ksa402/status/2128174464818884911` },
  { slug: "waqt", name: "Waqt", by: "@lonum1rus", blurb: "Prayer times, Quran, adhkar and qibla in Dhivehi and English, made in the Maldives.", platforms: ["iPhone", "Android", "Wear OS", "Windows", "Mac", "Linux", "Google TV"], links: { appStore: "https://apps.apple.com/app/id6762373284", googlePlay: "https://play.google.com/store/apps/details?id=mv.waqt.app", web: "https://waqt.mv" }, tweet: `${X}lonum1rus/status/2114029744241217547` },
  { slug: "sabaq", name: "Sabaq", by: "@LAS69_", blurb: "Learn to read and memorize the Quran, from the first letter to a whole surah, in French. It listens as you recite.", platforms: ["Web"], links: { web: "https://sabaq.fr" }, tweet: `${X}LAS69_/status/2129176459407417436` },
  { slug: "myislamhub", name: "MyIslamHub", by: "@AbuZayd93", blurb: "A French Quran site whose recitation mode hides the page and reveals each word as you say it. Hafs, Warsh and Qalun.", platforms: ["Web"], links: { web: "https://myislamhub.com" }, tweet: `${X}AbuZayd93/status/2129592124152652126` },
].map((a) => ({ ...a, shot: `/apps/${a.slug}.jpg`, icon: a.slug === "islameco" ? undefined : `/apps/${a.slug}-icon.png` }));

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

const card = (a: App) => {
  const links = LINK_ORDER.filter((k) => a.links[k]).map((k, i) => `<a class="${i === 0 ? "go" : ""}" href="${esc(a.links[k]!)}" target="_blank" rel="noopener">${LINK_LABEL[k]}</a>`);
  const by = a.by.startsWith("@") ? `<a href="https://x.com/${esc(a.by.slice(1))}" target="_blank" rel="noopener">${esc(a.by)}</a>` : esc(a.by);
  return `<li class="app" id="${esc(a.slug)}">
<div class="shot"><img src="${esc(a.shot)}" alt="${esc(a.name)} screenshot" loading="lazy" decoding="async" /></div>
<div class="app-body">
<div class="app-head">${a.icon ? `<img class="icon" src="${esc(a.icon)}" alt="" loading="lazy" />` : `<span class="icon" aria-hidden="true">${esc(a.name[0])}</span>`}<div><h2>${esc(a.name)}</h2><p class="by">by ${by}</p></div></div>
<p class="blurb">${esc(a.blurb)}</p>
<ul class="platforms">${a.platforms.map((p) => `<li>${esc(p)}</li>`).join("")}</ul>
<div class="links">${links.join("")}<a class="tweet" href="${esc(a.tweet)}" target="_blank" rel="noopener" aria-label="${esc(a.name)} on X">On X</a></div>
</div>
</li>`;
};

const CSS = `
.apps{list-style:none;display:grid;gap:clamp(20px,3vw,32px);max-width:1160px;margin:0 auto;grid-template-columns:repeat(auto-fill,minmax(min(100%,320px),1fr))}
.app{display:flex;flex-direction:column;border:1px solid var(--rule);border-radius:20px;overflow:hidden;background:var(--paper);scroll-margin-top:24px}
.shot{aspect-ratio:5/4;display:flex;align-items:center;justify-content:center;padding:20px;overflow:hidden;background:radial-gradient(120% 120% at 0 0,var(--blue-lit),var(--blue-deep))}
.shot img{display:block;max-width:100%;max-height:100%;width:auto;height:auto;border-radius:10px;box-shadow:0 20px 40px -12px rgb(0 0 0/.45)}
.app-body{display:flex;flex-direction:column;gap:12px;padding:18px 20px 20px;flex:1}
.app-head{display:flex;align-items:center;gap:12px}
.icon{flex-shrink:0;width:48px;height:48px;border-radius:12px;object-fit:cover;background:var(--blue);color:var(--white);display:grid;place-items:center;font-size:22px;font-weight:700;box-shadow:inset 0 0 0 1px rgb(0 0 0/.06)}
.app h2{font-size:22px;line-height:1.1}
.by{font-size:14px;color:var(--ink-2)}.by a{color:var(--link)}.by a:hover{text-decoration:underline}
.blurb{color:var(--ink-2);font-size:15px;line-height:1.5}
.platforms{list-style:none;display:flex;flex-wrap:wrap;gap:6px}
.platforms li{font-size:12px;font-weight:600;padding:3px 10px;border-radius:999px;background:var(--panel);color:var(--ink-2)}
.links{display:flex;flex-wrap:wrap;gap:8px;margin-top:auto;padding-top:6px}
.links a{display:inline-flex;align-items:center;height:40px;padding-inline:16px;border-radius:999px;border:1.5px solid var(--rule);font-size:14px;font-weight:600;color:var(--ink);transition:border-color .15s}
.links a:hover{border-color:var(--ink-2)}
.links a.go{background:var(--blue);border-color:var(--blue);color:var(--white)}.links a.go:hover{background:var(--blue-lit)}
.links a.tweet{border-color:transparent;color:var(--ink-2);padding-inline:8px}.links a.tweet:hover{color:var(--ink);text-decoration:underline}
.add{max-width:1160px;margin:clamp(40px,6vw,72px) auto 0;color:var(--ink-2);text-align:center;text-wrap:balance}.add a{color:var(--link);text-decoration:underline;text-underline-offset:4px;font-weight:600}
`;

export function createApps() {
  const app = new Hono();
  app.get("/apps", (c) =>
    c.html(
      page({
        title: "Apps built with Tilawa · Tilawa",
        description: "Quran apps that use Tilawa to follow recitation word by word, on the reader's own device.",
        path: "/apps",
        hero: `<p class="kicker">Built with Tilawa</p><h1>Apps that listen to you recite.</h1><p class="lede">${APPS.length} apps use Tilawa to follow recitation and catch memorization slips, all on the reader's own device. <a href="/#developers">Add it to yours</a>.</p>`,
        body: `<ol class="apps">${APPS.map(card).join("")}</ol><p class="add">Built something with Tilawa? <a href="https://x.com/yazinsai/status/2108073614545170558" target="_blank" rel="noopener">Reply to the thread on X</a> and we'll add it here.</p>`,
        css: CSS,
      }),
    ),
  );
  return app;
}
