// Renders the /app share cards, public/app/og-app.png and og-app-ar.png (1200x630), from the app's real screenshots.
// Usage: node scripts/app-og.mjs   (needs Playwright's Chromium: npx playwright install chromium)
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { chromium } from "playwright";

const pub = new URL("../public/", import.meta.url);
const data = (path, type) => `data:${type};base64,${readFileSync(new URL(path, pub)).toString("base64")}`;
const shot = (name) => data(`app/${name}.webp`, "image/webp");

const COPY = {
  en: {
    dir: "ltr", out: "app/og-app.png", h1: "The Mushaf that listens.",
    body: "Recite and Tilawa follows you word by word, catches memorization slips and can check your tajweed. On your phone, offline.",
    pills: ["Free beta", "iPhone and Android"],
  },
  ar: {
    dir: "rtl", out: "app/og-app-ar.png", h1: "مصحفٌ يستمع إليك.",
    body: "اقرأ ويتابعك تلاوة كلمةً كلمة، وينبّهك إلى أخطاء الحفظ، ويراجع تجويدك إن شئت. على هاتفك، ودون إنترنت.",
    pills: ["نسخة تجريبية مجانية", "آيفون وأندرويد"],
  },
};

const phone = (cls, name) => `<div class="phone ${cls}"><span class="screen"><img src="${shot(name)}" /></span></div>`;

const html = (lang, c) => `<!doctype html><html lang="${lang}" dir="${c.dir}"><head><meta charset="utf-8"><style>
@font-face{font-family:B;src:url(${data("fonts/bricolage-grotesque-latin.woff2", "font/woff2")}) format("woff2");font-weight:200 800;font-stretch:75% 100%}
@font-face{font-family:A;font-weight:500;src:url(${data("fonts/ibm-plex-sans-arabic-arabic-500.woff2", "font/woff2")}) format("woff2")}
@font-face{font-family:A;font-weight:700;src:url(${data("fonts/ibm-plex-sans-arabic-arabic-700.woff2", "font/woff2")}) format("woff2")}
*{margin:0;padding:0;box-sizing:border-box}
html,body{width:1200px;height:630px;overflow:hidden}
body{position:relative;color:#fcfbf7;font-family:B,A,sans-serif;-webkit-font-smoothing:antialiased;background:radial-gradient(110% 130% at 22% 0,#2a3bf8 0,#1b29e0 45%,#0f1899 100%)}
html[lang=ar] body{font-family:A,B,sans-serif}
.copy{position:absolute;top:60px;bottom:62px;inset-inline-start:72px;width:590px;display:flex;flex-direction:column;z-index:3}
.brand{display:flex;align-items:center;gap:16px}
.brand img{width:60px;height:60px;border-radius:14px;box-shadow:0 10px 24px -10px rgb(0 0 0/.6),0 0 0 1.5px rgb(252 251 247/.3)}
.word{display:flex;align-items:baseline;gap:12px;font-size:36px;font-weight:700;letter-spacing:-.04em;font-stretch:85%}
.word span{font:500 28px/1 A,sans-serif;letter-spacing:0;opacity:.72}
h1{margin-top:auto;font-size:96px;line-height:.94;font-weight:650;font-stretch:86%;letter-spacing:-.03em}
html[lang=ar] h1{font-size:70px;line-height:1.15;font-weight:700;letter-spacing:0;white-space:nowrap}
p{margin-top:24px;font-size:27px;line-height:1.38;opacity:.9;max-width:20.5em;text-wrap:pretty}
html[lang=ar] p{font-size:27px;line-height:1.6;font-weight:500}
.pills{display:flex;gap:12px;margin-top:30px}
.pill{display:flex;align-items:center;height:46px;padding:0 20px;border-radius:999px;font-size:21px;font-weight:600;background:rgb(252 251 247/.12);box-shadow:inset 0 0 0 1.5px rgb(252 251 247/.28)}
html[lang=ar] .pill{font-size:21px;font-weight:700}
.pill.gold{background:#E7A93F;color:#2B1C04;box-shadow:none}
.phones{position:absolute;top:0;bottom:0;inset-inline-end:0;width:520px}
.glow{position:absolute;inset:200px 40px -120px 60px;background:radial-gradient(closest-side,rgb(231 169 63/.55),transparent);filter:blur(30px)}
.phone{position:absolute;display:grid;border-radius:15.5%/7.3%;background:linear-gradient(150deg,#45484f,#15161b 38%,#0a0b0d);box-shadow:inset 0 0 0 1.5px rgb(255 255 255/.16),0 40px 80px -30px rgb(3 6 50/.85)}
.screen{position:relative;display:block;margin:3.4%;border-radius:12.6%/5.8%;overflow:hidden;background:#FBF8F1}
.screen img{display:block;width:100%;height:auto}
.screen::after{content:"";position:absolute;top:1.3%;left:38.8%;width:22.4%;height:4.1%;border-radius:99px;background:#060607}
.front{width:300px;top:58px;inset-inline-start:128px;transform:rotate(-3deg);z-index:2}
.back-a{width:244px;top:150px;inset-inline-start:-4px;transform:rotate(-11deg);opacity:.96}
.back-b{width:244px;top:118px;inset-inline-start:290px;transform:rotate(8deg);opacity:.96}
html[dir=rtl] .phones{inset-inline-end:-40px}html[dir=rtl] .front{transform:rotate(3deg)}html[dir=rtl] .back-a{transform:rotate(11deg)}html[dir=rtl] .back-b{transform:rotate(-8deg)}
</style></head><body>
<div class="copy">
<div class="brand"><img src="${data("app/icon.svg", "image/svg+xml")}" /><div class="word">tilawa<span>تلاوة</span></div></div>
<h1>${c.h1}</h1><p>${c.body}</p>
<div class="pills"><span class="pill gold">${c.pills[0]}</span><span class="pill">${c.pills[1]}</span></div>
</div>
<div class="phones"><div class="glow"></div>${phone("back-a", "page-dark")}${phone("back-b", "hide-mode")}${phone("front", "follow-along")}</div>
</body></html>`;

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 1 });
for (const [lang, c] of Object.entries(COPY)) {
  await page.setContent(html(lang, c), { waitUntil: "load" });
  await page.evaluate(() => document.fonts.ready);
  const out = new URL(c.out, pub).pathname;
  await page.screenshot({ path: out, type: "png" });
  try {
    execFileSync("pngquant", ["--quality", "80-95", "--strip", "--force", "--output", out, out]); // ~4x smaller; a share card has a size budget
  } catch {
    console.warn("pngquant not found or failed: kept the full-size PNG");
  }
  console.log(out);
}
await browser.close();
