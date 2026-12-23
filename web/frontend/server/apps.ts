import { Hono } from "hono";
import { type Lang, page } from "./blog.js";

/**
 * /apps and /ar/apps: apps built on Tilawa, submitted through the running thread or GitHub.
 * Screenshots and icons live in public/apps/<slug>.* (self-hosted: the site sends COEP require-corp).
 */

type Link = "web" | "webApp" | "appStore" | "googlePlay" | "testflight" | "github";
type App = { slug: string; name: string; by: string; blurb: string; ar: string; platforms: string[]; links: Partial<Record<Link, string>>; shot: string; icon?: string; tweet?: string };

const THREAD = "https://x.com/yazinsai/status/2108073614545170558";

// The page's words in each language. Store names stay as the stores write them.
const T = {
  en: {
    path: "/apps", alt: "/ar/apps", by: "by", onX: "On X", shot: "screenshot", web: "Website", webApp: "Open web app",
    platform: (p: string) => p,
    title: "Apps built with Tilawa · Tilawa",
    description: "Quran apps that use Tilawa to follow recitation word by word, on the reader's own device.",
    hero: (n: number) => `<p class="kicker">Built with Tilawa</p><h1>Apps that listen to you recite.</h1><p class="lede">${n} apps use Tilawa to follow recitation and catch memorization slips, all on the reader's own device. <a href="/#developers">Add it to yours</a>.</p>`,
    add: `Built something with Tilawa? <a href="${THREAD}" target="_blank" rel="noopener">Reply to the thread on X</a> and we'll add it here.`,
  },
  ar: {
    path: "/ar/apps", alt: "/apps", by: "من", onX: "على X", shot: "لقطة شاشة", web: "الموقع", webApp: "افتح تطبيق الويب",
    platform: (p: string) => ({ iPhone: "آيفون", iPad: "آيباد", Android: "أندرويد", Web: "الويب", Mac: "ماك", Chrome: "كروم", Windows: "ويندوز", Linux: "لينكس" })[p] ?? p,
    title: "تطبيقات مبنية على تلاوة · تلاوة",
    description: "تطبيقات قرآنية تستخدم تلاوة لمتابعة التلاوة كلمةً بكلمة، على جهاز القارئ نفسه.",
    hero: (n: number) => `<p class="kicker">مبني على تلاوة</p><h1>تطبيقات تستمع إليك وأنت تتلو.</h1><p class="lede">${n.toLocaleString("ar-EG")} تطبيقًا تستخدم تلاوة لمتابعة القراءة والتنبيه على أخطاء الحفظ، كلها على جهاز القارئ نفسه. <a href="/ar/#developers">أضِفه إلى تطبيقك</a>.</p>`,
    add: `بنيت شيئًا بتلاوة؟ <a href="${THREAD}" target="_blank" rel="noopener">ردّ على السلسلة في X</a> وسنضيفه هنا.`,
  },
};

const LINK_LABEL: Record<Exclude<Link, "web" | "webApp">, string> = { appStore: "App Store", googlePlay: "Google Play", testflight: "TestFlight", github: "GitHub" };
const LINK_ORDER: Link[] = ["appStore", "googlePlay", "testflight", "web", "webApp", "github"];

const X = "https://x.com/";
// Checked and left out (tweet id: reason). One comes back only if a name and a working public link now exist.
// 2107796533655617838 @M_GamaIEldin: no name or link
// 2125537412004618244 @manextech Musmi: the live site doesn't use Tilawa
// 2128120034941894756 @devsamlak: no app name or link
// 2128517286080258153 @fares_lass Qumemo: closed testing on Google Play, invite only
// 2129948561680871690 @DiNaMo__909 Criterion Quran: not released yet
// 2129902529802887584 @yougraphoff: no app name or link
// 2130563929525067873 @salim_sfi: no app name or link
// 2131442937733263825 @Abdalrhmanifp kuran-five.vercel.app: doesn't say it uses Tilawa
// 2130338698856120555 @hossamudin2: promotes tilawa.dev itself, not an app
// 2130104118320758911 @mukhtharcm tilawa_flutter, 2130241402202452400 @ikismail7 react-native-tilawa: developer libraries, not apps
export const APPS: App[] = [
  { slug: "quran-handsfree", name: "Quran Hands-Free", by: "Sudirman Hafidz", ar: "اقرأ القرآن دون لمس الشاشة: ابدأ التلاوة فيتعرّف على موضعك ويتابعك كلمةً بكلمة. مفتوح المصدر، بواجهة إندونيسية، ونسخة أندرويد تعمل دون إنترنت.", blurb: "Read the Quran without touching the screen: start reciting and it finds your place, then follows you word by word. Open source, in Indonesian, with an offline Android app.", platforms: ["Android", "Web"], links: { webApp: "https://quran-handsfree.sudirmanhafidz1.workers.dev", github: "https://github.com/sayahafidz1/quran-handsfree" } },
  { slug: "sahab-hifz", name: "Sahab Hifz", by: "Sahab", ar: "سمّع من حفظك وشاهد كل خطأ، مع مراجعة مجدولة وتفسير.", blurb: "Recite from memory and see every mistake, with scheduled revision and tafsir.", platforms: ["iPhone", "iPad"], links: { appStore: "https://apps.apple.com/app/id6751061436", web: "https://sahabhifz.com" }, tweet: `${X}yazinsai/status/2108073619251138574` },
  { slug: "nuqta", name: "Nuqta", by: "Nuqta", ar: "تعلّم العربية القرآنية والفصحى بقواعد مأخوذة من القرآن ونصوص حقيقية ومراجعة يومية.", blurb: "Learn Quranic and classical Arabic through grammar taught from the Quran, real texts and daily review.", platforms: ["iPhone", "Android"], links: { appStore: "https://apps.apple.com/app/id6761494826", googlePlay: "https://play.google.com/store/apps/details?id=co.nuqta.app", web: "https://nuqta.co" }, tweet: `${X}yazinsai/status/2108227919432593454` },
  { slug: "khatm", name: "Khatm", by: "@khatmapp", ar: "يحجب التطبيقات والمواقع المشتّتة حتى تقرأ آية من القرآن أو تتلوها.", blurb: "Blocks distracting apps and sites until you read or recite a verse of the Quran.", platforms: ["iPhone", "Android", "Chrome"], links: { appStore: "https://apps.apple.com/app/id6742319173", googlePlay: "https://play.google.com/store/apps/details?id=com.codeturnal.Khatm", web: "https://khatm.app" }, tweet: `${X}yazinsai/status/2109937390387093947` },
  { slug: "rusukh", name: "Rusūkh", by: "@mouchi6167", ar: "مخطط حفظ يناسب أسبوعك. سمّع من حفظك ويتابعك كلمة بكلمة، دون إنترنت.", blurb: "A hifz planner that fits your week. Recite from memory and it follows you word by word, offline.", platforms: ["iPhone", "iPad"], links: { appStore: "https://apps.apple.com/app/id6784409889" }, tweet: `${X}mouchi6167/status/2113662114481217551` },
  { slug: "al-quran-app", name: "Al Quran", by: "@al_quran_app", ar: "مصحف بلا إعلانات مع أكثر من ٥٠ قارئًا دون إنترنت. اتلُ أي آية بصوتك لتنتقل إليها مباشرة.", blurb: "Ad-free Quran with 50+ offline reciters. Recite any ayah aloud to jump straight to it.", platforms: ["iPhone", "Android"], links: { appStore: "https://apps.apple.com/app/id6804399573", googlePlay: "https://play.google.com/store/apps/details?id=com.quran.holyquran.app", web: "https://quran.huzaifasaeed.com" }, tweet: `${X}al_quran_app/status/2125095006650425818` },
  { slug: "quran-pencil", name: "Quran Pencil", by: "@ruqqq", ar: "مصحف مطابق للمطبوع صفحةً بصفحة يتابعك وأنت تتلو. مجاني، بلا إعلانات ولا حساب.", blurb: "A page-for-page printed mushaf that follows along as you recite. Free, no ads, no account.", platforms: ["iPhone", "Android"], links: { googlePlay: "https://play.google.com/store/apps/details?id=sg.ruqqq.quranpencil", testflight: "https://testflight.apple.com/join/RfNmkCSt", web: "https://quranpencil.pages.dev" }, tweet: `${X}ruqqq/status/2125122498522124741` },
  { slug: "ansit", name: "Ansit", by: "Abdollah Kandrani", ar: "يتعرّف على القارئ الذي تسمعه ويتابع التلاوة في المصحف. أكثر من ٢٤٠ قارئًا، مع التفسير واختبارات الحفظ.", blurb: "Names the reciter playing nearby and follows along in the mushaf. 240+ reciters, tafsir and hifz tests.", platforms: ["iPhone", "iPad", "Mac"], links: { appStore: "https://apps.apple.com/app/id6821129228" }, tweet: `${X}yazinsai/status/2125575455075905914` },
  { slug: "islameco", name: "Islam Eco", by: "@RichKlear", ar: "أخفِ الآيات وسمّع من حفظك مع تنبيه على الكلمات الخاطئة، أو عُدّ أذكارك بصوتك.", blurb: "Hide the verses and recite from memory with hints on wrong words, or count adhkar by voice.", platforms: ["Web"], links: { web: "https://islameco.com" }, tweet: `${X}RichKlear/status/2126031804264309097` },
  { slug: "quranreel", name: "Quran Reel", by: "@Yiidiir", ar: "يضيف ترجمة وتعليقًا كلمةً بكلمة على مقاطع التلاوة مع كل آية، كله داخل المتصفح.", blurb: "Captions recitation clips word by word, with translation, as each ayah is recited. All in the browser.", platforms: ["Web"], links: { web: "https://quran-reel.com" }, tweet: `${X}yazinsai/status/2126914717017145589` },
  { slug: "laqta", name: "Laqta", by: "@yaseentolba", ar: "يستبدل التمرير اللانهائي بلحظات قصيرة مع القرآن، ويتابعك وأنت تسمّع من حفظك.", blurb: "Swaps endless scrolling for short Quran moments, and follows along as you recite from memory.", platforms: ["iPhone", "iPad"], links: { appStore: "https://apps.apple.com/app/id6829483602", web: "https://getlaqta.app" }, tweet: `${X}yaseentolba/status/2127579274433438160` },
  { slug: "quran-tajweed", name: "Quran Tajweed", by: "@_ksa402", ar: "مصحف مفتوح المصدر يعمل دون إنترنت، بتلوين أحكام التجويد، ويتقدم معك وأنت تتلو.", blurb: "Open-source offline mushaf with colour-coded tajweed that scrolls along as you recite.", platforms: ["Android"], links: { github: "https://github.com/ksa402/Quran-Tajweed-Android" }, tweet: `${X}_ksa402/status/2128174464818884911` },
  { slug: "waqt", name: "Waqt", by: "@lonum1rus", ar: "مواقيت الصلاة والقرآن والأذكار والقبلة بالديفهي والإنجليزية، صُنع في جزر المالديف.", blurb: "Prayer times, Quran, adhkar and qibla in Dhivehi and English, made in the Maldives.", platforms: ["iPhone", "Android", "Wear OS", "Windows", "Mac", "Linux", "Google TV"], links: { appStore: "https://apps.apple.com/app/id6762373284", googlePlay: "https://play.google.com/store/apps/details?id=mv.waqt.app", web: "https://waqt.mv" }, tweet: `${X}lonum1rus/status/2114029744241217547` },
  { slug: "sabaq", name: "Sabaq", by: "@LAS69_", ar: "تعلّم قراءة القرآن وحفظه بالفرنسية، من الحرف الأول حتى سورة كاملة. يستمع إليك وأنت تتلو.", blurb: "Learn to read and memorize the Quran, from the first letter to a whole surah, in French. It listens as you recite.", platforms: ["Web"], links: { web: "https://sabaq.fr" }, tweet: `${X}LAS69_/status/2129176459407417436` },
  { slug: "myislamhub", name: "MyIslamHub", by: "@AbuZayd93", ar: "موقع قرآني بالفرنسية فيه وضع تسميع يخفي الصفحة ويُظهر كل كلمة عند نطقها. حفص وورش وقالون.", blurb: "A French Quran site whose recitation mode hides the page and reveals each word as you say it. Hafs, Warsh and Qalun.", platforms: ["Web"], links: { web: "https://myislamhub.com" }, tweet: `${X}AbuZayd93/status/2129592124152652126` },
  { slug: "masahif", name: "Masahif", by: "@shlinfosystems", ar: "خمسة مصاحف مطابقة للمطبوع. أخفِ الصفحة وسمّع من حفظك فتظهر كل كلمة عند نطقها.", blurb: "Five mushafs, true to the printed page. Hide the page and recite from memory; each word appears as you say it.", platforms: ["iPhone", "iPad", "Mac"], links: { appStore: "https://apps.apple.com/app/id6796285713" }, tweet: `${X}shlinfosystems/status/2129950144091373761` },
  { slug: "jamiulfutuh", name: "Jamiul Futuh", by: "@subair_zufi", ar: "تطبيق المسجد الهندي الكبير: القرآن والأذكار ومواقيت الصلاة والقبلة والتقويم الهجري وأخبار المسجد.", blurb: "The Indian Grand Masjid's app: Quran, adhkar, prayer times, qibla, Hijri calendar and masjid news.", platforms: ["iPhone", "iPad", "Android"], links: { appStore: "https://apps.apple.com/app/id6751220086", googlePlay: "https://play.google.com/store/apps/details?id=ziqx.jamiulfutuh", web: "https://www.jamiulfutuh.com" }, tweet: `${X}subair_zufi/status/2130835893317742691` },
  { slug: "simple-quran", name: "Simple Quran", by: "@hashtagmir", ar: "اقرأ القرآن عبارةً بعبارة مع الترجمة الإنجليزية تحتها. أخفِ الكلمات وسمّع من حفظك فيستمع إليك.", blurb: "Read the Quran phrase by phrase with the English under each. Hide the words and it listens as you recite.", platforms: ["iPhone", "iPad", "Android"], links: { appStore: "https://apps.apple.com/app/id6746423372", googlePlay: "https://play.google.com/store/apps/details?id=com.hamir.simplequran", web: "https://www.simplequran.app" }, tweet: `${X}hashtagmir/status/2130941181483978805` },
  { slug: "qiraah", name: "Qira'ah", by: "@munaz_c", ar: "مصحف المدينة صفحةً بصفحة مع الروايات العشرين. وضع التسميع يتابعك كلمةً بكلمة ويعلّم الأخطاء.", blurb: "The Madinah mushaf page for page, with all 20 riwayat. Live Recite follows you word by word and marks slips.", platforms: ["iPhone", "iPad"], links: { appStore: "https://apps.apple.com/app/id6757612111", web: "https://qiraah.app" }, tweet: `${X}munaz_c/status/2128345126535569607` },
  { slug: "mualim", name: "Mualim", by: "@MualimApp", ar: "القرآن والحديث والصلاة في تطبيق واحد. تدريب الحفظ يستمع إليك على جهازك ويتحقق من تلاوتك.", blurb: "Quran, hadith and prayer in one app. Hifz practice listens on your device and checks your recitation.", platforms: ["Android", "Web"], links: { googlePlay: "https://play.google.com/store/apps/details?id=com.mualim.app", web: "https://mualim.app" }, tweet: `${X}MualimApp/status/2128414536403243413` },
  { slug: "versile", name: "Versile", by: "@hassan_zameel", ar: "ألعاب قرآنية يومية. «بطل الحفظ» يساعدك على حفظ جزء عمّ ويُظهر كل كلمة عند سماعها.", blurb: "Daily Quran games. Hifz Champ helps you memorize Juz ʿAmma and shows each word as it's heard.", platforms: ["Web", "Android"], links: { googlePlay: "https://play.google.com/store/apps/details?id=com.versile.app", web: "https://versile.zameel7.me/hifz-champ" }, tweet: `${X}hassan_zameel/status/2131083321593802819` },
  { slug: "tasbih", name: "Tasbih", by: "@amsi96xl", ar: "موقع للذكر فيه صفحة تلاوة: اتلُ القرآن ويتابع موضعك كلمةً بكلمة.", blurb: "A remembrance site with a Tilawa page: recite the Quran and it follows your place word by word.", platforms: ["Web"], links: { web: "https://tasbih.om/en/tilawa/" }, tweet: `${X}amsi96xl/status/2130021985975668756` },
  { slug: "ayah", name: "Ayah", by: "@ibrmokdad", ar: "سمّع من حفظك وراجع الأخطاء المحتملة واحتفظ بمذكرة استماع. يعمل في المتصفح على جهازك.", blurb: "Practise from memory, review possible mistakes and keep a listening journal. Runs in the browser, on your device.", platforms: ["Web"], links: { web: "https://ayah.whhite.com", github: "https://github.com/ibrahimokdadov/ayah-quran" }, tweet: `${X}ibrmokdad/status/2128428578262159374` },
  { slug: "quran-tty", name: "quran-tty", by: "@abdussamadbello", ar: "مصحف يعمل في الطرفية. سمّع من حفظك فيتابعك وينبّه على الآيات التي تخطّيتها.", blurb: "A Quran reader for the terminal. Recite from memory and it follows along and flags skipped ayahs.", platforms: ["Mac", "Linux", "Windows"], links: { github: "https://github.com/Zulaiy/quran-tty" }, tweet: `${X}abdussamadbello/status/2129407336955473949` },
  { slug: "saff", name: "Saff", by: "@Rahatcodes", ar: "يستمع إلى صلاة الجماعة ويعرض كل سورة وآية تلاها الإمام مع معناها، على جهازك ودون إنترنت.", blurb: "Listens to the congregational prayer and shows every surah and ayah the imam recited, with its meaning. On-device, offline.", platforms: ["iPhone"], links: { appStore: "https://apps.apple.com/app/id6845892912", web: "https://trysaff.com" }, tweet: `${X}Rahatcodes/status/2132841954044170532` },
  { slug: "hasanah", name: "Hasanah", by: "@Amirobtw", ar: "تابع البث المباشر من الحرم المكي كلمةً بكلمة، واصنع مقاطع قرآنية بترجمة تلقائية، واحفظ القرآن مع ملاحظات ذكية.", blurb: "Follow the Makkah live stream word by word, make captioned Quran videos, and memorize with AI feedback.", platforms: ["Web"], links: { web: "https://hasanah.app" }, tweet: `${X}Amirobtw/status/2133554353889820732` },
  { slug: "teacher-quran", name: "The Teacher Quran", by: "@alhlhli", ar: "المصحف المعلم كاملًا بتسعة من كبار القراء، بخطوط مصحف المدينة والتفسير والتسميع الذكي.", blurb: "The full teaching mushaf with nine master reciters, Madinah mushaf fonts, tafsir and smart recitation practice.", platforms: ["Web"], links: { web: "https://alhlhli.github.io/The-teacher-Quran/" }, tweet: `${X}alhlhli/status/2134010603253497931` },
  { slug: "tilawa-android", name: "Tilawa Hifz (تلاوة)", by: "0Br19n", ar: "مصحف يتابع تلاوتك كلمةً بكلمة وينبّهك إلى الأخطاء، مع خطة يومية للحفظ والمراجعة، واختبارات بلا مصحف، وورد للختمة. يعمل دون إنترنت.", blurb: "An open-source, offline hifz app with an Arabic mushaf that follows your recitation and flags mistakes, a daily memorization and revision plan, tests without the mushaf, and a khatma wird.", platforms: ["Android", "Web"], links: { web: "https://0br19n.github.io/tilawa-web/", webApp: "https://0br19n.github.io/tilawa-web/app/", github: "https://github.com/0Br19n/tilawa-web" }, shot: "/apps/tilawa-android.webp" },
].map((a) => ({ ...a, shot: a.shot ?? `/apps/${a.slug}.jpg`, icon: ["islameco", "quran-tty", "tilawa-android"].includes(a.slug) ? undefined : `/apps/${a.slug}-icon.png` }));

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

const card = (t: (typeof T)[Lang]) => (a: App) => {
  const labels = { ...LINK_LABEL, web: t.web, webApp: t.webApp };
  const links = LINK_ORDER.filter((k) => a.links[k]).map((k, i) => `<a class="${i === 0 ? "go" : ""}" href="${esc(a.links[k]!)}" target="_blank" rel="noopener">${labels[k]}</a>`);
  const tweet = a.tweet ? `<a class="tweet" href="${esc(a.tweet)}" target="_blank" rel="noopener" aria-label="${esc(a.name)} ${t.onX}">${t.onX}</a>` : "";
  const by = `<bdi>${a.by.startsWith("@") ? `<a href="https://x.com/${esc(a.by.slice(1))}" target="_blank" rel="noopener" dir="ltr">${esc(a.by)}</a>` : esc(a.by)}</bdi>`;
  return `<li class="app" id="${esc(a.slug)}">
<div class="shot"><img src="${esc(a.shot)}" alt="${esc(a.name)} ${t.shot}" loading="lazy" decoding="async" /></div>
<div class="app-body">
<div class="app-head">${a.icon ? `<img class="icon" src="${esc(a.icon)}" alt="" loading="lazy" />` : `<span class="icon" aria-hidden="true">${esc(a.name[0])}</span>`}<div><h2><bdi>${esc(a.name)}</bdi></h2><p class="by">${t.by} ${by}</p></div></div>
<p class="blurb">${esc(t === T.ar ? a.ar : a.blurb)}</p>
<ul class="platforms">${a.platforms.map((p) => `<li>${esc(t.platform(p))}</li>`).join("")}</ul>
<div class="links">${links.join("")}${tweet}</div>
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
  for (const lang of ["en", "ar"] as const) {
    const t = T[lang];
    app.get(t.path, (c) =>
      c.html(
        page({
          title: t.title,
          description: t.description,
          path: t.path,
          alt: t.alt,
          lang,
          hero: t.hero(APPS.length),
          body: `<ol class="apps">${APPS.map(card(t)).join("")}</ol><p class="add">${t.add}</p>`,
          css: CSS,
        }),
      ),
    );
  }
  return app;
}
