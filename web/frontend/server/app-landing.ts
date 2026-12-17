import { Hono } from "hono";
import { type Lang, page } from "./blog.js";

/**
 * /app and /ar/app: the Tilawa app (tilawa-app, dev.tilawa.app) — live on the App Store for iPhone and iPad (with
 * TestFlight for early builds) and in Google Play closed testing on Android, where joining a Google Group is the
 * invite. Everything the page shows is self-hosted in public/app/, since the site sends COEP require-corp:
 * - screenshots: tilawa-app/store/media/raw/ios-*.png at 640px wide, as WebP
 * - qr-*.svg: `npx qrcode@1.5.4 -t svg -e M -q 2 -d '#101114' -l '#ffffff' -o public/app/qr-<name>.svg <url>`
 * - og-app.png, og-app-ar.png: `node scripts/app-og.mjs`
 */

const SITE = "https://tilawa.dev";

export const LINKS = {
  appStore: "https://apps.apple.com/app/id6843028659",
  testflight: "https://testflight.apple.com/join/RY1N7mzq",
  group: "https://groups.google.com/g/tilawa-android-testers",
  optIn: "https://play.google.com/apps/testing/dev.tilawa.app",
  play: "https://play.google.com/store/apps/details?id=dev.tilawa.app",
} as const;

const SHOTS = { follow: "/app/follow-along.webp", mistake: "/app/mistake.webp", hide: "/app/hide-mode.webp", dark: "/app/page-dark.webp" } as const;

type Step = { title: string; body: string; cta: string; href: string; primary?: boolean; newTab?: boolean };
type Flow = { name: string; intro: string; qr: string; qrAlt: string; qrText: string; steps: Step[] };
type Feature = { kicker: string; title: string; body: string };

// The app's own words where it has them (tilawa-app/src/ui/i18n.ts): the six checks, Hide mode, Listen in the background.
const T = {
  en: {
    path: "/app", alt: "/ar/app", locale: "en_US", altLocale: "ar_AR", digits: ["1", "2", "3"],
    title: "Tilawa app: the Quran reader that listens as you recite",
    description: "Recite and Tilawa follows you word by word, catches memorization slips and checks pronunciation and tajweed. Free for iPhone, iPad and Android. Offline, no account, no ads.",
    ogImage: "/app/og-app.png",
    ogAlt: "Tilawa on iPhone, highlighting the word being recited on a Mushaf page. The Mushaf that listens.",
    kicker: "<b>Tilawa</b> for iPhone and Android", badge: "Free · Offline",
    h1: "The Mushaf that listens.",
    lede: "Open the Mushaf, tap the mic and recite. Tilawa follows you word by word, catches missed words, and checks your pronunciation and tajweed. Everything runs on your phone, even offline.",
    heroAlt: "Tilawa on iPhone: a page of Surat Al-Mulk with the word being recited lit in gold",
    getTitle: "Get Tilawa", pickLabel: "Choose your phone", done: "Done", restart: "Start over",
    allDone: "You’re all set. Open Tilawa from your home screen.",
    ios: {
      name: "iPhone and iPad",
      intro: `Available now on the App Store for iPhone and iPad. Want early releases first? Join the <a href="${LINKS.testflight}" target="_blank" rel="noopener">TestFlight beta</a>.`,
      qr: "/app/qr-iphone.svg", qrAlt: "QR code that opens Tilawa on the App Store",
      qrText: "<b>On a computer?</b> Point your iPhone’s camera here to open Tilawa on the App Store.",
      steps: [
        { title: "Download from the App Store", body: "Free for iPhone and iPad. Works offline right after install, with no account needed.", cta: "Download on the App Store", href: LINKS.appStore, primary: true },
      ],
    } satisfies Flow,
    android: {
      name: "Android",
      intro: "Tilawa is in testing on Google Play, where only testers can see it. Getting in takes three taps.",
      qr: "/app/qr-android.svg", qrAlt: "QR code that opens these steps on your phone",
      qrText: "<b>On a computer?</b> Scan this with your Android phone to open these steps there, or do steps 1 and 2 here with the Google account on your phone.",
      steps: [
        { title: "Join the testers group", body: "If you see “You don’t have permission”, tap <b>Sign in</b> at the top first, using the Google account on your Play Store. Then tap <b>Join group</b>.", cta: "Join the Google Group", href: LINKS.group, newTab: true },
        { title: "Become a tester", body: "Tap <b>Become a tester</b> on Google Play’s page.", cta: "Accept the invite", href: LINKS.optIn, newTab: true },
        { title: "Install from Google Play", body: "Tilawa now shows up in the Play Store. Tap <b>Install</b>.", cta: "Open Google Play", href: LINKS.play },
      ],
    } satisfies Flow,
    account: "Use the same Google account you use in the Play Store. If step 3 says “Item not found”, check that you joined the group and tapped “Become a tester” with that same account.",
    keep: "Please keep Tilawa installed for 14 days. It helps unlock the public Google Play release for everyone.",
    trust: ["Works offline", "Your voice stays on your phone", "Free", "No account", "No ads"],
    showTitle: "A Mushaf that keeps up with you.",
    features: {
      follow: { kicker: "Follow-along", title: "Follows you word by word", body: "The word you’re on lights up as you say it, the words you’ve said fade a little, and the page turns as you go." },
      mistake: { kicker: "Memorization", title: "Catches the slips, then tests your hifz", body: "A missed, changed or added word gets a quiet underline. Tap it to see what was expected. Turn on Hide mode and the words disappear, then come back one by one as you recite them. Stuck? Hint shows the next one." },
      pron: { kicker: "Tilawa v5", title: "Pronunciation and tajweed, at your level", body: "Pick Easy, Normal or Strict to set how closely Tilawa listens. Normal is on by default and checks words, letters, vowels and madd as you recite, with live alerts and a short buzz on confirmed slips. Switch to Easy for words only, Strict for all six tajweed checks, or customize the rules yourself." },
      dark: { kicker: "Background listening", title: "Keep reciting with the screen locked", body: "Turn on Listen in the background and Tilawa keeps following you when you lock the phone or switch apps. At night, dark mode turns the page a deep green that’s easy on the eyes." },
    } satisfies Record<string, Feature>,
    alts: {
      follow: "A Mushaf page in Tilawa with the word being recited lit in gold and the words already said faded",
      mistake: "Tilawa’s sheet for a skipped passage, showing the expected word and a “That wasn’t a mistake” button",
      hide: "Hide mode: the page is blank except for the words recited so far",
      dark: "A Mushaf page in Tilawa’s dark mode, cream script on deep green",
    },
    levelsTitle: "Checking levels",
    levels: [
      ["Easy", "Words only, with 2 seconds to correct yourself."],
      ["Normal", "Default. Checks words, letters, vowels and madd as you recite."],
      ["Strict", "Checks words, pronunciation and all six tajweed rules more closely."],
    ],
    checksTitle: "Customize what to check",
    checks: [
      ["Letters", "مخارج الحروف", "Close letters kept apart, like ق and ك, or ص and س."],
      ["Vowels and shadda", "الحركات والشدة", "Fatḥa, kasra and ḍamma, and doubled letters given their full weight."],
      ["Madd", "المدود", "Each elongation held for its length in Ḥafṣ."],
      ["Tafkhīm", "التفخيم", "The heavy letters of خُصَّ ضَغْطٍ قِظْ, said with a full mouth."],
      ["Ghunna", "الغنة", "The nasal sound of ن and م, held where it’s due."],
      ["Qalqalah", "القلقلة", "A slight echo on the letters of قُطْبُ جَدٍّ when they rest."],
    ],
    onPage: "On the page", legendMistake: "Memorization mistake", legendNote: "Pronunciation note",
    practice: "Pronunciation notes are a practice aid, not a grade. Check them with a teacher.",
    more: ["The Madani Mushaf, all 604 pages with their printed line breaks, or one continuous scroll", "Jump to any surah, juz or page", "Bookmarks, last read and khatma progress", "A memorization map of all 604 pages, coloured by your last test", "English and Arabic, light and dark"],
    privacyKicker: "Privacy",
    privacyTitle: "Your voice stays on your phone.",
    privacy: [
      ["Listens only when you ask", "Tilawa hears you only while the mic button is on."],
      ["Recognized on the phone", "Your recitation is processed on the phone itself, with no connection needed."],
      ["Sent only if you choose", "A short recording reaches the Tilawa team only when you send a report. You can delete it later."],
      ["Nothing tracking you", "No account, no analytics, no ads, and no third-party code that collects data."],
    ],
    privacyLink: `<a href="/privacy">Read the privacy policy</a>`,
    faqTitle: "Questions",
    faq: [
      ["Google Play says “Item not found”. What do I do?", `Google only shows Tilawa to testers. Open the <a href="${LINKS.group}" target="_blank" rel="noopener">testers group</a> and tap Join group, then open the <a href="${LINKS.optIn}" target="_blank" rel="noopener">invite page</a> and tap Become a tester. Do both with the Google account that’s signed in to the Play Store on your phone. If the phone has more than one account, switch to that one in the Play Store. Then try step 3 again. It can take a few minutes to show up.`],
      ["Why does Android need a Google Group?", "While an app is in testing, Google Play lets only invited testers install it. Joining the group is the invite: one tap adds your Google account to Tilawa’s testers. Testers who keep Tilawa installed for 14 days help unlock the public release on Google Play."],
      ["Should I install from the App Store or TestFlight on iPhone?", `Most people should install directly from the <a href="${LINKS.appStore}">App Store</a>. If you want early builds before they finish App Store review, you can join the public <a href="${LINKS.testflight}" target="_blank" rel="noopener">TestFlight beta</a> with no invite code needed.`],
      ["Does my voice leave my phone?", "No. Tilawa listens only while the mic is on, and recognition runs on your phone. A short recording is sent only if you choose to send a report about a mistake the app made, and you can delete it later from Settings → Sent reports. There’s no account, no analytics and no ads."],
      ["How do Easy, Normal and Strict checking levels work?", "Tilawa starts in Normal mode, checking words, letters, vowels and madd as you recite. Switch between Easy (words only, with 2 seconds to self-correct), Normal, and Strict (all six pronunciation and tajweed checks, more closely) anytime in Settings or from the Display sheet while reading. You can also customize individual rules."],
      ["Is Tilawa really free?", "Yes. No ads, no account and no subscription. The recognition engine inside it is open source."],
      ["When will Tilawa open publicly on Google Play?", "Tilawa is already live on the Apple App Store for iPhone and iPad. On Android it is finishing Google Play’s closed testing period, which testers who keep it installed for 14 days help unlock. Join the Android test today and updates come to you automatically."],
    ] as [string, string][],
    ctaTitle: "Recite tonight with Tilawa.",
    ctaBody: "Free for iPhone, iPad and Android. No account, no ads.",
    ctaIos: "Get it for iPhone", ctaAndroid: "Get it for Android",
  },
  ar: {
    path: "/ar/app", alt: "/app", locale: "ar_AR", altLocale: "en_US", digits: ["١", "٢", "٣"],
    title: "تطبيق تلاوة: مصحفٌ يستمع إليك وأنت تتلو",
    description: "اقرأ ويتابعك تلاوة كلمةً كلمة، وينبّهك إلى أخطاء الحفظ، ويراجع النطق والتجويد بمستويات مبسّط ومتوازن ودقيق. مجاني للآيفون والأندرويد، دون إنترنت، بلا حساب ولا إعلانات.",
    ogImage: "/app/og-app-ar.png",
    ogAlt: "تلاوة على الآيفون يُظلِّل الكلمة التي تُتلى في صفحة من المصحف. مصحفٌ يستمع إليك.",
    kicker: "<b>تلاوة</b> للآيفون والأندرويد", badge: "مجاني · دون إنترنت",
    h1: "مصحفٌ يستمع إليك.",
    lede: "افتح المصحف، واضغط الميكروفون، واقرأ. يتابعك تلاوة كلمةً كلمة، وينبّهك إلى الكلمات التي فاتتك، ويراجع نطقك وتجويدك. وكل ذلك على هاتفك، حتى دون إنترنت.",
    heroAlt: "تلاوة على الآيفون: صفحة من سورة الملك والكلمة التي تُتلى مضاءة بالذهبي",
    getTitle: "حمّل تلاوة", pickLabel: "اختر هاتفك", done: "تمّت", restart: "ابدأ من جديد",
    allDone: "تمّ كل شيء. افتح تلاوة من الشاشة الرئيسية.",
    ios: {
      name: "آيفون وآيباد",
      intro: `متاح الآن على App Store للآيفون والآيباد. وإن أردت تجربة التحديثات مبكرًا قبل وصولها إلى المتجر، يمكنك الانضمام إلى <a href="${LINKS.testflight}" target="_blank" rel="noopener">نسخة TestFlight التجريبية</a>.`,
      qr: "/app/qr-iphone.svg", qrAlt: "رمز QR يفتح تلاوة في App Store",
      qrText: "<b>على الحاسوب؟</b> وجّه كاميرا الآيفون إلى الرمز ليفتح تلاوة في <bdi>App Store</bdi>.",
      steps: [
        { title: "حمّل من App Store", body: "مجاني للآيفون والآيباد. يعمل دون إنترنت فور التثبيت، وبلا حساب.", cta: "حمّل من App Store", href: LINKS.appStore, primary: true },
      ],
    } satisfies Flow,
    android: {
      name: "أندرويد",
      intro: "تلاوة في مرحلة الاختبار على Google Play، ولا يراه هناك إلا المختبِرون. والانضمام إليهم ثلاث خطوات سريعة.",
      qr: "/app/qr-android-ar.svg", qrAlt: "رمز QR يفتح هذه الخطوات على هاتفك",
      qrText: "<b>على الحاسوب؟</b> امسح الرمز بهاتف الأندرويد لتفتح هذه الخطوات عليه، أو نفّذ الخطوتين ١ و٢ هنا بحساب Google الذي على هاتفك.",
      steps: [
        { title: "انضم إلى مجموعة المختبِرين", body: "إن ظهرت رسالة «ليس لديك إذن» <bdi>(You don’t have permission)</bdi>، فاضغط أولًا «تسجيل الدخول» <bdi>(Sign in)</bdi> في الأعلى بحساب Google الذي في متجر Play، ثم اضغط «الانضمام إلى المجموعة» <bdi>(Join group)</bdi>.", cta: "انضم إلى مجموعة Google", href: LINKS.group, newTab: true },
        { title: "كن مختبِرًا", body: "اضغط «أصبح مختبِرًا» <bdi>(Become a tester)</bdi> في صفحة Google Play.", cta: "اقبل الدعوة", href: LINKS.optIn, newTab: true },
        { title: "ثبّت من Google Play", body: "سيظهر تلاوة الآن في متجر Play. اضغط «تثبيت».", cta: "افتح Google Play", href: LINKS.play },
      ],
    } satisfies Flow,
    account: "استخدم حساب Google نفسه الذي تستخدمه في متجر Play. وإن قالت الخطوة ٣ إن التطبيق غير موجود <bdi>(Item not found)</bdi>، فتأكد أنك انضممت إلى المجموعة وضغطت «أصبح مختبِرًا» بالحساب نفسه.",
    keep: "نرجو أن تُبقي تلاوة مثبّتًا ١٤ يومًا، فهذا يساعد على إطلاقه للجميع على Google Play.",
    trust: ["يعمل دون إنترنت", "صوتك يبقى على هاتفك", "مجاني", "بلا حساب", "بلا إعلانات"],
    showTitle: "مصحفٌ يواكبك وأنت تتلو.",
    features: {
      follow: { kicker: "المتابعة", title: "يتابعك كلمةً كلمة", body: "تُضاء الكلمة الحالية حين تنطقها، وتخفت قليلًا الكلمات التي قرأتها، وتنتقل الصفحة معك." },
      mistake: { kicker: "الحفظ", title: "ينبّهك إلى الأخطاء، ثم يختبر حفظك", body: "إذا سقطت كلمة أو تغيّرت أو زيدت، يظهر تحتها خط هادئ. اضغطها لترى المتوقَّع. وفعّل وضع الإخفاء فتختفي الكلمات، ثم تظهر واحدةً واحدة كلما تلوتها. وإن توقفت، كشف لك التلميح الكلمة التالية." },
      pron: { kicker: "تلاوة v5", title: "النطق والتجويد، على المستوى الذي يناسبك", body: "اختر بين مبسّط ومتوازن ودقيق لتحديد دقة الاستماع. يعمل الوضع «متوازن» تلقائيًا ويراجع الكلمات ومخارج الحروف والحركات والمدود أثناء التلاوة، مع تنبيهات فورية واهتزاز قصير عند الأخطاء المؤكّدة. بدّل إلى «مبسّط» لأخطاء الحفظ فقط، أو «دقيق» لأحكام النطق والتجويد الستة، أو خصّص القواعد بنفسك." },
      dark: { kicker: "الاستماع في الخلفية", title: "واصل التلاوة والشاشة مقفلة", body: "فعّل «الاستماع في الخلفية» فيواصل تلاوة متابعتك حين تقفل الهاتف أو تنتقل إلى تطبيق آخر. وفي الليل يجعل المظهر الداكن الصفحة خضراء داكنة مريحة للعين." },
    } satisfies Record<string, Feature>,
    alts: {
      follow: "صفحة من المصحف في تلاوة، والكلمة التي تُتلى مضاءة بالذهبي والكلمات المقروءة باهتة",
      mistake: "نافذة تلاوة لمقطع متروك، تعرض الكلمة المتوقَّعة وزر «لم يكن هذا خطأ»",
      hide: "وضع الإخفاء: الصفحة فارغة إلا من الكلمات التي تُليت",
      dark: "صفحة من المصحف في المظهر الداكن لتلاوة، خط فاتح على أخضر داكن",
    },
    levelsTitle: "مستويات التدقيق",
    levels: [
      ["مبسّط", "أخطاء الحفظ فقط، مع ثانيتين لتصحيح قراءتك."],
      ["متوازن", "الوضع الافتراضي. يراجع الكلمات والحروف والحركات والمدود أثناء التلاوة."],
      ["دقيق", "يدقّق في الكلمات وأحكام النطق والتجويد الستة."],
    ],
    checksTitle: "خصّص ما يُتحقَّق منه",
    checks: [
      ["مخارج الحروف", "", "التمييز بين الحروف المتقاربة، كالقاف والكاف، والصاد والسين."],
      ["الحركات والشدة", "", "الفتحة والكسرة والضمة، وإعطاء الحرف المشدّد حقّه."],
      ["المدود", "", "إعطاء كل مدّ مقداره في رواية حفص."],
      ["التفخيم", "", "نطق حروف الاستعلاء (خُصَّ ضَغْطٍ قِظْ) بملء الفم."],
      ["الغنة", "", "صوت الغنة في النون والميم حيث يجب."],
      ["القلقلة", "", "نبرة الارتداد في حروف (قُطْبُ جَدٍّ) عند سكونها."],
    ],
    onPage: "على الصفحة", legendMistake: "خطأ في الحفظ", legendNote: "ملاحظة في النطق",
    practice: "ملاحظات النطق عونٌ على التدريب، لا تقييمٌ لتلاوتك. راجعها مع معلّم متقن.",
    more: ["مصحف المدينة في ٦٠٤ صفحات بسطورها المطبوعة، أو بالتمرير المتصل", "انتقل إلى أي سورة أو جزء أو صفحة", "العلامات وآخر قراءة وتقدّم الختمة", "خريطة لحفظك على الصفحات الـ٦٠٤ كلها، ملوّنة بنتيجة آخر اختبار", "العربية والإنجليزية، بمظهر فاتح وداكن"],
    privacyKicker: "الخصوصية",
    privacyTitle: "صوتك يبقى على هاتفك.",
    privacy: [
      ["لا يستمع إلا حين تطلب", "يسمعك تلاوة فقط ما دام زر الميكروفون مفعّلًا."],
      ["يتعرّف على تلاوتك على الهاتف", "تُعالَج تلاوتك على الهاتف نفسه، دون حاجة إلى اتصال."],
      ["لا يُرسَل شيء إلا باختيارك", "لا يصل تسجيل قصير إلى فريق تلاوة إلا حين ترسل بلاغًا، ويمكنك حذفه لاحقًا."],
      ["لا شيء يتتبّعك", "لا حساب، ولا تحليلات، ولا إعلانات، ولا شيفرة خارجية تجمع البيانات."],
    ],
    privacyLink: `<a href="/privacy" hreflang="en">اقرأ سياسة الخصوصية (بالإنجليزية)</a>`,
    faqTitle: "أسئلة",
    faq: [
      ["متجر Play يقول إن التطبيق غير موجود (Item not found). ماذا أفعل؟", `لا يُظهر Google تلاوة إلا للمختبِرين. افتح <a href="${LINKS.group}" target="_blank" rel="noopener">مجموعة المختبِرين</a> واضغط «الانضمام إلى المجموعة»، ثم افتح <a href="${LINKS.optIn}" target="_blank" rel="noopener">صفحة الدعوة</a> واضغط «أصبح مختبِرًا». افعل الأمرين بحساب Google المسجَّل في متجر Play على هاتفك، وإن كان على الهاتف أكثر من حساب فبدّل إليه في متجر Play. ثم أعد الخطوة ٣، وقد يستغرق ظهوره بضع دقائق.`],
      ["لماذا يحتاج الأندرويد إلى مجموعة Google؟", "ما دام التطبيق في مرحلة الاختبار، لا يسمح Google Play بتثبيته إلا للمختبِرين المدعوّين. والانضمام إلى المجموعة هو الدعوة: ضغطة واحدة تضيف حسابك إلى مختبِري تلاوة. والمختبِرون الذين يُبقونه مثبّتًا ١٤ يومًا يساعدون على إطلاقه للجميع على Google Play."],
      ["هل أثبّت التطبيق من App Store أم TestFlight على الآيفون؟", `الأفضل لمعظم المستخدمين التثبيت مباشرةً من <a href="${LINKS.appStore}">App Store</a>. وإن أردت تجربة التحديثات الجديدة مبكرًا قبل إتمام مراجعة المتجر، يمكنك الانضمام إلى <a href="${LINKS.testflight}" target="_blank" rel="noopener">نسخة TestFlight التجريبية</a> دون الحاجة إلى رمز دعوة.`],
      ["هل يغادر صوتي هاتفي؟", "لا. لا يستمع تلاوة إلا والميكروفون مفعّل، ويجري التعرّف على هاتفك. ولا يُرسَل تسجيل قصير إلا إذا اخترت إرسال بلاغ عن خطأ وقع فيه التطبيق، ويمكنك حذفه لاحقًا من الإعدادات ← البلاغات المرسلة. لا حساب ولا تحليلات ولا إعلانات."],
      ["كيف تعمل مستويات التدقيق: مبسّط ومتوازن ودقيق؟", "يبدأ تلاوة على الوضع «متوازن» لمراجعة الكلمات ومخارج الحروف والحركات والمدود أثناء القراءة. يمكنك التبديل في أي وقت من الإعدادات أو من لوحة «العرض» أثناء التلاوة بين «مبسّط» (أخطاء الحفظ فقط مع ثانيتين للتصحيح)، و«متوازن»، و«دقيق» (أحكام النطق والتجويد الستة بدقة أعلى)، أو تخصيص القواعد واحدةً واحدة."],
      ["هل تلاوة مجاني فعلًا؟", "نعم. بلا إعلانات ولا حساب ولا اشتراك. ومحرّك التعرّف الذي يعمل بداخله مفتوح المصدر."],
      ["متى يُتاح تلاوة للجميع على Google Play؟", "تلاوة متاح بالفعل على App Store للآيفون والآيباد. وعلى الأندرويد يوشك على إتمام فترة الاختبار المغلق في Google Play، والمختبِرون الذين يُبقونه مثبّتًا ١٤ يومًا يساعدون على إتاحته للجميع. انضم إلى التجربة اليوم، وتصلك التحديثات تباعًا."],
    ] as [string, string][],
    ctaTitle: "رتّل الليلة مع تلاوة.",
    ctaBody: "مجاني للآيفون والآيباد والأندرويد. بلا حساب ولا إعلانات.",
    ctaIos: "حمّله للآيفون", ctaAndroid: "حمّله للأندرويد",
  },
};

type Copy = (typeof T)[Lang];

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const text = (html: string) => html.replace(/<[^>]+>/g, "");
const ARROW = `<svg class="arrow" viewBox="0 0 20 20" width="18" height="18" aria-hidden="true"><path d="M4 10h11m-4.5-5 5 5-5 5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const CHECK = `<svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true"><path d="m4.5 10.5 3.5 3.5 7.5-8" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

const phone = (src: string, alt: string, cls: string, eager = false) =>
  `<div class="phone ${cls}"><span class="screen"><img src="${src}" alt="${esc(alt)}" width="640" height="1391" decoding="async"${eager ? ` fetchpriority="high"` : ` loading="lazy"`} /></span></div>`;

const step = (t: Copy, s: Step, i: number, tracked: boolean) =>
  `<li class="step" data-state="${(tracked ? i === 0 : s.primary) ? "current" : "todo"}"${tracked ? ` data-step="${i + 1}"` : ""}>
<span class="n" aria-hidden="true"><span>${t.digits[i]}</span>${CHECK}</span>
<div class="step-body"><h4>${s.title}<span class="sr" data-done hidden> (${t.done})</span></h4><p>${s.body}</p>
<a class="go" href="${s.href}"${s.newTab ? ` target="_blank" rel="noopener"` : ""}>${s.cta}${ARROW}</a></div>
</li>`;

const flow = (t: Copy, f: Flow, os: "iphone" | "android") => {
  const tracked = os === "android";
  return `<div class="flow flow-${os}">
<h3 class="flow-name">${f.name}</h3>
<p class="flow-intro">${f.intro}</p>
<div class="qr"><img src="${f.qr}" alt="${esc(f.qrAlt)}" width="132" height="132" loading="lazy" /><p>${f.qrText}</p></div>
<ol class="steps"${tracked ? ` data-track="tilawa-app-android-steps"` : ""}>${f.steps.map((s, i) => step(t, s, i, tracked)).join("")}</ol>
${tracked ? `<p class="all-done" role="status">${CHECK}<span>${t.allDone}</span></p>
<p class="callout"><svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true"><circle cx="10" cy="10" r="8.2" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M10 9v5M10 6.2v.1" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/></svg><span>${t.account}</span></p>
<p class="keep">${t.keep}</p>
<button class="restart" type="button" hidden>${t.restart}</button>` : ""}
</div>`;
};

// Picks the reader's phone, and remembers the Android steps they've opened, so step 2 is ready when they come back from
// Google's page. Runs straight after the install card so it never shows the wrong flow first.
const SCRIPT = `<script>
(function () {
  var get = document.getElementById("get"), html = document.documentElement;
  html.classList.add("js");
  var ua = navigator.userAgent;
  var ios = /iPhone|iPad|iPod/.test(ua) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  var android = /Android/.test(ua);
  if (ios || android) html.setAttribute("data-device", "phone");
  function pick(os) {
    get.setAttribute("data-os", os);
    get.querySelectorAll(".seg [data-pick]").forEach(function (b) { b.setAttribute("aria-pressed", String(b.getAttribute("data-pick") === os)); });
  }
  var hash = location.hash.slice(1);
  pick(hash === "iphone" || hash === "android" ? hash : android ? "android" : "iphone");
  document.addEventListener("click", function (e) {
    var b = e.target.closest("[data-pick]");
    if (b) pick(b.getAttribute("data-pick"));
  });

  var list = get.querySelector("[data-track]"), key = list.getAttribute("data-track");
  var steps = [].slice.call(list.querySelectorAll("[data-step]")), restart = get.querySelector(".restart");
  function load() { try { return JSON.parse(localStorage.getItem(key)) || []; } catch (_) { return []; } }
  function save(done) { try { localStorage.setItem(key, JSON.stringify(done)); } catch (_) {} }
  function render() {
    var done = load(), current = null;
    steps.forEach(function (li) {
      var n = +li.getAttribute("data-step"), isDone = done.indexOf(n) >= 0;
      if (!isDone && !current) current = li;
      li.setAttribute("data-state", isDone ? "done" : li === current ? "current" : "todo");
      li.querySelector("[data-done]").hidden = !isDone;
      if (li === current) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
    });
    list.toggleAttribute("data-complete", !current);
    restart.hidden = !done.length;
    return current;
  }
  render();
  list.addEventListener("click", function (e) {
    var a = e.target.closest("a.go");
    if (!a) return;
    var n = +a.closest("[data-step]").getAttribute("data-step"), done = load();
    if (done.indexOf(n) < 0) save(done.concat(n));
    render();
  });
  restart.addEventListener("click", function () { save([]); render(); });
  function back() {
    if (document.visibilityState !== "visible") return;
    var current = render();
    if (!current || get.getAttribute("data-os") !== "android") return;
    current.classList.remove("nudge");
    void current.offsetWidth;
    current.classList.add("nudge");
  }
  document.addEventListener("visibilitychange", back);
  addEventListener("pageshow", function (e) { if (e.persisted) back(); });
})();
</script>`;

const hero = (t: Copy) => `<div class="ap">
<p class="ap-kicker"><img class="ap-icon" src="/app/icon.svg" alt="" width="44" height="44" /><span>${t.kicker}</span><span class="badge">${t.badge}</span></p>
<h1>${t.h1}</h1>
<p class="lede">${t.lede}</p>
<div class="ap-phones">${phone(SHOTS.dark, "", "p-back p-start")}${phone(SHOTS.hide, "", "p-back p-end")}${phone(SHOTS.follow, t.heroAlt, "p-front", true)}</div>
<section class="get" id="get" aria-labelledby="get-title" data-os="iphone">
<div class="get-head"><h2 id="get-title">${t.getTitle}</h2>
<div class="seg" role="group" aria-label="${t.pickLabel}"><button type="button" data-pick="iphone" aria-pressed="true">${t.ios.name}</button><button type="button" data-pick="android" aria-pressed="false">${t.android.name}</button></div></div>
${flow(t, t.ios, "iphone")}${flow(t, t.android, "android")}
</section>${SCRIPT}
<ul class="trust">${t.trust.map((s) => `<li>${CHECK}${s}</li>`).join("")}</ul>
</div>`;

const feature = (f: Feature, cls: string, media: string) =>
  `<article class="feat ${cls}"><div class="feat-media">${media}</div><div class="feat-copy"><p class="eyebrow">${f.kicker}</p><h3>${f.title}</h3><p>${f.body}</p></div></article>`;

const checks = (t: Copy) => `<div class="checks">
<p class="checks-title">${t.levelsTitle}</p>
<div class="levels">${t.levels.map(([name, about], i) => `<div class="lvl${i === 1 ? " is-def" : ""}"><p><b>${name}</b></p><p>${about}</p></div>`).join("")}</div>
<p class="checks-title checks-sub">${t.checksTitle}</p>
<ul>${t.checks.map(([name, term, about]) => `<li>${CHECK}<div><p><b>${name}</b>${term ? ` <span lang="ar">${term}</span>` : ""}</p><p>${about}</p></div></li>`).join("")}</ul>
<div class="legend"><p>${t.onPage}</p><span class="mark-mistake">${t.legendMistake}</span><span class="mark-note">${t.legendNote}</span></div>
<p class="practice">${t.practice}</p>
</div>`;

const body = (t: Copy) => `<section class="show" aria-labelledby="show-title">
<h2 id="show-title" class="sec-title">${t.showTitle}</h2>
${feature(t.features.follow, "f-follow", phone(SHOTS.follow, t.alts.follow, ""))}
${feature(t.features.mistake, "f-mistake", phone(SHOTS.mistake, t.alts.mistake, "") + phone(SHOTS.hide, t.alts.hide, ""))}
${feature(t.features.pron, "f-pron", checks(t))}
${feature(t.features.dark, "f-dark", phone(SHOTS.dark, t.alts.dark, ""))}
<ul class="more">${t.more.map((s) => `<li>${s}</li>`).join("")}</ul>
</section>
<section class="private" aria-labelledby="private-title"><div class="private-in">
<p class="eyebrow">${t.privacyKicker}</p><h2 id="private-title">${t.privacyTitle}</h2>
<ul>${t.privacy.map(([h, p]) => `<li><h3>${h}</h3><p>${p}</p></li>`).join("")}</ul>
<p class="private-link">${t.privacyLink}</p>
</div></section>
<section class="faq" aria-labelledby="faq-title">
<h2 id="faq-title" class="sec-title">${t.faqTitle}</h2>
${t.faq.map(([q, a]) => `<details><summary>${q}</summary><p>${a}</p></details>`).join("")}
</section>
<aside class="cta ap-cta"><h2>${t.ctaTitle}</h2><p>${t.ctaBody}</p><div class="cta-btns"><a class="btn" href="#get" data-pick="iphone">${t.ctaIos}${ARROW}</a><a class="btn" href="#get" data-pick="android">${t.ctaAndroid}${ARROW}</a></div></aside>`;

const jsonLd = (t: Copy, lang: Lang) => ({
  "@context": "https://schema.org",
  "@graph": [
    {
      "@type": "SoftwareApplication",
      name: lang === "ar" ? "تلاوة" : "Tilawa",
      alternateName: lang === "ar" ? "Tilawa" : "تلاوة",
      description: t.description,
      url: SITE + t.path,
      image: `${SITE}/app/icon-512.png`,
      applicationCategory: "ReferenceApplication",
      operatingSystem: "iOS, iPadOS, Android",
      softwareVersion: "1.2.2",
      inLanguage: ["en", "ar"],
      isAccessibleForFree: true,
      offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
      downloadUrl: [LINKS.appStore, LINKS.play],
      featureList: [...Object.values(t.features).map((f) => f.title), ...t.more],
      screenshot: Object.values(SHOTS).map((s) => SITE + s),
      publisher: { "@type": "Organization", name: "Tilawa", url: SITE, logo: `${SITE}/icon-512.png` },
    },
    { "@type": "FAQPage", inLanguage: lang, mainEntity: t.faq.map(([q, a]) => ({ "@type": "Question", name: q, acceptedAnswer: { "@type": "Answer", text: text(a) } })) },
  ],
});

const head = (t: Copy, lang: Lang) => `
<meta name="robots" content="index, follow, max-image-preview:large" />
<link rel="alternate" hreflang="x-default" href="${SITE}/app" />
<meta property="og:image:type" content="image/png" /><meta property="og:image:width" content="1200" /><meta property="og:image:height" content="630" />
<meta property="og:image:alt" content="${esc(t.ogAlt)}" />
<meta property="og:locale" content="${t.locale}" /><meta property="og:locale:alternate" content="${t.altLocale}" />
<meta name="twitter:title" content="${esc(t.title)}" /><meta name="twitter:description" content="${esc(t.description)}" />
<meta name="twitter:image" content="${SITE + t.ogImage}" /><meta name="twitter:image:alt" content="${esc(t.ogAlt)}" />
<script type="application/ld+json">${JSON.stringify(jsonLd(t, lang)).replace(/</g, "\\u003c")}</script>`;

const CSS = `
html{scroll-behavior:smooth}
.sr,.js .flow-name{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap}
.hero-body{max-width:1200px}
.hero{overflow-x:clip}
.ap{display:grid;grid-template-columns:minmax(0,1fr) clamp(92px,27vw,150px);grid-template-areas:"kick shot" "h1 shot" "lede lede" "get get" "trust trust";column-gap:clamp(12px,4vw,24px)}
.ap-kicker{grid-area:kick;align-self:start;display:flex;flex-wrap:wrap;align-items:center;gap:10px 12px;font-size:15px;padding-top:8px}
.ap-kicker b{font-weight:700}
.ap-icon{width:44px;height:44px;border-radius:22.5%;box-shadow:0 8px 18px -8px rgb(0 0 0/.55),0 0 0 1px rgb(252 251 247/.25)}
.badge{display:inline-flex;align-items:center;height:26px;padding-inline:10px;border-radius:999px;background:#E7A93F;color:#2B1C04;font-size:13px;font-weight:650;letter-spacing:.01em}
.ap h1{grid-area:h1;align-self:end;max-width:9em}
.ap .lede{grid-area:lede;max-width:34em}
.ap-phones{grid-area:shot;align-self:center;position:relative;padding-block:8px}
.ap-phones::before{content:"";position:absolute;inset:30% -20% -10%;background:radial-gradient(closest-side,rgb(231 169 63/.45),transparent);filter:blur(24px);pointer-events:none}
.ap-phones .p-back{display:none}
.p-front{transform:rotate(4deg)}
.phone{position:relative;display:grid;border-radius:15.5%/7.3%;background:linear-gradient(150deg,#41444d,#15161b 38%,#0a0b0d);box-shadow:inset 0 0 0 1px rgb(255 255 255/.14),0 34px 70px -26px rgb(3 6 50/.75),0 14px 30px -16px rgb(0 0 0/.5)}
.screen{position:relative;display:block;margin:3.4%;border-radius:12.6%/5.8%;overflow:hidden;background:#FBF8F1}
.screen img{display:block;width:100%;height:auto}
.screen::after{content:"";position:absolute;top:1.3%;left:38.8%;width:22.4%;height:4.1%;border-radius:99px;background:#060607}
.get{grid-area:get;margin-top:clamp(24px,4vw,36px);background:var(--paper);color:var(--ink);border-radius:24px;padding:clamp(16px,3vw,28px);box-shadow:0 40px 90px -40px rgb(3 6 60/.85),0 0 0 1px rgb(252 251 247/.14);scroll-margin-top:16px}
.get-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px 16px}
.get h2{font-size:clamp(21px,2.2vw,25px);line-height:1.1}
.seg{display:none;padding:4px;border-radius:999px;background:var(--panel);flex:0 0 auto}
.js .seg{display:inline-flex}
.seg button{appearance:none;border:0;background:none;font:inherit;font-size:15px;font-weight:600;color:var(--ink-2);min-height:40px;padding-inline:16px;border-radius:999px;cursor:pointer;transition:background .2s,color .2s,box-shadow .2s}
.seg button:hover{color:var(--ink)}
.seg button[aria-pressed=true]{background:var(--paper);color:var(--ink);box-shadow:0 1px 3px rgb(0 0 0/.12),0 0 0 1px var(--rule)}
.flow{margin-top:18px}
.flow+.flow{border-top:1px solid var(--rule);padding-top:18px}
.js .flow{display:none;border:0;padding:0}
.js [data-os=iphone] .flow-iphone,.js [data-os=android] .flow-android{display:block;animation:rise .35s ease-out}
.flow-name{font-size:18px;margin-bottom:6px}
.flow-intro{color:var(--ink-2);font-size:15px;line-height:1.5}
.flow-intro a{color:var(--link);text-decoration:underline;text-underline-offset:3px;font-weight:550}
.qr{display:none;align-items:center;gap:18px;margin-top:16px;padding:14px;border-radius:18px;background:var(--panel);font-size:15px;line-height:1.45;color:var(--ink-2)}
.qr b{color:var(--ink);font-weight:650}
.qr img{flex:0 0 auto;width:116px;height:116px;padding:6px;border-radius:12px;background:#fff;box-shadow:0 0 0 1px var(--rule)}
@media (hover:hover) and (pointer:fine){.qr{display:flex}}
[data-device=phone] .qr{display:none}
.steps{list-style:none;display:grid;gap:10px;margin-top:16px}
.step{display:grid;grid-template-columns:34px minmax(0,1fr);gap:14px;padding:14px;border-radius:18px;box-shadow:inset 0 0 0 1.5px var(--rule);transition:box-shadow .25s,background .25s}
.step[data-state=current]{box-shadow:inset 0 0 0 2px var(--blue);background:color-mix(in srgb,var(--blue) 5%,var(--paper))}
.step.nudge{animation:nudge .9s ease-out}
.n{position:relative;width:34px;height:34px;border-radius:50%;display:grid;place-items:center;font-weight:700;font-size:15px;background:var(--panel);color:var(--ink);transition:background .25s,color .25s}
.n svg{display:none}
.step[data-state=current] .n{background:var(--blue);color:#fcfbf7}
.step[data-state=done] .n{background:#28643d;color:#fcfbf7}.step[data-state=done] .n span{display:none}.step[data-state=done] .n svg{display:block}
.step h4{font-size:17px;line-height:1.25;padding-top:5px}
.step p{font-size:15px;line-height:1.45;color:var(--ink-2);margin-top:3px}
.step b{color:var(--ink);font-weight:650}
.get bdi{white-space:nowrap}
.step[data-state=done] h4{color:var(--ink-2)}
.go{display:inline-flex;align-items:center;justify-content:center;gap:10px;min-height:48px;padding:10px 20px;margin-top:12px;border-radius:999px;font-size:16px;font-weight:650;color:var(--ink);box-shadow:inset 0 0 0 1.5px var(--rule);transition:background .2s,box-shadow .2s,transform .15s}
.go:hover{box-shadow:inset 0 0 0 1.5px var(--ink-2)}
.go:active{transform:scale(.98)}
.step[data-state=current] .go{background:var(--blue);color:#fcfbf7;box-shadow:0 10px 24px -12px rgb(27 41 224/.8)}
.step[data-state=current] .go:hover{background:var(--blue-lit)}
.arrow{flex:0 0 auto;transition:transform .2s}
.go:hover .arrow,.btn:hover .arrow{transform:translateX(3px)}
[dir=rtl] .arrow{scale:-1 1}[dir=rtl] .go:hover .arrow,[dir=rtl] .btn:hover .arrow{transform:translateX(-3px)}
.all-done{display:none;align-items:center;gap:10px;margin-top:12px;padding:12px 14px;border-radius:14px;background:color-mix(in srgb,#28643d 12%,var(--paper));color:var(--ink);font-weight:600;font-size:15px}
[data-complete]+.all-done{display:flex}
.all-done svg{flex:0 0 auto;color:#28643d}
.callout{display:flex;gap:12px;margin-top:12px;padding:14px 16px;border-radius:16px;background:color-mix(in srgb,#E7A93F 15%,var(--paper));box-shadow:inset 0 0 0 1px color-mix(in srgb,#E7A93F 45%,transparent);font-size:15px;line-height:1.5}
.callout svg{flex:0 0 auto;margin-top:1px;color:#A1680F}
@media (prefers-color-scheme:dark){.callout svg{color:#F0BC6A}.all-done svg{color:#7CCDB0}}
.keep{margin-top:12px;font-size:14px;line-height:1.5;color:var(--ink-2)}
.restart{appearance:none;border:0;background:none;font:inherit;font-size:14px;font-weight:600;color:var(--link);text-decoration:underline;text-underline-offset:3px;padding:10px 0 0;cursor:pointer}
.trust{grid-area:trust;list-style:none;display:flex;flex-wrap:wrap;gap:8px;margin-top:20px}
.trust li{display:inline-flex;align-items:center;gap:7px;min-height:34px;padding-inline:12px 14px;border-radius:999px;background:rgb(252 251 247/.09);box-shadow:inset 0 0 0 1px rgb(252 251 247/.2);font-size:14px;font-weight:500}
.trust svg{color:#F0BC6A}
@keyframes rise{from{opacity:0;transform:translateY(6px)}}
@keyframes nudge{30%{box-shadow:inset 0 0 0 2px var(--blue),0 0 0 6px color-mix(in srgb,var(--blue) 22%,transparent)}}
@keyframes float{50%{translate:0 -10px}}
@media (min-width:960px){
.ap{grid-template-columns:minmax(0,1.08fr) minmax(0,.92fr);grid-template-areas:"kick shot" "h1 shot" "lede shot" "get shot" "trust shot";column-gap:clamp(40px,5vw,88px);align-items:start}
.ap h1{max-width:none;padding-top:20px}
.ap-phones{align-self:start;position:sticky;top:24px;height:min(720px,calc(100vh - 48px));min-height:600px;padding:0;margin-top:8px}
.ap-phones::before{inset:36% 8% 4%}
.ap-phones .phone{position:absolute;top:50%}
.p-front{width:min(58%,330px);inset-inline-start:50%;transform:translate(-50%,-50%);z-index:2;animation:float 7s ease-in-out infinite}
[dir=rtl] .p-front{transform:translate(50%,-50%)}
.ap-phones .p-back{display:grid;width:min(46%,262px);opacity:.92}
.p-start{inset-inline-start:0;transform:translateY(-44%) rotate(-7deg)}
.p-end{inset-inline-end:0;transform:translateY(-44%) rotate(7deg)}
.step{grid-template-columns:34px minmax(0,1fr) auto;align-items:center}
.step-body{display:contents}
.step h4,.step p{grid-column:2}.step h4{padding-top:0}
.step .n{grid-row:1/span 2;align-self:start}
.step .go{grid-column:3;grid-row:1/span 2;margin:0;white-space:nowrap}
}
.show{max-width:1160px;margin:0 auto;display:grid;gap:clamp(64px,9vw,120px)}
.sec-title{font-size:clamp(32px,4.4vw,58px);line-height:1;text-align:center;max-width:15em;margin:0 auto}
.show .sec-title{margin-bottom:calc(clamp(64px,9vw,120px)*-.4)}
.feat{display:grid;gap:clamp(24px,4vw,40px);align-items:center}
.feat-media{--tint:#E7A93F;display:flex;justify-content:center;align-items:center;gap:clamp(12px,3vw,28px);padding:clamp(28px,5vw,56px) clamp(20px,4vw,48px);border-radius:clamp(20px,3vw,32px);background:radial-gradient(120% 90% at 50% 0,color-mix(in srgb,var(--tint) 26%,var(--paper)),color-mix(in srgb,var(--tint) 7%,var(--paper)));overflow:hidden}
.feat-media .phone{width:min(100%,272px);flex:0 1 auto}
.f-mistake .feat-media{--tint:#A63A50}.f-mistake .phone{width:min(48%,250px)}.f-mistake .phone:last-child{margin-top:clamp(28px,6vw,64px)}
.f-pron .feat-media{--tint:#3A5A9E}
.f-dark .feat-media{background:radial-gradient(120% 90% at 50% 0,#14493a,#06100D 70%)}
@media (min-width:900px){.feat{grid-template-columns:minmax(0,1.1fr) minmax(0,.9fr);gap:clamp(48px,6vw,96px)}.feat:nth-of-type(even) .feat-media{order:2}}
.eyebrow{font-size:13px;font-weight:650;letter-spacing:.08em;text-transform:uppercase;color:var(--blue)}
@media (prefers-color-scheme:dark){.eyebrow{color:var(--link)}}
html[lang=ar] .eyebrow{letter-spacing:0;font-size:15px}
.feat h3{font-size:clamp(28px,3.3vw,44px);line-height:1.04;margin-top:10px}
.feat-copy>p:last-child{font-size:clamp(17px,1.5vw,19px);line-height:1.6;color:var(--ink-2);margin-top:14px;max-width:31em}
.checks{width:min(100%,440px);background:var(--paper);border-radius:22px;padding:22px;box-shadow:0 30px 60px -34px rgb(20 30 80/.55),0 0 0 1px color-mix(in srgb,var(--tint) 22%,transparent)}
.checks-title{font-size:13px;font-weight:650;letter-spacing:.06em;text-transform:uppercase;color:var(--ink-2)}
.checks-sub{margin-top:16px}
.levels{display:grid;gap:8px;margin-top:10px}
.lvl{padding:10px 12px;border-radius:12px;background:var(--panel);font-size:14px;line-height:1.4;color:var(--ink-2)}
.lvl b{color:var(--ink);font-size:15px}
.lvl.is-def{box-shadow:inset 0 0 0 1.5px var(--blue);background:color-mix(in srgb,var(--blue) 7%,var(--paper))}
html[lang=ar] .checks-title{letter-spacing:0;font-size:14px}
.checks ul{list-style:none;margin-top:10px}
.checks li{display:flex;gap:12px;padding:10px 0;border-top:1px solid var(--rule)}
.checks li>svg{flex:0 0 auto;margin-top:4px;color:#fcfbf7;background:#3A5A9E;border-radius:50%;padding:2px;width:20px;height:20px}
.checks li p:first-child{font-size:16px;display:flex;justify-content:space-between;gap:12px}
.checks li p:first-child span{font:500 15px/1.4 "IBM Plex Sans Arabic",sans-serif;color:var(--ink-2)}
.checks li p+p{font-size:14px;line-height:1.45;color:var(--ink-2);margin-top:2px}
.checks li div{flex:1}
.legend{display:flex;flex-wrap:wrap;align-items:baseline;gap:8px 18px;margin-top:6px;padding-top:14px;border-top:1px solid var(--rule);font-size:15px}
.legend p{width:100%;font-size:13px;color:var(--ink-2)}
.mark-mistake{text-decoration:underline wavy #A63A50;text-decoration-thickness:1.6px;text-underline-offset:6px}
.mark-note{text-decoration:underline solid #3A5A9E;text-decoration-thickness:2.5px;text-underline-offset:6px;background:rgb(58 90 158/.1);border-radius:4px;padding-inline:3px}
@media (prefers-color-scheme:dark){.mark-mistake{text-decoration-color:#E08299}.mark-note{text-decoration-color:#9DB4EA;background:rgb(157 180 234/.13)}.checks li>svg{background:#9DB4EA;color:#06100D}}
.practice{margin-top:14px;font-size:13.5px;line-height:1.45;color:var(--ink-2)}
.more{list-style:none;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));column-gap:40px;border-top:1px solid var(--rule)}
.more li{padding:16px 0 16px 28px;border-bottom:1px solid var(--rule);font-size:16px;line-height:1.45;position:relative}
html[dir=rtl] .more li{padding:16px 28px 16px 0}
.more li::before{content:"";position:absolute;inset-inline-start:2px;top:24px;width:10px;height:10px;border-radius:50%;background:#E7A93F}
.private{margin:clamp(72px,10vw,136px) calc(var(--pad)*-1) 0;padding:clamp(56px,8vw,104px) var(--pad);background:radial-gradient(110% 120% at 85% 0,#14493a,#0a1f18 55%,#06100D);color:#EDE6D6}
.private-in{max-width:1160px;margin:0 auto}
.private .eyebrow{color:#F0BC6A}
.private h2{font-size:clamp(34px,5vw,64px);line-height:1;margin-top:12px;max-width:12em}
.private ul{list-style:none;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));gap:28px 36px;margin-top:clamp(32px,5vw,56px)}
.private li{border-top:1px solid rgb(237 230 214/.2);padding-top:18px}
.private h3{font-size:19px;line-height:1.25;color:#fcfbf7}
.private li p{margin-top:8px;font-size:16px;line-height:1.55;color:rgb(237 230 214/.78)}
.private-link{margin-top:clamp(28px,4vw,44px)}
.private-link a{color:#F0BC6A;font-weight:600;text-decoration:underline;text-underline-offset:4px}
.faq{max-width:780px;margin:clamp(72px,10vw,136px) auto 0}
.faq .sec-title{margin-bottom:clamp(24px,4vw,40px)}
.faq details{border-bottom:1px solid var(--rule)}
.faq details:first-of-type{border-top:1px solid var(--rule)}
.faq summary{display:flex;justify-content:space-between;align-items:center;gap:20px;padding:20px 0;cursor:pointer;list-style:none;font-size:clamp(17px,1.6vw,19px);font-weight:620;line-height:1.35}
.faq summary::-webkit-details-marker{display:none}
.faq summary::after{content:"";flex:0 0 auto;width:12px;height:12px;border-right:2px solid var(--ink-2);border-bottom:2px solid var(--ink-2);rotate:45deg;translate:0 -3px;transition:rotate .2s}
.faq details[open] summary::after{rotate:225deg;translate:0 3px}
.faq summary:hover{color:var(--link)}
.faq details p{padding:0 0 22px;font-size:17px;line-height:1.65;color:var(--ink-2);max-width:40em}
.faq details a{color:var(--link);text-decoration:underline;text-underline-offset:3px;font-weight:550}
.ap-cta .cta-btns{display:flex;flex-wrap:wrap;gap:12px}
.ap-cta .btn{margin-top:8px}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}.p-front,.step.nudge,.js .flow{animation:none!important}}
`;

export function createAppLanding() {
  const app = new Hono();
  for (const lang of ["en", "ar"] as const) {
    const t = T[lang];
    app.get(t.path, (c) =>
      c.html(page({ title: t.title, description: t.description, path: t.path, alt: t.alt, lang, image: SITE + t.ogImage, hero: hero(t), body: body(t), css: CSS, cta: false, release: false, head: head(t, lang) })),
    );
    app.get(`${t.path}/`, (c) => c.redirect(t.path, 301));
  }
  return app;
}
