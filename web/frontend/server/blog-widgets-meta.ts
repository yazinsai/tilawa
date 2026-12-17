import { WIDGET_IDS, type WidgetId } from "./blog-posts/types.js";

/** The server-rendered frame of each widget: its header, and the text shown when JavaScript is off. */
export type WidgetMeta = { id: WidgetId; kicker: string; title: string; subtitle: string; fallback: string };

export const WIDGET_META: Record<WidgetId, WidgetMeta> = {
  "hifz-pace-calculator": {
    id: "hifz-pace-calculator",
    kicker: "Interactive calculator",
    title: "How long will your hifz take?",
    subtitle: "Pick how much you memorize a day and how many days a week, and see when you'd finish the Quran.",
    fallback: "Turn on JavaScript to use the calculator. As a rough guide, the standard 604-page Mushaf takes about 20 months at one page a day, every day, and about 40 months at half a page.",
  },
  "hifz-readiness-check": {
    id: "hifz-readiness-check",
    kicker: "Self-check",
    title: "Are you ready to start hifz?",
    subtitle: "Answer four quick questions and tick off your day-one setup to see where to start.",
    fallback: "Turn on JavaScript to use the checklist. Before starting, make sure you can read the Mushaf fluently, have a fixed daily time, and have a teacher or partner to recite to.",
  },
  "arabic-letters-explorer": {
    id: "arabic-letters-explorer",
    kicker: "Interactive explorer",
    title: "Explore the Arabic letters",
    subtitle: "Tap a letter to see its shapes and how it sounds.",
    fallback: "Turn on JavaScript to explore the letters. The Arabic alphabet has 28 letters, and most change shape depending on where they sit in a word.",
  },
  "vowel-timing-trainer": {
    id: "vowel-timing-trainer",
    kicker: "Practice tool",
    title: "Feel the length of each vowel",
    subtitle: "Compare a short vowel with the long vowels and hold each one for the right count.",
    fallback: "Turn on JavaScript to use the trainer. A short vowel lasts one count, a natural long vowel (madd) lasts two, and some madd are held for four to six.",
  },
  "hifz-program-matcher": {
    id: "hifz-program-matcher",
    kicker: "Quick quiz",
    title: "Which hifz program fits you?",
    subtitle: "Answer three questions about who is memorizing, your class time and your biggest worry.",
    fallback: "Turn on JavaScript to take the quiz. The five retention-first models are traditional gatekeeper, modular working-adult, sanad and ijazah track, youth accountability and phonetic-first.",
  },
  "quran-app-finder": {
    id: "quran-app-finder",
    kicker: "App finder",
    title: "Find the right Quran app",
    subtitle: "Filter by goal, budget and privacy to see which app types fit and what to pair together.",
    fallback: "Turn on JavaScript to filter the apps. You can also browse apps built on Tilawa at tilawa.dev/apps.",
  },
  "hifz-stack-builder": {
    id: "hifz-stack-builder",
    kicker: "Plan builder",
    title: "Build your hifz toolkit",
    subtitle: "Pick your biggest bottleneck, current stage and Mushaf to get a small two-tool stack.",
    fallback: "Turn on JavaScript to build your toolkit. Most plans pair a fixed 15-line Mushaf with daily active recall, scheduled revision and a regular teacher check-in.",
  },
  "v5-results": {
    id: "v5-results",
    kicker: "Streaming INT8",
    title: "How well can v5 tell sounds apart?",
    subtitle: "Select a recording source to see recall by category.",
    fallback: "Enable JavaScript to compare phone and studio results.",
  },
  "v5-results-ar": {
    id: "v5-results-ar",
    kicker: "اختبار التلاوة المباشرة",
    title: "كيف يميّز تلاوة بين الأصوات؟",
    subtitle: "اختر مصدر التسجيل لعرض النتائج لكل فئة.",
    fallback: "فعّل جافاسكربت لمقارنة تسجيلات الهاتف والاستوديو.",
  },
  "tilawa-tracker-demo": {
    id: "tilawa-tracker-demo",
    kicker: "Live demo",
    title: "Watch word tracking work",
    subtitle: "Step through a recitation and see each word marked as read, missed, added or different.",
    fallback: "Turn on JavaScript to run the demo, or recite into the live demo at tilawa.dev.",
  },
  "tilawa-model-picker": {
    id: "tilawa-model-picker",
    kicker: "Developer tool",
    title: "Pick a Tilawa model",
    subtitle: "Choose your platform and limits to get the model and setup code to use.",
    fallback: "Turn on JavaScript to use the picker. The model list and setup code are in the @tilawa/core README on GitHub.",
  },
};

const IDS: ReadonlySet<string> = new Set(WIDGET_IDS);
export const isWidgetId = (id: string): id is WidgetId => IDS.has(id);
