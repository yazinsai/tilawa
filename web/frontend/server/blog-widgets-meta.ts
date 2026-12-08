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
    subtitle: "Tick what's already true for you and see what to sort out before day one.",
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
    subtitle: "Answer a few questions about your time, age and goals to see which kind of program suits you.",
    fallback: "Turn on JavaScript to take the quiz. In short, the main choices are full-time, part-time, online and self-paced programs, and the right one depends mostly on how many hours a day you can give.",
  },
  "quran-app-finder": {
    id: "quran-app-finder",
    kicker: "App finder",
    title: "Find the right Quran app",
    subtitle: "Choose what you need and see which apps do it.",
    fallback: "Turn on JavaScript to filter the apps. You can also browse apps built on Tilawa at tilawa.dev/apps.",
  },
  "hifz-stack-builder": {
    id: "hifz-stack-builder",
    kicker: "Plan builder",
    title: "Build your hifz toolkit",
    subtitle: "Pick your goals and get a small set of tools and habits that work together.",
    fallback: "Turn on JavaScript to build your toolkit. Most plans pair a printed Mushaf with a fixed daily slot, a revision schedule and someone to recite to.",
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
