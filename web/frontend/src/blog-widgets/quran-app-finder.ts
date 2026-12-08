import { clear, el, type WidgetMount } from "./dom.js";

type Goal = "hifz" | "tajweed" | "script" | "habit" | "meanings";
type State = { goal: Goal | "all"; budget: "any" | "free" | "paid"; privacy: "any" | "offline" };
type Example = { name: string; href: string };
type OfflineStatus = "offline" | "varies" | "online";
type AppType = { name: string; bestAt: string; blindSpot: string; free: boolean; cost: string; offline: OfflineStatus; goals: Goal[]; examples: Example[] };

const apps = (slug: string, name: string): Example => ({ name, href: `/apps#${slug}` });

const TYPES: AppType[] = [
  {
    name: "On-device voice trackers",
    bestAt: "Following you word by word as you recite from memory, and flagging skipped, added and swapped words.",
    blindSpot: "No tajweed grading. Tilawa doesn't support fast hadr or children's voices yet.",
    free: true,
    cost: "Free options, such as Tilawa and Quran Pencil",
    offline: "offline",
    goals: ["hifz"],
    examples: [{ name: "Tilawa", href: "/" }, apps("sahab-hifz", "Sahab Hifz"), apps("rusukh", "Rusūkh"), apps("quran-pencil", "Quran Pencil"), apps("islameco", "Islam Eco")],
  },
  {
    name: "Cloud AI recitation apps",
    bestAt: "Voice-following with progress synced across your phone and tablet.",
    blindSpot: "Your audio goes to a server, so no signal means no checking. Mistake alerts are often behind a subscription.",
    free: true,
    cost: "Free basics, paid mistake alerts",
    offline: "online",
    goals: ["hifz"],
    examples: [],
  },
  {
    name: "Live one-on-one teachers",
    bestAt: "Correcting makharij, heavy and light letters, and madd counts by ear, and holding you to a schedule.",
    blindSpot: "Costs money every month and needs a booked time. Quality varies between teachers.",
    free: false,
    cost: "Paid per minute or monthly",
    offline: "online",
    goals: ["tajweed", "script", "hifz"],
    examples: [],
  },
  {
    name: "Beginner Arabic and tajweed drill apps",
    bestAt: "Teaching letter shapes, vowels and tajweed rules in short daily lessons.",
    blindSpot: "Knowing a rule is not saying it right. No ear checks your voice.",
    free: true,
    cost: "Free basics, paid full course",
    offline: "varies",
    goals: ["script", "tajweed"],
    examples: [apps("sabaq", "Sabaq (French)"), apps("quran-tajweed", "Quran Tajweed (offline, color-coded rules)")],
  },
  {
    name: "Hifz planners and daily habit apps",
    bestAt: "Turning a big goal into a daily amount, with new, recent and old revision on a schedule.",
    blindSpot: "A streak shows you showed up, not that you recited correctly.",
    free: true,
    cost: "Free basics, paid extras",
    offline: "offline",
    goals: ["habit", "hifz"],
    examples: [apps("rusukh", "Rusūkh"), apps("sahab-hifz", "Sahab Hifz"), apps("khatm", "Khatm (habit)"), apps("laqta", "Laqta (habit)")],
  },
  {
    name: "Ad-free audio Mushafs",
    bestAt: "Looping a master qari over a few verses, on one fixed page layout, with translation and tafsir.",
    blindSpot: "Nothing checks you. You hide the text and catch your own slips.",
    free: true,
    cost: "Free",
    offline: "offline",
    goals: ["tajweed", "hifz", "script", "meanings"],
    examples: [apps("al-quran-app", "Al Quran (50+ offline reciters)")],
  },
  {
    name: "Vocabulary and meaning companions",
    bestAt: "Teaching the root words that repeat across the Quran, so similar verses stop blurring together.",
    blindSpot: "Builds understanding, not recitation. Cap it at 5 to 10 minutes a day.",
    free: true,
    cost: "Free basics, paid lessons",
    offline: "varies",
    goals: ["meanings"],
    examples: [apps("nuqta", "Nuqta")],
  },
];

const cap = (s: string) => s[0].toUpperCase() + s.slice(1);

const teacher = (s: State) =>
  s.privacy === "offline" ? "an in-person teacher at a mosque or at home" : s.budget === "free" ? "a free mosque circle or a hifz partner" : "a live one-on-one teacher";

/** The two tools to pair for each goal. Budget and privacy only change which human you recite to. */
const STACK: Record<State["goal"], (s: State) => [string, string]> = {
  all: (s) => ["An on-device voice tracker for daily recall", `${teacher(s)} once a week for tajweed`],
  hifz: (s) => ["An on-device voice tracker every day, reciting with the page hidden", `${teacher(s)} once a week to check tajweed and catch what the app missed`],
  tajweed: (s) => [`${cap(teacher(s))}, once or twice a week`, "an ad-free audio Mushaf to shadow a slow qari on the pages they corrected"],
  script: (s) => ["A beginner drill app for 15 minutes a day", `an ad-free audio Mushaf to hear every letter, then ${teacher(s)} after 4 to 6 weeks`],
  habit: () => ["A hifz planner with one fixed daily slot", "an on-device voice tracker, so those minutes test your recall instead of rereading"],
  meanings: (s) =>
    s.privacy === "offline"
      ? ["An ad-free Mushaf with a translation and tafsir downloaded", "an on-device voice tracker to recite the passages you studied"]
      : ["A vocabulary companion for 5 to 10 minutes a day", "an ad-free audio Mushaf, so most of your time stays on reciting aloud"],
};

type Option<K extends keyof State> = { value: State[K]; label: string };
const GROUPS: { [K in keyof State]: { label: string; options: Option<K>[] } } = {
  goal: {
    label: "Primary goal",
    options: [
      { value: "all", label: "All" },
      { value: "hifz", label: "Catch hifz mistakes" },
      { value: "tajweed", label: "Fix tajweed" },
      { value: "script", label: "Learn Arabic script" },
      { value: "habit", label: "Build daily habit" },
      { value: "meanings", label: "Understand meanings" },
    ],
  },
  budget: { label: "Budget", options: [{ value: "any", label: "Any" }, { value: "free", label: "Free / $0" }, { value: "paid", label: "Paid ok" }] },
  privacy: { label: "Privacy and offline", options: [{ value: "any", label: "Any" }, { value: "offline", label: "Works offline & private" }] },
};

const matches = (t: AppType, s: State) => (s.goal === "all" || t.goals.includes(s.goal)) && (s.budget !== "free" || t.free) && (s.privacy !== "offline" || t.offline === "offline");

const offlineLabel = (o: OfflineStatus) => (o === "offline" ? el("span", { class: "tw-val" }, "Works offline") : o === "varies" ? "Offline varies by app" : "Needs internet");

const card = (t: AppType) =>
  el(
    "li",
    {},
    el(
      "div",
      { class: "tw-result" },
      el("strong", {}, t.name),
      el("p", {}, t.bestAt),
      el("p", { class: "tw-note" }, `Blind spot: ${t.blindSpot}`),
      el("p", { class: "tw-note" }, t.cost, " · ", offlineLabel(t.offline)),
      t.examples.length > 0 &&
        el("p", { class: "tw-note" }, "Examples: ", ...t.examples.flatMap((e, i) => [i ? ", " : "", el("a", { href: e.href }, e.name)])),
    ),
  );

export const mount: WidgetMount = (container) => {
  const state: State = { goal: "all", budget: "any", privacy: "any" };
  const count = el("p", { class: "tw-progress", "aria-live": "polite" });
  const list = el("ul", { class: "tw-checklist" });
  const stack = el("div", { class: "tw-callout" });

  const render = () => {
    const shown = TYPES.filter((t) => matches(t, state));
    count.textContent = `${shown.length} of ${TYPES.length} app types match`;
    list.replaceChildren(...shown.map(card));
    const [first, second] = STACK[state.goal](state);
    clear(stack);
    stack.append(el("strong", {}, "Recommended 2-tool stack"), el("p", {}, `${first}, plus ${second}.`));
  };

  const group = <K extends keyof State>(key: K) => {
    const { label, options } = GROUPS[key];
    const labelId = `tw-finder-${key}`;
    const pills = options.map((o) =>
      el("button", {
        type: "button",
        class: "tw-pill",
        "aria-pressed": String(o.value === state[key]),
        onclick: () => {
          state[key] = o.value;
          pills.forEach((p, i) => p.setAttribute("aria-pressed", String(options[i].value === o.value)));
          render();
        },
      }, o.label),
    );
    return el("div", { class: "tw-field" }, el("span", { class: "tw-label", id: labelId }, label), el("div", { class: "tw-pills", role: "group", "aria-labelledby": labelId }, ...pills));
  };

  render();
  container.append(
    el(
      "div",
      { class: "tw-body" },
      el("div", { class: "tw-controls" }, group("goal"), group("budget"), group("privacy")),
      count,
      list,
      stack,
    ),
  );
};
