import { clamp, clear, el, type WidgetMount } from "./dom.js";

type Bottleneck = "prayer" | "similar" | "revision" | "pronunciation" | "streak";
type Stage = "amma" | "early" | "mid" | "late";
type Mushaf = "paper" | "phone";
type ToolId = "tracker" | "mushaf" | "teacher" | "planner" | "habit" | "meaning";

type Link = { label: string; href: string };
type Tool = { name: string; does: string; links: Link[] };

const TOOLS: Record<Exclude<ToolId, "mushaf">, Tool> = {
  tracker: {
    name: "An on-device voice tracker",
    does: "You recite from memory and it flags every wrong, missed or extra word, offline.",
    links: [{ label: "Tilawa", href: "/" }, { label: "Sahab Hifz", href: "/apps#sahab-hifz" }, { label: "Rusūkh", href: "/apps#rusukh" }],
  },
  teacher: { name: "A teacher or recitation partner", does: "Hears makharij, tajweed and where you stop, which no app checks yet.", links: [] },
  planner: {
    name: "A hifz planner",
    does: "Tells you which old pages are due today, so revision stops depending on mood.",
    links: [{ label: "Rusūkh", href: "/apps#rusukh" }, { label: "Sahab Hifz", href: "/apps#sahab-hifz" }],
  },
  habit: {
    name: "A daily habit app",
    does: "Gets you to recite something every day, even on a bad one.",
    links: [{ label: "Laqta", href: "/apps#laqta" }, { label: "Khatm", href: "/apps#khatm" }],
  },
  meaning: {
    name: "A meaning companion",
    does: "Gives each similar verse a meaning, so you know which way the passage turns.",
    links: [{ label: "Nuqta", href: "/apps#nuqta" }],
  },
};

const MUSHAF: Record<Mushaf, { label: string; tool: Tool; warmup: string }> = {
  paper: {
    label: "Paper 15-line Mushaf",
    tool: { name: "Your paper 15-line Mushaf", does: "Keeps every ayah in the same corner of the same page.", links: [] },
    warmup: "Read the page once from your paper Mushaf, noting where each ayah starts on the page.",
  },
  phone: {
    label: "Phone or tablet Mushaf",
    tool: { name: "A fixed-page Mushaf app", does: "Shows the printed 15-line page, so nothing moves when you resize.", links: [{ label: "Quran Pencil", href: "/apps#quran-pencil" }] },
    warmup: "Turn on Do Not Disturb, open the same fixed page you always use, and read it once.",
  },
};

const tool = (id: ToolId, m: Mushaf): Tool => (id === "mushaf" ? MUSHAF[m].tool : TOOLS[id]);

const BOTTLENECKS: Record<Bottleneck, { label: string; primary: ToolId; secondary: ToolId; recallBonus: number; steps: [string, string] }> = {
  prayer: {
    label: "Blanking out in prayer",
    primary: "tracker",
    secondary: "mushaf",
    recallBonus: 10,
    steps: ["Close the Mushaf and recite the page aloud into the voice tracker. At the first flagged word, restart that ayah.", "Recite the same page in your next sunnah prayer, and write down any ayah where you paused."],
  },
  similar: {
    label: "Mixing up similar verses",
    primary: "tracker",
    secondary: "meaning",
    recallBonus: 5,
    steps: ["Recite both similar passages back to back from memory, and let the tracker flag every swapped word.", "Read the meaning of the ayah just before each fork, and add the pair to your weak-verse list."],
  },
  revision: {
    label: "Dropping old revision",
    primary: "planner",
    secondary: "tracker",
    recallBonus: 5,
    steps: ["Recite today's due old portion from memory with the tracker on, before any new lines.", "Log every flagged ayah in the planner so it comes back in 3 days."],
  },
  pronunciation: {
    label: "Pronunciation drift",
    primary: "teacher",
    secondary: "mushaf",
    recallBonus: -10,
    steps: ["Play a trusted reciter on one ayah five times while you follow the page, then recite it back slowly.", "Mark any letter you are unsure of and recite that ayah to your teacher at the next check-in."],
  },
  streak: {
    label: "Breaking my daily streak",
    primary: "habit",
    secondary: "tracker",
    recallBonus: 0,
    steps: ["Recite five ayat from memory with the tracker on. On a bad day, that is the whole session.", "Mark the day done only after you recite, never just for opening the app."],
  },
};

/** Rules of thumb, not measurements: the more you hold, the more of each session goes to old revision. */
const STAGES: Record<Stage, { label: string; recall: number; newShare: number; teacher: string }> = {
  amma: { label: "Starting Juz Amma", recall: 50, newShare: 70, teacher: "Weekly" },
  early: { label: "1 to 5 Juz", recall: 60, newShare: 50, teacher: "Weekly" },
  mid: { label: "6 to 15 Juz", recall: 70, newShare: 30, teacher: "Weekly" },
  late: { label: "15+ Juz or full revision", recall: 80, newShare: 10, teacher: "Every 2 weeks" },
};

function pillRow<K extends string>(label: string, options: Record<K, { label: string }>, initial: K, onPick: (k: K) => void): HTMLElement {
  const keys = Object.keys(options) as K[];
  const buttons = keys.map((k) => el("button", { type: "button", class: "tw-pill", "aria-pressed": String(k === initial) }, options[k].label));
  buttons.forEach((b, i) =>
    b.addEventListener("click", () => {
      for (const o of buttons) o.setAttribute("aria-pressed", String(o === b));
      onPick(keys[i]);
    }),
  );
  return el("div", { class: "tw-field", role: "group", "aria-label": label }, el("span", { class: "tw-label" }, label), el("div", { class: "tw-pills" }, ...buttons));
}

function toolLine(role: string, t: Tool): HTMLElement {
  const links = t.links.flatMap((l, i) => [i ? ", " : " Try ", el("a", { href: l.href }, l.label)]);
  return el("p", {}, el("strong", {}, `${role}. `), `${t.name}. ${t.does}`, ...links, t.links.length ? "." : "");
}

const stat = (num: string, label: string) => el("div", { class: "tw-stat" }, el("span", { class: "tw-stat-num" }, num), el("span", { class: "tw-stat-label" }, label));

export const mount: WidgetMount = (container) => {
  const state: { b: Bottleneck; s: Stage; m: Mushaf } = { b: "prayer", s: "early", m: "paper" };
  const output = el("div", { class: "tw-controls", "aria-live": "polite" });

  const render = () => {
    const b = BOTTLENECKS[state.b];
    const s = STAGES[state.s];
    const recall = clamp(s.recall + b.recallBonus, 30, 90);
    const teacher = state.b === "pronunciation" ? "Twice a week" : s.teacher;
    clear(output);
    output.append(
      el(
        "div",
        { class: "tw-result" },
        el("strong", {}, "Your two-tool stack"),
        toolLine("Primary", tool(b.primary, state.m)),
        toolLine("Support", tool(b.secondary, state.m)),
      ),
      el(
        "div",
        { class: "tw-grid-3" },
        stat(`${recall}%`, "of each session reciting from memory"),
        stat(`${s.newShare} : ${100 - s.newShare}`, "new lines to old revision"),
        stat(teacher, "teacher or partner check-in"),
      ),
      el(
        "div",
        { class: "tw-field" },
        el("span", { class: "tw-label" }, "Your daily session"),
        el("ol", {}, ...[MUSHAF[state.m].warmup, ...b.steps].map((step) => el("li", {}, step))),
      ),
      el("p", { class: "tw-note" }, "Rules of thumb, not measurements. Adjust the split with your teacher."),
    );
  };

  container.append(
    el(
      "div",
      { class: "tw-body" },
      el(
        "div",
        { class: "tw-controls" },
        pillRow("Your biggest forgetting bottleneck", BOTTLENECKS, state.b, (k) => {
          state.b = k;
          render();
        }),
        pillRow("Current hifz stage", STAGES, state.s, (k) => {
          state.s = k;
          render();
        }),
        pillRow("Preferred Mushaf", MUSHAF, state.m, (k) => {
          state.m = k;
          render();
        }),
      ),
      output,
    ),
  );
  render();
};
