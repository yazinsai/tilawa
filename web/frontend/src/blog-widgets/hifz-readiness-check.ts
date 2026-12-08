import { clear, el, type WidgetMount } from "./dom.js";

type Reading = "fluent" | "halting" | "learning";
type Time = "short" | "mid" | "long" | "full";
type Feedback = "teacher" | "partner" | "solo";
type Goal = "quran" | "juz-amma" | "unsure";
type Answers = { reading: Reading; time: Time; feedback: Feedback; goal: Goal };

/** Each daily window: new lines a day and how its minutes split across new, recent and old review. */
const WINDOWS: Record<Time, { pill: string; label: string; lines: number; split: readonly [number, number, number] }> = {
  short: { pill: "15 to 20 min", label: "20 minutes", lines: 3, split: [8, 8, 4] },
  mid: { pill: "30 to 45 min", label: "40 minutes", lines: 5, split: [15, 15, 10] },
  long: { pill: "60 to 90 min", label: "75 minutes", lines: 7, split: [25, 25, 25] },
  full: { pill: "2+ hours", label: "2 hours", lines: 15, split: [40, 35, 45] },
};
const SPLIT_LABELS = ["New lines", "Recent review", "Old review"] as const;

const QURAN_LINES = 9060; // 604 pages of 15 lines
const JUZ_AMMA_LINES = 345; // pages 582 to 604
const LESSON_DAYS_A_MONTH = 26; // six days a week

const PREP = [
  "Picked one 15-line Mushaf to use for good",
  "Protected a fixed time slot every day",
  "Chosen a slow, clear reciter to listen to",
  "Set up a log for the first 30 days of revision",
];

const link = (href: string, label: string) => el("a", { href }, label);

function verdict(a: Answers): { title: string; warn: boolean; advice: HTMLElement } {
  const w = WINDOWS[a.time];
  const lines = `${w.lines} lines a day`;
  const months = Math.max(1, Math.round(JUZ_AMMA_LINES / w.lines / LESSON_DAYS_A_MONTH));
  const juzAmma = `${months} month${months === 1 ? "" : "s"}`;
  if (a.reading === "learning")
    return {
      title: "Learn to read the script first",
      warn: true,
      advice: el("div", {}, "Memorizing while you still decode letters doubles the work. Spend the next few months reading with a teacher, starting with ", link("/blog/how-read-quran-5-simple-steps", "how to read the Quran in 5 steps"), ". You can learn short surahs by ear in the meantime."),
    };
  if (a.reading === "halting")
    return {
      title: "Start with a 6-week reading warmup",
      warn: true,
      advice: el("div", {}, "Read one new page aloud every day and time it. Once a page takes under 3 minutes without stumbling, start memorizing. ", link("/blog/how-recite-quran-fluently-5-simple-steps", "How to recite the Quran fluently"), " has the daily drills."),
    };
  if (a.goal === "unsure" || (a.goal === "quran" && a.time === "short")) {
    const why = a.goal === "unsure" ? "A 90-day trial tells you whether your routine holds before you commit to all 30 juz." : "20 minutes covers new lines today, but not the review a growing hifz needs. Grow your daily window while you work through it.";
    return { title: "Start with Juz Amma first", warn: false, advice: el("div", {}, `${why} At ${lines}, Juz Amma takes about ${juzAmma}.`) };
  }
  if (a.goal === "juz-amma") {
    return { title: "Ready to start Juz Amma", warn: false, advice: el("div", {}, `At ${lines}, you'll finish Juz Amma in about ${juzAmma}. Begin with An-Nas and work back toward An-Naba.`) };
  }
  const years = Math.round(QURAN_LINES / w.lines / LESSON_DAYS_A_MONTH / 12);
  return { title: "Ready for steady hifz", warn: false, advice: el("div", {}, `Start at ${lines}, which reaches the whole Quran in about ${years} years of lessons, plus breaks. Keep that pace even when it feels slow, because review grows with every page.`) };
}

function feedbackNote(f: Feedback): HTMLElement | null {
  if (f === "solo")
    return el("div", {}, "You're solo for now. Book one teacher check-in a week, even online, for tajweed. Between check-ins, recite to ", link("/", "Tilawa"), ". It follows you word by word and flags missed, extra and wrong words, and your audio stays on your device.");
  if (f === "partner") return el("div", {}, "A family listener catches skipped and wrong words. Ask a teacher to hear you once a month too, since a partner can miss tajweed slips.");
  return null;
}

export const mount: WidgetMount = (container) => {
  const answers: Partial<Answers> = {};

  const choice = <T extends string>(label: string, options: ReadonlyArray<readonly [T, string]>, pick: (value: T) => void) => {
    const pills = el("div", { class: "tw-pills", role: "group", "aria-label": label });
    for (const [value, name] of options)
      pills.append(
        el("button", {
          type: "button",
          class: "tw-pill",
          "aria-pressed": "false",
          onclick: (event) => {
            for (const b of pills.children) b.setAttribute("aria-pressed", String(b === event.currentTarget));
            pick(value);
            render();
          },
        }, name),
      );
    return el("div", { class: "tw-field" }, el("span", { class: "tw-label" }, label), pills);
  };

  const controls = el(
    "div",
    { class: "tw-controls" },
    choice<Reading>("How do you read a Mushaf page aloud?", [["fluent", "Under 3 min, smoothly"], ["halting", "Slow or halting"], ["learning", "Still learning the script"]], (v) => (answers.reading = v)),
    choice<Time>("How much time can you protect each day?", (Object.keys(WINDOWS) as Time[]).map((t) => [t, WINDOWS[t].pill] as const), (v) => (answers.time = v)),
    choice<Feedback>("Who will hear you recite?", [["teacher", "A teacher or class"], ["partner", "A partner or family"], ["solo", "Nobody yet"]], (v) => (answers.feedback = v)),
    choice<Goal>("What's your goal right now?", [["quran", "All 30 juz"], ["juz-amma", "Juz Amma or a few surahs"], ["unsure", "Not sure yet"]], (v) => (answers.goal = v)),
  );

  const status = el("div", {});
  const fills = SPLIT_LABELS.map(() => el("div", { class: "tw-bar-fill", style: "width:0%" }));
  const values = SPLIT_LABELS.map(() => el("span", {}));
  const barsTitle = el("span", { class: "tw-label" });
  const bars = el(
    "div",
    { class: "tw-field" },
    barsTitle,
    el("div", { class: "tw-bars" }, ...SPLIT_LABELS.map((label, i) => el("div", { class: "tw-bar-row" }, el("span", {}, label), el("div", { class: "tw-bar-track" }, fills[i]), values[i]))),
    el("div", { class: "tw-note" }, "Old review stays small until you hold a few juz. After that it takes the biggest share."),
  );
  const output = el("div", { class: "tw-controls", "aria-live": "polite" }, status);

  const progress = el("span", { class: "tw-progress", "aria-live": "polite" });
  const boxes = PREP.map(() => el("input", { type: "checkbox", onchange: () => renderPrep() }));
  const prep = el(
    "div",
    { class: "tw-field" },
    el("span", { class: "tw-label" }, "Day-one prep", progress),
    el("ul", { class: "tw-checklist" }, ...PREP.map((item, i) => el("li", {}, el("label", { class: "tw-check-item" }, boxes[i], el("span", {}, item))))),
  );

  function render() {
    const { reading, time, feedback, goal } = answers;
    clear(status);
    if (time) {
      const w = WINDOWS[time];
      const total = w.split[0] + w.split[1] + w.split[2];
      barsTitle.textContent = `How to split ${w.label} a day once you're memorizing`;
      w.split.forEach((min, i) => {
        fills[i].style.width = `${(min / total) * 100}%`;
        values[i].textContent = `${min} min`;
      });
      output.append(bars); // shown once a time window is picked
    }
    if (!reading || !time || !feedback || !goal) {
      const answered = [reading, time, feedback, goal].filter(Boolean).length;
      status.append(el("div", { class: "tw-note" }, `${answered} of 4 answered. Pick one in each row to see your result.`));
      return;
    }
    const v = verdict({ reading, time, feedback, goal });
    status.append(el("div", { class: v.warn ? "tw-result is-warn" : "tw-result" }, el("strong", {}, v.title), v.advice, feedbackNote(feedback)));
  }

  function renderPrep() {
    const done = boxes.filter((b) => b.checked).length;
    progress.textContent = done === PREP.length ? "All 4 done. You're set for day one." : `${done} of ${PREP.length} done`;
  }

  clear(container);
  container.append(el("div", { class: "tw-body" }, controls, output, prep));
  render();
  renderPrep();
};
