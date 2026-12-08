import { clear, el, formatNumber, type WidgetMount } from "./dom.js";

const LINES_PER_PAGE = 15;
const QURAN_PAGES = 604;
const JUZ_AMMA_PAGES = 23;
const DAYS_PER_MONTH = 365.25 / 12;
const LIFE_BUFFER = 1.15;
// The post's working assumptions for an adult: about 3 minutes to memorize a new line, 2.5 minutes to recite a page
// memorized this week, 2 minutes for an older page. Old pages come round every 20 days, at most one juz (20 pages) a day.
const NEW_MIN_PER_LINE = 3;
const RECENT_MIN_PER_PAGE = 2.5;
const OLD_MIN_PER_PAGE = 2;
const OLD_ROTATION_DAYS = 20;
const OLD_MAX_PAGES = 20;
const BUSY_MINUTES = 120;

type Goal = "quran" | "amma" | "custom";
type Plan = { lines: number; days: number; goal: Goal; juz: number; buffer: boolean };
type Day = { sabaq: number; sabaqi: number; manzil: number };

const PRESETS: readonly (readonly [Plan, string])[] = [
  [{ lines: 5, days: 6, goal: "quran", juz: 10, buffer: true }, "Working adult (5 lines)"],
  [{ lines: 7.5, days: 6, goal: "quran", juz: 10, buffer: true }, "Student (1/2 page)"],
  [{ lines: 15, days: 6, goal: "quran", juz: 10, buffer: true }, "Intensive (1 page)"],
  [{ lines: 5, days: 5, goal: "amma", juz: 10, buffer: true }, "Juz Amma only"],
];

const goalPages = (p: Plan): number => (p.goal === "quran" ? QURAN_PAGES : p.goal === "amma" ? JUZ_AMMA_PAGES : Math.round((p.juz * QURAN_PAGES) / 30));

const months = (p: Plan): number => ((goalPages(p) * LINES_PER_PAGE) / (p.lines * p.days)) * (7 / DAYS_PER_MONTH) * (p.buffer ? LIFE_BUFFER : 1);

/** Minutes of one memorization day once `held` pages are memorized. */
function day(p: Plan, held: number): Day {
  const recent = Math.min(held, (p.lines * p.days) / LINES_PER_PAGE);
  const old = Math.min(OLD_MAX_PAGES, (held - recent) / OLD_ROTATION_DAYS);
  return { sabaq: p.lines * NEW_MIN_PER_LINE, sabaqi: recent * RECENT_MIN_PER_PAGE, manzil: old * OLD_MIN_PER_PAGE };
}

const total = (d: Day): number => d.sabaq + d.sabaqi + d.manzil;
const min = (n: number): string => `${formatNumber(Math.round(n))} min`;
const num = (n: number): string => formatNumber(n, { maximumFractionDigits: 2 });
const pages = (n: number): string => `${num(n)} ${n === 1 ? "page" : "pages"}`;

function duration(m: number): string {
  if (m < 1) {
    const weeks = Math.max(1, Math.round((m * DAYS_PER_MONTH) / 7));
    return `${weeks} ${weeks === 1 ? "week" : "weeks"}`;
  }
  const whole = Math.round(m);
  const years = Math.floor(whole / 12);
  const rest = whole % 12;
  if (!years) return `${whole} ${whole === 1 ? "month" : "months"}`;
  return rest ? `${years} yr ${rest} mo` : `${years} ${years === 1 ? "year" : "years"}`;
}

function finishDate(m: number): string {
  const d = new Date();
  d.setDate(d.getDate() + Math.round(m * DAYS_PER_MONTH));
  return new Intl.DateTimeFormat("en", { month: "short", year: "numeric" }).format(d);
}

function profile(lines: number): string {
  if (lines <= 5) return "A gentle pace";
  if (lines <= 10) return "A steady pace";
  if (lines < 20) return "A strong pace";
  return "An intensive pace";
}

function pills<T>(name: string, options: readonly (readonly [T, string])[], pick: (value: T) => void) {
  const buttons = options.map(([value, label]) => [value, el("button", { type: "button", class: "tw-pill", onclick: () => pick(value) }, label)] as const);
  return {
    node: el("div", { class: "tw-field", role: "group", "aria-label": name }, el("span", { class: "tw-label" }, name), el("div", { class: "tw-pills" }, ...buttons.map(([, b]) => b))),
    sync: (current: T | undefined) => buttons.forEach(([value, b]) => b.setAttribute("aria-pressed", String(value === current))),
  };
}

function range(name: string, lo: number, hi: number, step: number, pick: (value: number) => void) {
  const val = el("span", { class: "tw-val" });
  const input = el("input", { class: "tw-range", type: "range", min: lo, max: hi, step, oninput: () => pick(Number(input.value)) });
  return { node: el("label", { class: "tw-field" }, el("span", { class: "tw-label" }, name, val), input), input, val };
}

export const mount: WidgetMount = (container) => {
  const plan: Plan = { ...PRESETS[0][0] };
  const set = (change: Partial<Plan>) => {
    Object.assign(plan, change);
    render();
  };

  const presets = pills("Start from", PRESETS.map(([, label], i) => [i, label] as const), (i) => set({ ...PRESETS[i][0] }));
  const lines = range("New lines a day", 3, 30, 0.5, (v) => set({ lines: v }));
  const days = range("Memorization days a week", 3, 7, 1, (v) => set({ days: v }));
  const daysNote = el("span", { class: "tw-note" });
  const goal = pills<Goal>("Goal", [["quran", "Full Quran (604 pages)"], ["amma", "Juz Amma (23 pages)"], ["custom", "Custom juz count"]], (v) => set({ goal: v }));
  const juz = range("Juz to memorize", 1, 30, 1, (v) => set({ juz: v }));
  const buffer = pills("Plan for", [[true, "Steady +15% life buffer"], [false, "Ideal zero-missed-days"]], (v) => set({ buffer: v }));
  const out = el("div", { class: "tw-controls" });

  function render() {
    const same = (p: Plan) => p.lines === plan.lines && p.days === plan.days && p.goal === plan.goal && p.buffer === plan.buffer && (p.goal !== "custom" || p.juz === plan.juz);
    presets.sync(PRESETS.findIndex(([p]) => same(p)));
    lines.input.value = String(plan.lines);
    lines.val.textContent = `${num(plan.lines)} lines · ${pages(plan.lines / LINES_PER_PAGE)}`;
    days.input.value = String(plan.days);
    days.val.textContent = `${plan.days} days`;
    daysNote.textContent = plan.days === 7 ? "No day set aside for catch-up." : plan.days === 6 ? "The seventh day is for revision and catch-up only." : `The other ${7 - plan.days} days are for revision and catch-up only.`;
    goal.sync(plan.goal);
    juz.node.style.display = plan.goal === "custom" ? "" : "none"; // .tw-field sets display, which beats [hidden]
    juz.input.value = String(plan.juz);
    juz.val.textContent = `${plan.juz} juz · ${pages(goalPages({ ...plan, goal: "custom" }))}`;
    buffer.sync(plan.buffer);

    const goalSize = goalPages(plan);
    const span = months(plan);
    const peak = day(plan, goalSize);
    const rows: [string, number][] = [];
    if (span > 2) rows.push(["Month 1", goalSize / span]);
    if (span > 12) rows.push(["Month 6", (goalSize * 6) / span]);
    rows.push(["Halfway", goalSize / 2], [span >= 12 ? "Final year" : "Final weeks", goalSize]);
    const scale = total(peak);

    let gentler = plan.lines;
    while (gentler > 3 && total(day({ ...plan, lines: gentler }, goalSize)) > BUSY_MINUTES) gentler -= 0.5;
    const busy = total(peak) > BUSY_MINUTES && span >= 6; // a short sprint can run long days

    clear(out);
    out.append(
      el(
        "div",
        { class: "tw-grid-3" },
        el("div", { class: "tw-stat" }, el("span", { class: "tw-stat-num" }, duration(span)), el("span", { class: "tw-stat-label" }, "Estimated time to finish")),
        el("div", { class: "tw-stat" }, el("span", { class: "tw-stat-num" }, finishDate(span)), el("span", { class: "tw-stat-label" }, "Finish if you start today")),
        el("div", { class: "tw-stat" }, el("span", { class: "tw-stat-num" }, min(total(peak))), el("span", { class: "tw-stat-label" }, "A day at the end, revision included")),
      ),
      el(
        "div",
        { class: "tw-bars" },
        el("span", { class: "tw-label" }, "How your daily time grows"),
        ...rows.map(([label, held]) => {
          const d = day(plan, held);
          const review = d.sabaqi + d.manzil;
          return el(
            "div",
            { class: "tw-bar-row" },
            el("span", {}, label),
            el("span", { class: "tw-bar-track", "aria-hidden": "true" }, el("span", { class: "tw-bar-fill", style: `width:${(d.sabaq / scale) * 100}%` }), el("span", { class: "tw-bar-fill", style: `width:${(review / scale) * 100}%;opacity:.4` })),
            el("span", {}, `${min(d.sabaq)} new + ${min(review)} review`),
          );
        }),
        el("span", { class: "tw-note" }, "Solid: new lines. Faded: revision of this week's lines and older juz. Minutes on a memorization day."),
      ),
      el(
        "div",
        { class: busy ? "tw-result is-warn" : "tw-result", "aria-live": "polite" },
        el("strong", {}, `${profile(plan.lines)}: ${num(plan.lines)} lines, ${plan.days} days a week.`),
        el("span", {}, `At the end, a memorization day takes about ${min(total(peak))}: ${min(peak.sabaq)} on new lines (sabaq), ${min(peak.sabaqi)} on this week's lines (sabaqi) and ${min(peak.manzil)} on older juz (manzil).`),
        busy && el("span", {}, `That is over two hours a day, which few people keep up for years. At ${num(gentler)} lines a day your last stretch stays under two hours, and you'd finish in ${duration(months({ ...plan, lines: gentler }))}.`),
      ),
    );
  }

  clear(container);
  container.append(
    el(
      "div",
      { class: "tw-body" },
      el("div", { class: "tw-controls" }, presets.node, lines.node, el("div", { class: "tw-field" }, days.node, daysNote), goal.node, juz.node, buffer.node),
      out,
      el("p", { class: "tw-note" }, "Assumes about 3 minutes to memorize a new line and 2 to 2.5 minutes to recite a memorized page, with older juz on a 20-day rotation of at most one juz a day. Your own speeds will differ, so treat this as a planning estimate."),
    ),
  );
  render();
};
