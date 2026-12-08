import { el, formatNumber, type WidgetMount } from "./dom.js";

type ModelId = "seminary" | "modular" | "sanad" | "checkpoint" | "phonetic";
type Time = "short" | "daily" | "weekend";
/** Share of the week for new lines (sabaq), recent review (sabaqi) and old review (manzil). Sums to 100. */
type Split = readonly [number, number, number];
type Model = { name: string; why: string; cadence: string; split: Split; fits: readonly Time[] };

const ALL: readonly Time[] = ["short", "daily", "weekend"];

const MODELS: Record<ModelId, Model> = {
  seminary: {
    name: "Traditional gatekeeper seminary",
    why: "You have the hours for a class that hears new lines, last week's pages and older juz in every sitting. A supervisor, not your daily teacher, runs each end-of-juz test.",
    cadence: "4-5 live classes of 45-60 minutes, plus about 30 minutes of solo revision a day.",
    split: [25, 30, 45],
    fits: ["daily"],
  },
  modular: {
    name: "Modular working-adult program",
    why: "It caps new lines at 3-7 a class, so revision still fits a working week. A shared log shows when you last recited every page.",
    cadence: "3-5 live classes of 30-45 minutes, plus 20-30 minutes of solo revision on the other days.",
    split: [30, 30, 40],
    fits: ALL,
  },
  sanad: {
    name: "Sanad and ijazah track",
    why: "Senior teachers test you in long sittings and stop every repeated slip. It suits memorizers who hold five or more juz and want examined, clean recall.",
    cadence: "4-6 sittings a week with a senior teacher, some of them 3-5 juz in one go.",
    split: [10, 25, 65],
    fits: ["daily", "weekend"],
  },
  checkpoint: {
    name: "Youth and accountability checkpoint",
    why: "A different teacher tests you every few weeks, so the gaps your daily teacher has learned to prompt over still show up.",
    cadence: "3-5 classes a week, plus a test with a second teacher every 2-4 weeks.",
    split: [30, 30, 40],
    fits: ALL,
  },
  phonetic: {
    name: "Phonetic-first hifz",
    why: "Reading comes first. Once you can read an unseen page without stumbling, your memory has room to hold the order of the verses.",
    cadence: "3-4 classes a week. The first 4-12 weeks drill makharij and smooth reading, with only short surahs from Juz 30.",
    split: [40, 35, 25],
    fits: ALL,
  },
};

const WHO: readonly { label: string; model: ModelId }[] = [
  { label: "Working adult", model: "modular" },
  { label: "Student with 2+ hrs/day", model: "seminary" },
  { label: "Child or teen", model: "checkpoint" },
  { label: "Beginner still building fluency", model: "phonetic" },
  { label: "Revising for Ijazah", model: "sanad" },
];

const TIMES: readonly { label: string; time: Time }[] = [
  { label: "2-3 short sessions", time: "short" },
  { label: "4-5 daily sessions", time: "daily" },
  { label: "Weekend + daily check-ins", time: "weekend" },
];

/** Each worry names the model that answers it, the trial red flag to watch for, and how it moves the weekly split. */
const WORRIES: readonly { label: string; model: ModelId; flag: string; shift: (s: Split) => Split }[] = [
  { label: "Forgetting old Juz", model: "seminary", flag: "The teacher starts with new lines and never asks to hear older pages.", shift: ([n, r, o]) => [n - 10, r, o + 10] },
  { label: "Falling behind on busy weeks", model: "modular", flag: "No make-up policy. A missed class is just lost, and that week's revision with it.", shift: ([n, r, o]) => [n - 10, r + 10, o] },
  { label: "Pronunciation & Tajweed accuracy", model: "sanad", flag: "The teacher lets small vowel or letter slips pass to keep the lesson moving.", shift: (s) => s },
  { label: "Staying accountable", model: "checkpoint", flag: "No written test dates. You move on to the next juz whenever you feel ready.", shift: (s) => s },
];

const AUDIT = [
  "Asked to hear my revision before new lines",
  "Teacher has a verifiable Ijazah",
  "Written per-Juz test policy",
  "Fixed daily revision quota",
  "Clear policy for missed weeks",
];

const BARS = ["New lines (Sabaq)", "Recent review (Sabaqi)", "Old review (Manzil)"];

/** Your own profile's model if your week fits it, else the model for your worry (never escalating into sanad), else the modular default. */
function recommend(who: ModelId, time: Time, worry: ModelId): { model: ModelId; outgrown: ModelId | null } {
  if (MODELS[who].fits.includes(time)) return { model: who, outgrown: null };
  return { model: worry !== "sanad" && MODELS[worry].fits.includes(time) ? worry : "modular", outgrown: who };
}

function verdict(checked: number): string {
  if (checked === 0) return "Tick what happened in your trial lesson.";
  if (checked === AUDIT.length) return `${checked} of ${AUDIT.length}. This trial passed. Get the plan in writing before you pay.`;
  if (checked >= 3) return `${checked} of ${AUDIT.length}. Ask about the missing items before you pay.`;
  return `${checked} of ${AUDIT.length}. Keep looking. This program is unlikely to protect your old juz.`;
}

export const mount: WidgetMount = (container) => {
  const picked = { who: 0, time: 0, worry: 0 };

  const pillRow = (label: string, options: readonly { label: string }[], key: keyof typeof picked) => {
    const buttons = options.map((o, i) =>
      el("button", { type: "button", class: "tw-pill", "aria-pressed": i === picked[key], onclick: () => choose(i) }, o.label),
    );
    const choose = (i: number) => {
      picked[key] = i;
      buttons.forEach((b, j) => b.setAttribute("aria-pressed", String(i === j)));
      render();
    };
    return el("div", { class: "tw-field" }, el("p", { class: "tw-label" }, label), el("div", { class: "tw-pills", role: "group", "aria-label": label }, ...buttons));
  };

  const name = el("strong");
  const why = el("p");
  const cadence = el("p");
  const outgrown = el("p", { class: "tw-note" });
  const flag = el("p");
  const result = el("div", { class: "tw-result", "aria-live": "polite" }, name, why, cadence, outgrown, flag);

  const fills = BARS.map(() => el("span", { class: "tw-bar-fill" }));
  const values = BARS.map(() => el("span"));
  const bars = el(
    "div",
    { class: "tw-bars" },
    ...BARS.map((label, i) => el("div", { class: "tw-bar-row" }, el("span", {}, label), el("span", { class: "tw-bar-track" }, fills[i]), values[i])),
  );

  const progress = el("p", { class: "tw-progress", "aria-live": "polite" }, verdict(0));
  const boxes = AUDIT.map(() => el("input", { type: "checkbox", onchange: () => (progress.textContent = verdict(boxes.filter((b) => b.checked).length)) }));
  const checklist = el("ul", { class: "tw-checklist" }, ...AUDIT.map((item, i) => el("li", {}, el("label", { class: "tw-check-item" }, boxes[i], el("span", {}, item)))));

  function render() {
    const worry = WORRIES[picked.worry];
    const rec = recommend(WHO[picked.who].model, TIMES[picked.time].time, worry.model);
    const model = MODELS[rec.model];
    name.textContent = `Best fit: ${model.name}`;
    why.textContent = model.why;
    cadence.textContent = `Weekly cadence: ${model.cadence}`;
    outgrown.textContent = rec.outgrown ? `A ${MODELS[rec.outgrown].name.toLowerCase()} needs more class time than you picked. Start here and move up when your week allows.` : "";
    outgrown.hidden = !rec.outgrown;
    flag.textContent = `Red flag in a trial: ${worry.flag}`;
    worry.shift(model.split).forEach((pct, i) => {
      fills[i].style.width = `${pct}%`;
      values[i].textContent = formatNumber(pct / 100, { style: "percent" });
    });
  }

  container.append(
    el(
      "div",
      { class: "tw-body" },
      el(
        "div",
        { class: "tw-controls" },
        pillRow("Who is memorizing?", WHO, "who"),
        pillRow("Weekly live class time", TIMES, "time"),
        pillRow("Biggest worry", WORRIES, "worry"),
      ),
      result,
      el("div", { class: "tw-field" }, el("p", { class: "tw-label" }, "Your weekly split"), bars),
      el("div", { class: "tw-field" }, el("p", { class: "tw-label" }, "Trial lesson audit"), checklist, progress),
    ),
  );
  render();
};
