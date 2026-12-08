import { clear, el, type WidgetMount } from "./dom.js";

/** A word chip. `ayah` and `n` place a word of Al-Fatihah; an extra word the reciter added has neither. */
type Chip = { ar: string; ayah?: number; n?: number };
type Mark = "done" | "active" | "suspected" | "missed" | "wrong" | "extra";
type Slip = "missed" | "wrong" | "extra";
/** Text with Arabic runs kept apart, so each renders in its own direction. */
type Line = (string | { ar: string })[];

/**
 * One thing the reciter does. `say` is the chip they just recited correctly. `suspect` marks chips the checker now
 * suspects; `confirm` settles the open suspicion. Events with neither `say` nor `suspect` (a pause) keep the place.
 */
type Event = { say?: number; suspect?: { chips: number[]; as: Slip }; confirm?: true; title?: string; detail?: Line };

type Frame = { marks: (Mark | null)[]; at: number | null; mistakes: number; title: string; detail: Line; warn: boolean };

const ROWS: [string, number, number][] = [
  ["بِسْمِ", 1, 1], ["اللَّهِ", 1, 2], ["الرَّحْمَٰنِ", 1, 3], ["الرَّحِيمِ", 1, 4],
  ["الْحَمْدُ", 2, 1], ["لِلَّهِ", 2, 2], ["رَبِّ", 2, 3], ["الْعَالَمِينَ", 2, 4],
  ["الرَّحْمَٰنِ", 3, 1], ["الرَّحِيمِ", 3, 2],
  ["مَالِكِ", 4, 1], ["يَوْمِ", 4, 2], ["الدِّينِ", 4, 3],
];
const FATIHAH: Chip[] = ROWS.map(([ar, ayah, n]) => ({ ar, ayah, n }));

const W = (i: number) => ({ ar: FATIHAH[i].ar });
const says = (from: number, to: number): Event[] => Array.from({ length: to - from + 1 }, (_, k) => ({ say: from + k }));
const WAIT = " The checker waits for the next word in case you go back and correct yourself.";

type Scenario = { label: string; chips: Chip[]; events: Event[] };

const EXTRA: Chip = { ar: "الْكَرِيمِ" };

const SCENARIOS: Scenario[] = [
  { label: "Clean recitation", chips: FATIHAH, events: says(0, 12) },
  {
    label: "Skip a word",
    chips: FATIHAH,
    events: [
      ...says(0, 8),
      { say: 10, suspect: { chips: [9], as: "missed" }, title: "Suspected: missed word", detail: ["You went from ", W(8), " straight to ", W(10), ", so ", W(9), " may be missing." + WAIT] },
      { say: 11, confirm: true, title: "Confirmed: missed word", detail: ["You've moved on to ", W(11), ", so ", W(9), " is marked as missed."] },
      { say: 12 },
    ],
  },
  {
    label: "Wrong word",
    chips: FATIHAH,
    events: [
      ...says(0, 6),
      { suspect: { chips: [7], as: "wrong" }, title: "Suspected: wrong word", detail: ["Expected ", W(7), " but heard ", { ar: "النَّاسِ" }, "." + WAIT] },
      { say: 8, confirm: true, title: "Confirmed: wrong word", detail: ["You carried on with ", W(8), ", so ", { ar: "النَّاسِ" }, " in place of ", W(7), " is a confirmed mistake."] },
      ...says(9, 12),
    ],
  },
  {
    label: "Extra word",
    chips: [...FATIHAH.slice(0, 10), EXTRA, ...FATIHAH.slice(10)],
    events: [
      ...says(0, 9),
      { suspect: { chips: [10], as: "extra" }, title: "Suspected: extra word", detail: ["Heard ", EXTRA, " after ", W(9), ", and it isn't in the text here." + WAIT] },
      { say: 11, confirm: true, title: "Confirmed: extra word", detail: [EXTRA, " was added between ", W(9), " and ", W(10), "."] },
      ...says(12, 13),
    ],
  },
  {
    label: "Brief pause (no false alarm!)",
    chips: FATIHAH,
    events: [
      ...says(0, 8),
      { title: "Silence", detail: ["You stopped after ", W(8), " to take a breath. The tracker holds its place, and nothing is suspected."] },
      { title: "Still quiet", detail: ["A pause gives the checker no sounds to compare with the text, so it has no evidence of a mistake and stays calm."] },
      { say: 9, title: `Heard ${FATIHAH[9].ar}`, detail: ["You picked up where you left off. No warning for the pause."] },
      ...says(10, 12),
    ],
  },
];

/** What the tracker reports at `chip`. Only Al-Fatihah follows the basmala with الحمد لله رب, so it locks on رب. */
function tracker(chip: Chip | undefined): { state: string; where: string; whereLabel: string } {
  if (!chip?.ayah || !chip.n) return { state: "Searching", where: "?", whereLabel: "not placed yet" };
  if (chip.ayah === 1) return { state: "Searching", where: "?", whereLabel: "the basmala opens almost every surah" };
  if (chip.ayah === 2 && chip.n < 3) return { state: "Ambiguous", where: "3", whereLabel: "top guesses kept alive" };
  return { state: "Locked", where: `1:${chip.ayah}`, whereLabel: `Al-Fatihah, word ${chip.n}` };
}

function sayDetail(chip: Chip): Line {
  if (!chip.ayah || !chip.n) return [];
  if (chip.ayah === 1 && chip.n === 1) return ["The tracker starts matching these sounds against the whole Quran."];
  if (chip.ayah === 1) return ["The basmala opens almost every surah, so the tracker can't place you yet."];
  if (chip.ayah === 2 && chip.n < 3) return ["Several surahs open with ", { ar: "الْحَمْدُ لِلَّهِ" }, ", so the tracker keeps its top three guesses alive until a word settles it."];
  if (chip.ayah === 2 && chip.n === 3) return ["Locked. Only Al-Fatihah follows the basmala with ", { ar: "الْحَمْدُ لِلَّهِ رَبِّ" }, ", so the tracker knows where you are."];
  return ["Locked on Al-Fatihah, following word by word."];
}

function frames(s: Scenario): Frame[] {
  const marks: (Mark | null)[] = s.chips.map(() => null);
  let at: number | null = null;
  let mistakes = 0;
  let open: { chips: number[]; as: Slip } | null = null;
  const out: Frame[] = [{ marks: [...marks], at, mistakes, title: "Ready", detail: ["Press Step next word to start reciting. Nothing has been heard yet."], warn: false }];
  s.events.forEach((e, k) => {
    const moves = e.say !== undefined || e.suspect !== undefined;
    if (moves) marks.forEach((m, i) => m === "active" && (marks[i] = "done"));
    if (e.confirm && open) {
      for (const i of open.chips) marks[i] = open.as;
      mistakes++;
      open = null;
    }
    if (e.suspect) {
      for (const i of e.suspect.chips) marks[i] = "suspected";
      open = e.suspect;
      if (s.chips[e.suspect.chips[0]].ayah) at = e.suspect.chips[0];
    }
    if (e.say !== undefined) marks[(at = e.say)] = "active";
    let title = e.title ?? `Heard ${s.chips[e.say ?? 0].ar}`;
    let detail = e.detail ?? sayDetail(s.chips[e.say ?? 0]);
    if (k === s.events.length - 1 && !e.title) {
      title = "End of ayah 4";
      detail = [mistakes ? `${mistakes} confirmed mistake in this take, and nothing else flagged.` : "A clean take: no warnings."];
    }
    out.push({ marks: [...marks], at, mistakes, title, detail, warn: !!e.suspect || !!e.confirm || mistakes > 0 });
  });
  return out;
}

const STATUS: Record<Mark, string> = {
  done: "recited",
  active: "just heard",
  suspected: "suspected mistake",
  missed: "confirmed missed word",
  wrong: "confirmed wrong word",
  extra: "confirmed extra word",
};

const line = (parts: Line) => parts.map((p) => (typeof p === "string" ? p : el("bdi", { lang: "ar" }, p.ar)));

export const mount: WidgetMount = (container) => {
  let scenario = SCENARIOS[0];
  let reel = frames(scenario);
  let step = 0;
  let timer: number | undefined;

  const words = el("div", { class: "tw-words", dir: "rtl", lang: "ar", role: "group", "aria-label": "Al-Fatihah, ayahs 1 to 4" });
  const stat = (label: string) => {
    const num = el("span", { class: "tw-stat-num" });
    const sub = el("span", { class: "tw-stat-label" }, label);
    return { box: el("div", { class: "tw-stat" }, el("span", { class: "tw-stat-label" }, label), num, sub), num, sub };
  };
  const state = stat("Tracker");
  const where = stat("Position");
  const count = stat("Confirmed mistakes");
  const resultTitle = el("strong");
  const resultText = el("div");
  const result = el("div", { class: "tw-result", "aria-live": "polite" }, resultTitle, resultText);
  const progress = el("div", { class: "tw-progress" });
  const next = el("button", { class: "tw-btn", type: "button", onclick: () => go(step + 1) }, "Step next word");
  const play = el("button", { class: "tw-btn-secondary", type: "button", "aria-pressed": false, onclick: () => (timer ? stop() : start()) }, "Auto-play");
  const reset = el("button", { class: "tw-btn-secondary", type: "button", onclick: () => (stop(), go(0)) }, "Reset");

  const pills = SCENARIOS.map((s) =>
    el("button", { class: "tw-pill", type: "button", "aria-pressed": s === scenario, onclick: () => pick(s) }, s.label),
  );

  function chips() {
    clear(words);
    scenario.chips.forEach((c, i) => {
      // A word jumps to the first step where something happens to it.
      words.append(el("button", { class: "tw-word-btn", type: "button", onclick: () => (stop(), go(reel.findIndex((f) => f.marks[i] !== null))) }, c.ar));
    });
  }

  function render() {
    const f = reel[step];
    [...words.children].forEach((b, i) => {
      const m = f.marks[i];
      const chip = scenario.chips[i];
      b.className = "tw-word-btn" + (m ? ` is-${m}` : "");
      (b as HTMLElement).hidden = !chip.ayah && !m; // an added word shows only once it's heard
      b.setAttribute("aria-label", `${chip.ar}, ${m ? STATUS[m] : "not yet recited"}`);
      if (m === "active") b.setAttribute("aria-current", "step");
      else b.removeAttribute("aria-current");
    });
    const t = tracker(f.at === null ? undefined : scenario.chips[f.at]);
    state.num.textContent = t.state;
    state.sub.textContent = t.state === "Locked" ? "sure of your place" : "still listening";
    where.num.textContent = t.where;
    where.sub.textContent = t.whereLabel;
    count.num.textContent = String(f.mistakes);
    count.sub.textContent = f.marks.includes("suspected") ? "one suspected, not yet confirmed" : "flagged so far";
    resultTitle.textContent = f.title;
    resultText.replaceChildren(...line(f.detail));
    result.classList.toggle("is-warn", f.warn);
    progress.textContent = `Step ${step} of ${reel.length - 1}`;
    next.disabled = step === reel.length - 1;
  }

  function go(i: number) {
    step = Math.max(0, Math.min(i, reel.length - 1));
    if (step === reel.length - 1) stop();
    render();
  }

  function start() {
    if (step === reel.length - 1) go(0);
    play.textContent = "Pause";
    play.setAttribute("aria-pressed", "true");
    timer = window.setInterval(() => go(step + 1), 1100);
  }

  function stop() {
    window.clearInterval(timer);
    timer = undefined;
    play.textContent = "Auto-play";
    play.setAttribute("aria-pressed", "false");
  }

  function pick(s: Scenario) {
    stop();
    scenario = s;
    reel = frames(s);
    pills.forEach((p, i) => p.setAttribute("aria-pressed", String(SCENARIOS[i] === s)));
    chips();
    go(0);
  }

  container.append(
    el(
      "div",
      { class: "tw-body" },
      el("div", { class: "tw-field" }, el("span", { class: "tw-label" }, "Pick a scenario"), el("div", { class: "tw-pills", role: "group", "aria-label": "Scenario" }, ...pills)),
      words,
      el("div", { class: "tw-grid-3" }, state.box, where.box, count.box),
      result,
      el("div", { class: "tw-pills" }, next, play, reset),
      progress,
      el("div", { class: "tw-note" }, "A scripted walk-through of what the tracker and checker report. Nothing is recorded. Tap any word to jump to it."),
    ),
  );
  chips();
  render();
};
