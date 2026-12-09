import { el, formatNumber, type WidgetMount } from "./dom.js";

type Tempo = { label: string; bpm: number };
type Vowel = { label: string; counts: number; word: string; sound: string; rule: string; mistake: string };

const TEMPOS: readonly Tempo[] = [
  { label: "Slow learning (60 bpm)", bpm: 60 },
  { label: "Steady murattal (75 bpm)", bpm: 75 },
  { label: "Flowing (90 bpm)", bpm: 90 },
];

const VOWELS: readonly Vowel[] = [
  {
    label: "Short vowel (1 count)",
    counts: 1,
    word: "كَتَبَ",
    sound: "ka-ta-ba",
    rule: "A fatha, kasra or damma lasts one count. Cut it off cleanly before the next letter.",
    mistake: "Stretch the first fatha and كَتَبَ (he wrote) turns into كَاتَبَ (kaataba), a different verb.",
  },
  {
    label: "Natural madd (2 counts)",
    counts: 2,
    word: "قَالَ",
    sound: "qaa-la",
    rule: "An alif after a fatha, a waw after a damma or a yaa after a kasra is held for two counts.",
    mistake: "Clip it to one count and the alif disappears, so قَالَ (he said) sounds like the non-word qala.",
  },
  {
    label: "Connected madd (4 counts)",
    counts: 4,
    word: "السَّمَاءِ",
    sound: "as-sa-maaaa-i",
    rule: "A madd letter followed by a hamza in the same word is held for four or five counts in Hafs. This trainer uses four.",
    mistake: "Cut it to two counts and you break a rule every reciter of Hafs keeps. This madd is always longer than a natural one.",
  },
  {
    label: "Necessary madd (6 counts)",
    counts: 6,
    word: "الضَّالِّينَ",
    sound: "ad-daaaaaal-leen",
    rule: "A madd letter followed by a shadda in the same word is held for a full six counts.",
    mistake: "Clip it and the doubled laam arrives early, so you rush the last word of al-Fatihah, the one you recite in every rak'ah.",
  },
];

const LOOP = [
  "Listen to the 3 verses three times, eyes on the Mushaf",
  "Recite along with the reciter, out loud",
  "Recite the 3 verses alone without stopping mid-word",
  "Fix the stumbles, then link verse 3 into verse 4",
];

function pills<T extends { label: string }>(name: string, options: readonly T[], pick: (option: T) => void): HTMLElement {
  const buttons = options.map((option, i) =>
    el("button", { type: "button", class: "tw-pill", "aria-pressed": i === 0, onclick: () => {
      for (const b of buttons) b.setAttribute("aria-pressed", String(b === buttons[i]));
      pick(option);
    } }, option.label),
  );
  return el("div", { class: "tw-field" }, el("span", { class: "tw-label" }, name), el("div", { class: "tw-pills", role: "group", "aria-label": name }, ...buttons));
}

export const mount: WidgetMount = (container) => {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let tempo = TEMPOS[0];
  let vowel = VOWELS[0];
  let frame = 0;
  let start = 0;

  const word = el("div", { class: "tw-arabic", lang: "ar" });
  const sound = el("div", { class: "tw-sub" });
  const beats = el("div", { class: "tw-pills", "aria-hidden": true });
  const fill = el("div", { class: "tw-bar-fill", style: "transition:none;width:0%" });
  const timing = el("div", { class: "tw-progress" });
  const status = el("div", { class: "tw-note", role: "status" });
  const button = el("button", { type: "button", class: "tw-btn", onclick: () => (frame ? show() : play()) }, "Start count");
  const rule = el("div", {});
  const mistake = el("div", {});

  const seconds = () => (vowel.counts * 60) / tempo.bpm;
  const light = (beat: number) =>
    [...beats.children].forEach((b, i) => {
      b.classList.toggle("is-done", i < beat - 1);
      b.classList.toggle("is-active", i === beat - 1);
    });

  function stop() {
    cancelAnimationFrame(frame);
    frame = 0;
    button.textContent = "Start count";
  }

  function tick(now: number) {
    if (!container.isConnected) return stop();
    const total = seconds() * 1000;
    const elapsed = now - start;
    if (elapsed >= total) {
      stop();
      light(vowel.counts + 1);
      fill.style.width = "100%";
      status.textContent = `Done. You held ${vowel.counts} ${vowel.counts === 1 ? "count" : "counts"} in ${formatNumber(seconds(), { maximumFractionDigits: 1 })} seconds.`;
      return;
    }
    const beat = Math.floor(elapsed / (total / vowel.counts)) + 1;
    light(beat);
    fill.style.width = `${(reduced ? (beat - 1) / vowel.counts : elapsed / total) * 100}%`;
    frame = requestAnimationFrame(tick);
  }

  function play() {
    start = performance.now();
    button.textContent = "Stop";
    status.textContent = `Hold the vowel for ${vowel.counts} ${vowel.counts === 1 ? "count" : "counts"}.`;
    frame = requestAnimationFrame(tick);
  }

  function show() {
    stop();
    word.textContent = vowel.word;
    sound.textContent = vowel.sound;
    rule.textContent = vowel.rule;
    mistake.textContent = vowel.mistake;
    beats.replaceChildren(...Array.from({ length: vowel.counts }, (_, i) => el("span", { class: "tw-word-btn", style: "cursor:default;font-family:inherit;font-size:18px;padding:2px 10px" }, i + 1)));
    fill.style.width = "0%";
    timing.textContent = `${vowel.counts} × ${formatNumber(60 / tempo.bpm, { maximumFractionDigits: 2 })} seconds a count = ${formatNumber(seconds(), { maximumFractionDigits: 1 })} seconds`;
    status.textContent = "";
  }

  const boxes = LOOP.map(() => el("input", { type: "checkbox", onchange: () => count() }));
  const progress = el("span", { class: "tw-progress", "aria-live": "polite" });
  const count = () => {
    const done = boxes.filter((b) => b.checked).length;
    progress.textContent = done === LOOP.length ? "Done. Next 3 verses." : `${done} of ${LOOP.length} done`;
  };
  const reset = () => {
    for (const b of boxes) b.checked = false;
    count();
  };

  container.append(
    el("div", { class: "tw-body" },
      el("div", { class: "tw-controls" },
        pills("Tempo", TEMPOS, (t) => { tempo = t; show(); }),
        pills("Vowel length", VOWELS, (v) => { vowel = v; show(); }),
      ),
      el("div", { class: "tw-stat", style: "gap:10px" }, word, sound, beats, el("div", { class: "tw-bar-track" }, fill), timing),
      el("div", { class: "tw-pills" }, button),
      status,
      el("div", { class: "tw-grid-2" },
        el("div", { class: "tw-callout" }, el("strong", {}, "The rule"), rule),
        el("div", { class: "tw-callout is-warn" }, el("strong", {}, "If you get it wrong"), mistake),
      ),
      el("div", { class: "tw-field" },
        el("div", { class: "tw-label" }, "3-verse shadowing loop", progress),
        el("ul", { class: "tw-checklist" }, ...LOOP.map((step, i) => el("li", {}, el("label", { class: "tw-check-item" }, boxes[i], el("span", {}, `${i + 1}. ${step}`))))),
        el("div", { class: "tw-pills" }, el("button", { type: "button", class: "tw-btn-secondary", onclick: reset }, "Reset loop")),
      ),
    ),
  );
  show();
  count();
};
