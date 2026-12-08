import { el, type WidgetMount } from "./dom.js";

/** One of the 28 letters, with a short Quranic word that contains it. */
type Letter = { ch: string; name: string; cue: string; word: string; tr: string; meaning: string };

const LETTERS: Letter[] = [
  { ch: "ا", name: "Alif", cue: "Carries a long \"aa\" after a fatha, or a glottal stop when it has a hamza.", word: "النَّاسِ", tr: "an-nās", meaning: "mankind" },
  { ch: "ب", name: "Ba", cue: "\"b\" as in \"bat\".", word: "بِسْمِ", tr: "bismi", meaning: "in the name of" },
  { ch: "ت", name: "Ta", cue: "A light \"t\", tongue tip behind the top teeth.", word: "تَبَّتْ", tr: "tabbat", meaning: "perished" },
  { ch: "ث", name: "Tha", cue: "\"th\" as in \"think\".", word: "ثُمَّ", tr: "thumma", meaning: "then" },
  { ch: "ج", name: "Jim", cue: "\"j\" as in \"jam\".", word: "جَاءَ", tr: "jā'a", meaning: "came" },
  { ch: "ح", name: "Ha", cue: "A sharp, breathy \"h\" squeezed from the middle of the throat.", word: "الْحَمْدُ", tr: "al-ḥamdu", meaning: "all praise" },
  { ch: "خ", name: "Kha", cue: "A rasp at the top of the throat, like \"ch\" in Scottish \"loch\".", word: "خَلَقَ", tr: "khalaqa", meaning: "He created" },
  { ch: "د", name: "Dal", cue: "\"d\" as in \"door\", tongue tip behind the top teeth.", word: "الدِّينِ", tr: "ad-dīn", meaning: "the Judgment" },
  { ch: "ذ", name: "Dhal", cue: "\"th\" as in \"this\".", word: "الَّذِينَ", tr: "alladhīna", meaning: "those who" },
  { ch: "ر", name: "Ra", cue: "A tapped \"r\", one quick flick of the tongue.", word: "رَبِّ", tr: "rabbi", meaning: "Lord of" },
  { ch: "ز", name: "Zay", cue: "\"z\" as in \"zoo\".", word: "زُلْزِلَتِ", tr: "zulzilati", meaning: "is shaken" },
  { ch: "س", name: "Sin", cue: "A light \"s\" as in \"sit\".", word: "سَبِّحِ", tr: "sabbiḥ", meaning: "glorify" },
  { ch: "ش", name: "Shin", cue: "\"sh\" as in \"ship\".", word: "شَرِّ", tr: "sharri", meaning: "the evil of" },
  { ch: "ص", name: "Sad", cue: "A heavy \"s\", tongue low and the back of the mouth full.", word: "الصَّمَدُ", tr: "aṣ-ṣamad", meaning: "the Eternal Refuge" },
  { ch: "ض", name: "Dad", cue: "A heavy \"d\" pushed from the side of the tongue against the upper molars.", word: "الضَّالِّينَ", tr: "aḍ-ḍāllīn", meaning: "those astray" },
  { ch: "ط", name: "Ta (heavy)", cue: "A heavy \"t\", tongue pressed firmly and the mouth full.", word: "صِرَاطَ", tr: "ṣirāṭa", meaning: "the path of" },
  { ch: "ظ", name: "Dha (heavy)", cue: "A heavy \"th\" as in \"this\", tongue between the teeth.", word: "ظَلَمُوا", tr: "ẓalamū", meaning: "they wronged" },
  { ch: "ع", name: "Ayn", cue: "A squeeze in the middle of the throat. English has nothing like it.", word: "الْعَالَمِينَ", tr: "al-'ālamīn", meaning: "the worlds" },
  { ch: "غ", name: "Ghayn", cue: "A soft gargle, like a French \"r\".", word: "الْمَغْضُوبِ", tr: "al-maghḍūbi", meaning: "those who earned anger" },
  { ch: "ف", name: "Fa", cue: "\"f\" as in \"fan\".", word: "الْفَلَقِ", tr: "al-falaq", meaning: "the daybreak" },
  { ch: "ق", name: "Qaf", cue: "A deep \"q\", the back of the tongue against the soft palate.", word: "قُلْ", tr: "qul", meaning: "say" },
  { ch: "ك", name: "Kaf", cue: "\"k\" as in \"kite\".", word: "الْكَوْثَرَ", tr: "al-kawthar", meaning: "abundance" },
  { ch: "ل", name: "Lam", cue: "\"l\" as in \"lamp\".", word: "لَمْ", tr: "lam", meaning: "not" },
  { ch: "م", name: "Mim", cue: "\"m\" as in \"moon\".", word: "مَالِكِ", tr: "māliki", meaning: "Master of" },
  { ch: "ن", name: "Nun", cue: "\"n\" as in \"noon\".", word: "نَعْبُدُ", tr: "na'budu", meaning: "we worship" },
  { ch: "ه", name: "Ha (light)", cue: "A soft \"h\" as in \"hello\".", word: "هُوَ", tr: "huwa", meaning: "He" },
  { ch: "و", name: "Waw", cue: "\"w\" as in \"wall\", or a long \"oo\" after a damma.", word: "وَلَا", tr: "wa lā", meaning: "and not" },
  { ch: "ي", name: "Ya", cue: "\"y\" as in \"yes\", or a long \"ee\" after a kasra.", word: "يَلِدْ", tr: "yalid", meaning: "He begets" },
];

const TATWEEL = "ـ";
const NON_JOINERS = "ادذرزو";
const spaced = (s: string) => [...s].join(" ");
const FILTERS: { label: string; letters: string }[] = [
  { label: "All 28", letters: "" },
  { label: "Boat family", letters: "بتث" },
  { label: "6 non-connectors", letters: NON_JOINERS },
  { label: "Emphatic & throat", letters: "حخعغقصضطظه" },
];

/** A non-connector joins the letter before it but never the one after, so it has no tatweel on its left. */
function shapes(ch: string): [string, string][] {
  const joins = !NON_JOINERS.includes(ch);
  return [
    ["Isolated", ch],
    ["Initial", joins ? ch + TATWEEL : ch],
    ["Medial", joins ? TATWEEL + ch + TATWEEL : TATWEEL + ch],
    ["Final", TATWEEL + ch],
  ];
}

type Mark = { name: string; mark: string; sound: (c: string) => string; says: string; word: string; tr: string; meaning: string };

const CONSONANTS: [string, string][] = [["ب", "b"], ["م", "m"], ["ر", "r"], ["ق", "q"], ["س", "s"]];

const MARKS: Mark[] = [
  { name: "Fatha", mark: "َ", sound: (c) => `${c}a`, says: "A small slash above the letter. Say a short \"a\" for one count.", word: "خَلَقَ", tr: "khalaqa", meaning: "He created" },
  { name: "Kasra", mark: "ِ", sound: (c) => `${c}i`, says: "A small slash below the letter. Say a short \"i\" for one count.", word: "بِسْمِ", tr: "bismi", meaning: "in the name of" },
  { name: "Damma", mark: "ُ", sound: (c) => `${c}u`, says: "A small curl above the letter. Say a short \"u\" for one count.", word: "قُلْ", tr: "qul", meaning: "say" },
  { name: "Sukoon", mark: "ْ", sound: (c) => c, says: "A small circle above the letter. No vowel, so the sound stops on the letter.", word: "لَمْ", tr: "lam", meaning: "not" },
  { name: "Shaddah", mark: "ّ", sound: (c) => c + c, says: "A small \"w\" shape. The letter is doubled. Hold it, then release into its vowel.", word: "رَبِّ", tr: "rabbi", meaning: "Lord of" },
  { name: "Tanween", mark: "ً", sound: (c) => `${c}an`, says: "A doubled vowel at the end of a word adds an \"n\". A doubled fatha is usually followed by an alif, as in نَارًا.", word: "أَحَدٌ", tr: "aḥadun", meaning: "One" },
];

const pressed = (buttons: HTMLElement[], i: number, cls = "") =>
  buttons.forEach((b, j) => {
    b.setAttribute("aria-pressed", String(i === j));
    if (cls) b.classList.toggle(cls, i === j);
  });

const big = (s: string, px: number) => el("span", { class: "tw-arabic", lang: "ar", style: `font-size:${px}px;line-height:1.6` }, s);

const example = (word: string, tr: string, meaning: string) =>
  el("p", {}, "In the Quran: ", el("span", { class: "tw-arabic", lang: "ar" }, word), ` ${tr}, "${meaning}"`);

function lettersPanel(): HTMLElement {
  let filter = 0;
  let current = LETTERS[1];
  const inspector = el("div", { "aria-live": "polite", class: "tw-controls" });
  const grid = el("div", { class: "tw-words", role: "group", "aria-label": "Letters" });
  const letterBtns = LETTERS.map((l) =>
    el("button", { type: "button", class: "tw-word-btn", "aria-label": l.name, onclick: () => pick(l) }, el("span", { lang: "ar" }, l.ch)),
  );
  const filterBtns = FILTERS.map((f, i) =>
    el("button", { type: "button", class: "tw-pill", onclick: () => setFilter(i) },
      f.label, f.letters && " (", f.letters && el("bdi", { lang: "ar" }, spaced(f.letters)), f.letters && ")"),
  );

  function pick(l: Letter) {
    current = l;
    pressed(letterBtns, LETTERS.indexOf(l), "is-active");
    const joins = !NON_JOINERS.includes(l.ch);
    inspector.replaceChildren(
      el("div", { class: "tw-result" },
        el("strong", {}, `${l.name} `, el("span", { class: "tw-arabic", lang: "ar" }, l.ch)),
        el("span", {}, l.cue),
        el("span", { class: "tw-note" }, joins
          ? "Joins on both sides."
          : "One of the 6 non-connectors. It joins the letter before it, never the one after, so the next letter starts fresh."),
      ),
      el("div", { class: "tw-grid-2", style: "grid-template-columns:repeat(2,minmax(0,1fr))" },
        ...shapes(l.ch).map(([label, s]) =>
          el("div", { class: "tw-stat" }, el("span", { class: "tw-stat-num" }, big(s, 40)), el("span", { class: "tw-stat-label" }, label)),
        ),
      ),
      example(l.word, l.tr, l.meaning),
    );
  }

  function setFilter(i: number) {
    filter = i;
    pressed(filterBtns, i);
    const { letters } = FILTERS[i];
    const has = (ch: string) => !letters || letters.includes(ch);
    letterBtns.forEach((b, j) => (b.hidden = !has(LETTERS[j].ch)));
    if (!has(current.ch)) pick(LETTERS.find((l) => has(l.ch))!);
  }

  grid.append(...letterBtns);
  setFilter(filter);
  pick(current);
  return el("div", { class: "tw-controls" },
    el("div", { class: "tw-pills", role: "group", "aria-label": "Letter family" }, ...filterBtns),
    grid,
    inspector,
  );
}

function vowelsPanel(): HTMLElement {
  let consonant = 0;
  let mark = 0;
  const out = el("div", { "aria-live": "polite", class: "tw-controls" });
  const consonantBtns = CONSONANTS.map(([c], i) =>
    el("button", { type: "button", class: "tw-word-btn", lang: "ar", onclick: () => ((consonant = i), render()) }, c),
  );
  const markBtns = MARKS.map((m, i) =>
    el(
      "button",
      { type: "button", class: "tw-pill", onclick: () => ((mark = i), render()) },
      `${m.name} `,
      el("span", { class: "tw-arabic", lang: "ar", style: "font-size:1.15em;line-height:1" }, `${TATWEEL}${m.mark}`),
    ),
  );

  function render() {
    pressed(consonantBtns, consonant, "is-active");
    pressed(markBtns, mark);
    const [c, latin] = CONSONANTS[consonant];
    const m = MARKS[mark];
    out.replaceChildren(
      el("div", { class: "tw-stat" }, el("span", {}, big(c + m.mark, 80)), el("span", { class: "tw-stat-label" }, `${m.name} on this letter`)),
      el("div", { class: "tw-result" },
        el("strong", {}, `Sounds like "${m.sound(latin)}"`),
        el("span", {}, m.says),
        m.name === "Tanween" &&
          el("span", { class: "tw-note" }, "The other two: ", el("span", { class: "tw-arabic", lang: "ar" }, `${c}ٍ`), ` "${latin}in" and `,
            el("span", { class: "tw-arabic", lang: "ar" }, `${c}ٌ`), ` "${latin}un".`),
      ),
      example(m.word, m.tr, m.meaning),
    );
  }

  render();
  return el("div", { class: "tw-controls" },
    el("div", { class: "tw-words", role: "group", "aria-label": "Letter" }, ...consonantBtns),
    el("div", { class: "tw-pills", role: "group", "aria-label": "Mark" }, ...markBtns),
    out,
  );
}

export const mount: WidgetMount = (container) => {
  const panels = [lettersPanel(), vowelsPanel()].map((p) => el("div", {}, p)); // a bare wrapper, since .tw-controls' display:grid would beat [hidden]
  const tabs = ["Letter shapes", "Vowels & marks"].map((label, i) =>
    el("button", { type: "button", class: "tw-pill", onclick: () => show(i) }, label),
  );
  function show(i: number) {
    pressed(tabs, i);
    panels.forEach((p, j) => (p.hidden = i !== j));
  }
  show(0);
  container.append(el("div", { class: "tw-body" }, el("div", { class: "tw-pills", role: "group", "aria-label": "Mode" }, ...tabs), ...panels));
};
