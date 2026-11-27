import type { Field } from "./field";
import { t } from "./i18n";

/**
 * The example recitation on the idle page: a scripted loop that searches, locks and follows three passages, with one
 * skipped word, so a visitor sees what Tilawa does before granting the microphone. Labelled "Example" on the page.
 */

type Passage = { surah: number; from: number; ayahs: string[]; miss?: number };

// Text from public/quran.json. `miss` is the word (0-based across the passage) the example reciter skips.
const PASSAGES: Passage[] = [
  { surah: 20, from: 25, ayahs: ["قَالَ رَبِّ ٱشْرَحْ لِى صَدْرِى", "وَيَسِّرْ لِىٓ أَمْرِى", "وَٱحْلُلْ عُقْدَةًۭ مِّن لِّسَانِى", "يَفْقَهُوا۟ قَوْلِى"], miss: 9 },
  { surah: 94, from: 5, ayahs: ["فَإِنَّ مَعَ ٱلْعُسْرِ يُسْرًا", "إِنَّ مَعَ ٱلْعُسْرِ يُسْرًۭا"] },
  { surah: 55, from: 2, ayahs: ["عَلَّمَ ٱلْقُرْءَانَ", "خَلَقَ ٱلْإِنسَٰنَ", "عَلَّمَهُ ٱلْبَيَانَ"] },
];

const SURVEY = 1900, SEARCH = 1800, LOCK = 1000, WORD = 520, HOLD = 1700, OUT = 800;
const arabicDigits = (n: number) => String(n).replace(/\d/g, (d) => "٠١٢٣٤٥٦٧٨٩"[+d]);
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export function createExample(field: Field, el: { layer: HTMLElement; verse: HTMLElement; status: HTMLElement; note: HTMLElement }) {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let run = 0;
  let words: { el: HTMLElement; ayah: number }[] = [];
  let order: number[] = [];

  function setVerse(p: Passage) {
    el.verse.textContent = "";
    words = [];
    p.ayahs.forEach((text, a) => {
      for (const w of text.split(" ")) {
        const span = document.createElement("span");
        span.className = "word";
        span.textContent = w;
        span.style.setProperty("--i", String(words.length));
        el.verse.append(span);
        words.push({ el: span, ayah: p.from + a });
      }
      const end = document.createElement("span");
      end.className = "ayah-number";
      end.textContent = `۝${arabicDigits(p.from + a)}`;
      el.verse.append(end);
    });
    order = words.map((_, i) => i).filter((i) => i !== p.miss);
  }

  function showStep(p: Passage, step: number) {
    const done = step >= order.length;
    const current = order[Math.min(step, order.length - 1)];
    words.forEach(({ el: span }, i) => {
      span.className = `word${i === p.miss && current > i ? " mark" : i === current && !done ? " current" : i < current || done ? " said" : ""}`;
    });
    for (const end of el.verse.querySelectorAll<HTMLElement>(".ayah-number")) {
      const prev = words.findIndex((w) => w.el === end.previousElementSibling);
      end.classList.toggle("said", done || prev < current);
    }
    el.status.textContent = `${field.names[p.surah - 1]} ${p.surah}:${words[current].ayah}`;
    const missed = p.miss !== undefined && current > p.miss;
    el.note.hidden = !missed;
    if (missed) el.note.innerHTML = `${t("Missed word", "كلمة ناقصة")} <span lang="ar" dir="rtl">${words[p.miss!].el.textContent}</span>`;
  }

  async function loop(id: number) {
    const live = () => id === run;
    for (let n = 0; live(); n = (n + 1) % PASSAGES.length) {
      const p = PASSAGES[n], target = field.index(p.surah, p.from);
      setVerse(p);
      field.survey();
      el.note.hidden = true;
      el.status.textContent = `${field.total.toLocaleString("en")} ${t("words. Start anywhere.", "كلمة. ابدأ من أي موضع.")}`;
      await sleep(SURVEY);
      if (!live()) return;
      el.status.textContent = t("Listening…", "جارٍ الاستماع…");
      // Many places at first, then fewer and closer to the true one.
      for (let t = 0; t < SEARCH && live(); t += 90) {
        const q = t / SEARCH, spread = (0.5 * (1 - q) ** 1.5 + 0.004) * 6236;
        const picks = Array.from({ length: Math.round(24 * (1 - q) ** 2) + 2 }, () => Math.round(target + (Math.random() - 0.5) * 2 * spread));
        field.search([...picks.filter((i) => i >= 0 && i < 6236), ...(q > 0.6 ? [target] : [])]);
        await sleep(90);
      }
      if (!live()) return;
      field.lock(target);
      el.status.textContent = `${t("Found you:", "وجدناك:")} ${field.names[p.surah - 1]} ${p.surah}:${p.from}`;
      // The dive hands over to the verse: its words appear as marks, then resolve into text.
      el.verse.className = "verse forming";
      await sleep(LOCK * 0.45);
      if (!live()) return;
      el.layer.classList.add("reading");
      await sleep(LOCK * 0.55);
      el.verse.className = "verse resolving";
      await sleep(words.length * 40 + 450);
      el.verse.className = "verse";
      if (!live()) return;
      for (let s = 0; s <= order.length && live(); s++) { showStep(p, s); await sleep(s < order.length ? WORD : HOLD); }
      el.layer.classList.remove("reading");
      if (!live()) return;
      field.survey();
      await sleep(OUT);
    }
  }

  return {
    start() {
      const id = ++run;
      if (!reduced) return void loop(id);
      // No loop: the first passage, already found and followed.
      setVerse(PASSAGES[0]);
      field.lock(field.index(PASSAGES[0].surah, PASSAGES[0].from));
      el.layer.classList.add("reading");
      showStep(PASSAGES[0], order.length);
    },
    stop() {
      run++;
      el.layer.classList.remove("reading");
    },
  };
}
