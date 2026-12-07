import type { Field } from "./field";
import type { Mushaf } from "./mushaf";
import { AR, t } from "./i18n";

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

/**
 * The same example on the mushaf hero: it riffles to each passage, lights it and follows it word by word on the
 * page. Turning a page yourself pauses it; it picks up again after a while.
 */
export function createMushafExample(m: Mushaf, el: { status: HTMLElement; note: HTMLElement }) {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let run = 0, resume = 0;

  async function loop(id: number) {
    const live = () => id === run;
    for (let n = 0; live(); n = (n + 1) % PASSAGES.length) {
      const p = PASSAGES[n], name = `${m.names[p.surah - 1]} ${p.surah}`;
      m.preload(m.index(p.surah, p.from)); // the page it turns to, set while it surveys
      m.survey();
      el.note.hidden = true;
      el.status.textContent = t("604 pages. Start anywhere.", "٦٠٤ صفحات. ابدأ من أي موضع.");
      await sleep(SURVEY);
      if (!live()) return;
      el.status.textContent = t("Listening…", "جارٍ الاستماع…");
      m.search([]);
      await sleep(1100);
      if (!live()) return;
      m.onTurn = (page) => live() && (el.status.textContent = `${t("Searching, page", "جارٍ البحث، صفحة")} ${AR ? arabicDigits(page) : page}`);
      await m.lock(m.index(p.surah, p.from));
      m.onTurn = null;
      if (!live()) return;
      el.status.textContent = `${t("Found you:", "وجدناك:")} ${name}:${p.from}`;
      await sleep(LOCK * 1.2);
      // Word by word through the passage; the skipped word is marked once the reciter is past it.
      const words = p.ayahs.flatMap((text, a) => text.split(" ").map((_, w) => [p.from + a, w] as const));
      for (let i = 0; i < words.length && live(); i++) {
        if (i === p.miss) continue;
        const [ayah, w] = words[i];
        m.follow(p.surah, ayah, w);
        el.status.textContent = `${name}:${ayah}`;
        if (p.miss !== undefined && i === p.miss + 1) {
          m.mark(p.surah, words[p.miss][0], words[p.miss][1], true);
          el.note.hidden = false;
          el.note.innerHTML = `${t("Missed word", "كلمة ناقصة")} <span lang="ar" dir="rtl">${p.ayahs.join(" ").split(" ")[p.miss]}</span>`;
        }
        await sleep(WORD);
      }
      await sleep(HOLD);
    }
  }

  const api = {
    start() {
      clearTimeout(resume);
      const id = ++run;
      if (!reduced) return void loop(id);
      const p = PASSAGES[0];
      void m.lock(m.index(p.surah, p.from));
      p.ayahs.forEach((text, a) => text.split(" ").forEach((_, w) => m.follow(p.surah, p.from + a, w)));
    },
    stop() {
      run++;
      clearTimeout(resume);
      m.onTurn = null;
    },
    /** The reader turned a page: leave the book to them for a while. */
    pause() {
      api.stop();
      m.survey();
      el.note.hidden = true;
      el.status.textContent = t("Turn the pages, or press Start and recite.", "قلّب الصفحات، أو اضغط ابدأ واقرأ.");
      resume = window.setTimeout(api.start, 15000);
    },
  };
  return api;
}
