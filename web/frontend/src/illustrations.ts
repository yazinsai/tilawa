import { createField } from "./field";

/** The looping illustrations below the hero. Under reduced motion each stays in its resting state (the markup). */

const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const AYAHS = 6236;

/** A verse followed word by word, on a loop. `miss` is a word the reciter skips; it is marked once they pass it. */
function playVerse(box: HTMLElement, miss = -1) {
  const words = [...box.querySelectorAll<HTMLElement>(".word")];
  const chip = box.querySelector<HTMLElement>(".chip");
  const order = words.map((_, i) => i).filter((i) => i !== miss);
  let step = 0;
  setInterval(() => {
    const done = step >= order.length, current = order[Math.min(step, order.length - 1)];
    words.forEach((w, i) => {
      w.className = `word${i === miss && current > i ? " mark" : i === current && !done ? " current" : i < current || done ? " said" : ""}`;
    });
    if (chip) chip.hidden = !(miss >= 0 && current > miss);
    step = step > order.length + 1 ? 0 : step + 1;
  }, 640);
}

/** The whole Quran: candidates flash, narrow, and the place is found. Then somewhere else. */
async function playSearch(canvas: HTMLCanvasElement) {
  const field = await createField(canvas, undefined, "#14151a");
  if (reduced) return field.lit([field.index(94, 6)]);
  for (;;) {
    const target = Math.floor(Math.random() * AYAHS);
    field.survey();
    await sleep(900);
    for (let k = 0; k < 16; k++) {
      const q = k / 16, spread = (0.5 * (1 - q) ** 1.5 + 0.004) * AYAHS;
      const picks = Array.from({ length: 2 + Math.round(10 * (1 - q)) }, () => Math.round(target + (Math.random() - 0.5) * 2 * spread));
      field.search(picks.filter((i) => i >= 0 && i < AYAHS));
      await sleep(100);
    }
    for (let k = 0; k < 3; k++) { field.lit([target]); await sleep(650); }
  }
}

export function startIllustrations() {
  // The whole-Quran search starts as it nears the screen.
  const mini = document.getElementById("mini-field") as HTMLCanvasElement;
  new IntersectionObserver(([e], io) => { if (e.isIntersecting) { io.disconnect(); void playSearch(mini).catch(console.error); } }, { rootMargin: "300px" }).observe(mini);
  if (reduced) return;
  playVerse(document.getElementById("sample-follow")!);
  playVerse(document.getElementById("sample-catch")!, 1);
  // The size comparison draws itself when it scrolls into view.
  const sizes = document.getElementById("sizes")!;
  new IntersectionObserver(([e], io) => { if (e.isIntersecting) { sizes.classList.add("in"); io.disconnect(); } }, { threshold: 0.5 }).observe(sizes);
}
