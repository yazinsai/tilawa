/**
 * The demo's example recitation (web/frontend/src/example.ts, createMushafExample): the book riffles to a passage,
 * lights it and follows it word by word, with one skipped word marked. Here it plays on request, with its status
 * and note handed to the screen instead of written into the page.
 */

import type { Mushaf } from './book';

type Passage = { surah: number; from: number; ayahs: string[]; miss?: number };

// The demo's passages (text from its public/quran.json). `miss` is the word (0-based across the passage) skipped.
const PASSAGES: Passage[] = [
  { surah: 20, from: 25, ayahs: ['قَالَ رَبِّ ٱشْرَحْ لِى صَدْرِى', 'وَيَسِّرْ لِىٓ أَمْرِى', 'وَٱحْلُلْ عُقْدَةًۭ مِّن لِّسَانِى', 'يَفْقَهُوا۟ قَوْلِى'], miss: 9 },
  { surah: 94, from: 5, ayahs: ['فَإِنَّ مَعَ ٱلْعُسْرِ يُسْرًا', 'إِنَّ مَعَ ٱلْعُسْرِ يُسْرًۭا'] },
  { surah: 55, from: 2, ayahs: ['عَلَّمَ ٱلْقُرْءَانَ', 'خَلَقَ ٱلْإِنسَٰنَ', 'عَلَّمَهُ ٱلْبَيَانَ'] },
];

const SURVEY = 1400, LOCK = 1000, WORD = 520, HOLD = 1700;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export interface ExampleView {
  status(text: string): void;
  /** A mistake note (null hides it). */
  note(note: { label: string; word: string } | null): void;
  done(): void;
}

/** Plays the example once through its passages. Returns a stop function. */
export function playExample(m: Mushaf, view: ExampleView): () => void {
  let live = true;
  const reader = m.onTurn; // the screen's own handler, kept while the example narrates turns
  void (async () => {
    for (const p of PASSAGES) {
      if (!live) return;
      const name = `${m.names[p.surah - 1]} ${p.surah}`;
      m.survey();
      view.note(null);
      view.status('604 pages. Start anywhere.');
      await sleep(SURVEY);
      if (!live) return;
      view.status('Listening…');
      m.search([]);
      await sleep(1100);
      if (!live) return;
      m.onTurn = (page) => { reader?.(page); if (live) view.status(`Searching, page ${page}`); };
      await m.lock(m.index(p.surah, p.from));
      m.onTurn = reader;
      if (!live) return;
      view.status(`Found you: ${name}:${p.from}`);
      await sleep(LOCK * 1.2);
      const words = p.ayahs.flatMap((text, a) => text.split(' ').map((_, w) => [p.from + a, w] as const));
      for (let i = 0; i < words.length && live; i++) {
        if (i === p.miss) continue;
        const [ayah, w] = words[i];
        m.follow(p.surah, ayah, w);
        view.status(`${name}:${ayah}`);
        if (p.miss !== undefined && i === p.miss + 1) {
          m.mark(p.surah, words[p.miss][0], words[p.miss][1], true);
          view.note({ label: 'Missed word', word: p.ayahs.join(' ').split(' ')[p.miss] });
        }
        await sleep(WORD);
      }
      await sleep(HOLD);
    }
    if (live) {
      m.survey();
      view.note(null);
      view.done();
    }
  })();
  return () => {
    live = false;
    m.onTurn = reader;
  };
}
