import "../fonts/quran-font.css";
import "./style.css";
import type { CheckerEvent, EngineEvent, WordRef } from "@tilawa/core";
import { createTilawa, prepareMicrophone, type Microphone, type Tilawa } from "@tilawa/core/web";
import { ayahKey, displayIndex, indexQuran, type QuranText } from "./lib/quran-words";

const $ = (id: string) => document.getElementById(id)!;
const toggle = $("toggle") as HTMLButtonElement;

let engine: Promise<[Tilawa, QuranText]> | null = null;
let mic: Microphone | null = null;

function load() {
  engine ??= Promise.all([
    createTilawa({
      assetBase: new URL("/v6/", location.href).href, // dist/v6, from scripts/prepare-assets.mjs
      onProgress: (p) => status(`Loading ${p.stage}: ${Math.round(p.fraction * 100)}%`),
    }),
    fetch("/quran.json").then((r) => r.json()).then(indexQuran),
  ]);
  engine.catch(() => (engine = null));
  return engine;
}

const status = (text: string) => ($("status").textContent = text);

function showWord(quran: QuranText, at: WordRef) {
  const ayah = quran.get(ayahKey(at.surah, at.ayah));
  if (!ayah) return;
  const el = $("ayah");
  const ref = ayahKey(at.surah, at.ayah);
  if (el.dataset.ref !== ref) {
    el.dataset.ref = ref;
    $("ref").textContent = `${ayah.surahNameEn} ${ref}`;
    el.replaceChildren(...ayah.words.flatMap((w) => [Object.assign(document.createElement("span"), { textContent: w }), " "]));
  }
  el.dataset.word = String(at.word);
  const now = displayIndex(at.surah, at.ayah, at.word);
  [...el.children].forEach((w, i) => w.classList.toggle("now", i === now));
}

// Opt-in beep on a confirmed mistake. The microphone has no echo cancellation, so on loudspeakers the engine hears it.
const beepBox = $("beep") as HTMLInputElement;
let tones: AudioContext | null = null;
let lastBeep = 0;
// Made on the checkbox's own tap: iOS only starts audio created during one.
beepBox.onchange = () => {
  if (beepBox.checked) tones ??= new AudioContext();
};

function beep() {
  // One beep for a burst: stopping confirms every open mistake at once.
  if (!beepBox.checked || !tones || performance.now() - lastBeep < 400) return;
  lastBeep = performance.now();
  const at = tones.currentTime;
  const osc = tones.createOscillator();
  const gain = tones.createGain();
  osc.frequency.value = 660;
  gain.gain.setValueAtTime(0.2, at);
  gain.gain.exponentialRampToValueAtTime(0.001, at + 0.15);
  osc.connect(gain).connect(tones.destination);
  osc.start(at);
  osc.stop(at + 0.15);
}

function showMistake(e: CheckerEvent) {
  const { surah, ayah, word } = e.location;
  const li = document.createElement("li");
  li.textContent = `${e.errorClass.replaceAll("_", " ")} at ${surah}:${ayah}, word ${word}`;
  $("mistakes").append(li);
}

async function start() {
  const prepared = prepareMicrophone(); // before any await: iOS only starts audio created during the tap
  try {
    const [tilawa, quran] = await load();
    const session = tilawa.startFreeRecitation();
    session.subscribe((e: EngineEvent) => {
      if (e.type === "position" && e.state === "locked" && e.observed[0]) showWord(quran, e.observed[0].word);
      if (e.type === "checker" && e.state === "confirmed") {
        showMistake(e);
        beep();
      }
    });
    $("mistakes").replaceChildren();
    mic = await tilawa.listen(session, { prepared });
    status("Listening");
    toggle.textContent = "Stop";
  } catch (e) {
    prepared.release();
    status(`Couldn't start: ${e instanceof Error ? e.message : e}`);
  }
}

async function stop() {
  await mic?.stop(); // ends the session too
  mic = null;
  status("Stopped");
  toggle.textContent = "Start";
}

toggle.onclick = async () => {
  toggle.disabled = true;
  await (mic ? stop() : start());
  toggle.disabled = false;
};
