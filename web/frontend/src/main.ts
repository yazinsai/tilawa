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

/** "36:1-5" is a passage recited from memory; empty is free recitation. */
function passage() {
  const text = ($("passage") as HTMLInputElement).value.trim();
  if (!text) return null;
  const m = /^(\d+):(\d+)-(\d+)$/.exec(text);
  if (!m) throw new Error("write the passage like 36:1-5");
  return { surah: +m[1], fromAyah: +m[2], toAyah: +m[3] };
}

/** Missed words on screen that are still owed (`due`), by checker id. */
const owed = new Map<string, HTMLElement>();

/** A mistake is listed once it is confirmed, or once a missed word is `due`, which is taken down if it is not confirmed. */
function showMistake(e: CheckerEvent) {
  if (e.state !== "confirmed" && !e.due) {
    if (e.state !== "suspected") owed.get(e.id)?.remove();
    return;
  }
  const { surah, ayah, word } = e.location;
  const li = owed.get(e.id) ?? document.createElement("li");
  li.textContent = `${e.due ? "owed: " : ""}${e.errorClass.replaceAll("_", " ")} at ${surah}:${ayah}, word ${word}`;
  if (e.due) owed.set(e.id, li);
  if (!li.isConnected) $("mistakes").append(li);
}

async function start() {
  const prepared = prepareMicrophone(); // before any await: iOS only starts audio created during the tap
  try {
    const range = passage(); // before the download: a mistyped passage should not cost 41.7 MB
    const [tilawa, quran] = await load();
    const session = range ? tilawa.startMemorization(range) : tilawa.startFreeRecitation();
    session.subscribe((e: EngineEvent) => {
      if (e.type === "position" && e.state === "locked" && e.observed[0]) showWord(quran, e.observed[0].word);
      if (e.type === "checker") showMistake(e);
    });
    $("mistakes").replaceChildren();
    owed.clear();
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
