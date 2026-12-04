/**
 * The mushaf page inside the app's WebView. It runs the demo's own mushaf (web/frontend/src/mushaf.ts: the WebGL book,
 * its page turns and its lights) unchanged, and the idle example recitation that plays on it. The app runs Tilawa
 * natively and sends its events here; this page moves the mushaf the way the demo's main.ts does.
 *
 * App → page: window.__mushaf(message) with a Command (injected JavaScript).
 * Page → app: window.ReactNativeWebView.postMessage(JSON) with a Report.
 */

import { createMushaf, type Mushaf } from "../../../web/frontend/src/mushaf";
import { createMushafExample } from "../../../web/frontend/src/example";
import { displayIndex } from "../../../web/frontend/src/lib/quran-words";

type WordRef = { surah: number; ayah: number; word: number };
export type PositionLite = { type: "position"; state: "acquiring" | "locked" | "ambiguous" | "lost"; observed: { word: WordRef }[] };
export type CheckerLite = { type: "checker"; id: string; state: string; errorClass: string; location: WordRef };

export type Command =
  | { type: "view"; view: "idle" | "loading" | "listening" | "stopped" }
  | { type: "progress"; fraction: number }
  | { type: "events"; events: (PositionLite | CheckerLite)[] }
  /** Turn to an ayah's page (a reader picking a surah). */
  | { type: "goto"; surah: number; ayah: number };

export type Report =
  | { type: "ready"; names: string[] }
  | { type: "unsupported"; message: string }
  | { type: "example"; status: string; note: string }
  | { type: "turn"; page: number }
  | { type: "user" };

// Mistakes the demo shows (lib/explain.ts); the rest are the engine's own.
const SHOWN = new Set(["wrong_word", "omitted_word", "added_word", "skipped_passage"]);

const post = (r: Report) => (window as unknown as { ReactNativeWebView?: { postMessage(s: string): void } }).ReactNativeWebView?.postMessage(JSON.stringify(r));

// The demo fetches its data from the site. Here it is inlined in the page (<script type="application/json">).
const inlined: Record<string, string> = { "/mushaf.json": "data-mushaf", "/field.json": "data-field", "/quran-text.txt": "data-text" };
const realFetch = window.fetch.bind(window);
window.fetch = (input: RequestInfo | URL, init?: RequestInit) => {
  const url = typeof input === "string" ? input : input instanceof URL ? input.pathname : input.url;
  const id = inlined[url];
  if (!id) return realFetch(input, init);
  const body = document.getElementById(id)!.textContent!;
  return Promise.resolve(new Response(body, { status: 200 }));
};

let mushaf: Mushaf | null = null;
let example: ReturnType<typeof createMushafExample> | null = null;
let view: "idle" | "loading" | "listening" | "stopped" = "idle";
/** Ayahs the take locked on, in order, for the lights after it. */
let recited: number[] = [];
const marks = new Map<string, WordRef>();

function setView(next: typeof view) {
  if (!mushaf) return;
  view = next;
  mushaf.reading(next === "listening");
  if (next === "idle") return example?.start();
  example?.stop();
  if (next === "loading") mushaf.progress(0);
  else if (next === "listening") {
    recited = [];
    marks.clear();
    mushaf.search([]);
  } else if (next === "stopped") mushaf.lit(recited);
}

function position(e: PositionLite) {
  const m = mushaf!;
  const top = e.observed[0];
  if (!top || e.state !== "locked") return void m.search(e.observed.map((o) => m.index(o.word.surah, o.word.ayah)));
  const { surah, ayah, word } = top.word;
  const i = m.index(surah, ayah);
  void m.lock(i);
  if (!recited.includes(i)) recited.push(i);
  m.follow(surah, ayah, displayIndex(surah, ayah, word));
}

function checker(e: CheckerLite) {
  if (!SHOWN.has(e.errorClass)) return;
  const { surah, ayah, word } = e.location;
  if (e.state === "confirmed") {
    marks.set(e.id, e.location);
    mushaf!.mark(surah, ayah, displayIndex(surah, ayah, word), true);
  } else if (e.state === "resolved" && marks.delete(e.id)) {
    mushaf!.mark(surah, ayah, displayIndex(surah, ayah, word), false);
  }
}

(window as unknown as { __mushaf: (c: Command) => void }).__mushaf = (c) => {
  if (!mushaf) return;
  if (c.type === "view") setView(c.view);
  else if (c.type === "progress") mushaf.progress(c.fraction);
  else if (c.type === "goto") {
    example?.pause();
    void mushaf.lock(mushaf.index(c.surah, c.ayah)).then(() => mushaf?.survey());
  } else if (c.type === "events" && view === "listening")
    for (const e of c.events) e.type === "position" ? position(e) : checker(e);
};

// The example's status and note are shown by the app, in its own type.
const status = document.createElement("span"), note = document.createElement("span");
const offstage = document.createElement("div");
offstage.append(status, note);
new MutationObserver(() => post({ type: "example", status: status.textContent ?? "", note: note.textContent ?? "" }))
  .observe(offstage, { subtree: true, childList: true, characterData: true });

createMushaf(document.getElementById("stage")!).then(
  (m) => {
    mushaf = m;
    example = createMushafExample(m, { status, note });
    m.onTurn = (page) => post({ type: "turn", page });
    m.onUser = () => {
      if (view === "idle") example?.pause();
      post({ type: "user" });
    };
    post({ type: "ready", names: m.names });
    setView("idle");
  },
  (e: unknown) => post({ type: "unsupported", message: e instanceof Error ? e.message : String(e) }),
);
