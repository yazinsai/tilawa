import "@fontsource-variable/bricolage-grotesque/standard.css";
import "@fontsource/amiri-quran/arabic-400.css";
import "./arabic-font.css";
import "./site.css";
import { ayahsRecited, type CheckerEvent, type EngineEvent, type MemorizationPassage, type PositionEvent, type TilawaSession, type WordRef } from "@tilawa/core";
// The engine (and onnxruntime-web, most of the JavaScript) loads when the user presses Start.
import type { LoadProgress, Microphone, Tilawa } from "@tilawa/core/web";
import { createExample, createMushafExample } from "./example";
import { createField, type Field } from "./field";
import { createMushaf, type Mushaf } from "./mushaf";
import { startIllustrations } from "./illustrations";
import { AR, t } from "./i18n";
import { armCue, cue, cueEnabled, setCueEnabled } from "./lib/cue";
import { EXPLAIN, isShown } from "./lib/explain";
import { ayahKey, changedSurah, displayIndex, indexQuran, surahList, type QuranText, type QuranVerse } from "./lib/quran-words";
import { prepareMic } from "./lib/mic";
import { VoiceMonitor, type VoiceInputState } from "./lib/voice-meter";
import { cleanupOldClient } from "./migrate";

// ---------------------------------------------------------------------------------------------------------------
// Setup

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

/** Same-origin mirror of https://tilawa.dev/v3/ (served by server/assets.ts from dist/v3). */
const ASSET_BASE = new URL(import.meta.env.VITE_TILAWA_ASSET_BASE ?? "/v3/", location.href).href;
const params = new URLSearchParams(location.search);
// Not in the UI: lets tests and developers pin a tier (?tier=lite).
const TIER = params.get("tier") === "lite" || params.get("tier") === "full" ? (params.get("tier") as "lite" | "full") : "auto";
/**
 * ?app: the page is the Android app (web/android). A phone's main thread cannot resample the microphone, run the
 * model and draw in real time, so the browser captures at 16 kHz and the model runs in onnxruntime-web's worker.
 * The models are in the package, so the engine loads at launch instead of on Start.
 */
const APP = params.has("app");

void cleanupOldClient().then((r) => {
  if (r.databases.length || r.caches.length || r.serviceWorkers)
    console.info("tilawa: removed data from the previous demo", r);
});

type View = "idle" | "loading" | "load-error" | "mic-pending" | "mic-error" | "listening" | "stopped";
const VIEWS: View[] = ["idle", "loading", "load-error", "mic-pending", "mic-error", "listening", "stopped"];

// The stage behind the demo (an open mushaf; the field with ?hero=field or without WebGL2), and the example recitation that
// plays on it until a take starts.
let field: Pick<Field, "index" | "survey" | "search" | "lock" | "progress" | "lit"> | null = null;
let mushaf: Mushaf | null = null;
let example: { start(): void; stop(): void } | null = null;
let hero: Promise<unknown>;
if (params.get("hero") !== "field") {
  document.body.classList.add("hero-mushaf");
  hero = createMushaf($("stage")).then((m) => {
    field = mushaf = m;
    const ex = (example = createMushafExample(m, { status: $("example-status"), note: $("example-note") }));
    // Turning pages by hand: the example steps aside.
    m.onUser = () => {
      if (document.body.dataset.view === "idle") ex.pause();
    };
    syncStage((document.body.dataset.view as View | undefined) ?? "idle");
  }, (e) => {
    // No WebGL2: the field instead.
    console.warn("mushaf unavailable:", e);
    document.body.classList.remove("hero-mushaf");
    return showField();
  });
} else hero = showField();

function showField() {
  return createField($<HTMLCanvasElement>("field"), $("field-tip")).then((f) => {
    field = f;
    example = createExample(f, { layer: $("example"), verse: $("example-verse"), status: $("example-status"), note: $("example-note") });
    syncStage((document.body.dataset.view as View | undefined) ?? "idle");
  }, console.error);
}

function syncStage(view: View) {
  mushaf?.reading(view === "listening");
  if (view === "idle") return example?.start();
  example?.stop();
  if (view === "loading") field?.progress(0);
  else if (view === "listening") field?.search([]);
  else if (view !== "stopped") field?.survey(); // stop() lights where the take went
}

function show(view: View) {
  syncStage(view);
  for (const v of VIEWS) $(`view-${v}`).hidden = v !== view;
  $("recitation").hidden = view !== "listening" && view !== "stopped";
  document.body.dataset.view = view;
  const passage = $<HTMLButtonElement>("btn-passage");
  passage.disabled = view === "loading" || view === "mic-pending" || view === "listening";
}

function setStatus(text: string) {
  $("status").textContent = text;
}

// ---------------------------------------------------------------------------------------------------------------
// Loading: the Quran display text and the engine

let quranPromise: Promise<QuranText> | null = null;
function loadQuran(): Promise<QuranText> {
  quranPromise ??= fetch("/quran.json")
    .then((r) => {
      if (!r.ok) throw new Error(`${r.status} fetching the Quran text`);
      return r.json() as Promise<QuranVerse[]>;
    })
    .then(indexQuran);
  quranPromise.catch(() => (quranPromise = null));
  return quranPromise;
}

let tilawaPromise: Promise<Tilawa> | null = null;
let loadAbort: AbortController | null = null;

const STAGE_WEIGHT = { model: 0.75, reference: 0.2, warmup: 0.05 } as const;

let ortVersion = "";

function loadTilawa(): Promise<Tilawa> {
  if (tilawaPromise) return tilawaPromise;
  const abort = (loadAbort = new AbortController());
  const done = { model: 0, reference: 0, warmup: 0 };
  let cached = true;
  tilawaPromise = Promise.all([import("@tilawa/core/web"), import("onnxruntime-web/all")]).then(([web, ort]) => {
    ortVersion = ort.env.versions?.web ?? "";
    if (APP) ort.env.wasm.proxy = true;
    return web.createTilawa({
      // The app reads its models from the package each launch: a second copy in Cache Storage only adds a way to fail.
      ...(APP && { storage: { get: async () => null, put: async () => {}, delete: async () => {}, keys: async () => [] } }),
      assetBase: ASSET_BASE,
      // The server that serves this page counts it (tilawa.dev in production; the local server in e2e runs).
      telemetry: { endpoint: new URL("/api/v1/telemetry", location.href).href },
      tier: TIER,
      signal: abort.signal,
      onProgress: (p: LoadProgress) => {
        done[p.stage] = p.fraction;
        if (!p.fromCache && p.stage !== "warmup" && p.fraction < 1) cached = false;
        const overall = Object.entries(done).reduce((n, [k, f]) => n + f * STAGE_WEIGHT[k as keyof typeof done], 0);
        const pct = Math.floor(overall * 100);
        $("progress").style.setProperty("--progress", String(overall));
        field?.progress(overall);
        $("progress-track").setAttribute("aria-valuenow", String(pct));
        $("progress-label").textContent = `${pct}%`;
        $("loading-detail").textContent = cached
          ? t("Loading from this device.", "جارٍ التحميل من جهازك.")
          : p.stage === "warmup"
            ? t("Almost there.", "اقتربنا.")
            : t("Downloading once. Next time Tilawa starts straight away, even offline.", "تنزيل لمرة واحدة. في المرة القادمة يبدأ تلاوة فورًا، حتى بدون إنترنت.");
      },
    });
  });
  tilawaPromise.then(renderTech, () => (tilawaPromise = null));
  return tilawaPromise;
}

function renderTech(t: Tilawa) {
  const backend = t.model.backend;
  const runsOn = backend.includes("webgpu") ? "WebGPU (your graphics chip)" : "WebAssembly (WASM, your processor)";
  const rows: [string, string][] = [
    ["Runs on", runsOn],
    ["Model", `${t.model.id}@${t.model.version} (${t.model.tier} tier)`],
    ["Engine", `@tilawa/core ${t.capabilities.sdkVersion ?? ""}, onnxruntime-web ${ortVersion}`],
    ["Reference", t.capabilities.referenceVersion],
    ["Cross-origin isolated", globalThis.crossOriginIsolated ? "yes" : "no"],
    ["Assets", ASSET_BASE],
  ];
  if (t.model.fallbacks.length) rows.splice(1, 0, ["Skipped", t.model.fallbacks.join("; ")]);
  const dl = $("tech-list");
  dl.replaceChildren(
    ...rows.flatMap(([k, v]) => {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      return [dt, dd];
    }),
  );
  dl.dataset.backend = backend;
  setStatus(`${AR ? "على جهازك" : "On-device"}${backend.includes("webgpu") ? " · WebGPU" : ""}`);
}

// ---------------------------------------------------------------------------------------------------------------
// A take: one session, one microphone

interface Take {
  session: TilawaSession;
  mic: Microphone | null;
  events: EngineEvent[];
  view: RecitationView;
}

let take: Take | null = null;
let starting = false;

async function start(passage?: MemorizationPassage) {
  if (starting || take) return;
  starting = true;
  // Before any await: keeps the tap's user gesture for iOS audio (listen() takes ownership).
  let prepared = prepareMic(APP ? 16000 : undefined);
  armCue();
  try {
    show("loading");
    const [tilawa, quran] = await Promise.all([loadTilawa(), loadQuran()]);
    mushaf?.setText(quran);
    show("mic-pending");
    // A wrong word is confirmed when the next one starts, not after the default 2.5 s wait.
    const policy = { confirm: { after: "next-word" } } as const;
    const session = passage ? tilawa.startMemorization(passage, policy) : tilawa.startFreeRecitation(policy);
    const current: Take = { session, mic: null, events: [], view: new RecitationView(quran, passage ?? null) };
    session.subscribe((e) => {
      current.events.push(e);
      current.view.handle(e);
    });
    try {
      const streamPromise = prepared?.stream ?? null;
      const mic = prepared ? { onLevel: meter, prepared } : { onLevel: meter };
      prepared = null;
      current.mic = await tilawa.listen(session, mic);
      startVoiceMonitor(streamPromise);
    } catch (e) {
      session.dispose();
      showMicError(e);
      return;
    }
    take = current;
    show("listening");
    void holdWake();
  } catch (e) {
    prepared?.release();
    if (e instanceof Error && e.name === "AbortError") return show("idle");
    console.error(e);
    $("load-error-detail").textContent = e instanceof Error ? e.message : String(e);
    show("load-error");
  } finally {
    starting = false;
  }
}

async function stop() {
  const t = take;
  if (!t) return;
  $<HTMLButtonElement>("btn-stop").disabled = true;
  t.view.quiet = true; // end() confirms every open mistake at once: the summary reports those
  void wake?.release().catch(() => {});
  wake = null;
  stopVoiceMonitor();
  try {
    await t.mic?.stop(); // ends the session: its final events arrive through subscribe
  } catch (e) {
    console.error(e);
  }
  take = null;
  $<HTMLButtonElement>("btn-stop").disabled = false;
  const mistakes = t.session.mistakes().filter(isShown);
  $("summary").textContent = summary(t.view.quran, ayahsRecited(t.events), mistakes.length) + (t.view.strays ? OUTSIDE : "");
  t.session.dispose();
  show("stopped");
  field?.lit(ayahsRecited(t.events).map((a) => field!.index(a.surah, a.ayah)));
}

const OUTSIDE = t(" Part of it was outside the passage you chose.", " وكان جزء منها خارج المقطع الذي اخترته.");

function summary(quran: QuranText, recited: { surah: number; ayah: number }[], mistakes: number): string {
  if (!recited.length)
    return t("Tilawa didn't find your place this time. Try a little longer, a little louder, or closer to the microphone.", "لم يتعرّف تلاوة على موضعك هذه المرة. جرّب قراءة أطول، أو بصوت أعلى، أو اقترب من الميكروفون.");
  const runs: string[] = [];
  let i = 0;
  while (i < recited.length) {
    const first = recited[i];
    let last = first;
    while (i + 1 < recited.length && recited[i + 1].surah === first.surah && recited[i + 1].ayah === last.ayah + 1) last = recited[++i];
    i++;
    const name = surahLabel(quran.get(ayahKey(first.surah, first.ayah)), first.surah);
    runs.push(`${name} ${first.surah}:${first.ayah}${last.ayah !== first.ayah ? `–${last.ayah}` : ""}`);
  }
  if (AR) {
    const notes = mistakes === 0 ? "لا شيء يحتاج مراجعة." : mistakes === 1 ? "كلمة واحدة تستحق المراجعة." : mistakes === 2 ? "كلمتان تستحقان المراجعة." : `${mistakes} ${mistakes <= 10 ? "كلمات" : "كلمة"} تستحق المراجعة.`;
    return `قرأتَ ${runs.join("، ")}. ${notes}`;
  }
  const notes = mistakes === 0 ? "Nothing to look at again." : mistakes === 1 ? "One word is worth a second look." : `${mistakes} words are worth a second look.`;
  return `You recited ${runs.join(", ")}. ${notes}`;
}

/** A surah's name in the page's language (the Arabic name drops the leading "سورة"). */
function surahLabel(ayah: { surahName: string; surahNameEn: string } | undefined, surah: number): string {
  if (!ayah) return t(`Surah ${surah}`, `سورة ${surah}`);
  return AR ? ayah.surahName.replace(/^\S+\s/, "") : ayah.surahNameEn;
}

const MIC_HELP_AR = {
  denied: ["الميكروفون محجوب.", "يحتاج تلاوة الميكروفون ليسمعك. اسمح به من الأيقونة بجانب شريط العنوان (أو من إعدادات الموقع في متصفحك)، ثم حاول مرة أخرى. على الآيفون: الإعدادات › Safari › الميكروفون."],
  unavailable: ["لم نجد ميكروفونًا.", "وصّل ميكروفونًا، أو أغلق التطبيقات التي قد تستخدمه، ثم حاول مرة أخرى."],
  "insecure-context": ["هذه الصفحة لا تستطيع استخدام الميكروفون.", "المتصفحات تسمح بالميكروفون في الصفحات الآمنة (https) فقط. افتح https://tilawa.dev مباشرة."],
} as const;

const MIC_HELP = {
  denied: [
    "Microphone access is blocked.",
    "Tilawa needs the microphone to hear you. Allow it from the icon beside the address bar (or in your browser's site settings), then try again. On iPhone: Settings › Safari › Microphone.",
  ],
  unavailable: [
    "No microphone found.",
    "Connect a microphone, or close other apps that might be using it, then try again.",
  ],
  "insecure-context": [
    "This page can't use the microphone.",
    "Browsers only allow the microphone on secure (https) pages. Open https://tilawa.dev directly.",
  ],
} as const;

function showMicError(e: unknown) {
  const reason = (e as { reason?: keyof typeof MIC_HELP }).reason;
  const [title, detail] = (AR ? MIC_HELP_AR : MIC_HELP)[reason && reason in MIC_HELP ? reason : "unavailable"];
  $("mic-error-title").textContent = title;
  $("mic-error-detail").textContent = detail;
  show("mic-error");
}

// Keeps the screen on while reciting. The browser drops the lock when the tab is hidden, so take it again on return.
let wake: WakeLockSentinel | null = null;
async function holdWake() {
  try {
    wake = (await navigator.wakeLock?.request("screen")) ?? null;
  } catch {
    /* unsupported, or refused (battery saver) */
  }
}
document.addEventListener("visibilitychange", () => {
  if (take && document.visibilityState === "visible") void holdWake();
});

// The voice level, 0 to 1, on the page: the dock meter, the bars by the place, and the live mic all follow it.
const voice = new VoiceMonitor();
let voiceState: VoiceInputState = "waiting";
let micLabel = "";
let isLocked = false;
let voiceTimer: number | null = null;
let detachTrack: (() => void) | null = null;

function syncLiveStatus() {
  document.body.dataset.input = voiceState;
  let title: string;
  let detail: string;
  if (voiceState === "muted") {
    title = t("Microphone is muted", "الميكروفون مكتوم");
    detail = micLabel
      ? t(`${micLabel} is muted. Unmute it in your system or browser settings.`, `${micLabel} مكتوم. أزل الكتم من إعدادات الجهاز أو المتصفح.`)
      : t("Unmute your microphone in your system or browser settings.", "أزل كتم الميكروفون من إعدادات الجهاز أو المتصفح.");
  } else if (isLocked) {
    title = t("Following you", "يتابعك");
    detail = t("Recite from anywhere. Audio stays on this device.", "اقرأ من أي موضع. الصوت يبقى على جهازك.");
  } else if (voiceState === "silent") {
    title = t("No sound detected", "لا يصل أي صوت");
    detail = micLabel
      ? t(`Using ${micLabel}. Check that it isn't muted or try another microphone.`, `الميكروفون المختار: ${micLabel}. تأكد أنه غير مكتوم أو جرّب ميكروفونًا آخر.`)
      : t("Check that your microphone isn't muted or another input is selected.", "تأكد أن الميكروفون غير مكتوم أو أنك اخترت الميكروفون الصحيح.");
  } else if (voiceState === "hearing") {
    title = t("Hearing you", "نسمعك");
    detail = t("Keep reciting — finding your place.", "واصل القراءة — جارٍ تحديد موضعك.");
  } else {
    title = t("Listening", "جارٍ الاستماع");
    detail = t("Recite from anywhere. Audio stays on this device.", "اقرأ من أي موضع. الصوت يبقى على جهازك.");
  }
  // Updated only when it changes: the live dock is a status region.
  if ($("live-title").textContent !== title) $("live-title").textContent = title;
  if ($("live-detail").textContent !== detail) $("live-detail").textContent = detail;
}

function setVoiceState(next: VoiceInputState) {
  if (next === voiceState) return;
  voiceState = next;
  syncLiveStatus();
}

function startVoiceMonitor(streamPromise: Promise<MediaStream> | null) {
  stopVoiceMonitor();
  isLocked = false;
  micLabel = "";
  voiceState = voice.start(Date.now());
  syncLiveStatus();
  voiceTimer = window.setInterval(() => setVoiceState(voice.state(Date.now())), 400);
  if (!streamPromise) return;
  let cancelled = false;
  let cleanup: (() => void) | null = null;
  detachTrack = () => {
    cancelled = true;
    cleanup?.();
  };
  void streamPromise.then((stream) => {
    if (cancelled) return;
    const track = stream.getAudioTracks()[0];
    if (!track) return;
    micLabel = track.label.trim();
    const onMute = () => setVoiceState(voice.setMuted(true, Date.now()));
    const onUnmute = () => setVoiceState(voice.setMuted(false, Date.now()));
    track.addEventListener("mute", onMute);
    track.addEventListener("unmute", onUnmute);
    track.addEventListener("ended", onMute);
    cleanup = () => {
      track.removeEventListener("mute", onMute);
      track.removeEventListener("unmute", onUnmute);
      track.removeEventListener("ended", onMute);
    };
    if (track.muted || track.readyState === "ended") onMute();
    else syncLiveStatus();
  }, () => {});
}

function stopVoiceMonitor() {
  if (voiceTimer !== null) {
    clearInterval(voiceTimer);
    voiceTimer = null;
  }
  detachTrack?.();
  detachTrack = null;
  voice.stop();
  voiceState = "waiting";
  isLocked = false;
  micLabel = "";
  document.documentElement.style.setProperty("--level", "0");
  delete document.body.dataset.input;
}

function meter(db: number) {
  const { level, state } = voice.sample(db, Date.now());
  document.documentElement.style.setProperty("--level", String(level));
  setVoiceState(state);
}

// ---------------------------------------------------------------------------------------------------------------
// The recitation display: the current ayah, the current word, and confirmed notes

class RecitationView {
  private shown: string | null = null;
  private spans: HTMLSpanElement[] = [];
  private readonly marks = new Map<string, CheckerEvent>();
  private readonly ayah = $("ayah");
  readonly quran: QuranText;
  /** Set when the take is stopping: no more alerts. */
  quiet = false;
  /** Times the reciter left the declared passage. */
  strays = 0;
  private readonly passage: MemorizationPassage | null;
  /** The last locked word, and whether it was outside the declared passage. */
  private at: WordRef | null = null;
  private away = false;

  constructor(quran: QuranText, passage: MemorizationPassage | null) {
    this.quran = quran;
    this.passage = passage;
    $("place").classList.remove("away");
    this.ayah.replaceChildren();
    delete this.ayah.dataset.ref;
    delete this.ayah.dataset.word;
    $("notes").replaceChildren();
    $("notes-wrap").hidden = true;
    $("place").textContent = passage ? `${this.surahName(passage.surah)} ${passage.surah}:${passage.fromAyah}–${passage.toAyah}` : t("Listening", "جارٍ الاستماع");
    $("hint").textContent = passage ? t("Begin the passage when you're ready.", "ابدأ المقطع متى شئت.") : t("Recite a few words. Tilawa will find your place.", "اقرأ بضع كلمات، وسيعرف تلاوة موضعك.");
    $("hint").hidden = false;
    $("live-title").textContent = t("Listening", "جارٍ الاستماع");
  }

  handle(e: EngineEvent) {
    if (e.type === "position") this.position(e);
    else if (e.type === "checker") this.checker(e);
  }

  private surahName(surah: number) {
    return surahLabel(this.quran.get(ayahKey(surah, 1)), surah);
  }

  private position(e: PositionEvent) {
    const top = e.observed[0];
    if (e.state === "lost") $("hint").textContent = t("Lost your place. Keep reciting and Tilawa will find it again.", "ضاع الموضع. واصل القراءة وسيجده تلاوة من جديد.");
    else if (e.state === "acquiring" && !this.shown) $("hint").textContent = t("Finding your place…", "جارٍ تحديد موضعك…");
    if (e.state === "ambiguous") {
      $("hint").hidden = false;
      $("hint").textContent = t("A few places match. Keep going.", "أكثر من موضع يطابق. واصل القراءة.");
    }
    // Only a locked position moves the display: ambiguous candidates would flicker between ayahs.
    // The field shows them instead: every candidate flashes where it is in the Quran.
    const locked = !!top && e.state === "locked";
    if (isLocked !== locked) {
      isLocked = locked;
      syncLiveStatus();
    }
    // Coming out of a search, the words appear as marks first, then resolve into text (as the field fades).
    if (locked && (!this.shown || this.ayah.classList.contains("adrift"))) {
      this.ayah.classList.add("forming");
      setTimeout(() => this.ayah.classList.replace("forming", "resolving"), 450);
      setTimeout(() => this.ayah.classList.remove("resolving"), 1600);
    }
    this.ayah.classList.toggle("adrift", !locked);
    if (!top || !locked) return void field?.search(e.observed.map((o) => field!.index(o.word.surah, o.word.ayah)));
    field?.lock(field.index(top.word.surah, top.word.ayah));
    $("hint").hidden = true;
    this.place(top.word);
    this.showWord(top.word);
  }

  /**
   * The engine follows a reciter who leaves the declared passage (a deliberate jump) and, in free recitation, one who
   * carries on in another surah, without a checker event for either. Say so here.
   */
  private place(w: WordRef) {
    const from = this.at;
    this.at = w;
    const p = this.passage;
    const name = this.surahName(w.surah);
    if (!p) {
      if (from && changedSurah(this.quran, from, w)) {
        const was = this.surahName(from.surah);
        this.note("moved", `${t("Changed surah", "انتقال إلى سورة أخرى")} · ${w.surah}:${w.ayah}`, t(`It sounds like you moved from ${was} to ${name}.`, `يبدو أنك انتقلت من ${was} إلى ${name}.`));
      }
      return;
    }
    const away = w.surah !== p.surah || w.ayah < p.fromAyah || w.ayah > p.toAyah;
    if (away && !this.away) {
      this.strays++;
      const heard = `${name} ${w.surah}:${w.ayah}`;
      const chosen = `${this.surahName(p.surah)} ${p.surah}:${p.fromAyah}–${p.toAyah}`;
      this.note("stray", `${t("Outside your passage", "خارج المقطع")} · ${w.surah}:${w.ayah}`, t(`This sounds like ${heard}, which isn't in the passage you chose (${chosen}).`, `يبدو أن هذا من ${heard}، وليس من المقطع الذي اخترته (${chosen}).`));
      if (!this.quiet) cue();
    }
    this.away = away;
    $("place").classList.toggle("away", away);
  }

  private showWord(w: WordRef) {
    const key = ayahKey(w.surah, w.ayah);
    const ayah = this.quran.get(key);
    if (!ayah) return;
    if (this.shown !== key) {
      this.shown = key;
      this.spans = ayah.words.map((text, i) => {
        const span = document.createElement("span");
        span.className = "word";
        span.textContent = text;
        span.dataset.index = String(i);
        span.style.setProperty("--i", String(i));
        return span;
      });
      this.ayah.replaceChildren(...this.spans.flatMap((s, i) => (i ? [document.createTextNode(" "), s] : [s])));
      // Long ayahs are set smaller so most of the ayah stays on screen.
      this.ayah.dataset.len = ayah.words.length > 30 ? "l" : ayah.words.length > 12 ? "m" : "s";
      const marker = document.createElement("span");
      marker.className = "ayah-number";
      marker.textContent = `\u06DD${toArabicDigits(w.ayah)}`;
      this.ayah.append(marker);
      this.ayah.dataset.ref = key;
      $("place").textContent = `${surahLabel(ayah, ayah.surah)} ${key}`;
      for (const m of this.marks.values()) this.applyMark(m);
    }
    const at = displayIndex(w.surah, w.ayah, w.word);
    // Keep the current word in view when the ayah is taller than the stage.
    const now = this.spans[at], wrap = this.ayah.parentElement!;
    if (now && wrap.scrollHeight > wrap.clientHeight)
      wrap.scrollTo({ top: now.offsetTop - wrap.clientHeight / 2 + now.offsetHeight / 2, behavior: "smooth" });
    this.spans.forEach((s, i) => {
      s.classList.toggle("said", i < at);
      s.classList.toggle("current", i === at);
    });
    this.ayah.dataset.word = String(w.word);
    mushaf?.follow(w.surah, w.ayah, at);
  }

  private checker(e: CheckerEvent) {
    if (!isShown(e)) return;
    if (e.state === "suspected") {
      // A missed word the reciter has read on past: marked and sounded now, as a word still owed. Its note comes with
      // the confirmation, which waits until two ayahs on.
      if (!e.due || this.marks.has(e.id)) return;
      this.marks.set(e.id, e);
      this.applyMark(e);
      if (!this.quiet) cue();
    } else if (e.state === "confirmed") {
      if (!this.marks.has(e.id) && !this.quiet) cue();
      this.marks.set(e.id, e);
      this.applyMark(e);
      this.addNote(e);
    } else if (this.marks.delete(e.id)) {
      // A self-correction, or a word still owed that was too unclear to judge: take the mark and its note back.
      document.querySelector(`[data-note="${CSS.escape(e.id)}"]`)?.remove();
      this.spanFor(e.location)?.classList.remove("mark");
      mushaf?.mark(e.location.surah, e.location.ayah, displayIndex(e.location.surah, e.location.ayah, e.location.word), false);
      $("notes-wrap").hidden = !$("notes").childElementCount;
    }
  }

  private spanFor(w: WordRef): HTMLSpanElement | undefined {
    if (this.shown !== ayahKey(w.surah, w.ayah)) return undefined;
    return this.spans[displayIndex(w.surah, w.ayah, w.word)];
  }

  private applyMark(e: CheckerEvent) {
    const { surah, ayah, word } = e.location;
    if (isShown(e)) mushaf?.mark(surah, ayah, displayIndex(surah, ayah, word), true);
    const span = this.spanFor(e.location);
    if (!span || !isShown(e)) return;
    span.classList.add("mark");
    span.dataset.mark = e.errorClass;
    span.title = EXPLAIN[e.errorClass].text;
  }

  private addNote(e: CheckerEvent & { errorClass: keyof typeof EXPLAIN }) {
    const { surah, ayah, word } = e.location;
    const text = this.quran.get(ayahKey(surah, ayah))?.words[displayIndex(surah, ayah, word)];
    const li = this.note(e.errorClass, `${EXPLAIN[e.errorClass].label} · ${surah}:${ayah}`, EXPLAIN[e.errorClass].text, text);
    li.dataset.note = e.id;
  }

  private note(cls: string, heading: string, text: string, word?: string): HTMLLIElement {
    const li = document.createElement("li");
    li.className = "note";
    li.dataset.class = cls;
    const head = document.createElement("span");
    head.className = "note-head";
    head.textContent = heading;
    if (word) {
      const ar = document.createElement("span");
      ar.className = "note-word";
      ar.lang = "ar";
      ar.dir = "rtl";
      ar.textContent = word;
      head.append(" ", ar);
    }
    const body = document.createElement("span");
    body.className = "note-text";
    body.textContent = text;
    li.append(head, body);
    $("notes").append(li);
    $("notes-wrap").hidden = false;
    return li;
  }
}

const toArabicDigits = (n: number) => String(n).replace(/\d/g, (d) => "٠١٢٣٤٥٦٧٨٩"[Number(d)]);

// ---------------------------------------------------------------------------------------------------------------
// Declared passage picker

async function fillPassagePicker() {
  const select = $<HTMLSelectElement>("passage-surah");
  if (select.dataset.ready) return;
  try {
    const list = surahList(await loadQuran());
    select.replaceChildren(
      ...list.map((s) => {
        const o = document.createElement("option");
        o.value = String(s.surah);
        o.textContent = `${s.surah}. ${AR ? s.name.replace(/^\S+\s/, "") : s.nameEn}`;
        o.dataset.ayahs = String(s.ayahs);
        return o;
      }),
    );
    select.dataset.ready = "1";
    syncRange();
  } catch {
    select.firstElementChild!.textContent = t("Couldn't load the surah list", "تعذّر تحميل قائمة السور");
  }
}

function syncRange() {
  const select = $<HTMLSelectElement>("passage-surah");
  const max = Number(select.selectedOptions[0]?.dataset.ayahs ?? 286);
  const from = $<HTMLInputElement>("passage-from");
  const to = $<HTMLInputElement>("passage-to");
  from.max = to.max = String(max);
  if (Number(from.value) > max) from.value = "1";
  if (Number(to.value) > max || Number(to.value) < Number(from.value)) to.value = String(Math.min(max, Number(from.value) + 6));
}

$("passage").addEventListener("toggle", () => {
  if (($("passage") as HTMLDetailsElement).open) void fillPassagePicker();
});
$("passage-surah").addEventListener("change", syncRange);
$("passage-from").addEventListener("change", syncRange);
$<HTMLFormElement>("passage-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  const surah = Number($<HTMLSelectElement>("passage-surah").value);
  const fromAyah = Number($<HTMLInputElement>("passage-from").value);
  const toAyah = Number($<HTMLInputElement>("passage-to").value);
  if (!surah || !fromAyah || toAyah < fromAyah) return;
  void start({ surah, fromAyah, toAyah });
});

// ---------------------------------------------------------------------------------------------------------------
// Buttons

const cueToggle = $<HTMLInputElement>("cue-toggle");
cueToggle.checked = cueEnabled();
cueToggle.addEventListener("change", () => {
  setCueEnabled(cueToggle.checked);
  armCue(); // switched on mid-take: this change is the gesture that unlocks audio
});

$("btn-start").addEventListener("click", () => void start());
$("btn-again").addEventListener("click", () => void start());
$("btn-retry-load").addEventListener("click", () => void start());
$("btn-retry-mic").addEventListener("click", () => void start());
$("btn-stop").addEventListener("click", () => void stop());
$("btn-cancel").addEventListener("click", () => loadAbort?.abort());
window.addEventListener("pagehide", () => void take?.mic?.stop());

// ---------------------------------------------------------------------------------------------------------------
// Below the hero

$("btn-copy").addEventListener("click", () => {
  void navigator.clipboard.writeText($("install-cmd").textContent ?? "").then(() => {
    $("btn-copy").textContent = t("Copied", "تم النسخ");
    setTimeout(() => ($("btn-copy").textContent = t("Copy", "نسخ")), 1600);
  });
});

/** The three latest posts, from the blog's RSS feed. The section stays hidden if there's nothing to show. */
async function loadBlog() {
  const res = await fetch("/blog/rss.xml");
  if (!res.ok) return;
  const items = [...new DOMParser().parseFromString(await res.text(), "application/xml").querySelectorAll("item")].slice(0, 3);
  if (!items.length) return;
  $("blog-list").replaceChildren(
    ...items.map((item) => {
      const get = (tag: string) => item.querySelector(tag)?.textContent?.trim() ?? "";
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = new URL(get("link"), location.href).pathname; // same-origin path, whatever host the feed names
      const date = new Date(get("pubDate"));
      if (!Number.isNaN(date.getTime())) {
        const time = document.createElement("time");
        time.dateTime = date.toISOString();
        time.textContent = date.toLocaleDateString(AR ? "ar" : "en-GB", { year: "numeric", month: "long", day: "numeric" });
        a.append(time);
      }
      const title = document.createElement("strong");
      title.textContent = get("title");
      const excerpt = document.createElement("span");
      excerpt.textContent = get("description");
      a.append(title, excerpt);
      li.append(a);
      return li;
    }),
  );
  $("blog").hidden = false;
}
// Below the fold, once the hero has had its turn.
const below = () => { startIllustrations(); void loadBlog().catch(() => {}); };
void hero.finally(() => ("requestIdleCallback" in window ? requestIdleCallback(below, { timeout: 2000 }) : setTimeout(below, 300)));

show("idle");

if (APP) {
  document.documentElement.classList.add("bundled");
  // Frees the model copy that app builds before this one kept in Cache Storage.
  void globalThis.caches?.delete("tilawa-models").catch(() => {});
  void loadTilawa().catch(() => {});
  void loadQuran().catch(() => {});
}
