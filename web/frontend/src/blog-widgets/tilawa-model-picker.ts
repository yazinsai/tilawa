import { el, type WidgetMount } from "./dom.js";

type Tier = "lite" | "full";
type Priority = "auto" | Tier;
/** Text with inline code and link runs. */
type Line = (string | { code: string } | { href: string; text: string })[];

/** Sizes and speeds from the release; accuracy is the share of sounds wrong on held-out clips (lower is better). */
const TIERS: Record<Tier, { name: string; size: string; params: string; speed: string; perMinute: string; phone: string; learner: string }> = {
  lite: { name: "Lite", size: "25 MB", params: "22M", speed: "28–32×", perMinute: "about 2 s", phone: "3.92%", learner: "3.38%" },
  full: { name: "Full", size: "68 MB", params: "65M", speed: "19–24×", perMinute: "about 3 s", phone: "4.41%", learner: "3.00%" },
};

const AUTO = { code: 'tier: "auto"' };

/** Entry point, install line, what `tier: "auto"` loads there, and the session code that follows `createTilawa`. */
type Platform = { label: string; entry: string; ort: string; auto: Tier; why: Line; imports: string; body: string };

const BROWSER_BODY = `const session = tilawa.startFreeRecitation();
session.subscribe((e) => {
  if (e.type === "position" && e.observed[0]) highlight(e.observed[0].word); // { surah, ayah, word }
  if (e.type === "checker" && e.state === "confirmed") mark(e.location, e.errorClass);
});

const mic = await tilawa.listen(session); // needs https or localhost
// …
await mic.stop();
console.log(session.mistakes());`;

const PLATFORMS: Platform[] = [
  {
    label: "Web browser",
    entry: "@tilawa/core/web",
    ort: "onnxruntime-web",
    auto: "full",
    why: [AUTO, " is the default. It loads Full on desktops and laptops, and Lite on phones, tablets and any device reporting under 4 GB of memory."],
    imports: "createTilawa",
    body: BROWSER_BODY,
  },
  {
    label: "iPhone & iPad",
    entry: "@tilawa/core/web",
    ort: "onnxruntime-web",
    auto: "lite",
    why: ["In Safari on iPhone and iPad, ", AUTO, " always loads Lite. It's the smaller download and the more accurate model on phone audio. Building a native app? The React Native entry covers iOS too."],
    imports: "createTilawa",
    body: BROWSER_BODY,
  },
  {
    label: "Android / React Native",
    entry: "@tilawa/core/react-native",
    ort: "onnxruntime-react-native",
    auto: "lite",
    why: ["On React Native, ", AUTO, " always loads Lite. This entry is experimental and not yet validated on devices, and ", { code: "onnxruntime-react-native" }, " 1.24.3 needs ", { href: "https://github.com/yazinsai/tilawa/blob/main/docs/support.md#building-onnxruntime-react-native-1243", text: "four build fixes" }, "."],
    imports: "createTilawa",
    body: `const session = tilawa.startFreeRecitation();
session.subscribe((e) => {
  if (e.type === "checker" && e.state === "confirmed") mark(e.location, e.errorClass);
});

// There's no microphone helper on React Native: push PCM from your own recorder.
session.pushAudio(samples, sampleRate);`,
  },
  {
    label: "Node.js",
    entry: "@tilawa/core/node",
    ort: "onnxruntime-node",
    auto: "full",
    why: ["In Node, ", AUTO, " loads Full. The model is cached in ", { code: "~/.cache/tilawa" }, " after the first download, and the Quran reference ships in the package."],
    imports: "createTilawa, readWav",
    body: `const session = tilawa.startMemorization({ surah: 1, fromAyah: 1, toAyah: 7 });
session.subscribe((e) => {
  if (e.type === "checker" && e.state === "confirmed") console.log(e.errorClass, e.location);
});

const { samples, sampleRate } = await readWav("take.wav");
for (let i = 0; i < samples.length; i += 4800) session.pushAudio(samples.subarray(i, i + 4800), sampleRate);
await session.end();
console.log(session.mistakes());
await tilawa.dispose();`,
  },
];

const PRIORITIES: { id: Priority; label: string }[] = [
  { id: "auto", label: "Automatic (recommended)" },
  { id: "lite", label: "Smallest download (Lite)" },
  { id: "full", label: "Highest learner accuracy (Full)" },
];

const CHOSEN: Record<Tier, Line> = {
  lite: ["Lite is the 25 MB model, and the more accurate of the two on everyday phone recordings (3.92% of sounds wrong against 4.41% for Full). It learned from both the teacher and Full."],
  full: ["Full is the 68 MB model. It's a little better on learners (3.00% of sounds wrong against 3.38% for Lite) and catches a few more planted mistakes (94% against 89% on unseen reciters)."],
};

const line = (parts: Line) => parts.map((p) => (typeof p === "string" ? p : "code" in p ? el("code", {}, p.code) : el("a", { href: p.href }, p.text)));

function codeBlock(): { box: HTMLElement; set: (text: string) => void } {
  const code = el("code");
  let timer: number | undefined;
  const copy = el("button", { class: "tw-copy", type: "button" }, "Copy");
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(code.textContent ?? "");
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Copy failed";
    }
    window.clearTimeout(timer);
    timer = window.setTimeout(() => (copy.textContent = "Copy"), 1600);
  });
  return { box: el("div", { class: "tw-code" }, copy, el("pre", {}, code)), set: (text) => (code.textContent = text) };
}

export const mount: WidgetMount = (container) => {
  let platform = PLATFORMS[0];
  let priority: Priority = "auto";

  const stat = (label: string) => {
    const num = el("span", { class: "tw-stat-num" });
    const sub = el("span", { class: "tw-stat-label" });
    return { box: el("div", { class: "tw-stat" }, el("span", { class: "tw-stat-label" }, label), num, sub), num, sub };
  };
  const model = stat("Recommended model");
  const speed = stat("Speed on one CPU thread");
  const accuracy = stat("Held-out sounds wrong");
  const callout = el("div", { class: "tw-callout" });
  const install = codeBlock();
  const usage = codeBlock();

  const group = <T,>(label: string, items: { label: string; value: T }[], isOn: (v: T) => boolean, choose: (v: T) => void) => {
    const buttons = items.map((it) => el("button", { class: "tw-pill", type: "button", "aria-pressed": isOn(it.value), onclick: () => (choose(it.value), sync()) }, it.label));
    const sync = () => buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(isOn(items[i].value))));
    return el("div", { class: "tw-field" }, el("span", { class: "tw-label" }, label), el("div", { class: "tw-pills", role: "group", "aria-label": label }, ...buttons));
  };

  function render() {
    const tier = priority === "auto" ? platform.auto : priority;
    const t = TIERS[tier];
    model.num.textContent = t.name;
    model.sub.textContent = `${t.size} download, ${t.params} parameters` + (priority === "auto" && platform.label === "Web browser" ? ". Lite on phones and tablets." : "");
    speed.num.textContent = t.speed;
    speed.sub.textContent = `real time on a laptop, ${t.perMinute} per minute of recitation`;
    accuracy.num.textContent = t.phone;
    accuracy.sub.textContent = `on everyday phone clips, ${t.learner} on learner clips`;
    callout.replaceChildren(el("div", {}, ...line(priority === "auto" ? platform.why : CHOSEN[tier]))); // one block: the callout is a grid
    install.set(`npm i @tilawa/core ${platform.ort}`);
    usage.set(`import { ${platform.imports} } from "${platform.entry}";

const tilawa = await createTilawa({ tier: "${priority}" });

${platform.body}`);
  }

  container.append(
    el(
      "div",
      { class: "tw-body" },
      el(
        "div",
        { class: "tw-controls" },
        group("Where does your app run?", PLATFORMS.map((p) => ({ label: p.label, value: p })), (p) => p === platform, (p) => ((platform = p), render())),
        group("What matters most?", PRIORITIES.map((p) => ({ label: p.label, value: p.id })), (id) => id === priority, (id) => ((priority = id), render())),
      ),
      el("div", { "aria-live": "polite", class: "tw-controls" }, el("div", { class: "tw-grid-3" }, model.box, speed.box, accuracy.box), callout),
      el("div", { class: "tw-label" }, "Install"),
      install.box,
      el("div", { class: "tw-label" }, "Start a session"),
      usage.box,
      el("div", { class: "tw-note" }, "Speeds were measured on laptops; phones are next. Accuracy is the share of sounds wrong on recordings the models never trained on, so lower is better."),
    ),
  );
  render();
};
