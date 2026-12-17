import type { WidgetId } from "../../server/blog-posts/types";
import { mount as arabicLettersExplorer } from "./arabic-letters-explorer";
import type { WidgetMount } from "./dom";
import { mount as hifzPaceCalculator } from "./hifz-pace-calculator";
import { mount as hifzProgramMatcher } from "./hifz-program-matcher";
import { mount as hifzReadinessCheck } from "./hifz-readiness-check";
import { mount as hifzStackBuilder } from "./hifz-stack-builder";
import { mount as quranAppFinder } from "./quran-app-finder";
import { mount as tilawaModelPicker } from "./tilawa-model-picker";
import { mount as tilawaTrackerDemo } from "./tilawa-tracker-demo";
import { mount as v5Results } from "./v5-results";
import { mount as vowelTimingTrainer } from "./vowel-timing-trainer";

/** /blog/widgets.js: fills each server-rendered `[data-widget]` frame with its interactive UI. */
export const REGISTRY: Record<WidgetId, WidgetMount> = {
  "hifz-pace-calculator": hifzPaceCalculator,
  "hifz-readiness-check": hifzReadinessCheck,
  "arabic-letters-explorer": arabicLettersExplorer,
  "vowel-timing-trainer": vowelTimingTrainer,
  "hifz-program-matcher": hifzProgramMatcher,
  "quran-app-finder": quranAppFinder,
  "hifz-stack-builder": hifzStackBuilder,
  "tilawa-tracker-demo": tilawaTrackerDemo,
  "v5-results": v5Results,
  "v5-results-ar": v5Results,
  "tilawa-model-picker": tilawaModelPicker,
};

/** Mounts every registered widget under `root` once; returns how many it mounted this call. */
export function mountAll(root: ParentNode = document): number {
  let mounted = 0;
  for (const frame of root.querySelectorAll<HTMLElement>("[data-widget]")) {
    const mount = REGISTRY[frame.dataset.widget as WidgetId];
    const target = frame.querySelector<HTMLElement>(".tw-mount");
    if (!mount || !target || frame.dataset.mounted) continue;
    frame.dataset.mounted = "1";
    try {
      mount(target);
      mounted++;
    } catch (err) {
      console.error(`widget ${frame.dataset.widget} failed`, err); // one broken widget leaves the rest working
      const note = document.createElement("p");
      note.className = "tw-note";
      note.style.padding = "16px 22px";
      note.textContent = "This interactive tool could not load in your browser.";
      target.replaceChildren(note);
    }
  }
  return mounted;
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => mountAll());
  else mountAll();
}
