import type { WidgetId } from "../../server/blog-posts/types";
import type { WidgetMount } from "./dom";

/** /blog/widgets.js: fills each server-rendered `[data-widget]` frame with its interactive UI. */
const REGISTRY: Partial<Record<WidgetId, WidgetMount>> = {};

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
    }
  }
  return mounted;
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", () => mountAll());
  else mountAll();
}
