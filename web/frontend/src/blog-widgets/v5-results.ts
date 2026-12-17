import { el, type WidgetMount } from "./dom";

const results = [
  ["Final vowel", "حركة الآخر", 83.8, 100],
  ["Internal vowel", "حركة وسط الكلمة", 96.2, 99.1],
  ["Long vowel", "تبديل حرف المد", 89.7, 95.2],
  ["Vowel length", "طول الحركة", 83.7, 91.3],
  ["Letter swap", "إبدال الحروف", 58.8, 89.8],
  ["Heavy r / l", "تفخيم الراء واللام", 92.8, 99.7],
  ["Ghunna", "الغنة", 79.4, 97.9],
  ["Shadda", "الشدّة", 82.3, 97.3],
  ["Qalqalah", "القلقلة", 61.4, 80.6],
] as const;

export const mount: WidgetMount = (container) => {
  const ar = container.closest("[data-widget]")?.getAttribute("data-widget") === "v5-results-ar";
  const bars = el("div", { class: "tw-bars", "aria-live": "polite" });
  const buttons = (ar ? ["الهاتف", "الاستوديو"] : ["Phone", "Studio"]).map((label, i) =>
    el("button", { type: "button", class: "tw-pill", onclick: () => select(i) }, label),
  );

  function select(index: number) {
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(index === i)));
    bars.replaceChildren(...results.map(([en, arabic, phone, studio]) => {
      const value = index === 0 ? phone : studio;
      return el("div", { class: "tw-bar-row" },
        el("span", {}, ar ? arabic : en),
        el("div", { class: "tw-bar-track" }, el("div", { class: "tw-bar-fill", style: `width:${value}%` })),
        el("bdi", { dir: "ltr" }, value + "%"));
    }));
  }
  select(0);
  container.append(el("div", { class: "tw-body" }, el("div", { class: "tw-pills" }, ...buttons), bars));
};
