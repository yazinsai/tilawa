/** Builds a widget's UI into the `.tw-mount` element it is given. */
export type WidgetMount = (container: HTMLElement) => void;

type Attr = string | number | boolean | null | undefined;
type Attrs = { [name: string]: Attr | ((event: Event) => void) };
type Child = Node | string | number | null | undefined | false;

/**
 * `el("button", { class: "tw-pill", "aria-pressed": false, onclick: pick }, "Daily")`. Strings become text nodes, never
 * markup. `on*` functions become listeners; `aria-*` booleans serialize to `"true"`/`"false"`; other `true` values set
 * an empty attribute; `false`, null and undefined skip it.
 */
export function el<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Attrs = {}, ...children: Child[]): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (typeof value === "function") node.addEventListener(name.slice(2).toLowerCase(), value);
    else if (typeof value === "boolean" && name.startsWith("aria-")) node.setAttribute(name, String(value));
    else if (value === true) node.setAttribute(name, "");
    else if (value !== false && value != null) node.setAttribute(name, String(value));
  }
  node.append(...children.filter((c): c is Node | string | number => c != null && c !== false).map((c) => (typeof c === "number" ? String(c) : c)));
  return node;
}

export const text = (s: string | number): Text => document.createTextNode(String(s));

export const clear = (node: Element): void => node.replaceChildren();

export const formatNumber = (n: number, options?: Intl.NumberFormatOptions): string => new Intl.NumberFormat("en", options).format(n);

export const clamp = (n: number, min: number, max: number): number => Math.min(max, Math.max(min, n));
