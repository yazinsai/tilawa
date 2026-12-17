/** Every interactive widget a post can embed with a `:::widget <id>` line. The client registry mounts these by id. */
export const WIDGET_IDS = [
  "hifz-pace-calculator",
  "hifz-readiness-check",
  "arabic-letters-explorer",
  "vowel-timing-trainer",
  "hifz-program-matcher",
  "quran-app-finder",
  "hifz-stack-builder",
  "v5-results",
  "v5-results-ar",
  "tilawa-tracker-demo",
  "tilawa-model-picker",
] as const;

export type WidgetId = (typeof WIDGET_IDS)[number];

/** A post written in this repo. It replaces the RankFirst article with the same slug. */
export type LocalArticle = {
  slug: string;
  lang?: "en" | "ar";
  alternateSlug?: string;
  headline: string;
  excerpt: string;
  coverImage: string | null;
  publishedAt: string;
  updatedAt: string;
  keyword: string | null;
  content: string;
};

/** Words a reader reads: widget lines and fenced code don't count. */
export function wordCount(md: string): number {
  const prose = md.replace(/^(```|~~~)[^\n]*\n[\s\S]*?^\1[^\n]*$/gm, " ").replace(/^\s*:::widget\b.*$/gm, " ");
  return prose.split(/\s+/).filter((w) => /[\p{L}\p{N}]/u.test(w)).length;
}
