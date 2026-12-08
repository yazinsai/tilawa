import type { LocalArticle } from "./types.js";

/** Curated posts by slug. A slug here overrides RankFirst's article of the same slug. */
export const LOCAL_POSTS: ReadonlyMap<string, LocalArticle> = new Map<string, LocalArticle>([]);
