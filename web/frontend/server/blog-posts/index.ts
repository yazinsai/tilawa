import { post as onlineHifzPrograms } from "./5-online-hifz-programs-that-actually-build-retention.js";
import { post as learnQuranApps } from "./7-best-learn-quran-apps-compared-tajweed-hifz.js";
import { post as memorizationApps } from "./7-best-quran-memorization-apps-compared-retention.js";
import { post as howLongMemorize } from "./how-long-does-it-take-memorize-quran-find-your-pace.js";
import { post as howReadQuran } from "./how-read-quran-5-simple-steps.js";
import { post as howReciteFluently } from "./how-recite-quran-fluently-5-simple-steps.js";
import { post as tilawaV5, arabic as tilawaV5Arabic } from "./tilawa-v5.js";
import { post as tilawaV2 } from "./tilawa-v2.js";
import { post as whatIsHifz } from "./what-hifz-how-know-if-youre-ready-start.js";
import type { LocalArticle } from "./types.js";

const ALL_POSTS: readonly LocalArticle[] = [
  learnQuranApps,
  howLongMemorize,
  onlineHifzPrograms,
  whatIsHifz,
  howReadQuran,
  memorizationApps,
  howReciteFluently,
  tilawaV2,
  tilawaV5,
  tilawaV5Arabic,
];

/** Curated posts by slug. A slug here overrides RankFirst's article of the same slug. */
export const LOCAL_POSTS: ReadonlyMap<string, LocalArticle> = new Map(ALL_POSTS.map((p) => [p.slug, p]));
