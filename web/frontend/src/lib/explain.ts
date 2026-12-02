import type { CheckerEvent, MemorizationErrorClass } from "@tilawa/core";
import { t } from "../i18n";

/** Plain-language wording for the four memorization classes V1 checks. Other classes aren't shown. */
export const EXPLAIN: Record<MemorizationErrorClass, { label: string; text: string }> = {
  wrong_word: { label: t("Different word", "كلمة مختلفة"), text: t("It sounded like a different word here.", "بدت الكلمة هنا مختلفة.") },
  omitted_word: { label: t("Missed word", "كلمة ناقصة"), text: t("This word seems to have been left out.", "يبدو أن هذه الكلمة سقطت.") },
  added_word: { label: t("Extra word", "كلمة زائدة"), text: t("An extra word seems to have been added here.", "يبدو أن كلمة زيدت هنا.") },
  skipped_passage: { label: t("Skipped part", "مقطع متخطّى"), text: t("Part of the passage seems to have been skipped from here.", "يبدو أن جزءًا من المقطع تُخطّي من هنا.") },
};

export const isShown = (e: CheckerEvent): e is CheckerEvent & { errorClass: MemorizationErrorClass } =>
  e.errorClass in EXPLAIN;
