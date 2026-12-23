import type { CheckerEvent, ErrorClass } from "@tilawa/core";
import { t } from "../i18n";

/** Plain-language wording for memorization, pronunciation, and tajweed findings. */
export const EXPLAIN: Record<ErrorClass, { label: string; text: string }> = {
  wrong_word: { label: t("Different word", "كلمة مختلفة"), text: t("It sounded like a different word here.", "بدت الكلمة هنا مختلفة.") },
  omitted_word: { label: t("Missed word", "كلمة ناقصة"), text: t("This word seems to have been left out.", "يبدو أن هذه الكلمة سقطت.") },
  added_word: { label: t("Extra word", "كلمة زائدة"), text: t("An extra word seems to have been added here.", "يبدو أن كلمة زيدت هنا.") },
  skipped_passage: { label: t("Skipped part", "مقطع متخطّى"), text: t("Part of the passage seems to have been skipped from here.", "يبدو أن جزءًا من المقطع تُخطّي من هنا.") },
  short_vowel: { label: t("Vowel (Harakah)", "حركة"), text: t("A short vowel sounded different on this word.", "بدت إحدى الحركات مختلفة في هذه الكلمة.") },
  long_vowel: { label: t("Long vowel", "حرف مد"), text: t("A long vowel sounded different on this word.", "بدا حرف المد مختلفًا في هذه الكلمة.") },
  vowel_length: { label: t("Vowel length", "طول الحركة"), text: t("A short or long vowel length sounded off here.", "بدا طول الحركة أو المد مختلفًا هنا.") },
  consonant_h_ha: { label: t("Letter (ح / ه)", "مخرج (ح / ه)"), text: t("Check the pronunciation between ح and ه.", "راجع النطق بين ح و ه.") },
  consonant_ain_hamza: { label: t("Letter (ع / ء)", "مخرج (ع / ء)"), text: t("Check the pronunciation between ع and ء.", "راجع النطق بين ع و ء.") },
  consonant_sad_sin: { label: t("Letter (ص / س)", "مخرج (ص / س)"), text: t("Check the pronunciation between ص and س.", "راجع النطق بين ص و س.") },
  consonant_dad_dal: { label: t("Letter (ض / د)", "مخرج (ض / د)"), text: t("Check the pronunciation between ض and د.", "راجع النطق بين ض و د.") },
  consonant_ta_ta: { label: t("Letter (ط / ت)", "مخرج (ط / ت)"), text: t("Check the pronunciation between ط and ت.", "راجع النطق بين ط و ت.") },
  consonant_qaf_kaf: { label: t("Letter (ق / ك)", "مخرج (ق / ك)"), text: t("Check the pronunciation between ق and ك.", "راجع النطق بين ق و ك.") },
  consonant_dhal_zay: { label: t("Letter (ذ / ز / د)", "مخرج (ذ / ز / د)"), text: t("Check the pronunciation of ذ / ز / د.", "راجع النطق بين ذ و ز و د.") },
  consonant_tha_sin: { label: t("Letter (ث / س / ت)", "مخرج (ث / س / ت)"), text: t("Check the pronunciation of ث / س / ت.", "راجع النطق بين ث و س و ت.") },
  consonant_zha_dhal: { label: t("Letter (ظ / ذ / ض)", "مخرج (ظ / ذ / ض)"), text: t("Check the pronunciation of ظ / ذ / ض.", "راجع النطق بين ظ و ذ و ض.") },
  consonant_kha_ha: { label: t("Letter (خ / ح / غ)", "مخرج (خ / ح / غ)"), text: t("Check the pronunciation of خ / ح / غ.", "راجع النطق بين خ و ح و غ.") },
  consonant_shin_sin: { label: t("Letter (ش / س)", "مخرج (ش / س)"), text: t("Check the pronunciation between ش and س.", "راجع النطق بين ش و س.") },
  consonant_other: { label: t("Different consonant", "حرف مختلف"), text: t("A consonant sounded different in this word.", "بدا أحد حروف هذه الكلمة مختلفًا.") },
  missing_shadda: { label: t("Shadda", "شدّة"), text: t("A doubled letter (shadda) sounded shortened here.", "بدت الشدّة مخففة في هذه الكلمة.") },
  madd_natural: { label: t("Madd", "مد"), text: t("This stretch (madd) sounded shorter than required.", "بدا المد أقصر من المقدار المطلوب.") },
  tafkheem: { label: t("Tafkheem", "تفخيم / ترقيق"), text: t("Check the heaviness or lightness of ر / ل here.", "راجع تفخيم أو ترقيق الراء أو اللام هنا.") },
  ghunna: { label: t("Ghunna", "غنة"), text: t("Hold the nasal sound (ghunna) a little longer here.", "أطل الغنة قليلًا في هذا الموضع.") },
  qalqalah: { label: t("Qalqalah", "قلقلة"), text: t("Give the bouncing stop (qalqalah) a clearer release.", "أظهر القلقلة بشكل أوضح هنا.") },
};

export const isShown = (e: CheckerEvent): e is CheckerEvent & { errorClass: ErrorClass } =>
  e.errorClass in EXPLAIN;

export function noteText(e: Pick<CheckerEvent, "expected" | "observed" | "madd"> & { errorClass: ErrorClass }): string {
  if (e.errorClass === "madd_natural" && e.madd) {
    const { direction, expected: { min, max } } = e.madd;
    // The held count is an estimate. Give the target for the next attempt.
    const short = direction === "short";
    const count = short ? min : max;
    const limit = min === max ? "" : short ? "at least " : "at most ";
    const arLimit = min === max ? "" : short ? " على الأقل" : " على الأكثر";
    const arCount = count === 2 ? "حركتين" : `${count} حركات`;
    return t(
      `This madd sounded too ${short ? "short" : "long"}. Hold it for ${limit}${count} counts.`,
      `بدا المد ${short ? "قصيرًا" : "طويلًا"}. مدّه ${arCount}${arLimit}.`,
    );
  }
  if (e.errorClass === "short_vowel" && e.expected && e.observed && e.expected.length === e.observed.length + 1) {
    return t("A short vowel inside this word sounded missing.", "يبدو أن حركةً سقطت في وسط هذه الكلمة.");
  }
  return EXPLAIN[e.errorClass].text;
}
