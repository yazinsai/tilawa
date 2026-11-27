/** The page's language comes from its <html lang>: / is English, /ar/ is Arabic. Strings sit beside their use. */
export const AR = document.documentElement.lang === "ar";
export const t = (en: string, ar: string) => (AR ? ar : en);
