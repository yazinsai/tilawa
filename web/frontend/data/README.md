# Transliteration data

`english-wbw-transliteration.db` is the English transliteration shown under each recited word on the demo.

- Source: Tarteel's Quranic Universal Library, "English wbw transliteration", https://qul.tarteel.ai/resources/transliteration
- Downloaded: 1 December 2026
- Rows: 77,428 (one per word, 6,236 ayahs, 114 surahs), table `word_transliteration(surah_number, ayah_number, word_number, text)`. `word_number` is text, so the server sorts it as a number.
- The file is kept exactly as QUL ships it. Fixes live in `server/transliteration.ts`.

## Updating it

1. Download the new SQLite file from the QUL page for "English wbw transliteration".
2. Replace `web/frontend/data/english-wbw-transliteration.db` with it.
3. Run `npx vitest run` in `web/frontend`. The alignment test checks every ayah, and a second test fails when a correction is no longer needed.
4. If a test names an ayah, add or remove its correction in the corrections table.
5. Update the download date above, and commit.
