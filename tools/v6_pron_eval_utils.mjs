/**
 * Shared site-exact, category-exact pronunciation evaluation utilities for Tilawa v5 & v6.
 *
 * Guarantees identical address normalization, judge audibility indexing, and expected-class
 * mapping across exact shipped v5 (`tools/v6_replay_v5_dev.mjs`) and v6 (`tools/v6_eval_dev_integrated.mjs`).
 */

export function wordKey(w) {
  if (!w || typeof w !== 'object') return null;
  if (w.surah == null || w.ayah == null || w.word == null) return null;
  return `${Number(w.surah)}:${Number(w.ayah)}:${Number(w.word)}`;
}

/**
 * Normalize target site address across pron-ff, madd-recall, final-harakah, and parallel-passage schemas.
 * Handles BOTH `{ site: { surah, ayah, word } }` AND `{ site: { word: { surah, ayah, word } } }`.
 */
export function normalizeSite(c) {
  if (!c || typeof c !== 'object') return null;
  let candidate = null;
  if (c.site && typeof c.site === 'object') {
    if (c.site.word && typeof c.site.word === 'object' && c.site.word.surah != null) {
      candidate = c.site.word;
    } else if (c.site.surah != null && c.site.ayah != null && c.site.word != null) {
      candidate = c.site;
    }
  }
  if (!candidate && c.word && typeof c.word === 'object' && c.word.surah != null) {
    candidate = c.word;
  }
  if (!candidate) return null;
  const surah = Number(candidate.surah);
  const ayah = Number(candidate.ayah);
  const word = Number(candidate.word);
  if (!Number.isFinite(surah) || !Number.isFinite(ayah) || !Number.isFinite(word)) return null;
  return { surah, ayah, word };
}

/**
 * Index `final-harakah-v1/judge.json` (`{ model, pairs: [{ pairId, controlHearsWritten, hearsSwap, ... }] }`).
 */
export function buildJudgeIndex(judgeDoc) {
  const byPair = new Map();
  if (!judgeDoc || typeof judgeDoc !== 'object') return byPair;
  if (Array.isArray(judgeDoc.pairs)) {
    for (const row of judgeDoc.pairs) {
      if (row && row.pairId) byPair.set(String(row.pairId), row);
    }
  } else if (judgeDoc.cases && typeof judgeDoc.cases === 'object') {
    for (const [k, v] of Object.entries(judgeDoc.cases)) byPair.set(String(k), v);
  }
  return byPair;
}

export function lookupJudge(judgeIndex, c) {
  if (!judgeIndex || judgeIndex.size === 0 || !c) return { audible: null, hearsSwap: null };
  const pid = c.pairId || (typeof c.id === 'string' ? c.id.replace(/\.[ec]$/, '') : null);
  const row = (pid && judgeIndex.get(String(pid))) || (c.id && judgeIndex.get(String(c.id))) || null;
  if (!row) return { audible: null, hearsSwap: null };
  if (typeof row.audible === 'boolean') {
    return { audible: row.audible, hearsSwap: Boolean(row.hearsSwap ?? row.audible) };
  }
  const hearsSwap = Boolean(row.hearsSwap);
  const audible = Boolean(row.controlHearsWritten && row.hearsSwap);
  return { audible, hearsSwap };
}

/**
 * Canonical expected error classes for strict exact-category matching (NO cross-class credit).
 */
export function expectedErrorClasses(kind, c) {
  if (c && Array.isArray(c.expectedClasses) && c.expectedClasses.length) {
    return c.expectedClasses.map(String);
  }
  if (c && typeof c.expectedClass === 'string' && c.expectedClass) {
    return [c.expectedClass];
  }
  const sub = String(c?.subtype || '').toLowerCase();
  if (kind === 'madd-recall' || sub.includes('madd') || sub.startsWith('shortened:') || sub.startsWith('overheld:')) {
    return ['madd_natural', 'vowel_length', 'long_vowel'];
  }
  if (kind === 'final-harakah' || sub.startsWith('swap:') || sub.includes('harakah') || sub.includes('vowel')) {
    return ['short_vowel'];
  }
  if (sub.includes('shadda')) return ['missing_shadda', 'shadda'];
  if (sub.includes('ghunna')) return ['ghunna'];
  if (sub.includes('qalqalah')) return ['qalqalah'];
  if (sub.includes('tafkheem') || sub.includes('heavy') || sub.includes('light')) return ['tafkheem'];
  if (sub.includes('letter') || sub.includes('consonant') || sub.includes('makharij')) return ['consonant_*', 'makharij'];
  return [];
}

export function classMatchesExpected(observedClass, expectedList) {
  if (!expectedList || expectedList.length === 0) return false;
  for (const pat of expectedList) {
    if (pat === observedClass) return true;
    if (pat.endsWith('*') && observedClass.startsWith(pat.slice(0, -1))) return true;
  }
  return false;
}
