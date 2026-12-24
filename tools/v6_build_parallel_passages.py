"""Build Tilawa v6's untouched, zero-splice Parallel Quran Passage Exam catalog.

Mines `packages/core/assets/ref-v6-45.json` for natural Quranic parallel passages where
surrounding words are identical on both sides and the middle word differs in one isolated
way (short vowel, letter swap incl. ف/و, madd/vowel length, pure non-nasal shadda,
heavy/light ر/ل, wrong word, or omitted/added word), PLUS matched-null controls (identical
word + identical holds in a different verse) to guard against context-shortcut cheating.

Each pair defines a 4-way untouched-audio test when paired with held-out reciter audio:
  1. Recording A against Passage A -> PASS (no warning on target)
  2. Recording B against Passage B -> PASS (no warning on target)
  3. Recording A against Passage B -> FLAG exact target site + exact category
  4. Recording B against Passage A -> FLAG exact reverse target site + exact category

Usage:
    python3 tools/v6_build_parallel_passages.py --out .scratch/v6/parallel-passages-catalog.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

SHORT_VOWELS = frozenset({"a", "i", "u"})
LONG_VOWELS = frozenset({"ā", "ī", "ū"})
SHORT_TO_LONG = {"a": "ā", "i": "ī", "u": "ū"}
LONG_TO_SHORT = {"ā": "a", "ī": "i", "ū": "u"}
RL_PAIRS = frozenset({("ر", "ʀ"), ("ʀ", "ر"), ("ل", "ɫ"), ("ɫ", "ل")})
NON_CONSONANTS = SHORT_VOWELS | LONG_VOWELS | frozenset({"§"})


def _load_ayah_words(ref_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(ref_path.read_text("utf-8"))
    ayahs = []
    for ay in raw["ayahs"]:
        s, a = int(ay["s"]), int(ay["a"])
        w_texts = ay["w"]
        p = ay["p"]
        o = ay["o"]
        holds = ay["holds"]
        words = []
        n = len(w_texts)
        for wi in range(n):
            st = o[wi]
            en = o[wi + 1] if wi + 1 < n else len(p)
            words.append({
                "surah": s,
                "ayah": a,
                "word": wi + 1,  # 1-based canonical Quran word number
                "text": w_texts[wi],
                "p": p[st:en],
                "gem": holds["gem"][st:en],
                "nasal": holds["nasal"][st:en],
                "madd": holds["madd"][st:en],
                "qal": holds["qalqalah_ctx"][st:en],
                "taf": holds["tafkheem_ctx"][st:en],
            })
        ayahs.append({"surah": s, "ayah": a, "words": words})
    return ayahs


def _classify_word_diff(wa: dict[str, Any], wb: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    pa, pb = wa["p"], wb["p"]
    if pa == pb:
        # Check pure shadda contrast (gem differs at 1 pos, zero nasal/madd/qal/taf diff)
        if wa["nasal"] == wb["nasal"] and wa["madd"] == wb["madd"] and wa["qal"] == wb["qal"] and wa["taf"] == wb["taf"]:
            gdiffs = [i for i, (x, y) in enumerate(zip(wa["gem"], wb["gem"])) if x != y]
            if len(gdiffs) == 1:
                idx = gdiffs[0]
                return "shadda", {"pos": idx, "a": wa["gem"][idx], "b": wb["gem"][idx], "token": pa[idx]}
            if len(gdiffs) == 0:
                return "identical", {}
        # Check pure madd-hold class diff
        if wa["gem"] == wb["gem"] and wa["nasal"] == wb["nasal"] and wa["qal"] == wb["qal"] and wa["taf"] == wb["taf"]:
            mdiffs = [i for i, (x, y) in enumerate(zip(wa["madd"], wb["madd"])) if x != y]
            if len(mdiffs) == 1:
                idx = mdiffs[0]
                return "madd_length", {"subtype": "madd_hold", "pos": idx, "a": wa["madd"][idx], "b": wb["madd"][idx]}
        return None

    if len(pa) == len(pb):
        diffs = [i for i, (x, y) in enumerate(zip(pa, pb)) if x != y]
        if len(diffs) == 1:
            idx = diffs[0]
            ca, cb = pa[idx], pb[idx]
            same_holds = (wa["gem"] == wb["gem"] and wa["nasal"] == wb["nasal"] and wa["madd"] == wb["madd"])
            if ca in SHORT_VOWELS and cb in SHORT_VOWELS and same_holds:
                is_final = idx == len(pa) - 1
                return "short_vowel", {"pos": idx, "a": ca, "b": cb, "is_final": is_final}
            if ca in LONG_VOWELS and cb in LONG_VOWELS and same_holds:
                return "long_vowel_swap", {"pos": idx, "a": ca, "b": cb}
            if (ca, cb) in RL_PAIRS and same_holds:
                return "heavy_light_rl", {"pos": idx, "a": ca, "b": cb}
            if SHORT_TO_LONG.get(ca) == cb or LONG_TO_SHORT.get(ca) == cb:
                if wa["gem"] == wb["gem"] and wa["nasal"] == wb["nasal"]:
                    return "madd_length", {"subtype": "short_vs_long_vowel", "pos": idx, "a": ca, "b": cb}
            if ca not in NON_CONSONANTS and cb not in NON_CONSONANTS and same_holds:
                subtype = "fa_wa" if {ca, cb} == {"ف", "و"} else "consonant_swap"
                return "letter_swap", {"subtype": subtype, "pos": idx, "a": ca, "b": cb}
        # Multi-phoneme difference on same-length word -> wrong_word
        if len(diffs) >= 3:
            return "wrong_word", {"hamming": len(diffs)}
        return None

    # Different lengths: check single shadda/vowel/madd vs full wrong_word
    if abs(len(pa) - len(pb)) >= 2 or (min(len(pa), len(pb)) >= 3 and pa[:2] != pb[:2] and pa[-2:] != pb[-2:]):
        return "wrong_word", {"len_a": len(pa), "len_b": len(pb)}
    return None


def _family_split(family_key: str) -> str:
    h = int(hashlib.sha256(family_key.encode("utf-8")).hexdigest()[:8], 16)
    return "dev" if (h % 2 == 0) else "exam"


def build_catalog(ref_path: Path) -> dict[str, Any]:
    ayahs = _load_ayah_words(ref_path)

    # Index 1-word-left + 1-word-right contexts for 1-word middles AND 0-word middles (omitted/added)
    ctx_1w: dict[tuple[str, str], list[tuple[dict[str, Any], int]]] = defaultdict(list)
    ctx_0w: dict[tuple[str, str], list[tuple[dict[str, Any], int]]] = defaultdict(list)

    for ay in ayahs:
        ws = ay["words"]
        n = len(ws)
        for i in range(1, n - 1):
            ctx_1w[(ws[i - 1]["text"], ws[i + 1]["text"])].append((ay, i))
        for i in range(1, n):
            ctx_0w[(ws[i - 1]["text"], ws[i]["text"])].append((ay, i))

    pairs_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_pair_keys: set[tuple[str, str, str]] = set()

    # 1. Single-word contrasts (A has middle word i, B has middle word j, identical flanking words)
    for (lw, rw), occs in ctx_1w.items():
        if len(occs) < 2 or len(occs) > 40:
            continue
        for idx_a in range(len(occs)):
            ay_a, ia = occs[idx_a]
            wa = ay_a["words"][ia]
            for idx_b in range(idx_a + 1, len(occs)):
                ay_b, ib = occs[idx_b]
                if ay_a["surah"] == ay_b["surah"] and ay_a["ayah"] == ay_b["ayah"]:
                    continue
                wb = ay_b["words"][ib]
                # Require flanking phonetic match too (not just text)
                if ay_a["words"][ia - 1]["p"] != ay_b["words"][ib - 1]["p"]:
                    continue
                if ay_a["words"][ia + 1]["p"] != ay_b["words"][ib + 1]["p"]:
                    continue

                cls_res = _classify_word_diff(wa, wb)
                if cls_res is None:
                    continue
                cat, detail = cls_res

                # Check 2-word flanking depth
                ctx_depth = 1
                if (
                    ia >= 2 and ib >= 2
                    and ia + 2 < len(ay_a["words"]) and ib + 2 < len(ay_b["words"])
                    and ay_a["words"][ia - 2]["text"] == ay_b["words"][ib - 2]["text"]
                    and ay_a["words"][ia + 2]["text"] == ay_b["words"][ib + 2]["text"]
                ):
                    ctx_depth = 2

                # For wrong_word and identical (matched null), require ctx_depth >= 2 to keep set tight and clean
                if cat == "wrong_word" and ctx_depth < 2:
                    continue
                if cat == "identical" and ctx_depth < 2:
                    continue
                if cat == "identical":
                    cat = "matched_null_same_word"

                site_a = f"{wa['surah']}:{wa['ayah']}:{wa['word']}"
                site_b = f"{wb['surah']}:{wb['ayah']}:{wb['word']}"
                pk = (cat, min(site_a, site_b), max(site_a, site_b))
                if pk in seen_pair_keys:
                    continue
                seen_pair_keys.add(pk)

                fam = f"{lw}|{rw}"
                pid = f"pp-{cat}-{hashlib.sha256(f'{site_a}|{site_b}'.encode()).hexdigest()[:10]}"
                pairs_by_cat[cat].append({
                    "pairId": pid,
                    "category": cat,
                    "split": _family_split(fam),
                    "ctxDepth": ctx_depth,
                    "familyKey": fam,
                    "detail": detail,
                    "a": {
                        "surah": wa["surah"],
                        "ayah": wa["ayah"],
                        "targetWord": wa["word"],
                        "site": site_a,
                        "window": [max(1, wa["word"] - ctx_depth), min(len(ay_a["words"]), wa["word"] + ctx_depth)],
                        "text": wa["text"],
                        "contextText": " ".join(w["text"] for w in ay_a["words"][max(0, ia - ctx_depth): min(len(ay_a["words"]), ia + ctx_depth + 1)]),
                        "p": wa["p"],
                    },
                    "b": {
                        "surah": wb["surah"],
                        "ayah": wb["ayah"],
                        "targetWord": wb["word"],
                        "site": site_b,
                        "window": [max(1, wb["word"] - ctx_depth), min(len(ay_b["words"]), wb["word"] + ctx_depth)],
                        "text": wb["text"],
                        "contextText": " ".join(w["text"] for w in ay_b["words"][max(0, ib - ctx_depth): min(len(ay_b["words"]), ib + ctx_depth + 1)]),
                        "p": wb["p"],
                    },
                })

    # 2. Omitted / Added word natural contrasts (A has 1 middle word, B has 0 middle words; require ctx_depth == 2!)
    for (lw, rw), occs_1 in ctx_1w.items():
        occs_0 = ctx_0w.get((lw, rw))
        if not occs_0:
            continue
        for ay_a, ia in occs_1:
            if ia < 2 or ia + 2 >= len(ay_a["words"]):
                continue
            for ay_b, ib in occs_0:
                if ib < 2 or ib + 1 >= len(ay_b["words"]):
                    continue
                if ay_a["surah"] == ay_b["surah"] and ay_a["ayah"] == ay_b["ayah"]:
                    continue
                if (
                    ay_a["words"][ia - 2]["text"] != ay_b["words"][ib - 2]["text"]
                    or ay_a["words"][ia + 2]["text"] != ay_b["words"][ib + 1]["text"]
                ):
                    continue
                wa = ay_a["words"][ia]
                wb_anchor = ay_b["words"][ib]
                site_a = f"{wa['surah']}:{wa['ayah']}:{wa['word']}"
                site_b = f"{wb_anchor['surah']}:{wb_anchor['ayah']}:{wb_anchor['word']}"
                pk = ("omitted_added_word", site_a, site_b)
                if pk in seen_pair_keys:
                    continue
                seen_pair_keys.add(pk)
                fam = f"{lw}|{rw}"
                pid = f"pp-omadd-{hashlib.sha256(f'{site_a}|{site_b}'.encode()).hexdigest()[:10]}"
                pairs_by_cat["omitted_added_word"].append({
                    "pairId": pid,
                    "category": "omitted_added_word",
                    "split": _family_split(fam),
                    "ctxDepth": 2,
                    "familyKey": fam,
                    "detail": {"extraWordInA": wa["text"], "extraP": wa["p"]},
                    "a": {
                        "surah": wa["surah"],
                        "ayah": wa["ayah"],
                        "targetWord": wa["word"],
                        "site": site_a,
                        "window": [wa["word"] - 2, wa["word"] + 2],
                        "text": wa["text"],
                        "contextText": " ".join(w["text"] for w in ay_a["words"][ia - 2: ia + 3]),
                        "p": wa["p"],
                    },
                    "b": {
                        "surah": wb_anchor["surah"],
                        "ayah": wb_anchor["ayah"],
                        "targetWord": wb_anchor["word"],
                        "site": site_b,
                        "window": [wb_anchor["word"] - 2, wb_anchor["word"] + 1],
                        "text": "(absent)",
                        "contextText": " ".join(w["text"] for w in ay_b["words"][ib - 2: ib + 2]),
                        "p": "",
                    },
                })

    # Sort each category cleanly: ctxDepth desc, then pairId
    for cat in pairs_by_cat:
        pairs_by_cat[cat].sort(key=lambda x: (-x["ctxDepth"], x["pairId"]))

    # 3. Named X-feedback cross-verse donors (recorded cleanly in a separate slice)
    by_sa = {(ay["surah"], ay["ayah"]): ay for ay in ayahs}
    def _word_info(s: int, a: int, w1: int) -> dict[str, Any]:
        w = by_sa[(s, a)]["words"][w1 - 1]
        return {"surah": s, "ayah": a, "targetWord": w1, "site": f"{s}:{a}:{w1}", "text": w["text"], "p": w["p"]}

    x_donors = [
        {"id": "x-alrahman-u-vs-i", "category": "short_vowel", "note": "X report: الرحمنُ vs الرحمنِ (1:3)", "a": _word_info(55, 1, 1), "b": _word_info(1, 3, 1)},
        {"id": "x-anamtu-vs-anamta", "category": "short_vowel", "note": "X report: أنعمتُ vs أنعمتَ (1:7)", "a": _word_info(2, 40, 6), "b": _word_info(1, 7, 3)},
        {"id": "x-tadhkiratun-vs-tan", "category": "short_vowel", "note": "X report: تذكرةٌ vs تذكرةً (20:3)", "a": _word_info(69, 48, 2), "b": _word_info(20, 3, 2)},
        {"id": "x-malik-vs-maalik", "category": "madd_length", "note": "Natural contrast: مَلِكِ (114:2) vs مَٰلِكِ (1:4)", "a": _word_info(114, 2, 1), "b": _word_info(1, 4, 1)},
    ]

    summary = {
        cat: {
            "total": len(items),
            "ctx_depth_2": sum(1 for x in items if x["ctxDepth"] >= 2),
            "dev": sum(1 for x in items if x["split"] == "dev"),
            "exam": sum(1 for x in items if x["split"] == "exam"),
        }
        for cat, items in sorted(pairs_by_cat.items())
    }

    return {
        "schema": "tilawa.v6.parallel-passages-catalog/1",
        "source_ref": str(ref_path.name),
        "summary": summary,
        "pairs_by_category": dict(pairs_by_cat),
        "x_feedback_cross_verse_donors": x_donors,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="packages/core/assets/ref-v6-45.json")
    ap.add_argument("--out", default=".scratch/v6/parallel-passages-catalog.json")
    args = ap.parse_args()

    ref_path = Path(args.ref).resolve()
    cat = build_catalog(ref_path)
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cat, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {out_path}")
    print(json.dumps(cat["summary"], indent=2))
    print("\nSample pairs per category:")
    for k, items in sorted(cat["pairs_by_category"].items()):
        print(f"  [{k}] (n={len(items)}):")
        for it in items[:3]:
            print(f"    ({it['split']}, d={it['ctxDepth']}) {it['a']['site']} [{it['a']['contextText']}]  <->  {it['b']['site']} [{it['b']['contextText']}]  detail={it['detail']}")
    print("\nX-feedback donors:")
    for x in cat["x_feedback_cross_verse_donors"]:
        print(f"  {x['id']}: {x['a']['site']} {x['a']['text']} ({x['a']['p']}) <-> {x['b']['site']} {x['b']['text']} ({x['b']['p']})")


if __name__ == "__main__":
    main()
