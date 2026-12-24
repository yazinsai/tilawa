"""Shared exact-site, exact-category pronunciation aggregator for Tilawa v5 & v6.

Enforces the Tilawa v6 pronunciation scoring contract:
1. Full `surah:ayah:word` site-address matching (never bare integer word indices).
2. Strict exact-category match (zero cross-class recall credit). A wrong-category warning on
   the target word counts as BOTH a miss on the true category AND a wrong-category FW.
3. Distinct wrongly flagged word occurrences (`distinct_fw_words`) counted for FW rates,
   alongside total events and per-class distinct-word breakdowns.
4. Explicit reporting of `judge_audible` subset when judge metadata is present.
"""

from __future__ import annotations

from collections import Counter
from typing import Any


def normalize_site_key(site: Any) -> str | None:
    if isinstance(site, dict):
        if isinstance(site.get("word"), dict) and "surah" in site["word"]:
            site = site["word"]
        if site.get("surah") is not None and site.get("ayah") is not None and site.get("word") is not None:
            return f"{int(site['surah'])}:{int(site['ayah'])}:{int(site['word'])}"
    elif isinstance(site, str) and site.count(":") == 2:
        return site.strip()
    return None


def class_matches_expected(observed_class: str, expected_classes: list[str]) -> bool:
    if not expected_classes:
        return False
    for pat in expected_classes:
        if pat == observed_class:
            return True
        if pat.endswith("*") and observed_class.startswith(pat[:-1]):
            return True
    return False


def infer_expected_classes(kind: str, case: dict[str, Any]) -> list[str]:
    exp = case.get("expectedClasses")
    if isinstance(exp, list) and exp:
        return [str(x) for x in exp]
    sub = str(case.get("subtype") or "").lower()
    if kind == "madd-recall" or "madd" in sub or sub.startswith(("shortened:", "overheld:")):
        return ["madd_natural", "vowel_length", "long_vowel"]
    if kind == "final-harakah" or sub.startswith("swap:") or "harakah" in sub or "vowel" in sub:
        return ["short_vowel"]
    if "shadda" in sub:
        return ["missing_shadda", "shadda"]
    if "ghunna" in sub:
        return ["ghunna"]
    if "qalqalah" in sub:
        return ["qalqalah"]
    if "tafkheem" in sub:
        return ["tafkheem"]
    if "consonant" in sub or "letter" in sub or "makharij" in sub:
        return ["consonant_*", "makharij"]
    return []


def aggregate_pron_cases(cases: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    missing = [c for c in cases if c.get("missingAudio")]
    valid = [c for c in cases if not c.get("missingAudio")]

    studio = [c for c in valid if c.get("kind") == "studio"]
    clean_s = sum(float(c.get("durationS") or 0.0) for c in studio)
    clean_w = sum(int(c.get("words") or 0) for c in studio)

    studio_fw_events = 0
    studio_fw_distinct_words = 0
    studio_unc_events = 0
    fw_by_cls_distinct: Counter[str] = Counter()
    for c in studio:
        confs = c.get("pronConfirmed") or []
        studio_fw_events += len(confs)
        studio_unc_events += len(c.get("pronUncertain") or [])
        studio_fw_distinct_words += len({n["at"] for n in confs if n.get("at")})
        seen_cls_at: set[tuple[str, str]] = set()
        for n in confs:
            pair = (str(n.get("errorClass", "")), str(n.get("at", "")))
            if pair not in seen_cls_at:
                seen_cls_at.add(pair)
                fw_by_cls_distinct[pair[0]] += 1

    error_cases = [c for c in valid if c.get("kind") not in ("studio", "control")]
    control_cases = [c for c in valid if c.get("kind") == "control"]

    err_hits_exact_site_and_class = 0
    err_hits_site_any_class = 0
    err_hits_any_in_clip = 0
    err_wrong_class_on_site_fw = 0
    err_other_word_fw_distinct = 0
    audible_cases = 0
    audible_hits_exact = 0
    hears_swap_cases = 0
    hears_swap_hits_exact = 0

    for c in error_cases:
        site_key = normalize_site_key(c.get("site"))
        exp_classes = infer_expected_classes(kind, c)
        confs = c.get("pronConfirmed") or []

        hit_exact = False
        hit_site_any = False
        wrong_cls_on_site: set[str] = set()
        other_words: set[str] = set()

        for n in confs:
            at = str(n.get("at") or "")
            cls = str(n.get("errorClass") or "")
            if site_key and at == site_key:
                hit_site_any = True
                if class_matches_expected(cls, exp_classes):
                    hit_exact = True
                else:
                    wrong_cls_on_site.add(cls)
            else:
                if at:
                    other_words.add(at)

        if hit_exact:
            err_hits_exact_site_and_class += 1
        if hit_site_any:
            err_hits_site_any_class += 1
        if confs:
            err_hits_any_in_clip += 1
        err_wrong_class_on_site_fw += len(wrong_cls_on_site)
        err_other_word_fw_distinct += len(other_words)

        if c.get("audible") is True:
            audible_cases += 1
            if hit_exact:
                audible_hits_exact += 1
        if c.get("hearsSwap") is True:
            hears_swap_cases += 1
            if hit_exact:
                hears_swap_hits_exact += 1

    ctrl_fw_events = 0
    ctrl_fw_distinct_words = 0
    ctrl_words = sum(int(c.get("words") or 0) for c in control_cases)
    ctrl_s = sum(float(c.get("durationS") or 0.0) for c in control_cases)
    ctrl_fw_by_cls: Counter[str] = Counter()
    for c in control_cases:
        confs = c.get("pronConfirmed") or []
        ctrl_fw_events += len(confs)
        ctrl_fw_distinct_words += len({n["at"] for n in confs if n.get("at")})
        seen_cls_at = set()
        for n in confs:
            pair = (str(n.get("errorClass", "")), str(n.get("at", "")))
            if pair not in seen_cls_at:
                seen_cls_at.add(pair)
                ctrl_fw_by_cls[pair[0]] += 1

    return {
        "kind": kind,
        "total_cases": len(cases),
        "missing_audio": len(missing),
        "studio_cases": len(studio),
        "studio_clean_min": round(clean_s / 60.0, 2),
        "studio_clean_words": clean_w,
        "studio_fw_distinct_words": studio_fw_distinct_words,
        "studio_fw_events": studio_fw_events,
        "studio_uncertain_events": studio_unc_events,
        "studio_fw_pct_words": round(100.0 * studio_fw_distinct_words / clean_w, 4) if clean_w else None,
        "studio_fw_per_5m": round(studio_fw_distinct_words * 300.0 / clean_s, 4) if clean_s else None,
        "studio_fw_per_1k_words": round(1000.0 * studio_fw_distinct_words / clean_w, 4) if clean_w else None,
        "studio_fw_by_class": dict(fw_by_cls_distinct),
        "error_cases": len(error_cases),
        "error_hits_exact_site_and_class": err_hits_exact_site_and_class,
        "error_recall_exact": round(err_hits_exact_site_and_class / len(error_cases), 4) if error_cases else None,
        "error_hits_site_any_class": err_hits_site_any_class,
        "error_hits_any_in_clip": err_hits_any_in_clip,
        "error_wrong_class_on_site_fw": err_wrong_class_on_site_fw,
        "error_other_word_fw_distinct": err_other_word_fw_distinct,
        "audible_cases": audible_cases,
        "audible_hits_exact": audible_hits_exact,
        "audible_recall_exact": round(audible_hits_exact / audible_cases, 4) if audible_cases else None,
        "hears_swap_cases": hears_swap_cases,
        "hears_swap_hits_exact": hears_swap_hits_exact,
        "control_cases": len(control_cases),
        "control_clean_min": round(ctrl_s / 60.0, 2),
        "control_clean_words": ctrl_words,
        "control_fw_distinct_words": ctrl_fw_distinct_words,
        "control_fw_events": ctrl_fw_events,
        "control_fw_pct_words": round(100.0 * ctrl_fw_distinct_words / ctrl_words, 4) if ctrl_words else None,
        "control_fw_by_class": dict(ctrl_fw_by_cls),
    }
