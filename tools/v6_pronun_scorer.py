"""Clean-room site-exact 1-to-1 pronunciation & stage-accounting scorer for Tilawa v6.

Fixes the clip-level credit flaw in legacy `pronun-bench-v3`:
- A confirmed warning catches a labeled mistake ONLY if it matches the exact
  word occurrence `(surah, ayah, word, occurrence)` (or exact `site_id` /
  `word_index`) AND error class, 1-to-1 (at most one hit per labeled site).
- Any unmatched confirmed warning — including a warning on a clean word inside
  an error clip — counts as a false warning (`FW`).
- Unjudged or `uncertain` sites count as missed (`FN`), never skipped.
- Tracks stage-by-stage survival:
    labeled -> localized -> aligned -> candidate_generated -> scored -> confirmed
- Computes exact 10x reduction targets against a baseline (`FN_target = floor(FN_base / 10)`),
  false warnings per 5 clean minutes (`FW / clean_5min`), and speaker-clustered bootstrap 95% CIs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
import random
from typing import Any


STAGE_ORDER = (
    "labeled",
    "localized",
    "aligned",
    "candidate_generated",
    "scored",
    "confirmed",
)


@dataclass(frozen=True)
class LabeledSite:
    clip_id: str
    site_id: str
    speaker: str
    error_class: str
    surah: int | None = None
    ayah: int | None = None
    word: int | None = None
    occurrence: int = 1
    word_index: int | None = None
    origin: str = "real"  # "real" | "natural_contrast" | "edited"
    audible: bool | None = None


@dataclass(frozen=True)
class WarningEvent:
    clip_id: str
    error_class: str
    state: str = "confirmed"  # "confirmed" | "suspected" | "uncertain"
    site_id: str | None = None
    surah: int | None = None
    ayah: int | None = None
    word: int | None = None
    occurrence: int = 1
    word_index: int | None = None


@dataclass(frozen=True)
class SiteStageTrace:
    """Stage-by-stage survival trace for one labeled mistake."""
    clip_id: str
    site_id: str
    localized: bool
    aligned: bool
    candidate_generated: bool
    scored: bool
    confirmed: bool
    suppression_reason: str | None = None  # "not_localized" | "align_failed" | "no_candidate" | "uncertain" | "below_threshold" | None


@dataclass(frozen=True)
class ClipRecord:
    clip_id: str
    speaker: str
    duration_s: float
    clean_duration_s: float  # duration excluding labeled error word spans
    word_count: int
    clean_word_count: int
    sites: tuple[LabeledSite, ...] = ()
    warnings: tuple[WarningEvent, ...] = ()
    traces: tuple[SiteStageTrace, ...] = ()


def _site_matches_warning(site: LabeledSite, warn: WarningEvent) -> bool:
    if warn.clip_id != site.clip_id:
        return False
    if warn.error_class != site.error_class:
        return False
    if warn.site_id is not None and site.site_id:
        return warn.site_id == site.site_id
    if site.word_index is not None and warn.word_index is not None:
        return site.word_index == warn.word_index and site.occurrence == warn.occurrence
    if (
        site.surah is not None
        and site.ayah is not None
        and site.word is not None
        and warn.surah is not None
        and warn.ayah is not None
        and warn.word is not None
    ):
        return (
            site.surah == warn.surah
            and site.ayah == warn.ayah
            and site.word == warn.word
            and site.occurrence == warn.occurrence
        )
    return False


def score_clips(
    clips: list[ClipRecord],
    *,
    bootstrap_iters: int = 500,
    seed: int = 202606,
) -> dict[str, Any]:
    """Score clips with site-exact 1-to-1 matching and stage-by-stage accounting."""
    total_sites = 0
    total_caught = 0
    total_missed = 0
    total_fw = 0
    fw_on_clean_clips = 0
    fw_on_error_clips = 0
    total_clean_s = 0.0
    total_clean_words = 0

    by_class: dict[str, dict[str, int]] = defaultdict(lambda: {"sites": 0, "caught": 0, "missed": 0, "fw": 0})
    by_origin: dict[str, dict[str, int]] = defaultdict(lambda: {"sites": 0, "caught": 0, "missed": 0})
    stages: Counter[str] = Counter()
    suppression_reasons: Counter[str] = Counter()
    speaker_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"sites": 0, "caught": 0, "missed": 0, "fw": 0, "clean_s": 0.0}
    )

    for clip in clips:
        total_clean_s += max(0.0, clip.clean_duration_s)
        total_clean_words += max(0, clip.clean_word_count)
        sp = speaker_stats[clip.speaker]
        sp["clean_s"] += max(0.0, clip.clean_duration_s)

        confirmed = [w for w in clip.warnings if w.state == "confirmed"]
        used_warnings: set[int] = set()
        trace_by_site = {t.site_id: t for t in clip.traces}

        for site in clip.sites:
            total_sites += 1
            by_class[site.error_class]["sites"] += 1
            by_origin[site.origin]["sites"] += 1
            sp["sites"] += 1

            match_idx: int | None = None
            for wi, w in enumerate(confirmed):
                if wi in used_warnings:
                    continue
                if _site_matches_warning(site, w):
                    match_idx = wi
                    break

            caught = match_idx is not None
            if caught:
                used_warnings.add(match_idx)
                total_caught += 1
                by_class[site.error_class]["caught"] += 1
                by_origin[site.origin]["caught"] += 1
                sp["caught"] += 1
            else:
                total_missed += 1
                by_class[site.error_class]["missed"] += 1
                by_origin[site.origin]["missed"] += 1
                sp["missed"] += 1

            stages["labeled"] += 1
            tr = trace_by_site.get(site.site_id)
            if tr is not None:
                if tr.localized:
                    stages["localized"] += 1
                if tr.localized and tr.aligned:
                    stages["aligned"] += 1
                if tr.localized and tr.aligned and tr.candidate_generated:
                    stages["candidate_generated"] += 1
                if tr.localized and tr.aligned and tr.candidate_generated and tr.scored:
                    stages["scored"] += 1
                if caught and tr.confirmed:
                    stages["confirmed"] += 1
                elif not caught:
                    reason = tr.suppression_reason or (
                        "not_localized" if not tr.localized
                        else "align_failed" if not tr.aligned
                        else "no_candidate" if not tr.candidate_generated
                        else "not_scored" if not tr.scored
                        else "below_threshold"
                    )
                    suppression_reasons[reason] += 1
            elif caught:
                for st in STAGE_ORDER[1:]:
                    stages[st] += 1

        # Every unmatched confirmed warning is a false warning — even inside an error clip!
        unmatched = [w for wi, w in enumerate(confirmed) if wi not in used_warnings]
        for w in unmatched:
            total_fw += 1
            by_class[w.error_class]["fw"] += 1
            sp["fw"] += 1
            if clip.sites:
                fw_on_error_clips += 1
            else:
                fw_on_clean_clips += 1

    clean_5min = total_clean_s / 300.0
    fw_per_5min = (total_fw / clean_5min) if clean_5min > 0 else None
    fw_per_1k_words = (1000.0 * total_fw / total_clean_words) if total_clean_words > 0 else None
    recall = (total_caught / total_sites) if total_sites > 0 else None
    miss_rate = (total_missed / total_sites) if total_sites > 0 else None

    # Speaker-clustered bootstrap 95% CI on miss rate and FW / 5 clean min.
    ci = _speaker_bootstrap_ci(speaker_stats, iters=bootstrap_iters, seed=seed)

    return {
        "schema": "tilawa.v6.site-exact-score/1",
        "totals": {
            "clips": len(clips),
            "speakers": len(speaker_stats),
            "sites": total_sites,
            "caught": total_caught,
            "missed": total_missed,
            "recall": round(recall, 5) if recall is not None else None,
            "miss_rate": round(miss_rate, 5) if miss_rate is not None else None,
            "false_warnings": total_fw,
            "fw_on_clean_clips": fw_on_clean_clips,
            "fw_on_error_clips": fw_on_error_clips,
            "clean_minutes": round(total_clean_s / 60.0, 3),
            "fw_per_5_clean_min": round(fw_per_5min, 4) if fw_per_5min is not None else None,
            "clean_words": total_clean_words,
            "fw_per_1k_clean_words": round(fw_per_1k_words, 4) if fw_per_1k_words is not None else None,
        },
        "confidence_intervals_95": ci,
        "stages": {st: stages[st] for st in STAGE_ORDER},
        "suppression_reasons": dict(suppression_reasons),
        "by_class": {
            k: {
                **v,
                "recall": round(v["caught"] / v["sites"], 5) if v["sites"] > 0 else None,
                "miss_rate": round(v["missed"] / v["sites"], 5) if v["sites"] > 0 else None,
            }
            for k, v in sorted(by_class.items())
        },
        "by_origin": {
            k: {
                **v,
                "recall": round(v["caught"] / v["sites"], 5) if v["sites"] > 0 else None,
            }
            for k, v in sorted(by_origin.items())
        },
    }


def _speaker_bootstrap_ci(
    speaker_stats: dict[str, dict[str, float]],
    *,
    iters: int,
    seed: int,
) -> dict[str, Any]:
    speakers = sorted(speaker_stats.keys())
    if len(speakers) < 2 or iters <= 0:
        return {"miss_rate": None, "fw_per_5_clean_min": None}
    rng = random.Random(seed)
    miss_rates: list[float] = []
    fw_rates: list[float] = []
    n = len(speakers)
    for _ in range(iters):
        sample = [speaker_stats[speakers[rng.randrange(n)]] for _ in range(n)]
        sites = sum(x["sites"] for x in sample)
        missed = sum(x["missed"] for x in sample)
        fw = sum(x["fw"] for x in sample)
        clean_5m = sum(x["clean_s"] for x in sample) / 300.0
        if sites > 0:
            miss_rates.append(missed / sites)
        if clean_5m > 0:
            fw_rates.append(fw / clean_5m)

    def _bounds(xs: list[float]) -> list[float] | None:
        if not xs:
            return None
        xs.sort()
        lo = xs[max(0, int(0.025 * len(xs)))]
        hi = xs[min(len(xs) - 1, int(0.975 * len(xs)))]
        return [round(lo, 5), round(hi, 5)]

    return {
        "miss_rate": _bounds(miss_rates),
        "fw_per_5_clean_min": _bounds(fw_rates),
    }


def evaluate_10x_gate(baseline_fn: int, candidate_fn: int, baseline_fw_per_5m: float, candidate_fw_per_5m: float) -> dict[str, Any]:
    """Target 10x error-reduction gate: FN_v6 <= floor(FN_v5 / 10) at FW_v6 <= FW_v5."""
    target_max_fn = math.floor(baseline_fn / 10)
    fn_reduction = (baseline_fn / candidate_fn) if candidate_fn > 0 else (math.inf if baseline_fn > 0 else 1.0)
    fw_ok = candidate_fw_per_5m <= baseline_fw_per_5m + 1e-9
    fn_ok = candidate_fn <= target_max_fn
    return {
        "baseline_fn": baseline_fn,
        "candidate_fn": candidate_fn,
        "target_max_fn": target_max_fn,
        "fn_reduction_x": None if math.isinf(fn_reduction) else round(fn_reduction, 3),
        "perfect_zero_fn": candidate_fn == 0 and baseline_fn > 0,
        "baseline_fw_per_5m": baseline_fw_per_5m,
        "candidate_fw_per_5m": candidate_fw_per_5m,
        "fw_budget_met": fw_ok,
        "fn_10x_met": fn_ok,
        "gate_passed": fn_ok and fw_ok,
    }
