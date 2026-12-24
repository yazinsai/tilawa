"""Tests for site-exact 1-to-1 pronunciation scorer and 10x gate."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v6_pronun_scorer import (
    ClipRecord,
    LabeledSite,
    SiteStageTrace,
    WarningEvent,
    evaluate_10x_gate,
    score_clips,
)


def test_wrong_word_warning_in_error_clip_is_miss_plus_false_warning():
    """Never credit a warning on word 4 when the labeled mistake was on word 2."""
    clip = ClipRecord(
        clip_id="c1",
        speaker="sp1",
        duration_s=6.0,
        clean_duration_s=5.0,
        word_count=6,
        clean_word_count=5,
        sites=(
            LabeledSite(clip_id="c1", site_id="s1", speaker="sp1", error_class="short_vowel", surah=1, ayah=2, word=2),
        ),
        warnings=(
            WarningEvent(clip_id="c1", error_class="short_vowel", state="confirmed", surah=1, ayah=2, word=4),
        ),
        traces=(
            SiteStageTrace(
                clip_id="c1", site_id="s1",
                localized=True, aligned=True, candidate_generated=True, scored=True, confirmed=False,
                suppression_reason="below_threshold",
            ),
        ),
    )
    report = score_clips([clip], bootstrap_iters=0)
    assert report["totals"]["caught"] == 0
    assert report["totals"]["missed"] == 1
    assert report["totals"]["false_warnings"] == 1
    assert report["totals"]["fw_on_error_clips"] == 1
    assert report["totals"]["fw_on_clean_clips"] == 0
    assert report["suppression_reasons"]["below_threshold"] == 1


def test_uncertain_warning_counts_as_missed_and_exact_1to1_matching():
    c1 = ClipRecord(
        clip_id="c1",
        speaker="sp1",
        duration_s=10.0,
        clean_duration_s=9.0,
        word_count=10,
        clean_word_count=9,
        sites=(
            LabeledSite(clip_id="c1", site_id="s1", speaker="sp1", error_class="makharij", surah=1, ayah=3, word=1),
            LabeledSite(clip_id="c1", site_id="s2", speaker="sp1", error_class="qalqalah", surah=1, ayah=3, word=2),
        ),
        warnings=(
            WarningEvent(clip_id="c1", error_class="makharij", state="confirmed", surah=1, ayah=3, word=1),
            # Duplicate confirmed warning on same site should count as 1 FW!
            WarningEvent(clip_id="c1", error_class="makharij", state="confirmed", surah=1, ayah=3, word=1),
            # Uncertain warning on s2 counts as missed (NOT caught, NOT FW).
            WarningEvent(clip_id="c1", error_class="qalqalah", state="uncertain", surah=1, ayah=3, word=2),
        ),
        traces=(
            SiteStageTrace(clip_id="c1", site_id="s1", localized=True, aligned=True, candidate_generated=True, scored=True, confirmed=True),
            SiteStageTrace(clip_id="c1", site_id="s2", localized=True, aligned=True, candidate_generated=True, scored=True, confirmed=False, suppression_reason="uncertain"),
        ),
    )
    c2 = ClipRecord(
        clip_id="c2",
        speaker="sp2",
        duration_s=300.0,
        clean_duration_s=300.0,
        word_count=200,
        clean_word_count=200,
    )
    report = score_clips([c1, c2], bootstrap_iters=100)
    assert report["totals"]["sites"] == 2
    assert report["totals"]["caught"] == 1
    assert report["totals"]["missed"] == 1
    assert report["totals"]["false_warnings"] == 1
    assert report["stages"] == {
        "labeled": 2,
        "localized": 2,
        "aligned": 2,
        "candidate_generated": 2,
        "scored": 2,
        "confirmed": 1,
    }
    assert report["confidence_intervals_95"]["miss_rate"] is not None


def test_10x_gate_math():
    assert evaluate_10x_gate(20, 2, 0.165, 0.165)["gate_passed"] is True
    assert evaluate_10x_gate(20, 3, 0.165, 0.100)["gate_passed"] is False
    assert evaluate_10x_gate(20, 1, 0.165, 0.200)["gate_passed"] is False
    assert evaluate_10x_gate(9, 0, 0.0, 0.0)["gate_passed"] is True
    assert evaluate_10x_gate(9, 1, 0.0, 0.0)["gate_passed"] is False
