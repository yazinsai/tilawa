# /// script
# requires-python = ">=3.12"
# dependencies = ["pytest", "numpy", "torch"]
# ///
"""Deterministic tests for `timing-bench-v3` (tools/v3_timing_bench.py + modal/v3_timing_bench.py).

    uv run --python 3.12 --with pytest --with torch --with numpy --with scipy --with soundfile \\
        pytest tools/test_v3_timing_bench.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
_spec = importlib.util.spec_from_file_location("v3_timing_bench_modal", ROOT / "modal/v3_timing_bench.py")
mb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mb)
tb = mb.tb  # the engine, as the Modal file loads it
W = tb.Word


@pytest.fixture(scope="module")
def ref3() -> tb.RefText:
    return tb.RefText.load("ref_v3")


@pytest.fixture(scope="module")
def ref2() -> tb.RefText:
    return tb.RefText.load("legacy_43")


def ikhlas(ref: tb.RefText) -> list[tb.Word]:
    return [W(112, a, w, None, None) for a in range(1, 5) for w in range(1, ref.words_per_ayah()[(112, a)] + 1)]


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------

def test_timing_metrics_exact_math():
    rows = list(zip([80, 120, -40, 300, 60, 100], [10, -20, 30, -40, 50, -60]))
    m = tb.timing_metrics(rows)
    assert m["n_words"] == 6
    assert m["median_start_err_ms"] == 90.0  # |d| sorted 40 60 80 100 120 300
    assert m["median_offset_ms"] == 90.0  # d sorted -40 60 80 100 120 300
    assert m["median_start_err_debiased_ms"] == 30.0  # |d - 90| sorted 10 10 30 30 130 210
    assert m["pct_within_100ms"] == round(4 / 6, 4)
    assert m["pct_within_100ms_debiased"] == round(4 / 6, 4)
    assert m["pct_within_250ms"] == round(5 / 6, 4)
    assert m["pct_within_250ms_debiased"] == 1.0
    assert m["median_end_err_ms"] == 35.0
    assert tb.timing_metrics(rows, offset_ms=0.0)["median_start_err_debiased_ms"] == 90.0
    assert tb.timing_metrics([]) == {"n_words": 0}


def test_signed_offset_negative_means_early():
    m = tb.timing_metrics([(-120, 0), (-80, 0), (-100, 0)])
    assert m["median_offset_ms"] == -100.0 and m["median_start_err_ms"] == 100.0
    assert m["median_start_err_debiased_ms"] == 20.0


def test_first_word_and_untimed_words_are_not_scored():
    words = [W(1, 1, 1, 0.0, 500.0), W(1, 1, 2, 500.0, 900.0), W(1, 1, 3, None, None), W(1, 1, 4, 1000.0, 1000.0),
             W(1, 2, 1, 1200.0, 1500.0)]
    pred = [(400.0, 520.0), (560.0, 940.0), (950.0, 990.0), (1000.0, 1100.0), (1230.0, 1490.0)]
    assert tb.timing_rows(words, pred) == [(60.0, 40.0), (30.0, -10.0)]  # word 0, untimed and zero-length dropped
    with pytest.raises(ValueError):
        tb.timing_rows(words, pred[:-1])


def test_summary_groups_share_the_model_offset():
    def res(reciter, surah, d):
        return {"reciter": reciter, "surah": surah,
                "score": {"log_probs": {"rows": [(x, 0.0) for x in d], "fallback": False}, "per": (1, 10)}}
    s = tb.summarize([res("A", 1, [50, 50]), res("B", 112, [150, 150])])
    assert s["overall"]["debias_offset_ms"] == 100.0
    assert s["per_reciter"]["A"]["median_offset_ms"] == 50.0
    assert s["per_reciter"]["A"]["median_start_err_debiased_ms"] == 50.0  # de-biased by the model's offset, not A's
    assert s["per_surah"]["112"]["median_start_err_ms"] == 150.0
    assert s["overall"]["per_phone"] == 0.1 and s["overall"]["files"] == 2


# ---------------------------------------------------------------------------------------------------------------------
# QDC parsing and file rules
# ---------------------------------------------------------------------------------------------------------------------

def test_parse_qdc_keeps_repeats_and_blanks_partial_verses():
    wpa = {(9, 1): 3, (9, 2): 2, (9, 3): 2}
    af = {"verse_timings": [
        {"verse_key": "9:1", "segments": [[1, 0, 400], [2, 400, 800], [3, 800, 1200]]},
        {"verse_key": "9:2", "segments": [[1, 1500, 1900], [2, 1900, 2300], [1], [1, 2400, 2800], [2, 2800, 3200]]},
        {"verse_key": "9:3", "segments": [[2, 3500, 4000]]},
    ]}
    words, partial = tb.parse_qdc_file(af, wpa)
    assert [(w.a, w.w) for w in words] == [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 1), (2, 2), (3, 1), (3, 2)]
    assert words[5].start_ms == 2400.0  # the repeat keeps its own time
    assert partial == ["9:3"] and not words[7].timed and not words[8].timed


def test_file_rules():
    good = [W(1, a, w, 1000.0 * (2 * a + w), 1000.0 * (2 * a + w) + 900) for a in (1, 2) for w in (1, 2)]
    assert tb.file_problem(good, 10_000, 2) is None
    assert tb.file_problem([good[0]] + [w._replace(start_ms=None) for w in good[1:]], 10_000, 2) == "no_timed_words"
    assert tb.file_problem(good, 10_000, 3) == "missing_verses"
    assert tb.file_problem(good, 4_000, 2) == "outside_audio"
    back = good[:2] + [good[3], good[2]]
    assert tb.file_problem(back, 10_000, 2) == "non_monotonic"


def synthetic_vad(words: list[tb.Word], lag_ms: float, total_ms: float) -> np.ndarray:
    vad = np.zeros(int(total_ms // tb.VAD_HOP_MS), dtype=bool)
    for w in words:
        vad[int((w.start_ms + lag_ms) // tb.VAD_HOP_MS): int((w.end_ms + lag_ms) // tb.VAD_HOP_MS)] = True
    return vad


def verses(n: int) -> list[tb.Word]:
    out, t = [], 1000.0
    for a in range(1, n + 1):
        out += [W(1, a, w, t + 400.0 * (w - 1), t + 400.0 * w) for w in range(1, 4)]
        t += 3 * 400.0 + 700.0
    return out


@pytest.mark.parametrize("lag", [0.0, 300.0, -300.0, 800.0])
def test_onset_offset_recovers_lag(lag):
    ws = verses(6)
    got = tb.onset_offset_ms(synthetic_vad(ws, lag, 20_000), ws)
    assert got == {"offset_ms": lag, "matched": 5, "verses": 5}  # verse 1 is never used
    assert tb.wholesale_shifted(got["offset_ms"]) == (abs(lag) > tb.WHOLESALE_SHIFT_MS)


def test_onset_offset_needs_three_verses():
    ws = verses(3)
    assert tb.onset_offset_ms(synthetic_vad(ws, 0.0, 10_000), ws)["offset_ms"] is None
    assert not tb.wholesale_shifted(None)


def test_energy_vad_finds_tone_in_silence():
    wave = np.zeros(16_000, dtype=np.float32)
    wave[4000:8000] = 0.5 * np.sin(np.arange(4000) / 5.0)
    vad = tb.energy_vad(wave + 1e-4 * np.random.default_rng(0).standard_normal(16_000).astype(np.float32))
    assert vad[26:49].all() and not vad[:24].any() and not vad[51:].any()
    assert list(tb.speech_onsets_ms(vad)) == [250.0]


def test_reciter_rule_and_manifest():
    assert tb.shifted_reciters({7: [100.0, 555.0, 95.0], 2: [1010.0, 695.0, 450.0], 3: [None, None]}) == {2: 695.0}
    files = [{"id": f"r{rid}-{s}", "recitationId": rid, "reciter": tb.QDC_RECITERS[rid], "surah": s,
              "onset": {"offset_ms": off}, "scoredWords": 10,
              "excluded": "wholesale_shift" if tb.wholesale_shifted(off) else None}
             for rid, offs in ((7, (100.0, 555.0, 95.0)), (2, (1010.0, 695.0, 450.0))) for s, off in zip((1, 93, 112), offs)]
    man = mb.build_manifest(files, "0" * 64)
    assert {e["id"]: e["reason"] for e in man["excluded"]} == {
        "r7-93": "wholesale_shift", "r2-1": "wholesale_shift", "r2-93": "wholesale_shift", "r2-112": "reciter_shift"}
    assert man["summary"]["kept"] == 2 and man["summary"]["scoredWords"] == 20
    assert man["shiftedReciters"] == {"AbdulBaset AbdulSamad": 695.0} and man["warnings"]


# ---------------------------------------------------------------------------------------------------------------------
# Reference tokens
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("vocab", ["ref_v3", "legacy_43"])
def test_word_tokens_rebuild_every_bench_ayah(vocab):
    ref = tb.RefText.load(vocab)
    chars = {i: c for c, i in ref.ids.items()}
    for surah in tb.SURAHS:
        for a in range(1, ref.ayahs(surah) + 1):
            words = [W(surah, a, w, None, None) for w in range(1, ref.words_per_ayah()[(surah, a)] + 1)]
            ids, owner = ref.tokens(words)
            assert "".join(chars[i] for i in ids) == ref.by_sa[(surah, a)]["p"]
            assert max(owner) == len(words) - 1
            assert owner.count(-1) == (len(words) - 1 if vocab == "ref_v3" else 0)


def test_vocab_ids_match_the_model_contracts(ref3, ref2):
    from v2_teacher_model import CHAR_TO_ID, WORD_BOUNDARY_ID
    import student
    assert ref3.ids == CHAR_TO_ID and ref3.boundary == WORD_BOUNDARY_ID
    assert ref2.ids == {c: i + 1 for i, c in enumerate(student.TOKENS)} and ref2.boundary is None


# ---------------------------------------------------------------------------------------------------------------------
# CTC Viterbi word timing
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("vocab", ["ref_v3", "legacy_43"])
@pytest.mark.parametrize("delay", [0.0, 80.0, 240.0])
def test_viterbi_recovers_exact_delay(vocab, delay):
    ref = tb.RefText.load(vocab)
    words, post = mb.synthetic_file(ref, ikhlas(ref), delay)
    score = tb.score_file(words, post, ref)
    heads = ["log_probs", "timing_log_probs"] if vocab == "ref_v3" else ["log_probs"]
    assert sorted(k for k in score if k != "per") == sorted(heads)
    for h in heads:
        assert not score[h]["fallback"]
        assert score[h]["rows"] == [(delay, delay)] * (len(words) - 1)
        assert score[h]["pred"][0][0] != words[0].start_ms + delay  # word 0 is timed from 0 ms, like QDC
    assert score["per"] == (0, sum(len(ref.word(w.s, w.a, w.w)) for w in words))


@pytest.mark.parametrize("vocab", ["ref_v3", "legacy_43"])
@pytest.mark.parametrize("pause", [1, 2, 5])
def test_pauses_never_move_word_starts(vocab, pause):
    """A pause after each word: starts stay on the emission. Legacy `|` claims the pause, so ends stay exact too; a
    ref-v3 word's end absorbs up to 80 ms of the pause before the model's `|` (the aligner's design)."""
    ref = tb.RefText.load(vocab)
    words, post = mb.synthetic_file(ref, ikhlas(ref), 80.0, pause_frames=pause)
    score = tb.score_file(words, post, ref)
    for h in ("log_probs", "timing_log_probs") if vocab == "ref_v3" else ("log_probs",):
        assert {r[0] for r in score[h]["rows"]} == {80.0}
        ends = {r[1] for r in score[h]["rows"]}
        assert ends == {80.0} if vocab == "legacy_43" else (min(ends) == 80.0 and max(ends) <= 160.0)


def test_legacy_hamza_keeps_its_id(ref2):
    assert ref2.ids["ء"] == 1 and ref2.word(112, 1, 4)[0] == 1  # أَحَدٌ starts with the id ref-v3 gives `|`
    words, post = mb.synthetic_file(ref2, [W(112, 1, 3, None, None), W(112, 1, 4, None, None)], 80.0, pause_frames=3)
    assert tb.score_file(words, post, ref2)["log_probs"]["rows"] == [(80.0, 80.0)]


def test_jittered_delays_split_raw_and_debiased(ref3):
    words, post = mb.synthetic_file(ref3, ikhlas(ref3), 0.0)
    lp = post["log_probs"]
    starts = [int(w.start_ms // 40) for w in words[1:]]
    # Push words 1..4 one frame (40 ms) late by shifting their whole emission block right.
    for s in sorted(starts[:4], reverse=True):
        lp = np.concatenate([lp[:s], lp[s - 1: s], lp[s:]])  # one extra blank-or-`|` frame before the word
    res = tb.score_file(words, {"log_probs": lp}, ref3)["log_probs"]["rows"]
    d = [r[0] for r in res]
    assert d[:4] == [40.0, 80.0, 120.0, 160.0] and set(d[4:]) == {160.0}


# ---------------------------------------------------------------------------------------------------------------------
# Gate, report, table
# ---------------------------------------------------------------------------------------------------------------------

V1_QIRAAH = {"median_start_err_ms": 100.0, "median_start_err_debiased_ms": 53.0, "median_offset_ms": 83.0,
             "pct_within_100ms": 0.52, "pct_within_250ms": 0.83, "median_end_err_ms": 89.0}
V2_QIRAAH = {"median_start_err_ms": 243.0, "median_start_err_debiased_ms": 100.0, "median_offset_ms": 240.0,
             "pct_within_100ms": 0.2, "pct_within_250ms": 0.5, "median_end_err_ms": 240.0}


def test_gate_defaults_pass_v1_and_fail_v2():
    assert tb.check_timing_gate(V1_QIRAAH)["pass"]
    g = tb.check_timing_gate(V2_QIRAAH)
    assert not g["pass"] and all(not c["pass"] for c in g["checks"])
    assert {c["source"] for c in g["checks"]} == {"qiraah_v1"}


def test_gate_against_measured_v1():
    v1 = {"median_start_err_ms": 70.0, "median_start_err_debiased_ms": 68.0, "median_offset_ms": -10.0,
          "pct_within_100ms": 0.64, "pct_within_250ms": 0.87, "median_end_err_ms": 70.0}
    assert tb.check_timing_gate(v1, v1)["pass"]  # v1 matches itself
    worse = dict(v1, median_start_err_debiased_ms=69.0)
    assert [c["metric"] for c in tb.check_timing_gate(worse, v1)["checks"] if not c["pass"]] == [
        "median_start_err_debiased_ms"]
    limits = {c["metric"]: c["limit"] for c in tb.check_timing_gate(v1, v1)["checks"]}
    assert limits["median_start_err_debiased_ms"] == 68.0 and limits["pct_within_250ms"] == 0.87
    assert limits["median_offset_ms"] == 83.0  # floor: a v1 offset of -10 ms does not demand |offset| <= 10
    late_v1 = dict(v1, median_offset_ms=120.0)
    assert {c["metric"]: c["limit"] for c in tb.check_timing_gate(v1, late_v1)["checks"]}["median_offset_ms"] == 120.0


def test_gate_offset_is_absolute_and_missing_metrics_fail():
    early = dict(V1_QIRAAH, median_offset_ms=-90.0)
    assert [c["metric"] for c in tb.check_timing_gate(early)["checks"] if not c["pass"]] == ["median_offset_ms"]
    assert not tb.check_timing_gate({"n_words": 0})["pass"]


def report_for(delay: float, ref: tb.RefText) -> dict:
    words, post = mb.synthetic_file(ref, ikhlas(ref), delay)
    res = [{"id": "f", "reciter": "r", "surah": 112, "score": tb.score_file(words, post, ref)}]
    return tb.build_report(model=f"m{delay}", vocab=ref.vocab, studio=res, phone={"lab-practice-phone": res},
                           excluded=[{"id": "x", "reason": "wholesale_shift"}])


def test_report_has_both_heads_slices_and_gate(ref3):
    rep = report_for(80.0, ref3)
    assert rep["schema"] == tb.REPORT_SCHEMA and rep["excluded"][0]["reason"] == "wholesale_shift"
    assert set(rep["heads"]) == {"log_probs@40ms", "timing_log_probs@20ms"}
    assert set(rep["heads"]["timing_log_probs@20ms"]) == {"studio", "lab-practice-phone"}
    assert rep["gate"]["pass"] and not report_for(240.0, ref3)["gate"]["pass"]


def test_comparison_table(ref3):
    table = tb.format_comparison({"v1": report_for(80.0, ref3), "v2": report_for(240.0, ref3)})
    lines = table.splitlines()
    assert lines[2].startswith("| v1 | 80 | 0 | +80 | 100% | 100% | 80 | 0.00% | 14 | PASS")
    assert "FAIL: median_start_err_ms" in lines[3]


# ---------------------------------------------------------------------------------------------------------------------
# Phone slice, external predictions, posterior export, streaming
# ---------------------------------------------------------------------------------------------------------------------

def lab_session(roles: list[str]) -> dict:
    said = [{"startS": 1.0 + i, "endS": 1.8 + i, "role": r, "at": {"surah": 112, "ayah": 1, "word": i + 1}}
            for i, r in enumerate(roles)]
    return {"id": "s", "said": list(reversed(said))}


def test_lab_adapter(ref3):
    words = tb.lab_timed_words(lab_session(["ref", "ref", "repeat", "restart"]))
    assert words == [W(112, 1, k, 1000.0 * k, 1000.0 * k + 800.0) for k in range(1, 5)]  # sorted by start
    assert tb.lab_timed_words(lab_session(["ref", "wrong", "ref"])) is None
    added = lab_session(["ref", "ref"])
    added["said"].append({"startS": 5.0, "endS": 5.5, "role": "added", "at": None})
    assert tb.lab_timed_words(added) is None
    assert tb.lab_timed_words({"said": []}) is None
    pred = [(w.start_ms + 120.0, w.end_ms + 60.0) for w in words]
    assert tb.timing_rows(words, pred) == [(120.0, 60.0)] * 3  # word 0 of the session is dropped too


def manifest_and_predictions(tmp_path: Path, delay: float) -> tuple[Path, Path]:
    words = [W(1, 1, w, 500.0 * w, 500.0 * w + 450.0) for w in range(1, 6)]
    man = {"schema": tb.SCHEMA, "files": [
        {"id": "a", "reciter": "R", "surah": 1, "words": tb.words_to_json(words), "excluded": None},
        {"id": "b", "reciter": "R", "surah": 1, "words": tb.words_to_json(words), "excluded": "wholesale_shift"}]}
    preds = {"schema": tb.PREDICTIONS_SCHEMA, "files": {
        "a": [[w.start_ms + delay, w.end_ms + delay] for w in words], "b": [[0, 0]] * 5}}
    (tmp_path / "m.json").write_text(json.dumps(man))
    (tmp_path / "p.json").write_text(json.dumps(preds))
    return tmp_path / "m.json", tmp_path / "p.json"


def test_score_external_predictions(tmp_path):
    m, p = manifest_and_predictions(tmp_path, 40.0)
    res = tb.score_predictions(json.loads(m.read_text()), json.loads(p.read_text()))
    assert [r["id"] for r in res] == ["a"] and res[0]["score"]["log_probs"]["rows"] == [(40.0, 40.0)] * 4
    assert tb.main(["score", "--manifest", str(m), "--predictions", str(p), "--out", str(tmp_path / "r.json")]) == 0
    rep = json.loads((tmp_path / "r.json").read_text())
    assert tb.studio_overall(rep)["median_start_err_ms"] == 40.0 and rep["excluded"] == [{"id": "b", "reason": "wholesale_shift"}]
    m2, p2 = manifest_and_predictions(tmp_path, 300.0)
    assert tb.main(["score", "--manifest", str(m2), "--predictions", str(p2)]) == 1
    with pytest.raises(ValueError):
        tb.score_predictions(json.loads(m.read_text()), {"schema": "nope", "files": {}})


def test_posteriors_doc(ref3):
    words, post = mb.synthetic_file(ref3, ikhlas(ref3)[:3], 80.0)
    doc = json.loads(json.dumps(tb.posteriors_doc("f", words, "ref_v3", post)))
    assert doc["schema"] == tb.POSTERIORS_SCHEMA and doc["words"][1][:3] == [112, 1, 2]
    assert doc["heads"]["log_probs"]["frameMs"] == 40.0 and doc["heads"]["timing_log_probs"]["frameMs"] == 20.0
    assert len(doc["heads"]["log_probs"]["logProbs"]) == len(post["log_probs"])


def test_stream_frames_trims_like_the_sdk():
    calls = []

    def step(x):
        calls.append(x.shape)
        return {"log_probs": np.zeros((8, 38), np.float32), "timing_log_probs": np.zeros((16, 38), np.float32)}

    out = mb.stream_frames(np.zeros((1000, 80), np.float32), 16, step)
    assert out["log_probs"].shape == (248, 38) and out["timing_log_probs"].shape == (496, 38)
    assert set(calls) == {(1, 45, 80)} and len(calls) == 31


# ---------------------------------------------------------------------------------------------------------------------
# Modal file CLI
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("flag", ["--dry-run", "--local-smoke"])
def test_modal_cli_local_modes(flag):
    res = subprocess.run([sys.executable, str(ROOT / "modal/v3_timing_bench.py"), flag], capture_output=True,
                         text=True, cwd=ROOT, timeout=600)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    out = json.loads(res.stdout)
    if flag == "--dry-run":
        assert out["volumesTouched"] is False and out["files"] == 60
        assert out["referenceTokens"]["112"]["ref_v3"]["words"] == 15
    else:
        assert out["checks"] and all(out["checks"].values())


def test_modal_cli_refuses_without_a_mode():
    res = subprocess.run([sys.executable, str(ROOT / "modal/v3_timing_bench.py")], capture_output=True, text=True,
                         cwd=ROOT)
    assert res.returncode != 0 and "--dry-run" in res.stderr
