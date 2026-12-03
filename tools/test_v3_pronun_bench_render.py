# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "soundfile", "pytest"]
# ///
"""Deterministic tests for the pronun-bench-v3 E3+++ renderer (tools/v3_pronun_bench_render.py and
modal/v3_pronun_bench_render.py) on synthetic multi-speaker donor audio.

    uv run --python 3.12 --with numpy --with scipy --with soundfile --with pytest pytest tools/test_v3_pronun_bench_render.py
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import subprocess
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODAL_FILE = ROOT / "modal/v3_pronun_bench_render.py"
_spec = importlib.util.spec_from_file_location("v3_pronun_bench_render_modal", MODAL_FILE)
M = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = M
_spec.loader.exec_module(M)
R = M.R  # the engine, as the Modal job loads it
import v3_pronun_bench as pb

PHONE_CATEGORIES = M.PHONE_CATEGORIES
REF, BL, _, _ = M.load_repo_assets(ROOT)
DEV = M.lab_reciters(BL, "dev")
EXAM = M.lab_reciters(BL, "eval")
PLAN = M.plan_synthetic(REF, {"dev": set(M.SMOKE_AYAHS)})


def plan(ayahs, split="dev"):
    return M.plan_synthetic(REF, {split: set(ayahs)})


def render(tmp: Path, rows, donors, split="dev", allow=False, verify=None):
    suite = tmp / M.BENCH[split]
    M.smoke_suite(suite, split)
    report = R.render_split(rows, donors, split, suite, BL, allow, verify)
    return suite, report, json.loads((suite / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def dev(tmp_path_factory):
    donors = M.synthetic_donors(REF, M.SMOKE_AYAHS, DEV[:2], "dev")
    return render(tmp_path_factory.mktemp("dev"), plan(M.SMOKE_AYAHS), donors)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2")


def by_pair(cases) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for c in cases:
        out.setdefault(c["pairId"], {})[c["kind"]] = c
    return out


def test_every_category_renders_one_to_one_pairs(dev):
    _, report, doc = dev
    cases = doc["cases"]
    assert {c["category"] for c in cases} == set(PHONE_CATEGORIES)
    pairs: dict[str, list] = {}
    for c in cases:
        pairs.setdefault(c["pairId"], []).append(c)
    assert len(pairs) == report["renderedPairs"] > 0
    for members in pairs.values():
        assert sorted(m["kind"] for m in members) == ["control", "error"]
        e, c = sorted(members, key=lambda m: m["kind"], reverse=True)
        assert (e["speaker"], e["clipId"], e["category"], e["subtype"]) == (c["speaker"], c["clipId"], c["category"],
                                                                            c["subtype"])
        assert c["asSaid"] == c["canonical"]
        # same host span: the error and its control are seamed at the same samples
        assert e["renderMeta"]["hostSpanMs"] == c["renderMeta"]["hostSpanMs"]
        assert e["renderMeta"]["editSpanMs"][0] == c["renderMeta"]["editSpanMs"][0]


def test_manifest_passes_validate(dev):
    _, _, doc = dev
    assert pb.validate([pb.parse_case(c) for c in doc["cases"]], BL) == []
    assert doc["synthetic"]["renderedPairs"] + doc["synthetic"]["skippedPairs"] == doc["synthetic"]["plannedPairs"]


def test_audio_is_nonempty_finite_and_matches_manifest(dev):
    suite, _, doc = dev
    for c in doc["cases"]:
        path = suite / c["audio"]
        with wave.open(str(path), "rb") as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16_000, 1, 2)
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32767
        assert len(x) > 1600 and np.isfinite(x).all() and np.sqrt(np.mean(x**2)) > 1e-3
        assert hashlib.sha256(path.read_bytes()).hexdigest() == c["sha256"]
        assert c["durationS"] == round(len(x) / 16_000, 4)


def test_splice_donors_never_cross_speaker_or_channel(dev):
    _, _, doc = dev
    spliced = [c for c in doc["cases"] if c["renderMeta"]["spliceDonor"]]
    assert {c["category"] for c in spliced} >= {"makharij", "harakat", "tafkheem"}
    for c in spliced:
        d = c["renderMeta"]["spliceDonor"]
        assert d["speaker"] == c["speaker"]
        assert d["clipId"].rsplit(".", 1)[1] == c["clipId"].rsplit(".", 1)[1]
    for c in doc["cases"]:
        if c["category"] in ("makharij", "harakat") and c["renderMeta"]["method"] == "splice":
            sub = c["subtype"].rpartition(":")[2]
            assert c["renderMeta"]["spliceDonor"]["phone"] == (sub[-1] if c["kind"] == "error" else sub[0])


def test_duration_edits_move_the_planned_way_and_controls_stay_neutral(dev):
    _, _, doc = dev
    by_pair: dict[str, dict] = {}
    for c in doc["cases"]:
        by_pair.setdefault(c["pairId"], {})[c["kind"]] = c
    seen = Counter()
    for p in by_pair.values():
        e, c = p["error"], p["control"]
        if c["renderMeta"]["method"] == "wsola":
            assert 0.92 <= c["renderMeta"]["scale"] <= 1.08
        if e["renderMeta"]["method"] != "wsola":
            continue
        shorter = e["subtype"] in ("dropped", "shortened") or e["subtype"].startswith("shortened:")
        lo, hi = R.SCALES[(e["category"], e["subtype"].split(":")[0])]
        assert lo <= e["renderMeta"]["scale"] <= hi
        assert (e["durationS"] < c["durationS"]) == shorter, e["id"]
        seen[e["category"]] += 1
    assert set(seen) == {"shadda", "madd", "ghunna"}


def test_cases_carry_the_multi_word_window_around_the_site(dev):
    _, _, doc = dev
    for c in doc["cases"]:
        m, s = c["renderMeta"], c["site"]
        keys = [tuple(k) for k in m["windowWords"]]
        assert keys[m["targetWordIndex"]] == (s["surah"], s["ayah"], s["word"]) == tuple(m["hostWord"])
        ayah = [(s["surah"], s["ayah"], w) for w in range(1, REF.words(s["surah"], s["ayah"]) + 1)]
        assert len(keys) == min(len(ayah), R.WINDOW_WORDS)  # a smoke donor is one whole-ayah run
        forms = dict(zip(ayah, (f for f, _ in R.run_forms(ayah))))
        canonical = "|".join(forms[k] for k in keys)
        assert c["canonical"] == canonical
        words = c["asSaid"].split("|")
        assert words[: m["targetWordIndex"]] + words[m["targetWordIndex"] + 1:] == \
            [forms[k] for i, k in enumerate(keys) if i != m["targetWordIndex"]]
        assert words[m["targetWordIndex"]] == next(r for r in PLAN if r["id"] == c["id"])["asSaid"]
        h0, h1 = m["hostWordSpanMs"]
        e0, e1 = m["editSpanMs"]
        snap = 1000 * M.R.snap.__globals__["SNAP_S"]  # phone cuts move to the nearest zero crossing
        assert 0 <= h0 and h0 - snap <= e0 <= e1 <= h1 + snap and h1 <= c["durationS"] * 1000
    assert Counter(c["canonical"].count("|") + 1 for c in doc["cases"]).most_common(1)[0][0] >= 3


def test_edit_span_is_exactly_where_error_and_control_differ(dev):
    """Outside [editSpanMs] +- the seam the error and its control clip are the same samples of host audio (aligned
    from the start before the edit and from the end after it), so the span marks the edit inside the window clip."""
    suite, _, doc = dev
    checked = Counter()
    for p in by_pair(doc["cases"]).values():
        e, c = p["error"], p["control"]
        xe, xc = read_wav(suite / e["audio"]), read_wav(suite / c["audio"])
        (a_e, b_e), (a_c, b_c) = ([round(t * 16) for t in x["renderMeta"]["editSpanMs"]] for x in (e, c))
        h = max(e["renderMeta"]["seamH"], c["renderMeta"]["seamH"]) + 2
        assert a_e == a_c
        assert np.array_equal(xe[: a_e - h], xc[: a_c - h]), e["id"]
        tail = min(len(xe) - b_e, len(xc) - b_c) - h
        assert tail > 0 and np.array_equal(xe[len(xe) - tail:], xc[len(xc) - tail:]), e["id"]
        assert abs((len(xe) - len(xc)) - ((b_e - a_e) - (b_c - a_c))) <= 4, e["id"]
        checked[e["category"]] += 1
    assert set(checked) == set(PHONE_CATEGORIES)


def test_every_category_passes_validate_and_scores_cleanly(dev):
    _, _, doc = dev
    cases = [pb.parse_case(c) for c in doc["cases"]]
    assert pb.validate(cases, BL) == []
    items = {}
    for c in cases:
        head = pb.HEADS.get(c.category)
        items[c.id] = {"phones": c.as_said, "inter1": c.as_said,
                       "heads": {head: float(c.kind == "error")} if head else {}}
    report = pb.score(cases, {"schema": pb.PREDICTIONS_SCHEMA, "mode": "raw", "items": items})
    assert report["overall"]["per"] == 0 and report["overall"]["inter1Honesty"] == 1.0
    assert report["overall"]["honestyPairs"] == sum(c.kind == "error" for c in cases if c.category in pb.IDENTITY)
    assert report["gates"]["pass"], report["gates"]


def with_cut(d, pred, ms=1440.2):
    """Donor d with every phone `pred(char)` re-aligned to `ms` long, as a pause-absorbing Viterbi path leaves it."""
    words = tuple(dataclasses.replace(w, phone_cuts_ms=tuple((t0, t0 + ms) if pred(c) else (t0, t1)
                                                            for c, (t0, t1) in zip(w.chars, w.phone_cuts_ms)))
                  for w in d.words)
    return dataclasses.replace(d, words=words)


def test_phone_duration_guard():
    w = R.Word((1, 1, 1), "قaلa", {"gem": "0000", "madd": "0000", "tafkheem": "2000", "ghunna": "0000",
                                   "qalqalah": "1000"}, ((399.8, 1840.0), (1840.0, 1900.0), (1900, 1980), (1980, 2060)))
    assert not R.phone_ok(w, 0)  # a 1.44 s ق swallowed a pause
    assert R.phone_ok(w, 1) and R.phone_ok(w, 2) and R.phone_ok(w, 3)
    assert not R.phone_ok(dataclasses.replace(w, phone_cuts_ms=((0, 10),) * 4), 0)  # 10 ms
    long_a = R.Word((1, 1, 1), "قA", {"gem": "00", "madd": "01", "tafkheem": "00", "ghunna": "00", "qalqalah": "00"},
                    ((0, 80), (80, 980)))
    assert R.phone_ok(long_a, 1) and not R.phone_ok(dataclasses.replace(long_a, phone_cuts_ms=((0, 80), (80, 1400))), 1)


def test_guard_rejects_pause_absorbing_hosts_and_donors():
    rows = [r for r in plan([(1, 1)]) if r["kind"] == "error" and r["category"] == "makharij"]
    row = rows[0]
    wi, pos = row["site"]["word"] - 1, row["site"]["pos"]
    host_ch, donor_ch = row["canonical"][pos], row["subtype"][-1]
    pool = M.synthetic_donors(REF, M.SMOKE_AYAHS, DEV[:1], "dev")
    di = next(i for i, d in enumerate(pool) if d.words[0].key[:2] == (1, 1))
    R.render_pair(row, pool, (di, wi), np.random.default_rng(0))  # renders while the cuts are sane
    bad_host = pool[:di] + [with_cut(pool[di], lambda c: c == host_ch)] + pool[di + 1:]
    with pytest.raises(R.NoDonor, match="sane phone range"):
        R.render_pair(row, bad_host, (di, wi), np.random.default_rng(0))
    bad_donors = [with_cut(d, lambda c: c == donor_ch) for d in pool]
    with pytest.raises(R.NoDonor, match="no same-speaker error donor"):
        R.render_pair(row, bad_donors, (di, wi), np.random.default_rng(0))


def test_control_check():
    assert R.control_check("بiسمi|لAهi", "بiسمiلAهi", (5, 9)) == (0.0, 0)
    per, host = R.control_check("بiسمi|لAهi", "بiسمi|لAهa", (5, 9))
    assert (round(per, 3), host) == (0.111, 1)
    per, host = R.control_check("بiسمi|لAهi", "تiسمi|لAهi", (5, 9))
    assert (round(per, 3), host) == (0.111, 0)
    assert R.control_check("بiسمi|لAهi", "بiسمiلAه", (5, 9))[1] == 1  # the host's last phone dropped
    assert R.control_check("بiسمi|لAهi", "", (5, 9)) == (1.0, 4)


def gate_case(tmp_path):
    """One makharij pair on 1:1 with a host recording for each of two dev reciters, and its unverified render."""
    rows = [r for r in plan([(1, 1)]) if r["category"] == "makharij"][:2]
    donors = M.synthetic_donors(REF, M.SMOKE_AYAHS, DEV[:2], "dev")
    _, _, doc = render(tmp_path / "plain", rows, donors)
    ctl = next(c for c in doc["cases"] if c["kind"] == "control")
    return rows, donors, ctl


def test_control_gate_falls_through_to_the_next_clean_host(tmp_path):
    rows, donors, first = gate_case(tmp_path)
    heard = iter(["ءaب", first["canonical"]])  # the first host's control is misheard, the next one is clean
    _, report, doc = render(tmp_path / "gated", rows, donors, verify=lambda wav: next(heard))
    assert report["rejectedControlPer"] == 1 and report["renderedPairs"] == 1 and report["controlVerified"]
    assert report["controlPerMedian"] == 0.0
    cases = doc["cases"]
    assert {c["speaker"] for c in cases} == set(DEV[:2]) - {first["speaker"]}
    assert all(c["renderMeta"]["controlPer"] == 0.0 for c in cases)
    assert pb.validate([pb.parse_case(c) for c in cases], BL) == []


def test_control_gate_rejects_high_per_and_host_word_misses(tmp_path):
    rows, donors, first = gate_case(tmp_path)
    m = first["renderMeta"]
    words = first["canonical"].split("|")
    t = m["targetWordIndex"]
    other = (t + 1) % len(words)
    miss_host = words[:t] + [words[t][:-1]] + words[t + 1:]  # one phone of the host word missing: low PER, rejected
    miss_other = words[:other] + [words[other][:-1]] + words[other + 1:]  # same PER elsewhere: kept
    for heard, kept in (("", False), ("|".join(miss_host), False), ("|".join(miss_other), True)):
        sub = tmp_path / f"v{len(heard)}{kept}"
        _, report, doc = render(sub, rows, donors, verify=lambda wav, h=heard: h)
        if kept:
            assert report["rejectedControlPer"] == 0 and report["renderedPairs"] == 1
            per = doc["cases"][0]["renderMeta"]["controlPer"]
            assert 0 < per <= R.MAX_CONTROL_PER
        else:
            assert report["rejectedControlPer"] == 2 and report["renderedPairs"] == 0
            assert all("control PER" in r for r in report["skipped"][0]["reasons"])


def test_render_is_deterministic_and_rerender_replaces(tmp_path):
    rows = [r for r in plan(M.SMOKE_AYAHS) if r["category"] in ("makharij", "qalqalah")][:24]
    donors = M.synthetic_donors(REF, M.SMOKE_AYAHS, DEV[:1], "dev")
    suite, _, first = render(tmp_path, rows, donors)
    again = R.render_split(rows, donors, "dev", suite, BL)
    second = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
    assert again["renderedPairs"] > 0
    assert [(c["id"], c["sha256"]) for c in first["cases"]] == [(c["id"], c["sha256"]) for c in second["cases"]]


def test_split_disjointness_rejects_wrong_split_donors(tmp_path):
    rows = plan([(112, 1)])
    for donors in (M.synthetic_donors(REF, [(112, 1)], EXAM[:1], "dev"),  # exam reciter labelled practice
                   M.synthetic_donors(REF, [(112, 1)], DEV[:1], "eval")):  # practice reciter from lab-exam
        with pytest.raises(R.FirewallError):
            render(tmp_path, rows, donors)
    with pytest.raises(R.FirewallError):  # eval plan rows in a dev render
        render(tmp_path, plan([(112, 1)], "eval"), M.synthetic_donors(REF, [(112, 1)], DEV[:1], "dev"))


def test_mixed_speaker_pool_is_rejected():
    rows = [r for r in plan([(112, 1)]) if r["kind"] == "error"]
    donors = M.synthetic_donors(REF, [(112, 1)], DEV[:2], "dev")
    with pytest.raises(R.FirewallError):
        R.render_pair(rows[0], donors, (0, rows[0]["site"]["word"] - 1), np.random.default_rng(0))


def test_frozen_eval_guard(tmp_path):
    rows = plan([(112, 1), (112, 3)], "eval")
    donors = M.synthetic_donors(REF, [(112, 1), (112, 3)], EXAM[:1], "eval")
    with pytest.raises(R.FirewallError, match="frozen"):
        render(tmp_path / "a", rows, donors, "eval")
    assert not (tmp_path / "a" / M.BENCH["eval"] / R.SYN_DIR).exists()
    suite, report, doc = render(tmp_path / "b", rows, donors, "eval", allow=True)
    assert report["renderedPairs"] > 0
    assert pb.validate([pb.parse_case(c) for c in doc["cases"]], BL) == []
    with pytest.raises(R.FirewallError, match="already has rendered"):
        R.render_split(rows, donors, "eval", suite, BL, True)


def test_missing_same_speaker_donor_is_skipped_not_borrowed(tmp_path):
    host = M.synthetic_donors(REF, [(1, 1)], DEV[:1], "dev")
    text = host[0].words
    present = {ch for w in text for ch in w.chars}
    rows = [r for r in plan([(1, 1)]) if r["category"] == "makharij" and r["subtype"][-1] not in present]
    assert rows
    other = M.synthetic_donors(REF, [(1, 6), (1, 7)], DEV[1:2], "dev")  # another reciter has the donor phones
    _, report, doc = render(tmp_path, rows, host + other)
    assert report["renderedPairs"] == 0 and doc["cases"] == []
    assert report["skippedPairs"] == len({r["pairId"] for r in rows})
    assert all("no same-speaker error donor" in s["reasons"][0] for s in report["skipped"])


@pytest.mark.parametrize("flag", ["--dry-run", "--local-smoke"])
def test_cli_exits_zero(flag):
    out = subprocess.run([sys.executable, str(MODAL_FILE), flag], capture_output=True, text=True, cwd=ROOT,
                         timeout=600, check=False)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]


def test_choose_excerpts_takes_hosts_and_same_voice_donors():
    ayahs = [(1, a) for a in range(1, 8)]
    sessions = []
    for k, rid in enumerate(DEV[:4]):
        said, t = [], 0.0
        for s, a in ayahs:
            for w in range(1, REF.words(s, a) + 1):
                said.append({"role": "ref", "at": {"surah": s, "ayah": a, "word": w}, "startS": t, "endS": t + 0.5})
                t += 0.6
        sessions.append({"id": f"sess{k}", "speaker": f"mp3quran-{rid.split(':')[1]}", "said": said})
    runs = M.lab_runs(sessions, REF)
    assert [len(r["keys"]) for r in runs] == [sum(REF.words(*sa) for sa in ayahs)] * 4  # 0.1 s gaps: one wasl run
    rows = [r for r in plan(ayahs) if r["category"] == "makharij"]
    picked = M.choose_excerpts(rows, runs, REF)
    assert all(len(e["keys"]) == M.MAX_EXCERPT_WORDS for e in picked)
    voices: dict[tuple, set] = {}
    for e in picked:
        voices.setdefault((e["speaker"], e["device"]), set()).update(map(tuple, e["keys"]))
    for r in (r for r in rows if r["kind"] == "error"):
        s, y = r["site"], r["subtype"][-1]
        site = (s["surah"], s["ayah"], s["word"])
        if not any(y in REF.word(*k)[0] for r in runs for k in r["keys"]):
            continue  # no reciter has the donor phone: the renderer reports this pair as skipped
        # renderable: some picked voice holds both the site word and a word with the donor phone
        assert any(site in ks and any(y in REF.word(*k)[0] for k in ks) for ks in voices.values()), r["id"]
    assert len({(e["session"], e["device"], e["keys"][0]) for e in picked}) == len(picked)


def test_lab_runs_split_at_pauses_and_label_iso_and_waqf_forms():
    words = [(1, 2, w) for w in range(1, 5)] + [(1, 3, 1), (1, 3, 2), (1, 5, 1)]
    times = [(0.0, 0.5), (0.55, 1.0), (1.05, 1.5), (2.0, 2.5), (2.55, 3.0), (3.05, 3.5), (3.55, 4.0)]
    said = [{"role": "ref", "at": {"surah": s, "ayah": a, "word": w}, "startS": t0, "endS": t1}
            for (s, a, w), (t0, t1) in zip(words, times)]
    said.insert(5, {"role": "extra", "startS": 3.02, "endS": 3.04})  # any other token ends a run
    runs = M.lab_runs([{"id": "s", "speaker": f"mp3quran-{DEV[0].split(':')[1]}", "said": said}], REF)
    assert [r["keys"] for r in runs] == [words[:3], words[3:5], words[5:6], words[6:]]  # pause, token, skip
    r0, r1 = runs[0], runs[1]
    assert (r0["roomBeforeS"], round(r0["roomAfterS"], 2)) == (0.0, 0.5)
    assert [f for f, _ in r0["forms"]] == ["ءaلحaمدu", "لiلAهi", "رaب"]  # waqf before the 0.5 s pause
    # iso onset after it, wasl into 1:3 (ayah-final `we` form, hamzat al-wasl dropped), waqf before the token
    assert [f for f, _ in r1["forms"]] == ["ءaلعAلaمIنa", "رaحمAن"]
    e = M.excerpt(r0, 1, "phone")
    assert e["startS"] == 0.0 and e["endS"] == pytest.approx(1.5 + min(M.PAD_S, 0.25))
