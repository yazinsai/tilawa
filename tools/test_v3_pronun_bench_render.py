# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "soundfile", "pytest"]
# ///
"""Deterministic tests for the pronun-bench-v3 E3+++ renderer (tools/v3_pronun_bench_render.py and
modal/v3_pronun_bench_render.py) on synthetic multi-speaker donor audio.

    uv run --python 3.12 --with numpy --with scipy --with soundfile --with pytest pytest tools/test_v3_pronun_bench_render.py
"""

from __future__ import annotations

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


def plan(ayahs, split="dev"):
    return M.plan_synthetic(REF, {split: set(ayahs)})


def render(tmp: Path, rows, donors, split="dev", allow=False):
    suite = tmp / M.BENCH[split]
    M.smoke_suite(suite, split)
    report = R.render_split(rows, donors, split, suite, BL, allow)
    return suite, report, json.loads((suite / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def dev(tmp_path_factory):
    donors = M.synthetic_donors(REF, M.SMOKE_AYAHS, DEV[:2], "dev")
    return render(tmp_path_factory.mktemp("dev"), plan(M.SMOKE_AYAHS), donors)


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
    tokens = M.lab_tokens(sessions)
    rows = [r for r in plan(ayahs) if r["category"] == "makharij"]
    picked = M.choose_excerpts(rows, tokens, REF)
    voices: dict[tuple, set] = {}
    for t in picked:
        voices.setdefault((t["speaker"], t["device"]), set()).add(t["key"])
    for r in (r for r in rows if r["kind"] == "error"):
        s, y = r["site"], r["subtype"][-1]
        site = (s["surah"], s["ayah"], s["word"])
        if not any(y in REF.word(*t["key"])[0] for t in tokens):
            continue  # no reciter has the donor phone: the renderer reports this pair as skipped
        # renderable: some picked voice holds both the site word and a word with the donor phone
        assert any(site in ks and any(y in REF.word(*k)[0] for k in ks) for ks in voices.values()), r["id"]
    assert len({(t["session"], t["device"], t["key"], t["startS"]) for t in picked}) == len(picked)
