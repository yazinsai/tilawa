# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "pytest"]
# ///
"""Deterministic tests for the v3 data upgrades (PLAN-v3 §3.B, §3.C): E3+++ confusions, shadda / madd duration
pairs, non-speech `~` examples and speech_state, the OnlineE3PP support pool and modes, and PhoneAug's VTLP, NS
dropouts, source profiles and real codecs.

    uv run --with numpy --with scipy --with pytest pytest tools/test_v3_data_aug.py
"""

from __future__ import annotations

import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_e3pp as E  # noqa: E402
import v2_phone_aug as A  # noqa: E402
import v2_training_data as T  # noqa: E402
from test_v2_e3pp import REF, check_example, make_clip, no_repeats  # noqa: E402
from test_v2_phone_aug import ONSETS, banks, bursts, detect_onsets, lag_of, speechlike  # noqa: E402

SR = E.SR
KD = int(E.CFG.frame_ms * SR / 1000)


# ---------------------------------------------------------------- E3+++ confusions


def test_confusion_table_covers_the_14_learner_groups():
    groups = {"ق": "ك", "ص": "س", "ض": "دظ", "ط": "ت", "ح": "هخ", "ع": "ء", "ث": "ست", "ذ": "زد", "ظ": "زضذ",
              "خ": "غح", "غ": "قر", "ج": "شز", "ف": "ب", "ن": "م"}
    for a, bs in groups.items():
        for b in bs:
            assert b in E.CONSONANT_SWAPS[a] and a in E.CONSONANT_SWAPS[b]
    for a, bs in E.CONSONANT_SWAPS.items():
        assert a not in bs and len(set(bs)) == len(bs)
        assert all(E._kind(c) == "c" and c in E.CHAR_ID for c in a + bs)
    assert E.SWAPS["consonant"]["ظ"] == tuple(E.CONSONANT_SWAPS["ظ"]) and len(E.SWAPS["consonant"]["ظ"]) == 3
    assert {k: set(v) for k, v in E.SWAPS["vowel"].items()} == {
        "a": set("Aiu"), "A": {"a"}, "i": set("Iau"), "I": {"i"}, "u": set("Uai"), "U": {"u"}}


def test_no_repeat_tokens_across_ref_v3_edits():
    """Every edit kind on a spread of ref-v3 ayahs (every 40th): labels never repeat a token (`finish` raises if
    they would) and every example is internally consistent."""
    keys = list(REF)[::40]
    kinds = ("consonant", "vowel", *E.DURATION_EDITS, *E.AUX_EDITS)
    made = defaultdict(int)
    for g in range(0, len(keys), 8):
        clips = [make_clip(*k, phones=True) for k in keys[g : g + 8]]
        pool = E.ReciterPool(clips)
        for ci in range(len(clips)):
            for kind in kinds:
                pair = pool.minimal_pair(ci, kind, np.random.default_rng([g, ci]))
                if pair is None:
                    continue
                made[kind] += 1
                for ex in pair:
                    check_example(ex)
                    assert no_repeats(ex.text)
    assert all(made[k] >= 10 for k in kinds), dict(made)


# ---------------------------------------------------------------- duration pairs


def _pair_for(kind: str, seed: int = 0):
    keys = [(2, 255), (2, 2), (2, 5), (1, 7), (112, 3), (2, 21), (2, 6)]
    pool = E.ReciterPool([make_clip(*k, phones=True) for k in keys])
    for ci in range(len(keys)):
        pair = pool.minimal_pair(ci, kind, np.random.default_rng(seed))
        if pair is not None:
            return pair
    raise AssertionError(f"no {kind} candidate")


@pytest.mark.parametrize("kind", list(E.DURATION_EDITS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_duration_pair_labels_lengths_and_kd_mask(kind, seed):
    err, ctl = _pair_for(kind, seed)
    for ex in (err, ctl):
        check_example(ex)
    assert err.text == ctl.text and err.meta["edit"] == kind
    diff = {k: np.flatnonzero(err.aux[k] != ctl.aux[k]) for k in E.AUX}
    edited = diff["gem"] if kind != "madd_short" else diff["madd"]
    assert len(edited) == 1
    j = int(edited[0])
    ch = err.text[j]
    assert ch == err.meta["char"]
    if kind == "shadda_drop":
        assert (ctl.aux["gem"][j], err.aux["gem"][j]) == (1, 0)
    elif kind == "shadda_add":
        assert (ctl.aux["gem"][j], err.aux["gem"][j]) == (0, 1) and ch in E.CONTINUANTS
        assert err.text[j - 1] in E.VOWELS and err.text[j + 1] in E.VOWELS
    else:
        assert str(ctl.aux["madd"][j]) in E.LONG_MADD and err.aux["madd"][j] == 1 and ch in E.LONG
    assert set(diff["ghunna"]) <= ({j} if ch in "نم" else set())
    assert all(len(diff[k]) == 0 for k in ("tafkheem", "qalqalah"))

    # the edited phone is rescaled by the drawn factor (the control by its own), everything after it shifts
    (e0, e1), (c0, c1) = err.meta["edit_span_ms"], ctl.meta["edit_span_ms"]
    assert e0 == c0
    lo, hi = E.DURATION_EDITS[kind]
    assert lo <= err.meta["scale"] <= hi and E.CONTROL_SCALE[0] <= ctl.meta["control_scale"] <= E.CONTROL_SCALE[1]
    src = (c1 - c0) / ctl.meta["control_scale"]
    assert (e1 - e0) == pytest.approx(src * err.meta["scale"], abs=0.2)
    delta = (e1 - e0) - (c1 - c0)
    assert (len(err.wav) - len(ctl.wav)) * 1000 / SR == pytest.approx(delta, abs=1e-6)
    w = err.meta["word"]
    np.testing.assert_allclose(err.word_ms[w + 1 :] - ctl.word_ms[w + 1 :], delta, atol=1e-6)
    np.testing.assert_allclose(err.word_ms[:w], ctl.word_ms[:w], atol=1e-9)

    # KD is masked over the whole edited phone in both, and only around it
    margin = E.CFG.kd_margin_ms + E.CFG.fade_ms + E.CFG.frame_ms
    for ex in (err, ctl):
        s0, s1 = ex.meta["edit_span_ms"]
        f0, f1 = np.arange(len(ex.kd_mask)) * E.CFG.frame_ms, (np.arange(len(ex.kd_mask)) + 1) * E.CFG.frame_ms
        assert np.all(ex.kd_mask[(f1 > s0) & (f0 < s1)] == 0)
        assert np.all(ex.kd_mask[(f1 < s0 - margin) | (f0 > s1 + margin)] == 1)


def test_duration_pair_needs_phone_cuts():
    pool = E.ReciterPool([make_clip(2, 255)])
    assert all(pool.minimal_pair(0, k, np.random.default_rng(0)) is None for k in E.DURATION_EDITS)


def test_stretch_is_length_exact():
    x = speechlike(0.2)
    for scale in (0.3, 0.45, 0.6, 1.0, 1.8, 2.3):
        y = E.stretch(x, scale)
        assert len(y) == round(len(x) * scale) and np.all(np.isfinite(y)) and np.max(np.abs(y)) <= 1.0


# ---------------------------------------------------------------- non-speech and speech_state


def test_speech_state_frames():
    s = E.speech_state(SR, [(100.0, 300.0), (600.0, 700.0)], [(300.0, 500.0)])
    assert s.dtype == np.int8 and len(s) == 50
    centres = (np.arange(50) + 0.5) * 20
    expect = np.where((centres >= 300) & (centres < 500), 2,
                      np.where(((centres >= 100) & (centres < 300)) | ((centres >= 600) & (centres < 700)), 1, 0))
    np.testing.assert_array_equal(s, expect)
    assert len(E.speech_state(SR + 1, [])) == 51


def test_noise_burst():
    rng = np.random.default_rng(0)
    for _ in range(5):
        b = E.noise_burst(rng)
        assert b.dtype == np.float32 and 150 * 16 <= len(b) <= 600 * 16 and np.all(np.isfinite(b))
        assert np.sqrt(np.mean(b.astype(np.float64) ** 2)) == pytest.approx(1.0, rel=1e-3)


@pytest.mark.parametrize("bank", [False, True])
def test_non_speech_example(bank):
    clip = make_clip(2, 3, gaps=[30, 400, 30, 30, 30, 30, 30, 0])  # real pause after word 1
    pool = E.ReciterPool([clip])
    events = [E.noise_burst(np.random.default_rng(9), (300.0, 300.0))] if bank else ()
    for seed in range(6):
        ex = pool.non_speech(0, np.random.default_rng(seed), events, n_events=(2, 2), p_silence=0.0)
        check_example(ex)
        words = ex.text.split("|")
        assert words.count("~") == 2 == ex.meta["events"].count("event" if bank else "burst")
        assert [w for w in words if w != "~"] == [f[0] for f in pool.labels[0]]  # every word keeps its label
        assert (ex.tokens == E.CHAR_ID["~"]).sum() == 2 and E.CHAR_ID["~"] == 37
        state = ex.speech_state
        assert len(state) == -(-len(ex.wav) // E.STATE_FRAME)
        centres = (np.arange(len(state)) + 0.5) * 20
        for w, (t0, t1), src in zip(words, ex.word_ms, ex.word_src):
            inside = (centres >= t0) & (centres < t1)
            assert np.all(state[inside] == (2 if w == "~" else 1))
            if w == "~":
                assert src == (0, 0, -1)
                f0 = np.arange(len(ex.kd_mask)) * E.CFG.frame_ms
                assert np.all(ex.kd_mask[(f0 + E.CFG.frame_ms > t0) & (f0 < t1)] == 0)
        assert (state == 0).any() and (ex.kd_mask == 1).any()


def test_non_speech_silence_only():
    clip = make_clip(1, 2)
    pool = E.ReciterPool([clip])
    ex = pool.non_speech(0, np.random.default_rng(0), p_silence=1.0, n_events=(1, 1))
    check_example(ex)
    assert ex.text == "|".join(f[0] for f in pool.labels[0]) and np.all(ex.kd_mask == 1)
    zeros = np.flatnonzero(ex.speech_state == 0)
    runs = np.split(zeros, np.flatnonzero(np.diff(zeros) > 1) + 1)
    assert max(len(r) for r in runs) >= 25  # >= 500 ms of silence frames
    assert set(np.unique(ex.speech_state)) == {0, 1}


def test_every_example_carries_speech_state():
    pool = E.ReciterPool([make_clip(1, a) for a in range(1, 5)])
    for ex in (pool.random_stream(np.random.default_rng(0)), pool.concat(0, 2, np.random.default_rng(0)),
               pool.repeat(1, "restart", np.random.default_rng(0))):
        assert len(ex.speech_state) == -(-len(ex.wav) // 320) and set(np.unique(ex.speech_state)) <= {0, 1}
        assert (ex.speech_state == 1).sum() > 0


# ---------------------------------------------------------------- OnlineE3PP


def _entry(clip: E.Clip, rec: str = "r1", wave: bool = True) -> dict:
    e = {"uid": f"{rec}-{clip.s}-{clip.a}", "bucket": "clean_mushaf", "bucket_canonical": "clean_mushaf",
         "reciter_id": rec, "surah": clip.s, "ayah": clip.a, "ayah_end": clip.a, "complete_ayah": True,
         "duration_s": 5.0, "waqf_final": True,
         "word_cuts_ms": [[i, c0, c1] for i, (c0, c1) in enumerate(clip.word_cuts_ms)]}
    if wave:
        e |= {"wave": clip.wav, "duration_s": len(clip.wav) / SR, "phone_cuts_ms": clip.phone_cuts_ms}
    return e


CFG = {"ref_v3_path": E.REF_PATH, "max_clip_s": 30}


def test_e3pp_modes_default_and_opt_in():
    entries = [_entry(make_clip(1, a, phones=True)) for a in range(1, 8)]
    default = T.online_entries(entries, CFG)
    assert {e["_e3pp"][1] for e in default if e.get("_e3pp")} == set(T.E3_MODES)
    v3 = T.online_entries(entries, {**CFG, "e3pp_modes": T.E3_MODES_V3})
    roles = defaultdict(set)
    for e in v3:
        if e.get("_e3pp"):
            roles[e["_e3pp"][1]].add(e["_e3pp"][2])
    assert set(roles) == set(T.E3_MODES_V3)
    assert all(roles[m] == ({0, 1} if m in T.PAIRED_MODES else {0}) for m in roles)
    assert T.e3pp_modes({"e3pp_modes": "foreign, shadda_drop"}) == ("foreign", "shadda_drop")
    with pytest.raises(ValueError):
        T.online_entries(entries, {**CFG, "e3pp_modes": ["consonant", "tafkheem"]})
    sampled = T.paired_bucket_sample(v3, list(range(len(entries), len(v3))), 400, np.random.default_rng(0))
    for m in T.PAIRED_MODES:
        r = [v3[i]["_e3pp"][2] for i in sampled if v3[i]["_e3pp"][1] == m]
        assert r.count(0) == r.count(1) > 0


def test_online_v3_modes_generate():
    keys = [(1, a) for a in range(1, 8)] + [(112, 3), (2, 6)]
    entries = [_entry(make_clip(*k, phones=True)) for k in keys]
    cfg = {**CFG, "e3pp_modes": T.E3_MODES_V3}
    entries = T.online_entries(entries, cfg)
    gen = T.OnlineE3PP(entries, cfg)
    host = "r1-1-1"
    for mode in ("shadda_drop", "shadda_add", "madd_short", "tafkheem_swap", "ghunna_drop", "qalqalah_drop"):
        err = gen.generate(next(e for e in entries if e.get("_e3pp") == (host, mode, 0)))
        ctl = gen.generate(next(e for e in entries if e.get("_e3pp") == (host, mode, 1)))
        assert err["e3pp_kind"] == "minimal_pair_error" and ctl["e3pp_kind"] == "minimal_pair_control"
        assert err["canonical_ref_v3_ids"] == ctl["ref_v3_ids"] == err["ref_v3_ids"]
        assert err["aux"] != ctl["aux"] and 0 in err["kd_mask_40ms"] and 0 in ctl["kd_mask_40ms"]
        for row in (err, ctl):
            assert len(row["speech_state_20ms"]) == -(-len(row["wave"]) // 320)
    row = gen.generate(next(e for e in entries if e.get("_e3pp") == (host, "foreign", 0)))
    assert row["e3pp_kind"] == "non_speech" and len(row["speech_state_20ms"]) == -(-len(row["wave"]) // 320)
    assert len(row["word_cuts_ms"]) == row["ref_v3_ids"].count(1) + 1


def test_foreign_uses_recorded_bank(tmp_path):
    bank = [np.full(4000, 0.1, np.float32), np.full(3000, -0.1, np.float32)]
    np.savez(tmp_path / "ns.npz", data=np.concatenate(bank).astype(np.float16), offsets=np.array([0, 4000, 7000]))
    entries = T.online_entries([_entry(make_clip(1, 2, phones=True))], {**CFG, "e3pp_modes": ["foreign"]})
    gen = T.OnlineE3PP(entries, {**CFG, "nonspeech_bank": str(tmp_path / "ns.npz")})
    assert [len(b) for b in gen.events()] == [4000, 3000]
    proxy = next(e for e in entries if e.get("_e3pp"))
    kinds = {k for s in range(6) for k in [gen.generate({**proxy, "uid": f"{proxy['uid']}:{s}"})["e3pp_kind"]]}
    assert kinds == {"non_speech"}


def _support_coverage(support: list[int], keys: list[tuple[int, int]]) -> set:
    clips_with = defaultdict(set)
    for i in support:
        for w in REF[keys[i]]["p"].split("|"):
            clips_with[w].add(i)
    covered = set()
    for w, hosts in clips_with.items():
        if len(hosts) < 2:
            continue
        for j, ch in enumerate(w):
            for cls, swaps in E.SWAPS.items():
                for to in swaps.get(ch, ()):
                    if clips_with.get(w[:j] + to + w[j + 1 :]):
                        covered.add((cls, ch, to))
    return covered


def test_support_pool_covers_every_contrast_in_the_repertoire():
    """A full-Quran reciter: the donor support pool must cover every swap contrast present in the repertoire (the v2
    collector stopped after one pair per swap class, i.e. 2 contrasts), within the clip cap."""
    keys = list(REF)
    entries = [_entry(E.Clip(np.zeros(1, np.float32), s, a, [(i * 10.0, i * 10.0 + 9) for i in range(len(REF[(s, a)]["w"]))], "r"),
                      rec="r", wave=False) for s, a in keys]
    gen = T.OnlineE3PP(entries, CFG)
    gen.pool("r", entries[0]["uid"], window=1)
    support = gen.support["r"]
    everything = _support_coverage(list(range(len(keys))), keys)
    assert len(everything) >= 40 and len(support) <= 128
    assert _support_coverage(support, keys) == everything
    small = T.OnlineE3PP(entries, {**CFG, "e3pp_support_max": 12, "e3pp_pairs_per_contrast": 1})
    small.pool("r", entries[0]["uid"], window=1)
    assert len(small.support["r"]) <= 12 and len(_support_coverage(small.support["r"], keys)) >= 3


# ---------------------------------------------------------------- PhoneAug: VTLP, dropouts, profiles, codecs


def harmonic(f0: float = 200.0, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 6)) * 0.2).astype(np.float32)


@pytest.mark.parametrize("alpha", [0.88, 0.95, 1.07, 1.14])
def test_vtlp_keeps_length_and_timing_and_scales_frequencies(alpha):
    x = harmonic()
    times = np.array([[100.0, 300.0], [500.0, 900.0]])
    y, t, f = A.vtlp_warp(x, alpha, times)
    assert len(y) == len(x) and y.dtype == np.float32 and np.array_equal(t, times) and f == pytest.approx(alpha, rel=0.01)
    spec = np.abs(np.fft.rfft(y[2000:-2000] * np.hanning(len(y) - 4000)))
    peak = np.argmax(spec) * SR / (len(y) - 4000)
    assert peak == pytest.approx(200 * f, rel=0.02)
    xb = bursts(ONSETS)
    yb, _, _ = A.vtlp_warp(xb, alpha)
    assert len(yb) == len(xb)
    np.testing.assert_allclose(detect_onsets(yb), ONSETS, atol=12.0)


def test_ns_dropouts_conf_is_frame_exact():
    x = speechlike(2.0)
    aug = A.PhoneAug(p_tempo=0, p_rir=0, p_noise=0, p_eq=0, p_agc=0, p_clip=0, p_band=0, p_codec=0, p_dropout=1.0)
    level = A.active_level(x)
    power = A._frames_power(x)
    for seed in range(8):
        r = aug(x, np.random.default_rng(seed))
        dips = r.params["dropout"]["dips"]
        assert 1 <= len(dips) <= 3 and len(r.wav) == len(x)
        hit = np.zeros(len(r.conf), bool)
        for t0, t1, d in dips:
            assert 20 - 1 <= t1 - t0 <= 60 + 1 and 10 <= d <= 30
            assert power[int((t0 + t1) / 2 // 20)] <= level * 0.1  # in noise / weak unvoiced frames
            hit[int(t0 // 20) : int(np.ceil(t1 / 20))] = True
        assert np.all(r.conf[~hit] == 1.0) and np.all(r.conf[hit] < 1.0)
        g = np.ones(len(x))
        nz = np.abs(x) > 1e-3
        g[nz] = r.wav[nz] / x[nz]
        for k in np.flatnonzero(hit):
            seg = slice(k * 320, (k + 1) * 320)
            if nz[seg].all():
                assert r.conf[k] == pytest.approx(g[seg].mean(), abs=1e-4)


def test_conf_target_gain_is_exact():
    g = np.ones(3200)
    g[640:960] = 0.1
    c = A.conf_target(np.ones(3200, np.float32), None, gain=g)
    np.testing.assert_allclose(c, [1, 1, 0.1, 1, 1, 1, 1, 1, 1, 1])


def test_source_profiles():
    noises, rirs = banks()
    full = dict(p_tempo=1, p_rir=1, p_noise=1, p_eq=1, p_agc=1, p_clip=1, p_band=1, p_codec=1, p_vtlp=1, p_dropout=1)
    aug = A.PhoneAug(noises, rirs, codec_backend="sim", **full)
    x = speechlike(0.5)
    for seed in range(6):
        r = aug(x, np.random.default_rng(seed), source="e3pp")
        assert {"rir", "noise", "eq", "dropout", "agc", "clip", "band", "codec", "vtlp"} <= set(r.params)
    # phone audio gets the same stages at the light profile's rates, so "undegraded" never identifies a source
    n, seen = 100, defaultdict(int)
    for seed in range(n):
        for src in ("phone_crowd", "learner_real"):
            r = aug(x[:4000], np.random.default_rng(seed), source=src)
            assert "vtlp" in r.params and abs(r.params["gain_db"]) <= 6
            for k in r.params:
                seen[k] += 1
    light = A.PROFILES["phone_crowd"]
    for stage, p in (("rir", light.room), ("noise", light.room), ("eq", light.device), ("band", light.device),
                     ("codec", light.codec), ("dropout", light.codec)):
        assert abs(seen[stage] / (2 * n) - p) < 0.1, (stage, seen[stage])
    # the full profile is exactly the profile-free chain
    for seed in range(4):
        a = A.PhoneAug(noises, rirs, codec_backend="sim")
        r0, r1 = a(x, np.random.default_rng(seed)), a(x, np.random.default_rng(seed), source="clean_mushaf")
        assert np.array_equal(r0.wav, r1.wav) and np.array_equal(r0.conf, r1.conf)
    half = A.PhoneAug(noises, rirs, codec_backend="sim", p_tempo=0, p_noise=1, p_rir=0, p_eq=0, p_agc=0, p_clip=0,
                      p_band=0, p_codec=0)
    rate = np.mean(["noise" in half(x[:1600], np.random.default_rng(s), source="broad_arabic").params for s in range(400)])
    assert 0.4 < rate < 0.6
    with pytest.raises(ValueError):
        aug(x, np.random.default_rng(0), source="studio")


@pytest.mark.parametrize("src", [None, *A.PROFILES])
def test_conf_length_always_matches_wav(src):
    noises, rirs = banks()
    aug = A.PhoneAug(noises, rirs, **{**A.V3, "codec_backend": "sim", "p_vtlp": 0.5, "p_dropout": 0.5})
    for seed in range(10):
        x = speechlike(0.3 + 0.137 * seed, seed)
        r = aug(x, np.random.default_rng(seed), times_ms=[[10.0, 20.0]], source=src)
        assert r.conf.dtype == np.float32 and len(r.conf) == -(-len(r.wav) // A.CONF_FRAME)
        assert 0 <= r.conf.min() <= r.conf.max() <= 1 and np.max(np.abs(r.wav)) <= 1.0


def test_real_opus_roundtrip_cached(tmp_path):
    if not any(e in A.encoders() for e in A._ENCODER["opus"]):
        pytest.skip("no ffmpeg opus encoder")
    x = speechlike()
    y, backend = A.codec(x, "opus", 24, cache_dir=tmp_path)  # auto prefers ffmpeg
    assert backend == "ffmpeg" and len(y) == len(x) and abs(lag_of(x, y)) <= 1 and np.corrcoef(x, y)[0, 1] > 0.6
    assert len(list(tmp_path.glob("*.npy"))) == 1 and not list(tmp_path.glob("*.tmp"))
    y2, _ = A.codec(x, "opus", 24, cache_dir=tmp_path)
    np.testing.assert_array_equal(y, y2)
    aug = A.PhoneAug(**{**A.V3, "p_tempo": 0, "p_eq": 0, "p_agc": 0, "p_clip": 0, "p_band": 0, "p_codec": 1,
                        "p_vtlp": 0, "p_dropout": 0, "codec_weights": {"opus": 1.0}})
    r = aug(x, np.random.default_rng(0))
    assert r.params["codec"]["backend"] == "ffmpeg" and 12 <= r.params["codec"]["kbps"] <= 48


def test_auto_codec_raises_on_ffmpeg_failure(monkeypatch):
    monkeypatch.setattr(A, "encoders", lambda: frozenset({"libopus"}))

    def boom(*_):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr(A, "_ffmpeg", boom)
    with pytest.raises(subprocess.CalledProcessError):
        A.codec(speechlike(0.5), "opus", 24)
    monkeypatch.setattr(A, "encoders", lambda: frozenset())
    assert A.codec(speechlike(0.5), "opus", 24)[1] == "sim"  # stand-in only when the encoder is missing


def test_paired_bucket_sample_respects_e3pp_mode_weights():
    import random
    from collections import Counter
    import v2_training_data as TD

    entries = []
    for h in range(4):
        for mode in TD.E3_MODES_V3:
            for role in range(2 if mode in TD.PAIRED_MODES else 1):
                entries.append({"uid": f"e3:{h}:{mode}:{role}", "_e3pp": (f"h{h}", mode, role)})
    sampled = TD.paired_bucket_sample(entries, list(range(len(entries))), 1000, random.Random(0),
                                      mode_weights=TD.E3_V3_MODE_WEIGHTS)
    counts = Counter(entries[i]["_e3pp"][1] for i in sampled)
    assert 220 <= counts["random"] <= 280
    assert 220 <= counts["consonant"] <= 280
    assert 130 <= counts["vowel"] <= 170
    for mode in TD.PAIRED_MODES:
        roles = [entries[i]["_e3pp"][2] for i in sampled if entries[i]["_e3pp"][1] == mode]
        assert roles.count(0) == roles.count(1) and len(roles) > 0

