# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "pytest"]
# ///
"""Deterministic tests for the E3++ generators (`tools/v2_e3pp.py`) on the frozen ref-v3.

    uv run --with numpy --with pytest pytest tools/test_v2_e3pp.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_e3pp as E  # noqa: E402

REF = E.load_ref()
SR = E.SR
FADE = int(E.CFG.fade_ms * SR / 1000)


def make_clip(s: int, a: int, rec: str = "r1", gaps=None, phones: bool = False, seed: int = 0) -> E.Clip:
    """Synthetic recording: distinct noise per word, `gaps[i]` ms after word i (default 30 ms = connected)."""
    ay = REF[(s, a)]
    n = len(ay["w"])
    rng = np.random.default_rng([s, a, seed])
    cuts, t = [], 120.0
    for i in range(n):
        d = float(rng.uniform(250, 450))
        cuts.append((t, t + d))
        t += d + (gaps[i] if gaps else 30.0)
    wav = (rng.standard_normal(int((t + 150) * SR / 1000)) * 1e-3).astype(np.float32)
    for c0, c1 in cuts:
        a0, a1 = int(c0 * SR / 1000), int(c1 * SR / 1000)
        wav[a0:a1] = (rng.standard_normal(a1 - a0) * 0.2).astype(np.float32)
    clip = E.Clip(wav, s, a, cuts, rec)
    if phones:
        pcuts = []
        for wi, (c0, c1) in enumerate(cuts):
            k = len(E.word_form(s, a, wi, wi == 0, wi == n - 1)[0])
            edges = np.linspace(c0, c1, k + 1)
            pcuts += list(zip(edges[:-1], edges[1:]))
        clip.phone_cuts_ms = pcuts
    return clip


def no_repeats(text: str) -> bool:
    return all(text[i] != text[i - 1] for i in range(1, len(text)))


def check_example(ex: E.Example) -> None:
    assert ex.wav.dtype == np.float32 and np.all(np.isfinite(ex.wav))
    assert no_repeats(ex.text) and "||" not in ex.text and not ex.text.startswith("|") and not ex.text.endswith("|")
    assert ex.tokens.tolist() == [E.COMPACT.index(c) + 1 for c in ex.text]
    assert all(1 <= t <= 37 for t in ex.tokens)
    for k in E.AUX:
        assert len(ex.aux[k]) == len(ex.tokens) and ex.aux[k].min() >= 0
        assert np.all(ex.aux[k][ex.tokens == 1] == 0)  # `|` carries no aux
    assert ex.aux["gem"].max() <= 1 and ex.aux["madd"].max() <= 7 and ex.aux["tafkheem"].max() <= 2
    assert len(ex.word_ms) == ex.text.count("|") + 1 == len(ex.word_src)
    assert np.all(ex.word_ms[:, 1] > ex.word_ms[:, 0]) and np.all(np.diff(ex.word_ms[:, 0]) > 0)
    assert ex.word_ms[-1, 1] <= len(ex.wav) * 1000 / SR
    assert len(ex.kd_mask) == -(-len(ex.wav) // int(E.CFG.frame_ms * SR / 1000))


def check_word_audio(ex: E.Example, clips: dict) -> None:
    """Every output word's interior is the source word's samples, at exactly the reported timestamp."""
    for (s, a, wi), (t0, t1) in zip(ex.word_src, ex.word_ms):
        c = clips[(s, a)]
        c0, c1 = c.word_cuts_ms[wi]
        assert t1 - t0 == pytest.approx(c1 - c0, abs=1e-6)
        src = c.wav[int(c0 * SR / 1000) + FADE : int(c1 * SR / 1000) - FADE]
        o = int(round((t0 - c0) * SR / 1000)) + int(c0 * SR / 1000) + FADE  # output offset of the source cut
        np.testing.assert_array_equal(ex.wav[o : o + len(src)], src)


# ---------------------------------------------------------------- forms


def test_word_forms_match_ref_v3_fields():
    for key in list(REF)[::25]:
        ay = REF[key]
        n = len(ay["w"])
        o = ay["o"] + [len(ay["p"]) + 1]
        joined = "|".join(E.word_form(*key, wi, wi == 0, wi == n - 1)[0] for wi in range(n))
        assert joined == ay["p"]  # ayah recited start-to-stop = the ref's continuous form
        for wi in range(n):
            for fresh in (False, True):
                for pausal in (False, True):
                    chars, aux = E.word_form(*key, wi, fresh, pausal)
                    assert no_repeats(chars) and all(len(x) == len(chars) for x in aux)
            assert E.word_form(*key, wi, wi == 0, True)[0] == ay["waqf"][wi][0]
            assert E.word_form(*key, wi, True, True)[0] == ay["iso"][wi][0]
            if wi < n - 1:
                assert E.word_form(*key, wi, wi == 0, False)[0] == ay["p"][o[wi] : o[wi + 1] - 1]
        assert E.word_form(*key, n - 1, n == 1, False)[0] == ay["we"]


def test_every_form_and_wasl_junction_in_the_quran_is_valid():
    """All 77,433 words in all 4 contexts and every within-surah ayah junction recited in wasl: no repeated or
    unknown token, aux 1:1 (word_form / _wasl_join raise otherwise)."""
    keys = list(REF)
    for k in keys:
        for wi in range(len(REF[k]["w"])):
            for fresh in (False, True):
                for pausal in (False, True):
                    E.word_form(*k, wi, fresh, pausal)
    n_junctions = 0
    for k0, k1 in zip(keys, keys[1:]):
        if k0[0] == k1[0]:
            n = len(REF[k0]["w"]) + len(REF[k1]["w"])
            ex = E.continuous_example(np.zeros(SR, np.float32), [k0, k1], [(i * 10, i * 10 + 9) for i in range(n)])
            assert no_repeats(ex.text)
            n_junctions += 1
    assert n_junctions == 6236 - 114


def test_pausal_aux_and_fresh_onset():
    chars, aux = E.word_form(1, 1, 3, False, True)  # ٱلرَّحِيمِ at the ayah end: madd aarid on the long ii
    assert chars == "رaحIم" and aux[1][chars.index("I")] == "5"
    chars, aux = E.word_form(1, 1, 3, False, False)  # same word continued (we): aarid -> tabii
    assert chars == "رaحIمi" and aux[1][chars.index("I")] == "1"
    chars, aux = E.word_form(112, 1, 2, True, False)  # ٱللَّهُ restarted after a pause: hamzat al-wasl returns
    assert chars == "ءaلAهu"
    mid = E.word_form(112, 4, 2, False, False)  # لَّهُۥ after يَكُن: idgham gemination from the previous word
    fresh = E.word_form(112, 4, 2, True, False)
    assert mid[0] == fresh[0] and mid[1][0][0] == "1" and fresh[1][0][0] == "0"
    chars, aux = E.word_form(112, 3, 1, False, True)  # يَلِدْ at a stop: qalqalah kubra on the final د
    assert chars.endswith("د") and aux[4][-1] == "2"


def test_wasl_join_rules():
    z = lambda c: (c, tuple("0" * len(c) for _ in E.AUX))  # noqa: E731
    cases = [
        ("ءaحaدuن", "لAهu", True, "ءaحaدuنi", "لAهu"),        # tanween + hamzat al-wasl: kasra
        ("فIهi", "لكiتAب", True, "فIهi", "لكiتAب"),
        ("مaفI", "لبaيت", True, "مaفi", "لبaيت"),              # long vowel shortens
        ("عaلaيهiم", "لكiتAب", True, "عaلaيهiمu", "لكiتAب"),   # mim al-jam' takes damma
        ("حaكIمuن", "بaل", False, "حaكIمuم", "بaل"),           # iqlab
        ("حaكIمuن", "يaوم", False, "حaكIمu", "يaوم"),          # idgham with ghunna
        ("حaكIمuن", "رaب", False, "حaكIمu", "رaب"),            # idgham without ghunna
        ("حaكIمuن", "ثuم", False, "حaكIمuں", "ثuم"),           # ikhfaa
        ("حaكIمuن", "عaلaيك", False, "حaكIمuن", "عaلaيك"),     # izhar
        ("ءaلaيهiم", "مaن", False, "ءaلaيهi", "مaن"),           # idgham shafawi
    ]
    for p, n, hw, ep, en in cases:
        (pc, pa), (nc, na) = E._wasl_join(z(p), z(n), hw)
        assert (pc, nc) == (ep, en), (p, n)
        assert all(len(x) == len(pc) for x in pa) and all(len(x) == len(nc) for x in na)
    (_, _), (_, na) = E._wasl_join(z("حaكIمuن"), z("يaوم"), False)
    assert na[0][0] == "1" and na[3][0] == "2"
    (_, pa), _ = E._wasl_join(z("حaكIمuن"), z("بaل"), False)
    assert pa[3][-1] == "2"


def test_continuous_example_wasl_vs_waqf():
    keys = [(112, 1), (112, 2)]
    connected = [(i * 300, i * 300 + 280) for i in range(6)]
    ex = E.continuous_example(np.zeros(SR * 3, np.float32), keys, connected)
    check_example(ex)
    assert ex.text == "قuل|هuوa|لAهu|ءaحaدuنi|لAهu|صaمaد"
    paused = connected[:4] + [(c0 + 800, c1 + 800) for c0, c1 in connected[4:]]
    ex = E.continuous_example(np.zeros(SR * 3, np.float32), keys, paused)
    assert ex.text == "قuل|هuوa|لAهu|ءaحaد|ءaلAهu|صaمaد"
    assert ex.kd_mask.min() == 1.0
    with pytest.raises(ValueError):
        E.continuous_example(np.zeros(SR, np.float32), keys, connected[:5])


# ---------------------------------------------------------------- (a) random streams


@pytest.fixture(scope="module")
def pool_clips():
    keys = [(1, a) for a in range(1, 8)] + [(112, a) for a in range(1, 5)] + [(2, a) for a in range(2, 6)]
    gaps = {(2, 3): [30, 400, 30, 30, 30, 30, 30, 0]}  # a real mid-ayah pause after word 1 of 2:3
    return {k: make_clip(*k, gaps=gaps.get(k)) for k in keys}


def test_random_stream_invariants(pool_clips):
    pool = E.ReciterPool(list(pool_clips.values()))
    assert pool.ctx[pool.by_key[(2, 3)]][1] == (False, True) and pool.ctx[pool.by_key[(2, 3)]][2] == (True, False)
    for seed in range(20):
        ex = pool.random_stream(np.random.default_rng(seed))
        check_example(ex)
        check_word_audio(ex, pool_clips)
        assert ex.kd_mask.min() == 1.0  # context seams are not masked by default
        assert len(ex.splices) == len(ex.word_ms) - 1
        for (s0, a0, _), (s1, a1, _) in zip(ex.word_src, ex.word_src[1:]):
            assert (s0, a0) != (s1, a1)
        words = ex.text.split("|")
        s, a, wi = ex.word_src[0]
        assert words[0] == E.word_form(s, a, wi, True, pool.ctx[pool.by_key[(s, a)]][wi][1] or len(words) == 1)[0]
        s, a, wi = ex.word_src[-1]
        assert words[-1] == E.word_form(s, a, wi, pool.ctx[pool.by_key[(s, a)]][wi][0], True)[0]
        assert words[-1] in REF[(s, a)]["waqf"][wi] or words[-1] in REF[(s, a)]["iso"][wi]


def test_random_stream_is_deterministic(pool_clips):
    pool = E.ReciterPool(list(pool_clips.values()))
    a, b = pool.random_stream(np.random.default_rng(7)), pool.random_stream(np.random.default_rng(7))
    assert a.text == b.text and np.array_equal(a.wav, b.wav) and np.array_equal(a.word_ms, b.word_ms)


def test_pool_rejects_mixed_reciters_and_bad_cuts():
    with pytest.raises(ValueError):
        E.ReciterPool([make_clip(1, 1, "r1"), make_clip(1, 2, "r2")])
    c = make_clip(1, 1)
    c.word_cuts_ms = c.word_cuts_ms[:-1]
    with pytest.raises(ValueError):
        E.ReciterPool([c])


# ---------------------------------------------------------------- (b) minimal pairs


def edit_ops(a: str, b: str) -> list[tuple[str, str]]:
    import difflib

    return [(a[i1:i2], b[j1:j2]) for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
            if t != "equal"]


def check_pair(err: E.Example, ctl: E.Example, host_text: str) -> None:
    check_example(err)
    check_example(ctl)
    assert ctl.text == host_text
    assert len(err.splices) == len(ctl.splices) >= 1
    assert err.splices[0][0] == ctl.splices[0][0]  # same left cut
    for ex in (err, ctl):  # KD masked exactly over [first seam - margin, last seam + margin]
        fs, m = int(E.CFG.frame_ms * SR / 1000), int(E.CFG.kd_margin_ms * SR / 1000)
        lo, hi = ex.splices[0][0] - m, ex.splices[-1][1] + m
        want = np.array([0.0 if (f + 1) * fs > lo and f * fs < hi else 1.0 for f in range(len(ex.kd_mask))])
        np.testing.assert_array_equal(ex.kd_mask, want)
        assert 0 < (ex.kd_mask == 0).sum() < len(ex.kd_mask)


@pytest.mark.parametrize("kind", ["consonant", "vowel"])
def test_phone_level_minimal_pair(kind):
    keys = [(1, a) for a in range(1, 8)] + [(112, a) for a in range(1, 5)] + [(2, a) for a in range(2, 6)]
    clips = [make_clip(*k, phones=True) for k in keys]
    pool = E.ReciterPool(clips)
    made = 0
    for seed in range(40):
        ci = seed % len(clips)
        r = pool.minimal_pair(ci, kind, np.random.default_rng(seed))
        if r is None:
            continue
        err, ctl = r
        host = "|".join(f[0] for f in pool.labels[ci])
        check_pair(err, ctl, host)
        assert err.meta["level"] == "phone" and len(err.splices) == 2
        ops = edit_ops(ctl.text, err.text)
        assert len(ops) == 1 and len(ops[0][0]) == len(ops[0][1]) == 1
        f, t = ops[0]
        assert t in E.SWAPS[kind][f] and (f, t) == (err.meta["from"], err.meta["to"])
        assert len(err.word_ms) == len(ctl.word_ms) == len(pool.labels[ci])
        # host audio before the edit is untouched in both
        a = err.splices[0][0] - FADE
        np.testing.assert_array_equal(err.wav[:a], clips[ci].wav[:a])
        np.testing.assert_array_equal(ctl.wav[:a], clips[ci].wav[:a])
        made += 1
    assert made >= 10


def _word_sub_pool():
    """Ayahs where one word form occurs twice and a one-swap neighbour form exists (searched in the frozen ref)."""
    keys = list(REF)[:400]
    occ: dict[str, list] = {}
    for k in keys:
        n = len(REF[k]["w"])
        for wi in range(n):
            occ.setdefault(E.word_form(*k, wi, wi == 0, wi == n - 1)[0], []).append(k)
    for f, ks in occ.items():
        if len(set(ks)) < 2:
            continue
        for j, ch in enumerate(f):
            for kind, sw in E.SWAPS.items():
                for to in sw.get(ch, ()):
                    alt = f[:j] + to + f[j + 1 :]
                    if alt in occ and set(occ[alt]) - set(ks):
                        return kind, sorted(set(ks[:2]) | {sorted(set(occ[alt]) - set(ks))[0]}), f
    raise AssertionError("no word-level minimal pair in the first 400 ayahs")


def test_word_level_minimal_pair():
    kind, keys, form = _word_sub_pool()
    clips = [make_clip(*k) for k in keys]
    pool = E.ReciterPool(clips)
    hosts = [i for i, c in enumerate(clips) if form in [f[0] for f in pool.labels[i]]]
    r = None
    for seed in range(50):
        r = pool.minimal_pair(hosts[seed % len(hosts)], kind, np.random.default_rng(seed))
        if r is not None:
            break
    assert r is not None
    err, ctl = r
    ci = pool.by_key[err.word_src[0][:2]]
    check_pair(err, ctl, "|".join(f[0] for f in pool.labels[ci]))
    assert err.meta["level"] == "word" and len(err.splices) == len(ctl.splices)
    ops = edit_ops(ctl.text, err.text)
    assert len(ops) == 1 and ops[0][1] in E.SWAPS[kind][ops[0][0]]
    w = err.meta["word"]
    assert err.word_src[w] != ctl.word_src[w] and err.word_src[w][:2] != err.word_src[0][:2]  # donors from other ayahs


@pytest.mark.parametrize("kind", ["omission", "addition"])
def test_omission_addition_pairs(pool_clips, kind):
    pool = E.ReciterPool(list(pool_clips.values()))
    for seed in range(12):
        ci = seed % len(pool.clips)
        r = pool.minimal_pair(ci, kind, np.random.default_rng(seed))
        if r is None:
            assert len(pool.labels[ci]) < 3
            continue
        err, ctl = r
        host = [f[0] for f in pool.labels[ci]]
        check_pair(err, ctl, "|".join(host))
        w = err.meta["word"]
        e = err.text.split("|")
        if kind == "omission":
            assert e == host[:w] + host[w + 1 :] and len(err.splices) == 1
        else:
            assert e[:w] + e[w + 1 :] == host and len(err.splices) == 2
        # same seam: identical audio up to the start of the first post-seam speech
        cut = min(err.splices[0][1], ctl.splices[0][1])
        np.testing.assert_array_equal(err.wav[:cut], ctl.wav[:cut])
        check_word_audio(err, pool_clips)
        check_word_audio(ctl, pool_clips)


TAJWEED_KEYS = [(2, 255), (2, 2), (2, 5), (1, 7), (112, 3), (2, 21), (2, 6)]
FLIPPED = {"tafkheem_swap": "tafkheem", "ghunna_drop": "ghunna", "qalqalah_drop": "qalqalah"}


@pytest.fixture(scope="module")
def tajweed_pool():
    return E.ReciterPool([make_clip(*k, phones=True) for k in TAJWEED_KEYS])


def host_aux(pool: E.ReciterPool, ci: int, key: str) -> np.ndarray:
    i = E.AUX.index(key)
    return np.array([int(d) for d in "0".join(f[1][i] for f in pool.labels[ci])], np.int8)


@pytest.mark.parametrize("kind", E.AUX_EDITS)
def test_tajweed_pair_flips_one_aux_label_and_keeps_text(tajweed_pool, kind):
    pool, key, made = tajweed_pool, FLIPPED[kind], 0
    for seed in range(4):
        for ci in range(len(pool.clips)):
            pair = pool.minimal_pair(ci, kind, np.random.default_rng(seed))
            if pair is None:
                continue
            err, ctl = pair
            host = "|".join(f[0] for f in pool.labels[ci])
            check_pair(err, ctl, host)
            assert err.text == ctl.text == host and err.meta["edit"] == kind and len(err.splices) == 2
            for k in E.AUX:  # the control keeps every label; the error flips exactly one
                np.testing.assert_array_equal(ctl.aux[k], host_aux(pool, ci, k))
                changed = np.flatnonzero(err.aux[k] != ctl.aux[k])
                assert len(changed) == (1 if k == key else 0)
            j = int(np.flatnonzero(err.aux[key] != ctl.aux[key])[0])
            ch, was, now = err.text[j], int(ctl.aux[key][j]), int(err.aux[key][j])
            assert ch == err.meta["char"]
            if kind == "tafkheem_swap":
                assert {was, now} == {0, 2} and (str(was), str(now)) == (err.meta["from"], err.meta["to"])
            elif kind == "ghunna_drop":
                assert (was, now) == (2, 0) and ctl.aux["gem"][j] == 0
            else:
                assert ch in E.QALQALAH and was in (1, 2) and now == 0
            # same host audio up to the edit, different audio inside it
            a = err.splices[0][0] - FADE
            np.testing.assert_array_equal(err.wav[:a], ctl.wav[:a])
            n = min(len(err.wav), len(ctl.wav))
            assert E.rms(err.wav[a:n] - ctl.wav[a:n]) > 1e-3
            made += 1
    assert made >= 3


def test_tafkheem_swap_needs_a_same_letter_opposite_class_donor():
    # 112:3 alone: its only tafkheem 0/2 phones have no same-letter, same-gem token of the other class
    pool = E.ReciterPool([make_clip(112, 3, phones=True)])
    assert pool.minimal_pair(0, "tafkheem_swap", np.random.default_rng(0)) is None
    assert pool.minimal_pair(0, "qalqalah_drop", np.random.default_rng(0)) is not None


@pytest.mark.parametrize("span_ms", [10.0, 450.0])
def test_phone_edits_skip_misaligned_spans(span_ms):
    clips = [make_clip(*k, phones=True) for k in TAJWEED_KEYS]
    kinds = (*E.DURATION_EDITS, *E.AUX_EDITS)
    assert all(any(E.ReciterPool(clips).minimal_pair(ci, k, np.random.default_rng(0)) for ci in range(len(clips)))
               for k in kinds)
    for c in clips:  # every phone too short (aligner squeezed it) or too long (absorbed a pause)
        c.phone_cuts_ms = [(t0, t0 + span_ms) for t0, _ in c.phone_cuts_ms]
    pool = E.ReciterPool(clips)
    blocked = kinds if span_ms < 100 else (*E.AUX_EDITS, "shadda_drop", "shadda_add")
    assert all(pool.minimal_pair(ci, k, np.random.default_rng(0)) is None for ci in range(len(clips)) for k in blocked)


def test_unknown_kind_raises(pool_clips):
    pool = E.ReciterPool(list(pool_clips.values()))
    with pytest.raises(ValueError):
        pool.minimal_pair(0, "swap", np.random.default_rng(0))


# ---------------------------------------------------------------- (c) concatenation and repeats


def test_concat_consecutive_ayahs(pool_clips):
    pool = E.ReciterPool(list(pool_clips.values()))
    ex = pool.concat(pool.by_key[(1, 2)], 3, np.random.default_rng(0))
    check_example(ex)
    check_word_audio(ex, pool_clips)
    assert ex.text == "|".join(REF[(1, a)]["p"] for a in (2, 3, 4))  # waqf ending + fresh onset at every junction
    assert len(ex.splices) == 2
    gaps = [ex.word_ms[i + 1, 0] - ex.word_ms[i, 1] for i in range(len(ex.word_ms) - 1)]
    assert sum(g >= E.CFG.ayah_gap_ms[0] for g in gaps) == 2
    assert pool.concat(pool.by_key[(1, 7)], 2, np.random.default_rng(0)) is None  # 1:8 does not exist


@pytest.mark.parametrize("kind", ["word", "restart"])
def test_learner_repeats(pool_clips, kind):
    pool = E.ReciterPool(list(pool_clips.values()))
    for seed in range(10):
        ci = pool.by_key[(2, 5)]
        ex = pool.repeat(ci, kind, np.random.default_rng(seed))
        check_example(ex)
        check_word_audio(ex, pool_clips)
        host = [f[0] for f in pool.labels[ci]]
        j, r = ex.meta["stop"], ex.meta["restart"]
        assert r <= j and ex.text.split("|") == host[: j + 1] + host[r:]
        if kind == "word":
            assert j == r
        assert len(ex.splices) == 1
