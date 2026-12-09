# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "pytest"]
# ///
"""Deterministic tests for the phone / tempo augmentation chain (`tools/v2_phone_aug.py`).

    uv run --with numpy --with scipy --with pytest pytest tools/test_v2_phone_aug.py

ffmpeg codec tests run when the encoder is installed and skip otherwise; the numpy fallback is always tested.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_phone_aug as A  # noqa: E402

SR = A.SR


def speechlike(seconds: float = 3.0, seed: int = 0) -> np.ndarray:
    """Harmonic bursts (syllable-like) separated by silence."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    env = (np.sin(2 * np.pi * 3 * t) > 0.2).astype(float)
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.5 * t)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    x = sum(np.sin(k * ph) / k for k in range(1, 12)) * env * 0.25
    return (x + rng.standard_normal(len(t)) * 1e-4).astype(np.float32)


def bursts(onsets_ms, total_ms=3000, dur_ms=80):
    x = np.zeros(int(total_ms * SR / 1000), np.float32)
    for o in onsets_ms:
        a = int(o * SR / 1000)
        n = int(dur_ms * SR / 1000)
        x[a : a + n] = 0.5 * np.sin(2 * np.pi * 800 * np.arange(n) / SR)
    return x


def detect_onsets(x, thr=0.05):
    env = np.abs(x) > thr
    idx = np.flatnonzero(env[1:] & ~env[:-1]) + 1
    out, last = [], -10**9
    for i in idx:
        if i - last > SR * 0.04:
            out.append(i * 1000 / SR)
        last = i
    return np.array(out)


ONSETS = [200.0, 650.0, 1110.0, 1500.0, 2200.0]


# ---------------------------------------------------------------- tempo / speed


@pytest.mark.parametrize("factor", [0.85, 0.9, 1.1, 1.25])
def test_speed_warp_is_exact(factor):
    x = bursts(ONSETS)
    y, t, f = A.speed(x, factor, np.array(ONSETS))
    assert abs(f - factor) < 0.01
    assert len(y) == pytest.approx(len(x) / f, abs=1)
    np.testing.assert_allclose(t, np.array(ONSETS) / f, rtol=1e-12)
    np.testing.assert_allclose(detect_onsets(y), t, atol=1.0)  # within 1 ms of the warped time


@pytest.mark.parametrize("factor", [0.85, 1.25])
def test_tempo_warp_within_tolerance(factor):
    x = bursts(ONSETS)
    y, t, f = A.tempo(x, factor, np.array(ONSETS))
    assert f == factor and len(y) == round(len(x) / factor)
    np.testing.assert_allclose(t, np.array(ONSETS) / factor)
    got = detect_onsets(y)
    assert len(got) == len(ONSETS)
    assert np.max(np.abs(got - t)) <= 10.0  # WSOLA: +-8 ms search tolerance + overlap-add onset blur


def test_tempo_preserves_pitch():
    t = np.arange(SR * 2) / SR
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    y, _, _ = A.tempo(x, 1.2)
    f = np.fft.rfftfreq(len(y) - 2000, 1 / SR)[np.argmax(np.abs(np.fft.rfft(y[1000:-1000])))]
    assert abs(f - 440) < 3


# ---------------------------------------------------------------- stages keep alignment and bounds


def test_noise_at_requested_snr():
    rng = np.random.default_rng(0)
    x = speechlike()
    noise = rng.standard_normal(SR).astype(np.float32)
    for snr in (0.0, 10.0, 25.0):
        n = A.noise_at_snr(x, noise, snr, np.random.default_rng(1))
        got = 10 * np.log10(A.active_level(x) / np.mean(n.astype(np.float64) ** 2))
        assert got == pytest.approx(snr, abs=0.05)


def test_rir_and_filters_keep_alignment():
    rng = np.random.default_rng(0)
    x = bursts(ONSETS)
    rir = np.concatenate([np.zeros(40), [1.0], rng.standard_normal(1600) * np.exp(-np.arange(1600) / 300) * 0.3])
    y, c50 = A.apply_rir(x, rir)
    assert len(y) == len(x) and c50 > 0
    np.testing.assert_allclose(detect_onsets(y, 0.04), ONSETS, atol=1.5)
    for band in ("narrow", "wide"):
        np.testing.assert_allclose(detect_onsets(A.bandpass(x, band), 0.04), ONSETS, atol=2.0)
    y, p = A.mems_eq(x, rng)
    assert len(y) == len(x) and np.all(np.isfinite(y)) and 1 <= len(p["peaks"]) <= 3


def test_bandpass_limits():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(SR * 2).astype(np.float32)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    for band, (lo, hi) in A.BANDS.items():
        s = np.abs(np.fft.rfft(A.bandpass(x, band))) ** 2
        inside = s[(f > lo * 1.2) & (f < hi / 1.2)].mean()
        assert s[f < lo / 2].mean() < inside * 0.01 and s[f > min(hi * 1.3, 7900)].mean() < inside * 0.05


def test_agc_pumps_gain_within_limits():
    x = speechlike(4.0)
    x[: 2 * SR] *= 4.0  # loud then quiet
    x[2 * SR :] *= 0.05
    y, p = A.agc(x, np.random.default_rng(3))
    g_loud = A._rms(y[SR // 2 : 2 * SR]) / A._rms(x[SR // 2 : 2 * SR])
    g_quiet = A._rms(y[3 * SR :]) / A._rms(x[3 * SR :])
    assert g_quiet > g_loud
    assert g_quiet <= 10 ** (p["max_gain_db"] / 20) * 1.01


@pytest.mark.parametrize("mode", ["hard", "soft"])
def test_clipping_bounded(mode):
    x = speechlike() * 3
    y, clipped, p = A.clip_audio(x, np.random.default_rng(0), mode)
    assert np.max(np.abs(y)) <= p["ceiling"] + 1e-6 and clipped.any() and len(clipped) == len(x)


# ---------------------------------------------------------------- codecs


def lag_of(x, y):
    c = np.correlate(y[2000:6000], x[2000:6000], "full")
    return int(np.argmax(c)) - (4000 - 1)


@pytest.mark.parametrize("name", A.CODECS)
def test_codec_fallback_bounds(name):
    x = speechlike()
    y, backend = A.codec(x, name, 24, backend="sim")
    assert backend == "sim" and len(y) == len(x) and np.all(np.isfinite(y))
    assert np.corrcoef(x, y)[0, 1] > 0.6 and lag_of(x, y) == 0


@pytest.mark.parametrize("name,kbps", [("opus", 16), ("opus", 64), ("aac", 32), ("amr_nb", 12.2), ("amr_wb", 23.85)])
def test_codec_ffmpeg_aligned(name, kbps):
    if not any(e in A.encoders() for e in A._ENCODER[name]):
        pytest.skip(f"no ffmpeg encoder for {name}")
    x = speechlike()
    y, backend = A.codec(x, name, kbps, backend="ffmpeg")
    assert backend == "ffmpeg" and len(y) == len(x) and np.max(np.abs(y)) <= 1.0
    assert abs(lag_of(x, y)) <= 1  # codec delay removed
    assert np.corrcoef(x, y)[0, 1] > (0.4 if name.startswith("amr") else 0.6)  # CELP does not keep phase


def test_codec_auto_falls_back_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "encoders", lambda: frozenset())
    x = speechlike(1.0)
    y1, b1 = A.codec(x, "opus", 20, cache_dir=tmp_path)
    assert b1 == "sim" and len(list(tmp_path.glob("*.npy"))) == 1
    y2, _ = A.codec(x, "opus", 20, cache_dir=tmp_path)
    np.testing.assert_array_equal(y1, y2)
    with pytest.raises(RuntimeError):
        A.codec(x, "opus", 20, backend="ffmpeg")
    assert A._codec_kbps("amr_nb", 40) == 12.2 and A._codec_kbps("amr_wb", 16) == 15.85


# ---------------------------------------------------------------- conf target


def test_conf_target_bounds_and_ordering():
    x = speechlike()
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(SR).astype(np.float32)
    clean = A.conf_target(x, None)
    assert len(clean) == -(-len(x) // A.CONF_FRAME) and np.all(clean == 1.0)
    means = []
    for snr in (0, 5, 10, 15, 25):
        c = A.conf_target(x, A.noise_at_snr(x, noise, snr, np.random.default_rng(1)))
        assert c.min() >= 0 and c.max() <= 1
        means.append(c.mean())
    assert all(a < b for a, b in zip(means, means[1:]))
    assert means[0] < 0.3 and means[-1] > 0.98
    _, clipped, _ = A.clip_audio(x * 3, np.random.default_rng(0), "hard")
    assert A.conf_target(x, None, clipped).mean() < 1.0
    assert A.codec_quality("amr_nb", 12.2) < A.codec_quality("opus", 16) < A.codec_quality("opus", 64) == 1.0


# ---------------------------------------------------------------- pipeline


def banks():
    rng = np.random.default_rng(0)
    noises = [rng.standard_normal(SR * 2).astype(np.float32) for _ in range(3)]
    rirs = [np.concatenate([[1.0], rng.standard_normal(2000) * np.exp(-np.arange(2000) / 400) * 0.2]).astype(np.float32)]
    return noises, rirs


def test_pipeline_deterministic_bounded_and_warped():
    noises, rirs = banks()
    aug = A.PhoneAug(noises, rirs, codec_backend="sim")
    x = speechlike()
    times = np.array([[100.0, 400.0], [900.0, 1500.0]])
    for seed in range(12):
        r1 = aug(x, np.random.default_rng(seed), times)
        r2 = aug(x, np.random.default_rng(seed), times)
        assert np.array_equal(r1.wav, r2.wav) and np.array_equal(r1.conf, r2.conf)
        assert np.all(np.isfinite(r1.wav)) and np.max(np.abs(r1.wav)) <= 1.0
        assert len(r1.conf) == -(-len(r1.wav) // A.CONF_FRAME) and 0 <= r1.conf.min() <= r1.conf.max() <= 1
        f = r1.params.get("speed", r1.params.get("tempo", 1.0))
        np.testing.assert_allclose(r1.times_ms, times / f, rtol=1e-9)
        assert len(r1.wav) == pytest.approx(len(x) / f, abs=2)


def test_pipeline_clean_conf_is_one():
    aug = A.PhoneAug(p_tempo=0, p_rir=0, p_noise=0, p_eq=1, p_agc=1, p_clip=0, p_band=0, p_codec=0)
    r = aug(speechlike(), np.random.default_rng(0))
    assert np.all(r.conf == 1.0) and r.times_ms is None


def test_pipeline_degraded_conf_lower():
    noises, _ = banks()
    hard = A.PhoneAug(noises, p_tempo=0, p_noise=1, snr_db=(0, 0.5), p_band=1, p_narrow=1, p_codec=1,
                      codec_weights={"amr_nb": 1.0}, codec_backend="sim")
    r = hard(speechlike(), np.random.default_rng(0))
    assert r.params["band"] == "narrow" and r.params["codec"]["name"] == "amr_nb"
    assert r.conf.mean() < 0.3


def test_augment_batch_matches_serial():
    noises, rirs = banks()
    aug = A.PhoneAug(noises, rirs, codec_backend="sim")
    waves = [speechlike(1.0, s) for s in range(4)]
    par = A.augment_batch(aug, waves, seed=5, workers=4)
    ser = A.augment_batch(aug, waves, seed=5, workers=1)
    for a, b in zip(par, ser):
        assert np.array_equal(a.wav, b.wav)


def test_load_bank_roundtrip(tmp_path):
    waves = [np.linspace(-1, 1, n).astype(np.float32) for n in (10, 25, 7)]
    lens = np.array([len(w) for w in waves])
    np.savez(tmp_path / "b.npz", data=np.concatenate(waves).astype(np.float16), offsets=np.concatenate([[0], np.cumsum(lens)]))
    got = A.load_bank(tmp_path / "b.npz")
    assert [len(g) for g in got] == [10, 25, 7] and got[0].dtype == np.float32
    np.testing.assert_allclose(got[1], waves[1], atol=1e-3)


def test_light_profile_is_lighter_than_full_but_not_off():
    """Phone-mic sources keep some room / device / codec degradation: with none, undegraded audio alone marked the
    phone_crowd bucket and teachers learned bucket-specific outputs from it."""
    light, full = A.PROFILES["phone_crowd"], A.PROFILES["clean_mushaf"]
    assert A.PROFILES["learner_real"] == light and A.PROFILES["e3pp"] == full
    for stage in ("room", "device", "codec"):
        assert 0 < getattr(light, stage) < getattr(full, stage)
    assert light.gain_db > 0
