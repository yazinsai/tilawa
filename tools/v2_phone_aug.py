"""MEMS / WebRTC phone degradations + tempo/speed perturbation with warped alignments and a `conf` target.

PLAN-v2 Phase 1.3 / Ablation 4. For both the Super-Teacher and the Zipformer2 students. 16 kHz float32 in and out.

    aug = PhoneAug(noises=load_bank("/student/aug/noise.npz"), rirs=load_bank("/student/aug/rir.npz"))
    r = aug(wav, rng, times_ms=word_ms)     # r.wav, r.times_ms (warped), r.conf (20 ms frames), r.params

Chain (each stage drawn with its own probability): speed or tempo -> RIR -> background noise (SNR vs active speech)
-> MEMS mic EQ -> WebRTC-style AGC -> soft/hard clipping -> phone band -> codec (Opus / AAC / AMR-NB / AMR-WB via
ffmpeg, with a numpy/scipy fallback when ffmpeg or the encoder is missing). Every stage after the tempo change keeps
sample alignment (zero-phase filters, RIR from its direct path, codec delay removed by cross-correlation), so
`times_ms` only moves with the speed/tempo factor.

`conf` (one value per 20 ms frame, 0..1): ~1.0 for clean high-SNR audio; lowered smoothly by local SNR, clipping,
reverberation (C50), narrowband and low-bitrate codecs. ponytail: a hand-set proxy, not a learned quality model.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, istft, resample_poly, sosfiltfilt, stft

SR = 16_000
CONF_FRAME = 320  # 20 ms
BANDS = {"narrow": (250.0, 3600.0), "wide": (80.0, 7000.0)}
CODECS = ("opus", "aac", "amr_nb", "amr_wb")
_ENCODER = {"opus": ("libopus", "opus"), "aac": ("aac", "aac_at"), "amr_nb": ("libopencore_amrnb",), "amr_wb": ("libvo_amrwbenc",)}
_AMR_KBPS = {"amr_nb": (4.75, 5.15, 5.9, 6.7, 7.4, 7.95, 10.2, 12.2),
             "amr_wb": (6.6, 8.85, 12.65, 14.25, 15.85, 18.25, 19.85, 23.05, 23.85)}


def load_bank(path: str | Path) -> list[np.ndarray]:
    """A `tilawa-student` aug bank (`aug/noise.npz`, `aug/rir.npz`: fp16 `data` + `offsets`) as float32 clips."""
    z = np.load(path)
    d, o = z["data"], z["offsets"]
    return [d[o[i] : o[i + 1]].astype(np.float32) for i in range(len(o) - 1)]


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


def _frames_power(x: np.ndarray, n: int = CONF_FRAME) -> np.ndarray:
    pad = np.pad(np.asarray(x, np.float64), (0, -len(x) % n))
    return np.mean(pad.reshape(-1, n) ** 2, axis=1)


def active_level(x: np.ndarray) -> float:
    """Mean power of the 20 ms frames within 30 dB of the loudest one (active speech level)."""
    p = _frames_power(x)
    if not len(p) or p.max() <= 0:
        return 0.0
    return float(p[p >= p.max() * 1e-3].mean())


# ---------------------------------------------------------------- tempo / speed


def speed(x: np.ndarray, factor: float, times_ms=None):
    """Speed perturbation (pitch moves with it) by polyphase resampling. Returns (y, times_ms', exact factor).

    The factor is snapped to a ratio up/down with denominator <= 100; the time warp t' = t * up / down is exact."""
    r = Fraction(1 / factor).limit_denominator(100)  # output/input length ratio
    y = resample_poly(np.asarray(x, np.float64), r.numerator, r.denominator).astype(np.float32)
    t = None if times_ms is None else np.asarray(times_ms, float) * r.numerator / r.denominator
    return y, t, r.denominator / r.numerator


def tempo(x: np.ndarray, factor: float, times_ms=None, win: int = 512, tol: int = 128):
    """Pitch-preserving tempo change by WSOLA. Returns (y, times_ms / factor, factor).

    The time map is linear up to the similarity search: every output frame comes from within `tol` samples
    (8 ms) of its linear position, so warped times hold to about +-10 ms (search + overlap-add onset blur;
    below one 20 ms aux frame). Use `speed` where sample-exact warping matters."""
    x = np.asarray(x, np.float64)
    hop = win // 2
    n_out = int(round(len(x) / factor))
    xp = np.pad(x, (tol, win + tol + hop))
    w = np.hanning(win)
    out, norm = np.zeros(n_out + win), np.zeros(n_out + win)
    prev = 0
    for k in range(int(np.ceil(n_out / hop)) + 1):
        target = int(round(k * hop * factor))
        if k == 0 or target + tol + win > len(x) + tol + hop:
            pos = min(target, len(x))
        else:
            tmpl = xp[prev + hop + tol : prev + hop + tol + win]
            region = xp[target : target + 2 * tol + win]
            pos = target - tol + int(np.argmax(np.correlate(region, tmpl, "valid")))
        seg = xp[pos + tol : pos + tol + win]
        o = k * hop
        if o >= n_out + win:
            break
        m = min(win, len(out) - o, len(seg))
        out[o : o + m] += seg[:m] * w[:m]
        norm[o : o + m] += w[:m]
        prev = pos
    y = (out[:n_out] / np.maximum(norm[:n_out], 1e-3)).astype(np.float32)
    t = None if times_ms is None else np.asarray(times_ms, float) / factor
    return y, t, factor


# ---------------------------------------------------------------- acoustic + device chain


def apply_rir(x: np.ndarray, rir: np.ndarray) -> tuple[np.ndarray, float]:
    """Convolve from the RIR's direct path (no added delay), keep the clip's RMS. Returns (y, C50 dB)."""
    r = np.asarray(rir, np.float64)
    r = r[int(np.argmax(np.abs(r))) :]
    e = r * r
    c50 = 10 * np.log10(max(e[:800].sum(), 1e-12) / max(e[800:].sum(), 1e-12))
    y = fftconvolve(np.asarray(x, np.float64), r / np.sqrt(e.sum()))[: len(x)]
    return (y * _rms(x) / max(_rms(y), 1e-9)).astype(np.float32), float(c50)


def noise_at_snr(x: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """The `noise` clip looped from a random offset to len(x), scaled to `snr_db` below x's active speech level."""
    n = np.resize(np.roll(np.asarray(noise, np.float64), -int(rng.integers(len(noise)))), len(x))
    ps, pn = active_level(x), float(np.mean(n * n))
    if ps <= 0 or pn <= 0:
        return np.zeros(len(x), np.float32)
    return (n * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))).astype(np.float32)


def _biquad(kind: str, f0: float, gain_db: float, q: float) -> np.ndarray:
    """RBJ audio-EQ-cookbook biquad as one sos row."""
    A, w = 10 ** (gain_db / 40), 2 * np.pi * f0 / SR
    cw, al = np.cos(w), np.sin(w) / (2 * q)
    if kind == "peak":
        b, a = [1 + al * A, -2 * cw, 1 - al * A], [1 + al / A, -2 * cw, 1 - al / A]
    else:
        sq = 2 * np.sqrt(A) * al
        sgn = 1 if kind == "low" else -1
        b = [A * ((A + 1) - sgn * (A - 1) * cw + sq), sgn * 2 * A * ((A - 1) - sgn * (A + 1) * cw), A * ((A + 1) - sgn * (A - 1) * cw - sq)]
        a = [(A + 1) + sgn * (A - 1) * cw + sq, -sgn * 2 * ((A - 1) + sgn * (A + 1) * cw), (A + 1) + sgn * (A - 1) * cw - sq]
    return np.array(b + a) / a[0]


def mems_eq(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """MEMS mic response: low-cut, low/high shelves and 1-3 random resonances (zero-phase)."""
    p = {"hp_hz": float(rng.uniform(80, 200)), "low_db": float(rng.uniform(-6, 3)), "high_db": float(rng.uniform(-8, 6)),
         "peaks": [(float(rng.uniform(500, 6000)), float(rng.uniform(-6, 6)), float(rng.uniform(0.7, 3)))
                   for _ in range(int(rng.integers(1, 4)))]}
    sos = np.vstack([butter(2, p["hp_hz"], "high", fs=SR, output="sos"),
                     _biquad("low", float(rng.uniform(100, 400)), p["low_db"], 0.707)[None],
                     _biquad("high", float(rng.uniform(3000, 6000)), p["high_db"], 0.707)[None]]
                    + [_biquad("peak", f, g, q)[None] for f, g, q in p["peaks"]])
    return sosfiltfilt(sos, np.asarray(x, np.float64)).astype(np.float32), p


def agc(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """WebRTC-style AGC: 10 ms level tracker, fast attack / slow release gain toward a target -> gain pumping."""
    p = {"target_dbfs": float(rng.uniform(-18, -9)), "max_gain_db": float(rng.uniform(6, 30)),
         "attack_ms": float(rng.uniform(5, 20)), "release_ms": float(rng.uniform(50, 400))}
    n = 160
    lvl = np.sqrt(_frames_power(x, n)) + 1e-6
    want = np.minimum(10 ** (p["target_dbfs"] / 20) / lvl, 10 ** (p["max_gain_db"] / 20))
    att, rel = np.exp(-10 / p["attack_ms"]), np.exp(-10 / p["release_ms"])
    g = np.empty_like(want)
    cur = want[0]
    for i, w in enumerate(want):
        cur = (att if w < cur else rel) * cur + (1 - (att if w < cur else rel)) * w
        g[i] = cur
    gs = np.interp(np.arange(len(x)), np.arange(len(g)) * n + n / 2, g)
    return (np.asarray(x, np.float64) * gs).astype(np.float32), p


def clip_audio(x: np.ndarray, rng: np.random.Generator, mode: str | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Soft (tanh) or hard clipping after `drive_db` of gain. Returns (y, per-sample clipped mask, params)."""
    p = {"mode": mode or ("hard" if rng.random() < 0.5 else "soft"), "drive_db": float(rng.uniform(0, 12)),
         "ceiling": float(rng.uniform(0.5, 1.0))}
    y = np.asarray(x, np.float64) * 10 ** (p["drive_db"] / 20)
    c = p["ceiling"]
    clipped = np.abs(y) >= c
    y = np.clip(y, -c, c) if p["mode"] == "hard" else c * np.tanh(y / c)
    return y.astype(np.float32), clipped, p


def bandpass(x: np.ndarray, band: str) -> np.ndarray:
    """Phone band: narrowband 250-3600 Hz or wideband 80-7000 Hz, zero-phase."""
    return sosfiltfilt(butter(4, BANDS[band], "band", fs=SR, output="sos"), np.asarray(x, np.float64)).astype(np.float32)


# ---------------------------------------------------------------- codecs


@lru_cache(maxsize=1)
def encoders() -> frozenset[str]:
    """ffmpeg audio encoders available on this machine (empty if ffmpeg is missing)."""
    if not shutil.which("ffmpeg"):
        return frozenset()
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], check=False, capture_output=True, text=True).stdout
    return frozenset(line.split()[1] for line in out.splitlines() if line.strip()[:1] == "A" and len(line.split()) > 1)


def _codec_kbps(codec: str, kbps: float) -> float:
    if codec in _AMR_KBPS:  # AMR has fixed modes below 24 kbps: take the highest one not above `kbps`
        modes = _AMR_KBPS[codec]
        return max([m for m in modes if m <= kbps] or [modes[0]])
    return float(kbps)


def _align_to(x: np.ndarray, y: np.ndarray, max_lag: int = 4096) -> np.ndarray:
    """y shifted by the lag that best matches x, trimmed / zero-padded to len(x) (removes codec delay)."""
    m = min(len(x), len(y))
    if m == 0:
        return np.zeros(len(x), np.float32)
    c = fftconvolve(y[:m], x[:m][::-1].astype(np.float64))  # index m - 1 = zero lag
    lo, hi = max(0, m - 1 - max_lag), min(len(c), m + max_lag)
    lag = int(np.argmax(c[lo:hi])) + lo - (m - 1)
    y = y[lag:] if lag >= 0 else np.concatenate([np.zeros(-lag, y.dtype), y])
    return np.pad(y[: len(x)], (0, max(0, len(x) - len(y)))).astype(np.float32)


def _ffmpeg(x: np.ndarray, codec: str, kbps: float) -> np.ndarray:
    enc = next(e for e in _ENCODER[codec] if e in encoders())
    rate = {"amr_nb": "8000"}.get(codec, "16000")
    fmt = {"opus": "ogg", "aac": "adts", "amr_nb": "amr", "amr_wb": "amr"}[codec]
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
    coded = subprocess.run(base + ["-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0", "-ar", rate, "-c:a", enc,
                                   "-b:a", f"{kbps}k", "-f", fmt, "pipe:1"], input=pcm, capture_output=True, check=True).stdout
    dec = subprocess.run(base + ["-i", "pipe:0", "-f", "s16le", "-ar", str(SR), "-ac", "1", "pipe:1"],
                         input=coded, capture_output=True, check=True).stdout
    return _align_to(x, np.frombuffer(dec, "<i2").astype(np.float32) / 32768)


def codec_sim(x: np.ndarray, codec: str, kbps: float) -> np.ndarray:
    """numpy/scipy stand-in for a lossy speech codec: codec bandwidth, then 20 ms STFT with spectral holes below a
    bitrate-dependent dynamic range and log-magnitude quantization. ponytail: no real psychoacoustics or PLC."""
    bw = {"amr_nb": 3400.0, "amr_wb": 7000.0}.get(codec, min(7800.0, 3000.0 + 125.0 * kbps))
    y = sosfiltfilt(butter(6, bw, "low", fs=SR, output="sos"), np.asarray(x, np.float64))
    _, _, Z = stft(y, SR, nperseg=320, noverlap=160)
    mag, ph = np.abs(Z), np.angle(Z)
    db = 20 * np.log10(mag + 1e-9)
    dyn, step = 20.0 + 0.5 * kbps, 24.0 / np.sqrt(kbps)
    keep = db >= db.max(axis=0, keepdims=True) - dyn
    q = np.round(db / step) * step
    _, out = istft(np.where(keep, 10 ** (q / 20), 0.0) * np.exp(1j * ph), SR, nperseg=320, noverlap=160)
    return np.pad(out[: len(x)], (0, max(0, len(x) - len(out)))).astype(np.float32)


def codec(x: np.ndarray, name: str, kbps: float, cache_dir: str | Path | None = None, backend: str = "auto") -> tuple[np.ndarray, str]:
    """Encode + decode through `name` at `kbps`, sample-aligned to x. Returns (y, backend used: ffmpeg | sim).

    `cache_dir` memoizes results per (audio, codec, bitrate) on disk, so offline shards and repeated epochs never
    re-run ffmpeg for the same clip setting."""
    if name not in CODECS:
        raise ValueError(f"unknown codec {name!r}")
    x = np.asarray(x, np.float32)
    kbps = _codec_kbps(name, kbps)
    use = "ffmpeg" if backend in ("auto", "ffmpeg") and any(e in encoders() for e in _ENCODER[name]) else "sim"
    if backend == "ffmpeg" and use != "ffmpeg":
        raise RuntimeError(f"no ffmpeg encoder for {name}")
    path = None
    if cache_dir is not None:
        key = hashlib.sha1(x.tobytes() + f"{name}:{kbps}:{use}".encode()).hexdigest()
        path = Path(cache_dir) / f"{key}.npy"
        if path.exists():
            return np.load(path), use
    try:
        y = _ffmpeg(x, name, kbps) if use == "ffmpeg" else codec_sim(x, name, kbps)
    except subprocess.CalledProcessError:
        if backend == "ffmpeg":
            raise
        y, use = codec_sim(x, name, kbps), "sim"
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, y)
    return y, use


# ---------------------------------------------------------------- conf target + pipeline


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def conf_target(speech: np.ndarray, noise: np.ndarray | None, clipped: np.ndarray | None = None,
                quality: float = 1.0) -> np.ndarray:
    """Per-20 ms-frame reliability in [0, 1]: local SNR (frame noise power vs the utterance's active speech level)
    x clipping x a global `quality` factor (reverb, band, codec), lightly smoothed. Clean input gives 1.0."""
    n_frames = -(-len(speech) // CONF_FRAME)
    c = np.ones(n_frames)
    if noise is not None and np.any(noise):
        snr = 10 * np.log10(max(active_level(speech), 1e-12) / np.maximum(_frames_power(noise), 1e-12))
        c = c * _sigmoid((snr - 6.0) / 3.0) / _sigmoid((40 - 6.0) / 3.0)
    if clipped is not None and clipped.any():
        frac = np.mean(np.pad(clipped.astype(float), (0, -len(clipped) % CONF_FRAME)).reshape(-1, CONF_FRAME), axis=1)
        c = c * (1 - 0.8 * np.minimum(1.0, 5 * frac))
    c = c * quality
    if n_frames >= 3:
        c = np.convolve(np.pad(c, 1, mode="edge"), np.ones(3) / 3, "valid")
    return np.clip(c, 0.0, 1.0).astype(np.float32)


def codec_quality(name: str, kbps: float) -> float:
    q = {"amr_nb": 0.80, "amr_wb": 0.90}.get(name)
    return q if q is not None else float(np.clip(0.85 + 0.15 * (kbps - 16) / 48, 0.85, 1.0))


@dataclass
class AugResult:
    wav: np.ndarray
    times_ms: np.ndarray | None  # warped input times (same shape as given)
    conf: np.ndarray             # float32 per 20 ms frame of `wav`
    params: dict = field(default_factory=dict)


@dataclass
class PhoneAug:
    """The full phone chain with per-stage probabilities. Call with a Generator for deterministic output."""

    noises: Sequence[np.ndarray] = ()
    rirs: Sequence[np.ndarray] = ()
    p_tempo: float = 0.5              # tempo/speed change at all
    p_speed: float = 0.5              # of those, speed (resample, exact warp) vs WSOLA tempo (+-10 ms)
    tempo_range: tuple[float, float] = (0.85, 1.25)
    p_rir: float = 0.3
    p_noise: float = 0.6
    snr_db: tuple[float, float] = (0.0, 25.0)
    p_eq: float = 0.7
    p_agc: float = 0.5
    p_clip: float = 0.15
    p_band: float = 0.6
    p_narrow: float = 0.3             # of band-limited clips
    p_codec: float = 0.6
    codec_weights: dict = field(default_factory=lambda: {"opus": 0.45, "aac": 0.25, "amr_wb": 0.15, "amr_nb": 0.15})
    kbps: tuple[float, float] = (16.0, 64.0)
    cache_dir: str | None = None
    codec_backend: str = "auto"

    def __call__(self, wav, rng: np.random.Generator, times_ms=None) -> AugResult:
        x = np.asarray(wav, np.float32).reshape(-1)
        t = None if times_ms is None else np.asarray(times_ms, float)
        p: dict = {}
        q = 1.0
        if rng.random() < self.p_tempo:
            f = float(rng.uniform(*self.tempo_range))
            if abs(f - 1.0) >= 1e-4:
                if rng.random() < self.p_speed:
                    x, t, f = speed(x, f, t)
                    p["speed"] = f
                else:
                    x, t, f = tempo(x, f, t)
                    p["tempo"] = f
        if self.rirs and rng.random() < self.p_rir:
            i = int(rng.integers(len(self.rirs)))
            x, c50 = apply_rir(x, self.rirs[i])
            p["rir"], p["c50_db"] = i, c50
            q *= float(np.clip(0.7 + 0.015 * c50, 0.7, 1.0))
        speech, noise = x, None
        if self.noises and rng.random() < self.p_noise:
            i = int(rng.integers(len(self.noises)))
            p["noise"], p["snr_db"] = i, float(rng.uniform(*self.snr_db))
            noise = noise_at_snr(x, self.noises[i], p["snr_db"], rng)
            x = x + noise
        if rng.random() < self.p_eq:
            x, p["eq"] = mems_eq(x, rng)
        if rng.random() < self.p_agc:
            x, p["agc"] = agc(x, rng)
        clipped = None
        if rng.random() < self.p_clip:
            x, clipped, p["clip"] = clip_audio(x, rng)
        if rng.random() < self.p_band:
            p["band"] = "narrow" if rng.random() < self.p_narrow else "wide"
            x = bandpass(x, p["band"])
            q *= 0.85 if p["band"] == "narrow" else 0.97
        if rng.random() < self.p_codec:
            names = list(self.codec_weights)
            w = np.array([self.codec_weights[k] for k in names], float)
            name = names[int(rng.choice(len(names), p=w / w.sum()))]
            kbps = _codec_kbps(name, float(rng.uniform(*self.kbps)))
            x, backend = codec(x, name, kbps, self.cache_dir, self.codec_backend)
            p["codec"] = {"name": name, "kbps": kbps, "backend": backend}
            q *= codec_quality(name, kbps)
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak > 1.0:  # keep float output in range without changing alignment
            x = x / peak
        conf = conf_target(speech, noise, clipped, q)
        return AugResult(np.asarray(x, np.float32), t, conf, p)


def augment_batch(aug: PhoneAug, waves: Sequence[np.ndarray], seed: int, times_ms: Sequence | None = None,
                  workers: int = 4) -> list[AugResult]:
    """Augment a batch in parallel threads (ffmpeg runs out of process, so codec calls overlap). Item i uses
    Generator(seed, i), so results do not depend on `workers`."""
    def one(i):
        return aug(waves[i], np.random.default_rng([seed, i]), None if times_ms is None else times_ms[i])

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, range(len(waves))))
