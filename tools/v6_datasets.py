"""Top-level picklable PyTorch Datasets & collate functions for clean-room Tilawa v6 training.

Kept at module top level so `torch.multiprocessing.spawn` + multi-worker `DataLoader`
pickles workers cleanly with zero nested-class errors.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch.utils.data import Dataset

from v2_phone_aug import PhoneAug, V3, load_bank
from v6_ctc_align import project_holds_to_20ms
from v6_features import compute_running_cmvn_82, extract_kaldi_fbank, slice_verifier_crop_82

# Authoritative ZERO-WSOLA clean-room augmentation config shared by stream, verifier, and teacher
# (both training and phone validation). Disables BOTH `p_tempo` and `p_vtlp` because `vtlp_warp()`
# calls WSOLA `tempo()` internally!
V6_ZERO_WSOLA_AUG: dict[str, Any] = {**V3, "p_tempo": 0.0, "p_vtlp": 0.0}
V6_ZERO_WSOLA_AUG_STRONG: dict[str, Any] = {
    **V3,
    "p_tempo": 0.0,
    "p_vtlp": 0.0,
    "p_rir": 0.55,
    "p_noise": 0.75,
    "snr_db": (-2.0, 22.0),
    "p_eq": 0.85,
    "p_agc": 0.65,
    "p_clip": 0.25,
    "p_band": 0.75,
    "p_codec": 0.75,
    "p_dropout": 0.25,
}


def _assert_zero_wsola_params(params: dict[str, Any]) -> None:
    for forbidden in ("tempo", "speed", "vtlp"):
        if forbidden in params:
            raise RuntimeError(f"Fail-closed: forbidden time-stretch/WSOLA transform {forbidden!r} fired in PhoneAug: {params}")


def trim_edge_silence(
    wav: np.ndarray,
    word_cuts: list[list[Any]],
    rng: random.Random,
    sr: int = 16000,
) -> tuple[np.ndarray, list[list[Any]]]:
    """Trim excess (>250ms) leading/trailing dead air using word cuts while keeping a natural 80-240ms margin."""
    if not word_cuts:
        return wav, word_cuts
    s0_ms = float(word_cuts[0][1])
    e0_ms = float(word_cuts[-1][2])
    dur_ms = len(wav) * 1000.0 / sr
    if e0_ms <= s0_ms or (s0_ms <= 250.0 and (dur_ms - e0_ms) <= 250.0):
        return wav, word_cuts
    m_lead = rng.uniform(60.0, 150.0)
    m_trail = rng.uniform(60.0, 150.0)
    lo_ms = max(0.0, s0_ms - m_lead) if s0_ms > 250.0 else 0.0
    hi_ms = min(dur_ms, e0_ms + m_trail) if (dur_ms - e0_ms) > 250.0 else dur_ms
    lo_i = max(0, int(round(lo_ms * sr / 1000.0)))
    hi_i = min(len(wav), int(round(hi_ms * sr / 1000.0)))
    if hi_i - lo_i < int(0.4 * sr):
        return wav, word_cuts
    shift_ms = lo_i * 1000.0 / sr
    trimmed = np.ascontiguousarray(wav[lo_i:hi_i], dtype=np.float32)
    shifted = [[c[0], max(0.0, float(c[1]) - shift_ms), max(0.0, float(c[2]) - shift_ms)] for c in word_cuts]
    return trimmed, shifted


def linear_resample_speed_perturb(
    wav: np.ndarray,
    t_ids: list[int],
    rng: random.Random,
    word_cuts: list[list[Any]] | None = None,
    lead_ms: float = 0.0,
    sr: int = 16000,
) -> tuple[np.ndarray, list[list[Any]] | None, float, float]:
    """Pure linear band-limited polyphase resampling speed perturbation (Ko et al., Interspeech 2015; ZERO WSOLA).

    Samples rational speed = down / 80 in [0.9125, 1.1125] (excluding 1.0, textbook Kaldi +/-10% band so vowel
    formants and durations stay within natural adult speech range), checks 40ms CTC min-frame safety,
    and scales word_cuts_ms and lead_ms by exact 1.0 / speed.
    """
    up = 80
    down = rng.randint(73, 89)
    if down == up:
        return wav, word_cuts, lead_ms, 1.0
    speed = down / float(up)
    new_n = int(math.ceil(len(wav) * up / down))
    if new_n < int(0.4 * sr):
        return wav, word_cuts, lead_ms, 1.0
    min_ctc = len(t_ids) + sum(1 for a, b in zip(t_ids, t_ids[1:]) if a == b)
    est_t10 = max(1, (new_n - 400) // 160 + 1)
    est_t20 = max(1, (est_t10 - 7) // 2)
    est_t40 = (est_t20 + 1) // 2
    if est_t40 < min_ctc + 4:
        return wav, word_cuts, lead_ms, 1.0
    out = np.ascontiguousarray(resample_poly(wav, up, down).astype(np.float32, copy=False), dtype=np.float32)
    new_lead = lead_ms / speed
    new_cuts = [[c[0], float(c[1]) / speed, float(c[2]) / speed] for c in word_cuts] if word_cuts else word_cuts
    return out, new_cuts, new_lead, speed


class _FlacShardReader:
    """Lazy per-worker tar file-handle LRU cache for O(1) FLAC byte-offset seeks."""

    def __init__(self, max_open: int = 24) -> None:
        self._max_open = max_open
        self._fhs: dict[str, Any] = {}

    def read_wav(self, rec: dict[str, Any]) -> np.ndarray:
        tar_p = rec["tar"]
        fh = self._fhs.get(tar_p)
        if fh is None:
            if len(self._fhs) >= self._max_open:
                old_k = next(iter(self._fhs))
                self._fhs.pop(old_k).close()
            fh = open(tar_p, "rb")
            self._fhs[tar_p] = fh
        fh.seek(int(rec["flac_offset"]))
        raw = fh.read(int(rec["flac_size"]))
        wav, _ = sf.read(io.BytesIO(raw), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return np.ascontiguousarray(wav, dtype=np.float32)


class CleanRoomStreamDataset(Dataset):
    """Streaming 4-head dataset: O(1) FLAC read + online PhoneAug + 25% scrambled concat + SpecAugment."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        ids_key: str,
        is_train: bool,
        seed: int,
        rank: int = 0,
        eval_phone: bool = False,
        teacher_hidden_dir: str = "",
        noise_path: str = "/data/v6-cleanroom/aug/noise.npz",
        rir_path: str = "/data/v6-cleanroom/aug/rir.npz",
        epoch_shared: Any = None,
        concat_prob: float = 0.25,
        max_concat_utts: int = 2,
        short_crop_prob: float = 0.0,
        phone_strong: bool = False,
    ) -> None:
        self.items = items
        self.ids_key = ids_key
        self.is_train = is_train
        self.seed = seed
        self.rank = rank
        self.eval_phone = eval_phone
        self.teacher_hidden_dir = teacher_hidden_dir
        self.noise_path = noise_path
        self.rir_path = rir_path
        self.epoch_shared = epoch_shared
        self.concat_prob = float(concat_prob)
        self.max_concat_utts = max(1, int(max_concat_utts))
        self.short_crop_prob = float(short_crop_prob)
        self.phone_strong = bool(phone_strong)
        self.epoch = 0
        self._reader: _FlacShardReader | None = None
        self._aug: PhoneAug | None = None
        self._noises: list[np.ndarray] | None = None

    def _init_worker(self) -> None:
        if self._reader is None:
            self._reader = _FlacShardReader(max_open=24)
            if self.noise_path and not Path(self.noise_path).is_file():
                raise FileNotFoundError(f"Fail-closed: missing clean-room noise bank {self.noise_path!r}")
            if self.rir_path and not Path(self.rir_path).is_file():
                raise FileNotFoundError(f"Fail-closed: missing clean-room RIR bank {self.rir_path!r}")
            noises = load_bank(self.noise_path) if self.noise_path else []
            rirs = load_bank(self.rir_path) if self.rir_path else []
            self._noises = noises
            # Strict ZERO-WSOLA clean-room augmentation: disable BOTH `p_tempo` AND `p_vtlp`
            # (v2_phone_aug.vtlp_warp calls WSOLA tempo() internally!). Identical for KD and no-KD runs!
            aug_cfg = V6_ZERO_WSOLA_AUG_STRONG if (self.is_train and self.phone_strong) else V6_ZERO_WSOLA_AUG
            self._aug = PhoneAug(noises=noises, rirs=rirs, **aug_cfg)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        self._init_worker()
        assert self._reader is not None and self._aug is not None and self._noises is not None
        cur_epoch = int(self.epoch_shared.value) if self.epoch_shared is not None else int(self.epoch)
        rng = random.Random(self.seed + cur_epoch * 1_000_003 + idx * 97 + self.rank * 13)
        rec = self.items[idx]
        wav = self._reader.read_wav(rec)
        t_ids = list(rec[self.ids_key])
        holds = rec["holds"]
        gem = [int(c) for c in holds["gem"]]
        nasal = [int(c) for c in holds["nasal"]]
        madd = [int(c) for c in holds["madd"]]
        sup = rec.get("supervise_holds") or {"gem": True, "nasal": True, "madd": True}
        sup_mask = [1.0 if sup.get("gem") else 0.0, 1.0 if sup.get("nasal") else 0.0, 1.0 if sup.get("madd") else 0.0]
        word_cuts = rec.get("word_cuts_ms") or []
        word_spans = rec.get("word_token_spans") or []

        if self.is_train and word_cuts:
            wav, word_cuts = trim_edge_silence(wav, word_cuts, rng)

        # Identical augmentation policy whether `teacher_hidden_dir` is set or empty (zero KD confounding!).
        # Clean-room online training augmentations: edge-silence trim, 25% scrambled concat, lead silence,
        # 55% pure linear band-limited resampling speed perturbation (Ko et al. 2015, ZERO WSOLA), and PhoneAug.
        was_concat = False
        if self.is_train and self.concat_prob > 0.0 and self.max_concat_utts > 1:
            max_gap = 19200 if self.concat_prob > 0.3 else 4800
            max_first_s = 18 if self.concat_prob > 0.3 else 12
            for _ci in range(self.max_concat_utts - 1):
                if len(wav) >= 16000 * max_first_s or rng.random() >= self.concat_prob:
                    break
                rec2 = self.items[rng.randrange(len(self.items))]
                if rec2.get("duration_s", 12.0) <= 12.0 and (rec2.get("supervise_holds") or {}).get("nasal") == sup.get("nasal"):
                    wav2 = self._reader.read_wav(rec2)
                    cuts2 = rec2.get("word_cuts_ms") or []
                    if cuts2:
                        wav2, cuts2 = trim_edge_silence(wav2, cuts2, rng)
                    if len(wav) + len(wav2) <= 16000 * 24:
                        gap_n = rng.randint(800, max_gap)
                        offset_ms = (len(wav) + gap_n) * 1000.0 / 16000.0
                        wav = np.concatenate([wav, np.zeros(gap_n, dtype=np.float32), wav2])
                        tok_off = len(t_ids)
                        t_ids = t_ids + list(rec2[self.ids_key])
                        h2 = rec2["holds"]
                        gem = gem + [int(c) for c in h2["gem"]]
                        nasal = nasal + [int(c) for c in h2["nasal"]]
                        madd = madd + [int(c) for c in h2["madd"]]
                        if word_cuts and cuts2:
                            word_cuts = list(word_cuts) + [[c[0], c[1] + offset_ms, c[2] + offset_ms] for c in cuts2]
                            word_spans = list(word_spans) + [[s + tok_off, e + tok_off] for s, e in rec2.get("word_token_spans", [])]
                        else:
                            word_cuts, word_spans = [], []
                        was_concat = True

        # Authentic short 1-4 word clip starts / abrupt stops (ZERO synthetic splices!) to match real short phone clips.
        if (
            self.is_train
            and not was_concat
            and self.short_crop_prob > 0.0
            and word_cuts
            and word_spans
            and len(word_cuts) == len(word_spans)
            and len(word_cuts) >= 4
            and rng.random() < self.short_crop_prob
        ):
            nw = len(word_cuts)
            span_w = rng.randint(1, min(4, nw - 1))
            w0 = 0 if rng.random() < 0.55 else rng.randint(0, nw - span_w)
            w1 = w0 + span_w - 1
            lo_ms = max(0.0, float(word_cuts[w0][1]) - rng.uniform(80.0, 200.0))
            hi_ms = min(len(wav) * 1000.0 / 16000.0, float(word_cuts[w1][2]) + rng.uniform(80.0, 220.0))
            lo_i = max(0, int(round(lo_ms * 16.0)))
            hi_i = min(len(wav), int(round(hi_ms * 16.0)))
            ts0, ts1 = word_spans[w0][0], word_spans[w1][1]
            cand_ids = t_ids[ts0:ts1]
            min_ctc = len(cand_ids) + sum(1 for a, b in zip(cand_ids, cand_ids[1:]) if a == b)
            est_t40 = max(1, (max(1, ((hi_i - lo_i) - 400) // 160 + 1) - 7) // 2 + 1) // 2
            if hi_i - lo_i >= int(0.45 * 16000) and len(cand_ids) >= 2 and est_t40 >= min_ctc + 4:
                shift_ms = lo_i * 1000.0 / 16000.0
                wav = np.ascontiguousarray(wav[lo_i:hi_i], dtype=np.float32)
                t_ids = cand_ids
                gem, nasal, madd = gem[ts0:ts1], nasal[ts0:ts1], madd[ts0:ts1]
                word_cuts = [[c[0] - w0, max(0.0, float(c[1]) - shift_ms), max(0.0, float(c[2]) - shift_ms)] for c in word_cuts[w0 : w1 + 1]]
                word_spans = [[a - ts0, b - ts0] for a, b in word_spans[w0 : w1 + 1]]
                was_concat = True  # frame timing shifted; disable aligned KD if any

        lead_ms = 0.0
        is_noise_lead = False
        if self.is_train and rng.random() < 0.35:
            pad_s = rng.uniform(0.15, 0.65)
            pad_n = int(pad_s * 16000)
            if self._noises and rng.random() < 0.4:
                nclip = self._noises[rng.randrange(len(self._noises))]
                if len(nclip) < pad_n:
                    nclip = np.tile(nclip, math.ceil(pad_n / max(1, len(nclip))))[:pad_n]
                else:
                    st = rng.randrange(0, len(nclip) - pad_n + 1)
                    nclip = nclip[st : st + pad_n]
                nclip = nclip * (0.05 / max(1e-4, float(np.sqrt(np.mean(nclip ** 2)))))
                wav = np.concatenate([nclip.astype(np.float32), wav])
                is_noise_lead = True
            else:
                wav = np.concatenate([np.zeros(pad_n, dtype=np.float32), wav])
            lead_ms = pad_s * 1000.0
            if word_cuts:
                word_cuts = [[c[0], c[1] + lead_ms, c[2] + lead_ms] for c in word_cuts]

        time_warped = False
        if self.is_train and rng.random() < 0.35:
            wav, wc_out, lead_ms, sp_f = linear_resample_speed_perturb(
                wav, t_ids, rng, word_cuts=word_cuts if word_cuts else None, lead_ms=lead_ms
            )
            if wc_out is not None:
                word_cuts = wc_out
            if abs(sp_f - 1.0) >= 1e-4:
                time_warped = True

        phys_snr = 1.0
        phys_clean = 1.0
        conf_20: np.ndarray | None = None
        p_phone = 0.92 if self.phone_strong else 0.85
        if (self.is_train and rng.random() < p_phone) or (not self.is_train and self.eval_phone):
            flat_times = [t for c in word_cuts for t in (c[1], c[2])] if word_cuts else None
            np_rng = np.random.default_rng(rng.randrange(1 << 62))
            res = self._aug(wav, np_rng, times_ms=flat_times, source=rec.get("bucket", "clean_mushaf"))
            _assert_zero_wsola_params(res.params)
            wav = res.wav
            conf_20 = res.conf
            warp_f = float(res.params.get("tempo", res.params.get("speed", 1.0)))
            if abs(warp_f - 1.0) >= 1e-4:
                time_warped = True
                # Faster speed (warp_f > 1) shortens elapsed timestamps: t' = t / warp_f!
                lead_ms = lead_ms / warp_f
            if flat_times is not None and res.times_ms is not None and len(res.times_ms) == len(flat_times):
                word_cuts = [[word_cuts[i][0], res.times_ms[2 * i], res.times_ms[2 * i + 1]] for i in range(len(word_cuts))]
            snr_db = res.params.get("snr_db")
            phys_snr = float(np.clip((float(snr_db) + 5.0) / 35.0, 0.0, 1.0)) if snr_db is not None else 1.0
            phys_clean = float(np.mean(conf_20)) if conf_20 is not None and len(conf_20) else 1.0

        fb = extract_kaldi_fbank(wav)
        t_10 = fb.size(0)
        t_20 = max(1, (t_10 - 7) // 2)
        t_40 = (t_20 + 1) // 2

        # Compute energy-based silence VAD labels BEFORE SpecAugment zeroes out frequency/time strips!
        vad = np.ones(t_20, dtype=np.int64)
        lead_f20 = min(t_20, int(round(lead_ms / 20.0)))
        if lead_f20 > 0:
            vad[:lead_f20] = 2 if is_noise_lead else 0
        fe = fb.mean(dim=-1).numpy()
        if len(fe) >= t_20 * 2:
            fe20 = fe[: t_20 * 2].reshape(t_20, 2).mean(axis=1)
            sil_thr = max(-14.5, float(np.percentile(fe20, 95)) - 6.5)
            vad[(fe20 < sil_thr) & (vad == 1)] = 0

        if self.is_train and fb.size(0) > 20:
            for _ in range(2):
                fw = rng.randint(0, 12)
                f0 = rng.randint(0, max(0, 80 - fw))
                fb[:, f0 : f0 + fw] = 0.0
            for _ in range(2):
                tw = rng.randint(0, min(25, fb.size(0) // 6))
                t0 = rng.randint(0, max(0, fb.size(0) - tw))
                fb[t0 : t0 + tw, :] = 0.0

        holds_20 = project_holds_to_20ms(
            t_ids, gem, nasal, madd, t_20, word_cuts_ms=word_cuts, word_token_spans=word_spans
        )
        sig_q = np.zeros((t_40, 2), dtype=np.float32)
        sig_q[:, 0] = phys_snr
        if conf_20 is not None and len(conf_20) > 0:
            idx40 = np.clip(np.arange(t_40) * 2, 0, len(conf_20) - 1)
            sig_q[:, 1] = np.clip(conf_20[idx40], 0.0, 1.0)
        else:
            sig_q[:, 1] = phys_clean

        # Only attach teacher hidden states when frame timing is 100% preserved (no concat, no lead shift, no speed warp)!
        kd_hidden = None
        if self.teacher_hidden_dir and not was_concat and lead_ms == 0.0 and not time_warped:
            kp = Path(self.teacher_hidden_dir) / f"{rec['uid'][:2]}" / f"{rec['uid']}.npz"
            if kp.is_file():
                z = np.load(kp)
                kd_hidden = {k: z[k].astype(np.float32) * float(z[f"{k}_scale"]) for k in ("12", "18") if k in z}

        return {
            "fbank": fb,
            "t_ids": torch.tensor(t_ids, dtype=torch.long),
            "vad": torch.from_numpy(vad),
            "holds": torch.from_numpy(holds_20),
            "holds_mask": torch.tensor(sup_mask, dtype=torch.float32),
            "sig_q": torch.from_numpy(sig_q),
            "kd_hidden": kd_hidden,
            "qalqalah_ctx": [int(c) for c in holds.get("qalqalah_ctx", "0" * len(t_ids))],
        }


def collate_stream_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    B = len(batch)
    max_t10 = max(b["fbank"].size(0) for b in batch)
    fb = torch.zeros(B, max_t10, 80, dtype=torch.float32)
    lens10 = torch.tensor([b["fbank"].size(0) for b in batch], dtype=torch.long)
    max_t20 = max(b["vad"].size(0) for b in batch)
    max_t40 = max(b["sig_q"].size(0) for b in batch)
    vad = torch.full((B, max_t20), -100, dtype=torch.long)
    holds = torch.zeros(B, max_t20, 3, dtype=torch.float32)
    holds_mask = torch.stack([b["holds_mask"] for b in batch], dim=0)
    sig_q = torch.zeros(B, max_t40, 2, dtype=torch.float32)
    targets = torch.cat([b["t_ids"] for b in batch], dim=0)
    t_lens = torch.tensor([b["t_ids"].size(0) for b in batch], dtype=torch.long)
    for i, b in enumerate(batch):
        fb[i, : b["fbank"].size(0)] = b["fbank"]
        vad[i, : b["vad"].size(0)] = b["vad"]
        holds[i, : b["holds"].size(0)] = b["holds"]
        sig_q[i, : b["sig_q"].size(0)] = b["sig_q"]
    return {
        "fbank": fb,
        "lens10": lens10,
        "targets": targets,
        "t_lens": t_lens,
        "vad": vad,
        "holds": holds,
        "holds_mask": holds_mask,
        "sig_q": sig_q,
        "kd_hidden": [b["kd_hidden"] for b in batch],
        "raw_ids": [b["t_ids"].tolist() for b in batch],
        "qalqalah_ctx": [b["qalqalah_ctx"] for b in batch],
    }


class CleanRoomCropDataset(Dataset):
    """Natural 1-3 word contiguous crops (plus 10% 4-5 word & 8% silence/noise gaps) with utterance running CMVN."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        ids_key: str,
        is_train: bool,
        seed: int,
        rank: int = 0,
        eval_phone: bool = False,
        noise_path: str = "/data/v6-cleanroom/aug/noise.npz",
        rir_path: str = "/data/v6-cleanroom/aug/rir.npz",
        use_context_mask: bool = False,
        epoch_shared: Any = None,
        mask_jitter_ms: float = 40.0,
        post_pause_prob: float = 0.0,
        long_crop_mode: bool = False,
        phone_strong: bool = False,
    ) -> None:
        self.items = items
        self.ids_key = ids_key
        self.is_train = is_train
        self.seed = seed
        self.rank = rank
        self.eval_phone = eval_phone
        self.noise_path = noise_path
        self.rir_path = rir_path
        self.use_context_mask = use_context_mask
        self.epoch_shared = epoch_shared
        self.mask_jitter_ms = float(mask_jitter_ms)
        self.post_pause_prob = float(post_pause_prob)
        self.long_crop_mode = bool(long_crop_mode)
        self.phone_strong = bool(phone_strong)
        self.epoch = 0
        self._reader: _FlacShardReader | None = None
        self._aug: PhoneAug | None = None
        self._noises: list[np.ndarray] | None = None

    def _init_worker(self) -> None:
        if self._reader is None:
            self._reader = _FlacShardReader(max_open=24)
            if self.noise_path and not Path(self.noise_path).is_file():
                raise FileNotFoundError(f"Fail-closed: missing clean-room noise bank {self.noise_path!r}")
            if self.rir_path and not Path(self.rir_path).is_file():
                raise FileNotFoundError(f"Fail-closed: missing clean-room RIR bank {self.rir_path!r}")
            noises = load_bank(self.noise_path) if self.noise_path else []
            rirs = load_bank(self.rir_path) if self.rir_path else []
            self._noises = noises
            # Strict ZERO-WSOLA verifier augmentation (disable BOTH `p_tempo` AND `p_vtlp`!).
            aug_cfg = V6_ZERO_WSOLA_AUG_STRONG if (self.is_train and self.phone_strong) else V6_ZERO_WSOLA_AUG
            self._aug = PhoneAug(noises=noises, rirs=rirs, **aug_cfg)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        self._init_worker()
        assert self._reader is not None and self._aug is not None and self._noises is not None
        cur_epoch = int(self.epoch_shared.value) if self.epoch_shared is not None else int(self.epoch)
        rng = random.Random(self.seed + cur_epoch * 1_000_003 + idx * 101 + self.rank * 19)
        rec = self.items[idx]
        wav = self._reader.read_wav(rec)
        t_ids = list(rec[self.ids_key])
        holds = rec["holds"]
        gem = [int(c) for c in holds["gem"]]
        nasal = [int(c) for c in holds["nasal"]]
        madd = [int(c) for c in holds["madd"]]
        sup = rec.get("supervise_holds") or {"gem": True, "nasal": True, "madd": True}
        sup_mask = [1.0 if sup.get("gem") else 0.0, 1.0 if sup.get("nasal") else 0.0, 1.0 if sup.get("madd") else 0.0]
        word_cuts = rec.get("word_cuts_ms") or []
        word_spans = rec.get("word_token_spans") or []

        if self.is_train and rng.random() < 0.08:
            dur_n = rng.randint(4800, 16000)
            if self._noises and rng.random() < 0.7:
                nclip = self._noises[rng.randrange(len(self._noises))]
                if len(nclip) < dur_n:
                    nclip = np.tile(nclip, math.ceil(dur_n / max(1, len(nclip))))[:dur_n]
                else:
                    st = rng.randrange(0, len(nclip) - dur_n + 1)
                    nclip = nclip[st : st + dur_n]
                scale = rng.uniform(0.002, 0.08) / max(1e-4, float(np.sqrt(np.mean(nclip ** 2))))
                swav = (nclip * scale).astype(np.float32)
            else:
                swav = np.random.default_rng(rng.randrange(1 << 30)).normal(0, 1e-4, size=dur_n).astype(np.float32)
            fb = extract_kaldi_fbank(swav)
            feats82 = compute_running_cmvn_82(fb)
            if self.use_context_mask:
                m_ch = torch.ones((feats82.size(0), 1), dtype=torch.float32)
                feats82 = torch.cat([feats82, m_ch], dim=-1)
            t20 = (feats82.size(0) + 1) // 2
            return {
                "feats82": feats82,
                "t_ids": torch.zeros(0, dtype=torch.long),
                "holds": torch.zeros(t20, 3, dtype=torch.float32),
                "holds_mask": torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
                "qual": torch.full((t20, 1), 0.15, dtype=torch.float32),
            }

        phys_qual = 1.0
        conf_20: np.ndarray | None = None
        p_phone = 0.92 if getattr(self, "phone_strong", False) else 0.85
        if (self.is_train and rng.random() < p_phone) or (not self.is_train and self.eval_phone):
            flat_times = [t for c in word_cuts for t in (c[1], c[2])] if word_cuts else None
            np_rng = np.random.default_rng(rng.randrange(1 << 62))
            res = self._aug(wav, np_rng, times_ms=flat_times, source=rec.get("bucket", "clean_mushaf"))
            _assert_zero_wsola_params(res.params)
            wav = res.wav
            conf_20 = res.conf
            if flat_times is not None and res.times_ms is not None and len(res.times_ms) == len(flat_times):
                word_cuts = [[word_cuts[i][0], res.times_ms[2 * i], res.times_ms[2 * i + 1]] for i in range(len(word_cuts))]
            phys_qual = float(np.mean(conf_20)) if conf_20 is not None and len(conf_20) else 1.0

        fb = extract_kaldi_fbank(wav)
        feats82_full = compute_running_cmvn_82(fb)
        t10_full = feats82_full.size(0)

        mask_lo10, mask_hi10 = 0, 0
        max_crop_10 = 950 if (self.is_train and self.long_crop_mode) else 600
        if word_cuts and word_spans and len(word_cuts) == len(word_spans):
            nw = len(word_cuts)
            if self.use_context_mask:
                if self.is_train and self.long_crop_mode:
                    span_w = rng.choices([1, 2, 3, 4, 5, 6, 7], weights=[15, 20, 35, 12, 8, 6, 4])[0]
                else:
                    # Match live 3-word phrase verification: 55% 3-word, 25% 2-word, 20% 1-word (conditional on available context)
                    span_w = rng.choices([1, 2, 3], weights=[20, 25, 55])[0] if self.is_train else min(nw, rng.choice([1, 2, 3]))
                span_w = min(nw, span_w)
                w0 = rng.randint(0, nw - span_w)
                w1 = w0 + span_w - 1
                pad_l = rng.uniform(80.0, 240.0) if self.is_train else 160.0
                pad_r = rng.uniform(80.0, 240.0) if self.is_train else 160.0
                # Shrink span_w if the acoustic span + padding would exceed max_crop_10 (NEVER train on truncated audio vs full text!)
                while w1 > w0:
                    span_frames = int(round((float(word_cuts[w1][2]) + pad_r - max(0.0, float(word_cuts[w0][1]) - pad_l)) / 10.0))
                    if span_frames <= max_crop_10:
                        break
                    w1 -= 1
                w_start_ms = float(word_cuts[w0][1])
                w_end_ms = float(word_cuts[w1][2])
                s_ms = max(0.0, w_start_ms - pad_l)
                e_ms = max(s_ms + 160.0, w_end_ms + pad_r)
                s10 = max(0, int(round(s_ms / 10.0)))
                e10 = min(t10_full, int(round(e_ms / 10.0)))
                if e10 - s10 < 16:
                    s10 = max(0, e10 - 16)
                    e10 = min(t10_full, s10 + 16)
                eff_max = max(max_crop_10, e10 - s10)
                crop82 = slice_verifier_crop_82(feats82_full, s10, e10, min_frames=16, max_frames=eff_max)
                # Realistic mask-edge jitter during training so the verifier tolerates streaming CTC jitter
                jm = self.mask_jitter_ms if self.is_train else 0.0
                mj_l = rng.uniform(-jm, jm) if jm > 0.0 else 0.0
                mj_r = rng.uniform(-jm, jm) if jm > 0.0 else 0.0
                mask_lo10 = max(0, min(crop82.size(0) - 1, int(round((w_start_ms + mj_l) / 10.0)) - s10))
                mask_hi10 = max(mask_lo10 + 1, min(crop82.size(0), int(round((w_end_ms + mj_r) / 10.0)) - s10))
                # Simulate post-pause Word-1 starts (silence in left context before target word) to eliminate Word-1 spikes!
                if self.is_train and self.post_pause_prob > 0.0 and mask_lo10 >= 6 and rng.random() < self.post_pause_prob:
                    crop82 = crop82.clone()
                    crop82[:mask_lo10, :80] = -1.5
                    crop82[:mask_lo10, 80] = 0.0
                    crop82[:mask_lo10, 81] = 0.0
            else:
                span_w = rng.choice([1, 2, 2, 3, 3, 4]) if (self.is_train and rng.random() < 0.90) else min(nw, rng.randint(1, min(5, nw)))
                span_w = min(nw, span_w)
                w0 = rng.randint(0, nw - span_w)
                w1 = w0 + span_w - 1
                jit_l, jit_r = (rng.uniform(-160.0, 120.0), rng.uniform(-120.0, 160.0)) if self.is_train else (-60.0, 60.0)
                while w1 > w0:
                    span_frames = int(round((float(word_cuts[w1][2]) + jit_r - max(0.0, float(word_cuts[w0][1]) + jit_l)) / 10.0))
                    if span_frames <= max_crop_10:
                        break
                    w1 -= 1
                s_ms = max(0.0, word_cuts[w0][1] + jit_l)
                e_ms = max(s_ms + 160.0, word_cuts[w1][2] + jit_r)
                s10 = max(0, int(round(s_ms / 10.0)))
                e10 = min(t10_full, int(round(e_ms / 10.0)))
                if e10 - s10 < 16:
                    s10 = max(0, e10 - 16)
                    e10 = min(t10_full, s10 + 16)
                eff_max = max(max_crop_10, e10 - s10)
                crop82 = slice_verifier_crop_82(feats82_full, s10, e10, min_frames=16, max_frames=eff_max)
                mask_lo10, mask_hi10 = 0, crop82.size(0)
            ts0 = word_spans[w0][0]
            ts1 = word_spans[w1][1]
            sub_ids = t_ids[ts0:ts1]
            sub_gem, sub_nasal, sub_madd = gem[ts0:ts1], nasal[ts0:ts1], madd[ts0:ts1]
            rel_cuts = [[c[0] - w0, max(0.0, c[1] - s10 * 10.0), max(0.0, c[2] - s10 * 10.0)] for c in word_cuts[w0 : w1 + 1]]
            rel_spans = [[a - ts0, b - ts0] for a, b in word_spans[w0 : w1 + 1]]
        else:
            # Unaligned utterance (already filtered to <= 5.5 s by trainer): NEVER truncate audio below full utterance!
            crop82 = slice_verifier_crop_82(feats82_full, 0, t10_full, min_frames=16, max_frames=max(max_crop_10, t10_full))
            s10 = 0
            mask_lo10, mask_hi10 = 0, crop82.size(0)
            sub_ids = t_ids
            sub_gem, sub_nasal, sub_madd = gem, nasal, madd
            rel_cuts, rel_spans = [], []

        if self.is_train and crop82.size(0) > 24:
            crop82 = crop82.clone()
            fw = rng.randint(0, 10)
            f0 = rng.randint(0, max(0, 80 - fw))
            crop82[:, f0 : f0 + fw] = 0.0
            tw = rng.randint(0, min(14, crop82.size(0) // 6))
            t0 = rng.randint(0, max(0, crop82.size(0) - tw))
            crop82[t0 : t0 + tw, :80] = 0.0

        if self.use_context_mask:
            m_ch = torch.zeros((crop82.size(0), 1), dtype=torch.float32)
            m_ch[mask_lo10:mask_hi10, 0] = 1.0
            crop_out = torch.cat([crop82, m_ch], dim=-1)
        else:
            crop_out = crop82

        t20 = (crop_out.size(0) + 1) // 2
        holds_20 = project_holds_to_20ms(sub_ids, sub_gem, sub_nasal, sub_madd, t20, word_cuts_ms=rel_cuts, word_token_spans=rel_spans)
        if self.use_context_mask:
            # Zero out holds outside target span so flanking words' ghunna/shadda/madd never leak!
            m_lo20 = mask_lo10 // 2
            m_hi20 = min(t20, (mask_hi10 + 1) // 2)
            holds_20[:m_lo20, :] = 0.0
            holds_20[m_hi20:, :] = 0.0
        qual_20 = np.full((t20, 1), phys_qual, dtype=np.float32)
        if conf_20 is not None and len(conf_20) > 0:
            s20 = s10 // 2
            idx_q = np.clip(s20 + np.arange(t20), 0, len(conf_20) - 1)
            qual_20[:, 0] = np.clip(conf_20[idx_q], 0.0, 1.0)

        return {
            "feats82": crop_out,
            "t_ids": torch.tensor(sub_ids, dtype=torch.long),
            "holds": torch.from_numpy(holds_20),
            "holds_mask": torch.tensor(sup_mask, dtype=torch.float32),
            "qual": torch.from_numpy(qual_20),
        }


def collate_crop_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    B = len(batch)
    max_t10 = max(b["feats82"].size(0) for b in batch)
    feat_d = batch[0]["feats82"].size(1)
    x = torch.zeros(B, max_t10, feat_d, dtype=torch.float32)
    l10 = torch.tensor([b["feats82"].size(0) for b in batch], dtype=torch.long)
    max_t20 = (max_t10 + 1) // 2
    holds = torch.zeros(B, max_t20, 3, dtype=torch.float32)
    holds_mask = torch.stack([b["holds_mask"] for b in batch], dim=0)
    qual = torch.zeros(B, max_t20, 1, dtype=torch.float32)
    targets = torch.cat([b["t_ids"] for b in batch], dim=0)
    t_lens = torch.tensor([b["t_ids"].size(0) for b in batch], dtype=torch.long)
    for i, b in enumerate(batch):
        x[i, : b["feats82"].size(0)] = b["feats82"]
        t20 = b["holds"].size(0)
        holds[i, :t20] = b["holds"]
        qual[i, :t20] = b["qual"]
    return {
        "feats82": x,
        "lens10": l10,
        "targets": targets,
        "t_lens": t_lens,
        "holds": holds,
        "holds_mask": holds_mask,
        "qual": qual,
        "raw_ids": [b["t_ids"].tolist() for b in batch],
    }


class CleanRoomTeacherDataset(Dataset):
    """Top-level picklable Dataset for independently redesigned `facebook/w2v-bert-2.0` teacher training & extraction."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        ids_key: str,
        is_train: bool,
        seed: int = 202606,
        rank: int = 0,
        eval_phone: bool = False,
        noise_path: str = "/data/v6-cleanroom/aug/noise.npz",
        rir_path: str = "/data/v6-cleanroom/aug/rir.npz",
        for_extract: bool = False,
        epoch_shared: Any = None,
        short_crop_prob: float = 0.0,
        concat_prob: float = 0.0,
        phone_strong: bool = False,
        speed_perturb_prob: float = 0.0,
    ) -> None:
        self.items = items
        self.ids_key = ids_key
        self.is_train = is_train
        self.seed = seed
        self.rank = rank
        self.eval_phone = eval_phone
        self.noise_path = noise_path
        self.rir_path = rir_path
        self.for_extract = for_extract
        self.epoch_shared = epoch_shared
        self.short_crop_prob = float(short_crop_prob)
        self.concat_prob = float(concat_prob)
        self.phone_strong = bool(phone_strong)
        self.speed_perturb_prob = float(speed_perturb_prob)
        self.epoch = 0
        self._reader: _FlacShardReader | None = None
        self._fe: Any = None
        self._aug: PhoneAug | None = None

    def _init_worker(self) -> None:
        if self._reader is None:
            from transformers import SeamlessM4TFeatureExtractor

            self._reader = _FlacShardReader(max_open=24)
            try:
                self._fe = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0", local_files_only=True)
            except Exception:
                self._fe = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
            if not self.for_extract:
                noises = load_bank(self.noise_path) if Path(self.noise_path).is_file() else []
                rirs = load_bank(self.rir_path) if Path(self.rir_path).is_file() else []
                # Strict ZERO-WSOLA teacher augmentation (disable BOTH `p_tempo` AND `p_vtlp`!).
                aug_cfg = V6_ZERO_WSOLA_AUG_STRONG if (self.is_train and self.phone_strong) else V6_ZERO_WSOLA_AUG
                self._aug = PhoneAug(noises=noises, rirs=rirs, **aug_cfg)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        self._init_worker()
        assert self._reader is not None and self._fe is not None
        rec = self.items[idx]
        wav = self._reader.read_wav(rec)
        if self.for_extract:
            feat = self._fe(wav, sampling_rate=16000, return_tensors="pt")["input_features"][0]
            return {"uid": rec["uid"], "feat": feat}

        assert self._aug is not None
        cur_epoch = int(self.epoch_shared.value) if self.epoch_shared is not None else int(self.epoch)
        rng = random.Random(self.seed + cur_epoch * 1_000_003 + idx * 41 + self.rank * 7)
        t_ids = list(rec[self.ids_key])
        holds = rec["holds"]
        gem = [int(c) for c in holds["gem"]]
        nasal = [int(c) for c in holds["nasal"]]
        madd = [int(c) for c in holds["madd"]]
        sup = rec.get("supervise_holds") or {"gem": True, "nasal": True, "madd": True}
        sup_m = [1.0 if sup.get("gem") else 0.0, 1.0 if sup.get("nasal") else 0.0, 1.0 if sup.get("madd") else 0.0]
        wc = list(rec.get("word_cuts_ms") or [])
        wspans = list(rec.get("word_token_spans") or [])

        if self.is_train and wc:
            wav, wc = trim_edge_silence(wav, wc, rng)

        # Anti-memorization honest-teacher training:
        # 1) Natural 1-4 word crops cut strictly on verified word boundaries (zero splices!) so
        #    w2v-bert-2.0 cannot use verse-level LM priors to hallucinate canonical phonemes.
        did_crop = False
        if (
            self.is_train
            and self.short_crop_prob > 0.0
            and wc
            and wspans
            and len(wc) == len(wspans)
            and len(wc) >= 3
            and rng.random() < self.short_crop_prob
        ):
            nw = len(wc)
            span_w = rng.randint(1, min(4, nw - 1))
            w0 = rng.randint(0, nw - span_w)
            w1 = w0 + span_w - 1
            lo_ms = max(0.0, float(wc[w0][1]) - rng.uniform(70.0, 180.0))
            hi_ms = min(len(wav) * 1000.0 / 16000.0, float(wc[w1][2]) + rng.uniform(70.0, 180.0))
            lo_i = max(0, int(round(lo_ms * 16.0)))
            hi_i = min(len(wav), int(round(hi_ms * 16.0)))
            ts0, ts1 = wspans[w0][0], wspans[w1][1]
            cand_ids = t_ids[ts0:ts1]
            min_ctc = len(cand_ids) + sum(1 for a, b in zip(cand_ids, cand_ids[1:]) if a == b)
            est_t20 = max(1, (hi_i - lo_i) // 320)
            if hi_i - lo_i >= int(0.35 * 16000) and len(cand_ids) >= 2 and est_t20 >= min_ctc + 4:
                shift_ms = lo_i * 1000.0 / 16000.0
                wav = np.ascontiguousarray(wav[lo_i:hi_i], dtype=np.float32)
                t_ids = cand_ids
                gem, nasal, madd = gem[ts0:ts1], nasal[ts0:ts1], madd[ts0:ts1]
                wc = [[c[0] - w0, max(0.0, float(c[1]) - shift_ms), max(0.0, float(c[2]) - shift_ms)] for c in wc[w0 : w1 + 1]]
                wspans = [[a - ts0, b - ts0] for a, b in wspans[w0 : w1 + 1]]
                did_crop = True

        # 2) Scrambled-utterance concatenation: splice two unrelated utterances with a silence gap.
        if self.is_train and not did_crop and self.concat_prob > 0.0 and len(wav) < 16000 * 10 and rng.random() < self.concat_prob:
            rec2 = self.items[rng.randrange(len(self.items))]
            if rec2.get("duration_s", 16.0) <= 9.0 and (rec2.get("supervise_holds") or {}).get("nasal") == sup.get("nasal"):
                wav2 = self._reader.read_wav(rec2)
                wc2 = list(rec2.get("word_cuts_ms") or [])
                if wc2:
                    wav2, wc2 = trim_edge_silence(wav2, wc2, rng)
                if len(wav) + len(wav2) <= 16000 * 15:
                    gap_n = rng.randint(800, 6400)
                    offset_ms = (len(wav) + gap_n) * 1000.0 / 16000.0
                    wav = np.concatenate([wav, np.zeros(gap_n, dtype=np.float32), wav2])
                    tok_off = len(t_ids)
                    t_ids = t_ids + list(rec2[self.ids_key])
                    h2 = rec2["holds"]
                    gem = gem + [int(c) for c in h2["gem"]]
                    nasal = nasal + [int(c) for c in h2["nasal"]]
                    madd = madd + [int(c) for c in h2["madd"]]
                    if wc and wc2 and wspans and rec2.get("word_token_spans"):
                        wc = wc + [[c[0], float(c[1]) + offset_ms, float(c[2]) + offset_ms] for c in wc2]
                        wspans = wspans + [[a + tok_off, b + tok_off] for a, b in rec2["word_token_spans"]]
                    else:
                        wc, wspans = [], []

        # 3) Zero-WSOLA linear polyphase speed perturbation (+/-10% Kaldi band).
        if self.is_train and self.speed_perturb_prob > 0.0 and rng.random() < self.speed_perturb_prob:
            wav, wc_sp, _, _ = linear_resample_speed_perturb(wav, t_ids, rng, word_cuts=wc or None)
            wc = wc_sp or []

        is_phone_src = rec.get("bucket") == "phone_crowd"
        aug_prob = 0.35 if (is_phone_src and self.phone_strong) else 0.75
        if (self.is_train and rng.random() < aug_prob) or (not self.is_train and self.eval_phone):
            ft = [t for c in wc for t in (c[1], c[2])] if wc else None
            res = self._aug(wav, np.random.default_rng(rng.randrange(1 << 62)), times_ms=ft, source=rec.get("bucket", "clean_mushaf"))
            _assert_zero_wsola_params(res.params)
            wav = res.wav
            if ft is not None and res.times_ms is not None and len(res.times_ms) == len(ft):
                wc = [[wc[i][0], res.times_ms[2 * i], res.times_ms[2 * i + 1]] for i in range(len(wc))]
        feat = self._fe(wav, sampling_rate=16000, return_tensors="pt")["input_features"][0]
        h20 = project_holds_to_20ms(
            t_ids,
            gem,
            nasal,
            madd,
            feat.size(0),
            word_cuts_ms=wc,
            word_token_spans=wspans,
        )
        return {
            "feat": feat,
            "t_ids": torch.tensor(t_ids, dtype=torch.long),
            "holds": torch.from_numpy(h20),
            "holds_mask": torch.tensor(sup_m, dtype=torch.float32),
        }


def collate_teacher_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    B = len(batch)
    max_t = max(b["feat"].size(0) for b in batch)
    x = torch.zeros(B, max_t, batch[0]["feat"].size(1), dtype=torch.float32)
    mask = torch.zeros(B, max_t, dtype=torch.long)
    for i, b in enumerate(batch):
        t = b["feat"].size(0)
        x[i, :t] = b["feat"]
        mask[i, :t] = 1
    if "uid" in batch[0]:
        return {"uids": [b["uid"] for b in batch], "feat": x, "mask": mask, "lens": [b["feat"].size(0) for b in batch]}
    holds = torch.zeros(B, max_t, 3, dtype=torch.float32)
    hm = torch.stack([b["holds_mask"] for b in batch], dim=0)
    targets = torch.cat([b["t_ids"] for b in batch], dim=0)
    t_lens = torch.tensor([b["t_ids"].size(0) for b in batch], dtype=torch.long)
    for i, b in enumerate(batch):
        holds[i, : b["holds"].size(0)] = b["holds"]
    return {
        "feat": x,
        "mask": mask,
        "targets": targets,
        "t_lens": t_lens,
        "holds": holds,
        "holds_mask": hm,
        "raw_ids": [b["t_ids"].tolist() for b in batch],
    }
