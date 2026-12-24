"""Clean-room acoustic feature extraction & streaming speech-only running CMVN for Tilawa v6.

Provenance (`V6-009` in `.scratch/v6/provenance.md`):
- Base 80-dim log-mel filterbank matches Kaldi / `packages/sdk/src/fbank.ts`
  (`torchaudio.compliance.kaldi.fbank`, 16 kHz, 25 ms Povey window, 10 ms hop, high_freq=-400).
- `TilawaV6Verifier` receives 82-dim features:
    [0..79]: 80-dim log-mel normalized by streaming speech-only running CMVN
             (10 s sliding speech buffer, variance floor 1e-4, cold-start prior)
    [80]:    normalized frame log-energy (mean over 80 log-mel bins, scaled by 0.1)
    [81]:    first-order temporal delta of log-energy (burst / onset / qalqalah cue)
  Per-word CMVN is strictly forbidden because it erases spectral-tilt (`tafkheem`)
  and burst-energy (`qalqalah`, weak post-pause onset) cues.
"""

from __future__ import annotations

import math
import numpy as np
import torch

SAMPLE_RATE = 16_000
MEL_BINS = 80
VERIFIER_FEAT_DIM = 82
RUNNING_CMVN_WINDOW_FRAMES = 1000  # 10 s at 10 ms/frame
CMVN_PRIOR_WEIGHT = 50.0  # 0.5 s virtual frames of global speech prior for cold-start stability
CMVN_VAR_FLOOR = 1e-2  # std floor = 0.1 in log-mel units
# Global Quranic speech log-mel prior (mean ~ -8.0, var ~ 16.0 in natural-log Kaldi fbank units).
GLOBAL_PRIOR_MEAN = -8.0
GLOBAL_PRIOR_VAR = 16.0


def extract_kaldi_fbank(wav: np.ndarray | torch.Tensor, sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
    """Extract [T_10, 80] float32 Kaldi log-mel fbank matching packages/sdk/src/fbank.ts."""
    import torchaudio.compliance.kaldi as kaldi

    if isinstance(wav, np.ndarray):
        w = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    else:
        w = wav.detach().to(dtype=torch.float32)
    if w.ndim == 1:
        w = w.unsqueeze(0)
    if w.shape[-1] < 400:
        w = torch.nn.functional.pad(w, (0, 400 - w.shape[-1]))
    return kaldi.fbank(
        w,
        sample_frequency=float(sample_rate),
        num_mel_bins=MEL_BINS,
        dither=0.0,
        energy_floor=1e-10,
        high_freq=-400.0,
        snip_edges=True,
    )


def speech_activity_mask_from_fbank(fbank: torch.Tensor) -> torch.Tensor:
    """Lightweight energy-based speech mask [T_10] for training-time running CMVN when VAD isn't run yet.

    At inference time, the streaming model's `vad_probs` (`p_recitation >= 0.5`) supplies the mask;
    during offline training on utterance crops, frames within 25 dB (~5.75 nat) of the 95th-percentile
    frame energy are speech. Both exclude silence/background from updating CMVN statistics.
    """
    frame_e = fbank.mean(dim=-1)  # [T]
    if frame_e.numel() == 0:
        return torch.zeros(0, dtype=torch.bool, device=fbank.device)
    hi = torch.quantile(frame_e, 0.95)
    # 25 dB in natural-log power ~= 5.75; keep speech frames above floor
    return frame_e >= torch.maximum(hi - 5.75, torch.tensor(-14.0, device=fbank.device))


def compute_running_cmvn_82(
    fbank: torch.Tensor,
    speech_mask: torch.Tensor | None = None,
    *,
    window_frames: int = RUNNING_CMVN_WINDOW_FRAMES,
    prior_weight: float = CMVN_PRIOR_WEIGHT,
    var_floor: float = CMVN_VAR_FLOOR,
) -> torch.Tensor:
    """Compute causal streaming speech-only running CMVN + [log_energy, delta_energy] -> [T_10, 82].

    Exact contract shared between Python training and TypeScript runtime (`V6-009`):
    - Only frames where `speech_mask[t]` is True contribute to the sliding 10 s speech buffer.
    - Cold-start prior (`prior_weight = 50` virtual frames at `GLOBAL_PRIOR_MEAN`, `GLOBAL_PRIOR_VAR`)
      guarantees well-conditioned statistics on the very first word after session start.
    - Frame `t` uses causal statistics up to frame `t` (inclusive when speech), avoiding future lookahead
      leakage in CMVN while preserving intra-word spectral tilt and burst energy!
    """
    T, D = fbank.shape
    assert D == MEL_BINS, f"expected {MEL_BINS} mel bins, got {D}"
    if T == 0:
        return torch.zeros((0, VERIFIER_FEAT_DIM), dtype=fbank.dtype, device=fbank.device)

    if speech_mask is None:
        mask = speech_activity_mask_from_fbank(fbank)
    else:
        mask = speech_mask.to(dtype=torch.bool, device=fbank.device)

    # Vectorized causal sliding sum over speech-only frames using prefix sums!
    f64 = fbank.to(dtype=torch.float64)
    m64 = mask.to(dtype=torch.float64).unsqueeze(-1)  # [T, 1]
    sx = f64 * m64
    sx2 = (f64 * f64) * m64

    zero_1 = torch.zeros((1, 1), dtype=torch.float64, device=fbank.device)
    zero_d = torch.zeros((1, D), dtype=torch.float64, device=fbank.device)
    cs_n = torch.cat([zero_1, torch.cumsum(m64, dim=0)], dim=0)    # [T+1, 1]
    cs_x = torch.cat([zero_d, torch.cumsum(sx, dim=0)], dim=0)     # [T+1, D]
    cs_x2 = torch.cat([zero_d, torch.cumsum(sx2, dim=0)], dim=0)   # [T+1, D]

    idx_hi = torch.arange(1, T + 1, device=fbank.device)
    idx_lo = torch.clamp(idx_hi - window_frames, min=0)

    win_n = cs_n[idx_hi] - cs_n[idx_lo]          # [T, 1]
    win_x = cs_x[idx_hi] - cs_x[idx_lo]          # [T, D]
    win_x2 = cs_x2[idx_hi] - cs_x2[idx_lo]       # [T, D]

    # Blend with cold-start prior
    tot_n = win_n + prior_weight
    prior_x = prior_weight * GLOBAL_PRIOR_MEAN
    prior_x2 = prior_weight * (GLOBAL_PRIOR_VAR + GLOBAL_PRIOR_MEAN * GLOBAL_PRIOR_MEAN)
    mean = (win_x + prior_x) / tot_n
    ex2 = (win_x2 + prior_x2) / tot_n
    var = torch.clamp(ex2 - mean * mean, min=var_floor)
    std = torch.sqrt(var)

    norm_mel = ((f64 - mean) / std).to(dtype=torch.float32)

    # 2 physical energy channels (preserved un-CMVN'd so bursts & silence stay transparent!):
    # Channel 80: centered scaled log-energy; Channel 81: temporal delta log-energy.
    log_e = ((fbank.mean(dim=-1, keepdim=True) - GLOBAL_PRIOR_MEAN) * 0.25).to(dtype=torch.float32)
    delta_e = torch.zeros_like(log_e)
    if T > 1:
        delta_e[1:] = log_e[1:] - log_e[:-1]

    return torch.cat([norm_mel, log_e, delta_e], dim=-1)  # [T, 82]


def slice_verifier_crop_82(
    feats_82: torch.Tensor,
    start_10ms: int,
    end_10ms: int,
    *,
    min_frames: int = 16,
    max_frames: int = 420,
) -> torch.Tensor:
    """Slice a pre-normalized utterance [T_10, 82] crop WITHOUT re-normalizing per word."""
    T = feats_82.shape[0]
    s = max(0, min(start_10ms, max(0, T - 1)))
    e = max(s + 1, min(end_10ms, T))
    if e - s > max_frames:
        e = s + max_frames
    crop = feats_82[s:e]
    if crop.shape[0] < min_frames:
        pad = min_frames - crop.shape[0]
        crop = torch.nn.functional.pad(crop, (0, 0, 0, pad))
    return crop
