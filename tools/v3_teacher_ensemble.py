"""Teacher 2 (Apache-2.0 XLS-R) and the calibrated two-teacher ensemble (`PLAN-v3.md` Phase 1, Checkpoint 1).

Teacher 2 wraps `transformers.Wav2Vec2Model` (`facebook/wav2vec2-xls-r-1b` by default, `-300m` via config): raw 16 kHz
waveform -> CNN feature encoder -> Transformer -> 20 ms frames, then the exact head stack, output keys and frame
semantics of Teacher 1 (`tools/v2_teacher_model.SuperTeacherModel`), so `SuperTeacherCriterion`, the v2 eval loop and
`pack_teacher_targets` take either teacher.

The ensemble warps Teacher 2 onto Teacher 1's frames along their matched CTC spikes (`align_ctc_posteriors`), then
averages temperature-calibrated log-posteriors for the CTC (40 ms) and timing (20 ms) distributions,
averages the other 20 ms heads in probability space, keeps Teacher 1's hidden states for hidden-state KD, and reports
how much the two teachers disagree (`inter_teacher_per`).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from v2_teacher_model import (
    BLANK_ID,
    SAMPLE_RATE,
    SuperTeacherConfig,
    SuperTeacherModel,
    ctc_greedy_decode,
    downsample_hidden_2x_masked,
    edit_distance,
    make_length_mask,
)

# Live HF licenses checked for Phase 1B. Everything else is rejected; the deny markers only make the error say why.
APACHE_BACKBONES: dict[str, str] = {
    "facebook/wav2vec2-xls-r-1b": "Apache-2.0",
    "facebook/wav2vec2-xls-r-300m": "Apache-2.0",
}
NON_COMMERCIAL_MARKERS: tuple[str, ...] = ("mms", "mhubert", "cc-by-nc", "-nc-")


def check_backbone_license(name: str) -> str:
    """Return the backbone's license, or raise for anything outside the Apache-2.0 allowlist."""
    key = name.strip().lower()
    if any(m in key for m in NON_COMMERCIAL_MARKERS):
        raise ValueError(f"{name}: non-commercial (CC-BY-NC) backbones are forbidden in the clean-room teachers")
    if key not in APACHE_BACKBONES:
        raise ValueError(f"{name}: not on the Apache-2.0 backbone allowlist {sorted(APACHE_BACKBONES)}")
    return APACHE_BACKBONES[key]


# ---------------------------------------------------------------------------
# Teacher 2
# ---------------------------------------------------------------------------

@dataclass
class Wav2Vec2TeacherConfig(SuperTeacherConfig):
    pretrained_name: str = "facebook/wav2vec2-xls-r-1b"
    hidden_size: int = 1280
    num_hidden_layers: int = 48
    arch: str = "wav2vec2"  # checkpoint discriminator for `load_any_teacher`
    freeze_feature_encoder: bool = True
    layerdrop: float = 0.0  # keeps DDP + gradient checkpointing deterministic across ranks
    spec_aug_time_prob: float = 0.05
    spec_aug_feat_prob: float = 0.0
    backbone_config: dict[str, Any] | None = None  # filled from the live backbone so checkpoints rebuild offline

    def __post_init__(self) -> None:
        check_backbone_license(self.pretrained_name)


_SUPER_FIELDS = frozenset(f.name for f in fields(SuperTeacherConfig))


def tiny_wav2vec2_config(**overrides: Any):
    """XLS-R-shaped (stable layer norm, production CNN strides) backbone small enough for CPU tests."""
    from transformers import Wav2Vec2Config

    return Wav2Vec2Config(**{
        "hidden_size": 64, "num_hidden_layers": 4, "num_attention_heads": 4, "intermediate_size": 128,
        "conv_dim": (32,) * 7, "num_conv_pos_embeddings": 16, "num_conv_pos_embedding_groups": 4,
        "feat_extract_norm": "layer", "do_stable_layer_norm": True, **overrides,
    })


def wav2vec2_frame_lengths(n_samples: int, conv_kernel, conv_stride) -> int:
    """`Wav2Vec2Model._get_feat_extract_output_lengths` on plain ints (picklable collators)."""
    n = int(n_samples)
    for k, s in zip(conv_kernel, conv_stride):
        n = (n - int(k)) // int(s) + 1
    return max(1, n)


class Wav2Vec2SuperTeacher(SuperTeacherModel):
    """`SuperTeacherModel` heads on a `Wav2Vec2Model` backbone fed raw normalized 16 kHz waveform."""

    def __init__(self, backbone: nn.Module, config: Wav2Vec2TeacherConfig):
        super().__init__(backbone, SuperTeacherConfig(**{k: v for k, v in config.to_dict().items() if k in _SUPER_FIELDS}))
        bcfg = backbone.config
        self.config = replace(
            config,
            hidden_size=self.config.hidden_size,
            num_hidden_layers=self.config.num_hidden_layers,
            distill_layers=self.config.distill_layers,
            backbone_config=bcfg.to_dict(),
        )
        # Smallest input the CNN maps to one frame (400 samples = 25 ms for XLS-R).
        self.min_samples, jump = 1, 1
        for k, s in zip(bcfg.conv_kernel, bcfg.conv_stride):
            self.min_samples += (int(k) - 1) * jump
            jump *= int(s)
        if config.freeze_feature_encoder:
            self.backbone.freeze_feature_encoder()

    @staticmethod
    def _backbone_overrides(cfg: Wav2Vec2TeacherConfig) -> dict[str, Any]:
        return {
            "mask_time_prob": cfg.spec_aug_time_prob,
            "mask_time_length": cfg.spec_aug_time_len,
            "mask_feature_prob": cfg.spec_aug_feat_prob,
            "mask_feature_length": cfg.spec_aug_feat_len,
            "layerdrop": cfg.layerdrop,
        }

    @classmethod
    def from_backbone_config(cls, backbone_config: Any, teacher_config: Wav2Vec2TeacherConfig | None = None):
        from transformers import Wav2Vec2Model

        cfg = teacher_config or Wav2Vec2TeacherConfig()
        for k, v in cls._backbone_overrides(cfg).items():
            setattr(backbone_config, k, v)
        return cls(Wav2Vec2Model(backbone_config), cfg)

    @classmethod
    def from_pretrained(cls, pretrained_name: str = "facebook/wav2vec2-xls-r-1b",
                        teacher_config: Wav2Vec2TeacherConfig | None = None, cache_dir: str | None = None):
        from transformers import Wav2Vec2Model

        cfg = teacher_config or Wav2Vec2TeacherConfig(pretrained_name=pretrained_name)
        check_backbone_license(cfg.pretrained_name)
        backbone = Wav2Vec2Model.from_pretrained(cfg.pretrained_name, cache_dir=cache_dir, **cls._backbone_overrides(cfg))
        return cls(backbone, cfg)

    def freeze_feature_encoder(self) -> None:
        self.backbone.freeze_feature_encoder()

    def set_backbone_trainable(self, trainable: bool) -> None:
        super().set_backbone_trainable(trainable)
        if trainable and self.config.freeze_feature_encoder:
            self.backbone.freeze_feature_encoder()

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        return_hidden_states: bool = False,
        apply_spec_aug: bool = False,
    ) -> dict[str, Any]:
        """Same outputs as `SuperTeacherModel.forward`, from `input_values` [B, N] / sample `attention_mask` [B, N]."""
        B, N = input_values.shape
        if attention_mask is None:
            attention_mask = torch.ones((B, N), dtype=torch.long, device=input_values.device)
        # Clips shorter than the CNN receptive field still yield one frame (eval chunk tails).
        n_samples = attention_mask.sum(dim=1).long().clamp_min(self.min_samples)
        width = max(N, self.min_samples)
        if width > N:
            input_values = F.pad(input_values, (0, width - N))
        attention_mask = make_length_mask(n_samples, width).long()

        # HF applies its time/feature masking only in training; this switch turns it off for clean passes.
        self.backbone.config.apply_spec_augment = bool(apply_spec_aug)
        enc = self.backbone(input_values, attention_mask=attention_mask,
                            output_hidden_states=return_hidden_states, return_dict=True)
        h_20 = enc.last_hidden_state
        lengths_20ms = self.backbone._get_feat_extract_output_lengths(n_samples).long().clamp(1, h_20.shape[1])

        h_40, lengths_40ms = self.downsampler_40ms(h_20, lengths_20ms)
        h_aux = self.aux_drop(self.aux_norm(h_20))
        out: dict[str, Any] = {
            "log_probs": F.log_softmax(self.ctc_head(h_40).float(), dim=-1),
            "lengths_40ms": lengths_40ms,
            "timing_log_probs": F.log_softmax(self.timing_head(h_aux).float(), dim=-1),
            "lengths_20ms": lengths_20ms,
            "gem_logits": self.gem_head(h_aux),
            "boundary_logits": self.boundary_head(h_aux).squeeze(-1),
            "conf_logits": self.conf_head(h_aux).squeeze(-1),
        }
        if self.config.enable_articulatory_heads:
            out["tafkheem_logits"] = self.tafkheem_head(h_aux)
            out["ghunna_logits"] = self.ghunna_head(h_aux)
            out["qalqalah_logits"] = self.qalqalah_head(h_aux)
        if self.speech_state_head is not None:
            out["speech_state_logits"] = self.speech_state_head(h_aux)
        if return_hidden_states:
            out["hidden_40ms"] = {
                layer: downsample_hidden_2x_masked(enc.hidden_states[layer], lengths_20ms)
                for layer in self.config.distill_layers
            }
        return out


class WaveFeatureExtractor:
    """`Wav2Vec2FeatureExtractor` front end under the `input_features` key the v2 loops read.

    `normalize=True` is Teacher 2's per-utterance zero-mean unit-variance input; `normalize=False` only pads, which is
    what `EnsembleTeacher` takes (each teacher then builds its own features).
    """

    def __init__(self, normalize: bool = True):
        from transformers import Wav2Vec2FeatureExtractor

        self.fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=SAMPLE_RATE, padding_value=0.0,
                                           do_normalize=normalize, return_attention_mask=True)

    def __call__(self, waves, **kw: Any) -> dict[str, torch.Tensor]:
        kw.setdefault("sampling_rate", SAMPLE_RATE)
        enc = self.fe(waves, **{**kw, "return_tensors": "pt", "padding": True})
        return {"input_features": enc["input_values"], "attention_mask": enc["attention_mask"]}


def feature_extractor_for(model: nn.Module):
    """The front end a teacher was trained on."""
    if isinstance(model, Wav2Vec2SuperTeacher):
        return WaveFeatureExtractor(normalize=True)
    from transformers import SeamlessM4TFeatureExtractor

    return SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=SAMPLE_RATE, num_mel_bins=80,
                                       padding_value=0.0, stride=2)


def load_any_teacher(ckpt_path: str | Path, device, distill_layers: tuple[int, ...] | None = None):
    """Load Teacher 1 (`SuperTeacherModel`, w2v-bert-2.0) or Teacher 2 (`Wav2Vec2SuperTeacher`) from a checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg_dict = dict(ck["model_config"])
    if distill_layers is not None:
        mcfg_dict["distill_layers"] = tuple(distill_layers)

    if mcfg_dict.get("arch") == "wav2vec2":
        from transformers import Wav2Vec2Config

        mcfg = Wav2Vec2TeacherConfig.from_dict(mcfg_dict)
        bcfg = Wav2Vec2Config.from_dict(mcfg.backbone_config)
        model = Wav2Vec2SuperTeacher.from_backbone_config(bcfg, mcfg)
    else:
        from transformers import Wav2Vec2BertConfig

        mcfg = SuperTeacherConfig.from_dict(mcfg_dict)
        if ck.get("cfg", {}).get("tiny_backbone"):  # same tiny shape as `modal/v2_teacher_train.py`
            bcfg = Wav2Vec2BertConfig(hidden_size=mcfg.hidden_size, num_hidden_layers=mcfg.num_hidden_layers,
                                      num_attention_heads=4, intermediate_size=mcfg.hidden_size * 2,
                                      conv_depthwise_kernel_size=7, feature_projection_input_dim=160)
        else:
            bcfg = Wav2Vec2BertConfig.from_pretrained(mcfg.pretrained_name, cache_dir=os.environ.get("HF_HOME"))
        model = SuperTeacherModel.from_backbone_config(bcfg, mcfg)

    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval(), ck


# ---------------------------------------------------------------------------
# Frame alignment, calibration and ensembling
# ---------------------------------------------------------------------------

def align_time_grid(x: torch.Tensor, target_len: int, *, max_mismatch: int = 2) -> torch.Tensor:
    """Fit one unpadded time-first sequence [T, ...] onto `target_len` frames.

    Both front ends start frame 0 at sample 0 with a 320-sample hop, so the grids can only disagree on the final frame
    or two: trim the tail, or repeat the last frame. Never resamples (that would shift timing). Raises past `max_mismatch`.
    """
    diff = int(target_len) - int(x.shape[0])
    if abs(diff) > max_mismatch:
        raise ValueError(f"Teacher frame grids differ by {diff} frames (> {max_mismatch}); check the front ends")
    if diff < 0:
        return x[:target_len]
    if diff > 0:
        return torch.cat([x, x[-1:].expand(diff, *x.shape[1:])], dim=0)
    return x


@dataclass(frozen=True)
class SpikeAlignment:
    """Where each Teacher 1 frame reads Teacher 2 from, for one utterance.

    `idx40` [T1_40] / `idx20` [T1_20] are Teacher 2 frame indices (monotone except where a lone spike was snapped),
    `lag_40ms` is the median Teacher 2 - Teacher 1 spike lag over the anchors (the `_estimate_lag` mode without
    anchors), and `anchors` are the matched (t1, t2) 40 ms spike frames, each mapped exactly.
    """

    idx40: torch.Tensor
    idx20: torch.Tensor | None
    lag_40ms: float
    anchors: tuple[tuple[int, int], ...]


def _ctc_runs(log_probs: torch.Tensor) -> list[tuple[int, int, int, int]]:
    """Greedy non-blank CTC runs of one unpadded [T, V] posterior as (start, end, peak, token)."""
    lp = log_probs.detach().float().cpu()
    ids = lp.argmax(-1).tolist()
    runs, t = [], 0
    while t < len(ids):
        e = t
        while e + 1 < len(ids) and ids[e + 1] == ids[t]:
            e += 1
        if ids[t] != BLANK_ID:
            peak = t + int(lp[t:e + 1, ids[t]].argmax())
            runs.append((t, e, peak, ids[t]))
        t = e + 1
    return runs


def ctc_spikes(log_probs: torch.Tensor) -> list[tuple[int, int]]:
    """Greedy CTC runs of one unpadded [T, V] posterior as (peak frame, token); blank runs are skipped."""
    return [(peak, tok) for _, _, peak, tok in _ctc_runs(log_probs)]


def _nonblank_mass(log_probs: torch.Tensor) -> np.ndarray:
    return (1.0 - log_probs.detach().float().cpu()[:, BLANK_ID].exp()).clamp_min(0.0).numpy()


def _estimate_lag(s1: list[tuple[int, int]], s2: list[tuple[int, int]], max_lag: int) -> int:
    """Most common Teacher 2 - Teacher 1 frame offset between same-token spikes within `max_lag` (40 ms frames).

    Matching token identity keeps neighbouring phones from flattening the peak; a [1, 2, 1] smoothing over lags absorbs
    phone-to-phone jitter. Ties go to the smaller |lag|; no same-token pair at all returns 0.
    """
    if not s1 or not s2:
        return 0
    (f1, k1), (f2, k2) = np.array(s1).T, np.array(s2).T
    d = f2[None, :] - f1[:, None]
    d = d[(k1[:, None] == k2[None, :]) & (np.abs(d) <= max_lag)]
    hist = np.bincount(d + max_lag, minlength=2 * max_lag + 1).astype(np.float64)
    score = np.convolve(hist, [0.25, 0.5, 0.25], mode="same")
    if score.max() <= 0.0:
        return 0
    best = np.flatnonzero(score == score.max())
    return int(best[np.argmin(np.abs(best - max_lag))]) - max_lag


def _match_spikes(s1: list[tuple[int, int]], s2: list[tuple[int, int]], lag0: int,
                  max_drift: int) -> list[tuple[int, int]]:
    """Banded monotone alignment of two spike sequences; returns matched (i, j) spike indices.

    Same token scores 2, a substitution 1 (so the disagreeing frames still line up), gaps 0, and a pair only counts
    when its lag is within `max_drift` of `lag0`; a tiny penalty on |lag - lag0| breaks ties. With zero gap cost each
    DP row is a running max, so the whole table is O(len(s1)) vector ops.
    """
    if not s1 or not s2:
        return []
    f1, k1 = np.array(s1).T
    f2, k2 = np.array(s2).T
    dev = np.abs(f2[None, :] - f1[:, None] - lag0).astype(np.float64)
    w = np.where(k1[:, None] == k2[None, :], 2.0, 1.0) - 1e-3 * dev
    w[dev > max_drift] = -np.inf
    n1, n2 = len(s1), len(s2)
    H = np.zeros((n1 + 1, n2 + 1))
    for i in range(1, n1 + 1):
        H[i, 1:] = np.maximum.accumulate(np.maximum(H[i - 1, 1:], H[i - 1, :-1] + w[i - 1]))
    pairs, i, j = [], n1, n2
    while i > 0 and j > 0:
        if H[i, j] == H[i - 1, j]:
            i -= 1
        elif H[i, j] == H[i, j - 1]:
            j -= 1
        else:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
    return pairs[::-1]


def _round(x: np.ndarray) -> np.ndarray:
    return np.floor(x + 0.5).astype(np.int64)


def align_ctc_posteriors(
    lp1: torch.Tensor,
    lp2: torch.Tensor,
    *,
    t1_20: int | None = None,
    t2_20: int | None = None,
    max_lag: int = 12,
    max_drift: int = 8,
) -> SpikeAlignment:
    """Spike-anchored monotone map from Teacher 1's 40 ms grid onto Teacher 2's, for unpadded [T1, V] / [T2, V].

    Teacher 2 fires its CTC spikes a variable 3-8 frames after Teacher 1, so frame-by-frame fusion multiplies one
    teacher's spike by the other's blank. Here the greedy spikes of both are matched (`_match_spikes`, banded around the
    `_estimate_lag` lag), every matched pair becomes an exact anchor, and the lag is linearly interpolated between
    anchors (held at the boundary anchors' lag outside them; constant without anchors). Teacher 2 is then read at the
    nearest frame, never interpolated, so one-frame spikes stay one-frame spikes. Unmatched spikes are snapped within
    one frame onto the other teacher's most non-blank frame, so a phone only one teacher heard meets the other's partial
    evidence for it instead of a hard blank. The 20 ms map is the same lag curve at twice the rate.
    """
    T1, T2 = int(lp1.shape[0]), int(lp2.shape[0])
    r1, r2 = _ctc_runs(lp1), _ctc_runs(lp2)
    s1 = [(p, k) for _, _, p, k in r1]
    s2 = [(p, k) for _, _, p, k in r2]
    lag0 = _estimate_lag(s1, s2, max_lag)
    pairs = _match_spikes(s1, s2, lag0, max_drift)
    a1 = np.array([s1[i][0] for i, _ in pairs], dtype=np.float64)
    a2 = np.array([s2[j][0] for _, j in pairs], dtype=np.float64)

    def lag_at(t: np.ndarray) -> np.ndarray:  # Teacher 2 - Teacher 1 lag at Teacher 1 (fractional 40 ms) frame t
        return np.interp(t, a1, a2 - a1) if len(pairs) else np.full(t.shape, float(lag0))

    def inv_lag_at(t2: np.ndarray) -> np.ndarray:  # the same curve indexed by Teacher 2 frame
        return np.interp(t2, a2, a2 - a1) if len(pairs) else np.full(t2.shape, float(lag0))

    t = np.arange(T1, dtype=np.float64)
    idx40 = np.clip(_round(t + lag_at(t)), 0, T2 - 1)
    anchored1 = {int(x) for x in a1}
    anchored2 = {int(x) for x in a2}
    nb1, nb2 = _nonblank_mass(lp1), _nonblank_mass(lp2)

    # Prevent spike cloning: a Teacher 1 blank/other-phone frame must never duplicate an already-anchored
    # Teacher 2 non-blank spike run (which would create spurious doubled phones under arithmetic fusion).
    owned_t1_run: dict[int, int] = {}
    owned_t2_run: dict[int, int] = {}
    for pair_id, (i, j) in enumerate(pairs):
        for f1 in range(r1[i][0], r1[i][1] + 1):
            owned_t1_run[f1] = pair_id
        for f2 in range(r2[j][0], r2[j][1] + 1):
            owned_t2_run[f2] = pair_id
    t2_blanks = np.flatnonzero(lp2.detach().float().cpu().argmax(-1).numpy() == BLANK_ID)
    if len(t2_blanks) > 0:
        for f1 in range(T1):
            f2 = int(idx40[f1])
            owner2 = owned_t2_run.get(f2)
            if owner2 is not None and owned_t1_run.get(f1) != owner2:
                pos = int(np.searchsorted(t2_blanks, f2))
                cands = []
                if pos < len(t2_blanks):
                    cands.append(int(t2_blanks[pos]))
                if pos > 0:
                    cands.append(int(t2_blanks[pos - 1]))
                idx40[f1] = min(cands, key=lambda c: abs(c - f2))

    for f, _ in s1:  # Teacher 1 phone Teacher 2 did not emit: read Teacher 2's most non-blank nearby frame
        if f not in anchored1:
            cand = [c for c in (idx40[f], idx40[f] - 1, idx40[f] + 1) if 0 <= c < T2 and c not in owned_t2_run]
            if cand:
                idx40[f] = max(cand, key=lambda c: nb2[c])
    taken = set(owned_t1_run) | {f for f, _ in s1}
    for f, _ in s2:  # Teacher 2 phone Teacher 1 did not emit: place it on Teacher 1's most non-blank nearby frame
        if f not in anchored2:
            c0 = int(np.clip(np.floor(f - inv_lag_at(np.array([float(f)]))[0] + 0.5), 0, T1 - 1))
            cand = [c for c in (c0, c0 - 1, c0 + 1) if 0 <= c < T1 and c not in taken]
            if cand:
                c = max(cand, key=lambda c: nb1[c])
                idx40[c] = f
                taken.add(c)

    idx20 = None
    if t1_20 is not None:
        t20 = np.arange(int(t1_20), dtype=np.float64)
        n2 = int(t2_20) if t2_20 is not None else 2 * T2
        idx20 = torch.from_numpy(np.clip(_round(t20 + 2.0 * lag_at(t20 / 2.0)), 0, n2 - 1))
    lag = float(np.median(a2 - a1)) if len(pairs) else float(lag0)
    return SpikeAlignment(torch.from_numpy(idx40), idx20, lag,
                          tuple((int(x), int(y)) for x, y in zip(a1, a2)))


def align_teacher_outputs(out1: dict[str, Any], out2: dict[str, Any]) -> list[SpikeAlignment]:
    """`align_ctc_posteriors` per utterance of two padded teacher batches."""
    l40_1, l20_1 = out1["lengths_40ms"].tolist(), out1["lengths_20ms"].tolist()
    l40_2, l20_2 = out2["lengths_40ms"].tolist(), out2["lengths_20ms"].tolist()
    return [align_ctc_posteriors(out1["log_probs"][b, :l40_1[b]], out2["log_probs"][b, :l40_2[b]],
                                 t1_20=l20_1[b], t2_20=l20_2[b]) for b in range(len(l40_1))]


def warp_teacher2_to_teacher1(x2: torch.Tensor, idx: list[torch.Tensor], t1_max: int) -> torch.Tensor:
    """Batch [B, T2, ...] on Teacher 2's grid -> [B, t1_max, ...] read at `idx[b]` (zeros past each length)."""
    y = x2.new_zeros((x2.shape[0], t1_max, *x2.shape[2:]))
    for b, ix in enumerate(idx):
        y[b, :len(ix)] = x2[b, ix.to(x2.device)]
    return y


def _prob_average(p1: torch.Tensor, p2: torch.Tensor, w1: float, w2: float) -> torch.Tensor:
    return (w1 * p1 + w2 * p2) / (w1 + w2)


def fuse_ctc_log_probs(
    lp1: torch.Tensor,
    lp2: torch.Tensor,
    *,
    w1: float = 0.55,
    w2: float = 0.45,
    temp1: float = 1.0,
    temp2: float = 1.0,
) -> torch.Tensor:
    """Calibrated arithmetic probability mixture of aligned CTC posteriors.

    Geometric log-prob averaging multiplies spiky CTC phones by blanks whenever two heterogeneous teachers have
    even a 1-frame non-peak edge offset, collapsing ~4-6% of phones to blank. Arithmetic probability averaging
    preserves every phone while smoothly combining confidence on disagreements.
    """
    p1 = F.softmax(lp1.float() / temp1, dim=-1)
    p2 = F.softmax(lp2.float() / temp2, dim=-1)
    return torch.log(_prob_average(p1, p2, w1, w2).clamp_min(1e-8))


MULTICLASS_HEADS = ("gem", "tafkheem", "ghunna", "qalqalah", "speech_state")
BINARY_HEADS = ("boundary", "conf")


def ensemble_teacher_outputs(
    out1: dict[str, Any],
    out2: dict[str, Any],
    *,
    w1: float = 0.55,
    w2: float = 0.45,
    temp1: float = 1.0,
    temp2: float = 1.0,
    anchor: str = "teacher1",
) -> dict[str, Any]:
    """Combine two teachers' forward outputs on either Teacher 1's or Teacher 2's frame grid.

    When `anchor == "teacher1"` (legacy), Teacher 2 is warped onto Teacher 1's frames.
    When `anchor == "teacher2"` (v3 timing-safe), Teacher 1 (`w2v-bert`, +300 ms / 125 ms jitter) is warped onto
    Teacher 2's (`wav2vec2` XLS-R, +90 ms / v1-locked) frames along their matched CTC spikes, preserving ensemble
    phonetic accuracy on an acoustically anchored timeline without early madd consonant hallucinations.
    """
    if anchor not in ("teacher1", "teacher2"):
        raise ValueError(f"anchor must be 'teacher1' or 'teacher2', got {anchor!r}")
    lp1_raw = out1["log_probs"].float()
    lp2_raw = out2["log_probs"].float()

    if anchor == "teacher1":
        l20, l40 = out1["lengths_20ms"], out1["lengths_40ms"]
        aligns = align_teacher_outputs(out1, out2)
        idx40, idx20 = [a.idx40 for a in aligns], [a.idx20 for a in aligns]
        lp1 = lp1_raw
        lp2 = warp_teacher2_to_teacher1(lp2_raw, idx40, lp1.shape[1])
        tl1 = out1["timing_log_probs"].float()
        tl2 = warp_teacher2_to_teacher1(out2["timing_log_probs"].float(), idx20, tl1.shape[1])
        t20_max = tl1.shape[1]
        lags = [a.lag_40ms for a in aligns]
    else:
        l20, l40 = out2["lengths_20ms"], out2["lengths_40ms"]
        aligns = align_teacher_outputs(out2, out1)
        idx40, idx20 = [a.idx40 for a in aligns], [a.idx20 for a in aligns]
        lp2 = lp2_raw
        lp1 = warp_teacher2_to_teacher1(lp1_raw, idx40, lp2.shape[1])
        tl2 = out2["timing_log_probs"].float()
        tl1 = warp_teacher2_to_teacher1(out1["timing_log_probs"].float(), idx20, tl2.shape[1])
        t20_max = tl2.shape[1]
        lags = [-a.lag_40ms for a in aligns]

    out: dict[str, Any] = {
        "log_probs": fuse_ctc_log_probs(lp1, lp2, w1=w1, w2=w2, temp1=temp1, temp2=temp2),
        "lengths_40ms": l40,
        "timing_log_probs": fuse_ctc_log_probs(tl1, tl2, w1=w1, w2=w2, temp1=temp1, temp2=temp2),
        "lengths_20ms": l20,
        "log_probs_t1": lp1,
        "log_probs_t2": lp2,
        "log_probs_t2_raw": lp2_raw,
        "lengths_40ms_t2": out2["lengths_40ms"],
        "median_lag_40ms": torch.tensor(lags, dtype=torch.float32),
    }
    for name in MULTICLASS_HEADS + BINARY_HEADS:
        key = f"{name}_logits"
        if key not in out1 and key not in out2:
            continue
        if anchor == "teacher1":
            if key not in out2:
                out[key] = out1[key]
                continue
            a2 = warp_teacher2_to_teacher1(out2[key].float(), idx20, t20_max)
            if key not in out1:
                out[key] = a2
                continue
            a1 = out1[key].float()
        else:
            if key not in out1:
                out[key] = out2[key]
                continue
            a1 = warp_teacher2_to_teacher1(out1[key].float(), idx20, t20_max)
            if key not in out2:
                out[key] = a1
                continue
            a2 = out2[key].float()
        if name in BINARY_HEADS:
            p = _prob_average(torch.sigmoid(a1), torch.sigmoid(a2), w1, w2).clamp(1e-6, 1 - 1e-6)
            out[key] = torch.log(p) - torch.log1p(-p)
        else:
            p = _prob_average(a1.softmax(-1), a2.softmax(-1), w1, w2)
            out[key] = torch.log(p.clamp_min(1e-8))
    if anchor == "teacher2":
        if "hidden_40ms" in out2:
            out["hidden_40ms"] = out2["hidden_40ms"]
        elif "hidden_40ms" in out1:
            out["hidden_40ms"] = {
                layer: warp_teacher2_to_teacher1(h, idx40, lp2.shape[1])
                for layer, h in out1["hidden_40ms"].items()
            }
    elif "hidden_40ms" in out1:
        out["hidden_40ms"] = out1["hidden_40ms"]

    g1 = lp1_raw.argmax(-1).cpu()
    g2 = lp2_raw.argmax(-1).cpu()
    per = []
    for b, (t1, t2) in enumerate(zip(out1["lengths_40ms"].tolist(), out2["lengths_40ms"].tolist())):
        h1, h2 = ctc_greedy_decode(g1[b, :t1]), ctc_greedy_decode(g2[b, :t2])
        per.append(edit_distance(h1, h2) / max(1, len(h1)))
    out["inter_teacher_per"] = torch.tensor(per, dtype=torch.float32)
    if "speech_state_logits" in out:
        p_speech = out["speech_state_logits"].float().softmax(-1)[..., 1]
        mask = make_length_mask(l20, p_speech.shape[1]).float()
        out["active_speech_ratio"] = ((p_speech * mask).sum(1) / mask.sum(1).clamp_min(1.0)).cpu()
    return out


def ctc_nll(log_probs_list: list[torch.Tensor], targets_list: list[list[int]], temp: float = 1.0) -> float:
    """Mean CTC NLL per target token of `log_softmax(lp / temp)` over unpadded [T_40, V] utterances."""
    pairs = [(lp, t) for lp, t in zip(log_probs_list, targets_list) if len(t) > 0 and lp.shape[0] > 0]
    if not pairs:
        raise ValueError("No scorable utterances for CTC calibration")
    lps = torch.nn.utils.rnn.pad_sequence([lp.float() for lp, _ in pairs])  # [T, B, V]
    lens = torch.tensor([lp.shape[0] for lp, _ in pairs])
    tgt = torch.tensor([x for _, t in pairs for x in t], dtype=torch.long)
    tlen = torch.tensor([len(t) for _, t in pairs])
    with torch.no_grad():
        loss = F.ctc_loss(F.log_softmax(lps / temp, dim=-1), tgt, lens, tlen, blank=0, reduction="sum", zero_infinity=True)
    return float(loss) / max(1, int(tlen.sum()))


def fit_temperature(
    log_probs_list: list[torch.Tensor],
    targets_list: list[list[int]],
    *,
    bounds: tuple[float, float] = (0.25, 4.0),
    iters: int = 40,
) -> float:
    """Scalar temperature minimizing dev CTC NLL (golden-section search in log space)."""
    lo, hi = math.log(bounds[0]), math.log(bounds[1])
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = ctc_nll(log_probs_list, targets_list, math.exp(a)), ctc_nll(log_probs_list, targets_list, math.exp(b))
    for _ in range(iters):
        if fa <= fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = ctc_nll(log_probs_list, targets_list, math.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = ctc_nll(log_probs_list, targets_list, math.exp(b))
    return round(math.exp((lo + hi) / 2), 4)


class EnsembleTeacher(nn.Module):
    """Both teachers behind one teacher-shaped forward.

    Takes padded raw 16 kHz waveform (`WaveFeatureExtractor(normalize=False)`), builds each teacher's own front end on
    CPU, runs both, and returns `ensemble_teacher_outputs`. Fits the v2 `teacher_batches` / `evaluate_split` loops.
    """

    def __init__(self, teacher1: nn.Module, teacher2: nn.Module, *, w1: float = 0.55, w2: float = 0.45,
                 temp1: float = 1.0, temp2: float = 1.0, anchor: str = "teacher1"):
        super().__init__()
        if not isinstance(teacher2, Wav2Vec2SuperTeacher) or isinstance(teacher1, Wav2Vec2SuperTeacher):
            raise TypeError("EnsembleTeacher expects (w2v-bert Teacher 1, wav2vec2 Teacher 2)")
        if anchor not in ("teacher1", "teacher2"):
            raise ValueError(f"anchor must be 'teacher1' or 'teacher2', got {anchor!r}")
        self.teacher1, self.teacher2 = teacher1, teacher2
        self.fe1, self.fe2 = feature_extractor_for(teacher1), feature_extractor_for(teacher2)
        self.w1, self.w2, self.temp1, self.temp2 = float(w1), float(w2), float(temp1), float(temp2)
        self.anchor = anchor

    @property
    def config(self):
        return self.teacher2.config if self.anchor == "teacher2" else self.teacher1.config

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None, *,
                return_hidden_states: bool = False, apply_spec_aug: bool = False) -> dict[str, Any]:
        if attention_mask is None:
            attention_mask = torch.ones(input_values.shape, dtype=torch.long, device=input_values.device)
        wav = input_values.detach().float().cpu().numpy()
        waves = [wav[b, :n] for b, n in enumerate(attention_mask.sum(dim=1).tolist())]
        dev = input_values.device
        h1 = return_hidden_states and self.anchor == "teacher1"
        h2 = return_hidden_states and self.anchor == "teacher2"
        outs = []
        for model, fe, hidden in ((self.teacher1, self.fe1, h1), (self.teacher2, self.fe2, h2)):
            enc = fe(waves, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
            outs.append(model(enc["input_features"].to(dev), enc["attention_mask"].to(dev),
                              return_hidden_states=hidden, apply_spec_aug=False))
        return ensemble_teacher_outputs(*outs, w1=self.w1, w2=self.w2, temp1=self.temp1, temp2=self.temp2,
                                        anchor=self.anchor)


def greedy_ids(log_probs: torch.Tensor | np.ndarray) -> list[int]:
    """Greedy CTC decode of one unpadded [T_40, V] posterior."""
    lp = torch.as_tensor(log_probs)
    return ctc_greedy_decode(lp.argmax(-1))
