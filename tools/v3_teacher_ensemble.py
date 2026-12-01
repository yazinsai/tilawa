"""Teacher 2 (Apache-2.0 XLS-R) and the calibrated two-teacher ensemble (`PLAN-v3.md` Phase 1, Checkpoint 1).

Teacher 2 wraps `transformers.Wav2Vec2Model` (`facebook/wav2vec2-xls-r-1b` by default, `-300m` via config): raw 16 kHz
waveform -> CNN feature encoder -> Transformer -> 20 ms frames, then the exact head stack, output keys and frame
semantics of Teacher 1 (`tools/v2_teacher_model.SuperTeacherModel`), so `SuperTeacherCriterion`, the v2 eval loop and
`pack_teacher_targets` take either teacher.

The ensemble averages temperature-calibrated log-posteriors for the CTC (40 ms) and timing (20 ms) distributions,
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


def _regrid(x2: torch.Tensor, lens2: torch.Tensor, lens1: torch.Tensor, t1_max: int) -> torch.Tensor:
    """Batch [B, T2, ...] on Teacher 2's grid -> [B, t1_max, ...] on Teacher 1's grid (zeros past each length)."""
    y = x2.new_zeros((x2.shape[0], t1_max, *x2.shape[2:]))
    for b, (l2, l1) in enumerate(zip(lens2.tolist(), lens1.tolist())):
        y[b, :l1] = align_time_grid(x2[b, :l2], l1)
    return y


def _prob_average(p1: torch.Tensor, p2: torch.Tensor, w1: float, w2: float) -> torch.Tensor:
    return (w1 * p1 + w2 * p2) / (w1 + w2)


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
) -> dict[str, Any]:
    """Combine two teachers' forward outputs on Teacher 1's frame grid.

    - `log_probs` (40 ms) and `timing_log_probs` (20 ms): `log_softmax(w1 * lp1 / T1 + w2 * lp2 / T2)`.
    - `gem`/`tafkheem`/`ghunna`/`qalqalah`/`speech_state` and `boundary`/`conf`: weighted probability average, returned
      as logits (log-probabilities for multi-class, log-odds for the one-logit heads). A head only one teacher has
      passes through.
    - Teacher 1's `lengths_*` and `hidden_40ms` (L12 + L24 hidden-state KD) are kept.
    - Extras: `log_probs_t1` / `log_probs_t2` (uncalibrated, both on Teacher 1's grid, for calibration and eval),
      `inter_teacher_per` [B] (edit distance of the two greedy decodes over Teacher 1's length) and, with a
      `speech_state` head, `active_speech_ratio` [B] (mean ensemble P(speech) over valid 20 ms frames).
    """
    l20, l40 = out1["lengths_20ms"], out1["lengths_40ms"]
    lp1 = out1["log_probs"].float()
    lp2 = _regrid(out2["log_probs"].float(), out2["lengths_40ms"], l40, lp1.shape[1])
    tl1 = out1["timing_log_probs"].float()
    tl2 = _regrid(out2["timing_log_probs"].float(), out2["lengths_20ms"], l20, tl1.shape[1])

    out: dict[str, Any] = {
        "log_probs": F.log_softmax(w1 * lp1 / temp1 + w2 * lp2 / temp2, dim=-1),
        "lengths_40ms": l40,
        "timing_log_probs": F.log_softmax(w1 * tl1 / temp1 + w2 * tl2 / temp2, dim=-1),
        "lengths_20ms": l20,
        "log_probs_t1": lp1,
        "log_probs_t2": lp2,
    }
    for name in MULTICLASS_HEADS + BINARY_HEADS:
        key = f"{name}_logits"
        if key not in out1 and key not in out2:
            continue
        if key not in out2:
            out[key] = out1[key]
            continue
        a2 = _regrid(out2[key].float(), out2["lengths_20ms"], l20, out1["boundary_logits"].shape[1])
        if key not in out1:
            out[key] = a2
            continue
        a1 = out1[key].float()
        if name in BINARY_HEADS:
            p = _prob_average(torch.sigmoid(a1), torch.sigmoid(a2), w1, w2).clamp(1e-6, 1 - 1e-6)
            out[key] = torch.log(p) - torch.log1p(-p)
        else:
            p = _prob_average(a1.softmax(-1), a2.softmax(-1), w1, w2)
            out[key] = torch.log(p.clamp_min(1e-8))
    if "hidden_40ms" in out1:
        out["hidden_40ms"] = out1["hidden_40ms"]

    g1 = lp1.argmax(-1).cpu()
    g2 = lp2.argmax(-1).cpu()
    per = []
    for b, t in enumerate(l40.tolist()):
        h1, h2 = ctc_greedy_decode(g1[b, :t]), ctc_greedy_decode(g2[b, :t])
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
                 temp1: float = 1.0, temp2: float = 1.0):
        super().__init__()
        if not isinstance(teacher2, Wav2Vec2SuperTeacher) or isinstance(teacher1, Wav2Vec2SuperTeacher):
            raise TypeError("EnsembleTeacher expects (w2v-bert Teacher 1, wav2vec2 Teacher 2)")
        self.teacher1, self.teacher2 = teacher1, teacher2
        self.fe1, self.fe2 = feature_extractor_for(teacher1), feature_extractor_for(teacher2)
        self.w1, self.w2, self.temp1, self.temp2 = float(w1), float(w2), float(temp1), float(temp2)

    @property
    def config(self):
        return self.teacher1.config

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None, *,
                return_hidden_states: bool = False, apply_spec_aug: bool = False) -> dict[str, Any]:
        if attention_mask is None:
            attention_mask = torch.ones(input_values.shape, dtype=torch.long, device=input_values.device)
        wav = input_values.detach().float().cpu().numpy()
        waves = [wav[b, :n] for b, n in enumerate(attention_mask.sum(dim=1).tolist())]
        dev = input_values.device
        outs = []
        for model, fe, hidden in ((self.teacher1, self.fe1, return_hidden_states), (self.teacher2, self.fe2, False)):
            enc = fe(waves, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
            outs.append(model(enc["input_features"].to(dev), enc["attention_mask"].to(dev),
                              return_hidden_states=hidden, apply_spec_aug=False))
        return ensemble_teacher_outputs(*outs, w1=self.w1, w2=self.w2, temp1=self.temp1, temp2=self.temp2)


def greedy_ids(log_probs: torch.Tensor | np.ndarray) -> list[int]:
    """Greedy CTC decode of one unpadded [T_40, V] posterior."""
    lp = torch.as_tensor(log_probs)
    return ctc_greedy_decode(lp.argmax(-1))
