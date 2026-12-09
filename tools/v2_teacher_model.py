"""Clean-room 600M `facebook/w2v-bert-2.0` (MIT) Multi-Head Super-Teacher for Tilawa v2.

Architecture contract (`PLAN-v2.md` Section 3 & Phase 1.2):
  - Backbone: `facebook/w2v-bert-2.0` (MIT, 24-layer Conformer, D=1024, native 20 ms / 50 Hz,
    fed by `SeamlessM4TFeatureExtractor` 80-dim log-mel with stride-2 stacking -> 160-dim).
  - Primary 40 ms (25 Hz) Identity CTC head (`log_probs`, V=38):
      2x temporal Conv1d(D, D, k=3, s=2, p=1) + LayerNorm + GELU + Dropout + Linear(D, 38) -> log_softmax.
      Exact length formula: T_40 = (T_20 + 1) // 2.
  - Native 20 ms (50 Hz) Auxiliary heads (directly on final 20 ms hidden state):
      * `timing_log_probs`: [B, T_20, 38] — non-spiky frame-occupancy distribution for duration ratios
      * `gem_logits`:       [B, T_20, 2]  — single vs geminated consonant (shadda)
      * `boundary_logits`:  [B, T_20]     — phonetic unit onset detector (1-logit focal/pos-weight BCE)
      * `conf_logits`:      [B, T_20]     — frame acoustic reliability / SNR proxy target (1-logit BCE)
      * Optional articulatory heads (`tafkheem` 3-class, `ghunna` 3-class, `qalqalah` 3-class @ 20 ms)
      * Optional `speech_state_logits`: [B, T_20, 3] — silence / speech / non_speech (`PLAN-v3.md` §2)
  - Intermediate hidden states (`hidden_40ms`):
      Selected Conformer layers (default layers 12 & 24) downsampled consistently to T_40 via
      mask-aware 2-frame average pooling for Phase 2 Ablation 3 hidden-state distillation.
  - Online CTC Viterbi forced-alignment (`ctc_viterbi_align` & `build_online_20ms_targets`):
      Generates non-spiky 20 ms phone occupancy spans, onset boundaries, aligned aux targets, and
      frame-accurate `word_cuts_ms` directly from the teacher's detached 40 ms CTC `log_probs`
      with zero external aligner dependencies.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Frozen ref-v3 Vocabulary Contract (packages/core/assets/ref-v3.json, MIT)
# ---------------------------------------------------------------------------

VOCAB_SIZE = 38
BLANK_ID = 0
WORD_BOUNDARY_ID = 1
FOREIGN_ID = 37

NUM_GEM = 2
NUM_MADD = 8
NUM_TAFKHEEM = 3
NUM_GHUNNA = 3
NUM_QALQALAH = 3
NUM_SPEECH_STATE = 3
SPEECH_STATE_LABELS: tuple[str, ...] = ("silence", "speech", "non_speech")

FRAME_MS_20 = 20.0
FRAME_MS_40 = 40.0
SAMPLE_RATE = 16_000

REF_V3_SYMBOLS: tuple[str, ...] = (
    "blank",
    "|",
    "ء", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص",
    "ض", "ط", "ظ", "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي",
    "ں",
    "a", "i", "u",
    "aa", "ii", "uu",
    "foreign",
)
REF_V3_COMPACT_CHARS: tuple[str, ...] = (
    "",
    "|",
    "ء", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص",
    "ض", "ط", "ظ", "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي",
    "ں",
    "a", "i", "u",
    "A", "I", "U",
    "~",
)
assert len(REF_V3_SYMBOLS) == VOCAB_SIZE
assert len(REF_V3_COMPACT_CHARS) == VOCAB_SIZE

CHAR_TO_ID: dict[str, int] = {c: i for i, c in enumerate(REF_V3_COMPACT_CHARS) if c}
ID_TO_CHAR: dict[int, str] = {i: c for i, c in enumerate(REF_V3_COMPACT_CHARS) if c}
SYMBOL_TO_ID: dict[str, int] = {s: i for i, s in enumerate(REF_V3_SYMBOLS)}

AUX_FIELDS: tuple[str, ...] = ("gem", "tafkheem", "ghunna", "qalqalah")


def verify_ref_v3_json(ref_v3_path: str | Path) -> dict[str, Any]:
    """Verify frozen ref-v3.json matches our hardcoded V=38 ID table."""
    doc = json.loads(Path(ref_v3_path).read_text(encoding="utf-8"))
    inv = doc["inventory"]
    if inv["size"] != VOCAB_SIZE:
        raise ValueError(f"Expected ref-v3 vocab size {VOCAB_SIZE}, got {inv['size']}")
    syms = tuple(entry["symbol"] for entry in inv["vocab"])
    if syms != REF_V3_SYMBOLS:
        raise ValueError("ref-v3.json symbols differ from frozen REF_V3_SYMBOLS contract")
    return doc


def encode_ref_v3_compact(compact: str) -> list[int]:
    return [CHAR_TO_ID[c] for c in compact]


def decode_ref_v3_compact(ids: list[int] | np.ndarray) -> str:
    return "".join(ID_TO_CHAR[int(i)] for i in ids if int(i) != BLANK_ID)


def ctc_greedy_decode(frame_ids: list[int] | np.ndarray | torch.Tensor) -> list[int]:
    """Standard CTC collapse: remove consecutive duplicates, then drop blank (0)."""
    if isinstance(frame_ids, torch.Tensor):
        seq = frame_ids.detach().cpu().tolist()
    elif isinstance(frame_ids, np.ndarray):
        seq = frame_ids.tolist()
    else:
        seq = frame_ids
    out: list[int] = []
    prev = -1
    for tok in seq:
        t = int(tok)
        if t != prev and t != BLANK_ID:
            out.append(t)
        prev = t
    return out


def edit_distance(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> int:
    """Levenshtein edit distance between two integer token sequences."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    try:
        from rapidfuzz.distance import Levenshtein
        return int(Levenshtein.distance(a, b))
    except ImportError:
        pass
    row = list(range(m + 1))
    for i in range(1, n + 1):
        ai = a[i - 1]
        diag = row[0]
        row[0] = i
        for j in range(1, m + 1):
            cur = row[j]
            cost = 0 if ai == b[j - 1] else 1
            row[j] = min(cur + 1, row[j - 1] + 1, diag + cost)
            diag = cur
    return row[m]


def corpus_per(
    pairs: list[tuple[list[int], list[int]]],
    *,
    strip_word_boundary: bool = False,
) -> float:
    """Corpus-level PER (total edits / total ref tokens) over (hyp_ids, ref_ids) pairs."""
    total_edits = 0
    total_ref = 0
    for hyp, ref in pairs:
        if strip_word_boundary:
            hyp = [t for t in hyp if t != WORD_BOUNDARY_ID]
            ref = [t for t in ref if t != WORD_BOUNDARY_ID]
        total_edits += edit_distance(hyp, ref)
        total_ref += len(ref)
    return total_edits / max(1, total_ref)


# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------

@dataclass
class SuperTeacherConfig:
    pretrained_name: str = "facebook/w2v-bert-2.0"
    vocab_size: int = VOCAB_SIZE
    hidden_size: int = 1024
    num_hidden_layers: int = 24
    downsample_kernel_size: int = 3
    downsample_stride: int = 2
    head_dropout: float = 0.1
    distill_layers: tuple[int, ...] = (12, 24)
    enable_articulatory_heads: bool = True
    enable_speech_state: bool = True
    hidden_proj_dim: int = 0
    spec_aug_time_prob: float = 0.05
    spec_aug_time_len: int = 10
    spec_aug_feat_prob: float = 0.0
    spec_aug_feat_len: int = 16

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["distill_layers"] = list(self.distill_layers)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SuperTeacherConfig":
        # Configs saved before `speech_state` existed describe checkpoints without that head.
        data = {"enable_speech_state": False, **d}
        if "distill_layers" in data:
            data["distill_layers"] = tuple(int(x) for x in data["distill_layers"])
        return cls(**data)


def downsample_lengths_2x(lengths_20ms: torch.Tensor) -> torch.Tensor:
    """Exact 20 ms -> 40 ms length mapping: T_40 = ceil(T_20 / 2) = (T_20 + 1) // 2."""
    return torch.div(lengths_20ms + 1, 2, rounding_mode="floor").clamp_min(1)


def make_length_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """Boolean mask of shape [B, max_len], True for valid frames."""
    return torch.arange(max_len, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)


def downsample_hidden_2x_masked(
    hidden_20ms: torch.Tensor,
    lengths_20ms: torch.Tensor,
) -> torch.Tensor:
    """Mask-aware 2-frame average pooling [B, T_20, D] -> [B, T_40, D].

    Matches the exact time grid of `TemporalDownsampler2x` (T_40 = (T_20 + 1) // 2)
    without adding trainable parameters or distorting Conformer representation geometry.
    Padded output frames are guaranteed to be exact zeros.
    """
    B, T20, D = hidden_20ms.shape
    mask_20 = make_length_mask(lengths_20ms, T20).to(hidden_20ms.dtype)  # [B, T20]
    x = hidden_20ms * mask_20.unsqueeze(-1)
    if T20 % 2 == 1:
        x = F.pad(x, (0, 0, 0, 1))
        mask_20 = F.pad(mask_20, (0, 1))
    T40 = x.shape[1] // 2
    x_pairs = x.view(B, T40, 2, D)
    m_pairs = mask_20.view(B, T40, 2)
    denom = m_pairs.sum(dim=2, keepdim=True)  # [B, T40, 1]
    out = x_pairs.sum(dim=2) / denom.clamp_min(1.0)
    valid_40 = (denom > 0).to(out.dtype)
    return out * valid_40


class TemporalDownsampler2x(nn.Module):
    """2x temporal downsampler (20 ms -> 40 ms) with explicit mask hygiene."""

    def __init__(self, hidden_size: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError(f"kernel_size must be odd for exact (T+1)//2 length, got {kernel_size}")
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            stride=2,
            padding=kernel_size // 2,
            bias=True,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, hidden_20ms: torch.Tensor, lengths_20ms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T20, _ = hidden_20ms.shape
        mask_20 = make_length_mask(lengths_20ms, T20).unsqueeze(-1).to(hidden_20ms.dtype)
        x = (hidden_20ms * mask_20).transpose(1, 2)  # [B, D, T20]
        y = self.conv(x).transpose(1, 2)             # [B, T40, D], T40 = (T20 + 1) // 2
        lengths_40ms = downsample_lengths_2x(lengths_20ms)
        mask_40 = make_length_mask(lengths_40ms, y.shape[1]).unsqueeze(-1).to(y.dtype)
        y = self.drop(self.act(self.norm(y))) * mask_40
        return y, lengths_40ms


def apply_feature_spec_augment(
    input_features: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    time_prob: float = 0.05,
    time_len: int = 10,
    feat_prob: float = 0.0,
    feat_len: int = 16,
) -> torch.Tensor:
    """In-graph SpecAugment masking on 160-dim stride-2 stacked log-mel inputs."""
    if time_prob <= 0.0 and feat_prob <= 0.0:
        return input_features
    B, T, F_dim = input_features.shape
    out = input_features.clone()
    lengths = attention_mask.sum(dim=1)
    if time_prob > 0.0 and time_len > 0 and T > 1:
        for b in range(B):
            L = int(lengths[b].item())
            if L <= 2:
                continue
            n_spans = max(1, int(round(L * time_prob / max(1, time_len * 0.5))))
            max_span = min(time_len, max(1, L // 4))
            for _ in range(n_spans):
                span = int(torch.randint(1, max_span + 1, (1,), device=input_features.device).item())
                start = int(torch.randint(0, max(1, L - span + 1), (1,), device=input_features.device).item())
                out[b, start : start + span, :] = 0.0
    if feat_prob > 0.0 and feat_len > 0 and F_dim > 1:
        n_f = max(1, int(round(F_dim * feat_prob / max(1, feat_len * 0.5))))
        for b in range(B):
            for _ in range(n_f):
                span = int(torch.randint(1, min(feat_len, F_dim // 4) + 1, (1,), device=input_features.device).item())
                start = int(torch.randint(0, max(1, F_dim - span + 1), (1,), device=input_features.device).item())
                out[b, :, start : start + span] = 0.0
    return out


class SuperTeacherModel(nn.Module):
    """600M bidirectional `facebook/w2v-bert-2.0` Multi-Head Super-Teacher.

    Can be constructed either:
      - From pretrained HF weights via `SuperTeacherModel.from_pretrained(...)`
      - From any `Wav2Vec2BertConfig` (including tiny configs for fast local unit tests)
        via `SuperTeacherModel.from_backbone_config(backbone_cfg, teacher_cfg)`
    """

    def __init__(self, backbone: nn.Module, config: SuperTeacherConfig):
        super().__init__()
        self.backbone = backbone
        bcfg = backbone.config
        hidden_size = int(bcfg.hidden_size)
        num_layers = int(bcfg.num_hidden_layers)

        # Normalize config against actual backbone dimensions (critical for tiny test models).
        valid_layers = tuple(sorted({max(1, min(num_layers, int(l))) for l in config.distill_layers}))
        self.config = SuperTeacherConfig(
            **{
                **config.to_dict(),
                "hidden_size": hidden_size,
                "num_hidden_layers": num_layers,
                "distill_layers": valid_layers,
            }
        )

        # Primary 40 ms (25 Hz) Identity CTC Head
        self.downsampler_40ms = TemporalDownsampler2x(
            hidden_size=hidden_size,
            kernel_size=self.config.downsample_kernel_size,
            dropout=self.config.head_dropout,
        )
        self.ctc_head = nn.Linear(hidden_size, self.config.vocab_size)

        # Native 20 ms (50 Hz) Auxiliary Heads
        self.aux_norm = nn.LayerNorm(hidden_size)
        self.aux_drop = nn.Dropout(self.config.head_dropout)
        self.timing_head = nn.Linear(hidden_size, self.config.vocab_size)
        self.gem_head = nn.Linear(hidden_size, NUM_GEM)
        self.boundary_head = nn.Linear(hidden_size, 1)
        self.conf_head = nn.Linear(hidden_size, 1)

        if self.config.enable_articulatory_heads:
            self.tafkheem_head = nn.Linear(hidden_size, NUM_TAFKHEEM)
            self.ghunna_head = nn.Linear(hidden_size, NUM_GHUNNA)
            self.qalqalah_head = nn.Linear(hidden_size, NUM_QALQALAH)
        else:
            self.tafkheem_head = None
            self.ghunna_head = None
            self.qalqalah_head = None

        self.speech_state_head = nn.Linear(hidden_size, NUM_SPEECH_STATE) if self.config.enable_speech_state else None

        # Optional learned linear projector for intermediate hidden states
        if self.config.hidden_proj_dim > 0:
            self.hidden_projectors = nn.ModuleDict(
                {str(l): nn.Linear(hidden_size, self.config.hidden_proj_dim, bias=False) for l in valid_layers}
            )
        else:
            self.hidden_projectors = None

        # Initialize boundary head bias slightly negative (onsets are ~15-20% of 20 ms frames)
        nn.init.constant_(self.boundary_head.bias, -1.5)

    @classmethod
    def from_backbone_config(
        cls,
        backbone_config: Any,
        teacher_config: SuperTeacherConfig | None = None,
    ) -> "SuperTeacherModel":
        from transformers import Wav2Vec2BertModel

        cfg = teacher_config or SuperTeacherConfig()
        backbone = Wav2Vec2BertModel(backbone_config)
        return cls(backbone=backbone, config=cfg)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name: str = "facebook/w2v-bert-2.0",
        teacher_config: SuperTeacherConfig | None = None,
        cache_dir: str | None = None,
    ) -> "SuperTeacherModel":
        from transformers import Wav2Vec2BertModel

        cfg = teacher_config or SuperTeacherConfig(pretrained_name=pretrained_name)
        backbone = Wav2Vec2BertModel.from_pretrained(pretrained_name, cache_dir=cache_dir)
        return cls(backbone=backbone, config=cfg)

    def enable_gradient_checkpointing(self) -> None:
        if hasattr(self.backbone, "activation_checkpointing_enable"):
            self.backbone.activation_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        elif hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = trainable

    def parameter_summary(self) -> dict[str, int]:
        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        head_params = total_params - backbone_params
        return {
            "total_params": total_params,
            "backbone_params": backbone_params,
            "head_params": head_params,
            "trainable_params": trainable_params,
        }

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        return_hidden_states: bool = False,
        apply_spec_aug: bool = False,
    ) -> dict[str, Any]:
        """Forward pass through 600M w2v-bert-2.0 backbone and all 40ms/20ms heads.

        Args:
            input_features: [B, T_20, 160] from SeamlessM4TFeatureExtractor (20 ms / 50 Hz).
            attention_mask: [B, T_20] binary mask (1=valid, 0=pad). Defaults to all-ones.
            return_hidden_states: If True, also return `hidden_40ms` dict for `config.distill_layers`.
            apply_spec_aug: Apply training SpecAugment to `input_features`.

        Returns:
            Dictionary with keys:
              - `log_probs`:        [B, T_40, 38] float32 log-probabilities (40 ms / 25 Hz)
              - `lengths_40ms`:     [B] int64
              - `timing_log_probs`: [B, T_20, 38] float32 log-probabilities (20 ms / 50 Hz)
              - `lengths_20ms`:     [B] int64
              - `gem_logits`:       [B, T_20, 2]
              - `boundary_logits`:  [B, T_20]
              - `conf_logits`:      [B, T_20]
              - `tafkheem_logits`:  [B, T_20, 3] (if enabled)
              - `ghunna_logits`:    [B, T_20, 3] (if enabled)
              - `qalqalah_logits`:  [B, T_20, 3] (if enabled)
              - `speech_state_logits`: [B, T_20, 3] (if enabled)
              - `hidden_40ms`:      dict[int, Tensor[B, T_40, D_out]] (if return_hidden_states)
        """
        B, T20, _ = input_features.shape
        if attention_mask is None:
            attention_mask = torch.ones((B, T20), dtype=torch.long, device=input_features.device)
        else:
            attention_mask = attention_mask.to(device=input_features.device)

        lengths_20ms = attention_mask.sum(dim=1).to(dtype=torch.long).clamp_min(1)

        feats = input_features
        if apply_spec_aug and self.training:
            feats = apply_feature_spec_augment(
                feats,
                attention_mask,
                time_prob=self.config.spec_aug_time_prob,
                time_len=self.config.spec_aug_time_len,
                feat_prob=self.config.spec_aug_feat_prob,
                feat_len=self.config.spec_aug_feat_len,
            )

        need_hs = return_hidden_states
        enc_out = self.backbone(
            input_features=feats,
            attention_mask=attention_mask,
            output_hidden_states=need_hs,
            return_dict=True,
        )
        h_20 = enc_out.last_hidden_state  # [B, T20, D]

        # Primary 40 ms CTC head
        h_40, lengths_40ms = self.downsampler_40ms(h_20, lengths_20ms)
        ctc_logits = self.ctc_head(h_40)
        log_probs = F.log_softmax(ctc_logits.float(), dim=-1)

        # Native 20 ms Auxiliary heads
        h_aux = self.aux_drop(self.aux_norm(h_20))
        timing_logits = self.timing_head(h_aux)
        timing_log_probs = F.log_softmax(timing_logits.float(), dim=-1)
        gem_logits = self.gem_head(h_aux)
        boundary_logits = self.boundary_head(h_aux).squeeze(-1)
        conf_logits = self.conf_head(h_aux).squeeze(-1)

        out: dict[str, Any] = {
            "log_probs": log_probs,
            "lengths_40ms": lengths_40ms,
            "timing_log_probs": timing_log_probs,
            "lengths_20ms": lengths_20ms,
            "gem_logits": gem_logits,
            "boundary_logits": boundary_logits,
            "conf_logits": conf_logits,
        }

        if self.config.enable_articulatory_heads:
            out["tafkheem_logits"] = self.tafkheem_head(h_aux)
            out["ghunna_logits"] = self.ghunna_head(h_aux)
            out["qalqalah_logits"] = self.qalqalah_head(h_aux)
        if self.speech_state_head is not None:
            out["speech_state_logits"] = self.speech_state_head(h_aux)

        if return_hidden_states:
            # hidden_states[0] is post-feature-projection; hidden_states[k] is output of layer k (1..L).
            hs_tuple = enc_out.hidden_states
            hidden_40ms: dict[int, torch.Tensor] = {}
            for layer_idx in self.config.distill_layers:
                h_layer = hs_tuple[layer_idx]
                h_ds = downsample_hidden_2x_masked(h_layer, lengths_20ms)
                if self.hidden_projectors is not None:
                    h_ds = self.hidden_projectors[str(layer_idx)](h_ds)
                hidden_40ms[layer_idx] = h_ds
            out["hidden_40ms"] = hidden_40ms

        return out


# ---------------------------------------------------------------------------
# Online CTC Viterbi Forced-Alignment & 20 ms Target Generation
# ---------------------------------------------------------------------------

@dataclass
class AlignmentResult:
    """Single-utterance forced alignment result."""
    token_spans_40ms: list[tuple[int, int]]  # [(start_40, end_40_excl), ...] len = L
    token_spans_20ms: list[tuple[int, int]]  # [(start_20, end_20_excl), ...] len = L
    token_scores: list[float]                # mean log-prob per aligned token
    path_40ms: list[int]                     # CTC state path length T_40
    used_fallback: bool = False


def _uniform_fallback_spans(num_tokens: int, T_40: int, T_20: int) -> AlignmentResult:
    """Deterministic proportional fallback when a clip is too short for CTC Viterbi."""
    if num_tokens <= 0 or T_40 <= 0 or T_20 <= 0:
        return AlignmentResult([], [], [], [0] * max(0, T_40), used_fallback=True)
    spans_40: list[tuple[int, int]] = []
    spans_20: list[tuple[int, int]] = []
    for k in range(num_tokens):
        s40 = int(math.floor(k * T_40 / num_tokens))
        e40 = max(s40 + 1, int(math.floor((k + 1) * T_40 / num_tokens)))
        e40 = min(e40, T_40)
        s40 = min(s40, max(0, T_40 - 1))
        spans_40.append((s40, max(s40 + 1, e40)))

        s20 = int(math.floor(k * T_20 / num_tokens))
        e20 = max(s20 + 1, int(math.floor((k + 1) * T_20 / num_tokens)))
        e20 = min(e20, T_20)
        s20 = min(s20, max(0, T_20 - 1))
        spans_20.append((s20, max(s20 + 1, e20)))
    return AlignmentResult(
        token_spans_40ms=spans_40,
        token_spans_20ms=spans_20,
        token_scores=[-2.0] * num_tokens,
        path_40ms=[0] * T_40,
        used_fallback=True,
    )


def ctc_viterbi_align(
    log_probs_40ms: torch.Tensor | np.ndarray,
    target_ids: list[int] | np.ndarray | torch.Tensor,
    *,
    T_20: int | None = None,
    max_pause_absorb_40ms: int = 2,
) -> AlignmentResult:
    """Exact CTC Viterbi forced-alignment producing non-spiky 40 ms and 20 ms phone spans.

    Args:
        log_probs_40ms: [T_40, V] float log-probabilities for ONE valid utterance (unpadded).
        target_ids: [L] target token IDs in `1..V-1` (no blanks).
        T_20: Optional exact 20 ms frame count (defaults to `2 * T_40`).
        max_pause_absorb_40ms: Inter-word silence gaps longer than this (in 40 ms frames)
            remain `blank` (0) instead of being absorbed into adjacent phones.

    Returns:
        AlignmentResult with contiguous non-spiky phone occupancy spans at 40 ms & 20 ms.
    """
    if isinstance(log_probs_40ms, torch.Tensor):
        lp = log_probs_40ms.detach().float().cpu().numpy()
    else:
        lp = np.asarray(log_probs_40ms, dtype=np.float32)

    if isinstance(target_ids, torch.Tensor):
        targets = [int(x) for x in target_ids.detach().cpu().tolist() if int(x) != BLANK_ID]
    elif isinstance(target_ids, np.ndarray):
        targets = [int(x) for x in target_ids.tolist() if int(x) != BLANK_ID]
    else:
        targets = [int(x) for x in target_ids if int(x) != BLANK_ID]

    T40 = int(lp.shape[0])
    T20 = int(T_20) if T_20 is not None else 2 * T40
    L = len(targets)

    # Check minimum CTC frames needed (repeats require an intervening blank frame).
    min_frames = L + sum(1 for i in range(1, L) if targets[i] == targets[i - 1])
    if L == 0 or T40 == 0 or T40 < min_frames or not np.isfinite(lp).all():
        return _uniform_fallback_spans(L, T40, T20)

    M = 2 * L + 1
    states = np.zeros(M, dtype=np.int64)
    states[1::2] = np.asarray(targets, dtype=np.int64)

    # Precompute which states allow a +2 jump (skipping blank between distinct symbols).
    can_skip = np.zeros(M, dtype=np.bool_)
    if M > 2:
        can_skip[2:] = (states[2:] != BLANK_ID) & (states[2:] != states[:-2])
    skip_idx = np.nonzero(can_skip)[0]

    NEG_INF = -1e30
    dp_prev = np.full(M, NEG_INF, dtype=np.float64)
    dp_prev[0] = float(lp[0, BLANK_ID])
    dp_prev[1] = float(lp[0, states[1]])

    backptr = np.zeros((T40, M), dtype=np.int32)
    idx_all = np.arange(M, dtype=np.int32)

    for t in range(1, T40):
        emit = lp[t, states].astype(np.float64)

        # Stay in s
        best_score = dp_prev.copy()
        best_prev = idx_all.copy()

        # Advance by 1: s-1 -> s
        s1 = dp_prev[:-1]
        better1 = s1 > best_score[1:]
        best_score[1:] = np.where(better1, s1, best_score[1:])
        best_prev[1:] = np.where(better1, idx_all[:-1], best_prev[1:])

        # Skip blank by 2: s-2 -> s where allowed
        if skip_idx.size > 0:
            s2 = dp_prev[skip_idx - 2]
            better2 = s2 > best_score[skip_idx]
            best_score[skip_idx] = np.where(better2, s2, best_score[skip_idx])
            best_prev[skip_idx] = np.where(better2, skip_idx - 2, best_prev[skip_idx])

        dp_curr = best_score + emit
        # Guard underflow to NEG_INF for unreachable states
        dp_curr = np.where(best_score <= NEG_INF * 0.5, NEG_INF, dp_curr)
        backptr[t] = best_prev
        dp_prev = dp_curr

    # Pick final state among last token (M-2) and trailing blank (M-1)
    if dp_prev[M - 1] >= dp_prev[M - 2]:
        end_state = M - 1
    else:
        end_state = M - 2

    if dp_prev[end_state] <= NEG_INF * 0.5:
        return _uniform_fallback_spans(L, T40, T20)

    path = np.empty(T40, dtype=np.int32)
    s = end_state
    for t in range(T40 - 1, -1, -1):
        path[t] = s
        s = int(backptr[t, s])

    # Extract raw emitted intervals [emit_s, emit_e) for each odd token state 2*k + 1
    emit_starts = [-1] * L
    emit_ends = [-1] * L
    token_scores = [0.0] * L
    for t in range(T40):
        st = int(path[t])
        if st % 2 == 1:
            k = st // 2
            if emit_starts[k] == -1:
                emit_starts[k] = t
            emit_ends[k] = t + 1
            token_scores[k] += float(lp[t, targets[k]])

    # Safety check: every token must be visited in a valid CTC path
    if any(st == -1 for st in emit_starts):
        return _uniform_fallback_spans(L, T40, T20)

    for k in range(L):
        n_f = max(1, emit_ends[k] - emit_starts[k])
        token_scores[k] /= n_f

    # Expand emitted spikes into non-spiky phone occupancy spans by splitting inter-token blanks.
    # Leading/trailing silence stays blank (0). Long inter-word pauses adjacent to `|` stay blank.
    span_starts_40 = list(emit_starts)
    span_ends_40 = list(emit_ends)
    for k in range(L - 1):
        gap_s = emit_ends[k]
        gap_e = emit_starts[k + 1]
        gap_len = gap_e - gap_s
        if gap_len <= 0:
            continue
        near_boundary = (targets[k] == WORD_BOUNDARY_ID) or (targets[k + 1] == WORD_BOUNDARY_ID)
        if near_boundary and gap_len > max_pause_absorb_40ms:
            # Leave long inter-word pause as blank (0); absorb at most 1 edge frame per phone
            if targets[k] != WORD_BOUNDARY_ID:
                span_ends_40[k] = min(gap_e, gap_s + 1)
            if targets[k + 1] != WORD_BOUNDARY_ID:
                span_starts_40[k + 1] = max(span_ends_40[k], gap_e - 1)
        elif targets[k] == WORD_BOUNDARY_ID:
            # Keep `|` crisp (emitted span only) and let following consonant start right after
            span_starts_40[k + 1] = gap_s
        elif targets[k + 1] == WORD_BOUNDARY_ID:
            # Let preceding phone extend up to `|`
            span_ends_40[k] = gap_e
        else:
            mid = gap_s + gap_len // 2
            span_ends_40[k] = mid
            span_starts_40[k + 1] = mid

    spans_40 = [(span_starts_40[k], max(span_starts_40[k] + 1, span_ends_40[k])) for k in range(L)]

    # Project 40 ms spans cleanly onto native 20 ms frame grid [0, T20)
    spans_20: list[tuple[int, int]] = []
    for s40, e40 in spans_40:
        s20 = min(max(0, 2 * s40), max(0, T20 - 1))
        e20 = min(T20, max(s20 + 1, 2 * e40))
        spans_20.append((s20, e20))

    return AlignmentResult(
        token_spans_40ms=spans_40,
        token_spans_20ms=spans_20,
        token_scores=token_scores,
        path_40ms=path.tolist(),
        used_fallback=False,
    )


def extract_word_cuts_ms(
    target_ids: list[int],
    alignment: AlignmentResult,
) -> list[dict[str, Any]]:
    """Extract frame-accurate word boundary timestamps (ms) from aligned `ref-v3` tokens.

    Words are separated by `WORD_BOUNDARY_ID == 1` (`|`). Each cut records:
      `{"word_idx": j, "start_ms": int, "end_ms": int, "n_tokens": int, "confidence": float}`
    """
    if not target_ids or len(alignment.token_spans_20ms) != len(target_ids):
        return []

    cuts: list[dict[str, Any]] = []
    cur_indices: list[int] = []

    def _flush() -> None:
        if not cur_indices:
            return
        first_i = cur_indices[0]
        last_i = cur_indices[-1]
        s20 = alignment.token_spans_20ms[first_i][0]
        e20 = alignment.token_spans_20ms[last_i][1]
        mean_lp = float(np.mean([alignment.token_scores[i] for i in cur_indices]))
        conf = float(math.exp(max(-20.0, min(0.0, mean_lp))))
        cuts.append(
            {
                "word_idx": len(cuts),
                "start_ms": int(round(s20 * FRAME_MS_20)),
                "end_ms": int(round(e20 * FRAME_MS_20)),
                "n_tokens": len(cur_indices),
                "confidence": round(conf, 4),
            }
        )
        cur_indices.clear()

    for i, tid in enumerate(target_ids):
        if int(tid) == WORD_BOUNDARY_ID:
            _flush()
        elif int(tid) != BLANK_ID:
            cur_indices.append(i)
    _flush()
    return cuts


def parse_aux_sequence(raw: str | list[int] | np.ndarray | None, expected_len: int) -> list[int] | None:
    """Normalize an aux sequence (compact digit string like '0010...' or int list) to list[int]."""
    if raw is None:
        return None
    if isinstance(raw, str):
        if len(raw) == 0:
            return None
        seq = [int(ch) for ch in raw]
    elif isinstance(raw, np.ndarray):
        seq = [int(x) for x in raw.tolist()]
    else:
        if any(x is None for x in raw):  # unknown acoustic aux: mask, never negative
            return None
        seq = [int(x) for x in raw]
    if len(seq) != expected_len:
        return None
    return seq


def snr_to_conf_target(
    snr_db: float | None = None,
    *,
    clipped_frac: float = 0.0,
    codec_kbps: float | None = None,
    is_clean_source: bool = True,
) -> float:
    """Map acoustic degradation metadata to a smooth frame reliability target in [0.05, 0.98].

    Used to supervise the 20 ms `conf` head during training without external SNR estimators.
    """
    if snr_db is None:
        base = 0.96 if is_clean_source else 0.78
    else:
        # Logistic curve centered at 10 dB SNR: 0 dB -> ~0.18, 10 dB -> 0.55, 25 dB -> ~0.95
        base = 1.0 / (1.0 + math.exp(-0.18 * (float(snr_db) - 8.5)))
        if not is_clean_source:
            base *= 0.92

    # Penalize severe clipping (clipped_frac in [0, 1])
    clip_pen = max(0.0, min(0.5, 2.5 * float(clipped_frac)))
    base *= 1.0 - clip_pen

    # Mild penalty for low-bitrate phone/WebRTC codecs (< 32 kbps)
    if codec_kbps is not None and codec_kbps > 0:
        if codec_kbps < 24.0:
            base *= 0.85
        elif codec_kbps < 48.0:
            base *= 0.93

    return float(max(0.05, min(0.98, base)))


def speech_state_from_timing_ids(ids: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Map 20 ms phone-occupancy IDs to `speech_state` classes (0=silence, 1=speech, 2=non_speech).

    `blank` (outside every aligned span) -> silence, `foreign` -> non_speech, phones and `|` -> speech.
    Negative (ignored) frames pass through unchanged.
    """
    xp = torch if isinstance(ids, torch.Tensor) else np
    state = xp.where(ids == BLANK_ID, 0, xp.where(ids == FOREIGN_ID, 2, 1))
    return xp.where(ids < 0, ids, state)


def conf_to_frames(conf: float | np.ndarray | list[float] | None, n_frames: int, default: float = 0.90) -> np.ndarray:
    """Per-frame `conf` target `[n_frames]` from a scalar or a per-20 ms array on a nearby grid.

    `v2_phone_aug` emits one value per 320 samples of the augmented wave; feature front ends give a
    frame count within a frame or two of that, so the array is linearly resampled onto `n_frames`.
    """
    n = max(0, int(n_frames))
    arr = np.asarray(default if conf is None else conf, dtype=np.float32).reshape(-1)
    if arr.size <= 1:
        return np.full(n, float(arr[0]) if arr.size else default, dtype=np.float32)
    pos = np.clip((np.arange(n) + 0.5) * (arr.size / max(1, n)) - 0.5, 0, arr.size - 1)
    return np.interp(pos, np.arange(arr.size), arr).astype(np.float32)


def build_online_20ms_targets(
    log_probs_40ms: torch.Tensor,
    lengths_40ms: torch.Tensor,
    lengths_20ms: torch.Tensor,
    targets_list: list[list[int]],
    aux_list: list[dict[str, list[int] | None]] | None = None,
    conf_scalars: list[float] | None = None,
    *,
    max_T_20: int | None = None,
    ignore_index: int = -100,
) -> tuple[dict[str, torch.Tensor], list[AlignmentResult]]:
    """Run online CTC Viterbi forced-alignment on a batch and construct all 20 ms targets.

    Args:
        log_probs_40ms: [B, T_40_max, V] detached 40 ms log-probs from the teacher.
        lengths_40ms:   [B] valid 40 ms frame counts.
        lengths_20ms:   [B] valid 20 ms frame counts.
        targets_list:   List of length B, each a list[int] of ref-v3 token IDs (1..37).
        aux_list:       Optional list of length B, each dict mapping aux field
                        ('gem', 'tafkheem', 'ghunna', 'qalqalah') -> list[int] of len(targets_list[b]) or None.
        conf_scalars:   Optional list of length B of utterance reliability targets in [0, 1].
        max_T_20:       Optional padded 20 ms sequence length (>= lengths_20ms.max()) to match
                        feature extractor trailing padding cleanly.

    Returns:
        (targets_dict, alignments) where `targets_dict` contains tensors on `log_probs_40ms.device`:
          - `timing`:   [B, T_20_max] int64 (`ignore_index` on pad)
          - `boundary`: [B, T_20_max] float32 (`1.0` at phone onsets, `0.0` elsewhere)
          - `conf`:     [B, T_20_max] float32 (in [0, 1])
          - `valid_20`: [B, T_20_max] bool
          - `speech_state`: [B, T_20_max] int64 (0=silence, 1=speech, 2=non_speech; `ignore_index` on pad)
          - `gem`, `tafkheem`, `ghunna`, `qalqalah`: [B, T_20_max] int64 (`ignore_index` when padded or aux absent)
    """
    device = log_probs_40ms.device
    B = len(targets_list)
    T20_max = max(int(lengths_20ms.max().item()), int(max_T_20) if max_T_20 is not None else 0)

    timing_np = np.full((B, T20_max), ignore_index, dtype=np.int64)
    boundary_np = np.zeros((B, T20_max), dtype=np.float32)
    conf_np = np.full((B, T20_max), 0.90, dtype=np.float32)
    valid_np = np.zeros((B, T20_max), dtype=np.bool_)
    aux_np = {f: np.full((B, T20_max), ignore_index, dtype=np.int64) for f in AUX_FIELDS}

    lp_cpu = log_probs_40ms.detach().float().cpu().numpy()
    l40_list = lengths_40ms.detach().cpu().tolist()
    l20_list = lengths_20ms.detach().cpu().tolist()

    alignments: list[AlignmentResult] = []
    for b in range(B):
        t40 = int(l40_list[b])
        t20 = int(l20_list[b])
        valid_np[b, :t20] = True
        timing_np[b, :t20] = BLANK_ID

        c_val = float(conf_scalars[b]) if conf_scalars is not None else 0.90
        conf_np[b, :t20] = c_val

        tids = [int(x) for x in targets_list[b] if int(x) != BLANK_ID]
        aln = ctc_viterbi_align(lp_cpu[b, :t40], tids, T_20=t20)
        alignments.append(aln)

        item_aux = aux_list[b] if aux_list is not None else None
        parsed_aux: dict[str, list[int] | None] = {}
        for f in AUX_FIELDS:
            seq = parse_aux_sequence(item_aux.get(f) if item_aux else None, len(tids))
            parsed_aux[f] = seq
            if seq is not None:
                # Default valid frames to class 0 (single / none / moraqaq) when aux is annotated
                aux_np[f][b, :t20] = 0

        for k, (s20, e20) in enumerate(aln.token_spans_20ms):
            tid = tids[k]
            timing_np[b, s20:e20] = tid
            if tid != WORD_BOUNDARY_ID and s20 < t20:
                boundary_np[b, s20] = 1.0
            for f in AUX_FIELDS:
                seq = parsed_aux[f]
                if seq is not None:
                    aux_np[f][b, s20:e20] = seq[k]

    out: dict[str, torch.Tensor] = {
        "timing": torch.from_numpy(timing_np).to(device),
        "boundary": torch.from_numpy(boundary_np).to(device),
        "conf": torch.from_numpy(conf_np).to(device),
        "valid_20": torch.from_numpy(valid_np).to(device),
        "speech_state": torch.from_numpy(speech_state_from_timing_ids(timing_np)).to(device),
    }
    for f in AUX_FIELDS:
        out[f] = torch.from_numpy(aux_np[f]).to(device)
    return out, alignments


# ---------------------------------------------------------------------------
# Multi-Task Loss with Two-Stage Warmup
# ---------------------------------------------------------------------------

@dataclass
class LossWeights:
    ctc: float = 1.0
    timing: float = 0.25
    gem: float = 0.15
    boundary: float = 0.15
    conf: float = 0.10
    tafkheem: float = 0.05
    ghunna: float = 0.05
    qalqalah: float = 0.05
    speech_state: float = 0.10
    boundary_pos_weight: float = 4.0
    boundary_focal_gamma: float = 1.5
    gem_pos_weight: float = 3.0
    timing_label_smoothing: float = 0.05
    aux_warmup_steps: int = 2000
    aux_ramp_steps: int = 1000


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    pos_weight: float = 4.0,
    gamma: float = 1.5,
) -> torch.Tensor:
    """Numerically stable focal BCE with pos_weight over masked frames."""
    logits_f = logits.float()
    targets_f = targets.float()
    pw = torch.tensor(pos_weight, device=logits.device, dtype=torch.float32)
    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, pos_weight=pw, reduction="none")
    probs = torch.sigmoid(logits_f)
    p_t = probs * targets_f + (1.0 - probs) * (1.0 - targets_f)
    focal = ((1.0 - p_t).clamp_min(0.0) ** gamma) * bce
    mask_f = valid_mask.float()
    denom = mask_f.sum()
    if denom.item() == 0:
        return logits_f.sum() * 0.0
    return (focal * mask_f).sum() / denom.clamp_min(1.0)


def masked_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    class_weights: list[float] | None = None,
    label_smoothing: float = 0.0,
    is_log_probs: bool = False,
) -> torch.Tensor:
    """Safe masked cross-entropy / NLL that returns 0.0 (preserving grad graph) if all ignored."""
    B, T, C = logits.shape
    flat_logits = logits.float().reshape(B * T, C)
    flat_targets = targets.long().reshape(B * T)
    valid = flat_targets != ignore_index
    if not bool(valid.any().item()):
        return flat_logits.sum() * 0.0

    weight = (
        torch.tensor(class_weights, device=logits.device, dtype=torch.float32)
        if class_weights is not None
        else None
    )
    if is_log_probs:
        # Smooth NLL when inputs are already log_softmax probabilities
        if label_smoothing > 0.0:
            v_lp = flat_logits[valid]
            v_t = flat_targets[valid]
            nll = F.nll_loss(v_lp, v_t, weight=weight, reduction="mean")
            smooth = -v_lp.mean(dim=-1).mean()
            return (1.0 - label_smoothing) * nll + label_smoothing * smooth
        return F.nll_loss(flat_logits, flat_targets, weight=weight, ignore_index=ignore_index, reduction="mean")

    return F.cross_entropy(
        flat_logits,
        flat_targets,
        weight=weight,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
        reduction="mean",
    )


class SuperTeacherCriterion(nn.Module):
    """Joint 40 ms CTC + online-aligned 20 ms multi-head loss with two-stage ramp."""

    def __init__(self, weights: LossWeights | None = None):
        super().__init__()
        self.w = weights or LossWeights()

    def aux_scale(self, step: int) -> float:
        """Stage A (step < aux_warmup_steps): 0.0 -> linear ramp to 1.0 in Stage B."""
        if step < self.w.aux_warmup_steps:
            return 0.0
        if self.w.aux_ramp_steps <= 0:
            return 1.0
        return float(min(1.0, (step - self.w.aux_warmup_steps + 1) / self.w.aux_ramp_steps))

    def forward(
        self,
        outputs: dict[str, Any],
        ctc_targets_concat: torch.Tensor,
        ctc_target_lens: torch.Tensor,
        targets_list: list[list[int]],
        *,
        aux_list: list[dict[str, list[int] | None]] | None = None,
        conf_scalars: list[float] | None = None,
        conf_20ms: torch.Tensor | None = None,
        step: int = 0,
        precomputed_20ms_targets: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """`conf_20ms` ([B, T_20], post-augmentation per-frame reliability) wins over `conf_scalars`."""
        log_probs = outputs["log_probs"].float()          # [B, T40, V]
        lengths_40ms = outputs["lengths_40ms"].long()
        lengths_20ms = outputs["lengths_20ms"].long()

        # Primary 40 ms CTC loss (normalized by valid 40 ms frames for batch-length invariance)
        frames_40 = lengths_40ms.sum().clamp_min(1)
        ctc_loss = (
            F.ctc_loss(
                log_probs.transpose(0, 1),
                ctc_targets_concat.to(log_probs.device, dtype=torch.long),
                lengths_40ms,
                ctc_target_lens.to(log_probs.device, dtype=torch.long),
                blank=BLANK_ID,
                reduction="sum",
                zero_infinity=True,
            )
            / frames_40
        )

        scale = self.aux_scale(step)
        B, T20 = outputs["boundary_logits"].shape
        valid_20 = make_length_mask(lengths_20ms, T20)

        # `conf` head needs no forced alignment; supervise from step 0!
        if precomputed_20ms_targets is not None and "conf" in precomputed_20ms_targets:
            conf_tgt = precomputed_20ms_targets["conf"].to(log_probs.device, dtype=torch.float32)
        elif conf_20ms is not None:
            conf_tgt = conf_20ms.to(log_probs.device, dtype=torch.float32)[:, :T20]
        else:
            c_vals = conf_scalars if conf_scalars is not None else [0.90] * B
            conf_tgt = torch.tensor(c_vals, device=log_probs.device, dtype=torch.float32).unsqueeze(1).expand(B, T20)
        conf_bce = F.binary_cross_entropy_with_logits(
            outputs["conf_logits"].float(),
            conf_tgt.clamp(0.0, 1.0),
            reduction="none",
        )
        conf_loss = (conf_bce * valid_20.float()).sum() / valid_20.float().sum().clamp_min(1.0)

        # Alignment-derived 20 ms heads (Stage B / post-warmup)
        if scale > 0.0:
            if precomputed_20ms_targets is not None:
                t20_targets = precomputed_20ms_targets
            else:
                t20_targets, _ = build_online_20ms_targets(
                    log_probs_40ms=log_probs,
                    lengths_40ms=lengths_40ms,
                    lengths_20ms=lengths_20ms,
                    targets_list=targets_list,
                    aux_list=aux_list,
                    conf_scalars=conf_scalars,
                    max_T_20=T20,
                )

            timing_loss = masked_ce_loss(
                outputs["timing_log_probs"],
                t20_targets["timing"],
                label_smoothing=self.w.timing_label_smoothing,
                is_log_probs=True,
            )
            gem_loss = masked_ce_loss(
                outputs["gem_logits"],
                t20_targets["gem"],
                class_weights=[1.0, self.w.gem_pos_weight],
            )
            boundary_loss = focal_bce_with_logits(
                outputs["boundary_logits"],
                t20_targets["boundary"],
                t20_targets["valid_20"],
                pos_weight=self.w.boundary_pos_weight,
                gamma=self.w.boundary_focal_gamma,
            )

            art_losses: dict[str, torch.Tensor] = {}
            for field in ("tafkheem", "ghunna", "qalqalah", "speech_state"):
                key = f"{field}_logits"
                if key in outputs:
                    art_losses[field] = masked_ce_loss(outputs[key], t20_targets[field])
        else:
            # Stage A: attach zero-weight graph references so DDP sees all parameters used cleanly!
            timing_loss = outputs["timing_log_probs"].sum() * 0.0
            gem_loss = outputs["gem_logits"].sum() * 0.0
            boundary_loss = outputs["boundary_logits"].sum() * 0.0
            art_losses = {}
            for field in ("tafkheem", "ghunna", "qalqalah", "speech_state"):
                key = f"{field}_logits"
                if key in outputs:
                    art_losses[field] = outputs[key].sum() * 0.0

        total = (
            self.w.ctc * ctc_loss
            + self.w.conf * conf_loss
            + scale
            * (
                self.w.timing * timing_loss
                + self.w.gem * gem_loss
                + self.w.boundary * boundary_loss
                + self.w.tafkheem * art_losses.get("tafkheem", 0.0)
                + self.w.ghunna * art_losses.get("ghunna", 0.0)
                + self.w.qalqalah * art_losses.get("qalqalah", 0.0)
                + self.w.speech_state * art_losses.get("speech_state", 0.0)
            )
        )

        out: dict[str, torch.Tensor] = {
            "loss": total,
            "ctc": ctc_loss.detach(),
            "conf": conf_loss.detach(),
            "timing": timing_loss.detach(),
            "gem": gem_loss.detach(),
            "boundary": boundary_loss.detach(),
            "aux_scale": torch.tensor(scale, device=log_probs.device),
            "frames_40ms": frames_40.detach(),
        }
        for field, val in art_losses.items():
            out[field] = val.detach()
        return out


# ---------------------------------------------------------------------------
# Compact fp16 Distillation Target Packing / Unpacking & PCA Projector
# ---------------------------------------------------------------------------

class StreamingCovariancePCA:
    """Memory-efficient incremental PCA for projecting 1024-dim teacher hidden states to compact fp16."""

    def __init__(self, input_dim: int):
        self.input_dim = int(input_dim)
        self.count = 0
        self.sum_x = np.zeros(self.input_dim, dtype=np.float64)
        self.sum_xx = np.zeros((self.input_dim, self.input_dim), dtype=np.float64)

    def update(self, x: np.ndarray | torch.Tensor) -> None:
        if isinstance(x, torch.Tensor):
            arr = x.detach().float().cpu().numpy()
        else:
            arr = np.asarray(x, dtype=np.float32)
        arr = arr.reshape(-1, self.input_dim).astype(np.float64, copy=False)
        if arr.shape[0] == 0:
            return
        self.count += arr.shape[0]
        self.sum_x += arr.sum(axis=0)
        self.sum_xx += arr.T @ arr

    def fit(self, out_dim: int) -> dict[str, np.ndarray | float]:
        if self.count < 2:
            raise ValueError(f"Need at least 2 frames to fit PCA, got {self.count}")
        if out_dim <= 0 or out_dim > self.input_dim:
            raise ValueError(f"Invalid out_dim={out_dim} for input_dim={self.input_dim}")
        mean = self.sum_x / self.count
        cov = self.sum_xx / self.count - np.outer(mean, mean)
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]
        components = eigvecs[:, :out_dim].astype(np.float32)  # [D_in, D_out]
        total_var = float(eigvals.sum())
        explained_ratio = float(eigvals[:out_dim].sum() / max(total_var, 1e-12))
        return {
            "mean": mean.astype(np.float32),
            "components": components,
            "explained_variance_ratio": explained_ratio,
        }


class HiddenStateProjector:
    """Apply a fitted PCA basis (or identity when `components is None`) to [T_40, D] hidden states."""

    def __init__(self, mean: np.ndarray | None = None, components: np.ndarray | None = None):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.components = None if components is None else np.asarray(components, dtype=np.float32)

    @property
    def out_dim(self) -> int | None:
        return None if self.components is None else int(self.components.shape[1])

    def project_fp16(self, hidden_40ms: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(hidden_40ms, torch.Tensor):
            arr = hidden_40ms.detach().float().cpu().numpy()
        else:
            arr = np.asarray(hidden_40ms, dtype=np.float32)
        if self.components is not None:
            if self.mean is not None:
                arr = arr - self.mean
            arr = arr @ self.components
        return np.clip(arr, -65500.0, 65500.0).astype(np.float16)

    def reconstruct(self, projected: np.ndarray) -> np.ndarray:
        arr = np.asarray(projected, dtype=np.float32)
        if self.components is None:
            return arr
        rec = arr @ self.components.T
        if self.mean is not None:
            rec = rec + self.mean
        return rec

    def save_npz(self, path: str | Path, layer_idx: int, explained_ratio: float = 1.0) -> None:
        np.savez(
            path,
            layer_idx=np.array(layer_idx, dtype=np.int32),
            mean=self.mean if self.mean is not None else np.array([], dtype=np.float32),
            components=self.components if self.components is not None else np.array([], dtype=np.float32),
            explained_variance_ratio=np.array(explained_ratio, dtype=np.float32),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "HiddenStateProjector":
        d = np.load(path)
        mean = d["mean"] if d["mean"].size > 0 else None
        comp = d["components"] if d["components"].size > 0 else None
        return cls(mean=mean, components=comp)


def pack_teacher_targets(
    *,
    log_probs_40ms: np.ndarray | torch.Tensor,
    hidden_40ms: dict[int, np.ndarray | torch.Tensor],
    timing_log_probs_20ms: np.ndarray | torch.Tensor,
    gem_logits_20ms: np.ndarray | torch.Tensor,
    boundary_logits_20ms: np.ndarray | torch.Tensor,
    conf_logits_20ms: np.ndarray | torch.Tensor,
    tafkheem_logits_20ms: np.ndarray | torch.Tensor | None = None,
    ghunna_logits_20ms: np.ndarray | torch.Tensor | None = None,
    qalqalah_logits_20ms: np.ndarray | torch.Tensor | None = None,
    speech_state_logits_20ms: np.ndarray | torch.Tensor | None = None,
    timing_aligned_ids_20ms: np.ndarray | None = None,
    projectors: dict[int, HiddenStateProjector] | None = None,
    timing_topk: int = 4,
    full_timing_fp16: bool = False,
) -> dict[str, Any]:
    """Pack a single unpadded utterance's teacher outputs into compact binary fields for Parquet.

    Primary `log_probs_40ms` is ALWAYS stored as full-distribution fp16 `[T_40, 38]` (76 B/frame,
    ZERO top-k truncation!).
    """
    def _to_np(x: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().float().cpu().numpy()
        return np.asarray(x, dtype=np.float32)

    lp40 = _to_np(log_probs_40ms)
    if lp40.ndim != 2 or lp40.shape[1] != VOCAB_SIZE:
        raise ValueError(f"Expected log_probs_40ms shape [T_40, {VOCAB_SIZE}], got {lp40.shape}")
    T40 = int(lp40.shape[0])

    tlp20 = _to_np(timing_log_probs_20ms)
    T20 = int(tlp20.shape[0])

    # Clamp fp16 log-probs to [-60.0, 0.0] so exp(lp) stays clean without -inf NaNs
    lp40_fp16 = np.clip(lp40, -60.0, 0.0).astype(np.float16)

    rec: dict[str, Any] = {
        "n_frames_40ms": T40,
        "n_frames_20ms": T20,
        "vocab_size": VOCAB_SIZE,
        "log_probs_fp16": lp40_fp16.tobytes(),
    }

    # Intermediate hidden states @ 40 ms
    hidden_dims: dict[int, int] = {}
    for layer_idx, h in sorted(hidden_40ms.items()):
        proj = projectors.get(layer_idx) if projectors else None
        h_fp16 = proj.project_fp16(h) if proj is not None else np.clip(_to_np(h), -65500.0, 65500.0).astype(np.float16)
        if h_fp16.shape[0] != T40:
            raise ValueError(f"Hidden layer {layer_idx} T={h_fp16.shape[0]} != T40={T40}")
        hidden_dims[int(layer_idx)] = int(h_fp16.shape[1])
        rec[f"hidden_l{int(layer_idx)}_fp16"] = h_fp16.tobytes()
    rec["hidden_dims"] = json.dumps(hidden_dims, sort_keys=True)

    # 20 ms timing targets
    timing_probs = np.exp(np.clip(tlp20, -60.0, 0.0))
    if timing_aligned_ids_20ms is not None:
        rec["timing_ids_u8"] = np.asarray(timing_aligned_ids_20ms, dtype=np.uint8).tobytes()
    else:
        rec["timing_ids_u8"] = timing_probs.argmax(axis=-1).astype(np.uint8).tobytes()

    if full_timing_fp16:
        rec["timing_log_probs_fp16"] = np.clip(tlp20, -60.0, 0.0).astype(np.float16).tobytes()
    else:
        k = min(max(1, int(timing_topk)), VOCAB_SIZE)
        # Deterministic descending top-k per frame
        top_idx = np.argpartition(-timing_probs, kth=k - 1, axis=-1)[:, :k]
        top_p = np.take_along_axis(timing_probs, top_idx, axis=-1)
        order = np.argsort(-top_p, axis=-1)
        top_idx = np.take_along_axis(top_idx, order, axis=-1).astype(np.uint8)
        top_p = np.take_along_axis(top_p, order, axis=-1).astype(np.float16)
        rec["timing_topk"] = k
        rec["timing_topk_ids_u8"] = top_idx.tobytes()
        rec["timing_topk_p_fp16"] = top_p.tobytes()

    # 20 ms scalar / low-cardinality aux soft targets
    gem_logits = _to_np(gem_logits_20ms)
    gem_exp = np.exp(gem_logits - gem_logits.max(axis=-1, keepdims=True))
    gem_p1 = (gem_exp[:, 1] / gem_exp.sum(axis=-1)).astype(np.float16)
    rec["gem_p1_fp16"] = gem_p1.tobytes()

    bnd_logits = _to_np(boundary_logits_20ms).reshape(T20)
    bnd_p = (1.0 / (1.0 + np.exp(-np.clip(bnd_logits, -30.0, 30.0)))).astype(np.float16)
    rec["boundary_p_fp16"] = bnd_p.tobytes()

    cnf_logits = _to_np(conf_logits_20ms).reshape(T20)
    cnf_p = (1.0 / (1.0 + np.exp(-np.clip(cnf_logits, -30.0, 30.0)))).astype(np.float16)
    rec["conf_p_fp16"] = cnf_p.tobytes()

    for name, logits_opt in (
        ("tafkheem", tafkheem_logits_20ms),
        ("ghunna", ghunna_logits_20ms),
        ("qalqalah", qalqalah_logits_20ms),
        ("speech_state", speech_state_logits_20ms),
    ):
        if logits_opt is not None:
            lg = _to_np(logits_opt)
            ex = np.exp(lg - lg.max(axis=-1, keepdims=True))
            pr = ex / ex.sum(axis=-1, keepdims=True)
            rec[f"{name}_p_u8"] = np.clip(np.round(pr * 255.0), 0, 255).astype(np.uint8).tobytes()

    return rec


def unpack_teacher_targets(rec: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct numpy arrays from a packed teacher target Parquet record."""
    T40 = int(rec["n_frames_40ms"])
    T20 = int(rec["n_frames_20ms"])
    V = int(rec.get("vocab_size", VOCAB_SIZE))

    out: dict[str, Any] = {
        "n_frames_40ms": T40,
        "n_frames_20ms": T20,
        "log_probs_40ms": np.frombuffer(rec["log_probs_fp16"], dtype=np.float16).reshape(T40, V).copy(),
        "timing_ids_20ms": np.frombuffer(rec["timing_ids_u8"], dtype=np.uint8).reshape(T20).copy(),
        "gem_p1_20ms": np.frombuffer(rec["gem_p1_fp16"], dtype=np.float16).reshape(T20).copy(),
        "boundary_p_20ms": np.frombuffer(rec["boundary_p_fp16"], dtype=np.float16).reshape(T20).copy(),
        "conf_p_20ms": np.frombuffer(rec["conf_p_fp16"], dtype=np.float16).reshape(T20).copy(),
    }

    if "timing_log_probs_fp16" in rec and rec["timing_log_probs_fp16"] is not None:
        out["timing_log_probs_20ms"] = (
            np.frombuffer(rec["timing_log_probs_fp16"], dtype=np.float16).reshape(T20, V).copy()
        )
    elif "timing_topk_ids_u8" in rec:
        k = int(rec.get("timing_topk", 4))
        out["timing_topk_ids_20ms"] = np.frombuffer(rec["timing_topk_ids_u8"], dtype=np.uint8).reshape(T20, k).copy()
        out["timing_topk_p_20ms"] = np.frombuffer(rec["timing_topk_p_fp16"], dtype=np.float16).reshape(T20, k).copy()

    hidden_dims = json.loads(rec.get("hidden_dims", "{}"))
    hidden_40ms: dict[int, np.ndarray] = {}
    for layer_str, dim in hidden_dims.items():
        layer_idx = int(layer_str)
        key = f"hidden_l{layer_idx}_fp16"
        if key in rec and rec[key] is not None:
            hidden_40ms[layer_idx] = (
                np.frombuffer(rec[key], dtype=np.float16).reshape(T40, int(dim)).copy()
            )
    out["hidden_40ms"] = hidden_40ms

    for name in ("tafkheem", "ghunna", "qalqalah", "speech_state"):
        key = f"{name}_p_u8"
        if key in rec and rec[key] is not None:
            out[f"{name}_p_20ms"] = (
                np.frombuffer(rec[key], dtype=np.uint8).reshape(T20, 3).astype(np.float32) / 255.0
            )

    return out


# ---------------------------------------------------------------------------
# Exact Storage Footprint Calculator (5,000h Budget Math)
# ---------------------------------------------------------------------------

def estimate_storage_budget(
    hours: float = 5000.0,
    *,
    vocab_size: int = VOCAB_SIZE,
    num_hidden_layers_exported: int = 1,
    hidden_dim: int = 256,
    timing_topk: int = 4,
    full_timing_fp16: bool = False,
    include_articulatory: bool = True,
    include_speech_state: bool = False,
    avg_clip_seconds: float = 6.0,
    metadata_bytes_per_clip: int = 300,
) -> dict[str, Any]:
    """Compute exact uncompressed byte and GB/GiB storage footprint for teacher extraction."""
    seconds = float(hours) * 3600.0
    frames_40ms = int(round(seconds * 25.0))
    frames_20ms = int(round(seconds * 50.0))
    n_clips = int(round(seconds / max(0.5, avg_clip_seconds)))

    # 40 ms full-distribution fp16 log_probs (ZERO truncation)
    b_per_frame_log_probs = vocab_size * 2
    bytes_log_probs = frames_40ms * b_per_frame_log_probs

    # 40 ms compact fp16 intermediate hidden states
    b_per_frame_hidden = num_hidden_layers_exported * hidden_dim * 2
    bytes_hidden = frames_40ms * b_per_frame_hidden

    # 20 ms aux soft targets
    b_timing = (vocab_size * 2 if full_timing_fp16 else timing_topk * (1 + 2)) + 1  # +1 uint8 aligned id
    b_scalar_aux = 2 + 2 + 2  # gem_p1 (fp16) + boundary_p (fp16) + conf_p (fp16)
    b_art = (3 + 3 + 3) if include_articulatory else 0  # uint8 3-class probs
    b_art += 3 if include_speech_state else 0
    b_per_frame_aux20 = b_timing + b_scalar_aux + b_art
    bytes_aux20 = frames_20ms * b_per_frame_aux20

    bytes_meta = n_clips * metadata_bytes_per_clip
    total_bytes = bytes_log_probs + bytes_hidden + bytes_aux20 + bytes_meta

    gb = 1e9
    gib = 1024.0**3
    return {
        "hours": float(hours),
        "frames_40ms": frames_40ms,
        "frames_20ms": frames_20ms,
        "bytes_per_frame_40ms_log_probs": b_per_frame_log_probs,
        "bytes_per_frame_40ms_hidden": b_per_frame_hidden,
        "bytes_per_frame_20ms_aux": b_per_frame_aux20,
        "bytes_per_second_total": b_per_frame_log_probs * 25 + b_per_frame_hidden * 25 + b_per_frame_aux20 * 50,
        "log_probs_gb": round(bytes_log_probs / gb, 2),
        "hidden_gb": round(bytes_hidden / gb, 2),
        "aux_20ms_gb": round(bytes_aux20 / gb, 2),
        "metadata_gb": round(bytes_meta / gb, 2),
        "total_gb": round(total_bytes / gb, 2),
        "total_gib": round(total_bytes / gib, 2),
    }


def average_state_dicts(state_dicts: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Average floating-point model weights across checkpoints (e.g. last 3 checkpoints)."""
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    keys = list(state_dicts[0].keys())
    n = len(state_dicts)
    avg: dict[str, torch.Tensor] = {}
    for k in keys:
        t0 = state_dicts[0][k]
        if t0.is_floating_point():
            acc = t0.detach().to(dtype=torch.float64).clone()
            for sd in state_dicts[1:]:
                acc += sd[k].detach().to(dtype=torch.float64)
            avg[k] = (acc / n).to(dtype=t0.dtype)
        else:
            avg[k] = t0.detach().clone()
    return avg
