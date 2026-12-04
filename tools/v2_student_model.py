"""Clean-room Factorized Multi-Head Streaming Zipformer2 Student (`Tilawa-v2`).

Built strictly from Apache-2.0 k2-fsa `icefall` Zipformer2 (`k2-fsa/icefall`
commit `3f848bb6d0acc970c9b294a30ca0a04a7c9c78d1`) and MIT code in this repo.
Zero Quran-Lab / NPL code or assets.

Architecture (`PLAN-v2.md` Section 3):
  - Profiles:
      * `full` (`Zipformer2-M`, ~65M params, target <= 65 MB int8)
      * `lite` (`Zipformer2-S`, ~25M params, target <= 25 MB int8)
      * `bridge` (`Zipformer2-L`, ~150M params, v3 streaming Causal Bridge Teacher; never shipped)
      * `tiny` (fast deterministic CPU test profile)
  - 50 Hz (20 ms) pre-downsample streaming tap:
      In `icefall` Zipformer2, `Conv2dSubsampling` subsamples 100 Hz (10 ms) fbank
      to 50 Hz (20 ms) (`T_20 = (T_10 - 7) // 2`, streaming `T_20 = chunk`).
      All 6 Zipformer2 encoder stacks (`downsampling_factor = (1,2,4,8,4,2)`)
      internally downsample and upsample back to 50 Hz with residual bypasses,
      producing `h_50hz = encoder._get_full_dim_output(outputs)` at native 50 Hz
      (20 ms) right before `encoder.downsample_output` (50 Hz -> 25 Hz / 40 ms).
      Attaching the lightweight 20 ms auxiliary heads directly to `h_50hz` requires
      ZERO extra streaming cache tensors and ZERO extra encoder FLOPs while
      retaining full 6-stack acoustic context at 20 ms temporal resolution!
  - Heads:
      1. Primary Identity CTC (`log_probs`, 40 ms / 25 Hz, V=38 `ref-v3` or V=43 `legacy_43`)
      2. Early-Layer Anti-Canonicalization (`inter1_log_probs`, 40 ms / 25 Hz, V=38)
         attached to Zipformer2 stack 1 (or 2) via zero-cache `SimpleDownsample(2)`
      3. Lightweight 20 ms (50 Hz) Auxiliary Heads on `h_50hz`:
         - `timing_log_probs`: [B, T_20, V]
         - `gem`:              [B, T_20, 2]
         - `boundary`:         [B, T_20]
         - `conf`:             [B, T_20]
         - `speech_state`:     [B, T_20, 3] silence / speech / non_speech (optional, on by default)
         - Optional articulatory: `tafkheem` [B, T_20, 3], `ghunna` [B, T_20, 3], `qalqalah` [B, T_20, 3],
           optionally through a zero-initialised residual `ArticulatoryAdapter`
      4. Training-Only Intermediate Representation Projectors (`hidden_projectors`,
         `causal_hidden_projectors`): map student intermediate 40 ms hidden states to
         600M Super-Teacher fp16 hidden states (`256` or dual-layer `128+128`) and/or
         causal `Tilawa-v2-full` hidden states. Completely discarded at ONNX export.
  - Dynamic Multi-Chunk Streaming Training:
      Per-batch sampling of `chunk_size in {8, 16, 24, 32, -1}` and
      `left_context_frames in {64, 128, 256}` with automatic CNN left-context floor
      guard (`chunk_size * left_context_chunks >= max((k // 2) * d)`), supporting
      single-checkpoint streaming export at configurable `c16` (320 ms) or `c24` (480 ms).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from student import TOKENS as LEGACY_43_TOKENS
from student import VOCAB as LEGACY_43_VOCAB
from v2_teacher_model import (
    AUX_FIELDS,
    BLANK_ID,
    NUM_GEM,
    NUM_GHUNNA,
    NUM_QALQALAH,
    NUM_SPEECH_STATE,
    NUM_TAFKHEEM,
    REF_V3_COMPACT_CHARS,
    REF_V3_SYMBOLS,
    VOCAB_SIZE as REF_V3_VOCAB_SIZE,
    WORD_BOUNDARY_ID,
    average_state_dicts,
    build_online_20ms_targets,
    corpus_per,
    ctc_greedy_decode,
    downsample_hidden_2x_masked,
    downsample_lengths_2x,
    edit_distance,
    focal_bce_with_logits,
    make_length_mask,
    masked_ce_loss,
    speech_state_from_timing_ids,
    verify_ref_v3_json,
)

# ---------------------------------------------------------------------------
# Apache-2.0 k2-fsa icefall Zipformer2 Loader (Upstream /icefall or Fallback)
# ---------------------------------------------------------------------------

ICEFALL_COMMIT = "3f848bb6d0acc970c9b294a30ca0a04a7c9c78d1"
STREAMING_PAD = 7 + 2 * 3  # Conv2dSubsampling conv (7) + ConvNeXt right pad (2 * 3) = 13
FBANK_LOG_EPS = -23.0259
SAMPLE_RATE = 16_000


def _load_icefall_modules():
    """Import Apache-2.0 k2-fsa icefall Zipformer2 modules.

    Uses upstream `/icefall` on `PYTHONPATH` when available (Modal CUDA GPU
    containers with `k2`), and falls back cleanly to `tools/_icefall_zipformer`
    (identical commit `3f848bb6...` with pure-PyTorch Swoosh fallback) for local
    CPU/macOS tests and CI.
    """
    try:
        from icefall.utils import get_onnx_export_kwargs, make_pad_mask  # type: ignore
        from scaling import ScheduledFloat, convert_num_channels  # type: ignore
        from subsampling import Conv2dSubsampling  # type: ignore
        from zipformer import SimpleDownsample, Zipformer2  # type: ignore

        return {
            "source": "icefall",
            "Zipformer2": Zipformer2,
            "SimpleDownsample": SimpleDownsample,
            "Conv2dSubsampling": Conv2dSubsampling,
            "ScheduledFloat": ScheduledFloat,
            "convert_num_channels": convert_num_channels,
            "make_pad_mask": make_pad_mask,
            "get_onnx_export_kwargs": get_onnx_export_kwargs,
        }
    except ImportError:
        from _icefall_zipformer import get_onnx_export_kwargs, make_pad_mask
        from _icefall_zipformer.scaling import ScheduledFloat, convert_num_channels
        from _icefall_zipformer.subsampling import Conv2dSubsampling
        from _icefall_zipformer.zipformer import SimpleDownsample, Zipformer2

        return {
            "source": "vendored_icefall_fallback",
            "Zipformer2": Zipformer2,
            "SimpleDownsample": SimpleDownsample,
            "Conv2dSubsampling": Conv2dSubsampling,
            "ScheduledFloat": ScheduledFloat,
            "convert_num_channels": convert_num_channels,
            "make_pad_mask": make_pad_mask,
            "get_onnx_export_kwargs": get_onnx_export_kwargs,
        }


# ---------------------------------------------------------------------------
# Vocabularies & Zipformer2 Architecture Profiles
# ---------------------------------------------------------------------------

REF_V3_TOKENS_STR = "".join(REF_V3_COMPACT_CHARS[1:])
assert len(REF_V3_TOKENS_STR) == REF_V3_VOCAB_SIZE - 1

VOCAB_SPECS: dict[str, dict[str, Any]] = {
    "ref_v3": {
        "name": "ref_v3",
        "inventory": "tilawa-atomic-v3",
        "size": REF_V3_VOCAB_SIZE,  # 38
        "blank_id": BLANK_ID,
        "word_boundary_id": WORD_BOUNDARY_ID,
        "tokens": REF_V3_TOKENS_STR,
        "symbols": list(REF_V3_SYMBOLS),
    },
    "legacy_43": {
        "name": "legacy_43",
        "inventory": "muaalem-v3_2-phonemes",
        "size": LEGACY_43_VOCAB,  # 43
        "blank_id": 0,
        "word_boundary_id": None,
        "tokens": LEGACY_43_TOKENS,
        "symbols": ["blank", *list(LEGACY_43_TOKENS)],
    },
}

COMMON_ZIPFORMER: dict[str, Any] = {
    "output_downsampling_factor": 2,
    "downsampling_factor": (1, 2, 4, 8, 4, 2),
    "num_heads": (4, 4, 4, 8, 4, 4),
    "cnn_module_kernel": (31, 31, 15, 15, 15, 31),
    "query_head_dim": 32,
    "value_head_dim": 12,
    "pos_head_dim": 4,
    "pos_dim": 48,
}

# Exact k2-fsa icefall Zipformer2-M (`full`, ~65.5M) and Zipformer2-S (`lite`, ~24.6M),
# matching `modal/student_train.py` so `librispeech-m` and `arabic_pretrain` encoder weights
# load directly with zero key translation.
PROFILES: dict[str, dict[str, Any]] = {
    "full": {
        **COMMON_ZIPFORMER,
        "arch_name": "Zipformer2-M",
        "target_int8_mb": 65.0,
        "num_encoder_layers": (2, 2, 3, 4, 3, 2),
        "feedforward_dim": (512, 768, 1024, 1536, 1024, 768),
        "encoder_dim": (192, 256, 384, 512, 384, 256),
        "encoder_unmasked_dim": (192, 192, 256, 256, 256, 192),
    },
    "lite": {
        **COMMON_ZIPFORMER,
        "arch_name": "Zipformer2-S",
        "target_int8_mb": 25.0,
        "num_encoder_layers": (2, 2, 2, 2, 2, 2),
        "feedforward_dim": (512, 768, 768, 768, 768, 768),
        "encoder_dim": (192, 256, 256, 256, 256, 256),
        "encoder_unmasked_dim": (192, 192, 192, 192, 192, 192),
    },
    # icefall Zipformer2-L (~148M): the v3 streaming Causal Bridge Teacher (`PLAN-v3.md` §4.B).
    "bridge": {
        **COMMON_ZIPFORMER,
        "arch_name": "Zipformer2-L",
        "target_int8_mb": 150.0,
        "num_encoder_layers": (2, 2, 4, 5, 4, 2),
        "feedforward_dim": (512, 768, 1536, 2048, 1536, 768),
        "encoder_dim": (192, 256, 512, 768, 512, 256),
        "encoder_unmasked_dim": (192, 192, 256, 320, 256, 192),
    },
    "tiny": {
        "arch_name": "Zipformer2-Tiny",
        "target_int8_mb": 5.0,
        "output_downsampling_factor": 2,
        "downsampling_factor": (1, 2, 4, 8, 4, 2),
        "num_encoder_layers": (1, 1, 1, 1, 1, 1),
        "feedforward_dim": (32, 32, 32, 32, 32, 32),
        "encoder_dim": (16, 24, 32, 32, 24, 24),
        "encoder_unmasked_dim": (16, 16, 16, 16, 16, 16),
        "num_heads": (2, 2, 2, 2, 2, 2),
        "cnn_module_kernel": (3, 3, 3, 3, 3, 3),
        "query_head_dim": 8,
        "value_head_dim": 4,
        "pos_head_dim": 2,
        "pos_dim": 8,
        "subsampling_channels": (4, 8, 16),
    },
}

DEFAULT_DYNAMIC_CHUNKS: tuple[int, ...] = (8, 16, 24, 32, -1)
DEFAULT_DYNAMIC_LEFT: tuple[int, ...] = (64, 128, 256)


def parse_int_tuple(spec: str | list[int] | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(spec, str):
        return tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    return tuple(int(x) for x in spec)


def parse_hidden_spec(
    layers: str | list[int] | tuple[int, ...] | dict[int, int] | None,
    dims: str | list[int] | tuple[int, ...] | int | None = None,
) -> dict[int, int]:
    """Build `{teacher_layer_idx: hidden_dim}` from CLI flags or dict."""
    if not layers:
        return {}
    if isinstance(layers, dict):
        return {int(k): int(v) for k, v in layers.items() if int(v) > 0}
    layer_list = list(parse_int_tuple(layers))
    if not layer_list:
        return {}
    if dims is None:
        dim_list = [256] * len(layer_list)
    elif isinstance(dims, int):
        dim_list = [dims] * len(layer_list)
    else:
        dim_list = list(parse_int_tuple(dims))
        if len(dim_list) == 1:
            dim_list = dim_list * len(layer_list)
    if len(dim_list) != len(layer_list):
        raise ValueError(f"Mismatched hidden layers {layer_list} and dims {dim_list}")
    return {l: d for l, d in zip(layer_list, dim_list) if d > 0}


@dataclass
class StudentConfig:
    profile: str = "full"
    vocab: str = "ref_v3"
    num_mels: int = 80
    chunk_sizes: tuple[int, ...] = DEFAULT_DYNAMIC_CHUNKS
    left_context_frames: tuple[int, ...] = DEFAULT_DYNAMIC_LEFT
    use_inter1: bool = True
    inter1_stack_idx: int = 1
    use_aux_20ms: bool = True
    enable_articulatory_heads: bool = True
    enable_speech_state: bool = True
    # Route tafkheem / ghunna / qalqalah through a small residual adapter (v3); optionally stop their
    # gradients at the adapter input so tajweed losses never pull on the shared encoder.
    articulatory_adapter: bool = False
    detach_articulatory_backbone: bool = False
    head_dropout: float = 0.1
    warmup_batches: float = 4000.0
    # Training-only Super-Teacher intermediate hidden projectors: e.g. {12: 256} or {12: 128, 24: 128}
    teacher_hidden_spec: dict[int, int] = field(default_factory=dict)
    # Training-only Causal-Teacher (Tilawa-v2-full) hidden projectors for lite: e.g. {3: 512, -1: 512}
    causal_hidden_spec: dict[int, int] = field(default_factory=dict)

    @property
    def vocab_size(self) -> int:
        return int(VOCAB_SPECS[self.vocab]["size"])

    @property
    def profile_spec(self) -> dict[str, Any]:
        if self.profile not in PROFILES:
            raise ValueError(f"Unknown profile '{self.profile}'. Expected one of {sorted(PROFILES)}")
        return PROFILES[self.profile]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["chunk_sizes"] = list(self.chunk_sizes)
        d["left_context_frames"] = list(self.left_context_frames)
        d["teacher_hidden_spec"] = {str(k): int(v) for k, v in self.teacher_hidden_spec.items()}
        d["causal_hidden_spec"] = {str(k): int(v) for k, v in self.causal_hidden_spec.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StudentConfig":
        # Configs saved before `speech_state` existed describe checkpoints without that head.
        data = {"enable_speech_state": False, **d}
        if "chunk_sizes" in data:
            data["chunk_sizes"] = parse_int_tuple(data["chunk_sizes"])
        if "left_context_frames" in data:
            data["left_context_frames"] = parse_int_tuple(data["left_context_frames"])
        if "teacher_hidden_spec" in data:
            data["teacher_hidden_spec"] = {int(k): int(v) for k, v in (data["teacher_hidden_spec"] or {}).items()}
        if "causal_hidden_spec" in data:
            data["causal_hidden_spec"] = {int(k): int(v) for k, v in (data["causal_hidden_spec"] or {}).items()}
        return cls(**data)


def resolve_student_tap_for_teacher_layer(
    teacher_layer: int,
    all_layers: tuple[int, ...] | list[int] | None = None,
) -> int:
    """Map a Super-Teacher layer index (24-layer w2v-bert OR 48-layer XLS-R) to a Zipformer2 tap index.

    Returns:
      - `3` (middle-deepest Zipformer2 stack, ds=8 bottleneck, D=512 full / 256 lite)
        for the lower/mid teacher layer (e.g. L12 of 24-layer w2v-bert or L24 of 48-layer XLS-R).
      - `-1` (final 40 ms encoder output `h_40`, D=512 full / 256 lite)
        for the upper/top teacher layer (e.g. L24 of w2v-bert or L48 of XLS-R).
    """
    layer = int(teacher_layer)
    if all_layers and len(all_layers) >= 2:
        hi = max(int(x) for x in all_layers)
        return 3 if layer < hi else -1
    return 3 if layer <= 16 else -1


def compute_safe_left_context_chunks(
    chunk_size: int,
    left_context_frames: int,
    *,
    cnn_module_kernel: tuple[int, ...],
    downsampling_factor: tuple[int, ...],
) -> int:
    """Compute `left_context_chunks` satisfying icefall's CNN receptive-field invariant.

    Icefall asserts `chunk_size * left_context_chunks >= (kernel[i] // 2) * ds[i]` for every stack.
    For Zipformer2-M/S (`kernel=(31,31,15,15,15,31)`, `ds=(1,2,4,8,4,2)`), the minimum left context
    is `7 * 8 = 56` frames. When `(chunk_size=24, left_context_frames=64)` is sampled, naive floor
    division `64 // 24 = 2` yields `48 < 56`; rounding up to `3` chunks (`72 >= 56`) prevents crashes.
    """
    if chunk_size <= 0:
        return -1
    if left_context_frames <= 0:
        return -1
    min_left = max((k // 2) * d for k, d in zip(cnn_module_kernel, downsampling_factor))
    chunks = max(1, left_context_frames // chunk_size)
    if chunks * chunk_size < min_left:
        chunks = math.ceil(min_left / chunk_size)
    return int(chunks)


def fbank_len_to_20ms_len(feat_lens: torch.Tensor) -> torch.Tensor:
    """Non-streaming `Conv2dSubsampling` length formula: `T_20 = (T_10 - 7) // 2`."""
    return torch.div(feat_lens - 7, 2, rounding_mode="floor").clamp_min(1)


def fbank_len_to_40ms_len(feat_lens: torch.Tensor) -> torch.Tensor:
    """Non-streaming `Zipformer2` output length formula: `T_40 = ((T_10 - 7) // 2 + 1) // 2`."""
    return downsample_lengths_2x(fbank_len_to_20ms_len(feat_lens))


# ---------------------------------------------------------------------------
# Clean-Room Multi-Head Streaming Zipformer2 Student
# ---------------------------------------------------------------------------

class ArticulatoryAdapter(nn.Module):
    """1-layer residual bottleneck (`LayerNorm -> Linear -> SiLU -> Linear` + residual) for tajweed heads.

    The up-projection starts at zero, so a new adapter is the identity and v2 head weights keep
    their behaviour when loaded into a v3 model.
    """

    def __init__(self, dim: int, *, detach_input: bool = False):
        super().__init__()
        self.detach_input = detach_input
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, max(8, dim // 4))
        self.up = nn.Linear(max(8, dim // 4), dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.detach_input:
            x = x.detach()
        return x + self.up(F.silu(self.down(self.norm(x))))


def aux_heads_20ms(m: nn.Module, h_50: torch.Tensor, *, articulatory: bool) -> dict[str, torch.Tensor]:
    """All 20 ms heads on the 50 Hz tap `h_50` `[B, T_20, D]`, in export order.

    `m` is the student or its ONNX export wrapper (same attribute names), so training, PyTorch
    streaming and the exported graph share one head definition.
    """
    h_aux = m.aux_drop(m.aux_norm(h_50))
    out = {
        "timing_log_probs": F.log_softmax(m.timing_head(h_aux).float(), dim=-1),
        "gem": m.gem_head(h_aux).float(),
        "boundary": m.boundary_head(h_aux).squeeze(-1).float(),
        "conf": m.conf_head(h_aux).squeeze(-1).float(),
    }
    if m.speech_state_head is not None:
        out["speech_state"] = m.speech_state_head(h_aux).float()
    if articulatory and m.tafkheem_head is not None:
        h_art = m.articulatory_adapter(h_aux) if m.articulatory_adapter is not None else h_aux
        out["tafkheem"] = m.tafkheem_head(h_art).float()
        out["ghunna"] = m.ghunna_head(h_art).float()
        out["qalqalah"] = m.qalqalah_head(h_art).float()
    return out


class TilawaV2Student(nn.Module):
    """Factorized Multi-Head Streaming Zipformer2 Student (`Tilawa-v2-full` & `Tilawa-v2-lite`)."""

    def __init__(self, config: StudentConfig | None = None):
        super().__init__()
        self.config = config or StudentConfig()
        ic = _load_icefall_modules()
        self._icefall_source = ic["source"]
        self._convert_num_channels = ic["convert_num_channels"]
        self._make_pad_mask = ic["make_pad_mask"]

        Zipformer2 = ic["Zipformer2"]
        SimpleDownsample = ic["SimpleDownsample"]
        Conv2dSubsampling = ic["Conv2dSubsampling"]
        ScheduledFloat = ic["ScheduledFloat"]

        spec = self.config.profile_spec
        dims: tuple[int, ...] = tuple(spec["encoder_dim"])
        self.encoder_dims = dims
        self.full_dim = max(dims)
        self.downsampling_factor: tuple[int, ...] = tuple(spec["downsampling_factor"])
        self.cnn_module_kernel: tuple[int, ...] = tuple(spec["cnn_module_kernel"])
        self.vocab_size = self.config.vocab_size

        sub_ch = spec.get("subsampling_channels", (8, 32, 128))
        self.encoder_embed = Conv2dSubsampling(
            in_channels=self.config.num_mels,
            out_channels=dims[0],
            layer1_channels=sub_ch[0],
            layer2_channels=sub_ch[1],
            layer3_channels=sub_ch[2],
            dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        )
        self.encoder = Zipformer2(
            output_downsampling_factor=spec["output_downsampling_factor"],
            downsampling_factor=self.downsampling_factor,
            num_encoder_layers=tuple(spec["num_encoder_layers"]),
            encoder_dim=dims,
            encoder_unmasked_dim=tuple(spec["encoder_unmasked_dim"]),
            query_head_dim=spec["query_head_dim"],
            pos_head_dim=spec["pos_head_dim"],
            value_head_dim=spec["value_head_dim"],
            pos_dim=spec["pos_dim"],
            num_heads=tuple(spec["num_heads"]),
            feedforward_dim=tuple(spec["feedforward_dim"]),
            cnn_module_kernel=self.cnn_module_kernel,
            dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
            warmup_batches=float(self.config.warmup_batches),
            causal=True,
            chunk_size=self.config.chunk_sizes,
            left_context_frames=self.config.left_context_frames,
        )

        # 1. Primary 40 ms (25 Hz) Identity CTC Head (keeps `ctc_output` attr name for clean compat)
        self.ctc_output = nn.Sequential(
            nn.Dropout(p=self.config.head_dropout),
            nn.Linear(self.full_dim, self.vocab_size),
        )

        # 2. Early-Layer Anti-Canonicalization Head (`inter1_log_probs`, 40 ms / 25 Hz)
        if self.config.use_inter1:
            idx = int(self.config.inter1_stack_idx)
            if not (0 <= idx < len(dims)):
                raise ValueError(f"inter1_stack_idx={idx} out of range [0, {len(dims) - 1}]")
            inter_dim = dims[idx]
            self.inter1_downsample = SimpleDownsample(
                inter_dim,
                downsample=2,
                dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
                causal=True,
            )
            self.inter1_norm = nn.LayerNorm(inter_dim)
            self.inter1_drop = nn.Dropout(p=self.config.head_dropout)
            self.inter1_head = nn.Linear(inter_dim, self.vocab_size)
        else:
            self.inter1_downsample = None
            self.inter1_norm = None
            self.inter1_drop = None
            self.inter1_head = None

        # 3. Lightweight 20 ms (50 Hz) Auxiliary Heads on Zipformer2's pre-downsample 50 Hz `h_50hz`
        if self.config.use_aux_20ms:
            self.aux_norm = nn.LayerNorm(self.full_dim)
            self.aux_drop = nn.Dropout(p=self.config.head_dropout)
            self.timing_head = nn.Linear(self.full_dim, self.vocab_size)
            self.gem_head = nn.Linear(self.full_dim, NUM_GEM)
            self.boundary_head = nn.Linear(self.full_dim, 1)
            self.conf_head = nn.Linear(self.full_dim, 1)
            nn.init.constant_(self.boundary_head.bias, -1.5)
            self.speech_state_head = (
                nn.Linear(self.full_dim, NUM_SPEECH_STATE) if self.config.enable_speech_state else None
            )

            if self.config.enable_articulatory_heads:
                self.tafkheem_head = nn.Linear(self.full_dim, NUM_TAFKHEEM)
                self.ghunna_head = nn.Linear(self.full_dim, NUM_GHUNNA)
                self.qalqalah_head = nn.Linear(self.full_dim, NUM_QALQALAH)
                self.articulatory_adapter = (
                    ArticulatoryAdapter(self.full_dim, detach_input=self.config.detach_articulatory_backbone)
                    if self.config.articulatory_adapter
                    else None
                )
            else:
                self.tafkheem_head = None
                self.ghunna_head = None
                self.qalqalah_head = None
                self.articulatory_adapter = None
        else:
            self.aux_norm = None
            self.aux_drop = None
            self.timing_head = None
            self.gem_head = None
            self.boundary_head = None
            self.conf_head = None
            self.speech_state_head = None
            self.tafkheem_head = None
            self.ghunna_head = None
            self.qalqalah_head = None
            self.articulatory_adapter = None

        # 4. Training-Only Intermediate Representation Projectors (DISCARDED at ONNX export!)
        self.hidden_projectors = nn.ModuleDict()
        all_teacher_layers = sorted(self.config.teacher_hidden_spec.keys())
        for layer_idx, out_dim in sorted(self.config.teacher_hidden_spec.items()):
            tap_idx = resolve_student_tap_for_teacher_layer(layer_idx, all_teacher_layers)
            in_dim = self.full_dim if tap_idx == -1 else dims[tap_idx]
            self.hidden_projectors[str(layer_idx)] = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, int(out_dim), bias=True),
            )

        self.causal_hidden_projectors = nn.ModuleDict()
        for tap_idx, out_dim in sorted(self.config.causal_hidden_spec.items()):
            in_dim = self.full_dim if int(tap_idx) == -1 else dims[int(tap_idx)]
            key = "final" if int(tap_idx) == -1 else f"stack_{int(tap_idx)}"
            self.causal_hidden_projectors[key] = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, int(out_dim), bias=True),
            )

        # Runtime chunk override for synchronized DDP multi-chunk sampling or streaming eval
        self._chunk_override: tuple[int, int] | None = None

    # ---- Mode & Dynamic Multi-Chunk Controls ----

    def streaming_eval(self, chunk: int = 16, left: int = 128) -> None:
        """Lock chunk and left-context for streaming-equivalent evaluation or export."""
        if chunk > 0:
            for d in self.downsampling_factor:
                if chunk % d != 0:
                    raise ValueError(f"chunk={chunk} must be divisible by downsampling factor {d}")
        self.encoder.chunk_size = (int(chunk),)
        self.encoder.left_context_frames = (int(left),)
        left_chunks = compute_safe_left_context_chunks(
            int(chunk),
            int(left),
            cnn_module_kernel=self.cnn_module_kernel,
            downsampling_factor=self.downsampling_factor,
        )
        self._chunk_override = (int(chunk), left_chunks)

    def training_mode(self) -> None:
        """Restore dynamic multi-chunk sampling configuration."""
        self.encoder.chunk_size = self.config.chunk_sizes
        self.encoder.left_context_frames = self.config.left_context_frames
        self._chunk_override = None

    def set_chunk_override(self, chunk_size: int, left_context_frames: int) -> tuple[int, int]:
        """Deterministically pin one `(chunk_size, left_context_chunks)` pair for the next batch."""
        left_chunks = compute_safe_left_context_chunks(
            int(chunk_size),
            int(left_context_frames),
            cnn_module_kernel=self.cnn_module_kernel,
            downsampling_factor=self.downsampling_factor,
        )
        self._chunk_override = (int(chunk_size), left_chunks)
        return self._chunk_override

    def sample_chunk_config(self, rng: random.Random | None = None) -> tuple[int, int, int]:
        """Sample `(chunk_size, left_context_frames, left_context_chunks)` safely."""
        chooser = rng.choice if rng is not None else random.choice
        chunk_size = int(chooser(self.config.chunk_sizes))
        if chunk_size == -1:
            return -1, -1, -1
        left_frames = int(chooser(self.config.left_context_frames))
        left_chunks = compute_safe_left_context_chunks(
            chunk_size,
            left_frames,
            cnn_module_kernel=self.cnn_module_kernel,
            downsampling_factor=self.downsampling_factor,
        )
        return chunk_size, left_frames, left_chunks

    def _resolve_chunk_info(self) -> tuple[int, int]:
        if self._chunk_override is not None:
            return self._chunk_override
        chunk_size, _, left_chunks = self.sample_chunk_config()
        return chunk_size, left_chunks

    def set_batch_count(self, batch_count: float) -> None:
        """Update `ScheduledFloat` / `Balancer` / `Whiten` step counters across icefall modules."""
        for m in self.modules():
            m.batch_count = batch_count

    def parameter_summary(self) -> dict[str, int]:
        embed_params = sum(p.numel() for p in self.encoder_embed.parameters())
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        ctc_params = sum(p.numel() for p in self.ctc_output.parameters())
        inter1_params = sum(
            sum(p.numel() for p in m.parameters())
            for m in (self.inter1_downsample, self.inter1_norm, self.inter1_head)
            if m is not None
        )
        aux_params = sum(
            sum(p.numel() for p in m.parameters())
            for m in (
                self.aux_norm,
                self.timing_head,
                self.gem_head,
                self.boundary_head,
                self.conf_head,
                self.speech_state_head,
                self.tafkheem_head,
                self.ghunna_head,
                self.qalqalah_head,
                self.articulatory_adapter,
            )
            if m is not None
        )
        proj_params = sum(p.numel() for p in self.hidden_projectors.parameters()) + sum(
            p.numel() for p in self.causal_hidden_projectors.parameters()
        )
        total_params = sum(p.numel() for p in self.parameters())
        export_params = total_params - proj_params
        return {
            "total_params": total_params,
            "export_params": export_params,
            "backbone_params": embed_params + encoder_params,
            "embed_params": embed_params,
            "encoder_params": encoder_params,
            "ctc_head_params": ctc_params,
            "inter1_head_params": inter1_params,
            "aux_20ms_head_params": aux_params,
            "train_only_projector_params": proj_params,
        }

    # ---- Head Computation (Shared Between Training Forward & Streaming Export) ----

    def _compute_heads(
        self,
        h_40_tbc: torch.Tensor,
        h_50_tbc: torch.Tensor,
        stack_outputs: list[torch.Tensor],
        *,
        export_articulatory: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run primary 40 ms CTC, early `inter1`, and 20 ms auxiliary heads."""
        h_40 = h_40_tbc.permute(1, 0, 2)  # [B, T_40, D_full]
        log_probs = F.log_softmax(self.ctc_output(h_40).float(), dim=-1)

        out: dict[str, torch.Tensor] = {"log_probs": log_probs}

        if self.config.use_inter1 and self.inter1_head is not None:
            inter_50 = stack_outputs[self.config.inter1_stack_idx]  # [T_20, B, D_inter]
            inter_40 = self.inter1_downsample(inter_50).permute(1, 0, 2)  # [B, T_40, D_inter]
            inter_h = self.inter1_drop(self.inter1_norm(inter_40))
            out["inter1_log_probs"] = F.log_softmax(self.inter1_head(inter_h).float(), dim=-1)

        if self.config.use_aux_20ms and self.aux_norm is not None:
            want_art = self.config.enable_articulatory_heads if export_articulatory is None else export_articulatory
            out.update(aux_heads_20ms(self, h_50_tbc.permute(1, 0, 2), articulatory=want_art))

        return out

    # ---- Full-Utterance / Chunk-Masked Forward (Training & Validation) ----

    def forward(
        self,
        feats: torch.Tensor,
        feat_lens: torch.Tensor,
        *,
        return_hidden_states: bool = False,
        return_raw_taps: bool = False,
        chunk_size: int | None = None,
        left_context_frames: int | None = None,
    ) -> dict[str, Any]:
        """Forward pass through Conv2dSubsampling + causal Zipformer2 + all heads.

        Args:
            feats: [B, T_10ms, 80] 100 Hz Kaldi fbank features.
            feat_lens: [B] valid 10 ms frame counts.
            return_hidden_states: If True, also compute training-only projector outputs
                (`projected_hidden` for Super-Teacher layers, `projected_causal_hidden`
                for causal `Tilawa-v2-full` distillation).
            return_raw_taps: If True, also return raw unprojected 40 ms taps (`raw_hidden_taps`,
                e.g. when this model acts as the frozen causal `full` teacher for `lite`).
            chunk_size / left_context_frames: Optional per-call override.
        """
        x_embed, lengths_20ms = self.encoder_embed(feats, feat_lens)  # [B, T_20, D_0]
        src_key_padding_mask = self._make_pad_mask(lengths_20ms)  # [B, T_20] bool

        x = x_embed.permute(1, 0, 2)  # [T_20, B, D_0]
        feature_masks = self.encoder.get_feature_masks(x)

        if chunk_size is not None:
            cs = int(chunk_size)
            lc = compute_safe_left_context_chunks(
                cs,
                int(left_context_frames) if left_context_frames is not None else -1,
                cnn_module_kernel=self.cnn_module_kernel,
                downsampling_factor=self.downsampling_factor,
            )
        else:
            cs, lc = self._resolve_chunk_info()

        attn_mask = self.encoder._get_attn_mask(x, cs, lc)

        stack_outputs: list[torch.Tensor] = []
        for i, module in enumerate(self.encoder.encoders):
            ds = self.encoder.downsampling_factor[i]
            x = self._convert_num_channels(x, self.encoder.encoder_dim[i])
            x = module(
                x,
                chunk_size=cs,
                feature_mask=feature_masks[i],
                src_key_padding_mask=src_key_padding_mask[..., ::ds],
                attn_mask=attn_mask,
            )
            stack_outputs.append(x)

        # Pre-downsample 50 Hz (20 ms) full-stack features: [T_20, B, max(encoder_dim)]
        h_50_tbc = self.encoder._get_full_dim_output(stack_outputs)
        # Post-downsample 25 Hz (40 ms) primary features: [T_40, B, max(encoder_dim)]
        h_40_tbc = self.encoder.downsample_output(h_50_tbc)
        lengths_40ms = downsample_lengths_2x(lengths_20ms)

        out: dict[str, Any] = self._compute_heads(h_40_tbc, h_50_tbc, stack_outputs)
        out["lengths_40ms"] = lengths_40ms
        out["lengths_20ms"] = lengths_20ms
        out["chunk_size"] = cs
        out["left_context_chunks"] = lc

        if return_hidden_states or return_raw_taps:
            # Build 40 ms masked-average taps lazily per requested stack index
            taps_40_cache: dict[int, torch.Tensor] = {-1: h_40_tbc.permute(1, 0, 2)}

            def _get_tap_40(tap_idx: int) -> torch.Tensor:
                if tap_idx not in taps_40_cache:
                    h20_bt = stack_outputs[tap_idx].permute(1, 0, 2)  # [B, T_20, D]
                    taps_40_cache[tap_idx] = downsample_hidden_2x_masked(h20_bt, lengths_20ms)
                return taps_40_cache[tap_idx]

            if return_hidden_states and len(self.hidden_projectors) > 0:
                projected: dict[int, torch.Tensor] = {}
                all_teacher_layers = [int(k) for k in self.hidden_projectors.keys()]
                for layer_str, proj in self.hidden_projectors.items():
                    layer_idx = int(layer_str)
                    tap_idx = resolve_student_tap_for_teacher_layer(layer_idx, all_teacher_layers)
                    projected[layer_idx] = proj(_get_tap_40(tap_idx)).float()
                out["projected_hidden"] = projected

            if return_hidden_states and len(self.causal_hidden_projectors) > 0:
                projected_causal: dict[int, torch.Tensor] = {}
                for key, proj in self.causal_hidden_projectors.items():
                    tap_idx = -1 if key == "final" else int(key.split("_", 1)[1])
                    projected_causal[tap_idx] = proj(_get_tap_40(tap_idx)).float()
                out["projected_causal_hidden"] = projected_causal

            if return_raw_taps:
                # Provide stack 3 (deepest bottleneck) and final h_40 for causal distillation
                out["raw_hidden_taps"] = {
                    3: _get_tap_40(3).float(),
                    -1: _get_tap_40(-1).float(),
                }

        return out

    # ---- Exact Chunk-by-Chunk Streaming Forward (PyTorch & ONNX Export Core) ----

    def get_init_states(
        self,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        left: int = 128,
    ) -> list[torch.Tensor]:
        """Return initial streaming cache tensors (identical count/shapes to v1 Zipformer2)."""
        dev = torch.device(device)
        prev_left = self.encoder.left_context_frames
        self.encoder.left_context_frames = (int(left),)
        try:
            enc_states = self.encoder.get_init_states(batch_size, dev)
        finally:
            self.encoder.left_context_frames = prev_left
        embed_state = self.encoder_embed.get_init_states(batch_size, dev)
        processed_lens = torch.zeros(batch_size, dtype=torch.int64, device=dev)
        return enc_states + [embed_state, processed_lens]

    def state_names(self) -> list[str]:
        total_layers = sum(int(m.num_layers) for m in self.encoder.encoders)
        kinds = ("cached_key", "cached_nonlin_attn", "cached_val1", "cached_val2", "cached_conv1", "cached_conv2")
        return [f"{kinds[i % 6]}_{i // 6}" for i in range(total_layers * 6)] + ["embed_states", "processed_lens"]

    def state_specs(self, left: int = 128, batch_size: int = 1) -> list[dict[str, Any]]:
        init = self.get_init_states(batch_size=batch_size, device="cpu", left=left)
        return [
            {
                "name": name,
                "shape": list(t.shape),
                "dtype": "int64" if t.dtype == torch.int64 else "float32",
            }
            for name, t in zip(self.state_names(), init)
        ]

    def streaming_forward_chunk(
        self,
        x: torch.Tensor,
        states: list[torch.Tensor],
        *,
        chunk: int = 16,
        left: int = 128,
        export_articulatory: bool | None = None,
    ) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
        """Process ONE streaming fbank window `[B, 2*chunk + 13, 80]` with explicit cached states.

        Returns `(head_outputs_dict, new_states_list)`.
        - 40 ms outputs (`log_probs`, `inter1_log_probs`) have shape `[B, chunk // 2, V]`.
        - 20 ms outputs (`timing_log_probs`, `gem`, `boundary`, `conf`, optional articulatory)
          have shape `[B, chunk, ...]`.
        - `hidden_projectors` are NEVER executed here.
        """
        T = chunk * 2 + STREAMING_PAD
        batch_size = x.size(0)
        x_lens = torch.full((batch_size,), T, dtype=torch.int64, device=x.device)

        x_embed, x_lens, new_pad = self.encoder_embed.streaming_forward(
            x=x,
            x_lens=x_lens,
            cached_left_pad=states[-2],
        )
        processed = states[-1]
        mask = (
            processed.unsqueeze(1) <= torch.arange(left, device=x.device).expand(batch_size, left)
        ).to(torch.int32).flip(1)
        mask = torch.cat([mask, torch.zeros(batch_size, chunk, dtype=torch.int32, device=x.device)], dim=1)

        enc_x = x_embed.permute(1, 0, 2)  # [chunk, B, D_0]
        enc_states = states[:-2]
        stack_outputs: list[torch.Tensor] = []
        new_enc_states: list[torch.Tensor] = []
        layer_offset = 0

        for i, module in enumerate(self.encoder.encoders):
            num_layers = module.num_layers
            ds = self.encoder.downsampling_factor[i]
            enc_x = self._convert_num_channels(enc_x, self.encoder.encoder_dim[i])
            enc_x, new_layer_states = module.streaming_forward(
                enc_x,
                states=enc_states[layer_offset * 6 : (layer_offset + num_layers) * 6],
                left_context_len=left // ds,
                src_key_padding_mask=mask[..., ::ds],
            )
            layer_offset += num_layers
            stack_outputs.append(enc_x)
            new_enc_states += new_layer_states

        h_50_tbc = self.encoder._get_full_dim_output(stack_outputs)  # [chunk, B, D_full]
        h_40_tbc = self.encoder.downsample_output(h_50_tbc)          # [chunk // 2, B, D_full]

        heads = self._compute_heads(
            h_40_tbc,
            h_50_tbc,
            stack_outputs,
            export_articulatory=export_articulatory,
        )
        new_states = new_enc_states + [new_pad, processed + x_lens]
        return heads, new_states

    @torch.no_grad()
    def stream_utterance_pytorch(
        self,
        feats: torch.Tensor,
        *,
        chunk: int = 16,
        left: int = 128,
        export_articulatory: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run chunk-by-chunk PyTorch streaming inference over a single `[T_10ms, 80]` fbank tensor."""
        was_training = self.training
        self.eval()
        self.streaming_eval(chunk, left)
        device = next(self.parameters()).device

        T_win = chunk * 2 + STREAMING_PAD
        shift = chunk * 2
        n = int(feats.shape[0])
        need_20 = max(1, (n - 7) // 2)
        need_40 = (need_20 + 1) // 2
        windows = max(1, -(-need_40 // (chunk // 2)))
        total = T_win + (windows - 1) * shift

        f = feats.to(device=device, dtype=torch.float32)
        if total > n:
            pad = torch.full((total - n, f.shape[1]), FBANK_LOG_EPS, dtype=torch.float32, device=device)
            f = torch.cat([f, pad], dim=0)

        states = self.get_init_states(batch_size=1, device=device, left=left)
        chunks_out: dict[str, list[torch.Tensor]] = {}
        for a in range(0, total - T_win + 1, shift):
            win = f[a : a + T_win].unsqueeze(0)
            heads, states = self.streaming_forward_chunk(
                win, states, chunk=chunk, left=left, export_articulatory=export_articulatory
            )
            for k, v in heads.items():
                chunks_out.setdefault(k, []).append(v[0].cpu())

        if was_training:
            self.train()

        merged: dict[str, torch.Tensor] = {}
        for k, parts in chunks_out.items():
            cat = torch.cat(parts, dim=0)
            if k in ("log_probs", "inter1_log_probs"):
                merged[k] = cat[:need_40]
            else:
                merged[k] = cat[:need_20]
        return merged


# ---------------------------------------------------------------------------
# Distillation & Multi-Head Losses (Delayed Monotonic Posterior + Hidden + Dual-Teacher)
# ---------------------------------------------------------------------------

def bounded_monotonic_posterior_kd(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    student_lens: torch.Tensor,
    teacher_lens: torch.Tensor,
    *,
    delays: tuple[int, ...] = (0, 1, 2),
    kd_mask: torch.Tensor | None = None,
    temperature: float = 1.0,
    class_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full-distribution delayed posterior KD with bounded monotonic alignment (`0/40/80 ms`).

    Uses ALL V classes (38 for `ref-v3`, zero top-k truncation!). Enforces monotonic
    non-decreasing teacher frame indices `t_teacher(t) = clamp(t - d_t, 0, T_t - 1)`
    via exact DP over `d_t in delays` with transition constraint `d_t <= d_{t-1} + 1`.
    Respects E3++ `kd_mask` (`0` on edited minimal-pair / random-order seams).

    Args:
        student_log_probs: [B, T_s, V] student 40 ms log-probabilities.
        teacher_log_probs: [B, T_t, V] teacher 40 ms full-distribution log-probabilities (fp16/fp32).
        student_lens: [B] valid student 40 ms lengths.
        teacher_lens: [B] valid teacher 40 ms lengths.
        delays: sorted integer frame delays (`t_teacher = clamp(t_student - d, 0, T_t - 1)`).
            Negative `d` lets the student emit earlier than a late bidirectional teacher
            (e.g. `(-7, ..., 0)` for a +300 ms `w2v-bert` teacher); positive `d` allows later emission.
        kd_mask: optional [B, T_s] float/bool mask (`1.0` keep KD, `0.0` mask edited seam).
        temperature: softmax temperature `T` (scales KL by `T^2`).
        class_weights: optional [V] per-class weights; each frame is weighted by the expected class
            weight under its aligned teacher distribution (weighted mean, so the loss scale stays put).

    Returns:
        (loss_scalar, chosen_delays [B, T_s], aligned_teacher_idx [B, T_s])
    """
    device = student_log_probs.device
    B, T_s, V = student_log_probs.shape
    T_t = teacher_log_probs.shape[1]
    delay_list = sorted({int(d) for d in delays})
    if not delay_list:
        raise ValueError(f"delays must be non-empty ints, got {delays}")

    s_lp = student_log_probs.float()
    t_lp = teacher_log_probs.to(device=device, dtype=torch.float32)

    if temperature != 1.0:
        s_lp = F.log_softmax(s_lp / temperature, dim=-1)
        t_lp = F.log_softmax(t_lp / temperature, dim=-1)
    else:
        # Ensure fp16-unpacked teacher log-probs re-normalize cleanly to exact probability simplex
        t_lp = F.log_softmax(t_lp, dim=-1)

    t_probs = t_lp.exp()
    valid = make_length_mask(student_lens.to(device), T_s)  # [B, T_s]
    if kd_mask is not None:
        eff_mask = valid & (kd_mask.to(device=device) > 0.5)
    else:
        eff_mask = valid
    eff_mask_f = eff_mask.float()

    t_grid = torch.arange(T_s, device=device, dtype=torch.long).unsqueeze(0)  # [1, T_s]
    t_max = (teacher_lens.to(device=device, dtype=torch.long) - 1).clamp_min(0).unsqueeze(1)  # [B, 1]

    K = len(delay_list)
    kl_stack = []
    idx_stack = []
    for d in delay_list:
        t_idx = torch.minimum((t_grid - d).clamp_min(0), t_max).clamp_max(max(0, T_t - 1))  # [B, T_s]
        idx_exp = t_idx.unsqueeze(-1).expand(B, T_s, V)
        p_t = t_probs.gather(1, idx_exp)
        lp_t = t_lp.gather(1, idx_exp)
        # KL(P_teacher || P_student) >= 0, identical grad to CE w.r.t. student_log_probs
        kl_d = (p_t * (lp_t - s_lp)).sum(dim=-1).clamp_min(0.0)  # [B, T_s]
        kl_stack.append(kl_d)
        idx_stack.append(t_idx)

    kl_all = torch.stack(kl_stack, dim=-1)    # [B, T_s, K]
    idx_all = torch.stack(idx_stack, dim=-1)  # [B, T_s, K]

    if K == 1:
        chosen_k = torch.zeros((B, T_s), dtype=torch.long, device=device)
    else:
        # Exact bounded monotonic DP:
        # Teacher index t_teacher(t) = t - d_t is non-decreasing iff d_t <= d_{t-1} + 1.
        with torch.no_grad():
            d_tensor = torch.tensor(delay_list, device=device, dtype=torch.long)
            # allowed[prev_k, curr_k] = True iff d_curr <= d_prev + 1
            allowed = d_tensor.unsqueeze(0) <= (d_tensor.unsqueeze(1) + 1)  # [K, K]
            trans_penalty = torch.where(
                allowed,
                torch.zeros((K, K), device=device, dtype=torch.float32),
                torch.full((K, K), 1e9, device=device, dtype=torch.float32),
            )
            # Masked seam frames incur 0 alignment cost so they do not perturb path selection.
            costs = kl_all.detach() * eff_mask_f.unsqueeze(-1)  # [B, T_s, K]

            dp = costs[:, 0, :]  # [B, K]
            backptrs = torch.zeros((B, T_s, K), dtype=torch.long, device=device)
            for t in range(1, T_s):
                # cand[b, prev_k, curr_k] = dp[b, prev_k] + trans_penalty[prev_k, curr_k]
                cand = dp.unsqueeze(2) + trans_penalty.unsqueeze(0)  # [B, K, K]
                best_prev_cost, best_prev_k = cand.min(dim=1)        # [B, K]
                dp = best_prev_cost + costs[:, t, :]
                backptrs[:, t, :] = best_prev_k

            chosen_k = torch.zeros((B, T_s), dtype=torch.long, device=device)
            cur_k = dp.argmin(dim=-1)  # [B]
            chosen_k[:, T_s - 1] = cur_k
            for t in range(T_s - 1, 0, -1):
                cur_k = backptrs[:, t, :].gather(1, cur_k.unsqueeze(1)).squeeze(1)
                chosen_k[:, t - 1] = cur_k

    selected_kl = kl_all.gather(2, chosen_k.unsqueeze(-1)).squeeze(-1)   # [B, T_s]
    aligned_idx = idx_all.gather(2, chosen_k.unsqueeze(-1)).squeeze(-1)  # [B, T_s]
    d_lookup = torch.tensor(delay_list, device=device, dtype=torch.long)
    chosen_delays = d_lookup[chosen_k]

    if class_weights is not None:
        frame_w = (t_probs @ class_weights.to(device=device, dtype=torch.float32)).gather(1, aligned_idx)
        eff_mask_f = eff_mask_f * frame_w
    denom = eff_mask_f.sum()
    if denom.item() == 0:
        loss = s_lp.sum() * 0.0
    else:
        loss = (selected_kl * eff_mask_f).sum() / denom.clamp_min(1e-6)
        if temperature != 1.0:
            loss = loss * (temperature * temperature)
    return loss, chosen_delays, aligned_idx


def hidden_state_kd_loss(
    student_proj: torch.Tensor,
    teacher_hidden: torch.Tensor,
    aligned_teacher_idx: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    kd_mask: torch.Tensor | None = None,
    cosine_weight: float = 0.5,
    mse_weight: float = 0.5,
) -> torch.Tensor:
    """Cosine + LayerNorm-MSE intermediate representation distillation loss.

    Aligns teacher hidden frames `[B, T_t, D]` onto student 40 ms grid `[B, T_s, D]`
    using `aligned_teacher_idx` and masks edited seams via `kd_mask`.
    """
    device = student_proj.device
    B, T_s, D = student_proj.shape
    T_t = teacher_hidden.shape[1]

    s = student_proj.float()
    t = teacher_hidden.to(device=device, dtype=torch.float32)
    idx = aligned_teacher_idx.to(device=device, dtype=torch.long).clamp(0, max(0, T_t - 1))
    t_aligned = t.gather(1, idx.unsqueeze(-1).expand(B, T_s, D))

    eff = valid_mask.to(device=device)
    if kd_mask is not None:
        eff = eff & (kd_mask.to(device=device) > 0.5)
    eff_f = eff.float()
    denom = eff_f.sum()
    if denom.item() == 0:
        return s.sum() * 0.0

    # Cosine distance: 1 - cos(s, t)
    cos = F.cosine_similarity(s, t_aligned, dim=-1, eps=1e-6)
    cos_loss = ((1.0 - cos) * eff_f).sum() / denom.clamp_min(1.0)

    # Scale-invariant normalized MSE
    s_norm = F.layer_norm(s, (D,))
    t_norm = F.layer_norm(t_aligned, (D,))
    mse_frame = (s_norm - t_norm).pow(2).mean(dim=-1)
    mse_loss = (mse_frame * eff_f).sum() / denom.clamp_min(1.0)

    return cosine_weight * cos_loss + mse_weight * mse_loss


def expand_mask_40ms_to_20ms(mask_40: torch.Tensor, T_20: int) -> torch.Tensor:
    """Project a 40 ms frame mask `[B, T_40]` onto the 20 ms grid `[B, T_20]`."""
    expanded = mask_40.repeat_interleave(2, dim=1)
    if expanded.shape[1] >= T_20:
        return expanded[:, :T_20]
    pad = expanded[:, -1:].expand(mask_40.shape[0], T_20 - expanded.shape[1])
    return torch.cat([expanded, pad], dim=1)


def align_20ms_indices_from_40ms_delays(
    chosen_delays_40ms: torch.Tensor,
    T_20_student: int,
    teacher_lens_20ms: torch.Tensor,
    T_20_teacher: int,
) -> torch.Tensor:
    """Convert 40 ms monotonic frame delays `[B, T_40]` to 20 ms teacher indices `[B, T_20]`."""
    device = chosen_delays_40ms.device
    delays_20 = expand_mask_40ms_to_20ms(chosen_delays_40ms, T_20_student) * 2
    t20 = torch.arange(T_20_student, device=device, dtype=torch.long).unsqueeze(0)
    t20_max = (teacher_lens_20ms.to(device=device, dtype=torch.long) - 1).clamp_min(0).unsqueeze(1)
    return torch.minimum((t20 - delays_20).clamp_min(0), t20_max).clamp_max(max(0, T_20_teacher - 1))


# Error-prone Arabic contrasts (`PLAN-v3.md` §3.B.3): emphatics, interdentals, pharyngeals, qaf,
# ghunna-nun and the short vowels.
HARD_PHONE_SYMBOLS: tuple[str, ...] = ("ض", "ظ", "ذ", "ث", "ع", "ح", "ق", "ص", "ط", "ں", "a", "i", "u")
HARD_PHONE_IDS: tuple[int, ...] = tuple(REF_V3_SYMBOLS.index(sym) for sym in HARD_PHONE_SYMBOLS)


def hard_phone_class_weights(vocab_size: int, weight: float) -> list[float] | None:
    """`[V]` class weights with `weight` on `HARD_PHONE_IDS`; None when off (1.0) or not `ref-v3`."""
    if weight == 1.0 or vocab_size != REF_V3_VOCAB_SIZE:
        return None
    w = [1.0] * vocab_size
    for i in HARD_PHONE_IDS:
        w[i] = float(weight)
    return w


def kd_temperature_at(step: int, total_steps: int, start: float, end: float, schedule: str = "cosine") -> float:
    """Annealed KD temperature from `start` (step 0) to `end` (step `total_steps`), cosine or linear."""
    if start == end or total_steps <= 0:
        return float(start)
    frac = min(1.0, max(0.0, step / total_steps))
    if schedule == "linear":
        return float(start + (end - start) * frac)
    return float(end + (start - end) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def _fit_frames(x: torch.Tensor, T: int) -> torch.Tensor:
    """Crop or edge-pad a `[B, T']` per-frame tensor to `[B, T]`."""
    if x.shape[1] >= T:
        return x[:, :T]
    return torch.cat([x, x[:, -1:].expand(x.shape[0], T - x.shape[1])], dim=1)


class _FastEmitGrad(torch.autograd.Function):
    """Identity on per-utterance CTC NLL `[B]` whose backward adds `grad_nll[b] * extra[:, b]` to `log_probs`."""

    @staticmethod
    def forward(ctx, nll: torch.Tensor, log_probs: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(extra)
        return nll.clone()

    @staticmethod
    def backward(ctx, grad_nll: torch.Tensor):
        (extra,) = ctx.saved_tensors
        return grad_nll, grad_nll[None, :, None] * extra, None


def fastemit_ctc_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    *,
    blank: int = BLANK_ID,
    fastemit_lambda: float = 0.0,
    reduction: str = "mean",
    zero_infinity: bool = True,
) -> torch.Tensor:
    """`F.ctc_loss` on log-softmax `log_probs` `[T, B, V]` with FastEmit (Yu et al. 2021) emission regularization.

    FastEmit multiplies the true gradient of the NLL w.r.t. each non-blank log-probability, `-gamma_k`, by
    `1 + lambda` and leaves blank's `-gamma_blank` alone. Through log_softmax this adds
    `lambda * (p_j * (1 - gamma_blank) - [j != blank] * gamma_j)` to the gradient of logit `j`, pushing blank down
    and the aligned label up wherever the alignment emits, and adding nothing on frames it spends on blank.

    PyTorch's CTC backward returns `p - gamma` rather than `-gamma` (the `p` cancels in log_softmax backward),
    so scaling its output would scale `p` too. Instead `gamma` comes from a detached side pass, and the extra
    `-lambda * gamma_k` reaches non-blank `log_probs` scaled by each utterance's upstream gradient. The forward
    value is exactly `F.ctc_loss`, and `fastemit_lambda == 0` is `F.ctc_loss` itself.
    """
    if not fastemit_lambda >= 0.0:
        raise ValueError(f"fastemit_lambda must be >= 0, got {fastemit_lambda}")
    if fastemit_lambda == 0.0 or not log_probs.requires_grad:
        return F.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=blank,
                          reduction=reduction, zero_infinity=zero_infinity)
    input_lengths = torch.as_tensor(input_lengths, device=log_probs.device)
    target_lengths = torch.as_tensor(target_lengths, device=log_probs.device)
    with torch.enable_grad():
        x = log_probs.detach().requires_grad_(True)
        side = F.ctc_loss(x, targets, input_lengths, target_lengths, blank=blank, reduction="none", zero_infinity=False)
        (g,) = torch.autograd.grad(side.sum(), x)
    T = x.shape[0]
    alignable = (torch.arange(T, device=x.device)[:, None] < input_lengths[None, :]) & torch.isfinite(side)[None, :]
    gamma = torch.where(alignable[..., None], x.detach().exp() - g, torch.zeros_like(g))
    extra = -fastemit_lambda * gamma
    extra[..., blank] = 0.0
    nll = F.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=blank,
                     reduction="none", zero_infinity=zero_infinity)
    nll = _FastEmitGrad.apply(nll, log_probs, extra)
    if reduction == "none":
        return nll
    if reduction == "sum":
        return nll.sum()
    return (nll / target_lengths.to(nll.dtype).clamp_min(1)).mean()


@dataclass
class StudentLossWeights:
    ctc: float = 1.0
    inter1_ctc: float = 0.3
    # FastEmit on both CTC heads (0.0 = plain CTC, bit-identical to v2; PLAN-v3 Phase 2 Ablation E)
    fastemit_lambda: float = 0.0
    # Super-Teacher (600M w2v-bert-2.0) distillation
    kd_mode: str = "posterior_hidden"  # none | posterior | posterior_hidden
    kd_weight: float = 0.5
    kd_delays: tuple[int, ...] = (0, 1, 2)
    kd_temperature: float = 1.0  # current value; the trainer anneals it via `kd_temperature_at`
    hidden_kd_weight: float = 0.25
    hidden_cosine_weight: float = 0.5
    hidden_mse_weight: float = 0.5
    # 20 ms auxiliary heads
    timing: float = 0.25
    gem: float = 0.15
    boundary: float = 0.15
    conf: float = 0.10
    tafkheem: float = 0.05
    ghunna: float = 0.05
    qalqalah: float = 0.05
    speech_state: float = 0.10
    # >1.0 upweights `HARD_PHONE_IDS` in 40 ms posterior KD and 20 ms timing CE (1.0 = v2 behaviour)
    hard_phone_weight: float = 1.0
    # Dual-teacher Causal `Tilawa-v2-full` distillation (for `lite`)
    causal_kd_weight: float = 0.5
    causal_inter1_kd_weight: float = 0.25
    causal_hidden_kd_weight: float = 0.25
    causal_aux_kd_weight: float = 0.30
    # Hard fallback hyperparameters (when teacher soft 20 ms targets are absent)
    boundary_pos_weight: float = 4.0
    boundary_focal_gamma: float = 1.5
    gem_pos_weight: float = 3.0
    timing_label_smoothing: float = 0.05
    aux_warmup_steps: int = 0
    aux_ramp_steps: int = 0


def _soft_ce_from_probs(
    log_probs: torch.Tensor,
    target_probs: torch.Tensor,
    mask_f: torch.Tensor,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean masked cross-entropy `-(p * log_q).sum(-1)` over `[B, T, C]`.

    With `class_weights` `[C]`, frames are weighted by their expected class weight under `p`.
    """
    p = target_probs.float()
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    if class_weights is not None:
        mask_f = mask_f * (p @ class_weights)
    denom = mask_f.sum()
    if denom.item() == 0:
        return log_probs.sum() * 0.0
    ce = -(p * log_probs.float()).sum(dim=-1)
    return (ce * mask_f).sum() / denom.clamp_min(1e-6)


def _soft_bce(logits: torch.Tensor, target_p: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
    denom = mask_f.sum()
    if denom.item() == 0:
        return logits.sum() * 0.0
    bce = F.binary_cross_entropy_with_logits(
        logits.float(),
        target_p.float().clamp(1e-5, 1.0 - 1e-5),
        reduction="none",
    )
    return (bce * mask_f).sum() / denom.clamp_min(1.0)


class StudentDistillationCriterion(nn.Module):
    """Unified Phase 2 & Phase 3 student criterion: CTC + inter1 + delayed KD + hidden KD + 20ms aux + dual-teacher."""

    def __init__(self, weights: StudentLossWeights | None = None):
        super().__init__()
        self.w = weights or StudentLossWeights()

    def aux_scale(self, step: int) -> float:
        if step < self.w.aux_warmup_steps:
            return 0.0
        if self.w.aux_ramp_steps <= 0:
            return 1.0
        return float(min(1.0, (step - self.w.aux_warmup_steps + 1) / self.w.aux_ramp_steps))

    def _compute_soft_aux_20ms(
        self,
        outputs: dict[str, Any],
        soft_targets: dict[str, torch.Tensor],
        idx_20: torch.Tensor,
        mask_20_f: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Soft 20 ms head losses (every head but `conf`, which `forward` supervises on its own)."""
        B, T20 = idx_20.shape
        losses: dict[str, torch.Tensor] = {}

        # timing_log_probs: full fp16, top-k soft, or hard aligned IDs
        if "timing_log_probs" in outputs:
            V = outputs["timing_log_probs"].shape[-1]
            cw_list = hard_phone_class_weights(V, self.w.hard_phone_weight)
            cw = torch.tensor(cw_list, device=idx_20.device) if cw_list is not None else None
            if "timing_log_probs_20ms" in soft_targets:
                t_lp = soft_targets["timing_log_probs_20ms"].to(idx_20.device, dtype=torch.float32)
                t_lp = F.log_softmax(t_lp, dim=-1).gather(1, idx_20.unsqueeze(-1).expand(B, T20, V))
                losses["timing"] = _soft_ce_from_probs(outputs["timing_log_probs"], t_lp.exp(), mask_20_f, cw)
            elif "timing_topk_ids_20ms" in soft_targets and "timing_topk_p_20ms" in soft_targets:
                k = soft_targets["timing_topk_ids_20ms"].shape[-1]
                t_ids = soft_targets["timing_topk_ids_20ms"].to(idx_20.device, dtype=torch.long).gather(
                    1, idx_20.unsqueeze(-1).expand(B, T20, k)
                )
                t_p = soft_targets["timing_topk_p_20ms"].to(idx_20.device, dtype=torch.float32).gather(
                    1, idx_20.unsqueeze(-1).expand(B, T20, k)
                )
                t_p = t_p / t_p.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                ce = -(t_p * outputs["timing_log_probs"].float().gather(-1, t_ids)).sum(dim=-1)
                w_f = mask_20_f * (t_p * cw[t_ids]).sum(dim=-1) if cw is not None else mask_20_f
                denom = w_f.sum()
                losses["timing"] = (
                    (ce * w_f).sum() / denom.clamp_min(1e-6)
                    if denom.item() > 0
                    else outputs["timing_log_probs"].sum() * 0.0
                )
            elif "timing_ids_20ms" in soft_targets:
                t_ids = soft_targets["timing_ids_20ms"].to(idx_20.device, dtype=torch.long).gather(1, idx_20)
                t_ids = torch.where(mask_20_f > 0.5, t_ids, torch.full_like(t_ids, -100))
                losses["timing"] = masked_ce_loss(
                    outputs["timing_log_probs"],
                    t_ids,
                    class_weights=cw_list,
                    label_smoothing=self.w.timing_label_smoothing,
                    is_log_probs=True,
                )

        if "speech_state" in outputs:
            if "speech_state_p_20ms" in soft_targets:
                p_ss = soft_targets["speech_state_p_20ms"].to(idx_20.device, dtype=torch.float32).gather(
                    1, idx_20.unsqueeze(-1).expand(B, T20, NUM_SPEECH_STATE)
                )
                losses["speech_state"] = _soft_ce_from_probs(
                    F.log_softmax(outputs["speech_state"].float(), dim=-1), p_ss, mask_20_f
                )
            elif "timing_ids_20ms" in soft_targets:
                # v2 targets carry no speech_state: derive it from the teacher's aligned phone occupancy.
                t_ids = soft_targets["timing_ids_20ms"].to(idx_20.device, dtype=torch.long).gather(1, idx_20)
                ss = speech_state_from_timing_ids(t_ids)
                losses["speech_state"] = masked_ce_loss(
                    outputs["speech_state"], torch.where(mask_20_f > 0.5, ss, torch.full_like(ss, -100))
                )

        if "gem" in outputs and "gem_p1_20ms" in soft_targets:
            p1 = soft_targets["gem_p1_20ms"].to(idx_20.device, dtype=torch.float32).gather(1, idx_20).clamp(0.0, 1.0)
            p_gem = torch.stack([1.0 - p1, p1], dim=-1)
            losses["gem"] = _soft_ce_from_probs(F.log_softmax(outputs["gem"].float(), dim=-1), p_gem, mask_20_f)

        if "boundary" in outputs and "boundary_p_20ms" in soft_targets:
            p_bnd = soft_targets["boundary_p_20ms"].to(idx_20.device, dtype=torch.float32).gather(1, idx_20)
            losses["boundary"] = _soft_bce(outputs["boundary"], p_bnd, mask_20_f)

        for field_name in ("tafkheem", "ghunna", "qalqalah"):
            p_key = f"{field_name}_p_20ms"
            if field_name in outputs and p_key in soft_targets:
                C = outputs[field_name].shape[-1]
                p_art = soft_targets[p_key].to(idx_20.device, dtype=torch.float32).gather(
                    1, idx_20.unsqueeze(-1).expand(B, T20, C)
                )
                losses[field_name] = _soft_ce_from_probs(
                    F.log_softmax(outputs[field_name].float(), dim=-1), p_art, mask_20_f
                )

        return losses

    def forward(
        self,
        outputs: dict[str, Any],
        ctc_targets_concat: torch.Tensor,
        ctc_target_lens: torch.Tensor,
        *,
        targets_list: list[list[int]] | None = None,
        aux_list: list[dict[str, list[int] | None]] | None = None,
        conf_scalars: list[float] | None = None,
        conf_20ms: torch.Tensor | None = None,
        teacher_batch: dict[str, Any] | None = None,
        causal_teacher_outputs: dict[str, Any] | None = None,
        kd_mask_40ms: torch.Tensor | None = None,
        step: int = 0,
    ) -> dict[str, torch.Tensor]:
        """`conf_20ms` `[B, T_20]` is the post-augmentation per-frame reliability (wins over `conf_scalars`).

        The `conf` head is always supervised from that post-augmentation target, multiplied by the
        Super-Teacher's own `conf` when cached targets exist. The teacher heard clean audio, so its `conf`
        alone would teach the student that noisy or clipped audio is reliable.
        """
        log_probs = outputs["log_probs"].float()
        device = log_probs.device
        B, T40, _ = log_probs.shape
        lengths_40 = outputs["lengths_40ms"].to(device=device, dtype=torch.long)
        lengths_20 = outputs["lengths_20ms"].to(device=device, dtype=torch.long)
        frames_40 = lengths_40.sum().clamp_min(1)

        # 1. Primary 40 ms CTC loss
        ctc_loss = (
            fastemit_ctc_loss(
                log_probs.transpose(0, 1),
                ctc_targets_concat.to(device=device, dtype=torch.long),
                lengths_40,
                ctc_target_lens.to(device=device, dtype=torch.long),
                blank=BLANK_ID,
                fastemit_lambda=self.w.fastemit_lambda,
                reduction="sum",
                zero_infinity=True,
            )
            / frames_40
        )
        total = self.w.ctc * ctc_loss
        metrics: dict[str, torch.Tensor] = {
            "ctc": ctc_loss.detach(),
            "frames_40ms": frames_40.detach(),
        }

        # 2. Early-layer Anti-Canonicalization `inter1` CTC loss (weight 0.3)
        if "inter1_log_probs" in outputs and self.w.inter1_ctc > 0.0:
            inter1_lp = outputs["inter1_log_probs"].float()
            inter1_ctc = (
                fastemit_ctc_loss(
                    inter1_lp.transpose(0, 1),
                    ctc_targets_concat.to(device=device, dtype=torch.long),
                    lengths_40,
                    ctc_target_lens.to(device=device, dtype=torch.long),
                    blank=BLANK_ID,
                    fastemit_lambda=self.w.fastemit_lambda,
                    reduction="sum",
                    zero_infinity=True,
                )
                / frames_40
            )
            total = total + self.w.inter1_ctc * inter1_ctc
            metrics["inter1_ctc"] = inter1_ctc.detach()

        valid_40 = make_length_mask(lengths_40, T40)
        kd_mask_40 = kd_mask_40ms.to(device=device, dtype=torch.float32) if kd_mask_40ms is not None else None
        chosen_delays_40 = torch.zeros((B, T40), dtype=torch.long, device=device)
        aligned_idx_40: torch.Tensor | None = None

        # 3. Super-Teacher Delayed Full-Distribution Posterior KD (0/40/80 ms bounded monotonic)
        has_teacher_lp = (
            teacher_batch is not None
            and "log_probs_40ms" in teacher_batch
            and teacher_batch["log_probs_40ms"] is not None
        )
        if self.w.kd_mode != "none" and has_teacher_lp:
            teacher_classes = teacher_batch["log_probs_40ms"].shape[-1]
            if teacher_classes != log_probs.shape[-1]:
                raise ValueError(f"Student has {log_probs.shape[-1]} classes but teacher posterior KD has "
                                 f"{teacher_classes}; use kd_mode='none' or matching targets")
        if self.w.kd_mode in ("posterior", "posterior_hidden") and self.w.kd_weight > 0.0 and has_teacher_lp:
            t_lens_40 = teacher_batch["lengths_40ms"].to(device=device, dtype=torch.long)
            kd_cw = hard_phone_class_weights(log_probs.shape[-1], self.w.hard_phone_weight)
            kd_loss, chosen_delays_40, aligned_idx_40 = bounded_monotonic_posterior_kd(
                log_probs,
                teacher_batch["log_probs_40ms"],
                lengths_40,
                t_lens_40,
                delays=self.w.kd_delays,
                kd_mask=kd_mask_40,
                temperature=self.w.kd_temperature,
                class_weights=torch.tensor(kd_cw, device=device) if kd_cw is not None else None,
            )
            total = total + self.w.kd_weight * kd_loss
            metrics["kd_post"] = kd_loss.detach()
            metrics["kd_mean_delay"] = chosen_delays_40.float().mean().detach()

        # 4. Super-Teacher Intermediate Hidden-State Distillation (training-only projectors)
        if (
            self.w.kd_mode == "posterior_hidden"
            and self.w.hidden_kd_weight > 0.0
            and teacher_batch is not None
            and teacher_batch.get("hidden_40ms")
            and outputs.get("projected_hidden")
        ):
            t_hiddens: dict[int, torch.Tensor] = teacher_batch["hidden_40ms"]
            t_lens_40 = teacher_batch["lengths_40ms"].to(device=device, dtype=torch.long)
            if aligned_idx_40 is None:
                t_grid = torch.arange(T40, device=device, dtype=torch.long).unsqueeze(0)
                t_max = (t_lens_40 - 1).clamp_min(0).unsqueeze(1)
                aligned_idx_40 = torch.minimum(t_grid, t_max)

            hid_terms: list[torch.Tensor] = []
            for layer_idx, proj_h in outputs["projected_hidden"].items():
                if layer_idx in t_hiddens:
                    hid_terms.append(
                        hidden_state_kd_loss(
                            proj_h,
                            t_hiddens[layer_idx],
                            aligned_idx_40,
                            valid_40,
                            kd_mask=kd_mask_40,
                            cosine_weight=self.w.hidden_cosine_weight,
                            mse_weight=self.w.hidden_mse_weight,
                        )
                    )
            if hid_terms:
                hid_loss = sum(hid_terms) / len(hid_terms)
                total = total + self.w.hidden_kd_weight * hid_loss
                metrics["kd_hidden"] = hid_loss.detach()

        # 5. 20 ms Auxiliary Heads (Super-Teacher soft targets OR online hard/Viterbi fallback)
        if "timing_log_probs" in outputs:
            scale = self.aux_scale(step)
            T20 = outputs["timing_log_probs"].shape[1]
            valid_20 = make_length_mask(lengths_20, T20)
            if kd_mask_40 is not None:
                kd_mask_20 = expand_mask_40ms_to_20ms(kd_mask_40, T20)
                eff_20_f = (valid_20 & (kd_mask_20 > 0.5)).float()
            else:
                eff_20_f = valid_20.float()

            has_teacher_20ms = (
                teacher_batch is not None
                and teacher_batch.get("lengths_20ms") is not None
                and any(
                    k in teacher_batch
                    for k in ("timing_log_probs_20ms", "timing_topk_ids_20ms", "timing_ids_20ms", "gem_p1_20ms")
                )
            )

            aux_losses: dict[str, torch.Tensor] = {}
            teacher_conf_20 = None
            if has_teacher_20ms:
                t_lens_20 = teacher_batch["lengths_20ms"].to(device=device, dtype=torch.long)
                ref_tensor = next(
                    teacher_batch[k]
                    for k in ("timing_ids_20ms", "timing_log_probs_20ms", "timing_topk_ids_20ms", "gem_p1_20ms")
                    if k in teacher_batch
                )
                idx_20 = align_20ms_indices_from_40ms_delays(
                    chosen_delays_40, T20, t_lens_20, int(ref_tensor.shape[1])
                )
                aux_losses = self._compute_soft_aux_20ms(outputs, teacher_batch, idx_20, eff_20_f)
                if "conf_p_20ms" in teacher_batch:
                    t_cnf = teacher_batch["conf_p_20ms"].to(device=device, dtype=torch.float32).gather(1, idx_20)
                    teacher_conf_20 = torch.where(eff_20_f > 0.5, t_cnf, torch.ones_like(t_cnf))
            elif targets_list is not None and scale > 0.0:
                t20_hard, _ = build_online_20ms_targets(
                    log_probs_40ms=log_probs,
                    lengths_40ms=lengths_40,
                    lengths_20ms=lengths_20,
                    targets_list=targets_list,
                    aux_list=aux_list,
                    max_T_20=T20,
                )
                cw_list = hard_phone_class_weights(outputs["timing_log_probs"].shape[-1], self.w.hard_phone_weight)
                aux_losses["timing"] = masked_ce_loss(
                    outputs["timing_log_probs"],
                    t20_hard["timing"],
                    class_weights=cw_list,
                    label_smoothing=self.w.timing_label_smoothing,
                    is_log_probs=True,
                )
                aux_losses["gem"] = masked_ce_loss(
                    outputs["gem"],
                    t20_hard["gem"],
                    class_weights=[1.0, self.w.gem_pos_weight],
                )
                aux_losses["boundary"] = focal_bce_with_logits(
                    outputs["boundary"],
                    t20_hard["boundary"],
                    t20_hard["valid_20"],
                    pos_weight=self.w.boundary_pos_weight,
                    gamma=self.w.boundary_focal_gamma,
                )
                for f in ("tafkheem", "ghunna", "qalqalah", "speech_state"):
                    if f in outputs:
                        aux_losses[f] = masked_ce_loss(outputs[f], t20_hard[f])
            else:
                # Zero-weight graph touch so DDP never reports unused head parameters
                for k in ("timing_log_probs", "gem", "boundary", "tafkheem", "ghunna", "qalqalah", "speech_state"):
                    if k in outputs:
                        total = total + outputs[k].sum() * 0.0

            # `conf` needs no alignment: supervise it on every batch from the post-augmentation target.
            if "conf" in outputs:
                if conf_20ms is not None:
                    post_aug = _fit_frames(conf_20ms.to(device=device, dtype=torch.float32), T20)
                else:
                    c_vals = conf_scalars if conf_scalars is not None else [0.90] * B
                    post_aug = torch.tensor(c_vals, device=device, dtype=torch.float32).unsqueeze(1).expand(B, T20)
                conf_tgt = post_aug * teacher_conf_20 if teacher_conf_20 is not None else post_aug
                aux_losses["conf"] = _soft_bce(outputs["conf"], conf_tgt, valid_20.float())

            aux_weight_map = {
                "timing": self.w.timing,
                "gem": self.w.gem,
                "boundary": self.w.boundary,
                "conf": self.w.conf,
                "tafkheem": self.w.tafkheem,
                "ghunna": self.w.ghunna,
                "qalqalah": self.w.qalqalah,
                "speech_state": self.w.speech_state,
            }
            for name, val in aux_losses.items():
                w_aux = aux_weight_map.get(name, 0.0)
                if w_aux > 0.0:
                    eff_scale = 1.0 if name == "conf" else scale
                    total = total + (eff_scale * w_aux) * val
                    metrics[f"aux_{name}"] = val.detach()

        # 6. Dual-Teacher Zero-Lag Causal `Tilawa-v2-full` Distillation (Phase 3 Lite)
        if causal_teacher_outputs is not None:
            ct = causal_teacher_outputs
            ct_lens_40 = ct["lengths_40ms"].to(device=device, dtype=torch.long)

            # 6a. Zero-lag same-chunk primary posterior KD
            if self.w.causal_kd_weight > 0.0 and "log_probs" in ct:
                c_post, _, c_idx_40 = bounded_monotonic_posterior_kd(
                    log_probs,
                    ct["log_probs"].detach(),
                    lengths_40,
                    ct_lens_40,
                    delays=(0,),
                    kd_mask=kd_mask_40,
                    temperature=self.w.kd_temperature,
                )
                total = total + self.w.causal_kd_weight * c_post
                metrics["causal_kd_post"] = c_post.detach()
            else:
                t_grid = torch.arange(T40, device=device, dtype=torch.long).unsqueeze(0)
                c_idx_40 = torch.minimum(t_grid, (ct_lens_40 - 1).clamp_min(0).unsqueeze(1))

            # 6b. Zero-lag `inter1` anti-canonicalization KD
            if (
                self.w.causal_inter1_kd_weight > 0.0
                and "inter1_log_probs" in outputs
                and "inter1_log_probs" in ct
            ):
                c_inter1, _, _ = bounded_monotonic_posterior_kd(
                    outputs["inter1_log_probs"].float(),
                    ct["inter1_log_probs"].detach(),
                    lengths_40,
                    ct_lens_40,
                    delays=(0,),
                    kd_mask=kd_mask_40,
                    temperature=self.w.kd_temperature,
                )
                total = total + self.w.causal_inter1_kd_weight * c_inter1
                metrics["causal_kd_inter1"] = c_inter1.detach()

            # 6c. Zero-lag intermediate representation KD (lite taps -> full taps)
            if (
                self.w.causal_hidden_kd_weight > 0.0
                and outputs.get("projected_causal_hidden")
                and ct.get("raw_hidden_taps")
            ):
                ct_taps = ct["raw_hidden_taps"]
                c_hid_terms = []
                for tap_idx, proj_h in outputs["projected_causal_hidden"].items():
                    if tap_idx in ct_taps:
                        c_hid_terms.append(
                            hidden_state_kd_loss(
                                proj_h,
                                ct_taps[tap_idx].detach(),
                                c_idx_40,
                                valid_40,
                                kd_mask=kd_mask_40,
                                cosine_weight=self.w.hidden_cosine_weight,
                                mse_weight=self.w.hidden_mse_weight,
                            )
                        )
                if c_hid_terms:
                    c_hid = sum(c_hid_terms) / len(c_hid_terms)
                    total = total + self.w.causal_hidden_kd_weight * c_hid
                    metrics["causal_kd_hidden"] = c_hid.detach()

            # 6d. Zero-lag 20 ms auxiliary head KD
            if self.w.causal_aux_kd_weight > 0.0 and "timing_log_probs" in outputs and "timing_log_probs" in ct:
                T20 = outputs["timing_log_probs"].shape[1]
                valid_20 = make_length_mask(lengths_20, T20)
                eff_20_f = (
                    (valid_20 & (expand_mask_40ms_to_20ms(kd_mask_40, T20) > 0.5)).float()
                    if kd_mask_40 is not None
                    else valid_20.float()
                )
                ct_T20 = ct["timing_log_probs"].shape[1]
                idx_20 = torch.arange(T20, device=device, dtype=torch.long).clamp_max(max(0, ct_T20 - 1))
                idx_20 = idx_20.unsqueeze(0).expand(B, T20)
                ct_soft: dict[str, torch.Tensor] = {
                    "timing_log_probs_20ms": ct["timing_log_probs"].detach(),
                }
                if "gem" in ct:
                    ct_soft["gem_p1_20ms"] = F.softmax(ct["gem"].detach().float(), dim=-1)[..., 1]
                if "boundary" in ct:
                    ct_soft["boundary_p_20ms"] = torch.sigmoid(ct["boundary"].detach().float())
                # No `conf`: v2 causal teachers learned it from clean-audio teacher targets (the v2 bug).
                for f in ("tafkheem", "ghunna", "qalqalah", "speech_state"):
                    if f in ct:
                        ct_soft[f"{f}_p_20ms"] = F.softmax(ct[f].detach().float(), dim=-1)

                c_aux_losses = self._compute_soft_aux_20ms(outputs, ct_soft, idx_20, eff_20_f)
                if c_aux_losses:
                    c_aux_mean = sum(c_aux_losses.values()) / len(c_aux_losses)
                    total = total + self.w.causal_aux_kd_weight * c_aux_mean
                    metrics["causal_kd_aux"] = c_aux_mean.detach()

        metrics["loss"] = total
        return metrics


# ---------------------------------------------------------------------------
# Checkpoint Initialization & Loading Helpers
# ---------------------------------------------------------------------------

LIBRISPEECH_M_INIT = (
    "Zengwei/icefall-asr-librispeech-streaming-zipformer-2023-05-17",
    "exp/pretrained.pt",
)


def load_encoder_weights_from_state_dict(
    model: TilawaV2Student,
    source_sd: dict[str, torch.Tensor],
    *,
    prefixes: tuple[str, ...] = ("encoder_embed.", "encoder."),
) -> dict[str, Any]:
    """Load encoder weights (`encoder_embed.*`, `encoder.*`) cleanly into `TilawaV2Student`."""
    filtered = {k: v for k, v in source_sd.items() if k.startswith(prefixes)}
    res = model.load_state_dict(filtered, strict=False)
    return {
        "loaded_keys": len(filtered),
        "missing_keys_count": len(res.missing_keys),
        "unexpected_keys": list(res.unexpected_keys),
    }


def load_student_checkpoint(
    ckpt_path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    strict: bool = False,
) -> tuple[TilawaV2Student, dict[str, Any]]:
    """Instantiate `TilawaV2Student` from a saved Phase 2 / Phase 3 checkpoint."""
    ck = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    cfg = StudentConfig.from_dict(ck["student_config"])
    model = TilawaV2Student(cfg)
    model.load_state_dict(ck["model"], strict=strict)
    return model, ck


def build_kd_mask_from_seam_spans_ms(
    T_40: int,
    seam_spans_ms: list[tuple[float, float]] | list[list[float]] | None,
    *,
    margin_ms: float = 80.0,
) -> np.ndarray:
    """Build a `[T_40]` float32 KD mask (`1.0` keep, `0.0` mask over edited E3++ seams)."""
    mask = np.ones(T_40, dtype=np.float32)
    if not seam_spans_ms:
        return mask
    for span in seam_spans_ms:
        if len(span) < 2:
            continue
        s_ms, e_ms = float(span[0]) - margin_ms, float(span[1]) + margin_ms
        s_f = max(0, int(math.floor(s_ms / 40.0)))
        e_f = min(T_40, int(math.ceil(e_ms / 40.0)))
        if e_f > s_f:
            mask[s_f:e_f] = 0.0
    return mask
