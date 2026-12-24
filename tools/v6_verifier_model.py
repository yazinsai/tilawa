"""Clean-room TilawaV6Verifier: Unified Bidirectional Conformer Local Acoustic Verifier (20 ms / 50 Hz).

Provenance (`V6-008`, `V6-009` in `.scratch/v6/provenance.md`):
- Backbone: Bidirectional Conformer (Gulati et al. 2020, Interspeech), ~9.2M params, <= 10-12 MB int8 ONNX.
- Input: 82-dim streaming speech-only running CMVN features (`tools/v6_features.py`), [B, T_10, 82].
- Subsampling: 2x temporal Conv2d frontend (10 ms -> 20 ms / 50 Hz) with zero-padding symmetry so
  `T_20 = (T_10 + 1) // 2` (exact 20 ms frame alignment).
- Clean-room Output Heads (3 heads ONLY — zero legacy names):
    1. `verifier_phonemes`: [B, T_20, V]   log-softmax over `tilawa-hafs-v6-{40,45}`
    2. `verifier_holds`:    [B, T_20, 3]   3 independent overlapping sigmoid logits:
                                           [geminated, nasal_hold, vowel_elongated]
    3. `verifier_quality`:  [B, T_20, 1]   physical speech/channel quality logit (independent of text!)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from v6_features import VERIFIER_FEAT_DIM


@dataclass
class VerifierConfig:
    vocab_size: int = 45
    inventory_id: str = "tilawa-hafs-v6-45"
    in_dim: int = VERIFIER_FEAT_DIM  # 82
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 8
    ff_mult: int = 4
    conv_kernel: int = 15
    dropout: float = 0.1
    hidden_kd_dim: int = 0  # >0 only during training if Pilot 1C proves hidden KD helps; discarded at export


class Conv2xSubsampling(nn.Module):
    """Exact 2x temporal downsampling (10 ms -> 20 ms) + 4x frequency reduction."""

    def __init__(self, in_dim: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=(2, 2), padding=(1, 1))
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=(1, 2), padding=(1, 1))
        self.norm1 = nn.BatchNorm2d(64)
        self.norm2 = nn.BatchNorm2d(128)
        f_out = math.ceil(math.ceil(in_dim / 2) / 2)
        self.proj = nn.Linear(128 * f_out, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T_10, 82]
        h = x.unsqueeze(1)  # [B, 1, T_10, 82]
        h = F.silu(self.norm1(self.conv1(h)))
        h = F.silu(self.norm2(self.conv2(h)))
        b, c, t, f = h.shape
        h = h.transpose(1, 2).reshape(b, -1, c * f)
        h = self.drop(self.proj(h))
        out_len = (lengths + 1) // 2
        return h, out_len


class FeedForwardModule(nn.Module):
    def __init__(self, d_model: int, ff_mult: int, dropout: float) -> None:
        super().__init__()
        hidden = d_model * ff_mult
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(F.silu(self.fc1(self.norm(x))))))


class ConformerConvModule(nn.Module):
    """Bidirectional depthwise-separable GLU convolution (Gulati et al. 2020)."""

    def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        assert kernel_size % 2 == 1
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D], pad_mask: [B, T] (True = padded)
        if torch.onnx.is_in_onnx_export():
            # Express 1x1 pointwise convolutions as MatMul/Linear so dynamic MatMul int8 quantization
            # compresses them (~6.3 MB saved) with exact FP32 mathematical equivalence.
            h = self.norm(x)
            h = F.glu(F.linear(h, self.pw1.weight.squeeze(-1), self.pw1.bias), dim=-1)
            h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0).transpose(1, 2)
            h = F.silu(self.bn(self.dw(h))).transpose(1, 2)
            h = self.drop(F.linear(h, self.pw2.weight.squeeze(-1), self.pw2.bias))
            return h.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        h = self.norm(x).transpose(1, 2)  # [B, D, T]
        h = F.glu(self.pw1(h), dim=1)
        h = h.masked_fill(pad_mask.unsqueeze(1), 0.0)
        h = F.silu(self.bn(self.dw(h)))
        h = self.drop(self.pw2(h)).transpose(1, 2)
        return h.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class SinusoidalPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048) -> None:
        super().__init__()
        self.d_model = d_model
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.register_buffer("div", div, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.onnx.is_in_onnx_export():
            # Compute sinusoidal PE on the fly in ONNX (~0 bytes vs 2.1 MB static table) for any T.
            pos = torch.arange(x.size(1), device=x.device, dtype=x.dtype).unsqueeze(1)
            ang = pos * self.div.unsqueeze(0)
            pe = torch.stack((torch.sin(ang), torch.cos(ang)), dim=-1).reshape(1, -1, self.d_model)
            return x + pe
        return x + self.pe[:, : x.size(1)]


class ConformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.ff1 = FeedForwardModule(d_model, ff_mult, dropout)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = ConformerConvModule(d_model, kernel_size, dropout)
        self.ff2 = FeedForwardModule(d_model, ff_mult, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(x)
        h = self.attn_norm(x)
        if torch.onnx.is_in_onnx_export():
            # Explicit dynamic-shape MHA using the exact same self.attn weights so ONNX never
            # bakes a static trace sequence length into Reshape nodes.
            qkv = F.linear(h, self.attn.in_proj_weight, self.attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            n_h = self.attn.num_heads
            d_h = self.attn.embed_dim // n_h
            b_sz = h.shape[0]
            q = q.reshape(b_sz, -1, n_h, d_h).transpose(1, 2)
            k = k.reshape(b_sz, -1, n_h, d_h).transpose(1, 2)
            v = v.reshape(b_sz, -1, n_h, d_h).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_h)
            scores = scores.masked_fill(pad_mask.unsqueeze(1).unsqueeze(2), -1e4)
            attn_w = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(attn_w, v).transpose(1, 2).reshape(b_sz, -1, n_h * d_h)
            attn_out = self.attn.out_proj(ctx)
        else:
            attn_out, _ = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
        x = x + self.attn_drop(attn_out)
        x = x + self.conv(x, pad_mask)
        x = x + 0.5 * self.ff2(x)
        return self.final_norm(x)


class TilawaV6Verifier(nn.Module):
    """Unified local acoustic verifier (pronunciation + memorization rescue) at 20 ms / 50 Hz."""

    def __init__(self, cfg: VerifierConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.sub = Conv2xSubsampling(min(cfg.in_dim, VERIFIER_FEAT_DIM), cfg.d_model, cfg.dropout)
        # Optional channel-82 target-span context mask embedding (`in_dim == 83`: 1.0 = target word/gap, 0.0 = flanking context)
        self.span_emb = nn.Linear(1, cfg.d_model) if cfg.in_dim > VERIFIER_FEAT_DIM else None
        self.pos = SinusoidalPosEnc(cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(cfg.d_model, cfg.n_heads, cfg.ff_mult, cfg.conv_kernel, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        # Clean-room 3-head output schema (V6-008)
        self.head_phonemes = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.head_holds = nn.Linear(cfg.d_model, 3)  # [geminated, nasal_hold, vowel_elongated]
        self.head_quality = nn.Linear(cfg.d_model, 1)  # physical channel quality
        # Optional training-only hidden KD projector (discarded at ONNX export)
        self.kd_proj = nn.Linear(cfg.d_model, cfg.hidden_kd_dim) if cfg.hidden_kd_dim > 0 else None

    def forward(
        self,
        feats_82: torch.Tensor,
        lengths_10ms: torch.Tensor,
        *,
        return_hidden: bool = False,
    ) -> dict[str, torch.Tensor]:
        h, out_len = self.sub(feats_82[:, :, :VERIFIER_FEAT_DIM], lengths_10ms)
        if self.span_emb is not None and feats_82.size(-1) > VERIFIER_FEAT_DIM:
            # Downsample target-span mask 2x (10 ms -> 20 ms) matching Conv2xSubsampling stride 2
            m20 = feats_82[:, ::2, VERIFIER_FEAT_DIM : VERIFIER_FEAT_DIM + 1][:, : h.size(1)]
            h = h + self.span_emb(m20)
        h = self.pos(h)
        t20 = h.size(1)
        pad_mask = torch.arange(t20, device=h.device).unsqueeze(0) >= out_len.unsqueeze(1)
        mid_idx = len(self.blocks) // 2 - 1
        mid_h = None
        for i, blk in enumerate(self.blocks):
            h = blk(h, pad_mask)
            if i == mid_idx:
                mid_h = h

        out: dict[str, torch.Tensor] = {
            "verifier_phonemes": F.log_softmax(self.head_phonemes(h), dim=-1),
            "verifier_holds": self.head_holds(h),      # logits -> sigmoid at eval/export
            "verifier_quality": self.head_quality(h),  # logits -> sigmoid at eval/export
            "lengths_20ms": out_len,
        }
        if return_hidden and self.kd_proj is not None and mid_h is not None:
            out["kd_hidden"] = self.kd_proj(mid_h)
        return out

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def export_metadata(self, training_sources: list[dict[str, str]] | None = None) -> dict[str, Any]:
        return {
            "schema": "tilawa.v6.verifier/1",
            "inventory": self.cfg.inventory_id,
            "vocab_size": self.cfg.vocab_size,
            "in_dim": self.cfg.in_dim,
            "frame_ms": 20,
            "heads": {
                "verifier_phonemes": ["B", "T_20", self.cfg.vocab_size],
                "verifier_holds": ["B", "T_20", 3],
                "verifier_quality": ["B", "T_20", 1],
            },
            "holds_channels": ["geminated", "nasal_hold", "vowel_elongated"],
            "trainingSources": training_sources or [],
            "config": asdict(self.cfg),
        }


class TilawaV6VerifierExport(nn.Module):
    """ONNX export wrapper emitting clean-room probabilities/log-probs (zero training-only projectors)."""

    def __init__(self, model: TilawaV6Verifier) -> None:
        super().__init__()
        self.model = model

    def forward(self, feats_82: torch.Tensor, lengths_10ms: torch.Tensor):
        out = self.model(feats_82, lengths_10ms, return_hidden=False)
        return (
            out["verifier_phonemes"],
            torch.sigmoid(out["verifier_holds"]),
            torch.sigmoid(out["verifier_quality"]),
            out["lengths_20ms"],
        )
