"""Clean-room TilawaV6Stream: 4-Head Streaming Zipformer2 with Overlapped Lookahead (`c16_l128_r8`).

Provenance (`V6-005`, `V6-006`, `V6-007`, `V6-011` in `.scratch/v6/provenance.md`):
- Backbone: Apache-2.0 k2-fsa `icefall` Zipformer2 (Yao et al. 2024, ICLR; pinned commit
  `3f848bb6d0acc970c9b294a30ca0a04a7c9c78d1`), configured with `chunk=16` (320 ms hop),
  `left=128` (2.56 s), and `right=8` (160 ms overlapped lookahead at 20 ms).
- Clean-room Output Heads (4 heads ONLY — zero legacy head names/shapes):
    1. `stream_phonemes`: [B, T_40, V]  log-softmax @ 40 ms / 25 Hz (`tilawa-hafs-v6-{40,45}`)
    2. `vad_probs`:       [B, T_20, 3]  log-softmax @ 20 ms / 50 Hz (`[pause, recitation, non_speech]`)
    3. `prosody_holds`:   [B, T_20, 3]  3 independent overlapping sigmoid logits @ 20 ms / 50 Hz:
                                        `[geminated, nasal_hold, vowel_elongated]`
    4. `signal_quality`:  [B, T_40, 2]  physical channel quality @ 40 ms / 25 Hz:
                                        `[snr_norm, clean_channel_prob]` (strictly text-independent!)
- Zero early-layer `inter1_log_probs` head (delegated to `TilawaV6Verifier`).
- Optional training-only hidden KD projector (for Pilot 1C A/B; discarded at ONNX export).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from _icefall_zipformer import make_pad_mask
from _icefall_zipformer.subsampling import Conv2dSubsampling
from _icefall_zipformer.scaling import convert_num_channels as _convert_num_channels
from _icefall_zipformer.zipformer import Zipformer2

STREAMING_PAD = 13  # Conv2dSubsampling exact padding for streaming chunks at 10 ms


@dataclass
class StreamConfig:
    tier: str = "full"  # "full" | "full62" | "lite" | "pilot" | "tiny"
    vocab_size: int = 45
    inventory_id: str = "tilawa-hafs-v6-45"
    feature_dim: int = 80
    chunk_size: int = 16
    left_context_frames: int = 128
    right_context_frames: int = 0  # Pure causal chunked Zipformer2 (0.000002 bit-exact train/stream parity!)
    chunk_sizes_train: tuple[int, ...] = (16, 16, 24, 32)
    left_contexts_train: tuple[int, ...] = (64, 128, 192)
    dropout: float = 0.1
    hidden_kd_spec: dict[int, int] = field(default_factory=dict)  # e.g. {12: 192, 18: 192}

    def arch(self) -> dict[str, tuple[int, ...]]:
        if self.tier == "full":
            return dict(
                num_encoder_layers=(2, 2, 3, 4, 3, 2),
                downsampling_factor=(1, 2, 4, 8, 4, 2),
                feedforward_dim=(512, 768, 1024, 1536, 1024, 768),
                num_heads=(4, 4, 4, 8, 4, 4),
                encoder_dim=(192, 256, 384, 512, 384, 256),
                query_head_dim=(32, 32, 32, 32, 32, 32),
                value_head_dim=(12, 12, 12, 12, 12, 12),
                pos_head_dim=(4, 4, 4, 4, 4, 4),
                pos_dim=48,
                encoder_unmasked_dim=(192, 192, 256, 256, 256, 192),
                cnn_module_kernel=(31, 31, 15, 15, 15, 31),
            )
        if self.tier == "full62":
            return dict(
                num_encoder_layers=(2, 2, 3, 4, 3, 2),
                downsampling_factor=(1, 2, 4, 8, 4, 2),
                feedforward_dim=(512, 768, 832, 1280, 832, 768),
                num_heads=(4, 4, 4, 8, 4, 4),
                encoder_dim=(192, 256, 384, 512, 384, 256),
                query_head_dim=(32, 32, 32, 32, 32, 32),
                value_head_dim=(12, 12, 12, 12, 12, 12),
                pos_head_dim=(4, 4, 4, 4, 4, 4),
                pos_dim=48,
                encoder_unmasked_dim=(192, 192, 256, 256, 256, 192),
                cnn_module_kernel=(31, 31, 15, 15, 15, 31),
            )
        if self.tier in ("lite", "pilot"):
            return dict(
                num_encoder_layers=(2, 2, 2, 3, 2, 2),
                downsampling_factor=(1, 2, 4, 8, 4, 2),
                feedforward_dim=(384, 512, 768, 1024, 768, 512),
                num_heads=(4, 4, 4, 8, 4, 4),
                encoder_dim=(160, 192, 256, 320, 256, 192),
                query_head_dim=(24, 24, 24, 24, 24, 24),
                value_head_dim=(12, 12, 12, 12, 12, 12),
                pos_head_dim=(4, 4, 4, 4, 4, 4),
                pos_dim=48,
                encoder_unmasked_dim=(160, 160, 192, 192, 192, 160),
                cnn_module_kernel=(31, 31, 15, 15, 15, 31),
            )
        if self.tier == "tiny":
            return dict(
                num_encoder_layers=(1, 1, 1, 1, 1, 1),
                downsampling_factor=(1, 2, 4, 8, 4, 2),
                feedforward_dim=(64, 64, 64, 64, 64, 64),
                num_heads=(2, 2, 2, 2, 2, 2),
                encoder_dim=(32, 32, 32, 32, 32, 32),
                query_head_dim=(8, 8, 8, 8, 8, 8),
                value_head_dim=(8, 8, 8, 8, 8, 8),
                pos_head_dim=(4, 4, 4, 4, 4, 4),
                pos_dim=16,
                encoder_unmasked_dim=(32, 32, 32, 32, 32, 32),
                cnn_module_kernel=(7, 7, 7, 7, 7, 7),
            )
        raise ValueError(f"Unknown tier {self.tier!r}")


def safe_left_context_chunks(
    chunk_size: int,
    left_context_frames: int,
    cnn_module_kernel: tuple[int, ...],
    downsampling_factor: tuple[int, ...],
) -> int:
    if chunk_size <= 0 or left_context_frames < 0:
        return -1
    min_left = max((k // 2) * d for k, d in zip(cnn_module_kernel, downsampling_factor))
    eff_left = max(int(left_context_frames), min_left)
    return max(1, math.ceil(eff_left / chunk_size))


def _streaming_embed_commit(
    encoder_embed: nn.Module,
    x: torch.Tensor,
    cached_left_pad: torch.Tensor,
    commit_20: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    xc = encoder_embed.conv(x.unsqueeze(1))
    cn = encoder_embed.convnext
    pad_t = int(cn.padding[0])
    t_out = xc.size(2) - pad_t
    bypass = xc[:, :, :t_out, :]
    x_cat = torch.cat([cached_left_pad, xc], dim=2)
    new_pad = x_cat[:, :, commit_20 : commit_20 + pad_t, :]
    y = F.conv2d(
        x_cat,
        weight=cn.depthwise_conv.weight,
        bias=cn.depthwise_conv.bias,
        padding=(0, int(cn.padding[1])),
        groups=cn.depthwise_conv.groups,
    )
    y = cn.pointwise_conv2(cn.activation(cn.hidden_balancer(cn.pointwise_conv1(y))))
    y = bypass + y
    b, c, t, f = y.size()
    y = encoder_embed.out_norm(encoder_embed.out(y.transpose(1, 2).reshape(b, t, c * f)))
    return y, new_pad


def _streaming_conv_commit(
    conv_mod: nn.Module,
    src: torch.Tensor,
    cache: torch.Tensor,
    src_key_padding_mask: torch.Tensor,
    commit_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = conv_mod.in_proj(src)
    x, s = x.chunk(2, dim=2)
    x = (x * conv_mod.sigmoid(s)).permute(1, 2, 0)
    if src_key_padding_mask is not None:
        x = x.masked_fill(src_key_padding_mask.to(torch.bool).unsqueeze(1).expand_as(x), 0.0)
    dw = conv_mod.depthwise_conv
    left_pad = dw.kernel_size // 2
    seq_len = x.size(2)
    x_cat = torch.cat([cache, x], dim=2)
    new_cache = x_cat[..., commit_len : commit_len + left_pad]
    x_causal = dw.causal_conv(x_cat)
    x_chunk = dw.chunkwise_conv(x_cat[..., left_pad:]) * dw._get_chunk_scale(chunk_size=seq_len)
    return conv_mod.out_proj((x_chunk + x_causal).permute(2, 0, 1)), new_cache


def _trim_attn_cache(
    old: torch.Tensor, full_new: torch.Tensor, commit_len: int, right_len: int, dim: int = 0
) -> torch.Tensor:
    if right_len <= 0:
        return full_new
    total_len = commit_len + right_len
    if dim == 0:
        return torch.cat([old[commit_len:], full_new[-total_len:-right_len]], dim=0)
    return torch.cat([old[:, :, commit_len:, :], full_new[:, :, -total_len:-right_len, :]], dim=2)


def _streaming_layer_commit(
    layer: nn.Module,
    src: torch.Tensor,
    pos_emb: torch.Tensor,
    states: list[torch.Tensor],
    left_context_len: int,
    src_key_padding_mask: torch.Tensor,
    commit_len: int,
    right_len: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    cached_key, cached_nonlin, cached_val1, cached_val2, cached_conv1, cached_conv2 = states
    src_orig = src
    attn_weights, full_key = layer.self_attn_weights.streaming_forward(
        src, pos_emb=pos_emb, cached_key=cached_key,
        left_context_len=left_context_len, key_padding_mask=src_key_padding_mask,
    )
    new_key = _trim_attn_cache(cached_key, full_key, commit_len, right_len, dim=0)
    src = src + layer.feed_forward1(src)
    na, full_nonlin = layer.nonlin_attention.streaming_forward(
        src, attn_weights[0:1], cached_x=cached_nonlin, left_context_len=left_context_len,
    )
    new_nonlin = _trim_attn_cache(cached_nonlin, full_nonlin, commit_len, right_len, dim=2)
    src = src + na
    sa1, full_val1 = layer.self_attn1.streaming_forward(
        src, attn_weights=attn_weights, cached_val=cached_val1, left_context_len=left_context_len,
    )
    new_val1 = _trim_attn_cache(cached_val1, full_val1, commit_len, right_len, dim=0)
    src = src + sa1
    c1, new_conv1 = _streaming_conv_commit(
        layer.conv_module1, src, cached_conv1, src_key_padding_mask[:, left_context_len:], commit_len,
    )
    src = src + c1
    src = src + layer.feed_forward2(src)
    src = layer.bypass_mid(src_orig, src)
    sa2, full_val2 = layer.self_attn2.streaming_forward(
        src, attn_weights=attn_weights, cached_val=cached_val2, left_context_len=left_context_len,
    )
    new_val2 = _trim_attn_cache(cached_val2, full_val2, commit_len, right_len, dim=0)
    src = src + sa2
    c2, new_conv2 = _streaming_conv_commit(
        layer.conv_module2, src, cached_conv2, src_key_padding_mask[:, left_context_len:], commit_len,
    )
    src = src + c2
    src = src + layer.feed_forward3(src)
    src = layer.bypass(src_orig, layer.norm(src))
    return src, [new_key, new_nonlin, new_val1, new_val2, new_conv1, new_conv2]


def _streaming_stack_commit(
    module: nn.Module,
    src: torch.Tensor,
    states: list[torch.Tensor],
    left_context_len: int,
    src_key_padding_mask: torch.Tensor,
    commit_len: int,
    right_len: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    if hasattr(module, "downsample"):
        src_orig = src
        src_ds = module.downsample(src)
        enc = module.encoder
        pos_emb = enc.encoder_pos(src_ds, left_context_len)
        new_states: list[torch.Tensor] = []
        for idx, layer in enumerate(enc.layers):
            src_ds, ls = _streaming_layer_commit(
                layer, src_ds, pos_emb, states[idx * 6 : (idx + 1) * 6],
                left_context_len, src_key_padding_mask, commit_len, right_len,
            )
            new_states.extend(ls)
        up = module.upsample(src_ds)[: src_orig.shape[0]]
        return module.out_combiner(src_orig, up), new_states

    pos_emb = module.encoder_pos(src, left_context_len)
    new_states = []
    for idx, layer in enumerate(module.layers):
        src, ls = _streaming_layer_commit(
            layer, src, pos_emb, states[idx * 6 : (idx + 1) * 6],
            left_context_len, src_key_padding_mask, commit_len, right_len,
        )
        new_states.extend(ls)
    return src, new_states


class TilawaV6Stream(nn.Module):
    """Clean-room 4-head streaming Zipformer2 acoustic model (`c16_l128_r8`)."""

    def __init__(self, cfg: StreamConfig) -> None:
        super().__init__()
        self.cfg = cfg
        a = cfg.arch()
        self.downsampling_factor = a["downsampling_factor"]
        self.cnn_module_kernel = a["cnn_module_kernel"]
        self.encoder_dim = a["encoder_dim"]
        self.full_dim = max(self.encoder_dim)

        self.encoder_embed = Conv2dSubsampling(
            in_channels=cfg.feature_dim,
            out_channels=self.encoder_dim[0],
            dropout=cfg.dropout,
        )
        self.encoder = Zipformer2(
            output_downsampling_factor=2,
            downsampling_factor=self.downsampling_factor,
            encoder_dim=self.encoder_dim,
            num_encoder_layers=a["num_encoder_layers"],
            encoder_unmasked_dim=a["encoder_unmasked_dim"],
            query_head_dim=a["query_head_dim"],
            pos_head_dim=a["pos_head_dim"],
            value_head_dim=a["value_head_dim"],
            pos_dim=a["pos_dim"],
            num_heads=a["num_heads"],
            feedforward_dim=a["feedforward_dim"],
            cnn_module_kernel=self.cnn_module_kernel,
            dropout=cfg.dropout,
            causal=True,
            chunk_size=cfg.chunk_sizes_train,
            left_context_frames=cfg.left_contexts_train,
        )

        # Clean-room 4 output heads ONLY (`V6-006`)
        self.norm_40 = nn.LayerNorm(self.full_dim)
        self.norm_20 = nn.LayerNorm(self.full_dim)
        self.head_drop = nn.Dropout(cfg.dropout)

        self.head_stream_phonemes = nn.Linear(self.full_dim, cfg.vocab_size)
        self.head_vad_probs = nn.Linear(self.full_dim, 3)         # [pause, recitation, non_speech]
        self.head_prosody_holds = nn.Linear(self.full_dim, 3)     # [geminated, nasal_hold, vowel_elongated]
        self.head_signal_quality = nn.Linear(self.full_dim, 2)    # [snr_norm, clean_channel_prob]

        # Training-only hidden KD projectors (for Pilot 1C; discarded at ONNX export)
        self.hidden_kd_projs = nn.ModuleDict()
        for layer_k, out_dim in sorted(cfg.hidden_kd_spec.items()):
            self.hidden_kd_projs[str(layer_k)] = nn.Sequential(
                nn.LayerNorm(self.full_dim),
                nn.Linear(self.full_dim, int(out_dim)),
            )

        self._chunk_override: tuple[int, int] | None = None

    def set_streaming_eval(self, chunk: int | None = None, left: int | None = None) -> None:
        c = self.cfg.chunk_size if chunk is None else int(chunk)
        l = self.cfg.left_context_frames if left is None else int(left)
        self.encoder.chunk_size = (c,)
        self.encoder.left_context_frames = (l,)
        lc = safe_left_context_chunks(c, l, self.cnn_module_kernel, self.downsampling_factor)
        self._chunk_override = (c, lc)

    def _compute_heads(self, h_40_tbc: torch.Tensor, h_20_tbc: torch.Tensor) -> dict[str, torch.Tensor]:
        # Convert [T, B, D] -> [B, T, D]
        h40 = self.head_drop(self.norm_40(h_40_tbc.transpose(0, 1)))
        h20 = self.head_drop(self.norm_20(h_20_tbc.transpose(0, 1)))
        return {
            "stream_phonemes": F.log_softmax(self.head_stream_phonemes(h40), dim=-1),
            "vad_probs": F.log_softmax(self.head_vad_probs(h20), dim=-1),
            "prosody_holds": self.head_prosody_holds(h20),       # sigmoid logits
            "signal_quality": self.head_signal_quality(h40),     # sigmoid logits
        }

    def forward(
        self,
        fbank: torch.Tensor,
        lengths_10ms: torch.Tensor,
        *,
        chunk_size: int | None = None,
        left_context_frames: int | None = None,
        return_hidden: bool = False,
    ) -> dict[str, torch.Tensor]:
        x, x_lens = self.encoder_embed(fbank, lengths_10ms)
        x = x.permute(1, 0, 2)  # [T_20, B, D_0]
        src_key_padding_mask = make_pad_mask(x_lens, max_len=x.size(0))

        if chunk_size is not None:
            cs = int(chunk_size)
            lc = safe_left_context_chunks(
                cs,
                int(left_context_frames) if left_context_frames is not None else self.cfg.left_context_frames,
                self.cnn_module_kernel,
                self.downsampling_factor,
            )
        elif self._chunk_override is not None:
            cs, lc = self._chunk_override
        else:
            cs = int(random.choice(self.cfg.chunk_sizes_train))
            lf = int(random.choice(self.cfg.left_contexts_train)) if cs > 0 else -1
            lc = safe_left_context_chunks(cs, lf, self.cnn_module_kernel, self.downsampling_factor)

        # Build exact causal chunked attention mask whenever cs > 0 (even when r == 0!).
        attn_mask = None
        r = int(self.cfg.right_context_frames)
        if cs > 0:
            seq_len = x.shape[0]
            t = torch.arange(seq_len, dtype=torch.int32, device=x.device)
            tgt_c = (t // cs).unsqueeze(-1)
            src_t = t.unsqueeze(0)
            hi = (tgt_c + 1) * cs + r
            if lc >= 0:
                lo = (tgt_c - lc) * cs
                attn_mask = (src_t < lo) | (src_t >= hi)
            else:
                attn_mask = src_t >= hi

        outputs: list[torch.Tensor] = []
        enc_x = x
        for i, module in enumerate(self.encoder.encoders):
            ds = self.downsampling_factor[i]
            over_r = (r // ds) if (cs > 0 and r > 0) else 0
            for sub_m in module.modules():
                if hasattr(sub_m, "chunkwise_conv_scale"):
                    sub_m._overlapped_right = over_r
            enc_x = _convert_num_channels(enc_x, self.encoder_dim[i])
            enc_x = module(
                enc_x,
                chunk_size=cs,
                feature_mask=1.0,
                attn_mask=attn_mask,
                src_key_padding_mask=src_key_padding_mask[..., ::ds],
            )
            outputs.append(enc_x)

        h_20_tbc = self.encoder._get_full_dim_output(outputs)
        h_40_tbc = self.encoder.downsample_output(h_20_tbc)
        out = self._compute_heads(h_40_tbc, h_20_tbc)
        out["lengths_20ms"] = x_lens
        out["lengths_40ms"] = (x_lens + 1) // 2
        if return_hidden and len(self.hidden_kd_projs) > 0:
            h40_btd = h_40_tbc.transpose(0, 1)
            out["kd_hidden"] = {k: proj(h40_btd) for k, proj in self.hidden_kd_projs.items()}
        return out

    def get_init_states(self, batch_size: int = 1, left: int | None = None, device: torch.device | str = "cpu") -> list[torch.Tensor]:
        l = self.cfg.left_context_frames if left is None else int(left)
        self.set_streaming_eval(left=l)
        enc_states = self.encoder.get_init_states(batch_size=batch_size, device=device)
        pad_t = int(self.encoder_embed.convnext.padding[0])
        c_sub = int(self.encoder_embed.convnext.depthwise_conv.in_channels)
        f_sub = (((self.cfg.feature_dim - 1) // 2) - 1) // 2
        embed_pad = torch.zeros(batch_size, c_sub, pad_t, f_sub, device=device)
        processed = torch.zeros(batch_size, dtype=torch.int64, device=device)
        return list(enc_states) + [embed_pad, processed]

    def streaming_step(
        self,
        x: torch.Tensor,
        states: list[torch.Tensor],
        *,
        chunk: int | None = None,
        left: int | None = None,
        right: int | None = None,
    ) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
        c = self.cfg.chunk_size if chunk is None else int(chunk)
        l = self.cfg.left_context_frames if left is None else int(left)
        r = self.cfg.right_context_frames if right is None else int(right)
        win_20 = c + r
        batch_size = x.size(0)
        processed = states[-1]

        x_embed, new_pad = _streaming_embed_commit(self.encoder_embed, x, states[-2], commit_20=c)
        mask = (processed.unsqueeze(1) <= torch.arange(l, device=x.device).expand(batch_size, l)).to(torch.int32).flip(1)
        mask = torch.cat([mask, torch.zeros(batch_size, win_20, dtype=torch.int32, device=x.device)], dim=1)

        enc_x = x_embed.permute(1, 0, 2)
        enc_states = states[:-2]
        stack_outputs: list[torch.Tensor] = []
        new_enc_states: list[torch.Tensor] = []
        layer_offset = 0
        for i, module in enumerate(self.encoder.encoders):
            n_l = module.num_layers
            ds = self.downsampling_factor[i]
            enc_x = _convert_num_channels(enc_x, self.encoder_dim[i])
            enc_x, ls = _streaming_stack_commit(
                module,
                enc_x,
                states=enc_states[layer_offset * 6 : (layer_offset + n_l) * 6],
                left_context_len=l // ds,
                src_key_padding_mask=mask[..., ::ds],
                commit_len=c // ds,
                right_len=r // ds,
            )
            layer_offset += n_l
            stack_outputs.append(enc_x)
            new_enc_states.extend(ls)

        trimmed = [s[:c] for s in stack_outputs]
        h_20_tbc = self.encoder._get_full_dim_output(trimmed)
        h_40_tbc = self.encoder.downsample_output(h_20_tbc)
        heads = self._compute_heads(h_40_tbc, h_20_tbc)
        new_states = new_enc_states + [new_pad, processed + c]
        return heads, new_states

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def export_metadata(self, training_sources: list[dict[str, str]] | None = None) -> dict[str, Any]:
        return {
            "schema": "tilawa.v6.stream/1",
            "inventory": self.cfg.inventory_id,
            "vocab_size": self.cfg.vocab_size,
            "tier": self.cfg.tier,
            "chunk_size": self.cfg.chunk_size,
            "left_context_frames": self.cfg.left_context_frames,
            "right_context_frames": self.cfg.right_context_frames,
            "heads": {
                "stream_phonemes": ["B", "T_40", self.cfg.vocab_size],
                "vad_probs": ["B", "T_20", 3],
                "prosody_holds": ["B", "T_20", 3],
                "signal_quality": ["B", "T_40", 2],
            },
            "vad_classes": ["pause", "recitation", "non_speech"],
            "holds_channels": ["geminated", "nasal_hold", "vowel_elongated"],
            "quality_channels": ["snr_norm", "clean_channel_prob"],
            "trainingSources": training_sources or [],
            "config": asdict(self.cfg),
        }


def fastemit_ctc_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    *,
    blank: int = 0,
    fastemit_lambda: float = 0.004,
) -> torch.Tensor:
    """Clean-room CTC loss with FastEmit emission-delay regularization (`V6-011`)."""
    # log_probs: [B, T, V] -> [T, B, V]
    lp_tbv = log_probs.transpose(0, 1)
    ctc = F.ctc_loss(
        lp_tbv, targets, input_lengths, target_lengths, blank=blank, reduction="mean", zero_infinity=True
    )
    if fastemit_lambda <= 0.0:
        return ctc
    # Encourage earlier non-blank probability mass along valid frames without biasing blank identity.
    B, T, _ = log_probs.shape
    mask = (torch.arange(T, device=log_probs.device).unsqueeze(0) < input_lengths.unsqueeze(1)).float()
    non_blank_lp = torch.log1p(-torch.clamp(log_probs[..., blank].exp(), max=1.0 - 1e-6))
    # Weight slightly toward earlier non-blank emission (standard CTC FastEmit surrogate)
    t_weight = (torch.arange(T, device=log_probs.device, dtype=log_probs.dtype) / max(1, T)).unsqueeze(0)
    delay_pen = -(non_blank_lp * (1.0 - 0.5 * t_weight) * mask).sum() / mask.sum().clamp_min(1.0)
    return ctc + fastemit_lambda * delay_pen


def load_pruned_stream_state(model: TilawaV6Stream, src_state: dict[str, torch.Tensor]) -> dict[str, int]:
    """Load weights from a wider-FFN clean-room checkpoint into `model` by L2-importance FFN pruning.

    Copies every matching-shape tensor verbatim and prunes ONLY `feed_forward{1,2,3}` hidden channels
    using product of incoming/outgoing L2 norms (`||in_proj[j]|| * ||out_proj[:, j]||`). Fails closed
    on any non-FFN shape mismatch or missing key.
    """
    dst_state = model.state_dict()
    clean_src = {k: v for k, v in src_state.items() if not k.startswith("hidden_kd_projs.")}
    new_state: dict[str, torch.Tensor] = {}
    pruned_blocks = 0
    pruned_channels = 0
    exact_keys = 0

    ff_indices: dict[str, torch.Tensor] = {}
    for k, dst_t in dst_state.items():
        if k not in clean_src:
            if k.startswith("hidden_kd_projs."):
                new_state[k] = dst_t
                continue
            raise RuntimeError(f"Fail-closed FFN prune: missing key {k!r} in source checkpoint")
        src_t = clean_src[k]
        if tuple(src_t.shape) == tuple(dst_t.shape):
            new_state[k] = src_t
            exact_keys += 1
            continue
        if ".feed_forward" in k and k.endswith(".in_proj.weight") and src_t.ndim == 2 and src_t.shape[1] == dst_t.shape[1] and dst_t.shape[0] < src_t.shape[0]:
            prefix = k[: -len(".in_proj.weight")]
            out_w = clean_src.get(f"{prefix}.out_proj.weight")
            if out_w is None or out_w.shape[1] != src_t.shape[0]:
                raise RuntimeError(f"Fail-closed FFN prune: missing/mismatched sibling out_proj.weight for {prefix}")
            imp = src_t.float().norm(dim=1) * out_w.float().norm(dim=0)
            keep = torch.sort(torch.topk(imp, k=int(dst_t.shape[0]), largest=True).indices).values
            ff_indices[prefix] = keep
            new_state[k] = src_t.index_select(0, keep).contiguous()
            pruned_blocks += 1
            pruned_channels += int(src_t.shape[0] - dst_t.shape[0])
            continue
        if ".feed_forward" in k and (k.endswith(".in_proj.bias") or k.endswith(".out_proj.weight")):
            # Deferred until ff_indices is populated
            continue
        raise RuntimeError(f"Fail-closed FFN prune: unexpected shape mismatch for {k!r}: src={tuple(src_t.shape)} dst={tuple(dst_t.shape)}")

    for k, dst_t in dst_state.items():
        if k in new_state:
            continue
        src_t = clean_src[k]
        if k.endswith(".in_proj.bias"):
            prefix = k[: -len(".in_proj.bias")]
            keep = ff_indices.get(prefix)
            if keep is None:
                raise RuntimeError(f"Fail-closed FFN prune: no keep indices for {k!r}")
            sliced = src_t.index_select(0, keep).contiguous()
        elif k.endswith(".out_proj.weight"):
            prefix = k[: -len(".out_proj.weight")]
            keep = ff_indices.get(prefix)
            if keep is None:
                raise RuntimeError(f"Fail-closed FFN prune: no keep indices for {k!r}")
            sliced = src_t.index_select(1, keep).contiguous()
        else:
            raise RuntimeError(f"Fail-closed FFN prune: unhandled key {k!r}")
        if tuple(sliced.shape) != tuple(dst_t.shape):
            raise RuntimeError(f"Fail-closed FFN prune: sliced shape {tuple(sliced.shape)} != dst {tuple(dst_t.shape)} for {k!r}")
        new_state[k] = sliced

    model.load_state_dict(new_state, strict=True)
    return {"exact_keys": exact_keys, "pruned_blocks": pruned_blocks, "pruned_channels": pruned_channels}
