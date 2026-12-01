"""Single-Graph Streaming ONNX Exporter & Selective Int8 Quantizer for `Tilawa-v2`.

Exports `log_probs`, `inter1_log_probs`, `timing_log_probs`, `gem`, `boundary`, `conf`
(+ optional `speech_state` and articulatory heads `tafkheem`, `ghunna`, `qalqalah`) in ONE streaming ONNX graph
with all Zipformer2 streaming cache tensors — cleanly discarding training-only hidden-state
projectors!

Features (`PLAN-v2.md` Phase 3.3):
  - Single-checkpoint streaming export at configurable `c16` (320 ms hop) or `c24` (480 ms hop)
  - Exact PyTorch vs ONNX Runtime streaming parity verification (`per_onnx_vs_torch == 0.0`)
  - Selective dynamic int8 quantization (`MatMul` weights -> `QInt8`, keeping `encoder_embed`
    and small head projections in fp32 if full dynamic int8 costs > 0.05% PER)
  - Target size gate verification (`<= 65 MB` full, `<= 25 MB` lite)
  - CPU RTF overhead measurement (multi-head 20 ms aux vs primary-only)
  - `@tilawa/core`-compatible v2 model manifest JSON (`vocab: "tilawa-atomic-v3"`, SHA-256,
    head shapes, streaming state specs)

Usage:
    # Local smoke export + parity + selective int8 + CPU RTF benchmark (zero GPU spend)
    uv run --python 3.12 --with torch --with onnx --with onnxruntime --with numpy --with scipy \\
        python modal/v2_student_export.py --local-smoke --chunk 16 --left 64

    # Modal export from a trained checkpoint
    modal run modal/v2_student_export.py --ckpt /student/v2-runs/v2-full-r1/ckpt_avg3.pt \\
        --out-dir /student/v2-runs/v2-full-r1/onnx-c16 --chunk 16 --left 128 --quantize auto
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_THIS_FILE = Path(__file__).resolve()
for _candidate in (str(_THIS_FILE.parent.parent / "tools"), "/root/tools"):
    if _candidate not in sys.path and os.path.isdir(_candidate):
        sys.path.insert(0, _candidate)

try:
    import modal
    if not hasattr(modal, "App"):
        modal = None  # type: ignore[assignment]
except ImportError:
    modal = None  # type: ignore[assignment]

SR = 16_000
STREAMING_PAD = 13  # 7 + 2 * 3
FBANK_LOG_EPS = -23.0259

# Substring patterns for MatMul nodes kept in fp32 during selective dynamic int8 quantization
SENSITIVE_NODE_PATTERNS: tuple[str, ...] = (
    "encoder_embed",
    "ctc_output",
    "inter1",
    "timing_head",
    "gem_head",
    "boundary_head",
    "conf_head",
    "speech_state_head",
    "articulatory_adapter",
    "tafkheem_head",
    "ghunna_head",
    "qalqalah_head",
    "aux_norm",
)


# ---------------------------------------------------------------------------
# Modal App Definition (Safe for Local Import)
# ---------------------------------------------------------------------------

if modal is not None:
    from v2_student_train import image as train_image
    from v2_student_train import student_vol

    app = modal.App(
        "tilawa-v2-student-export",
        image=train_image.add_local_file(str(_THIS_FILE), "/root/v2_student_export.py"),
    )


def _ensure_modal_onnx_deps() -> None:
    """Install onnx / onnxruntime inside Modal container if not pre-installed."""
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        import subprocess

        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "onnx==1.19.0", "onnxruntime==1.22.1"],
            check=True,
        )


# ---------------------------------------------------------------------------
# Single-Graph Streaming Export Wrapper (Zero Training-Only Projectors)
# ---------------------------------------------------------------------------

def build_streaming_export_wrapper(
    model,
    *,
    chunk: int = 16,
    left: int = 128,
    primary_only: bool = False,
    export_articulatory: bool = False,
    export_speech_state: bool = False,
):
    """Wrap `TilawaV2Student` for single-graph streaming ONNX export.

    Explicitly copies references ONLY to inference modules — training-only
    `hidden_projectors` and `causal_hidden_projectors` are NEVER attached.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from v2_student_model import aux_heads_20ms
    from v2_teacher_model import SPEECH_STATE_LABELS

    model.eval()
    model.streaming_eval(chunk=chunk, left=left)

    use_inter1 = (not primary_only) and bool(model.config.use_inter1) and (model.inter1_head is not None)
    use_aux = (not primary_only) and bool(model.config.use_aux_20ms) and (model.aux_norm is not None)
    use_art = use_aux and export_articulatory and (model.tafkheem_head is not None)
    use_ss = use_aux and export_speech_state and (model.speech_state_head is not None)

    head_specs: list[dict[str, Any]] = [
        {"name": "log_probs", "shape": [1, chunk // 2, model.vocab_size], "dtype": "float32", "frameMs": 40, "kind": "log_probs"},
    ]
    if use_inter1:
        head_specs.append(
            {"name": "inter1_log_probs", "shape": [1, chunk // 2, model.vocab_size], "dtype": "float32", "frameMs": 40, "kind": "log_probs"}
        )
    if use_aux:
        head_specs.extend([
            {"name": "timing_log_probs", "shape": [1, chunk, model.vocab_size], "dtype": "float32", "frameMs": 20, "kind": "log_probs"},
            {"name": "gem", "shape": [1, chunk, 2], "dtype": "float32", "frameMs": 20, "kind": "logits"},
            {"name": "boundary", "shape": [1, chunk], "dtype": "float32", "frameMs": 20, "kind": "logit"},
            {"name": "conf", "shape": [1, chunk], "dtype": "float32", "frameMs": 20, "kind": "logit"},
        ])
    if use_ss:
        head_specs.append(
            {"name": "speech_state", "shape": [1, chunk, 3], "dtype": "float32", "frameMs": 20, "kind": "logits",
             "labels": list(SPEECH_STATE_LABELS)}
        )
    if use_art:
        head_specs.extend([
            {"name": "tafkheem", "shape": [1, chunk, 3], "dtype": "float32", "frameMs": 20, "kind": "logits"},
            {"name": "ghunna", "shape": [1, chunk, 3], "dtype": "float32", "frameMs": 20, "kind": "logits"},
            {"name": "qalqalah", "shape": [1, chunk, 3], "dtype": "float32", "frameMs": 20, "kind": "logits"},
        ])

    class StreamingV2ExportWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder_embed = model.encoder_embed
            self.encoder = model.encoder
            self.ctc_output = model.ctc_output
            self._convert_num_channels = model._convert_num_channels
            self._chunk = int(chunk)
            self._left = int(left)
            self._inter1_stack_idx = int(model.config.inter1_stack_idx)

            self.use_inter1 = use_inter1
            if use_inter1:
                self.inter1_downsample = model.inter1_downsample
                self.inter1_norm = model.inter1_norm
                self.inter1_drop = model.inter1_drop
                self.inter1_head = model.inter1_head

            self.use_aux = use_aux
            if use_aux:
                self.aux_norm = model.aux_norm
                self.aux_drop = model.aux_drop
                self.timing_head = model.timing_head
                self.gem_head = model.gem_head
                self.boundary_head = model.boundary_head
                self.conf_head = model.conf_head
                self.speech_state_head = model.speech_state_head if use_ss else None

            self.use_art = use_art
            if use_art:
                self.articulatory_adapter = model.articulatory_adapter
                self.tafkheem_head = model.tafkheem_head
                self.ghunna_head = model.ghunna_head
                self.qalqalah_head = model.qalqalah_head

        def forward(self, x: torch.Tensor, *states: torch.Tensor):
            T = self._chunk * 2 + STREAMING_PAD
            batch_size = x.size(0)
            x_lens = torch.tensor([T], dtype=torch.int64, device=x.device).expand(batch_size)

            x_embed, x_lens, new_pad = self.encoder_embed.streaming_forward(
                x=x,
                x_lens=x_lens,
                cached_left_pad=states[-2],
            )
            processed = states[-1]
            mask = (
                processed.unsqueeze(1) <= torch.arange(self._left, device=x.device).expand(batch_size, self._left)
            ).to(torch.int32).flip(1)
            mask = torch.cat([mask, torch.zeros(batch_size, self._chunk, dtype=torch.int32, device=x.device)], dim=1)

            enc_x = x_embed.permute(1, 0, 2)
            enc_states = list(states[:-2])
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
                    left_context_len=self._left // ds,
                    src_key_padding_mask=mask[..., ::ds],
                )
                layer_offset += num_layers
                stack_outputs.append(enc_x)
                new_enc_states += new_layer_states

            h_50_tbc = self.encoder._get_full_dim_output(stack_outputs)
            h_40_tbc = self.encoder.downsample_output(h_50_tbc)

            head_tensors: list[torch.Tensor] = [
                F.log_softmax(self.ctc_output(h_40_tbc.permute(1, 0, 2)), dim=-1)
            ]

            if self.use_inter1:
                inter_40 = self.inter1_downsample(stack_outputs[self._inter1_stack_idx]).permute(1, 0, 2)
                head_tensors.append(
                    F.log_softmax(self.inter1_head(self.inter1_drop(self.inter1_norm(inter_40))), dim=-1)
                )

            if self.use_aux:
                head_tensors.extend(aux_heads_20ms(self, h_50_tbc.permute(1, 0, 2), articulatory=self.use_art).values())

            new_states = new_enc_states + [new_pad, processed + x_lens]
            return tuple(head_tensors + new_states)

    return StreamingV2ExportWrapper().eval(), head_specs


def export_v2_onnx(
    model,
    path: str | Path,
    *,
    chunk: int = 16,
    left: int = 128,
    primary_only: bool = False,
    export_articulatory: bool = False,
    export_speech_state: bool = False,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export `TilawaV2Student` to a single-graph streaming ONNX file.

    Verifies that ZERO training-only `hidden_projectors` weights leaked into the graph.
    """
    import onnx
    import torch
    from v2_student_model import _load_icefall_modules

    ic = _load_icefall_modules()
    export_kwargs = ic["get_onnx_export_kwargs"]()

    wrapper, head_specs = build_streaming_export_wrapper(
        model,
        chunk=chunk,
        left=left,
        primary_only=primary_only,
        export_articulatory=export_articulatory,
        export_speech_state=export_speech_state,
    )
    init_states = model.get_init_states(batch_size=1, device="cpu", left=left)
    state_names = model.state_names()
    state_specs = model.state_specs(left=left, batch_size=1)
    head_names = [h["name"] for h in head_specs]

    x = torch.rand(1, chunk * 2 + STREAMING_PAD, model.config.num_mels, dtype=torch.float32)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (x, *init_states),
            str(out_path),
            opset_version=opset_version,
            input_names=["x", *state_names],
            output_names=[*head_names, *[f"new_{n}" for n in state_names]],
            **export_kwargs,
        )

    # Verify graph hygiene: zero training-only projector weights or nodes
    gm = onnx.load(str(out_path))
    leaked = [
        init.name
        for init in gm.graph.initializer
        if "hidden_projector" in init.name or "causal_hidden_projector" in init.name
    ]
    if leaked:
        raise RuntimeError(f"Training-only projector weights leaked into exported ONNX: {leaked}")

    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "chunk": chunk,
        "left": left,
        "window": chunk * 2 + STREAMING_PAD,
        "shift": chunk * 2,
        "heads": head_specs,
        "head_names": head_names,
        "states": state_specs,
        "primary_only": primary_only,
        "export_articulatory": export_articulatory,
        "export_speech_state": export_speech_state,
    }


# ---------------------------------------------------------------------------
# Streaming ONNX Runtime Inference & Numerical Parity Verification
# ---------------------------------------------------------------------------

def stream_v2_onnx(
    onnx_path: str | Path,
    feats,
    states: list[dict[str, Any]],
    head_names: list[str],
    *,
    chunk: int = 16,
    intra_op_threads: int | None = None,
) -> dict[str, Any]:
    """Stream an 80-dim fbank tensor `[T_10ms, 80]` through the v2 ONNX graph chunk-by-chunk."""
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    if intra_op_threads is not None:
        so.intra_op_num_threads = int(intra_op_threads)
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    st = {
        s["name"]: np.zeros(s["shape"], dtype=np.int64 if s["dtype"] == "int64" else np.float32)
        for s in states
    }
    T_win, shift = chunk * 2 + STREAMING_PAD, chunk * 2
    f = feats.detach().cpu().numpy().astype(np.float32) if hasattr(feats, "detach") else np.asarray(feats, dtype=np.float32)
    n = int(f.shape[0])
    need_20 = max(1, (n - 7) // 2)
    need_40 = (need_20 + 1) // 2
    windows = max(1, -(-need_40 // (chunk // 2)))
    total = T_win + (windows - 1) * shift
    if total > n:
        f = np.concatenate([f, np.full((total - n, f.shape[1]), FBANK_LOG_EPS, dtype=np.float32)], axis=0)

    n_heads = len(head_names)
    accum: dict[str, list[Any]] = {h: [] for h in head_names}
    for a in range(0, total - T_win + 1, shift):
        res = sess.run(None, {"x": f[None, a : a + T_win], **st})
        for idx, h in enumerate(head_names):
            accum[h].append(res[idx][0])
        st = {s["name"]: r for s, r in zip(states, res[n_heads:])}

    merged: dict[str, Any] = {}
    for h in head_names:
        cat = np.concatenate(accum[h], axis=0)
        merged[h] = cat[:need_40] if h in ("log_probs", "inter1_log_probs") else cat[:need_20]
    return merged


def verify_streaming_parity(
    model,
    onnx_path: str | Path,
    feats_list: list[tuple[str, Any]],
    states: list[dict[str, Any]],
    head_names: list[str],
    *,
    chunk: int = 16,
    left: int = 128,
    export_articulatory: bool = False,
) -> dict[str, Any]:
    """Verify exact streaming numerical parity between PyTorch and exported ONNX across ALL heads."""
    import numpy as np
    from v2_teacher_model import ctc_greedy_decode, edit_distance

    model.eval()
    rows = []
    total_edits = 0
    total_ref = 0
    inter1_edits = 0
    inter1_ref = 0
    worst_abs_diff: dict[str, float] = {h: 0.0 for h in head_names}

    for name, f in feats_list:
        pt_out = model.stream_utterance_pytorch(f, chunk=chunk, left=left, export_articulatory=export_articulatory)
        ox_out = stream_v2_onnx(onnx_path, f, states, head_names, chunk=chunk)

        head_diffs: dict[str, float] = {}
        for h in head_names:
            pt_arr = pt_out[h].detach().cpu().numpy()
            ox_arr = ox_out[h]
            n_cmp = min(pt_arr.shape[0], ox_arr.shape[0])
            diff = float(np.abs(pt_arr[:n_cmp] - ox_arr[:n_cmp]).max())
            head_diffs[h] = diff
            worst_abs_diff[h] = max(worst_abs_diff[h], diff)

        pt_lp = pt_out["log_probs"].detach().cpu().numpy()
        ox_lp = ox_out["log_probs"]
        n40 = min(pt_lp.shape[0], ox_lp.shape[0])
        a = ctc_greedy_decode(pt_lp[:n40].argmax(axis=-1))
        b = ctc_greedy_decode(ox_lp[:n40].argmax(axis=-1))
        edits = edit_distance(b, a)
        total_edits += edits
        total_ref += len(a)

        row: dict[str, Any] = {
            "clip": name,
            "frames_40ms": n40,
            "top1_agree": float((pt_lp[:n40].argmax(-1) == ox_lp[:n40].argmax(-1)).mean()),
            "max_abs_prob_diff": float(np.abs(np.exp(pt_lp[:n40]) - np.exp(ox_lp[:n40])).max()),
            "edits": edits,
            "ref_len": len(a),
            "head_max_abs_diff": head_diffs,
        }

        if "inter1_log_probs" in head_names:
            pt_i = pt_out["inter1_log_probs"].detach().cpu().numpy()
            ox_i = ox_out["inter1_log_probs"]
            ai = ctc_greedy_decode(pt_i[:n40].argmax(axis=-1))
            bi = ctc_greedy_decode(ox_i[:n40].argmax(axis=-1))
            ei = edit_distance(bi, ai)
            inter1_edits += ei
            inter1_ref += len(ai)
            row["inter1_edits"] = ei
            row["inter1_top1_agree"] = float((pt_i[:n40].argmax(-1) == ox_i[:n40].argmax(-1)).mean())

        rows.append(row)

    out = {
        "onnx_path": str(onnx_path),
        "chunk": chunk,
        "left": left,
        "clips": rows,
        "per_onnx_vs_torch": total_edits / max(1, total_ref),
        "worst_abs_diff_by_head": worst_abs_diff,
        "max_abs_diff_overall": max(worst_abs_diff.values()) if worst_abs_diff else 0.0,
    }
    if "inter1_log_probs" in head_names:
        out["inter1_per_onnx_vs_torch"] = inter1_edits / max(1, inter1_ref)
    return out


# ---------------------------------------------------------------------------
# Selective Dynamic Int8 Quantizer (Protects encoder_embed & Small Heads)
# ---------------------------------------------------------------------------

def find_sensitive_matmul_nodes(
    onnx_path: str | Path,
    *,
    min_quant_elements: int = 0,
    extra_patterns: tuple[str, ...] = (),
) -> list[str]:
    """Identify `MatMul`/`Gemm` nodes belonging to `encoder_embed`, small heads, or tiny weights.

    Resolves 1-hop `Transpose` producers so `Linear` layers whose ONNX scope was shortened during
    `streaming_forward` tracing (e.g. `encoder_embed.out.weight` -> `Transpose` -> `/out/MatMul`)
    are matched reliably by their PyTorch parameter name.
    """
    import onnx

    m = onnx.load(str(onnx_path))
    init_sizes: dict[str, int] = {}
    for init in m.graph.initializer:
        n = 1
        for d in init.dims:
            n *= int(d)
        init_sizes[init.name] = n

    # Map tensor name -> originating initializer name across Transpose / Identity / Cast hops
    tensor_to_init: dict[str, str] = {name: name for name in init_sizes}
    for node in m.graph.node:
        if node.op_type in ("Transpose", "Identity", "Cast") and node.input and node.output:
            src = tensor_to_init.get(node.input[0])
            if src is not None:
                tensor_to_init[node.output[0]] = src

    # Map tensor name -> immediate consumer Add's inputs (catches constant-folded Linear weights
    # whose bias input still carries the full PyTorch module path, e.g. `encoder_embed.out.bias`).
    consumer_bias_inputs: dict[str, list[str]] = {}
    for node in m.graph.node:
        if node.op_type == "Add" and len(node.input) == 2:
            for inp in node.input:
                consumer_bias_inputs.setdefault(inp, []).extend(node.input)

    patterns = tuple(p.lower() for p in (*SENSITIVE_NODE_PATTERNS, *extra_patterns))
    excluded: list[str] = []
    for node in m.graph.node:
        if node.op_type not in ("MatMul", "Gemm"):
            continue
        resolved_inits = [tensor_to_init[inp] for inp in node.input if inp in tensor_to_init]
        bias_hints = [b for out_t in node.output for b in consumer_bias_inputs.get(out_t, [])]
        blob = " ".join([node.name, *node.input, *node.output, *resolved_inits, *bias_hints]).lower()
        by_name = any(pat in blob for pat in patterns)
        weight_sizes = [init_sizes[nm] for nm in resolved_inits if nm in init_sizes]
        by_size = (min_quant_elements > 0) and bool(weight_sizes) and min(weight_sizes) < min_quant_elements
        if by_name or by_size:
            if node.name:
                excluded.append(node.name)
    return sorted(set(excluded))


def _measure_quant_per_delta(
    fp32_path: str | Path,
    quant_path: str | Path,
    eval_feats: list[tuple[str, Any]],
    states: list[dict[str, Any]],
    head_names: list[str],
    chunk: int,
) -> float:
    from v2_teacher_model import ctc_greedy_decode, edit_distance

    edits = 0
    ref_len = 0
    for _, f in eval_feats:
        r32 = stream_v2_onnx(fp32_path, f, states, head_names, chunk=chunk)["log_probs"]
        rq = stream_v2_onnx(quant_path, f, states, head_names, chunk=chunk)["log_probs"]
        a = ctc_greedy_decode(r32.argmax(axis=-1))
        b = ctc_greedy_decode(rq.argmax(axis=-1))
        edits += edit_distance(b, a)
        ref_len += len(a)
    return edits / max(1, ref_len)


def quantize_selective_int8(
    fp32_path: str | Path,
    dst_path: str | Path,
    *,
    mode: str = "auto",  # auto | full | selective
    max_per_delta: float = 0.0005,  # 0.05% PER threshold from PLAN-v2.md Phase 3.3
    min_quant_elements: int = 0,
    eval_feats: list[tuple[str, Any]] | None = None,
    states: list[dict[str, Any]] | None = None,
    head_names: list[str] | None = None,
    chunk: int = 16,
    target_mb: float | None = None,
) -> dict[str, Any]:
    """Dynamic int8 quantization on `MatMul` weights with selective fp32 protection for embed & heads."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = Path(fp32_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    excluded_candidates = find_sensitive_matmul_nodes(src, min_quant_elements=min_quant_elements)
    used_mode = mode
    excluded_used: list[str] = []
    per_delta_full: float | None = None
    per_delta_final: float | None = None

    if mode == "selective":
        excluded_used = excluded_candidates
        quantize_dynamic(
            str(src),
            str(dst),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QInt8,
            nodes_to_exclude=excluded_used,
        )
        if eval_feats and states and head_names:
            per_delta_final = _measure_quant_per_delta(src, dst, eval_feats, states, head_names, chunk)
    elif mode == "full":
        quantize_dynamic(
            str(src),
            str(dst),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QInt8,
        )
        if eval_feats and states and head_names:
            per_delta_full = _measure_quant_per_delta(src, dst, eval_feats, states, head_names, chunk)
            per_delta_final = per_delta_full
    elif mode == "auto":
        # Try full dynamic int8 first; fall back to selective if PER delta > 0.05%
        quantize_dynamic(
            str(src),
            str(dst),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QInt8,
        )
        if eval_feats and states and head_names:
            per_delta_full = _measure_quant_per_delta(src, dst, eval_feats, states, head_names, chunk)
            per_delta_final = per_delta_full
            if per_delta_full > max_per_delta and excluded_candidates:
                used_mode = "selective"
                excluded_used = excluded_candidates
                quantize_dynamic(
                    str(src),
                    str(dst),
                    op_types_to_quantize=["MatMul"],
                    weight_type=QuantType.QInt8,
                    nodes_to_exclude=excluded_used,
                )
                per_delta_final = _measure_quant_per_delta(src, dst, eval_feats, states, head_names, chunk)
            else:
                used_mode = "full"
        else:
            used_mode = "full"
    else:
        raise ValueError(f"Unknown quantize mode '{mode}'. Expected auto|full|selective")

    size_bytes = dst.stat().st_size
    size_mb = size_bytes / 1e6
    return {
        "src": str(src),
        "dst": str(dst),
        "mode_requested": mode,
        "mode_used": used_mode,
        "bytes": size_bytes,
        "size_mb": round(size_mb, 3),
        "fp32_mb": round(src.stat().st_size / 1e6, 3),
        "compression_ratio": round(src.stat().st_size / max(1, size_bytes), 2),
        "excluded_nodes_count": len(excluded_used),
        "excluded_nodes": excluded_used,
        "per_delta_full_int8": per_delta_full,
        "per_delta_vs_fp32": per_delta_final,
        "max_per_delta": max_per_delta,
        "target_mb": target_mb,
        "meets_size_target": (size_mb <= target_mb) if target_mb is not None else None,
    }


# ---------------------------------------------------------------------------
# CPU RTF Overhead Benchmark (Multi-Head 20 ms Aux vs Primary-Only)
# ---------------------------------------------------------------------------

def benchmark_cpu_rtf(
    multihead_onnx: str | Path,
    primary_only_onnx: str | Path,
    states: list[dict[str, Any]],
    *,
    chunk: int = 16,
    n_warmup: int = 3,
    n_chunks: int = 20,
    intra_op_threads: int = 1,
) -> dict[str, Any]:
    """Measure CPU RTF and exact overhead of `inter1` + 20 ms aux heads vs primary-only."""
    import numpy as np
    import onnxruntime as ort

    T_win = chunk * 2 + STREAMING_PAD
    chunk_audio_s = (chunk * 2) * 0.010  # 10 ms per fbank frame -> 0.32s (c16) or 0.48s (c24)
    rng = np.random.default_rng(0)
    dummy_x = rng.standard_normal((1, T_win, 80)).astype(np.float32)

    def _bench(onnx_path: str | Path) -> dict[str, float]:
        so = ort.SessionOptions()
        so.intra_op_num_threads = intra_op_threads
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        st = {
            s["name"]: np.zeros(s["shape"], dtype=np.int64 if s["dtype"] == "int64" else np.float32)
            for s in states
        }
        n_states = len(states)
        for _ in range(n_warmup):
            res = sess.run(None, {"x": dummy_x, **st})
            st = {s["name"]: r for s, r in zip(states, res[-n_states:])}
        t0 = time.perf_counter()
        for _ in range(n_chunks):
            res = sess.run(None, {"x": dummy_x, **st})
            st = {s["name"]: r for s, r in zip(states, res[-n_states:])}
        elapsed = time.perf_counter() - t0
        ms_per_chunk = (elapsed / n_chunks) * 1000.0
        return {
            "ms_per_chunk": round(ms_per_chunk, 3),
            "rtf": round((elapsed / n_chunks) / chunk_audio_s, 5),
        }

    mh = _bench(multihead_onnx)
    po = _bench(primary_only_onnx)
    overhead_ms = mh["ms_per_chunk"] - po["ms_per_chunk"]
    overhead_pct = (overhead_ms / max(1e-6, po["ms_per_chunk"])) * 100.0
    return {
        "chunk": chunk,
        "chunk_audio_ms": int(round(chunk_audio_s * 1000)),
        "threads": intra_op_threads,
        "n_chunks": n_chunks,
        "multihead": mh,
        "primary_only": po,
        "aux_overhead_ms": round(overhead_ms, 3),
        "aux_overhead_pct": round(overhead_pct, 2),
    }


# ---------------------------------------------------------------------------
# v2 Model Manifest JSON (`@tilawa/core` Compatible)
# ---------------------------------------------------------------------------

def _check_forbidden_source(source_id: str, blocklist_path: str | Path | None = None) -> dict[str, Any] | None:
    """Verify a source ID against `bench_v2_blocklist.py` (with JSON fallback when rapidfuzz is absent)."""
    bl_path: Path | None = Path(blocklist_path) if blocklist_path else None
    if bl_path is None or not bl_path.exists():
        for cand in (
            _THIS_FILE.parent.parent / "tools/bench_v2_blocklist.json",
            Path("/root/tools/bench_v2_blocklist.json"),
        ):
            if cand.exists():
                bl_path = cand
                break
    if bl_path is None or not bl_path.exists():
        return None
    try:
        from bench_v2_blocklist import is_forbidden_source, load_blocklist  # type: ignore

        return is_forbidden_source(load_blocklist(bl_path), source_id)
    except ImportError:
        doc = json.loads(bl_path.read_text(encoding="utf-8"))
        low = source_id.lower()
        for item in (doc.get("licenseFirewall") or {}).get("forbiddenSources", []):
            pat = str(item.get("pattern", "")).lower()
            if pat and pat in low:
                return item
        return None


def verify_training_sources(
    sources: list[dict[str, Any]] | list[str],
    *,
    blocklist_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Normalize and license-firewall-verify `trainingSources` entries (fail closed on NPL/NC)."""
    by_id: dict[str, dict[str, Any]] = {}
    for item in sources:
        if isinstance(item, str):
            sid = item.strip()
            rec: dict[str, Any] = {"id": sid, "license": "unknown", "manifestSha256": None}
        elif isinstance(item, dict):
            sid = str(item.get("id") or item.get("source") or "").strip()
            lic = item.get("license")
            if isinstance(lic, list):
                lic = ", ".join(str(x).strip() for x in lic if x) or "unknown"
            rec = {
                "id": sid,
                "license": str(lic).strip() if lic else "unknown",
                "manifestSha256": item.get("manifestSha256"),
            }
        else:
            raise ValueError(f"Unsupported trainingSources entry: {item!r}")
        if not sid:
            raise ValueError(f"Empty source id in trainingSources entry: {item!r}")
        hit = _check_forbidden_source(sid, blocklist_path)
        if hit is not None:
            raise ValueError(
                f"Forbidden training source blocked by license firewall: {sid!r} ({hit.get('license', 'forbidden')})"
            )
        by_id[sid] = rec
    return [by_id[k] for k in sorted(by_id)]


def extract_training_sources(
    ck: dict[str, Any],
    *,
    corpus_manifest: str | Path | None = None,
    blocklist_path: str | Path | None = None,
) -> list[dict[str, Any]] | None:
    """Extract verified `trainingSources` from a checkpoint (or fallback `corpus-v2.json`)."""
    raw = ck.get("training_sources") or ck.get("trainingSources")
    if raw:
        return verify_training_sources(raw, blocklist_path=blocklist_path)

    mpath_val = corpus_manifest or (ck.get("cfg") or {}).get("manifest_path")
    if mpath_val and Path(mpath_val).is_file():
        mpath = Path(mpath_val)
        raw_bytes = mpath.read_bytes()
        msha = hashlib.sha256(raw_bytes).hexdigest()
        doc = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("sources"), list):
            extracted: list[dict[str, Any]] = []
            for s in doc["sources"]:
                if not isinstance(s, dict):
                    continue
                sid = str(s.get("source") or s.get("id") or "").strip()
                if not sid:
                    continue
                status = str(s.get("status", "")).lower()
                utts = s.get("utterances")
                if status in ("skipped", "blocked", "rejected", "error") or (utts is not None and int(utts) <= 0):
                    continue
                extracted.append({
                    "id": sid,
                    "license": s.get("license", "unknown"),
                    "manifestSha256": msha,
                })
            if extracted:
                return verify_training_sources(extracted, blocklist_path=blocklist_path)
    return None


def build_v2_manifest(
    model_id: str,
    onnx_path: str | Path,
    export_info: dict[str, Any],
    *,
    profile: str,
    vocab: str = "ref_v3",
    fmt: str = "onnx-fp32",
    train_step: int | None = None,
    quantized_from: str | None = None,
    excluded_nodes: list[str] | None = None,
    training_sources: list[dict[str, Any]] | list[str] | None = None,
    blocklist_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a v2 model manifest JSON compatible with `@tilawa/core` loader conventions."""
    from v2_student_model import VOCAB_SPECS

    vspec = VOCAB_SPECS[vocab]
    p = Path(onnx_path)
    data = p.read_bytes()
    chunk = int(export_info["chunk"])
    left = int(export_info["left"])

    doc: dict[str, Any] = {
        "schema": 2,
        "id": model_id,
        "profile": profile,
        "format": fmt,
        "arch": "zipformer2-streaming-v2-multihead",
        "vocab": vspec["inventory"],
        "inventory": vspec["inventory"],
        "vocabSize": vspec["size"],
        "tokens": vspec["tokens"],
        "symbols": vspec["symbols"],
        "blank": vspec["blank_id"],
        "wordBoundary": vspec["word_boundary_id"],
        "sampleRate": SR,
        "frameMs": 40,
        "auxFrameMs": 20,
        "fbank": {
            "mels": 80,
            "frameShiftMs": 10,
            "frameLengthMs": 25,
            "highFreq": -400,
            "snipEdges": True,
            "padValue": FBANK_LOG_EPS,
        },
        "window": chunk * 2 + STREAMING_PAD,
        "shift": chunk * 2,
        "chunkSize": chunk,
        "chunk": chunk,
        "leftContext": left,
        "heads": {h["name"]: h for h in export_info["heads"]},
        "states": export_info["states"],
        "file": p.name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "trainStep": train_step,
        "supported": ["wrong_word", "omitted_word", "added_word", "skipped_passage"],
    }
    if training_sources is not None:
        doc["trainingSources"] = verify_training_sources(training_sources, blocklist_path=blocklist_path)
    if quantized_from:
        doc["quantizedFrom"] = quantized_from
    if excluded_nodes is not None:
        doc["excludedNodes"] = excluded_nodes
    return doc


# ---------------------------------------------------------------------------
# Modal Remote Export Function & Local CLI
# ---------------------------------------------------------------------------

if modal is not None:
    @app.function(cpu=8, memory=32768, volumes={"/student": student_vol}, timeout=2 * 60 * 60)
    def export_remote(
        ckpt: str,
        out_dir: str,
        model_id: str = "",
        chunk: int = 16,
        left: int = 128,
        export_articulatory: bool = False,
        export_speech_state: bool = False,
        quantize: str = "auto",
        max_per_delta: float = 0.0005,
        eval_wavs: list[tuple[str, bytes]] | None = None,
        corpus_manifest: str = "",
    ) -> dict[str, Any]:
        _ensure_modal_onnx_deps()
        import numpy as np
        import soundfile as sf
        import torch
        from v2_student_model import PROFILES, load_student_checkpoint
        from v2_student_train import compute_kaldi_fbank

        student_vol.reload()
        torch.set_num_threads(8)
        model, ck = load_student_checkpoint(ckpt, map_location="cpu", strict=False)
        training_sources = extract_training_sources(ck, corpus_manifest=corpus_manifest or None)
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        mid = model_id or f"{Path(ckpt).parent.name}-c{chunk}-l{left}"

        fp32_path = out_root / "model.onnx"
        exp = export_v2_onnx(model, fp32_path, chunk=chunk, left=left, export_articulatory=export_articulatory,
                             export_speech_state=export_speech_state)

        # Build evaluation fbank inputs (real clips or deterministic synthetic)
        feats_list: list[tuple[str, Any]] = []
        if eval_wavs:
            for name, raw in eval_wavs:
                w, _ = sf.read(io.BytesIO(raw), dtype="float32")
                if w.ndim > 1:
                    w = w.mean(axis=1)
                feats_list.append((name, compute_kaldi_fbank(w)))
        else:
            rng = np.random.default_rng(0)
            for i in range(4):
                w = rng.standard_normal(int((2.0 + 0.5 * i) * SR)).astype(np.float32) * 0.1
                feats_list.append((f"synth-{i}", compute_kaldi_fbank(w)))

        parity = verify_streaming_parity(
            model,
            fp32_path,
            feats_list,
            exp["states"],
            exp["head_names"],
            chunk=chunk,
            left=left,
            export_articulatory=export_articulatory,
        )
        m_fp32 = build_v2_manifest(
            mid,
            fp32_path,
            exp,
            profile=model.config.profile,
            vocab=model.config.vocab,
            fmt="onnx-fp32",
            train_step=ck.get("state", {}).get("step"),
            training_sources=training_sources,
        )
        (out_root / "manifest.json").write_text(json.dumps(m_fp32, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_root / "parity.json").write_text(json.dumps(parity, ensure_ascii=False, indent=2), encoding="utf-8")

        # Measure CPU RTF overhead vs primary-only
        with tempfile.TemporaryDirectory() as tmp:
            po_path = Path(tmp) / "primary_only.onnx"
            export_v2_onnx(model, po_path, chunk=chunk, left=left, primary_only=True)
            rtf = benchmark_cpu_rtf(fp32_path, po_path, exp["states"], chunk=chunk, intra_op_threads=1)
        (out_root / "rtf.json").write_text(json.dumps(rtf, indent=2), encoding="utf-8")

        quant_report = None
        if quantize != "none":
            q_dir = out_root.parent / f"{out_root.name}-int8"
            q_dir.mkdir(parents=True, exist_ok=True)
            q_path = q_dir / "model.onnx"
            target_mb = PROFILES[model.config.profile]["target_int8_mb"]
            quant_report = quantize_selective_int8(
                fp32_path,
                q_path,
                mode=quantize,
                max_per_delta=max_per_delta,
                eval_feats=feats_list,
                states=exp["states"],
                head_names=exp["head_names"],
                chunk=chunk,
                target_mb=target_mb,
            )
            m_q = build_v2_manifest(
                f"{mid}-int8",
                q_path,
                exp,
                profile=model.config.profile,
                vocab=model.config.vocab,
                fmt=f"onnx-int8-{quant_report['mode_used']}",
                train_step=ck.get("state", {}).get("step"),
                quantized_from=m_fp32["sha256"],
                excluded_nodes=quant_report["excluded_nodes"],
                training_sources=training_sources,
            )
            (q_dir / "manifest.json").write_text(json.dumps(m_q, ensure_ascii=False, indent=2), encoding="utf-8")
            (q_dir / "quantize.json").write_text(json.dumps(quant_report, indent=2), encoding="utf-8")

        student_vol.commit()
        return {"manifest": m_fp32, "parity": parity, "rtf": rtf, "quantize": quant_report}

    @app.local_entrypoint()
    def modal_main(
        ckpt: str,
        out_dir: str = "",
        model_id: str = "",
        chunk: int = 16,
        left: int = 128,
        export_articulatory: bool = False,
        export_speech_state: bool = False,
        quantize: str = "auto",
        max_per_delta: float = 0.0005,
        corpus_manifest: str = "",
    ):
        dest = out_dir or str(Path(ckpt).parent / f"onnx-c{chunk}-l{left}")
        res = export_remote.remote(
            ckpt=ckpt,
            out_dir=dest,
            model_id=model_id,
            chunk=chunk,
            left=left,
            export_articulatory=export_articulatory,
            export_speech_state=export_speech_state,
            quantize=quantize,
            max_per_delta=max_per_delta,
            corpus_manifest=corpus_manifest,
        )
        print(json.dumps(res, indent=2))


def _run_local_smoke(chunk: int, left: int, export_articulatory: bool, export_speech_state: bool = False,
                     articulatory_adapter: bool = False) -> None:
    import numpy as np
    import torch
    from v2_student_model import StudentConfig, TilawaV2Student
    from v2_student_train import compute_kaldi_fbank

    torch.manual_seed(0)
    cfg = StudentConfig(
        profile="tiny",
        vocab="ref_v3",
        use_inter1=True,
        use_aux_20ms=True,
        enable_articulatory_heads=True,
        articulatory_adapter=articulatory_adapter,
        teacher_hidden_spec={12: 32},
    )
    model = TilawaV2Student(cfg).eval()
    if articulatory_adapter:  # a fresh adapter is the identity; perturb it so parity covers its weights
        torch.nn.init.normal_(model.articulatory_adapter.up.weight, std=0.05)
    rng = np.random.default_rng(0)
    feats = compute_kaldi_fbank(rng.standard_normal(int(1.8 * SR)).astype(np.float32) * 0.1)

    with tempfile.TemporaryDirectory() as tmp:
        fp32_path = Path(tmp) / "model.onnx"
        po_path = Path(tmp) / "primary_only.onnx"
        q_path = Path(tmp) / "model-int8.onnx"

        exp = export_v2_onnx(model, fp32_path, chunk=chunk, left=left, export_articulatory=export_articulatory,
                             export_speech_state=export_speech_state)
        export_v2_onnx(model, po_path, chunk=chunk, left=left, primary_only=True)
        parity = verify_streaming_parity(
            model, fp32_path, [("smoke-0", feats)], exp["states"], exp["head_names"],
            chunk=chunk, left=left, export_articulatory=export_articulatory,
        )
        quant = quantize_selective_int8(
            fp32_path, q_path, mode="selective", eval_feats=[("smoke-0", feats)],
            states=exp["states"], head_names=exp["head_names"], chunk=chunk, target_mb=5.0,
        )
        rtf = benchmark_cpu_rtf(fp32_path, po_path, exp["states"], chunk=chunk, n_warmup=1, n_chunks=5)
        manifest = build_v2_manifest(
            "tiny-smoke",
            q_path,
            exp,
            profile="tiny",
            fmt="onnx-int8-selective",
            training_sources=[{"id": "smoke_synthetic", "license": "mit", "manifestSha256": None}],
        )
        print(
            json.dumps(
                {
                    "mode": "local-smoke",
                    "chunk": chunk,
                    "left": left,
                    "heads": exp["head_names"],
                    "num_states": len(exp["states"]),
                    "per_onnx_vs_torch": parity["per_onnx_vs_torch"],
                    "max_abs_diff_overall": parity["max_abs_diff_overall"],
                    "worst_abs_diff_by_head": parity["worst_abs_diff_by_head"],
                    "quant": {k: v for k, v in quant.items() if k != "excluded_nodes"},
                    "rtf": rtf,
                    "manifest_vocab": manifest["vocab"],
                    "manifest_sha256": manifest["sha256"][:16],
                },
                indent=2,
            )
        )


def _cli() -> None:
    p = argparse.ArgumentParser(description="Tilawa v2 Single-Graph Streaming ONNX Exporter")
    p.add_argument("--local-smoke", action="store_true")
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--left", type=int, default=64)
    p.add_argument("--export-articulatory", action="store_true")
    p.add_argument("--export-speech-state", action="store_true")
    p.add_argument("--articulatory-adapter", action="store_true")
    args = p.parse_args()
    if args.local_smoke:
        _run_local_smoke(args.chunk, args.left, args.export_articulatory, args.export_speech_state,
                         args.articulatory_adapter)
    else:
        p.print_help()


if __name__ == "__main__":
    _cli()
