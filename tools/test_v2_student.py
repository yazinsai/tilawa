# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "onnx", "onnxruntime", "numpy", "scipy", "pyarrow", "pytest"]
# ///
"""Comprehensive local CPU unit tests for Tilawa v2 Phase 2 & Phase 3 student stack.

Runs fast on CPU with a tiny Zipformer2 config (zero GPU / zero big downloads):

    uv run --python 3.12 --with torch --with onnx --with onnxruntime --with numpy --with scipy --with pyarrow --with pytest \\
        pytest tools/test_v2_student.py -v
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "modal"))

from v2_student_export import (  # noqa: E402
    benchmark_cpu_rtf,
    build_v2_manifest,
    export_v2_onnx,
    extract_training_sources,
    find_sensitive_matmul_nodes,
    quantize_selective_int8,
    stream_v2_onnx,
    verify_streaming_parity,
    verify_training_sources,
)
from v2_student_model import (  # noqa: E402
    PROFILES,
    STREAMING_PAD,
    VOCAB_SPECS,
    StudentConfig,
    StudentDistillationCriterion,
    StudentLossWeights,
    TilawaV2Student,
    bounded_monotonic_posterior_kd,
    build_kd_mask_from_seam_spans_ms,
    compute_safe_left_context_chunks,
    fbank_len_to_20ms_len,
    fbank_len_to_40ms_len,
    hidden_state_kd_loss,
    load_encoder_weights_from_state_dict,
)
from v2_student_train import (  # noqa: E402
    ALLOWED_DEV_SPLITS,
    FORBIDDEN_HOLDOUT_SPLITS,
    average_last_k_checkpoints,
    build_student_and_criterion,
    collect_training_sources,
    compute_kaldi_fbank,
    is_blocked_entry,
    load_blocklist_sets,
    resolve_stage_bucket_weights,
    run_ddp_worker,
)
from v2_teacher_model import (  # noqa: E402
    VOCAB_SIZE,
    pack_teacher_targets,
    unpack_teacher_targets,
    verify_ref_v3_json,
)


def _make_tiny_student(**overrides) -> TilawaV2Student:
    cfg = StudentConfig(
        profile="tiny",
        vocab=overrides.pop("vocab", "ref_v3"),
        use_inter1=overrides.pop("use_inter1", True),
        inter1_stack_idx=overrides.pop("inter1_stack_idx", 1),
        use_aux_20ms=overrides.pop("use_aux_20ms", True),
        enable_articulatory_heads=overrides.pop("enable_articulatory_heads", True),
        teacher_hidden_spec=overrides.pop("teacher_hidden_spec", {12: 32}),
        causal_hidden_spec=overrides.pop("causal_hidden_spec", {}),
        **overrides,
    )
    return TilawaV2Student(cfg)


# ---------------------------------------------------------------------------
# 1. Vocab Contract & Exact Full/Lite Parameter Counts on Meta Device
# ---------------------------------------------------------------------------

def test_vocab_contracts_and_ref_v3_json() -> None:
    doc = verify_ref_v3_json(ROOT / "packages/core/assets/ref-v3.json")
    assert doc["inventory"]["size"] == VOCAB_SPECS["ref_v3"]["size"] == 38
    assert VOCAB_SPECS["ref_v3"]["inventory"] == "tilawa-atomic-v3"
    assert VOCAB_SPECS["ref_v3"]["word_boundary_id"] == 1
    assert VOCAB_SPECS["legacy_43"]["size"] == 43
    assert VOCAB_SPECS["legacy_43"]["word_boundary_id"] is None


def test_full_and_lite_exact_param_counts_and_state_specs() -> None:
    with torch.device("meta"):
        full_m = TilawaV2Student(StudentConfig(profile="full", teacher_hidden_spec={12: 256}))
        lite_m = TilawaV2Student(StudentConfig(profile="lite", teacher_hidden_spec={12: 256}))

    full_s = full_m.parameter_summary()
    lite_s = lite_m.parameter_summary()

    # Exact target envelopes: full ~65M (export <= 65M), lite ~22-25M (export <= 25M)
    assert 60_000_000 < full_s["export_params"] < 66_000_000
    assert 20_000_000 < lite_s["export_params"] < 26_000_000
    assert full_s["train_only_projector_params"] > 0
    assert lite_s["train_only_projector_params"] > 0
    assert full_s["total_params"] == full_s["export_params"] + full_s["train_only_projector_params"]

    # State tensor counts: 6 states/layer * sum(layers) + embed_states + processed_lens
    assert len(full_m.state_names()) == 16 * 6 + 2 == 98
    assert len(lite_m.state_names()) == 12 * 6 + 2 == 74

    # Verify CNN left-context floor guard on full/lite for (chunk=24, left=64)
    safe_chunks = compute_safe_left_context_chunks(
        24,
        64,
        cnn_module_kernel=PROFILES["full"]["cnn_module_kernel"],
        downsampling_factor=PROFILES["full"]["downsampling_factor"],
    )
    assert safe_chunks == 3 and safe_chunks * 24 >= 56


# ---------------------------------------------------------------------------
# 2. Forward Shapes & Ablation Toggles (ref_v3 / legacy_43 / inter1 / aux_20ms)
# ---------------------------------------------------------------------------

def test_forward_shapes_and_ablation_toggles() -> None:
    torch.manual_seed(0)
    m = _make_tiny_student(enable_articulatory_heads=True, teacher_hidden_spec={12: 24, 24: 24})
    m.eval()

    lens = torch.tensor([115, 83])
    feats = torch.randn(2, 115, 80)
    out = m(feats, lens, return_hidden_states=True)

    exp_20 = fbank_len_to_20ms_len(lens)
    exp_40 = fbank_len_to_40ms_len(lens)
    T20, T40 = int(exp_20.max()), int(exp_40.max())

    assert torch.equal(out["lengths_20ms"], exp_20)
    assert torch.equal(out["lengths_40ms"], exp_40)
    assert out["log_probs"].shape == (2, T40, 38)
    assert out["inter1_log_probs"].shape == (2, T40, 38)
    assert out["timing_log_probs"].shape == (2, T20, 38)
    assert out["gem"].shape == (2, T20, 2)
    assert out["boundary"].shape == (2, T20)
    assert out["conf"].shape == (2, T20)
    assert out["tafkheem"].shape == (2, T20, 3)
    assert out["ghunna"].shape == (2, T20, 3)
    assert out["qalqalah"].shape == (2, T20, 3)
    assert set(out["projected_hidden"].keys()) == {12, 24}
    assert out["projected_hidden"][12].shape == (2, T40, 24)
    assert out["projected_hidden"][24].shape == (2, T40, 24)

    assert torch.allclose(out["log_probs"].exp().sum(-1), torch.ones(2, T40), atol=1e-4)
    assert torch.allclose(out["inter1_log_probs"].exp().sum(-1), torch.ones(2, T40), atol=1e-4)
    assert torch.allclose(out["timing_log_probs"].exp().sum(-1), torch.ones(2, T20), atol=1e-4)

    # Ablation 2: legacy_43 without inter1 and without aux_20ms
    m_leg = _make_tiny_student(vocab="legacy_43", use_inter1=False, use_aux_20ms=False, teacher_hidden_spec={})
    out_leg = m_leg(feats, lens)
    assert out_leg["log_probs"].shape == (2, T40, 43)
    assert "inter1_log_probs" not in out_leg
    assert "timing_log_probs" not in out_leg


# ---------------------------------------------------------------------------
# 3. Streaming Chunk-by-Chunk Equivalence vs Cached State Update (c16 & c24)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chunk,left", [(16, 64), (24, 128)])
def test_streaming_chunk_equivalence_all_heads(chunk: int, left: int) -> None:
    """Verify chunk-by-chunk streaming_forward_chunk matches chunk-masked forward across ALL heads."""
    torch.manual_seed(7)
    m = _make_tiny_student(enable_articulatory_heads=True)
    # Keep weights well-scaled (matching trained models) for tight float32 numerical parity
    with torch.no_grad():
        for p in m.parameters():
            if p.ndim >= 2:
                p.mul_(0.35)
    m.eval()
    m.streaming_eval(chunk=chunk, left=left)

    # Exact multiple of chunk so right-edge ConvNeXt boundary is isolated to last 3 frames
    n_chunks = 3
    T_10 = n_chunks * 2 * chunk + STREAMING_PAD
    feats = torch.randn(T_10, 80) * 0.5

    # Full-utterance chunk-masked forward
    with torch.no_grad():
        full_out = m(feats.unsqueeze(0), torch.tensor([T_10]))

    # Step-by-step cached state streaming forward
    stream_out = m.stream_utterance_pytorch(feats, chunk=chunk, left=left, export_articulatory=True)

    # Interior frames (excluding the final 3 ConvNeXt right-pad frames where full forward uses 0-pad
    # while streaming uses the trailing window frames) must match tightly across EVERY head!
    n20_interior = n_chunks * chunk - 3
    n40_interior = (n20_interior) // 2

    for h_40 in ("log_probs", "inter1_log_probs"):
        diff = (full_out[h_40][0, :n40_interior] - stream_out[h_40][:n40_interior]).abs().max().item()
        assert diff < 1e-3, f"chunk={chunk} {h_40} interior mismatch: {diff}"

    for h_20 in ("timing_log_probs", "gem", "boundary", "conf", "tafkheem", "ghunna", "qalqalah"):
        diff = (full_out[h_20][0, :n20_interior] - stream_out[h_20][:n20_interior]).abs().max().item()
        assert diff < 1e-3, f"chunk={chunk} {h_20} interior mismatch: {diff}"


# ---------------------------------------------------------------------------
# 4. Delayed Monotonic Posterior KD (0/40/80 ms) + E3++ Seam kd_mask
# ---------------------------------------------------------------------------

def test_delayed_monotonic_posterior_kd_and_kd_mask() -> None:
    torch.manual_seed(11)
    B, T, V = 2, 24, VOCAB_SIZE

    # Teacher full-distribution log-probs (all 38 classes, stored via fp16 round-trip)
    t_logits = torch.randn(B, T, V) * 2.5
    t_lp_fp16 = F.log_softmax(t_logits, dim=-1).to(torch.float16)
    t_lp = t_lp_fp16.float()

    # Construct a student whose output lags teacher by 2 frames (80 ms) on b=0 and 1 frame (40 ms) on b=1!
    s_logits = torch.zeros(B, T, V)
    for t in range(T):
        s_logits[0, t] = t_logits[0, max(0, t - 2)]
        s_logits[1, t] = t_logits[1, max(0, t - 1)]
    s_logits.requires_grad_(True)
    s_lp = F.log_softmax(s_logits, dim=-1)

    lens = torch.tensor([T, T - 3])
    kd_mask = torch.ones(B, T)
    kd_mask[0, 8:12] = 0.0  # edited E3++ seam!

    # Compare delayed monotonic {0,1,2} vs fixed delay {0}
    loss_delayed, chosen_d, aligned_idx = bounded_monotonic_posterior_kd(
        s_lp, t_lp, lens, lens, delays=(0, 1, 2), kd_mask=kd_mask
    )
    loss_fixed0, _, _ = bounded_monotonic_posterior_kd(
        s_lp, t_lp, lens, lens, delays=(0,), kd_mask=kd_mask
    )

    # Delayed monotonic alignment should nearly vanish (< 0.02) while unaligned delay=0 is large!
    assert loss_delayed.item() < 0.02
    assert loss_fixed0.item() > 1.0

    # Strict monotonicity check: aligned_idx[b, t] >= aligned_idx[b, t-1] for all t
    for b in range(B):
        idx_b = aligned_idx[b, : int(lens[b])].tolist()
        assert all(idx_b[t] >= idx_b[t - 1] for t in range(1, len(idx_b))), f"non-monotonic: {idx_b}"
        d_b = chosen_d[b, : int(lens[b])].tolist()
        assert all(d in (0, 1, 2) for d in d_b)

    # Verify kd_mask strictly blocks gradients over edited seam frames [8..11] on b=0
    # AND verifies ALL 38 classes receive gradients on unmasked frames (zero top-5 truncation!)
    loss_delayed.backward()
    grad = s_logits.grad
    assert grad is not None
    assert grad[0, 8:12].abs().max().item() == 0.0, "kd_mask failed to zero gradients over edited seam!"
    # Unmasked frame receives non-zero gradient on ALL 38 classes
    assert (grad[0, 15].abs() > 0).sum().item() == V

    # Helper check: build_kd_mask_from_seam_spans_ms
    m_seam = build_kd_mask_from_seam_spans_ms(T_40=30, seam_spans_ms=[(400.0, 520.0)], margin_ms=80.0)
    assert m_seam[8:15].sum() == 0.0  # [320ms..600ms] -> frames [8..15)
    assert m_seam[0] == 1.0 and m_seam[-1] == 1.0


# ---------------------------------------------------------------------------
# 5. Hidden-State Projector KD Loss & Clean Exclusion at Export
# ---------------------------------------------------------------------------

def test_hidden_projector_kd_and_clean_export_exclusion(tmp_path: Path) -> None:
    torch.manual_seed(3)
    # Dual-layer hidden projectors: layer 12 -> 16d, layer 24 -> 16d
    m = _make_tiny_student(teacher_hidden_spec={12: 16, 24: 16})
    feats = torch.randn(2, 100, 80)
    lens = torch.tensor([100, 84])
    out = m(feats, lens, return_hidden_states=True)

    T40 = out["log_probs"].shape[1]
    t_hid = {
        12: torch.randn(2, T40, 16),
        24: torch.randn(2, T40, 16),
    }
    valid = torch.arange(T40).unsqueeze(0) < out["lengths_40ms"].unsqueeze(1)
    aligned = torch.arange(T40).unsqueeze(0).expand(2, T40)
    kd_mask = torch.ones(2, T40)
    kd_mask[0, 5:8] = 0.0

    l12 = hidden_state_kd_loss(out["projected_hidden"][12], t_hid[12], aligned, valid, kd_mask=kd_mask)
    l24 = hidden_state_kd_loss(out["projected_hidden"][24], t_hid[24], aligned, valid, kd_mask=kd_mask)
    # Exact match -> 0 loss
    l_zero = hidden_state_kd_loss(out["projected_hidden"][12], out["projected_hidden"][12].detach(), aligned, valid)
    assert l_zero.item() < 1e-5
    (l12 + l24).backward()
    assert m.hidden_projectors["12"][1].weight.grad is not None
    assert m.hidden_projectors["24"][1].weight.grad is not None

    # Export ONNX and verify ZERO projector weights or nodes exist in graph
    onnx_path = tmp_path / "no_proj.onnx"
    export_v2_onnx(m, onnx_path, chunk=16, left=64)
    gm = onnx.load(str(onnx_path))
    all_names = [i.name for i in gm.graph.initializer] + [n.name for n in gm.graph.node]
    assert not any("hidden_projector" in name for name in all_names)


# ---------------------------------------------------------------------------
# 6. Dynamic Multi-Chunk Batching ({8, 16, 24, 32, -1} x {64, 128, 256})
# ---------------------------------------------------------------------------

def test_dynamic_multi_chunk_batching() -> None:
    torch.manual_seed(5)
    m = _make_tiny_student(chunk_sizes=(8, 16, 24, 32, -1), left_context_frames=(64, 128, 256))
    m.train()
    feats = torch.randn(2, 160, 80)
    lens = torch.tensor([160, 120])

    for cs in (8, 16, 24, 32, -1):
        for lf in (64, 128, 256):
            m.zero_grad(set_to_none=True)
            m.set_chunk_override(cs, lf)
            out = m(feats, lens)
            assert out["chunk_size"] == cs
            loss = out["log_probs"].sum() + out["inter1_log_probs"].sum() + out["timing_log_probs"].sum()
            assert torch.isfinite(loss)
            loss.backward()


# ---------------------------------------------------------------------------
# 7. Dual-Teacher (Super-Teacher + Causal Full) Loss Path for Lite
# ---------------------------------------------------------------------------

def test_dual_teacher_loss_path_for_lite() -> None:
    torch.manual_seed(9)
    # Causal "full" teacher (frozen) + "lite" student with both super-teacher and causal-teacher projectors
    causal_teacher = _make_tiny_student(teacher_hidden_spec={}, causal_hidden_spec={}).eval()
    for p in causal_teacher.parameters():
        p.requires_grad = False

    lite = _make_tiny_student(
        teacher_hidden_spec={12: 24},
        causal_hidden_spec={3: causal_teacher.encoder_dims[3], -1: causal_teacher.full_dim},
    ).train()

    feats = torch.randn(2, 120, 80)
    lens = torch.tensor([120, 96])
    cs, lf = 16, 64
    causal_teacher.set_chunk_override(cs, lf)
    lite.set_chunk_override(cs, lf)

    with torch.no_grad():
        ct_out = causal_teacher(feats, lens, return_raw_taps=True)
    st_out = lite(feats, lens, return_hidden_states=True)

    # Synthesize packed -> unpacked Super-Teacher targets (verifying exact Phase 1.2 interop!)
    T40 = int(st_out["log_probs"].shape[1])
    T20 = int(st_out["timing_log_probs"].shape[1])
    packed_list = []
    for b in range(2):
        l40 = int(st_out["lengths_40ms"][b])
        l20 = int(st_out["lengths_20ms"][b])
        packed = pack_teacher_targets(
            log_probs_40ms=F.log_softmax(torch.randn(l40, VOCAB_SIZE), dim=-1),
            hidden_40ms={12: torch.randn(l40, 24)},
            timing_log_probs_20ms=F.log_softmax(torch.randn(l20, VOCAB_SIZE), dim=-1),
            gem_logits_20ms=torch.randn(l20, 2),
            boundary_logits_20ms=torch.randn(l20),
            conf_logits_20ms=torch.randn(l20),
            tafkheem_logits_20ms=torch.randn(l20, 3),
            ghunna_logits_20ms=torch.randn(l20, 3),
            qalqalah_logits_20ms=torch.randn(l20, 3),
        )
        packed_list.append(unpack_teacher_targets(packed))

    from torch.nn.utils.rnn import pad_sequence

    teacher_batch = {
        "lengths_40ms": torch.tensor([x["n_frames_40ms"] for x in packed_list], dtype=torch.long),
        "lengths_20ms": torch.tensor([x["n_frames_20ms"] for x in packed_list], dtype=torch.long),
        "log_probs_40ms": pad_sequence([torch.from_numpy(x["log_probs_40ms"].astype("float32")) for x in packed_list], batch_first=True),
        "hidden_40ms": {12: pad_sequence([torch.from_numpy(x["hidden_40ms"][12].astype("float32")) for x in packed_list], batch_first=True)},
        "timing_topk_ids_20ms": pad_sequence([torch.from_numpy(x["timing_topk_ids_20ms"].astype("int64")) for x in packed_list], batch_first=True),
        "timing_topk_p_20ms": pad_sequence([torch.from_numpy(x["timing_topk_p_20ms"].astype("float32")) for x in packed_list], batch_first=True),
        "gem_p1_20ms": pad_sequence([torch.from_numpy(x["gem_p1_20ms"].astype("float32")) for x in packed_list], batch_first=True),
        "boundary_p_20ms": pad_sequence([torch.from_numpy(x["boundary_p_20ms"].astype("float32")) for x in packed_list], batch_first=True),
        "conf_p_20ms": pad_sequence([torch.from_numpy(x["conf_p_20ms"].astype("float32")) for x in packed_list], batch_first=True),
        "tafkheem_p_20ms": pad_sequence([torch.from_numpy(x["tafkheem_p_20ms"].astype("float32")) for x in packed_list], batch_first=True),
        "ghunna_p_20ms": pad_sequence([torch.from_numpy(x["ghunna_p_20ms"].astype("float32")) for x in packed_list], batch_first=True),
        "qalqalah_p_20ms": pad_sequence([torch.from_numpy(x["qalqalah_p_20ms"].astype("float32")) for x in packed_list], batch_first=True),
    }

    crit = StudentDistillationCriterion(StudentLossWeights(kd_mode="posterior_hidden"))
    targets_list = [[3, 32, 13, 1, 24, 34, 27], [3, 31, 25, 1, 11, 31]]
    ctc_cat = torch.tensor([t for s in targets_list for t in s], dtype=torch.long)
    ctc_lens = torch.tensor([len(s) for s in targets_list], dtype=torch.long)
    kd_mask = torch.ones(2, T40)
    kd_mask[0, 3:6] = 0.0

    losses = crit(
        st_out,
        ctc_cat,
        ctc_lens,
        targets_list=targets_list,
        teacher_batch=teacher_batch,
        causal_teacher_outputs=ct_out,
        kd_mask_40ms=kd_mask,
        step=10,
    )
    for key in (
        "loss", "ctc", "inter1_ctc", "kd_post", "kd_hidden",
        "aux_timing", "aux_gem", "aux_boundary", "aux_conf",
        "causal_kd_post", "causal_kd_inter1", "causal_kd_hidden", "causal_kd_aux",
    ):
        assert key in losses, f"missing loss term {key}"
        assert torch.isfinite(losses[key]), f"non-finite {key}: {losses[key]}"

    losses["loss"].backward()
    assert lite.causal_hidden_projectors["final"][1].weight.grad is not None
    assert lite.hidden_projectors["12"][1].weight.grad is not None
    assert all(p.grad is None for p in causal_teacher.parameters())


# ---------------------------------------------------------------------------
# 8. Phase 2 / Phase 3 Trainer Modes, Blocklist Firewall & Local Smoke Run
# ---------------------------------------------------------------------------

def test_trainer_stages_blocklist_and_smoke_loop(tmp_path: Path) -> None:
    # Stage bucket mixtures
    w_pre = resolve_stage_bucket_weights({"stage": "pretrain_arabic"})
    assert "e3pp" not in w_pre and abs(sum(w_pre.values()) - 1.0) < 1e-6

    w_ft = resolve_stage_bucket_weights({"stage": "finetune", "e3pp_word_ratio": 0.20})
    assert abs(w_ft["e3pp"] - 0.20) < 1e-6 and abs(sum(w_ft.values()) - 1.0) < 1e-6

    w_la = resolve_stage_bucket_weights({"stage": "learner_adapt", "learner_share": 0.15})
    assert abs(w_la["learner_real"] - 0.15) < 1e-6 and abs(sum(w_la.values()) - 1.0) < 1e-6

    # Blocklist & holdout enforcement
    bl = load_blocklist_sets(ROOT / "tools/bench_v2_blocklist.json")
    assert is_blocked_entry({"source": "Quran-Lab/tajweedformer-v4", "uid": "x"}, bl)
    assert is_blocked_entry({"source": "IqraEval/QuranMB.v2", "uid": "x"}, bl)
    assert not is_blocked_entry({"source": "obadx/muaalem-annotated-v3", "uid": "clean-ok", "reciter_id": "ok_reciter"}, bl)
    assert "field-eval-v2" in FORBIDDEN_HOLDOUT_SPLITS and "field-eval-v2" not in ALLOWED_DEV_SPLITS
    assert "field-dev-v2" in ALLOWED_DEV_SPLITS and "gold-dev" in ALLOWED_DEV_SPLITS

    # End-to-end 2-epoch local smoke run (ckpt save + averaging + c16 & c24 eval)
    from v2_student_train import DEFAULTS

    cfg = {
        **DEFAULTS,
        "name": "smoke-unit",
        "size": "tiny",
        "stage": "finetune",
        "out_root": str(tmp_path),
        "manifest_path": str(tmp_path / "missing.json"),
        "shards_root": str(tmp_path / "missing_shards"),
        "blocklist_path": str(ROOT / "tools/bench_v2_blocklist.json"),
        "ref_v3_path": str(ROOT / "packages/core/assets/ref-v3.json"),
        "epochs": 2,
        "max_steps": 0,
        "max_batch_s_per_gpu": 10.0,
        "eval_chunks": "16,24",
        "eval_left": 64,
        "eval_every": 0,
        "ckpt_every": 2,
        "log_every": 1,
        "avg_last_k": 2,
        "smoke": True,
    }
    res = run_ddp_worker(cfg)
    assert res["step"] >= 2
    assert Path(res["ckpt_latest"]).exists()
    assert res["ckpt_avg"] is not None and Path(res["ckpt_avg"]).exists()
    assert res["training_sources"]
    ck_avg = torch.load(res["ckpt_avg"], map_location="cpu", weights_only=False)
    assert ck_avg["training_sources"] == res["training_sources"]
    assert "c16_l64" in res["final_eval"]["splits"]["gold-dev"]
    assert "c24_l64" in res["final_eval"]["splits"]["gold-dev"]


# ---------------------------------------------------------------------------
# 9. ONNX Export + ONNX Runtime Streaming Parity + Selective Int8 Quantization
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chunk,left,export_art", [(16, 64, False), (24, 128, True)])
def test_onnx_export_streaming_parity_and_selective_int8(
    tmp_path: Path,
    chunk: int,
    left: int,
    export_art: bool,
) -> None:
    torch.manual_seed(13)
    m = _make_tiny_student(enable_articulatory_heads=True, teacher_hidden_spec={12: 32})
    m.eval()

    rng = np.random.default_rng(42)
    feats = compute_kaldi_fbank(rng.standard_normal(int(1.9 * 16_000)).astype(np.float32) * 0.1)

    fp32_path = tmp_path / f"model_c{chunk}.onnx"
    po_path = tmp_path / f"primary_c{chunk}.onnx"
    q_sel_path = tmp_path / f"model_c{chunk}_int8_sel.onnx"
    q_auto_path = tmp_path / f"model_c{chunk}_int8_auto.onnx"

    exp = export_v2_onnx(m, fp32_path, chunk=chunk, left=left, export_articulatory=export_art)
    export_v2_onnx(m, po_path, chunk=chunk, left=left, primary_only=True)

    expected_heads = ["log_probs", "inter1_log_probs", "timing_log_probs", "gem", "boundary", "conf"]
    if export_art:
        expected_heads += ["tafkheem", "ghunna", "qalqalah"]
    assert exp["head_names"] == expected_heads

    # Verify exact streaming parity between PyTorch and ONNX Runtime across ALL heads!
    parity = verify_streaming_parity(
        m,
        fp32_path,
        [("clip-0", feats)],
        exp["states"],
        exp["head_names"],
        chunk=chunk,
        left=left,
        export_articulatory=export_art,
    )
    assert parity["per_onnx_vs_torch"] == 0.0
    assert parity["inter1_per_onnx_vs_torch"] == 0.0
    assert parity["max_abs_diff_overall"] < 1e-4, f"max_abs_diff={parity['worst_abs_diff_by_head']}"

    # Verify selective int8 quantization protects encoder_embed (/out/MatMul) & small head projections
    # while quantizing encoder stack MatMuls to MatMulInteger!
    sensitive = find_sensitive_matmul_nodes(fp32_path)
    assert any("out/matmul" in s.lower() or "encoder_embed" in s.lower() for s in sensitive), sensitive
    assert any("ctc_output" in s.lower() for s in sensitive), sensitive
    assert any("timing_head" in s.lower() for s in sensitive), sensitive

    q_sel = quantize_selective_int8(
        fp32_path,
        q_sel_path,
        mode="selective",
        eval_feats=[("clip-0", feats)],
        states=exp["states"],
        head_names=exp["head_names"],
        chunk=chunk,
        target_mb=5.0,
    )
    assert q_sel_path.exists()
    assert q_sel["mode_used"] == "selective"
    assert q_sel["excluded_nodes_count"] == len(sensitive)
    assert q_sel["meets_size_target"] is True
    q_graph = onnx.load(str(q_sel_path))
    assert any(n.op_type == "MatMulInteger" for n in q_graph.graph.node)

    # Quantized graph runs cleanly end-to-end in ONNX Runtime with finite outputs on all heads
    q_out = stream_v2_onnx(q_sel_path, feats, exp["states"], exp["head_names"], chunk=chunk)
    assert set(q_out.keys()) == set(expected_heads)
    for h, arr in q_out.items():
        assert np.isfinite(arr).all(), f"non-finite quantized output on {h}"

    # Auto mode runs cleanly
    q_auto = quantize_selective_int8(
        fp32_path,
        q_auto_path,
        mode="auto",
        eval_feats=[("clip-0", feats)],
        states=exp["states"],
        head_names=exp["head_names"],
        chunk=chunk,
    )
    assert q_auto["mode_used"] in ("full", "selective")

    # CPU RTF overhead benchmark
    rtf = benchmark_cpu_rtf(fp32_path, po_path, exp["states"], chunk=chunk, n_warmup=1, n_chunks=5)
    assert rtf["multihead"]["rtf"] > 0 and rtf["primary_only"]["rtf"] > 0

    # v2 Manifest validation (including trainingSources provenance)
    manifest = build_v2_manifest(
        f"tiny-c{chunk}-int8",
        q_sel_path,
        exp,
        profile="tiny",
        vocab="ref_v3",
        fmt="onnx-int8-selective",
        train_step=100,
        excluded_nodes=q_sel["excluded_nodes"],
        training_sources=[
            {"id": "tarteel-ai/tlog", "license": "cc-by-4.0", "manifestSha256": "a" * 64},
            {"id": "obadx/muaalem-annotated-v3", "license": "mit", "manifestSha256": "a" * 64},
        ],
    )
    assert manifest["schema"] == 2
    assert manifest["vocab"] == "tilawa-atomic-v3"
    assert manifest["vocabSize"] == 38
    assert manifest["chunkSize"] == chunk
    assert manifest["leftContext"] == left
    assert set(manifest["heads"].keys()) == set(expected_heads)
    assert len(manifest["sha256"]) == 64
    assert [s["id"] for s in manifest["trainingSources"]] == ["obadx/muaalem-annotated-v3", "tarteel-ai/tlog"]


def test_training_sources_provenance_roundtrip_and_license_firewall(tmp_path: Path) -> None:
    import hashlib
    import v2_phase5_eval as p5

    corpus_doc = {
        "schema": "tilawa-corpus-v2/1",
        "sources": [
            {"source": "tarteel-ai/tlog", "license": "cc-by-4.0", "status": "ok", "utterances": 100},
            {"source": "obadx/muaalem-annotated-v3", "license": "mit", "status": "ok", "utterances": 50},
            {"source": "Quran-Lab/tajweedformer-v4", "license": "NPL-1.3", "status": "skipped", "utterances": 0},
        ],
    }
    corpus_path = tmp_path / "corpus-v2.json"
    corpus_bytes = json.dumps(corpus_doc).encode("utf-8")
    corpus_path.write_bytes(corpus_bytes)
    expected_sha = hashlib.sha256(corpus_bytes).hexdigest()

    entries = [
        {"uid": "u1", "source": "tarteel-ai/tlog"},
        {"uid": "u2", "source": "obadx/muaalem-annotated-v3"},
    ]
    cfg = {
        "manifest_path": str(corpus_path),
        "blocklist_path": str(ROOT / "tools/bench_v2_blocklist.json"),
    }
    sources = collect_training_sources(entries, cfg)
    assert sources == [
        {"id": "obadx/muaalem-annotated-v3", "license": "mit", "manifestSha256": expected_sha},
        {"id": "tarteel-ai/tlog", "license": "cc-by-4.0", "manifestSha256": expected_sha},
    ]

    # Forbidden source fails closed in both trainer and exporter
    with pytest.raises(ValueError, match="license firewall"):
        collect_training_sources([{"uid": "bad", "source": "Quran-Lab/zipformer_p-arabic-v3"}], cfg)
    with pytest.raises(ValueError, match="license firewall"):
        verify_training_sources([{"id": "IqraEval/QuranMB.v2", "license": "cc-by-nc-4.0"}])

    # Checkpoint -> export manifest -> Phase 5 license_audit passes clean-room automatically
    ck = {"training_sources": sources, "cfg": cfg}
    extracted = extract_training_sources(ck)
    assert extracted == sources

    # Fallback extraction from corpus-v2.json when older checkpoint lacks training_sources
    fallback = extract_training_sources({"cfg": cfg}, corpus_manifest=corpus_path)
    assert fallback == sources

    bl = json.loads((ROOT / "tools/bench_v2_blocklist.json").read_text(encoding="utf-8"))
    ref_v3 = json.loads((ROOT / "packages/core/assets/ref-v3.json").read_text(encoding="utf-8"))
    audit = p5.license_audit(ref_v3, "MIT License\n", [{"key": "full-c16", "trainingSources": extracted}], bl)
    assert audit["cleanRoom"] is True


# ---------------------------------------------------------------------------
# 10. Phase 3: KD tempo warp, left=256 eval/export, silence-pad batch budgeting
# ---------------------------------------------------------------------------

def _spiky_teacher(T40: int = 50, seed: int = 3) -> tuple[dict, list[int]]:
    rng = np.random.default_rng(seed)
    T20 = 2 * T40
    logits = np.zeros((T40, VOCAB_SIZE), np.float32)
    logits[:, 0] = 10.0  # blank everywhere ...
    spikes = list(range(3, T40 - 2, 5))  # ... with one-frame spikes >= 5 frames apart
    ids = [int(rng.integers(2, VOCAB_SIZE)) for _ in spikes]
    for t, i in zip(spikes, ids):
        logits[t, i] = 20.0
    lp = torch.from_numpy(logits).log_softmax(-1).numpy().astype(np.float16)
    rec = {
        "n_frames_40ms": T40, "n_frames_20ms": T20, "log_probs_40ms": lp,
        "hidden_40ms": {12: np.repeat(np.arange(T40, dtype=np.float16)[:, None], 4, 1)},
        "timing_ids_20ms": rng.integers(0, VOCAB_SIZE, T20).astype(np.uint8),
        "timing_topk_ids_20ms": rng.integers(0, VOCAB_SIZE, (T20, 4)).astype(np.uint8),
        "timing_topk_p_20ms": np.full((T20, 4), .25, np.float16),
        "boundary_p_20ms": (rng.random(T20) > .8).astype(np.float16),
        "gem_p1_20ms": np.linspace(0, 1, T20).astype(np.float16),
        "conf_p_20ms": np.full(T20, .7, np.float16),
        "tafkheem_p_20ms": np.full((T20, 3), 1 / 3, np.float32),
    }
    return rec, ids


@pytest.mark.parametrize("factor", [1.25, 0.85])
def test_warp_teacher_targets_speed_and_slowdown(factor: float) -> None:
    from v2_student_train import _warp_teacher_targets

    rec, ids = _spiky_teacher()
    snapshot = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in rec.items() if k != "hidden_40ms"}
    hidden_snapshot = rec["hidden_40ms"][12].copy()
    T40 = round(50 / factor)
    T20 = 2 * T40
    out = _warp_teacher_targets(rec, T40, T20)

    assert (out["n_frames_40ms"], out["n_frames_20ms"]) == (T40, T20)
    assert out["log_probs_40ms"].shape == (T40, VOCAB_SIZE) and out["hidden_40ms"][12].shape == (T40, 4)
    for k in ("timing_ids_20ms", "timing_topk_ids_20ms", "timing_topk_p_20ms", "boundary_p_20ms",
              "gem_p1_20ms", "conf_p_20ms", "tafkheem_p_20ms"):
        assert out[k].shape[0] == T20 and out[k].dtype == rec[k].dtype, k

    lp = out["log_probs_40ms"].astype(np.float32)
    assert np.isfinite(lp).all()
    np.testing.assert_allclose(torch.from_numpy(lp).logsumexp(-1).numpy(), 0.0, atol=1e-2)
    # Nearest-neighbour: every warped row is an exact cached row; spikes stay sharp and in order.
    rows = {r.tobytes() for r in rec["log_probs_40ms"]}
    assert all(r.tobytes() in rows for r in out["log_probs_40ms"])
    am = lp.argmax(-1)
    collapsed = [int(a) for j, a in enumerate(am) if a != 0 and (j == 0 or am[j - 1] != a)]
    assert collapsed == ids
    assert np.isin(out["boundary_p_20ms"], [0.0, 1.0]).all()  # discrete stays discrete

    # Linear: a ramp stays a (rescaled) ramp.
    pos = np.clip((np.arange(T40) + .5) * (50 / T40) - .5, 0, 49)
    np.testing.assert_allclose(out["hidden_40ms"][12][:, 0].astype(np.float32), pos, atol=0.05)
    assert np.all(np.diff(out["gem_p1_20ms"].astype(np.float32)) >= -1e-3)

    # Pure: cached record untouched, identity when counts already match.
    for k, v in snapshot.items():
        if isinstance(v, np.ndarray):
            np.testing.assert_array_equal(rec[k], v)
        else:
            assert rec[k] == v
    np.testing.assert_array_equal(rec["hidden_40ms"][12], hidden_snapshot)
    assert _warp_teacher_targets(rec, 50, 100) is rec


def test_bucket_sampler_budgets_silence_padding() -> None:
    from v2_student_train import BucketBalancedBatchSampler

    short = [{"uid": f"s{i}", "duration_s": 2.0, "bucket_canonical": "clean_mushaf"} for i in range(40)]
    longc = [{"uid": f"l{i}", "duration_s": 29.0, "bucket_canonical": "clean_mushaf"} for i in range(8)]
    w = {"clean_mushaf": 1.0}

    def plan(entries, pad):
        s = BucketBalancedBatchSampler(entries, bucket_weights=w, max_batch_s=60.0, shuffle=False,
                                       duration_pad_s=pad, max_clip_s=30.0)
        return list(s)

    assert {len(b) for b in plan(short, 0.0)} == {30, 10}
    padded = plan(short, 1.5)
    assert max(len(b) for b in padded) == 17  # 17 * 3.5 s <= 60 s
    assert all(len(b) * 3.5 <= 60.0 for b in padded) and sum(map(len, padded)) == 40
    # Long clips: padding is capped at max_clip_s, so their batches are unchanged.
    assert [len(b) for b in plan(longc, 1.5)] == [len(b) for b in plan(longc, 0.0)] == [2, 2, 2, 2]


def test_eval_lefts_keys_every_chunk_left_pair(tmp_path: Path) -> None:
    from v2_student_train import DEFAULTS

    cfg = {
        **DEFAULTS, "name": "smoke-lefts", "size": "tiny", "out_root": str(tmp_path),
        "manifest_path": str(tmp_path / "missing.json"), "shards_root": str(tmp_path / "missing_shards"),
        "blocklist_path": str(ROOT / "tools/bench_v2_blocklist.json"),
        "ref_v3_path": str(ROOT / "packages/core/assets/ref-v3.json"),
        "epochs": 1, "max_steps": 1, "max_batch_s_per_gpu": 10.0, "eval_chunks": "16",
        "eval_left": 64, "eval_lefts": "128,256", "eval_every": 0, "eval_each_epoch": False,
        "log_every": 1, "smoke": True,
    }
    res = run_ddp_worker(cfg)
    assert set(res["final_eval"]["splits"]["gold-dev"]) == {"c16_l128", "c16_l256"}


@pytest.mark.parametrize("chunk", [16, 24])
def test_onnx_export_streaming_parity_left256(tmp_path: Path, chunk: int) -> None:
    torch.manual_seed(13)
    m = _make_tiny_student(enable_articulatory_heads=True, teacher_hidden_spec={12: 32})
    m.eval()
    # 7 s so the 256-frame (5.12 s) left cache actually fills and wraps.
    feats = compute_kaldi_fbank(np.random.default_rng(5).standard_normal(7 * 16_000).astype(np.float32) * 0.1)
    path = tmp_path / f"model_c{chunk}_l256.onnx"
    exp = export_v2_onnx(m, path, chunk=chunk, left=256)
    assert exp["left"] == 256
    parity = verify_streaming_parity(m, path, [("clip-0", feats)], exp["states"], exp["head_names"],
                                     chunk=chunk, left=256)
    assert parity["per_onnx_vs_torch"] == 0.0
    assert parity["max_abs_diff_overall"] < 1e-4, parity["worst_abs_diff_by_head"]
    manifest = build_v2_manifest(f"tiny-c{chunk}-l256", path, exp, profile="tiny")
    assert manifest["leftContext"] == 256 and manifest["chunkSize"] == chunk


# ---------------------------------------------------------------------------
# 11. Phase 3.1b: learner Super-Teacher targets, checkpoint init, CLI
# ---------------------------------------------------------------------------

def _write_target_store(root: Path, uids: list[str], *, with_index: bool) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from v2_training_data import write_teacher_index

    T40, T20 = 6, 12
    rows = [{"uid": uid, "teacher_ids": [3, 1, 24], **pack_teacher_targets(
        log_probs_40ms=torch.randn(T40, VOCAB_SIZE).log_softmax(-1), hidden_40ms={},
        timing_log_probs_20ms=torch.randn(T20, VOCAB_SIZE).log_softmax(-1),
        gem_logits_20ms=torch.randn(T20, 2), boundary_logits_20ms=torch.randn(T20),
        conf_logits_20ms=torch.randn(T20))} for uid in uids]
    root.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), root / "shard.parquet", row_group_size=1)
    if with_index:
        write_teacher_index(root, [root / "shard.parquet"])


@pytest.mark.parametrize("learner_index", [True, False])
def test_teacher_target_store_chains_learner_targets(tmp_path: Path, learner_index: bool) -> None:
    from v2_student_train import TeacherTargetStore

    primary, learners = tmp_path / "v2-r1", tmp_path / "v2-r1-learners"
    _write_target_store(primary, ["a", "b"], with_index=True)
    _write_target_store(learners, ["help-1"], with_index=learner_index)

    store = TeacherTargetStore(primary, extra_dirs=[learners])
    assert len(store) == 3
    assert "a" in store and "help-1" in store and "zz" not in store
    assert store.get("help-1")["n_frames_40ms"] == 6 and store.get("b")["n_frames_20ms"] == 12
    assert store.get("zz") is None
    assert len(TeacherTargetStore(primary)) == 2
    assert len(TeacherTargetStore(primary, extra_dirs=["", tmp_path / "missing"])) == 2

    _write_target_store(tmp_path / "clash", ["a"], with_index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        TeacherTargetStore(primary, extra_dirs=[tmp_path / "clash"])


def test_learner_adapt_checkpoint_init_restores_every_trained_head(tmp_path: Path) -> None:
    from v2_student_train import apply_init_weights

    torch.manual_seed(0)
    src = _make_tiny_student()
    ckpt = tmp_path / "finetuned.pt"
    torch.save({"model": src.state_dict()}, ckpt)
    expected = src.state_dict()

    torch.manual_seed(1)
    adapted = _make_tiny_student()
    info = apply_init_weights(adapted, {"init": "checkpoint", "init_ckpt": str(ckpt),
                                        "stage": "learner_adapt", "size": "tiny"})
    assert info["unexpected_keys"] == []
    assert all(torch.equal(v, expected[k]) for k, v in adapted.state_dict().items())

    torch.manual_seed(1)
    encoder_only = _make_tiny_student()
    apply_init_weights(encoder_only, {"init": "arabic_pretrain", "init_ckpt": str(ckpt),
                                      "stage": "finetune", "size": "tiny"})
    got = encoder_only.state_dict()
    assert all(torch.equal(got[k], expected[k]) for k in got if k.startswith(("encoder_embed.", "encoder.")))
    heads = [k for k in got if k.startswith(("ctc_output.", "timing_head.", "gem_head.")) and got[k].dim() == 2]
    assert heads and not any(torch.equal(got[k], expected[k]) for k in heads)


def test_learner_targets_dir_cli_and_config() -> None:
    from v2_student_train import DEFAULTS, _build_arg_parser, resolve_config

    assert DEFAULTS["learner_targets_dir"] == ""
    args = _build_arg_parser().parse_args(["--stage", "learner_adapt", "--init", "checkpoint",
                                           "--init-ckpt", "/c.pt", "--learner-targets-dir", "/data/x"])
    assert (args.learner_targets_dir, args.init, args.stage) == ("/data/x", "checkpoint", "learner_adapt")
    assert _build_arg_parser().parse_args([]).learner_targets_dir == ""
    cfg = resolve_config({"stage": "learner_adapt", "init": "checkpoint", "init_ckpt": "/c.pt",
                          "learner_targets_dir": "/data/x"})
    assert cfg["learner_targets_dir"] == "/data/x"
    with pytest.raises(ValueError, match="init_ckpt"):
        resolve_config({"init": "checkpoint"})
