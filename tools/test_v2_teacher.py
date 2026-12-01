# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "transformers", "numpy", "scipy", "pyarrow", "pytest"]
# ///
"""Local unit tests for Tilawa v2 Phase 1.2 Super-Teacher model, training, and extraction.

Runs fast on CPU using a tiny dummy `Wav2Vec2BertConfig` (zero 600M weight download).

    uv run --python 3.12 --with torch --with transformers --with numpy --with scipy --with pyarrow --with pytest \\
        pytest tools/test_v2_teacher.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertConfig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "modal"))

from v2_teacher_extract import run_extraction_on_rows  # noqa: E402
from v2_teacher_model import (  # noqa: E402
    BLANK_ID,
    VOCAB_SIZE,
    WORD_BOUNDARY_ID,
    HiddenStateProjector,
    LossWeights,
    StreamingCovariancePCA,
    SuperTeacherConfig,
    SuperTeacherCriterion,
    SuperTeacherModel,
    average_state_dicts,
    build_online_20ms_targets,
    corpus_per,
    ctc_greedy_decode,
    ctc_viterbi_align,
    decode_ref_v3_compact,
    downsample_lengths_2x,
    encode_ref_v3_compact,
    estimate_storage_budget,
    extract_word_cuts_ms,
    pack_teacher_targets,
    snr_to_conf_target,
    unpack_teacher_targets,
    verify_ref_v3_json,
)
from v2_teacher_train import (  # noqa: E402
    ALLOWED_DEV_SPLITS,
    DEFAULT_BUCKET_WEIGHTS,
    FORBIDDEN_HOLDOUT_SPLITS,
    BucketBalancedBatchSampler,
    TeacherAugmenter,
    evaluate_split,
    CorpusV2Dataset,
    is_blocked_entry,
    load_blocklist_sets,
    load_corpus_manifest,
    make_synthetic_smoke_entries,
)


def _make_tiny_teacher(
    *,
    hidden_size: int = 64,
    num_layers: int = 4,
    distill_layers: tuple[int, ...] = (2, 4),
    enable_articulatory_heads: bool = True,
    hidden_proj_dim: int = 0,
) -> SuperTeacherModel:
    bcfg = Wav2Vec2BertConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        intermediate_size=hidden_size * 2,
        conv_depthwise_kernel_size=7,
        feature_projection_input_dim=160,
    )
    tcfg = SuperTeacherConfig(
        distill_layers=distill_layers,
        enable_articulatory_heads=enable_articulatory_heads,
        hidden_proj_dim=hidden_proj_dim,
    )
    return SuperTeacherModel.from_backbone_config(bcfg, tcfg)


# ---------------------------------------------------------------------------
# 1. Frozen ref-v3 Contract & Exact 600M Parameter Count (on meta device)
# ---------------------------------------------------------------------------

def test_ref_v3_contract_matches_frozen_json() -> None:
    ref_path = ROOT / "packages/core/assets/ref-v3.json"
    doc = verify_ref_v3_json(ref_path)
    assert doc["inventory"]["size"] == VOCAB_SIZE == 38

    sample = "بiسمi|لAهi|رaحمAنi|رaحIم"
    ids = encode_ref_v3_compact(sample)
    assert decode_ref_v3_compact(ids) == sample
    assert WORD_BOUNDARY_ID in ids
    assert BLANK_ID not in ids

    assert ctc_greedy_decode([0, 3, 3, 0, 32, 0, 1, 1, 0, 24]) == [3, 32, 1, 24]
    assert corpus_per([([3, 32, 1, 24], [3, 32, 1, 24])]) == 0.0
    assert corpus_per([([3, 32, 24], [3, 32, 1, 24])], strip_word_boundary=True) == 0.0


def test_full_600m_architecture_parameter_count_on_meta_device() -> None:
    """Verify exact 600M w2v-bert-2.0 multi-head parameter counts without downloading weights."""
    # First-importing the model module under a meta device breaks torch._dynamo init.
    from transformers import Wav2Vec2BertModel  # noqa: F401
    with torch.device("meta"):
        full_cfg = Wav2Vec2BertConfig()  # 24 layers, D=1024, 16 heads, 4096 FFN
        tcfg = SuperTeacherConfig(distill_layers=(12, 24), enable_articulatory_heads=True)
        model = SuperTeacherModel.from_backbone_config(full_cfg, tcfg)
        summary = model.parameter_summary()

    assert summary["backbone_params"] > 550_000_000
    assert summary["backbone_params"] < 620_000_000
    # 40ms Conv1d(1024,1024,k=3) + LN + Linear(1024,38) + 20ms heads (~3.24M)
    assert 3_000_000 < summary["head_params"] < 4_000_000
    assert summary["total_params"] == summary["backbone_params"] + summary["head_params"]
    assert model.config.distill_layers == (12, 24)


# ---------------------------------------------------------------------------
# 2. Exact Output Shapes (40 ms vs 20 ms) & Padding Hygiene
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lengths_20", [[50, 37, 25], [49, 49], [17, 64, 33]])
def test_forward_exact_shapes_40ms_20ms_and_hidden_masking(lengths_20: list[int]) -> None:
    torch.manual_seed(0)
    model = _make_tiny_teacher(hidden_size=64, num_layers=4, distill_layers=(2, 4), enable_articulatory_heads=True)
    model.eval()

    B = len(lengths_20)
    T20_max = max(lengths_20)
    T40_max = (T20_max + 1) // 2

    feats = torch.randn(B, T20_max, 160)
    mask = torch.zeros(B, T20_max, dtype=torch.long)
    for b, L in enumerate(lengths_20):
        mask[b, :L] = 1

    with torch.no_grad():
        out = model(feats, mask, return_hidden_states=True)

    assert out["log_probs"].shape == (B, T40_max, VOCAB_SIZE)
    assert out["timing_log_probs"].shape == (B, T20_max, VOCAB_SIZE)
    assert out["gem_logits"].shape == (B, T20_max, 2)
    assert out["boundary_logits"].shape == (B, T20_max)
    assert out["conf_logits"].shape == (B, T20_max)
    assert out["tafkheem_logits"].shape == (B, T20_max, 3)
    assert out["ghunna_logits"].shape == (B, T20_max, 3)
    assert out["qalqalah_logits"].shape == (B, T20_max, 3)

    expected_l40 = downsample_lengths_2x(torch.tensor(lengths_20))
    assert torch.equal(out["lengths_40ms"], expected_l40)
    assert torch.equal(out["lengths_20ms"], torch.tensor(lengths_20))

    # Probabilities normalize to 1.0 on every frame
    assert torch.allclose(out["log_probs"].exp().sum(dim=-1), torch.ones(B, T40_max), atol=1e-4)
    assert torch.allclose(out["timing_log_probs"].exp().sum(dim=-1), torch.ones(B, T20_max), atol=1e-4)

    # Intermediate hidden states match exact 40 ms grid and zero out padded tail frames
    assert set(out["hidden_40ms"].keys()) == {2, 4}
    for layer_idx, h in out["hidden_40ms"].items():
        assert h.shape == (B, T40_max, 64), f"layer {layer_idx} shape mismatch"
        assert torch.isfinite(h).all()
        for b, l40 in enumerate(expected_l40.tolist()):
            if l40 < T40_max:
                assert torch.all(h[b, l40:] == 0.0), f"layer {layer_idx} leaked non-zero pad frames"


def test_optional_articulatory_heads_disabled() -> None:
    model = _make_tiny_teacher(enable_articulatory_heads=False)
    feats = torch.randn(2, 30, 160)
    out = model(feats)
    assert "tafkheem_logits" not in out
    assert "ghunna_logits" not in out
    assert "qalqalah_logits" not in out
    assert out["log_probs"].shape == (2, 15, VOCAB_SIZE)


# ---------------------------------------------------------------------------
# 3. Online CTC Viterbi Forced Alignment, Non-Spiky Spans & Word Cuts
# ---------------------------------------------------------------------------

def test_ctc_viterbi_alignment_non_spiky_spans_and_word_cuts() -> None:
    # Construct synthetic 40 ms log-probs (T_40 = 30 -> T_20 = 60, 1.2s) with sharp peaks for:
    # Word 0: [3, 31, 13] at frames 3, 6, 9
    # Boundary `|`: [1] at frame 13
    # Word 1: [24, 34, 27] at frames 19, 22, 26 (leaving a 5-frame inter-word pause around `|`)
    T40, T20 = 30, 60
    targets = [3, 31, 13, 1, 24, 34, 27]
    logits = np.full((T40, VOCAB_SIZE), -6.0, dtype=np.float32)
    logits[:, BLANK_ID] = 2.0  # blank default
    peaks = {3: 3, 6: 31, 9: 13, 13: 1, 19: 24, 22: 34, 26: 27}
    for t, tok in peaks.items():
        logits[t, BLANK_ID] = -4.0
        logits[t, tok] = 6.0
    log_probs = torch.log_softmax(torch.from_numpy(logits), dim=-1)

    aln = ctc_viterbi_align(log_probs, targets, T_20=T20)
    assert not aln.used_fallback
    assert len(aln.token_spans_40ms) == len(targets)
    assert len(aln.token_spans_20ms) == len(targets)

    # Spans must be strictly ordered and non-overlapping
    prev_end = 0
    for s20, e20 in aln.token_spans_20ms:
        assert s20 >= prev_end
        assert e20 > s20
        assert e20 <= T20
        prev_end = e20

    # Within-word spans are contiguous (non-spiky occupancy: end of token 0 == start of token 1)
    assert aln.token_spans_40ms[0][1] == aln.token_spans_40ms[1][0]
    assert aln.token_spans_40ms[1][1] == aln.token_spans_40ms[2][0]

    # Leading & trailing silence stay uncovered (mapped to blank in build_online_20ms_targets)
    assert aln.token_spans_40ms[0][0] == 3
    assert aln.token_spans_40ms[-1][1] == 27

    # Frame-accurate word cuts
    cuts = extract_word_cuts_ms(targets, aln)
    assert len(cuts) == 2
    assert cuts[0]["word_idx"] == 0 and cuts[0]["n_tokens"] == 3
    assert cuts[1]["word_idx"] == 1 and cuts[1]["n_tokens"] == 3
    assert cuts[0]["start_ms"] == 3 * 40 == 120
    assert cuts[0]["end_ms"] <= cuts[1]["start_ms"]
    assert cuts[1]["end_ms"] == 27 * 40 == 1080
    assert 0.9 < cuts[0]["confidence"] <= 1.0


def test_ctc_viterbi_graceful_fallback_on_short_clip() -> None:
    # Clip with T_40 = 3 frames trying to align 10 tokens must fall back cleanly without NaNs
    lp = torch.log_softmax(torch.randn(3, VOCAB_SIZE), dim=-1)
    aln = ctc_viterbi_align(lp, [3, 31, 13, 25, 32, 1, 24, 34, 27, 32], T_20=6)
    assert aln.used_fallback
    assert len(aln.token_spans_20ms) == 10
    for s, e in aln.token_spans_20ms:
        assert 0 <= s < e <= 6


# ---------------------------------------------------------------------------
# 4. Stage A & Stage B Losses + Backward Pass (Zero NaNs on Padded Batches)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("step,expect_aux_active", [(0, False), (2500, True)])
def test_loss_and_backward_zero_nans_variable_lengths(step: int, expect_aux_active: bool) -> None:
    torch.manual_seed(7)
    model = _make_tiny_teacher(hidden_size=64, num_layers=4, distill_layers=(2, 4), enable_articulatory_heads=True)
    model.train()

    criterion = SuperTeacherCriterion(LossWeights(aux_warmup_steps=2000, aux_ramp_steps=500))

    # Variable-length batch WITH extra trailing padding beyond max valid length
    # (mirrors SeamlessM4TFeatureExtractor padding-to-multiple behavior)
    lengths_20 = [60, 43, 31]
    B = len(lengths_20)
    T20_max = max(lengths_20) + 4
    feats = torch.randn(B, T20_max, 160)
    mask = torch.zeros(B, T20_max, dtype=torch.long)
    for b, L in enumerate(lengths_20):
        mask[b, :L] = 1

    targets_list = [
        [3, 32, 13, 25, 32, 1, 24, 34, 27, 32],
        [2, 31, 24, 7, 31, 25, 9, 33],
        [11, 31, 3, 32],
    ]
    aux_list = [
        {
            "gem": [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            "tafkheem": [0, 0, 0, 0, 0, 0, 2, 2, 0, 0],
            "ghunna": [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            "qalqalah": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        },
        None,  # broad Arabic: no tajweed aux annotations
        {
            "gem": [0, 0, 1, 0],
            "tafkheem": [2, 0, 0, 0],
            "ghunna": [0, 0, 0, 0],
            "qalqalah": [0, 0, 1, 0],
        },
    ]
    conf_scalars = [0.96, 0.55, 0.82]

    ctc_targets = torch.tensor([t for seq in targets_list for t in seq], dtype=torch.long)
    ctc_lens = torch.tensor([len(seq) for seq in targets_list], dtype=torch.long)

    outputs = model(feats, mask, return_hidden_states=False, apply_spec_aug=True)
    losses = criterion(
        outputs,
        ctc_targets,
        ctc_lens,
        targets_list,
        aux_list=aux_list,
        conf_scalars=conf_scalars,
        step=step,
    )

    assert torch.isfinite(losses["loss"])
    for k, v in losses.items():
        assert torch.isfinite(v), f"Non-finite loss term {k}={v}"

    if expect_aux_active:
        assert float(losses["aux_scale"].item()) == 1.0
        assert float(losses["timing"].item()) > 0.0
        assert float(losses["boundary"].item()) > 0.0
        assert float(losses["gem"].item()) > 0.0
    else:
        assert float(losses["aux_scale"].item()) == 0.0
        assert float(losses["ctc"].item()) > 0.0
        assert float(losses["conf"].item()) > 0.0

    losses["loss"].backward()

    # Every trainable parameter must receive a finite gradient (critical for DDP find_unused_parameters=False!)
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient on {name} at step={step}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name} at step={step}"


def test_build_online_20ms_targets_masks_missing_aux_and_padding() -> None:
    lp = torch.log_softmax(torch.randn(2, 20, VOCAB_SIZE), dim=-1)
    l40 = torch.tensor([20, 12])
    l20 = torch.tensor([40, 23])
    targets = [[3, 31, 13, 1, 24, 34], [2, 31, 25]]
    aux = [{"gem": [0, 0, 1, 0, 0, 0], "tafkheem": None, "ghunna": None, "qalqalah": None}, None]

    t20, alns = build_online_20ms_targets(lp, l40, l20, targets, aux, [0.95, 0.40])
    assert len(alns) == 2
    assert t20["timing"].shape == (2, 40)
    # Padded tail of item 1 must be ignored (-100) and valid_20 False
    assert torch.all(t20["timing"][1, 23:] == -100)
    assert not bool(t20["valid_20"][1, 23:].any())
    # Missing aux on item 1 must be -100 everywhere; gem on item 0 has valid 0/1 inside [:40]
    assert torch.all(t20["gem"][1] == -100)
    assert bool((t20["gem"][0, :40] == 1).any())
    assert torch.all(t20["tafkheem"][0] == -100)
    # Conf scalars broadcast cleanly
    assert torch.allclose(t20["conf"][0, :40], torch.full((40,), 0.95))
    assert torch.allclose(t20["conf"][1, :23], torch.full((23,), 0.40))


# ---------------------------------------------------------------------------
# 5. fp16 Posterior & PCA Hidden-State Packing / Unpacking Round-Trip
# ---------------------------------------------------------------------------

def test_pca_and_fp16_pack_unpack_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    T40, T20, D_in, D_proj = 37, 74, 64, 16

    # Fit incremental PCA on synthetic correlated hidden states
    low_rank = rng.standard_normal((500, D_proj)).astype(np.float32)
    basis = rng.standard_normal((D_proj, D_in)).astype(np.float32)
    samples = low_rank @ basis + 0.01 * rng.standard_normal((500, D_in)).astype(np.float32)
    pca = StreamingCovariancePCA(D_in)
    pca.update(samples[:250])
    pca.update(samples[250:])
    fitted = pca.fit(D_proj)
    assert fitted["explained_variance_ratio"] > 0.99

    proj = HiddenStateProjector(fitted["mean"], fitted["components"])
    npz_path = tmp_path / "pca_l12.npz"
    proj.save_npz(npz_path, layer_idx=12, explained_ratio=float(fitted["explained_variance_ratio"]))
    proj_loaded = HiddenStateProjector.load_npz(npz_path)

    # Generate teacher outputs and test BOTH compact timing top-4 and full timing fp16
    lp40 = torch.log_softmax(torch.randn(T40, VOCAB_SIZE), dim=-1)
    tlp20 = torch.log_softmax(torch.randn(T20, VOCAB_SIZE), dim=-1)
    h12 = torch.from_numpy(samples[:T40])
    gem = torch.randn(T20, 2)
    bnd = torch.randn(T20)
    cnf = torch.randn(T20)
    tafk = torch.randn(T20, 3)
    ghun = torch.randn(T20, 3)
    qalq = torch.randn(T20, 3)

    packed = pack_teacher_targets(
        log_probs_40ms=lp40,
        hidden_40ms={12: h12},
        timing_log_probs_20ms=tlp20,
        gem_logits_20ms=gem,
        boundary_logits_20ms=bnd,
        conf_logits_20ms=cnf,
        tafkheem_logits_20ms=tafk,
        ghunna_logits_20ms=ghun,
        qalqalah_logits_20ms=qalq,
        projectors={12: proj_loaded},
        timing_topk=4,
        full_timing_fp16=False,
    )

    # Full-distribution fp16 log_probs must be exact 76 bytes/frame (ZERO truncation!)
    assert len(packed["log_probs_fp16"]) == T40 * VOCAB_SIZE * 2
    assert len(packed["hidden_l12_fp16"]) == T40 * D_proj * 2

    # Round-trip through real Parquet Zstd file
    pq_path = tmp_path / "targets.parquet"
    pq.write_table(pa.Table.from_pylist([packed]), pq_path, compression="zstd")
    row = pq.read_table(pq_path).to_pylist()[0]
    unpacked = unpack_teacher_targets(row)

    assert unpacked["log_probs_40ms"].shape == (T40, VOCAB_SIZE)
    assert unpacked["log_probs_40ms"].dtype == np.float16
    np.testing.assert_allclose(unpacked["log_probs_40ms"].astype(np.float32), lp40.numpy(), atol=1e-2)
    assert np.isfinite(unpacked["log_probs_40ms"]).all()

    assert unpacked["hidden_40ms"][12].shape == (T40, D_proj)
    assert unpacked["hidden_40ms"][12].dtype == np.float16
    reconstructed = proj_loaded.reconstruct(unpacked["hidden_40ms"][12])
    np.testing.assert_allclose(reconstructed, h12.numpy(), atol=0.15)

    assert unpacked["timing_ids_20ms"].shape == (T20,)
    assert unpacked["timing_topk_ids_20ms"].shape == (T20, 4)
    assert unpacked["timing_topk_p_20ms"].shape == (T20, 4)
    assert unpacked["gem_p1_20ms"].shape == (T20,)
    assert unpacked["boundary_p_20ms"].shape == (T20,)
    assert unpacked["conf_p_20ms"].shape == (T20,)
    assert unpacked["tafkheem_p_20ms"].shape == (T20, 3)
    np.testing.assert_allclose(unpacked["tafkheem_p_20ms"].sum(axis=-1), np.ones(T20), atol=0.02)

    # Also test full_timing_fp16=True mode
    packed_full = pack_teacher_targets(
        log_probs_40ms=lp40,
        hidden_40ms={12: h12},
        timing_log_probs_20ms=tlp20,
        gem_logits_20ms=gem,
        boundary_logits_20ms=bnd,
        conf_logits_20ms=cnf,
        projectors={12: proj_loaded},
        full_timing_fp16=True,
    )
    unpacked_full = unpack_teacher_targets(packed_full)
    assert unpacked_full["timing_log_probs_20ms"].shape == (T20, VOCAB_SIZE)


def test_end_to_end_extraction_rows_helper() -> None:
    model = _make_tiny_teacher(hidden_size=64, num_layers=4, distill_layers=(2, 4)).eval()
    fe = SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=16_000, num_mel_bins=80, padding_value=0.0, stride=2)
    rng = np.random.default_rng(1)
    waves = [rng.standard_normal(16_000).astype(np.float32) * 0.1, rng.standard_normal(24_000).astype(np.float32) * 0.1]
    rows = [
        {"uid": "u1", "bucket": "clean_mushaf", "source": "s1", "surah": 1, "ayah": 1, "ref_v3_ids": [3, 32, 13, 1, 24, 34]},
        {"uid": "u2", "bucket": "phone_crowd", "source": "s2", "surah": 1, "ayah": 2, "ref_v3_ids": [2, 31, 24, 7, 1, 24, 32]},
    ]
    packed_rows, stats = run_extraction_on_rows(model, fe, rows, waves, device=torch.device("cpu"))
    assert stats["rows"] == 2
    assert len(packed_rows) == 2
    for pr in packed_rows:
        u = unpack_teacher_targets(pr)
        assert u["log_probs_40ms"].shape[1] == VOCAB_SIZE
        cuts = json.loads(pr["word_cuts_ms"])
        assert len(cuts) == 2
        assert cuts[0]["end_ms"] <= cuts[1]["start_ms"]


# ---------------------------------------------------------------------------
# 6. Storage Budget Math for 5,000 Hours
# ---------------------------------------------------------------------------

def test_storage_budget_math_5000h() -> None:
    # Default recommended: full fp16 log_probs (38*2=76 B/f @ 25Hz) + 1 hidden layer @ 256d fp16 (512 B/f @ 25Hz)
    # + compact 20ms soft aux (1+12+6+9 = 28 B/f @ 50Hz) + metadata (~0.9 GB)
    b = estimate_storage_budget(5000.0, num_hidden_layers_exported=1, hidden_dim=256, timing_topk=4)
    assert b["frames_40ms"] == 450_000_000
    assert b["frames_20ms"] == 900_000_000
    assert b["bytes_per_frame_40ms_log_probs"] == 76
    assert b["bytes_per_frame_40ms_hidden"] == 512
    assert b["bytes_per_frame_20ms_aux"] == 28
    assert b["log_probs_gb"] == pytest.approx(34.20, abs=0.01)
    assert b["hidden_gb"] == pytest.approx(230.40, abs=0.01)
    assert b["aux_20ms_gb"] == pytest.approx(25.20, abs=0.01)
    assert b["total_gb"] == pytest.approx(290.70, abs=0.05)

    # Dual layer (12 & 24) @ 128d fp16 has identical total footprint to single layer @ 256d
    b_dual_128 = estimate_storage_budget(5000.0, num_hidden_layers_exported=2, hidden_dim=128, timing_topk=4)
    assert b_dual_128["total_gb"] == b["total_gb"]

    # Native 1024d single layer is 921.60 GB just for hidden states (shows why PCA-256 is essential)
    b_native = estimate_storage_budget(5000.0, num_hidden_layers_exported=1, hidden_dim=1024, timing_topk=4)
    assert b_native["hidden_gb"] == pytest.approx(921.60, abs=0.01)


# ---------------------------------------------------------------------------
# 7. Training Pipeline Helpers: Sampler, Firewall, Aug, Minimal-Pair Eval, Averaging
# ---------------------------------------------------------------------------

def test_bucket_balanced_sampler_proportions_and_ddp_parity() -> None:
    entries = []
    # Deliberately imbalanced raw pool (500 clean, 20 phone, 20 e3pp, 10 broad)
    counts = {"clean_mushaf": 500, "phone_crowd": 20, "e3pp": 20, "broad_arabic": 10}
    uid = 0
    for b, n in counts.items():
        for i in range(n):
            entries.append({"uid": f"{b}-{uid}", "bucket_canonical": b, "duration_s": 2.0 + (i % 4)})
            uid += 1

    # Single-rank check: sampled distribution must match DEFAULT_BUCKET_WEIGHTS closely
    s0 = BucketBalancedBatchSampler(entries, bucket_weights=DEFAULT_BUCKET_WEIGHTS, max_batch_s=24.0, epoch_size=1000, seed=42)
    seen = {b: 0 for b in counts}
    for batch in s0:
        for idx in batch:
            seen[entries[idx]["bucket_canonical"]] += 1
    total = sum(seen.values())
    assert abs(seen["phone_crowd"] / total - 0.425) < 0.02
    assert abs(seen["clean_mushaf"] / total - 0.325) < 0.02
    assert abs(seen["e3pp"] / total - 0.175) < 0.02
    assert abs(seen["broad_arabic"] / total - 0.075) < 0.02

    # 8-rank DDP parity: every rank gets the EXACT same batch count
    lens = [
        len(BucketBalancedBatchSampler(entries, max_batch_s=24.0, epoch_size=400, rank=r, world_size=8, seed=42))
        for r in range(8)
    ]
    assert len(set(lens)) == 1 and lens[0] > 0


def test_blocklist_firewall_and_dev_holdout_disjointness() -> None:
    assert ALLOWED_DEV_SPLITS.isdisjoint(FORBIDDEN_HOLDOUT_SPLITS)
    bl = load_blocklist_sets(ROOT / "tools/bench_v2_blocklist.json")
    assert len(bl["forbidden_patterns"]) >= 6
    assert len(bl["reciters"]) >= 47
    assert len(bl["uids"]) >= 191
    assert is_blocked_entry({"source": "Quran-Lab/tajweedformer-v4", "uid": "x", "reciter_id": "r"}, bl)
    assert is_blocked_entry({"source": "IqraEval/QuranMB.v2", "uid": "x", "reciter_id": "r"}, bl)
    assert is_blocked_entry({"source": "mp3quran", "uid": "x", "reciter_id": "Ibrahim Al-Asiri"}, bl)
    assert is_blocked_entry({"source": "private", "uid": "x", "reciter_id": "private-juz-1-13-speaker-01"}, bl)
    assert not is_blocked_entry({"source": "obadx/muaalem-annotated-v3", "uid": "ok_1", "reciter_id": "non_holdout_xyz"}, bl)


def test_snr_to_conf_monotonicity_and_augmenter(monkeypatch) -> None:
    c_clean = snr_to_conf_target(None, is_clean_source=True)
    c_high_snr = snr_to_conf_target(25.0, is_clean_source=True)
    c_mid_snr = snr_to_conf_target(10.0, is_clean_source=True)
    c_low_snr = snr_to_conf_target(0.0, is_clean_source=True)
    c_clipped = snr_to_conf_target(10.0, clipped_frac=0.15, codec_kbps=16.0, is_clean_source=False)
    assert c_clean > c_high_snr > c_mid_snr > c_low_snr > 0.0
    assert c_clipped < c_mid_snr

    cfg = {
        "aug_bank_dir": "/nonexistent",
        "codec_backend": "sim",
        "lead_trail_sil_p": 0.0,
        "rir_p": 0.0,
        "phone_aug_p": 1.0,
        "noise_p": 1.0,
        "snr_db_min": 5.0,
        "snr_db_max": 15.0,
        "clip_p": 1.0,
    }
    wave = np.sin(2 * np.pi * 300.0 * np.arange(16_000, dtype=np.float32) / 16_000).astype(np.float32)

    # The Super-Teacher runs tools/v2_phone_aug.PhoneAug and keeps its per-20 ms conf.
    aug = TeacherAugmenter(cfg)
    assert aug.phone_aug is not None
    w_aug, conf, meta = aug(wave, "clean_mushaf", np.random.default_rng(0))
    assert meta["hook"] == "v2_phone_aug"
    assert np.isfinite(w_aug).all()
    assert conf.shape == (-(-len(w_aug) // 320),)
    assert 0.0 <= conf.min() <= conf.max() <= 1.0

    # Built-in chain (scalar conf) only when v2_phone_aug cannot be imported.
    monkeypatch.setitem(sys.modules, "v2_phone_aug", None)
    aug = TeacherAugmenter(cfg)
    assert aug.phone_aug is None
    w_aug, conf, meta = aug(wave, "clean_mushaf", np.random.default_rng(0))
    assert w_aug.shape == wave.shape
    assert np.isfinite(w_aug).all()
    assert 0.05 <= conf <= 0.98
    assert meta["snr_db"] is not None


def test_checkpoint_averaging_and_minimal_pair_eval() -> None:
    m1 = _make_tiny_teacher()
    m2 = _make_tiny_teacher()
    m3 = _make_tiny_teacher()
    avg = average_state_dicts([m1.state_dict(), m2.state_dict(), m3.state_dict()])
    for k in avg:
        if avg[k].is_floating_point():
            expected = (m1.state_dict()[k].double() + m2.state_dict()[k].double() + m3.state_dict()[k].double()) / 3.0
            assert torch.allclose(avg[k], expected.to(avg[k].dtype), atol=1e-6)

    _, dev_splits = make_synthetic_smoke_entries(n_train=4, n_dev=4)
    fe = SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=16_000, num_mel_bins=80, padding_value=0.0, stride=2)
    ev = evaluate_split(
        m1.eval(),
        dev_splits["gold-dev"],
        fe,
        {"max_batch_s_per_gpu": 16.0, "eval_max_per_split": 10, "num_workers": 0},
        torch.device("cpu"),
        synthetic=True,
    )
    assert ev["clips"] == 4
    assert ev["minimal_pair_total"] == 2
    assert 0.0 <= ev["minimal_pair_faithful_rate"] <= 1.0
    assert 0.0 <= ev["minimal_pair_canonicalization_rate"] <= 1.0


def test_reads_phase_1_1_entries_index_and_tar_members(tmp_path: Path) -> None:
    """corpus-v2.json -> entries.jsonl -> tar byte ranges, as written by the ingest finalize."""
    import io

    import soundfile as sf
    from v2_corpus_manifest import Reference, ShardWriter, index_line

    ref = Reference(json.loads((ROOT / "packages/core/assets/ref-v3.json").read_text()))
    ids, aux = ref.targets(ref.by_ayah[(1, 1)])
    base = dict(surah=1, ayah=1, ayah_end=1, duration_s=4.0, audio_sha256="b" * 64, ref_v3_ids=ids,
                waqf_final=True, word_cuts_ms=[], per_est=None, len_ratio=None, is_resegmented=False)
    rows = [
        dict(base, uid="a" * 64, bucket="clean_mushaf", source="fawazahmed0/quran-audio", license="cc0-1.0",
             reciter_id="husary", speaker_id="husary", aux=aux, per_est=0.01, len_ratio=1.0, complete_ayah=True,
             word_cuts_ms=[[0, 200, 800], [1, 900, 1400], [2, 1500, 2400], [3, 2600, 3800]]),
        dict(base, uid="c" * 64, bucket="phone_crowd", source="help/v1", license="consented",
             reciter_id=None, speaker_id="s", aux={k: [None] * len(ids) for k in aux}),
    ]
    gen = tmp_path / "generations" / "run"
    with open(gen.parent.mkdir(parents=True) or gen.mkdir() or gen / "entries.jsonl", "w") as entries:
        for i, row in enumerate(rows):
            buf = io.BytesIO()
            sf.write(buf, (np.arange(64000) % 50 * 100 + i).astype(np.int16), 16000, format="FLAC", subtype="PCM_16")
            writer = ShardWriter(gen, row["bucket"], row["source"])
            entries.write(index_line(row, writer.write(row, buf.getvalue()), root=str(tmp_path)))
            writer.close()
    (tmp_path / "manifests").mkdir()
    manifest = tmp_path / "manifests" / "corpus-v2.json"
    manifest.write_text(json.dumps({"entries_path": "generations/run/entries.jsonl"}))
    train, dev, stats = load_corpus_manifest(manifest, tmp_path / "shards", ROOT / "tools/bench_v2_blocklist.json")
    assert stats["raw_total"] == 2 and len(train) == 2 and not dev
    assert "aux" not in train[0]
    ds = CorpusV2Dataset(train, {}, train=False)
    clean, phone = ds[0], ds[1]
    assert clean["wave"].shape == (64000,) and clean["ref_ids"] == [i for i in ids if i != BLANK_ID]
    assert clean["aux"]["gem"] == aux["gem"]
    assert all(v is None for v in phone["aux"].values())
