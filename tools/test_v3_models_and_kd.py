# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "transformers", "onnx", "onnxruntime", "numpy", "scipy", "pyarrow", "pytest"]
# ///
"""v3 model and distillation upgrades (`PLAN-v3.md` §1.B, §2, §3.C, §4) on tiny CPU models.

    uv run --python 3.12 --with torch --with transformers --with onnx --with onnxruntime --with numpy \\
        --with scipy --with pyarrow --with pytest pytest tools/test_v3_models_and_kd.py -v
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "modal"))

from v2_phone_aug import PhoneAug  # noqa: E402
from v2_student_export import export_v2_onnx, verify_streaming_parity  # noqa: E402
from v2_student_model import (  # noqa: E402
    HARD_PHONE_IDS,
    PROFILES,
    StudentConfig,
    StudentDistillationCriterion,
    StudentLossWeights,
    TilawaV2Student,
    bounded_monotonic_posterior_kd,
    fastemit_ctc_loss,
    hard_phone_class_weights,
    kd_temperature_at,
    parse_hidden_spec,
)
from v2_student_train import collate_student_batch, compute_kaldi_fbank  # noqa: E402
from v2_teacher_model import (  # noqa: E402
    BLANK_ID,
    FOREIGN_ID,
    REF_V3_SYMBOLS,
    SPEECH_STATE_LABELS,
    VOCAB_SIZE,
    SuperTeacherConfig,
    SuperTeacherCriterion,
    SuperTeacherModel,
    build_online_20ms_targets,
    conf_to_frames,
    pack_teacher_targets,
    speech_state_from_timing_ids,
    unpack_teacher_targets,
)

SR = 16_000


def _tiny_student(**kw) -> TilawaV2Student:
    return TilawaV2Student(StudentConfig(profile="tiny", **kw))


def _tiny_teacher(**kw) -> SuperTeacherModel:
    from transformers import Wav2Vec2BertConfig

    bcfg = Wav2Vec2BertConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=128,
                              conv_depthwise_kernel_size=7, feature_projection_input_dim=160)
    return SuperTeacherModel.from_backbone_config(bcfg, SuperTeacherConfig(distill_layers=(2, 4), **kw))


def _teacher_record(l40: int, l20: int, *, hidden: dict[int, int] | None = None, conf: float = 0.95,
                    speech_state: bool = False) -> dict:
    """Unpacked Super-Teacher targets for one clip, as the student dataset hands them to collate."""
    packed = pack_teacher_targets(
        log_probs_40ms=F.log_softmax(torch.randn(l40, VOCAB_SIZE), dim=-1),
        hidden_40ms={layer: torch.randn(l40, d) for layer, d in (hidden or {}).items()},
        timing_log_probs_20ms=F.log_softmax(torch.randn(l20, VOCAB_SIZE), dim=-1),
        gem_logits_20ms=torch.randn(l20, 2),
        boundary_logits_20ms=torch.randn(l20),
        conf_logits_20ms=torch.full((l20,), math.log(conf / (1 - conf))),
        speech_state_logits_20ms=torch.randn(l20, 3) if speech_state else None,
        timing_aligned_ids_20ms=np.r_[np.zeros(4, np.uint8), np.full(l20 - 4, 13, np.uint8)],
    )
    return unpack_teacher_targets(packed)


def _student_batch(feats_list: list[np.ndarray], teachers: list[dict] | None, conf_20ms: list[np.ndarray]) -> dict:
    items = []
    for i, f in enumerate(feats_list):
        T20 = (f.shape[0] - 7) // 2
        items.append({
            "uid": f"u{i}", "bucket": "clean_mushaf", "feats": torch.as_tensor(f), "target_ids": [3, 32, 13, 1, 24, 34],
            "aux": {}, "conf_20ms": torch.from_numpy(conf_to_frames(conf_20ms[i], T20)),
            "kd_mask_40ms": torch.ones((T20 + 1) // 2), "teacher": teachers[i] if teachers else None,
            "canonical_ids": None,
        })
    return collate_student_batch(items)


def _criterion_kwargs(batch: dict) -> dict:
    return dict(targets_list=batch["targets_list"], aux_list=batch["aux_list"], conf_20ms=batch["conf_20ms"],
                teacher_batch=batch["teacher_batch"], kd_mask_40ms=batch["kd_mask_40ms"], step=10)


# ---------------------------------------------------------------------------
# 1. `conf` is supervised from post-augmentation audio, never from the clean teacher alone
# ---------------------------------------------------------------------------

def _implied_conf_target(model, batch, crit) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the criterion with `conf` logits pinned at logit(0.95); recover the BCE target from the gradient."""
    out = model(batch["feats"], batch["feat_lens"])
    T20 = out["conf"].shape[1]
    conf_logit = torch.full_like(out["conf"], math.log(0.95 / 0.05)).requires_grad_(True)
    out["conf"] = conf_logit
    losses = crit(out, batch["ctc_targets_concat"], batch["ctc_target_lens"], **_criterion_kwargs(batch))
    losses["loss"].backward()
    valid = torch.arange(T20).unsqueeze(0) < out["lengths_20ms"].unsqueeze(1)
    n = valid.sum()
    # d/dx mean BCE(x, y) = (sigmoid(x) - y) / n, scaled by w_conf
    target = 0.95 - conf_logit.grad * n / crit.w.conf
    return target, valid


def test_noisy_clipped_audio_lowers_conf_target_even_with_teacher_targets() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    clean = (0.3 * np.sin(2 * np.pi * 220 * np.arange(int(1.6 * SR)) / SR)).astype(np.float32)
    # The same phone chain the trainers run: 0-1 dB SNR noise plus hard clipping.
    harsh = PhoneAug(noises=[rng.standard_normal(SR).astype(np.float32)], p_tempo=0, p_rir=0, p_noise=1,
                     snr_db=(0.0, 1.0), p_eq=0, p_agc=0, p_clip=1, p_band=0, p_codec=0)
    noisy = harsh(clean, np.random.default_rng(1))
    assert noisy.conf.mean() < 0.3

    model = _tiny_student().eval()
    feats = [compute_kaldi_fbank(clean), compute_kaldi_fbank(noisy.wav)]
    T20 = [(f.shape[0] - 7) // 2 for f in feats]
    teachers = [_teacher_record((t + 1) // 2, t, conf=0.95) for t in T20]  # clean-audio teacher: conf ~0.95
    crit = StudentDistillationCriterion(StudentLossWeights())

    batch = _student_batch(feats, teachers, [np.ones(1, np.float32), noisy.conf])
    assert batch["teacher_batch"] is not None
    target, valid = _implied_conf_target(model, batch, crit)

    clean_t, noisy_t = target[0][valid[0]], target[1][valid[1]]
    assert torch.allclose(clean_t, torch.full_like(clean_t, 0.95), atol=2e-3)  # 1.0 x teacher 0.95
    expected = torch.from_numpy(conf_to_frames(noisy.conf, T20[1])) * 0.95
    assert torch.allclose(noisy_t, expected[: noisy_t.numel()], atol=2e-3)
    assert noisy_t.mean() < 0.3 < 0.9 < clean_t.mean()


def test_conf_target_without_teacher_is_post_aug_conf() -> None:
    torch.manual_seed(1)
    model = _tiny_student().eval()
    feats = [np.random.default_rng(2).standard_normal((120, 80)).astype(np.float32)]
    batch = _student_batch(feats, None, [np.linspace(0.2, 0.8, 40).astype(np.float32)])
    target, valid = _implied_conf_target(model, batch, StudentDistillationCriterion(StudentLossWeights()))
    want = torch.from_numpy(conf_to_frames(np.linspace(0.2, 0.8, 40), int(valid.sum())))
    assert torch.allclose(target[0][valid[0]], want, atol=2e-3)


def test_conf_to_frames_resamples_scalar_and_array() -> None:
    assert np.allclose(conf_to_frames(0.4, 5), 0.4)
    assert np.allclose(conf_to_frames(None, 3), 0.9)
    out = conf_to_frames(np.array([0.0, 1.0], np.float32), 4)
    assert out.shape == (4,) and out[0] == 0.0 and out[-1] == 1.0 and np.all(np.diff(out) >= 0)


def test_teacher_collator_and_criterion_use_per_frame_post_aug_conf() -> None:
    from transformers import SeamlessM4TFeatureExtractor
    from v2_teacher_train import SuperTeacherCollator

    fe = SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=SR, num_mel_bins=80, padding_value=0.0, stride=2)
    waves = [np.random.default_rng(i).standard_normal(int(s * SR)).astype(np.float32) * 0.1 for i, s in enumerate((1.0, 1.4))]
    items = [{"uid": str(i), "bucket": "clean_mushaf", "wave": w, "ref_ids": [3, 32, 13], "aux": {},
              "canonical_ids": None, "edit_span": None} for i, w in enumerate(waves)]
    items[0]["conf"] = 0.96                                          # built-in chain: scalar
    items[1]["conf"] = np.linspace(1.0, 0.1, -(-len(waves[1]) // 320)).astype(np.float32)  # PhoneAug array
    batch = SuperTeacherCollator(fe)(items)
    mask = batch["attention_mask"].bool()
    assert batch["conf_20ms"].shape == mask.shape
    assert torch.allclose(batch["conf_20ms"][0][mask[0]], torch.tensor(0.96))
    assert batch["conf_20ms"][1][mask[1]][0] > 0.9 > 0.2 > batch["conf_20ms"][1][mask[1]][-1]

    teacher = _tiny_teacher().eval()
    with torch.no_grad():
        out = teacher(batch["input_features"], batch["attention_mask"])
    conf_logit = torch.zeros_like(out["conf_logits"]).requires_grad_(True)
    out["conf_logits"] = conf_logit
    losses = SuperTeacherCriterion()(out, batch["ctc_targets_concat"], batch["ctc_target_lens"],
                                     batch["targets_list"], conf_20ms=batch["conf_20ms"], step=0)
    losses["loss"].backward()
    n = mask.sum()
    implied = 0.5 - conf_logit.grad * n / SuperTeacherCriterion().w.conf
    assert torch.allclose(implied[mask], batch["conf_20ms"][mask], atol=1e-4)


# ---------------------------------------------------------------------------
# 2. 20 ms `speech_state` head end to end
# ---------------------------------------------------------------------------

def test_speech_state_mapping_and_online_targets() -> None:
    ids = np.array([BLANK_ID, 1, 13, 31, FOREIGN_ID, BLANK_ID, -100])
    assert speech_state_from_timing_ids(ids).tolist() == [0, 1, 1, 1, 2, 0, -100]
    assert speech_state_from_timing_ids(torch.from_numpy(ids)).tolist() == [0, 1, 1, 1, 2, 0, -100]
    assert SPEECH_STATE_LABELS == ("silence", "speech", "non_speech")

    # Blank-dominated lead-in, three tokens, then trailing blank (40 ms frames).
    T40, T20 = 12, 24
    lp = torch.full((1, T40, VOCAB_SIZE), -20.0)
    lp[0, :, BLANK_ID] = 0.0
    for t, tok in ((4, 13), (5, 13), (6, FOREIGN_ID), (7, 31)):
        lp[0, t, :] = -20.0
        lp[0, t, tok] = 0.0
    t20, _ = build_online_20ms_targets(lp, torch.tensor([T40]), torch.tensor([T20]), [[13, FOREIGN_ID, 31]], max_T_20=T20 + 2)
    ss, timing = t20["speech_state"][0], t20["timing"][0]
    assert torch.equal(ss[:T20], speech_state_from_timing_ids(timing[:T20]))
    assert ss[0] == 0 and ss[-1] == -100  # lead-in silence, padded frame ignored
    assert set(ss[:T20].tolist()) == {0, 1, 2}


def test_teacher_speech_state_head_loss_and_legacy_checkpoint() -> None:
    torch.manual_seed(3)
    teacher = _tiny_teacher()
    feats = torch.randn(2, 30, 160)
    mask = torch.ones(2, 30, dtype=torch.long)
    mask[1, 22:] = 0
    out = teacher(feats, mask)
    assert out["speech_state_logits"].shape == (2, 30, 3)
    targets = [[3, 32, 13], [24, 34]]
    losses = SuperTeacherCriterion()(out, torch.tensor([3, 32, 13, 24, 34]), torch.tensor([3, 2]), targets, step=10_000)
    assert torch.isfinite(losses["speech_state"]) and losses["speech_state"] > 0
    losses["loss"].backward()
    assert teacher.speech_state_head.weight.grad.abs().sum() > 0

    # A v2 checkpoint (config without the key) rebuilds without the head and loads strictly.
    legacy_cfg = {k: v for k, v in teacher.config.to_dict().items() if k != "enable_speech_state"}
    cfg = SuperTeacherConfig.from_dict(legacy_cfg)
    assert cfg.enable_speech_state is False
    v2 = _tiny_teacher(enable_speech_state=False)
    v2_again = SuperTeacherModel(v2.backbone, cfg)
    v2_again.load_state_dict(v2.state_dict(), strict=True)
    assert "speech_state_logits" not in v2_again(feats, mask)


def test_speech_state_pack_unpack_roundtrip() -> None:
    rec = _teacher_record(10, 20, speech_state=True)
    assert rec["speech_state_p_20ms"].shape == (20, 3)
    assert np.allclose(rec["speech_state_p_20ms"].sum(-1), 1.0, atol=0.02)
    assert "speech_state_p_20ms" not in _teacher_record(10, 20)


def test_student_speech_state_distilled_from_offline_and_causal_teachers() -> None:
    torch.manual_seed(4)
    feats = [np.random.default_rng(5).standard_normal((120, 80)).astype(np.float32)]
    T20 = (120 - 7) // 2

    # Offline Super-Teacher: soft speech_state targets when extracted; v2 targets fall back to aligned IDs.
    for with_ss in (True, False):
        student = _tiny_student().train()
        batch = _student_batch(feats, [_teacher_record((T20 + 1) // 2, T20, speech_state=with_ss)], [np.ones(1)])
        out = student(batch["feats"], batch["feat_lens"])
        losses = StudentDistillationCriterion()(out, batch["ctc_targets_concat"], batch["ctc_target_lens"],
                                                **_criterion_kwargs(batch))
        assert "aux_speech_state" in losses
        losses["loss"].backward()
        assert student.speech_state_head.weight.grad.abs().sum() > 0

    # Live causal teacher only (no cached targets, no text): speech_state still gets a gradient.
    ct = _tiny_student().eval()
    student = _tiny_student().train()
    ct.set_chunk_override(16, 64)
    student.set_chunk_override(16, 64)
    x, lens = torch.randn(1, 120, 80), torch.tensor([120])
    with torch.no_grad():
        ct_out = ct(x, lens, return_raw_taps=True)
    out = student(x, lens)
    w = StudentLossWeights(ctc=0.0, inter1_ctc=0.0, causal_kd_weight=0.0, causal_inter1_kd_weight=0.0,
                           causal_hidden_kd_weight=0.0, conf=0.0)
    losses = StudentDistillationCriterion(w)(out, torch.tensor([3, 32]), torch.tensor([2]), causal_teacher_outputs=ct_out)
    losses["loss"].backward()
    assert "causal_kd_aux" in losses
    assert student.speech_state_head.weight.grad.abs().sum() > 0


def test_student_legacy_checkpoint_rebuilds_without_new_heads() -> None:
    v2 = _tiny_student(enable_speech_state=False)
    legacy = {k: v for k, v in v2.config.to_dict().items()
              if k not in ("enable_speech_state", "articulatory_adapter", "detach_articulatory_backbone")}
    rebuilt = TilawaV2Student(StudentConfig.from_dict(legacy))
    rebuilt.load_state_dict(v2.state_dict(), strict=True)
    assert rebuilt.speech_state_head is None and rebuilt.articulatory_adapter is None

    # Fine-tuning a v3 model from v2 weights: only the new heads are missing.
    v3 = _tiny_student(articulatory_adapter=True)
    res = v3.load_state_dict(v2.state_dict(), strict=False)
    assert not res.unexpected_keys
    assert {k.split(".")[0] for k in res.missing_keys} == {"speech_state_head", "articulatory_adapter"}


# ---------------------------------------------------------------------------
# 3. Wider KD delays, annealed temperature, L12+L24 hidden KD
# ---------------------------------------------------------------------------

def test_wide_kd_delays_recover_a_4_frame_teacher_lag() -> None:
    torch.manual_seed(6)
    B, T, lag = 3, 60, 4
    teacher = F.log_softmax(torch.randn(B, T, VOCAB_SIZE) * 3, dim=-1)
    # A causal student emits each phone `lag` frames after the offline teacher: student[t] = teacher[t - 4].
    student = torch.cat([teacher[:, :1].expand(B, lag, VOCAB_SIZE), teacher], dim=1)[:, :T]
    lens = torch.full((B,), T)
    narrow, _, _ = bounded_monotonic_posterior_kd(student, teacher, lens, lens, delays=(0, 1, 2))
    wide, delays, _ = bounded_monotonic_posterior_kd(student, teacher, lens, lens, delays=(0, 1, 2, 3, 4, 5))
    assert wide < 1e-4 < narrow
    assert (delays[:, lag:] == lag).all()


def test_negative_kd_delays_align_early_student_to_late_teacher() -> None:
    from v2_student_model import align_20ms_indices_from_40ms_delays

    torch.manual_seed(9)
    B, T, lead = 3, 60, 5
    core = F.log_softmax(torch.randn(B, T - lead, VOCAB_SIZE) * 3, dim=-1)
    # Trailing silence frames at end of student, leading silence at start of +5-frame-late teacher.
    student = torch.cat([core, core[:, -1:].expand(B, lead, VOCAB_SIZE)], dim=1)
    teacher = torch.cat([core[:, :1].expand(B, lead, VOCAB_SIZE), core], dim=1)
    lens = torch.full((B,), T)
    zero_only, _, _ = bounded_monotonic_posterior_kd(student, teacher, lens, lens, delays=(0,))
    neg_loss, delays, aligned = bounded_monotonic_posterior_kd(
        student, teacher, lens, lens, delays=tuple(range(-7, 1))
    )
    assert neg_loss < 1e-4 < zero_only
    assert (delays[:, :-lead - 1] == -lead).all()
    expected = torch.arange(T - lead).unsqueeze(0).expand(B, T - lead) + lead
    assert torch.equal(aligned[:, :-lead], expected)
    # 20 ms alignment shifts by the exact same negative offset (2 * lead frames).
    idx20 = align_20ms_indices_from_40ms_delays(delays, T * 2, lens * 2, T * 2)
    assert (idx20[:, :-2 * (lead + 1)] == torch.arange(T * 2 - 2 * (lead + 1)).unsqueeze(0) + 2 * lead).all()


def test_kd_temperature_schedule() -> None:
    assert kd_temperature_at(0, 100, 1.0, 1.0) == 1.0 == kd_temperature_at(77, 100, 1.0, 1.0)
    for sched in ("cosine", "linear"):
        temps = [kd_temperature_at(s, 100, 2.0, 1.0, sched) for s in range(0, 101, 10)]
        assert temps[0] == pytest.approx(2.0) and temps[-1] == pytest.approx(1.0)
        assert all(a >= b for a, b in zip(temps, temps[1:]))
    assert kd_temperature_at(500, 100, 2.0, 1.0) == pytest.approx(1.0)


def test_l12_l24_hidden_kd_through_collate() -> None:
    torch.manual_seed(7)
    spec = parse_hidden_spec("12,24", "256,256")
    assert spec == {12: 256, 24: 256}
    student = _tiny_student(teacher_hidden_spec=spec).train()
    feats = [np.random.default_rng(i).standard_normal((n, 80)).astype(np.float32) for i, n in enumerate((120, 104))]
    T20 = [(f.shape[0] - 7) // 2 for f in feats]
    teachers = [_teacher_record((t + 1) // 2, t, hidden={12: 256, 24: 256}) for t in T20]
    batch = _student_batch(feats, teachers, [np.ones(1), np.ones(1)])
    assert set(batch["teacher_batch"]["hidden_40ms"]) == {12, 24}

    out = student(batch["feats"], batch["feat_lens"], return_hidden_states=True)
    assert {k: tuple(v.shape[::2]) for k, v in out["projected_hidden"].items()} == {12: (2, 256), 24: (2, 256)}
    losses = StudentDistillationCriterion()(out, batch["ctc_targets_concat"], batch["ctc_target_lens"],
                                            **_criterion_kwargs(batch))
    losses["loss"].backward()
    assert torch.isfinite(losses["kd_hidden"])
    for layer in ("12", "24"):  # L12 -> stack 3, L24 -> final encoder output
        assert student.hidden_projectors[layer][1].weight.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# 3b. Zero-delay KD + FastEmit CTC (PLAN-v3 §4.B, Phase 2 Ablation E)
# ---------------------------------------------------------------------------

def _brute_force_ctc_posteriors(lp: torch.Tensor, target: list[int]) -> torch.Tensor:
    """Label posteriors `gamma[t, k]` from every length-T path that collapses to `target`."""
    T, V = lp.shape
    t_idx = torch.arange(T)
    gamma = torch.zeros(T, V, dtype=torch.float64)
    for path in itertools.product(range(V), repeat=T):
        collapsed = [k for i, k in enumerate(path) if k != BLANK_ID and (i == 0 or path[i - 1] != k)]
        if collapsed == target:
            gamma[t_idx, list(path)] += lp.double()[t_idx, list(path)].sum().exp()
    return gamma / gamma[0].sum()


@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_fastemit_ctc_matches_yu_2021_exactly(reduction: str) -> None:
    lam, T, V = 0.5, 5, 3
    torch.manual_seed(12)
    logits = torch.randn(T, 3, V)
    logits[0, 0, BLANK_ID] += 12.0  # utterance 0 opens on near-certain silence
    targets = torch.tensor([[1, 2], [2, 1], [1, 1]])
    in_lens = torch.tensor([5, 4, 2])  # utterance 1 has a padded frame; "1 1" cannot align in 2 frames
    tgt_lens = torch.tensor([2, 2, 2])

    def run(loss_fn, **kw):
        z = logits.clone().requires_grad_(True)
        lp = F.log_softmax(z, dim=-1)
        lp.retain_grad()
        loss = loss_fn(lp, targets, in_lens, tgt_lens, reduction=reduction, zero_infinity=True, **kw)
        loss.backward()
        return loss, z.grad, lp.grad

    ref, dz_ref, dlp_ref = run(F.ctc_loss)
    plain, dz_plain, dlp_plain = run(fastemit_ctc_loss, fastemit_lambda=0.0)
    assert torch.equal(plain, ref) and torch.equal(dz_plain, dz_ref) and torch.equal(dlp_plain, dlp_ref)
    fe, dz, dlp = run(fastemit_ctc_loss, fastemit_lambda=lam)
    assert torch.equal(fe, ref)  # FastEmit only reshapes the gradient

    p = logits.double().softmax(dim=-1)
    nonblank = torch.ones(V, dtype=torch.float64)
    nonblank[BLANK_ID] = 0.0
    for b in (0, 1):
        L = int(in_lens[b])
        c = 1.0 if reduction == "sum" else 1.0 / (3 * 2)
        gamma = _brute_force_ctc_posteriors(F.log_softmax(logits[:L, b], dim=-1), targets[b].tolist())
        pb = p[:L, b]
        close = dict(atol=1e-5, rtol=1e-4)
        # True dL/dlog p_k is -gamma_k; PyTorch reports it plus p. FastEmit scales only non-blank by 1 + lam.
        torch.testing.assert_close(dlp_ref[:L, b].double() - c * pb, -c * gamma, **close)
        torch.testing.assert_close(dlp[:L, b].double() - c * pb, -c * gamma * (1 + lam * nonblank), **close)
        # Yu et al. 2021 Eq. 7 through log_softmax
        fastemit_dz = lam * (pb * (1 - gamma[:, BLANK_ID : BLANK_ID + 1]) - nonblank * gamma)
        torch.testing.assert_close(dz[:L, b].double(), c * (pb - gamma + fastemit_dz), **close)
        # Blank is pushed down wherever the alignment emits, and silence is left alone
        emitting = gamma[:, BLANK_ID] < 0.999
        blank_push = (dz[:L, b, BLANK_ID] - dz_ref[:L, b, BLANK_ID]).double()
        assert emitting.any() and (blank_push[emitting] > 0).all()
        if b == 0:
            assert gamma[0, BLANK_ID] > 0.999 and (dz[0, 0] - dz_ref[0, 0]).abs().max() < 1e-4
    assert (dz[4:, 1] == 0).all() and (dz[:, 2] == 0).all()  # padded frames and unalignable utterances
    with pytest.raises(ValueError):
        fastemit_ctc_loss(F.log_softmax(logits, dim=-1), targets, in_lens, tgt_lens, fastemit_lambda=-0.1)


def test_criterion_zero_delay_kd_with_fastemit_trains_both_ctc_heads() -> None:
    feats = [np.random.default_rng(20 + i).standard_normal((n, 80)).astype(np.float32) for i, n in enumerate((120, 104))]
    T20 = [(f.shape[0] - 7) // 2 for f in feats]
    torch.manual_seed(13)
    batch = _student_batch(feats, [_teacher_record((t + 1) // 2, t) for t in T20], [np.ones(1), np.ones(1)])
    student = _tiny_student().train()
    out = student(batch["feats"], batch["feat_lens"])
    runs = {}
    for lam in (0.0, 0.005):
        student.zero_grad()
        crit = StudentDistillationCriterion(StudentLossWeights(kd_delays=(0,), fastemit_lambda=lam))
        losses = crit(out, batch["ctc_targets_concat"], batch["ctc_target_lens"], **_criterion_kwargs(batch))
        losses["loss"].backward(retain_graph=True)
        grads = {n: p.grad.clone() for n, p in student.named_parameters() if p.grad is not None}
        assert torch.isfinite(losses["loss"]) and all(torch.isfinite(g).all() for g in grads.values())
        runs[lam] = (losses, grads)
    (plain, g_plain), (fe, g_fe) = runs[0.0], runs[0.005]
    for key in ("loss", "ctc", "inter1_ctc", "kd_post"):
        assert torch.equal(fe[key], plain[key])
    for head in ("ctc_output.1.weight", "inter1_head.weight"):
        assert not torch.equal(g_fe[head], g_plain[head])


# ---------------------------------------------------------------------------
# 4. Articulatory adapter, hard-phone weighting, bridge profile
# ---------------------------------------------------------------------------

def test_articulatory_adapter_starts_as_identity_and_can_detach_backbone() -> None:
    torch.manual_seed(8)
    base = _tiny_student().eval()
    adapted = _tiny_student(articulatory_adapter=True).eval()
    adapted.load_state_dict(base.state_dict(), strict=False)
    x, lens = torch.randn(1, 120, 80), torch.tensor([120])
    for m in (base, adapted):
        m.set_chunk_override(16, 64)
    with torch.no_grad():
        a, b = base(x, lens), adapted(x, lens)
    for head in ("tafkheem", "ghunna", "qalqalah", "conf"):
        assert torch.allclose(a[head], b[head])

    def encoder_grad(detach: bool) -> tuple[float, float]:
        torch.manual_seed(9)
        m = _tiny_student(articulatory_adapter=True, detach_articulatory_backbone=detach).train()
        torch.nn.init.normal_(m.articulatory_adapter.up.weight, std=0.1)
        m.set_chunk_override(16, 64)
        out = m(x, lens)
        out["tafkheem"].pow(2).mean().backward()
        enc = sum(p.grad.abs().sum().item() for p in m.encoder.parameters() if p.grad is not None)
        return enc, m.articulatory_adapter.down.weight.grad.abs().sum().item()

    enc_shared, ad_shared = encoder_grad(False)
    enc_detached, ad_detached = encoder_grad(True)
    assert enc_shared > 0 and enc_detached == 0.0
    assert ad_shared > 0 and ad_detached > 0


def test_hard_phone_weighting_is_off_by_default_and_upweights_hard_frames() -> None:
    hard = {"ض", "ظ", "ذ", "ث", "ع", "ح", "ق", "ص", "ط", "ں", "a", "i", "u"}
    assert {REF_V3_SYMBOLS[i] for i in HARD_PHONE_IDS} == hard
    assert hard_phone_class_weights(VOCAB_SIZE, 1.0) is None
    assert hard_phone_class_weights(43, 3.0) is None
    w = hard_phone_class_weights(VOCAB_SIZE, 3.0)
    assert sorted(i for i, x in enumerate(w) if x == 3.0) == sorted(HARD_PHONE_IDS)

    # Two frames: an easy phone the student gets right, a hard phone it gets wrong.
    qaf, baa = REF_V3_SYMBOLS.index("ق"), REF_V3_SYMBOLS.index("ب")
    teacher = torch.full((1, 2, VOCAB_SIZE), -30.0)
    teacher[0, 0, baa] = teacher[0, 1, qaf] = 0.0
    student = torch.full((1, 2, VOCAB_SIZE), -5.0)
    student[0, 0, baa] = 0.0
    student = F.log_softmax(student, dim=-1)
    lens = torch.tensor([2])
    plain, _, _ = bounded_monotonic_posterior_kd(student, teacher, lens, lens, delays=(0,))
    weighted, _, _ = bounded_monotonic_posterior_kd(student, teacher, lens, lens, delays=(0,),
                                                    class_weights=torch.tensor(w))
    assert weighted > plain  # the missed hard frame carries 3/4 of the weight instead of 1/2


def test_bridge_profile_is_a_120_to_150m_zipformer2_l() -> None:
    spec = PROFILES["bridge"]
    assert spec["arch_name"] == "Zipformer2-L"
    with torch.device("meta"):
        m = TilawaV2Student(StudentConfig(profile="bridge"))
    assert 120e6 <= m.parameter_summary()["export_params"] <= 155e6


def test_resolve_config_accepts_v3_knobs() -> None:
    from v2_student_train import DEFAULTS, build_student_and_criterion, resolve_config

    assert DEFAULTS["kd_delays"] == "0" and DEFAULTS["fastemit_lambda"] == 0.0
    cfg = resolve_config({"size": "bridge", "kd_delays": "0", "fastemit_lambda": 0.005, "kd_temp_start": 2.0,
                          "kd_temp_end": 1.0, "articulatory_adapter": True, "hard_phone_weight": 2.0})
    assert cfg["size"] == "bridge" and DEFAULTS["kd_temp_start"] == DEFAULTS["kd_temp_end"] == 1.0
    for bad in ({"kd_temp_schedule": "step"}, {"fastemit_lambda": -0.001}):
        with pytest.raises(ValueError):
            resolve_config(bad)
    model, crit = build_student_and_criterion({**cfg, "size": "tiny"})
    assert model.articulatory_adapter is not None and model.speech_state_head is not None
    assert crit.w.kd_delays == (0,) and crit.w.fastemit_lambda == 0.005
    assert crit.w.kd_temperature == 2.0 and crit.w.hard_phone_weight == 2.0
    _, ablation_e = build_student_and_criterion({**resolve_config({"kd_delays": "0,1,2"}), "size": "tiny"})
    assert ablation_e.w.kd_delays == (0, 1, 2) and ablation_e.w.fastemit_lambda == 0.0


# ---------------------------------------------------------------------------
# 5. ONNX export with speech_state + articulatory adapter
# ---------------------------------------------------------------------------

def test_onnx_export_speech_state_and_adapter_parity(tmp_path: Path) -> None:
    torch.manual_seed(10)
    m = _tiny_student(articulatory_adapter=True).eval()
    torch.nn.init.normal_(m.articulatory_adapter.up.weight, std=0.05)
    feats = compute_kaldi_fbank(np.random.default_rng(11).standard_normal(int(1.9 * SR)).astype(np.float32) * 0.1)

    plain = export_v2_onnx(m, tmp_path / "plain.onnx", chunk=16, left=64)
    assert "speech_state" not in plain["head_names"]  # opt-in: v2 consumers see the v2 head list

    exp = export_v2_onnx(m, tmp_path / "v3.onnx", chunk=16, left=64, export_articulatory=True, export_speech_state=True)
    assert exp["head_names"] == ["log_probs", "inter1_log_probs", "timing_log_probs", "gem", "boundary", "conf",
                                 "speech_state", "tafkheem", "ghunna", "qalqalah"]
    assert next(h for h in exp["heads"] if h["name"] == "speech_state")["labels"] == list(SPEECH_STATE_LABELS)
    parity = verify_streaming_parity(m, tmp_path / "v3.onnx", [("clip", feats)], exp["states"], exp["head_names"],
                                     chunk=16, left=64, export_articulatory=True)
    assert parity["per_onnx_vs_torch"] == 0.0
    assert parity["max_abs_diff_overall"] < 1e-4, parity["worst_abs_diff_by_head"]


# ---------------------------------------------------------------------------
# 6. Integration seam: source-aware PhoneAug + V3 preset + E3+++ modes
# ---------------------------------------------------------------------------

def test_trainers_wire_v3_phone_aug_source_and_e3pp_modes() -> None:
    from v2_student_train import StudentPhoneAugmenter, resolve_config
    from v2_teacher_train import DEFAULTS as TEACHER_DEFAULTS, TeacherAugmenter
    from v2_training_data import E3_MODES_V3, e3pp_modes

    assert e3pp_modes({"e3pp_modes": "v3"}) == E3_MODES_V3

    scfg = resolve_config({"phone_aug_preset": "v3", "codec_backend": "sim", "e3pp_modes": "v3"})
    saug = StudentPhoneAugmenter(scfg)
    assert saug.v2_phone_aug is not None
    assert saug.v2_phone_aug_source_kw == "source"
    assert saug.v2_phone_aug.p_vtlp > 0.0 and saug.v2_phone_aug.p_dropout > 0.0

    tcfg = {**TEACHER_DEFAULTS, "phone_aug_preset": "v3", "codec_backend": "sim", "lead_trail_sil_p": 0.0}
    taug = TeacherAugmenter(tcfg)
    assert taug.phone_aug is not None
    assert taug.phone_aug_source_kw == "source"
    assert taug.phone_aug.p_vtlp > 0.0 and taug.phone_aug.p_dropout > 0.0

    wav = np.sin(2 * np.pi * 220 * np.arange(SR, dtype=np.float32) / SR) * 0.25
    # Both trainers pass the bucket as `source`, and phone_crowd still gets some room / device / codec stages:
    # raw, undegraded phone audio must not be a shortcut that identifies the bucket.
    degradations = {"eq", "band", "codec", "clip", "agc", "noise", "rir", "dropout"}
    for name, run in (("student", lambda seed: saug(wav, np.random.default_rng(seed), bucket="phone_crowd")[3]),
                      ("teacher", lambda seed: taug(wav, "phone_crowd", np.random.default_rng(seed))[2])):
        seen = set()
        for seed in range(40):
            params = run(seed)
            assert params.get("source") == "phone_crowd"
            seen |= degradations & set(params)
        assert seen, f"{name}: phone_crowd never degraded"


def test_teacher_run_ddp_worker_v3_smoke(tmp_path: Path) -> None:
    from v2_teacher_train import DEFAULTS as TEACHER_DEFAULTS, run_ddp_worker

    cfg = {
        **TEACHER_DEFAULTS,
        "name": "smoke-v3-unit",
        "out_root": str(tmp_path),
        "manifest_path": str(tmp_path / "missing.json"),
        "dev_manifests": "",
        "blocklist_path": str(ROOT / "tools/bench_v2_blocklist.json"),
        "ref_v3_path": str(ROOT / "packages/core/assets/ref-v3.json"),
        "smoke": True,
        "tiny_backbone": True,
        "gradient_checkpointing": False,
        "phone_aug_preset": "v3",
        "codec_backend": "sim",
        "enable_speech_state": True,
        "epochs": 1,
        "max_steps": 2,
        "grad_accum": 1,
        "aux_warmup_steps": 1,
        "aux_ramp_steps": 1,
        "freeze_backbone_steps": 1,
        "warmup_steps": 1,
        "ckpt_every": 2,
        "eval_every": 2,
        "log_every": 1,
        "avg_last_k": 2,
        "max_batch_s_per_gpu": 10.0,
    }
    summary = run_ddp_worker(cfg)
    assert summary["step"] == 2
    assert "gold-dev" in summary["dev_eval"]


