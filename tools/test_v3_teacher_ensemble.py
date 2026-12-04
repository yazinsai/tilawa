# /// script
# requires-python = ">=3.12"
# dependencies = ["torch", "transformers", "numpy", "scipy", "pyarrow", "soundfile", "pytest"]
# ///
"""Teacher 2 (XLS-R), the calibrated two-teacher ensemble and the Phase 1B Modal entrypoints on tiny CPU models.

    uv run --python 3.12 --with torch --with transformers --with numpy --with scipy --with pyarrow --with soundfile \\
        --with pytest pytest tools/test_v3_teacher_ensemble.py -v
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "modal"))

from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertConfig  # noqa: E402
from v2_teacher_model import (  # noqa: E402
    VOCAB_SIZE,
    SuperTeacherConfig,
    SuperTeacherCriterion,
    SuperTeacherModel,
    LossWeights,
    ctc_greedy_decode,
    edit_distance,
    unpack_teacher_targets,
)
from v3_teacher_ensemble import (  # noqa: E402
    EnsembleTeacher,
    Wav2Vec2SuperTeacher,
    Wav2Vec2TeacherConfig,
    WaveFeatureExtractor,
    align_ctc_posteriors,
    align_teacher_outputs,
    align_time_grid,
    check_backbone_license,
    ctc_nll,
    ctc_spikes,
    ensemble_teacher_outputs,
    fit_temperature,
    load_any_teacher,
    tiny_wav2vec2_config,
)

SR = 16_000
REF = [3, 32, 13, 25, 32, 1, 24, 34, 27, 32]
PRONUN_HEADS = ("gem", "tafkheem", "ghunna", "qalqalah")
NO_DROPOUT = dict(hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0)


def _tiny_t2(**cfg_kw) -> Wav2Vec2SuperTeacher:
    torch.manual_seed(0)
    return Wav2Vec2SuperTeacher.from_backbone_config(
        tiny_wav2vec2_config(**NO_DROPOUT), Wav2Vec2TeacherConfig(distill_layers=(2, 4), head_dropout=0.0, **cfg_kw))


def _tiny_t1() -> SuperTeacherModel:
    torch.manual_seed(1)
    return SuperTeacherModel.from_backbone_config(
        Wav2Vec2BertConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=128,
                           conv_depthwise_kernel_size=7, feature_projection_input_dim=160),
        SuperTeacherConfig(distill_layers=(2, 4)))


def _waves(*seconds: float) -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    return [(rng.standard_normal(int(s * SR)) * 0.1).astype(np.float32) for s in seconds]


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "modal" / script), *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=900)


# ---------------------------------------------------------------------------
# License firewall
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["facebook/mms-300m", "facebook/mms-1b-all", "utter-project/mHuBERT-147",
                                  "some-org/model-cc-by-nc-4.0"])
def test_license_firewall_rejects_non_commercial(name: str) -> None:
    with pytest.raises(ValueError, match="non-commercial"):
        check_backbone_license(name)
    with pytest.raises(ValueError):
        Wav2Vec2TeacherConfig(pretrained_name=name)
    with pytest.raises(ValueError):  # rejected before any download
        Wav2Vec2SuperTeacher.from_pretrained(name)


def test_license_firewall_allowlist() -> None:
    assert check_backbone_license("facebook/wav2vec2-xls-r-1b") == "Apache-2.0"
    assert check_backbone_license("facebook/wav2vec2-xls-r-300m") == "Apache-2.0"
    with pytest.raises(ValueError, match="allowlist"):
        check_backbone_license("facebook/hubert-large-ll60k")
    assert Wav2Vec2TeacherConfig().pretrained_name == "facebook/wav2vec2-xls-r-1b"


# ---------------------------------------------------------------------------
# Teacher 2 model
# ---------------------------------------------------------------------------

def test_teacher2_outputs_match_teacher1_contract_and_train() -> None:
    model = _tiny_t2()
    enc = WaveFeatureExtractor()(_waves(1.3, 0.7, 2.0))
    out = model(enc["input_features"], enc["attention_mask"], return_hidden_states=True)

    n = enc["attention_mask"].sum(1)
    l20 = model.backbone._get_feat_extract_output_lengths(n)
    B, T20 = 3, out["boundary_logits"].shape[1]
    assert torch.equal(out["lengths_20ms"], l20)
    assert torch.equal(out["lengths_40ms"], (l20 + 1) // 2)
    T40 = out["log_probs"].shape[1]
    expect = {"log_probs": (B, T40, VOCAB_SIZE), "timing_log_probs": (B, T20, VOCAB_SIZE), "gem_logits": (B, T20, 2),
              "boundary_logits": (B, T20), "conf_logits": (B, T20), "tafkheem_logits": (B, T20, 3),
              "ghunna_logits": (B, T20, 3), "qalqalah_logits": (B, T20, 3), "speech_state_logits": (B, T20, 3)}
    for key, shape in expect.items():
        assert tuple(out[key].shape) == shape, key
    assert set(out["hidden_40ms"]) == {2, 4}
    assert out["hidden_40ms"][4].shape == (B, T40, 64)
    torch.testing.assert_close(out["log_probs"].exp().sum(-1), torch.ones(B, T40))

    # Same head layout and state-dict names as Teacher 1 for everything past the backbone.
    t1_heads = {k for k in _tiny_t1().state_dict() if not k.startswith("backbone.")}
    assert t1_heads == {k for k in model.state_dict() if not k.startswith("backbone.")}

    model.train()
    crit = SuperTeacherCriterion(LossWeights(aux_warmup_steps=0, aux_ramp_steps=0))
    targets = [REF, REF[:6], REF]
    aux = [{f: "".join(str((k + j) % 2) for k in range(len(s))) for f in ("gem", "tafkheem", "ghunna", "qalqalah")}
           for j, s in enumerate(targets)]
    out = model(enc["input_features"], enc["attention_mask"], apply_spec_aug=True)
    losses = crit(out, torch.tensor([t for s in targets for t in s]), torch.tensor([len(s) for s in targets]),
                  targets, aux_list=aux, step=10)
    assert torch.isfinite(losses["loss"]) and "speech_state" in losses
    losses["loss"].backward()
    for name in ("ctc_head", "timing_head", "gem_head", "boundary_head", "conf_head", "tafkheem_head",
                 "ghunna_head", "qalqalah_head", "speech_state_head"):
        assert getattr(model, name).weight.grad.abs().sum() > 0, name
    assert all(p.grad is None for p in model.backbone.feature_extractor.parameters())  # CNN stays frozen


def test_feature_encoder_freeze_survives_unfreeze_and_summary() -> None:
    model = _tiny_t2()
    cnn = list(model.backbone.feature_extractor.parameters())
    assert not any(p.requires_grad for p in cnn)
    model.set_backbone_trainable(False)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    model.set_backbone_trainable(True)
    assert not any(p.requires_grad for p in cnn)
    assert model.backbone.encoder.layers[0].attention.q_proj.weight.requires_grad
    s = model.parameter_summary()
    assert s["total_params"] == s["backbone_params"] + s["head_params"] > s["trainable_params"]
    assert all(p.requires_grad for p in _tiny_t2(freeze_feature_encoder=False).backbone.feature_extractor.parameters())


def test_spec_augment_only_when_training_and_requested() -> None:
    model = _tiny_t2(spec_aug_time_prob=0.5, spec_aug_time_len=2)
    enc = WaveFeatureExtractor()(_waves(1.5))
    args = (enc["input_features"], enc["attention_mask"])
    model.eval()
    torch.testing.assert_close(model(*args, apply_spec_aug=True)["log_probs"], model(*args)["log_probs"])
    model.train()
    clean = model(*args, apply_spec_aug=False)["log_probs"]
    torch.testing.assert_close(clean, model(*args, apply_spec_aug=False)["log_probs"])
    assert not torch.allclose(clean, model(*args, apply_spec_aug=True)["log_probs"])


def test_shorter_than_receptive_field_still_yields_a_frame() -> None:
    model = _tiny_t2().eval()
    assert model.min_samples == 400
    out = model(torch.zeros(1, 100))
    assert out["lengths_20ms"].tolist() == [1] and out["lengths_40ms"].tolist() == [1]


def test_trainer_collator_conf_grid_matches_model_frames() -> None:
    from v3_teacher2_train import Wav2Vec2TeacherCollator

    model = _tiny_t2().eval()
    bcfg = model.backbone.config
    items = [{"uid": str(i), "wave": w, "ref_ids": REF, "aux": {}, "conf": np.linspace(0, 1, 40)}
             for i, w in enumerate(_waves(1.1, 0.6))]
    batch = Wav2Vec2TeacherCollator(bcfg.conv_kernel, bcfg.conv_stride)(items)
    out = model(batch["input_features"], batch["attention_mask"])
    assert batch["conf_20ms"].shape[1] == out["boundary_logits"].shape[1]
    for i, n in enumerate(out["lengths_20ms"].tolist()):
        assert (batch["conf_20ms"][i, n:] == 0).all() and batch["conf_20ms"][i, n - 1] > 0.9


# ---------------------------------------------------------------------------
# Frame alignment and ensembling
# ---------------------------------------------------------------------------

def test_align_time_grid_pads_and_trims_only_at_the_tail() -> None:
    x = torch.arange(10.0).reshape(5, 2)
    assert torch.equal(align_time_grid(x, 5), x)
    assert torch.equal(align_time_grid(x, 4), x[:4])
    padded = align_time_grid(x, 7)
    assert torch.equal(padded[:5], x) and torch.equal(padded[5], x[4]) and torch.equal(padded[6], x[4])
    with pytest.raises(ValueError, match="frame grids"):
        align_time_grid(x, 8)
    with pytest.raises(ValueError, match="frame grids"):
        align_time_grid(x, 1)


@pytest.mark.parametrize("seconds", [0.41, 0.5, 1.0, 1.33, 2.71, 7.03])
def test_w2v_bert_and_wav2vec2_grids_agree_within_one_frame(seconds: float) -> None:
    fe1 = SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=SR, num_mel_bins=80, padding_value=0.0, stride=2)
    t2 = _tiny_t2()
    wave = _waves(seconds)[0]
    t1_frames = int(fe1([wave], sampling_rate=SR, return_tensors="pt")["attention_mask"].sum())
    t2_frames = int(t2.backbone._get_feat_extract_output_lengths(torch.tensor([len(wave)]))[0])
    assert abs(t1_frames - t2_frames) <= 1


def _fake_out(lp40: torch.Tensor, l40: list[int], l20: list[int], *, seed: int, t20: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    B = lp40.shape[0]
    out = {"log_probs": lp40, "lengths_40ms": torch.tensor(l40), "lengths_20ms": torch.tensor(l20),
           "timing_log_probs": torch.randn(B, t20, VOCAB_SIZE, generator=g).log_softmax(-1),
           "boundary_logits": torch.randn(B, t20, generator=g), "conf_logits": torch.randn(B, t20, generator=g),
           "gem_logits": torch.randn(B, t20, 2, generator=g)}
    for h in ("tafkheem", "ghunna", "qalqalah", "speech_state"):
        out[f"{h}_logits"] = torch.randn(B, t20, 3, generator=g)
    return out


def test_ensemble_math_temperatures_and_off_by_one_grid() -> None:
    g = torch.Generator().manual_seed(3)
    lp1 = torch.randn(2, 6, VOCAB_SIZE, generator=g).log_softmax(-1)
    lp2 = torch.randn(2, 7, VOCAB_SIZE, generator=g).log_softmax(-1)  # Teacher 2 one 40 ms frame longer
    out1 = _fake_out(lp1, [6, 4], [12, 8], seed=1, t20=12)
    out1["hidden_40ms"] = {12: torch.ones(2, 6, 4)}
    out2 = _fake_out(lp2, [7, 4], [13, 7], seed=2, t20=13)  # +1 and -1 frame vs Teacher 1 at 20 ms
    w1, w2, T1, T2 = 0.55, 0.45, 1.3, 0.8
    ens = ensemble_teacher_outputs(out1, out2, w1=w1, w2=w2, temp1=T1, temp2=T2)
    al = align_teacher_outputs(out1, out2)
    i40, i20 = al[0].idx40, al[0].idx20

    assert ens["log_probs"].shape == lp1.shape and ens["timing_log_probs"].shape == (2, 12, VOCAB_SIZE)
    assert ens["lengths_40ms"] is out1["lengths_40ms"] and ens["hidden_40ms"] is out1["hidden_40ms"]
    expected = torch.log(((w1 * F.softmax(lp1[0] / T1, dim=-1) + w2 * F.softmax(lp2[0, i40] / T2, dim=-1)) / (w1 + w2)).clamp_min(1e-8))
    torch.testing.assert_close(ens["log_probs"][0], expected)
    # Utterance 1 (Teacher 2 one 20 ms frame short): every read stays inside Teacher 2's 7 frames.
    assert al[1].idx20.shape == (8,) and 0 <= int(al[1].idx20.min()) and int(al[1].idx20.max()) <= 6
    t2_read = out2["timing_log_probs"][1, al[1].idx20[7]]
    expected_t = torch.log(((w1 * F.softmax(out1["timing_log_probs"][1, 7] / T1, dim=-1) + w2 * F.softmax(t2_read / T2, dim=-1)) / (w1 + w2)).clamp_min(1e-8))
    torch.testing.assert_close(ens["timing_log_probs"][1, 7], expected_t)
    p_bnd = (w1 * out1["boundary_logits"][0].sigmoid() + w2 * out2["boundary_logits"][0, i20].sigmoid()) / (w1 + w2)
    torch.testing.assert_close(torch.sigmoid(ens["boundary_logits"][0]), p_bnd)
    p_gem = (w1 * out1["gem_logits"][0].softmax(-1) + w2 * out2["gem_logits"][0, i20].softmax(-1)) / (w1 + w2)
    torch.testing.assert_close(ens["gem_logits"][0].softmax(-1), p_gem)
    ss = ens["speech_state_logits"].softmax(-1)[1, :8, 1]
    assert math.isclose(float(ens["active_speech_ratio"][1]), float(ss.mean()), rel_tol=1e-5)
    torch.testing.assert_close(ens["log_probs_t2"][0], lp2[0, i40])
    torch.testing.assert_close(ens["log_probs_t2_raw"], lp2)
    assert ens["lengths_40ms_t2"].tolist() == [7, 4] and ens["median_lag_40ms"].shape == (2,)


def test_inter_teacher_per_counts_greedy_disagreement() -> None:
    def onehot(ids: list[int]) -> torch.Tensor:
        return torch.log(F.one_hot(torch.tensor(ids), VOCAB_SIZE).float() * 0.99 + 0.01 / VOCAB_SIZE).unsqueeze(0)

    a, b = [3, 0, 4, 0, 5, 5], [3, 0, 6, 0, 5, 5]
    out1 = _fake_out(onehot(a), [6], [12], seed=1, t20=12)
    out2 = _fake_out(onehot(b), [6], [12], seed=2, t20=12)
    assert math.isclose(float(ensemble_teacher_outputs(out1, out2)["inter_teacher_per"][0]), 1 / 3, rel_tol=1e-6)
    assert float(ensemble_teacher_outputs(out1, out1)["inter_teacher_per"][0]) == 0.0


# ---------------------------------------------------------------------------
# Spike-anchored Teacher 2 -> Teacher 1 alignment
# ---------------------------------------------------------------------------

def _posterior(rng: np.random.Generator, T: int, spikes: dict[int, dict[int, float]]) -> torch.Tensor:
    """[T, V] log-probs: ~0.98 blank everywhere, plus `spikes[frame] = {token: prob}` (blank takes the rest)."""
    P = np.concatenate([np.full((T, 1), 0.98), rng.dirichlet(np.full(VOCAB_SIZE - 1, 0.5), size=T) * 0.02], 1)
    for f, mass in spikes.items():
        row = rng.dirichlet(np.full(VOCAB_SIZE - 1, 0.5)) * 0.03
        for tok, pr in mass.items():
            row[tok - 1] += pr
        P[f] = np.concatenate([[max(1e-3, 1.0 - row.sum())], row])
    return torch.tensor(np.log(P / P.sum(1, keepdims=True)), dtype=torch.float32)


def _noisy_teacher(rng: np.random.Generator, ref: list[int], frames: list[int], T: int, err: float) -> torch.Tensor:
    """One-frame CTC spikes at `frames`; `err` of phones go wrong (60% low-confidence substitutions, 20% deletions
    keeping partial mass, 20% become low-confidence insertions elsewhere)."""
    spikes: dict[int, dict[int, float]] = {}
    for x, f in zip(ref, frames):
        r = rng.random()
        if r < 0.6 * err:
            wrong = int(rng.choice([v for v in range(1, VOCAB_SIZE) if v != x]))
            spikes[f] = {wrong: rng.uniform(0.42, 0.55), x: rng.uniform(0.2, 0.3)}
        elif r < 0.8 * err:
            spikes[f] = {x: rng.uniform(0.25, 0.35)}
        else:
            spikes[f] = {x: rng.uniform(0.7, 0.92)}
    busy = {g for f in frames for g in (f - 1, f, f + 1)}
    for f in rng.integers(0, T, size=int(round(0.2 * err * len(ref)))).tolist():
        if f not in busy:
            spikes[f] = {int(rng.integers(1, VOCAB_SIZE)): rng.uniform(0.42, 0.55)}
    return _posterior(rng, T, spikes)


def _variable_lag_utterance(rng: np.random.Generator, n: int = 60) -> tuple[list[int], list[int], list[int], int]:
    """Reference, Teacher 1 spike frames (1-8 frames apart), Teacher 2 frames 3-8 later with +-2 jitter per phone."""
    ref: list[int] = []
    while len(ref) < n:
        x = int(rng.integers(1, VOCAB_SIZE))
        if not ref or x != ref[-1]:
            ref.append(x)
    f1 = np.cumsum([6] + rng.integers(1, 9, size=n - 1).tolist()).tolist()
    lags = [int(rng.integers(3, 9))]
    for k in range(1, n):  # keep Teacher 2's spikes strictly ordered
        lo = max(3, lags[-1] - 2, lags[-1] - (f1[k] - f1[k - 1] - 1))
        lags.append(int(np.clip(lags[-1] + rng.integers(-2, 3), lo, 8)))
    return ref, f1, [a + b for a, b in zip(f1, lags)], f1[-1] + 20


def _greedy(lp: torch.Tensor) -> list[int]:
    return ctc_greedy_decode(lp.argmax(-1))


def _per(pairs: list[tuple[list[int], list[int]]]) -> float:
    return sum(edit_distance(h, r) for h, r in pairs) / sum(len(r) for _, r in pairs)


def test_ctc_spikes_collapse_runs_to_their_peak() -> None:
    lp = _posterior(np.random.default_rng(0), 10, {2: {5: 0.6}, 3: {5: 0.9}, 4: {5: 0.7}, 7: {9: 0.9}})
    assert ctc_spikes(lp) == [(3, 5), (7, 9)]


def test_spike_alignment_fusion_beats_both_teachers_under_variable_lag() -> None:
    rng = np.random.default_rng(0)
    w1, w2 = 0.55, 0.45
    systems: dict[str, list] = {k: [] for k in ("t1", "t2", "unaligned", "geometric", "arithmetic")}
    lag_err, blank = [], []
    for _ in range(40):
        ref, f1, f2, T = _variable_lag_utterance(rng)
        lp1, lp2 = _noisy_teacher(rng, ref, f1, T, 0.10), _noisy_teacher(rng, ref, f2, T, 0.10)
        al = align_ctc_posteriors(lp1, lp2)
        lp2a = lp2[al.idx40]
        anchors = dict(al.anchors)
        assert all(int(al.idx40[a]) == b for a, b in anchors.items())  # every anchor maps spike-to-spike
        systems["t1"].append((_greedy(lp1), ref))
        systems["t2"].append((_greedy(lp2), ref))
        systems["unaligned"].append((_greedy(w1 * lp1 + w2 * lp2), ref))
        systems["geometric"].append((_greedy(w1 * lp1 + w2 * lp2a), ref))
        systems["arithmetic"].append((_greedy(torch.log(w1 * lp1.exp() + w2 * lp2a.exp())), ref))
        lag_err.append(abs(al.lag_40ms - float(np.median(np.subtract(f2, f1)))))
        blank.append(float((lp1.argmax(-1) == 0).float().mean()))
    per = {k: _per(v) for k, v in systems.items()}
    print({k: round(v, 4) for k, v in per.items()}, "blank frames", round(float(np.mean(blank)), 3))
    assert np.mean(blank) > 0.75 and max(lag_err) <= 1.0
    assert 0.06 < per["t1"] < 0.12 and 0.06 < per["t2"] < 0.12
    assert per["unaligned"] > 0.40
    for fused in ("geometric", "arithmetic"):
        assert per[fused] < min(per["t1"], per["t2"]) and per[fused] < 0.05, (fused, per)


def test_minimal_pair_and_deletion_survive_a_five_frame_lag() -> None:
    rng = np.random.default_rng(1)
    canon_a, honest_i, x = 4, 7, 11
    ref = [3, honest_i, 9, x, 12]
    f1 = [10, 14, 19, 23, 28]
    T = 45
    # Teacher 1 canonicalizes phone 1 (hears `a`) and drops phone 3; Teacher 2 hears both, 5 frames late.
    lp1 = _posterior(rng, T, {10: {3: 0.9}, 14: {canon_a: 0.5, honest_i: 0.3}, 19: {9: 0.9}, 23: {x: 0.3},
                              28: {12: 0.9}})
    lp2 = _posterior(rng, T, {f + 5: {tok: 0.9} for f, tok in zip(f1, ref)})
    al = align_ctc_posteriors(lp1, lp2)
    assert al.lag_40ms == 5.0 and int(al.idx40[14]) == 19 and int(al.idx40[23]) == 28
    assert _greedy(lp2[al.idx40]) == ref
    w1, w2 = 0.55, 0.45
    assert _greedy(w1 * lp1 + w2 * lp2[al.idx40]) == ref  # honest `i` and the dropped phone both survive
    unaligned = _greedy(w1 * lp1 + w2 * lp2)
    assert honest_i not in unaligned and edit_distance(unaligned, ref) >= 3


def test_20ms_heads_follow_the_spike_map() -> None:
    rng = np.random.default_rng(2)
    T40, T20 = 30, 60
    f1 = [6, 11, 16, 21]
    toks = [3, 8, 13, 18]
    out1 = _fake_out(_posterior(rng, T40, {f: {k: 0.9} for f, k in zip(f1, toks)}).unsqueeze(0), [T40], [T20],
                     seed=1, t20=T20)
    out2 = _fake_out(_posterior(rng, T40, {f + 5: {k: 0.9} for f, k in zip(f1, toks)}).unsqueeze(0), [T40], [T20],
                     seed=2, t20=T20)
    for out, peak in ((out1, 25), (out2, 35)):  # Teacher 2's gem/tafkheem peak sits 10 x 20 ms later
        out["gem_logits"] = torch.full((1, T20, 2), -4.0)
        out["gem_logits"][0, :, 0] = 4.0
        out["gem_logits"][0, peak, :] = torch.tensor([-4.0, 4.0])
        out["tafkheem_logits"] = torch.full((1, T20, 3), -4.0)
        out["tafkheem_logits"][0, :, 1] = 4.0
        out["tafkheem_logits"][0, peak, :] = torch.tensor([4.0, -4.0, -4.0])
    al = align_teacher_outputs(out1, out2)[0]
    assert al.lag_40ms == 5.0 and int(al.idx20[25]) == 35 and al.idx20.tolist()[:50] == list(range(10, 60))
    ens = ensemble_teacher_outputs(out1, out2)
    gem = ens["gem_logits"][0].softmax(-1)[:, 1]
    assert int(gem.argmax()) == 25 and float(gem[25]) > 0.99 and float(gem[35]) < 0.6
    taf = ens["tafkheem_logits"][0].softmax(-1)[:, 0]
    assert int(taf.argmax()) == 25 and float(taf[25]) > 0.99


def test_alignment_edge_cases_silence_single_spike_and_padding() -> None:
    rng = np.random.default_rng(3)
    silence = _posterior(rng, 12, {})
    al = align_ctc_posteriors(silence, _posterior(rng, 13, {}), t1_20=24, t2_20=25)
    assert al.anchors == () and al.lag_40ms == 0.0
    assert al.idx40.tolist() == list(range(12)) and al.idx20.tolist() == list(range(24))
    al = align_ctc_posteriors(silence, _posterior(rng, 12, {4: {6: 0.9}}))  # only Teacher 2 speaks
    assert al.anchors == () and int(al.idx40.max()) <= 11

    one1, one2 = _posterior(rng, 20, {5: {6: 0.9}}), _posterior(rng, 20, {12: {6: 0.9}})
    al = align_ctc_posteriors(one1, one2, t1_20=40, t2_20=40)
    assert al.anchors == ((5, 12),) and al.lag_40ms == 7.0
    assert al.idx40.tolist() == [min(t + 7, 19) for t in range(20)] and int(al.idx20[10]) == 24

    # Teacher 2's batch padded wider (and one utterance one frame longer) than Teacher 1's.
    lp1 = torch.stack([_posterior(rng, 16, {3: {5: 0.9}, 9: {6: 0.9}}), _posterior(rng, 16, {})])
    lp2 = torch.stack([_posterior(rng, 22, {7: {5: 0.9}, 13: {6: 0.9}}), _posterior(rng, 22, {})])
    out1 = _fake_out(lp1, [16, 10], [32, 19], seed=1, t20=32)
    out2 = _fake_out(lp2, [17, 10], [34, 20], seed=2, t20=44)
    ens = ensemble_teacher_outputs(out1, out2)
    assert ens["log_probs"].shape == (2, 16, VOCAB_SIZE) and ens["gem_logits"].shape == (2, 32, 2)
    assert ens["median_lag_40ms"].tolist() == [4.0, 0.0]
    assert torch.equal(ens["log_probs_t2"][1, 10:], torch.zeros(6, VOCAB_SIZE))
    assert _greedy(ens["log_probs"][0]) == [5, 6] and ens["inter_teacher_per"].tolist() == [0.0, 0.0]


def test_fit_temperature_minimizes_dev_ctc_nll() -> None:
    g = torch.Generator().manual_seed(5)
    lps, targets = [], []
    for _ in range(12):
        tgt = [int(x) for x in torch.randint(2, 30, (5,), generator=g)]
        logits = torch.randn(14, VOCAB_SIZE, generator=g)
        for k, t in enumerate(tgt):  # a confident, roughly right teacher
            logits[2 * k + 1, t] += 4.0
        lps.append((logits * 3.0).log_softmax(-1))  # over-confident by ~3x
        targets.append(tgt)
    t = fit_temperature(lps, targets)
    best = ctc_nll(lps, targets, t)
    assert t > 1.0 and best < ctc_nll(lps, targets, 1.0)
    for other in np.exp(np.linspace(math.log(0.25), math.log(4.0), 25)):
        assert best <= ctc_nll(lps, targets, float(other)) + 1e-4


# ---------------------------------------------------------------------------
# Loading, ensemble forward and extraction
# ---------------------------------------------------------------------------

def _save_ckpts(tmp_path: Path) -> tuple[Path, Path, SuperTeacherModel, Wav2Vec2SuperTeacher]:
    t1, t2 = _tiny_t1().eval(), _tiny_t2().eval()
    p1, p2 = tmp_path / "t1.pt", tmp_path / "t2.pt"
    torch.save({"model": t1.state_dict(), "model_config": t1.config.to_dict(), "cfg": {"tiny_backbone": True}}, p1)
    torch.save({"model": t2.state_dict(), "model_config": t2.config.to_dict(), "cfg": {"tiny_backbone": True}}, p2)
    return p1, p2, t1, t2


def test_load_any_teacher_both_architectures(tmp_path: Path) -> None:
    p1, p2, t1, t2 = _save_ckpts(tmp_path)
    m1, _ = load_any_teacher(p1, "cpu", distill_layers=(2, 4))
    m2, ck2 = load_any_teacher(p2, "cpu")
    assert type(m1) is SuperTeacherModel and type(m2) is Wav2Vec2SuperTeacher
    assert ck2["model_config"]["arch"] == "wav2vec2" and ck2["model_config"]["backbone_config"]
    enc = WaveFeatureExtractor()(_waves(1.0))
    with torch.no_grad():
        torch.testing.assert_close(m2(enc["input_features"])["log_probs"], t2(enc["input_features"])["log_probs"])

    bad = torch.load(p2, weights_only=False)
    bad["model_config"]["pretrained_name"] = "facebook/mms-300m"
    torch.save(bad, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="non-commercial"):
        load_any_teacher(tmp_path / "bad.pt", "cpu")


def test_ensemble_teacher_targets_round_trip_through_student_unpack(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from v3_ensemble_extract import run_ensemble_extraction_on_rows

    p1, p2, _, _ = _save_ckpts(tmp_path)
    m1, _ = load_any_teacher(p1, "cpu", distill_layers=(2, 4))
    m2, _ = load_any_teacher(p2, "cpu")
    ens = EnsembleTeacher(m1, m2, temp1=1.2, temp2=0.9).eval()
    waves = _waves(1.2, 0.8)
    fe = WaveFeatureExtractor(normalize=False)
    rows = [{"uid": f"u{i}", "ref_v3_ids": REF} for i in range(2)]
    packed, stats = run_ensemble_extraction_on_rows(ens, fe, rows, waves, device=torch.device("cpu"))
    assert stats["rows"] == 2
    pq.write_table(pa.Table.from_pylist(packed), tmp_path / "t.parquet")
    rec = pq.read_table(tmp_path / "t.parquet").to_pylist()[0]
    un = unpack_teacher_targets(rec)

    enc = fe(waves[:1])
    with torch.no_grad():
        direct = ens(enc["input_features"], enc["attention_mask"], return_hidden_states=True)
    t40 = int(direct["lengths_40ms"][0])
    np.testing.assert_allclose(un["log_probs_40ms"].astype(np.float32),
                               direct["log_probs"][0, :t40].clamp(-60, 0).numpy(), atol=2e-2)
    assert set(un["hidden_40ms"]) == {2, 4} and un["hidden_40ms"][4].shape == (t40, 64)
    assert un["speech_state_p_20ms"].shape == (int(direct["lengths_20ms"][0]), 3)
    assert 0.0 <= rec["inter_teacher_per"] and 0.0 <= rec["active_speech_ratio"] <= 1.0
    assert json.loads(rec["word_cuts_ms"])


def test_ensemble_pronun_outputs_put_every_system_on_teacher1_grid(tmp_path: Path) -> None:
    from v3_ensemble_extract import _decoders, ensemble_pronun_outputs

    p1, p2, _, _ = _save_ckpts(tmp_path)
    m1, _ = load_any_teacher(p1, "cpu", distill_layers=(2, 4))
    m2, _ = load_any_teacher(p2, "cpu")
    ens = EnsembleTeacher(m1, m2).eval()
    waves = _waves(2.5, 0.7, 1.3)
    posts = ensemble_pronun_outputs(ens, waves, torch.device("cpu"), chunk_s=1.0)  # chunked + mixed padding
    dec = _decoders(0.55, 0.45, 1.0, 1.0)
    for w, rec in zip(waves, posts):
        t40 = rec["lp1"].shape[0]
        assert rec["lp2"].shape == rec["lp1"].shape and abs(rec["lp2_raw"].shape[0] - t40) <= 3
        assert isinstance(rec["lag_40ms"], float)
        t20 = rec["heads"]["teacher1"]["gem"].shape[0]
        assert abs(t20 - len(w) / 320) <= 4
        for system in ("teacher1", "teacher2", "ensemble"):
            assert {k: v.shape[0] for k, v in rec["heads"][system].items()} == dict.fromkeys(PRONUN_HEADS, t20)
            assert all(torch.isfinite(v).all() for v in rec["heads"][system].values())
            assert all(0 <= x < VOCAB_SIZE for x in dec[system](rec))


def test_checkpoint1_report_refuses_holdouts_and_fails_closed() -> None:
    from v3_ensemble_extract import checkpoint1_report

    g = torch.Generator().manual_seed(9)
    item = {"lp1": torch.randn(20, VOCAB_SIZE, generator=g).log_softmax(-1),
            "lp2": torch.randn(20, VOCAB_SIZE, generator=g).log_softmax(-1), "ref": REF, "canonical": None,
            "device": "studio", "lag_40ms": 5.0}
    with pytest.raises(ValueError, match="Holdout"):
        checkpoint1_report({"gold-dev": [item], "lab-exam": [item]})
    report = checkpoint1_report({"gold-dev": [item]})
    assert set(report["systems"]) == {"teacher1", "teacher2", "ensemble"}
    assert report["systems"]["ensemble"]["studio"]["clips"] == 1
    assert report["alignment"]["gold-dev"]["median_lag_40ms"] == 5.0
    assert report["gates"]["go"] is False  # random teachers, no e1b-dev, no bench
    assert {r["gate"] for r in report["gates"]["rows"][:3]} == {
        "studio_per < 0.035", "phone_per < 0.04", "minimal_pair_honesty >= 0.85"}


# ---------------------------------------------------------------------------
# Modal entrypoints (local only: dry runs and CPU smokes; no cloud calls)
# ---------------------------------------------------------------------------

def test_teacher2_train_dry_run() -> None:
    res = _run("v3_teacher2_train.py", "--dry-run")
    assert res.returncode == 0, res.stderr
    plan = json.loads(res.stdout)
    assert plan["backbone"] == "facebook/wav2vec2-xls-r-1b" and plan["backbone_license"] == "Apache-2.0"
    assert plan["lr"] == {"backbone": 2e-5, "head": 3e-4} and plan["e1b_dev_pairs"] == 64
    assert _run("v3_teacher2_train.py", "--dry-run", "--pretrained-name", "facebook/mms-300m").returncode != 0


def test_teacher2_train_local_smoke() -> None:
    res = _run("v3_teacher2_train.py", "--local-smoke")
    assert res.returncode == 0, res.stderr[-3000:]
    events = [json.loads(line) for line in res.stdout.splitlines() if line.startswith('{"event"')]
    kinds = {e["event"] for e in events}
    assert {"model", "train", "ckpt", "eval", "averaged_ckpt", "final"} <= kinds
    assert any(e["event"] == "train" and e["aux_scale"] > 0 and "speech_state" in e for e in events)


def test_ensemble_extract_dry_run() -> None:
    res = _run("v3_ensemble_extract.py", "--dry-run")
    assert res.returncode == 0, res.stderr
    plan = json.loads(res.stdout)
    assert "facebook/mms-300m" not in plan["teacher2_allowlist"]
    assert plan["checkpoint1"]["calibration_splits"] == ["gold-dev", "lab-practice"]


def test_ensemble_extract_local_smoke() -> None:
    res = _run("v3_ensemble_extract.py", "--local-smoke")
    assert res.returncode == 0, res.stderr[-3000:]
    s = json.loads(res.stdout)
    assert s["teachers"] == ["SuperTeacherModel", "Wav2Vec2SuperTeacher"]
    assert s["manifest"]["shards_succeeded"] == 1 and s["manifest"]["total_rows"] == 3 == s["uid_index_rows"]
    assert {"inter_teacher_per", "active_speech_ratio", "log_probs_fp16", "hidden_l2_fp16", "hidden_l4_fp16",
            "speech_state_p_u8", "word_cuts_ms", "teacher_ids"} <= set(s["columns"])
    T40 = s["log_probs_shape"][0]
    assert s["log_probs_shape"] == [T40, VOCAB_SIZE] and s["hidden_shapes"] == {"2": [T40, 16], "4": [T40, 16]}
    assert s["checkpoint1"]["gates"]["go"] is False


def test_tlog_reclaim_loads_wav2vec2_with_wave_feature_extractor(tmp_path: Path) -> None:
    import importlib.util
    from v3_teacher_ensemble import WaveFeatureExtractor

    spec = importlib.util.spec_from_file_location("modal_v3_tlog_reclaim", ROOT / "modal/v3_tlog_reclaim.py")
    assert spec is not None and spec.loader is not None
    reclaim_modal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reclaim_modal)

    m2 = _tiny_t2()
    ckpt = tmp_path / "t2.pt"
    torch.save({
        "model": m2.state_dict(),
        "model_config": m2.config.to_dict(),
        "backbone_config": m2.backbone.config.to_dict(),
        "cfg": {"tiny_backbone": True},
    }, ckpt)
    loaded, fe = reclaim_modal.load_teacher(str(ckpt), torch.device("cpu"))
    assert isinstance(loaded, Wav2Vec2SuperTeacher)
    assert isinstance(fe, WaveFeatureExtractor)


def test_pronun_bench_report_scores_contrastive_head_aucs() -> None:
    from v3_ensemble_extract import pronun_bench_report
    from v3_pronun_bench import Case, Category

    def make_case(cid: str, cat: Category, sub: str, kind: str, pair_id: str) -> Case:
        return Case(
            id=cid, split="dev", category=cat, subtype=sub, kind=kind, pair_id=pair_id,
            source="lab-practice", origin="synthetic", upstream="lab", speaker="lab:1",
            clip_id="lab:1:c", audio=f"{cid}.wav", sha256="0" * 64, duration_s=1.0,
            canonical="بa", as_said="بa",
        )

    specs = [
        (Category.SHADDA, "dropped", "gem", 2, 0, 1),
        (Category.TAFKHEEM, "lightened", "tafkheem", 3, 0, 2),
        (Category.GHUNNA, "shortened", "ghunna", 3, 1, 2),
        (Category.QALQALAH, "missing:sughra", "qalqalah", 3, 0, 1),
    ]
    cases, post, spans = [], {}, {}
    lp = torch.zeros((10, VOCAB_SIZE))
    lp[:, 3] = 5.0
    for cat, sub, head, ncls, err_cls, ctl_cls in specs:
        pid = f"p-{cat}"
        for kind, cls_idx in (("error", err_cls), ("control", ctl_cls)):
            c = make_case(f"{pid}.{kind[0]}", cat, sub, kind, pid)
            cases.append(c)
            logits = torch.full((20, ncls), -3.0)
            logits[4:8, cls_idx] = 4.0
            post[c.id] = {"lp1": lp, "lp2": lp, "heads": {"ensemble": {head: logits}}}
            spans[c.id] = [80.0, 160.0]

    rep = pronun_bench_report(cases, post, lambda it: [3], system_name="ensemble", case_spans_ms=spans)
    for cat in ("shadda", "tafkheem", "ghunna", "qalqalah"):
        assert rep["categories"][cat]["auc"] == pytest.approx(1.0)
        assert rep["categories"][cat]["headScored"] == 2


def test_ensemble_anchor_teacher2_uses_t2_grid_and_hidden() -> None:
    rng = np.random.default_rng(7)
    ref = [4, 7, 11, 15, 20]
    f_t2 = [5, 11, 17, 23, 29]
    f_t1 = [f + 5 for f in f_t2]  # Teacher 1 sits 5 frames (+200 ms) late
    T = 42
    lp1 = _posterior(rng, T, {f: {tok: 0.9} for f, tok in zip(f_t1, ref)}).unsqueeze(0)
    lp2 = _posterior(rng, T - 1, {f: {tok: 0.9} for f, tok in zip(f_t2, ref)}).unsqueeze(0)
    out1 = _fake_out(lp1, [T], [2 * T], seed=11, t20=2 * T)
    out2 = _fake_out(lp2, [T - 1], [2 * (T - 1)], seed=12, t20=2 * (T - 1))
    out2["hidden_40ms"] = {24: torch.randn(1, T - 1, 16), 48: torch.randn(1, T - 1, 16)}

    ens_t1 = ensemble_teacher_outputs(out1, out2, w1=0.45, w2=0.55, anchor="teacher1")
    ens_t2 = ensemble_teacher_outputs(out1, out2, w1=0.45, w2=0.55, anchor="teacher2")

    assert ens_t2["lengths_40ms"] is out2["lengths_40ms"]
    assert ens_t2["lengths_20ms"] is out2["lengths_20ms"]
    assert ens_t2["hidden_40ms"] is out2["hidden_40ms"]
    assert [f for f, _ in ctc_spikes(ens_t2["log_probs"][0])] == f_t2
    assert [f for f, _ in ctc_spikes(ens_t1["log_probs"][0])] == f_t1
    assert float(ens_t2["median_lag_40ms"][0]) == pytest.approx(-5.0)
    assert float(ens_t1["median_lag_40ms"][0]) == pytest.approx(-5.0)
    assert float(ens_t2["inter_teacher_per"][0]) == pytest.approx(float(ens_t1["inter_teacher_per"][0]))


def test_ensemble_anchor_teacher2_beats_both_teachers_on_t2_clock() -> None:
    rng = np.random.default_rng(13)
    w1, w2 = 0.45, 0.55
    t1_pairs, t2_pairs, ens_pairs = [], [], []
    spike_shifts = []
    for _ in range(30):
        ref, f2, f1, T = _variable_lag_utterance(rng)  # f1 sits 3-8 frames AFTER f2
        lp1 = _noisy_teacher(rng, ref, f1, T, err=0.10)
        lp2 = _noisy_teacher(rng, ref, f2, T, err=0.10)
        out1 = _fake_out(lp1.unsqueeze(0), [T], [2 * T], seed=1, t20=2 * T)
        out2 = _fake_out(lp2.unsqueeze(0), [T], [2 * T], seed=2, t20=2 * T)
        ens = ensemble_teacher_outputs(out1, out2, w1=w1, w2=w2, anchor="teacher2")
        t1_pairs.append((_greedy(lp1), ref))
        t2_pairs.append((_greedy(lp2), ref))
        ens_pairs.append((_greedy(ens["log_probs"][0]), ref))
        sp_ens = ctc_spikes(ens["log_probs"][0])
        sp_t2 = ctc_spikes(lp2)
        if sp_ens and sp_t2:
            spike_shifts.append(abs(sp_ens[0][0] - sp_t2[0][0]))
    assert _per(ens_pairs) < 0.5 * min(_per(t1_pairs), _per(t2_pairs))
    assert float(np.median(spike_shifts)) <= 1.0


