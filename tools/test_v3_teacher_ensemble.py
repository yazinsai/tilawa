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
    unpack_teacher_targets,
)
from v3_teacher_ensemble import (  # noqa: E402
    EnsembleTeacher,
    Wav2Vec2SuperTeacher,
    Wav2Vec2TeacherConfig,
    WaveFeatureExtractor,
    align_time_grid,
    check_backbone_license,
    ctc_nll,
    ensemble_teacher_outputs,
    fit_temperature,
    load_any_teacher,
    tiny_wav2vec2_config,
)

SR = 16_000
REF = [3, 32, 13, 25, 32, 1, 24, 34, 27, 32]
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

    assert ens["log_probs"].shape == lp1.shape and ens["timing_log_probs"].shape == (2, 12, VOCAB_SIZE)
    assert ens["lengths_40ms"] is out1["lengths_40ms"] and ens["hidden_40ms"] is out1["hidden_40ms"]
    expected = F.log_softmax(w1 * lp1[0] / T1 + w2 * lp2[0, :6] / T2, dim=-1)
    torch.testing.assert_close(ens["log_probs"][0], expected)
    # Utterance 1 (Teacher 2 one 20 ms frame short): its last frame repeats into Teacher 1's grid.
    t2_last = out2["timing_log_probs"][1, 6]
    torch.testing.assert_close(ens["timing_log_probs"][1, 7],
                               F.log_softmax(w1 * out1["timing_log_probs"][1, 7] / T1 + w2 * t2_last / T2, dim=-1))
    p_bnd = (w1 * torch.sigmoid(out1["boundary_logits"][0]) + w2 * torch.sigmoid(out2["boundary_logits"][0, :12])) / (w1 + w2)
    torch.testing.assert_close(torch.sigmoid(ens["boundary_logits"][0]), p_bnd)
    p_gem = (w1 * out1["gem_logits"][0].softmax(-1) + w2 * out2["gem_logits"][0, :12].softmax(-1)) / (w1 + w2)
    torch.testing.assert_close(ens["gem_logits"][0].softmax(-1), p_gem)
    ss = ens["speech_state_logits"].softmax(-1)[1, :8, 1]
    assert math.isclose(float(ens["active_speech_ratio"][1]), float(ss.mean()), rel_tol=1e-5)
    torch.testing.assert_close(ens["log_probs_t2"][0], lp2[0, :6])


def test_inter_teacher_per_counts_greedy_disagreement() -> None:
    def onehot(ids: list[int]) -> torch.Tensor:
        return torch.log(F.one_hot(torch.tensor(ids), VOCAB_SIZE).float() * 0.99 + 0.01 / VOCAB_SIZE).unsqueeze(0)

    a, b = [3, 0, 4, 0, 5, 5], [3, 0, 6, 0, 5, 5]
    out1 = _fake_out(onehot(a), [6], [12], seed=1, t20=12)
    out2 = _fake_out(onehot(b), [6], [12], seed=2, t20=12)
    assert math.isclose(float(ensemble_teacher_outputs(out1, out2)["inter_teacher_per"][0]), 1 / 3, rel_tol=1e-6)
    assert float(ensemble_teacher_outputs(out1, out1)["inter_teacher_per"][0]) == 0.0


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


def test_checkpoint1_report_refuses_holdouts_and_fails_closed() -> None:
    from v3_ensemble_extract import checkpoint1_report

    g = torch.Generator().manual_seed(9)
    item = {"lp1": torch.randn(20, VOCAB_SIZE, generator=g).log_softmax(-1),
            "lp2": torch.randn(20, VOCAB_SIZE, generator=g).log_softmax(-1), "ref": REF, "canonical": None,
            "device": "studio"}
    with pytest.raises(ValueError, match="Holdout"):
        checkpoint1_report({"gold-dev": [item], "lab-exam": [item]})
    report = checkpoint1_report({"gold-dev": [item]})
    assert set(report["systems"]) == {"teacher1", "teacher2", "ensemble"}
    assert report["systems"]["ensemble"]["studio"]["clips"] == 1
    assert report["gates"]["go"] is False  # random teachers, no e1b-dev, no bench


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

