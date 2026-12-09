"""`init_from` warm start (tajweed polish) for both Super-Teacher trainers.

    uv run --python 3.12 --with torch --with transformers --with numpy --with scipy --with pyarrow --with soundfile \
        --with rapidfuzz --with pytest pytest tools/test_v2_teacher_train.py
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "tools", ROOT / "modal"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import v2_teacher_train as T1  # noqa: E402


def test_restore_or_init_prefers_the_runs_own_checkpoint(tmp_path: Path) -> None:
    def fresh():
        model = torch.nn.Linear(4, 3)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        return model, opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)

    src, _, _ = fresh()
    torch.save({"model": src.state_dict(), "state": {"step": 30000}}, tmp_path / "src.pt")
    events: list[tuple[str, dict]] = []
    emit = lambda event, **kw: events.append((event, kw))  # noqa: E731

    model, opt, sched = fresh()
    state, rolling = T1.restore_or_init(model, opt, sched, tmp_path / "run" / "ckpt.pt",
                                        {"init_from": str(tmp_path / "src.pt")}, emit)
    assert state == {"epoch": 0, "step": 0, "skipped_nonfinite": 0} and rolling == []
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), src.state_dict().values()))
    assert events == [("init_from", {"path": str(tmp_path / "src.pt"), "source_step": 30000})]

    # once the polish run has its own ckpt.pt, a restart resumes it and ignores init_from
    (tmp_path / "run").mkdir()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                "state": {"epoch": 1, "step": 7, "skipped_nonfinite": 0}}, tmp_path / "run" / "ckpt.pt")
    events.clear()
    state, _ = T1.restore_or_init(*fresh(), tmp_path / "run" / "ckpt.pt", {"init_from": str(tmp_path / "src.pt")}, emit)
    assert state["step"] == 7 and [e for e, _ in events] == ["resume"]

    # strict: a checkpoint for another architecture fails loudly instead of half-loading
    torch.save({"model": torch.nn.Linear(4, 2).state_dict()}, tmp_path / "other.pt")
    with pytest.raises(RuntimeError):
        T1.restore_or_init(*fresh(), tmp_path / "none" / "ckpt.pt", {"init_from": str(tmp_path / "other.pt")}, emit)


def _smoke_cfg(defaults: dict, tmp_path: Path, name: str, **kw) -> dict:
    return {**defaults, "name": name, "out_root": str(tmp_path), "manifest_path": str(tmp_path / "missing.json"),
            "dev_manifests": "", "blocklist_path": str(ROOT / "tools/bench_v2_blocklist.json"),
            "ref_v3_path": str(ROOT / "packages/core/assets/ref-v3.json"), "smoke": True, "tiny_backbone": True,
            "gradient_checkpointing": False, "codec_backend": "sim", "epochs": 1, "max_steps": 2, "grad_accum": 1,
            "aux_warmup_steps": 1, "aux_ramp_steps": 1, "freeze_backbone_steps": 1, "warmup_steps": 1,
            "ckpt_every": 2, "eval_every": 0, "eval_each_epoch": False, "log_every": 1, "avg_last_k": 2,
            "max_batch_s_per_gpu": 10.0, **kw}


def _events(capsys) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{\"event\"")]


@pytest.mark.parametrize("trainer", ["v2_teacher_train", "v3_teacher2_train"])
def test_polish_warm_start_with_zero_warmups(tmp_path: Path, capsys, trainer: str) -> None:
    mod = importlib.import_module(trainer)
    mod.run_ddp_worker(_smoke_cfg(mod.DEFAULTS, tmp_path, "base"))
    capsys.readouterr()

    src = tmp_path / "base" / "ckpt.pt"
    polish = _smoke_cfg(mod.DEFAULTS, tmp_path, "polish", init_from=str(src), aux_warmup_steps=0, aux_ramp_steps=0,
                        freeze_backbone_steps=0, warmup_steps=0)
    summary = mod.run_ddp_worker(polish)
    ev = _events(capsys)
    names = [e["event"] for e in ev]
    assert summary["step"] == 2
    assert "init_from" in names and "resume" not in names and "unfreeze_backbone" not in names
    assert next(e for e in ev if e["event"] == "init_from")["source_step"] == 2
    first = next(e for e in ev if e["event"] == "train")
    assert first["step"] == 1 and first["epoch"] == 0  # a fresh schedule, not the source run's step
    assert first["aux_scale"] == 1.0  # every head trains from the first step
    assert first["lr_backbone"] == pytest.approx(polish["backbone_lr"])  # no warmup ramp

    # a restart of the same polish run resumes its own checkpoint instead of re-seeding from init_from
    mod.run_ddp_worker({**polish, "max_steps": 3, "epochs": 2})
    names = [e["event"] for e in _events(capsys)]
    assert "resume" in names and "init_from" not in names
