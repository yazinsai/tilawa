"""Local tests for Modal worker retries. All checkpoints and volume calls are synthetic."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "modal"), str(ROOT / "tools")]
import v2_phase4_calibrate as cal
import v2_phase5_eval as ev


def test_calibration_reuses_partial_run_and_rejects_completed_run(tmp_path, monkeypatch):
    run = tmp_path / "phase4-dev" / "candidate"
    dst = run / "full-c16"
    lab = {"listener": "full-c16", "reference": "ref-v3",
           "sessions": {"scored": 1, "practice": 1, "excluded": []}}
    ev.p0.write_json(dst / "lab/manifest.json", {"sessions": [{"id": "practice"}]})
    ev.p0.write_json(dst / "lab/score.json", lab)
    ev.p0.write_json(dst / "field/dev.json", {"audioSha256": "audio-hash", "warnings": []})
    help_path = dst / "help-train.json"
    help_path.write_text('{"model":')  # partial write before preemption
    report = {"model": "test-model", "clips": 1, "free": {"tp": 1, "fp": 0, "fn": 0},
              "declared": {"tp": 1, "fp": 0, "fn": 0}}
    commands = []
    snapshots = []

    def commit():
        snapshots.append((cal._help_checkpoint(help_path, "test-model"), (run / "results.json").exists()))
        if snapshots.count((report, False)) == 1 and snapshots[-1] == (report, False):
            raise InterruptedError("preempted after the help checkpoint")

    def run_command(command, *, cwd, check):
        assert "bench:help" in command
        commands.append(command)
        ev.p0.write_json(Path(command[command.index("--report") + 1]), report)

    monkeypatch.setattr(cal, "DATA", tmp_path)
    monkeypatch.setattr(ev, "private", SimpleNamespace(reload=lambda: None, commit=commit), raising=False)
    monkeypatch.setattr(cal, "field_dev_jobs", lambda root: [{"id": "dev", "audioSha256": "audio-hash"}])
    monkeypatch.setattr(ev, "validate_model", lambda *args, **kwargs: {"id": "test-model"})
    monkeypatch.setattr(ev, "_engine", lambda src, path: path)
    monkeypatch.setattr(ev, "field_metrics", lambda jobs, replays: {"count": len(replays)})
    monkeypatch.setattr(cal.subprocess, "run", run_command)
    args = (b"source", "engine", {"full-c16": "/onnx"}, "candidate")

    with pytest.raises(InterruptedError):
        cal.calibrate(*args)
    assert not (run / "results.json").exists()
    result = cal.calibrate(*args)
    output = json.loads(Path(result["output"]).read_text())
    assert output["models"]["full-c16"]["lab"] == lab
    assert output["models"]["full-c16"]["help"] == report
    assert output["models"]["full-c16"]["field"] == {"count": 1}
    assert len(commands) == 1
    assert (report, False) in snapshots
    assert snapshots[-1] == (report, True)
    with pytest.raises(ValueError, match="run-id already exists"):
        cal.calibrate(*args)


def test_frozen_registration_and_finish_retry_preserve_one_shot_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "OUT", tmp_path, raising=False)
    monkeypatch.setattr(ev, "private", SimpleNamespace(reload=lambda: None, commit=lambda: None), raising=False)
    run = tmp_path / "frozen"
    doc = {"runId": "frozen", "registrationId": "same-attempt", "registeredAt": "start",
           "frozenSha": "sha", "models": {}, "allowSecondPass": None}
    ev.p0.write_json(run / "frozen.json", doc)

    # The worker stopped after writing frozen.json and before recording it in the ledger.
    for _ in range(2):
        assert ev.register_pass("frozen", {}, {}, [], "", "same-attempt") == doc
    with pytest.raises(SystemExit):
        ev.register_pass("frozen", {}, {}, [], "", "new-attempt")

    result = {"completedAt": "end", "metrics": {"full-c16": {}}}
    ev.p0.write_json(run / "results.json", result)
    for _ in range(2):
        assert ev.finish("frozen", {})["metrics"] == result["metrics"]
    assert [row["status"] for row in ev._ledger()] == ["started", "completed"]
    assert json.loads((run / "results.json").read_text()) == result


def test_frozen_model_retry_reuses_completed_suite(tmp_path, monkeypatch):
    src = b"archive"
    model = {"onnxSha256": "onnx", "manifestSha256": "manifest"}
    run = tmp_path / "frozen"
    ev.p0.write_json(run / "frozen.json", {"engineArchiveSha256": hashlib.sha256(src).hexdigest(),
                                         "models": {"full-c16": model}})
    result = {"status": "ok", "metrics": {"per": 0.03}}
    ev.p0.write_json(run / "suite-results/full-c16/lab-exam.json", result)
    ev.p0.write_json(tmp_path / "engine/packages/core/assets/ref-v3.json", {})
    monkeypatch.setattr(ev, "OUT", tmp_path, raising=False)
    monkeypatch.setattr(ev, "private", SimpleNamespace(reload=lambda: None), raising=False)
    monkeypatch.setattr(ev, "validate_model", lambda *args: model)
    monkeypatch.setattr(ev, "_engine", lambda src, path: tmp_path / "engine")
    monkeypatch.setattr(ev, "bench_blockers", lambda read: {})
    monkeypatch.setattr(ev.subprocess, "run", lambda *args, **kwargs: pytest.fail("reran cached suite"))
    assert ev.run_model(src, "frozen", "full-c16", "/onnx", ["lab-exam"], ["lab-exam"]) == {"lab-exam": result}
