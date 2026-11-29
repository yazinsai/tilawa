"""CPU-only Phase 4 development replay. Never consumes the Phase 5 one-shot ledger.

    modal run modal/v2_phase4_calibrate.py --engine-sha <commit> --models full-c16=/v2-runs/full/onnx-c16-int8
    modal run modal/v2_phase4_calibrate.py --engine-sha <commit> --models <same> --run-id <id> --execute

Tune defaults in a lab experiment, commit, then repeat on these THREE development partitions only.
Freeze the selected commit on main before invoking Phase 5. This helper performs no threshold search.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_phase5_eval as p5

DEV_SUITES = ("lab-practice", "field-dev-v2", "help-train")


def field_dev_jobs(root: Path) -> list[dict]:
    """Validate all metadata, then open ONLY frozen dev audio/reports (never holdout files)."""
    base = root / "help-v2"
    doc = json.loads((base / "manifest.json").read_text())
    split = json.loads((root / "splits/help-v2-split.json").read_text())
    if (not split.get("frozen") or not split.get("sourceFingerprint")
            or split["sourceFingerprint"] != doc.get("sourceFingerprint")
            or set(split.get("sessionIds", {}).get("field-dev-v2", []))
            & set(split.get("sessionIds", {}).get("field-eval-v2", []))):
        raise ValueError("field development split is not frozen and disjoint")
    p5.field_eval_jobs(doc["sessions"], split)  # membership check uses metadata only
    rows = [r for r in doc["sessions"] if r["split"] == "field-dev-v2"]
    if {r["id"] for r in rows} != set(split["field-dev-v2"]):
        raise ValueError("field development members missing")
    jobs = []
    for row in rows:
        audio = p5.p0.within(base, row["audio"])
        report_path = p5.p0.within(base, row["report"])
        report = json.loads(report_path.read_text())
        sha = p5.p0.digest(audio)
        if sha != row["sha256"] or report["audio"]["sha256"] != sha:
            raise ValueError("field development audio hash mismatch")
        if (report.get("schema") != "tilawa.report/1" or not report["consent"]["send"]
                or (row.get("jsonSha256") and p5.p0.digest(report_path) != row["jsonSha256"])):
            raise ValueError("invalid/unconsented field development report")
        for key in ("mode", "passage", "policy"):
            if row.get(key) != report["session"].get(key):
                raise ValueError(f"field development session {key} mismatch")
        jobs.append(row | {"suite": "field-dev-v2", "audio": str(audio.relative_to(root.resolve())),
                           "audioSha256": sha, "originalReport": report,
                           "clockOffsetMs": report["audio"]["startMs"]})
    return jobs


if p5.modal is not None:
    modal = p5.modal
    app = modal.App("tilawa-v2-phase4-calibrate")
    enabled = not modal.is_local() or "--execute" in sys.argv
    worker = app.function if enabled else lambda **kw: lambda fn: fn
    image = (p5.image.add_local_file(Path(p5.__file__), "/root/v2_phase5_eval.py")
             .add_local_file(Path(__file__), "/root/v2_phase4_calibrate.py"))
else:
    app = None
    worker = lambda **kw: lambda fn: fn


@worker(image=image if app else None, volumes=p5.mounts if app else None,
        cpu=4, memory=8192, timeout=24 * 60 * 60)
def calibrate(src: bytes, engine_sha: str, models: dict, run_id: str) -> dict:
    p5.private.reload()
    root = Path("/private")
    out = root / "phase4-dev" / run_id
    if out.exists():
        raise ValueError("run-id already exists; use a new id for each calibration candidate")
    jobs = field_dev_jobs(root)  # fail before running any suite if the split is invalid
    results = {"engineSha": engine_sha, "suites": list(DEV_SUITES), "models": {}}
    with tempfile.TemporaryDirectory() as tmp:
        engine = p5._engine(src, Path(tmp))
        for key, path in models.items():
            model = Path("/student") / path.lstrip("/")
            model_info = p5.validate_model(model, key, require_int8=False)
            dst = out / key
            dst.mkdir(parents=True)
            commands = [
                ["node", "tools/v2_phase5_lab.mjs", "/lab/data/lab-v1.4/manifest-v1.json", str(model), key, str(dst / "lab"), "practice"],
                ["pnpm", "--filter", "@tilawa/core", "lab", "--manifest", str(dst / "lab/manifest.json"),
                 "--split", "practice", "--teacher", "none", "--model", str(model), "--listener", key,
                 "--out", str(dst / "lab/score.json")],
                ["pnpm", "--filter", "@tilawa/sdk", "bench:help", "--help", "/help", "--split", "train",
                 "--model", str(model), "--out", str(dst / "help"), "--report", str(dst / "help-train.json")],
            ]
            for command in commands:
                subprocess.run(command, cwd=engine, check=True)
            lab = json.loads((dst / "lab/score.json").read_text())
            expected = len(json.loads((dst / "lab/manifest.json").read_text())["sessions"])
            if lab["sessions"]["scored"] != expected or lab["sessions"]["excluded"]:
                raise ValueError("lab development sessions were excluded; calibration is incomplete")
            replays = {j["id"]: p5._replay(engine, j, model, dst / "field" / f"{j['id']}.json") for j in jobs}
            results["models"][key] = {"model": model_info, "field": p5.field_metrics(jobs, replays),
                "lab": lab,
                "help": json.loads((dst / "help-train.json").read_text())}
    p5.p0.write_json(out / "results.json", results)
    p5.private.commit()
    return {"output": str(out / "results.json"), "engineSha": engine_sha, "suites": list(DEV_SUITES)}


def main(engine_sha: str, models: str, run_id: str = "", execute: bool = False):
    if not p5.SHA.fullmatch(engine_sha):
        raise ValueError("engine-sha must be a full commit SHA")
    specs = p5.parse_models(models)
    if execute and (not run_id or not p5.RUN_ID.fullmatch(run_id)):
        raise ValueError("execute requires a safe unique run-id")
    if not execute:
        print(json.dumps({"dryRun": True, "suites": DEV_SUITES, "models": specs, "engineSha": engine_sha}))
        return
    print(json.dumps(calibrate.remote(p5.engine_archive(engine_sha), engine_sha, specs, run_id)))


if app is not None:
    main = app.local_entrypoint()(main)
