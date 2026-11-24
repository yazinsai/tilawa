"""Phase 0.3: frozen rc.1 replay + calibrated label-blind ASR, private volume only.

No GPU/replay runs by default:
    python3 tools/v2_phase0_pareto.py dry-run
    modal run modal/v2_phase0_baseline.py --models full,lite
After Phase 0.2 ingestion and explicit authorization:
    modal run modal/v2_phase0_baseline.py --models full,lite --execute
    modal run modal/v2_phase0_baseline.py --models full,lite --execute --asr

Inputs: /juz-1-13/manifest.json, /help-v2/manifest.json (eval-manifest/1).
Outputs: tilawa-private-eval:/baseline-rc1/{replays,clips,asr,queue.json,
         calibration.json,triage.json,summary.md,pareto.svg}.

ASR calibration input (optional, must already be on the private volume):
/baseline-rc1/calibration-input.json = {items:[{id,path,startS,endS,text,
kind:clean|omission|substitution,verdict:match|mismatch,humanReview:verbatim}]}
path is relative to the private volume root. Models receive only id and audio.
At least five reviewed examples per kind are required; failed/missing calibration
leaves the full unresolved queue for listening. Human decisions may be saved as
/baseline-rc1/human-reviews.json = {queueItemId:{audioSha256,verdict:
false-warning|real-slip|unresolved,category,verbatim}}. Never changes input labels.

Lab/source inputs are read-only by convention (compatible with the installed
Modal SDK). No volume is created automatically. Resume reuses replay with identical source/input/model
hashes, refuses stale state, and uses model revisions + audio hashes for ASR.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), "/harness"]
import v2_phase0_pareto as core

app = modal.App("tilawa-v2-phase0-baseline")
# Modal hydrates every registered function before the local entrypoint. Register
# no workers for dry-run, so even missing volumes/images need no cloud work.
EXECUTE = not modal.is_local() or "--execute" in sys.argv
worker = app.function if EXECUTE else lambda **_kwargs: lambda fn: fn
private = modal.Volume.from_name("tilawa-private-eval")
lab = modal.Volume.from_name("tilawa-lab")
cache = modal.Volume.from_name("tilawa-hf-cache")
DATA = Path("/private")
OUT = DATA / "baseline-rc1"

cpu = (modal.Image.debian_slim(python_version="3.12").apt_install("curl", "ca-certificates", "ffmpeg")
       .run_commands("curl -fsSL https://deb.nodesource.com/setup_22.x | bash -", "apt-get install -y nodejs",
                     "npm install --prefix /deps typescript@5.9.3 @types/node@22.10.0 onnxruntime-node@1.30.0")
       .add_local_file(ROOT / "tools/v2_phase0_pareto.py", "/harness/v2_phase0_pareto.py")
       .add_local_file(ROOT / "tools/review_asr_core.py", "/harness/review_asr_core.py")
       .add_local_file(ROOT / "tools/v2_phase0_replay.mjs", "/harness/v2_phase0_replay.mjs"))
asr_image = (modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.12")
             .apt_install("ffmpeg").pip_install("qwen-asr==0.0.6", "faster-whisper==1.2.1", "torch==2.8.0", "torchaudio==2.8.0",
                                                    "ctranslate2==4.6.0", "soundfile", "huggingface_hub==0.36.0")
             .env({"HF_HOME": "/cache/hf"})
             .add_local_file(ROOT / "tools/v2_phase0_pareto.py", "/harness/v2_phase0_pareto.py")
             .add_local_file(ROOT / "tools/review_asr_core.py", "/harness/review_asr_core.py"))


def unpack_sdk(src: bytes, target: Path) -> Path:
    with tarfile.open(fileobj=io.BytesIO(src), mode="r:gz") as archive:
        archive.extractall(target, filter="data")
    sdk = target / "packages/tilawa-core"
    if json.loads((sdk / "package.json").read_text())["version"] != "1.0.0-rc.1":
        raise ValueError("unexpected frozen SDK version")
    if core.ENGINE not in (sdk / "scripts/pin.mjs").read_text():
        raise ValueError("unexpected frozen engine pin")
    return sdk


@worker(image=cpu, volumes={"/private": private, "/lab": lab},
              cpu=2, memory=8192, timeout=12 * 60 * 60, max_containers=1)
def replay_all(src: bytes, models: list[str]) -> dict:
    """One bounded CPU container; no lab decode shortcuts or evidence-only replays."""
    import hashlib
    private.reload()
    lab.reload()
    jobs = core.inventory(DATA)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sdk = unpack_sdk(src, Path(tmp))
        (sdk / "node_modules").symlink_to("/deps/node_modules")
        subprocess.run(["/deps/node_modules/.bin/tsc", "-p", "tsconfig.json"], cwd=sdk, check=True, capture_output=True, text=True)
        registry = json.loads((sdk / "src/runtime/models-v1.json").read_text())
        run_meta = {"sdkCommit": core.FROZEN, "engineCommit": core.ENGINE, "sourceSha256": hashlib.sha256(src).hexdigest(),
                    "replayHarnessSha256": core.digest(Path("/harness/v2_phase0_replay.mjs")), "pushMs": 20,
                    "referenceSha256": core.digest(sdk / "assets/ref-v2.json")}
        replays = []
        for tier in models:
            entry = next(t for t in registry["tiers"] if t["tier"] == tier)
            # Prefer lab exports. Lite may be absent: fetch exactly the frozen
            # registry URL into the private output, validate bytes before replay.
            model_dir = Path("/lab/data/models") / ("spliced-clean-int8" if tier == "full" else "spliced-clean-lite-int8")
            if not (model_dir / "manifest.json").exists():
                import urllib.request
                model_dir = OUT / "models" / tier
                model_dir.mkdir(parents=True, exist_ok=True)
                filename = entry["manifest"]["file"]
                dest = core.within(model_dir, filename)
                if not dest.exists() or core.digest(dest) != entry["sha256"]:
                    with urllib.request.urlopen("https://tilawa.dev/v1/" + entry["base"] + filename) as resp, dest.with_suffix(".tmp").open("wb") as f:
                        while block := resp.read(1024 * 1024):
                            f.write(block)
                    dest.with_suffix(".tmp").replace(dest)
                core.write_json(model_dir / "manifest.json", entry["manifest"])
            manifest = json.loads((model_dir / "manifest.json").read_text())
            if core.digest(core.within(model_dir, manifest["file"])) != entry["sha256"] or manifest != entry["manifest"]:
                raise ValueError(f"{tier}: lab/export model differs from frozen registry")
            for job in jobs:
                dst = OUT / "replays" / tier / f"{job['suite']}.{job['id']}.json"
                provenance = run_meta | {"audioSha256": job["audioSha256"], "modelSha256": entry["sha256"],
                                         "jobSha256": hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()}
                if dst.exists():
                    replay = json.loads(dst.read_text())
                    if replay["provenance"] != provenance:
                        raise ValueError(f"stale replay {dst}; use a new output or explicitly archive old results")
                else:
                    config = {"sdkDir": str(sdk), "audio": str(DATA / job["audio"]), "job": job,
                              "tier": tier, "modelDir": str(model_dir)}
                    cfg = Path(tmp) / "config.json"
                    core.write_json(cfg, config)
                    raw = Path(tmp) / "replay.json"
                    subprocess.run(["node", "/harness/v2_phase0_replay.mjs", str(cfg), str(raw)], check=True)
                    replay = json.loads(raw.read_text())
                    replay["warnings"] = core.confirmed(replay["events"])
                    replay["provenance"] = provenance
                    core.write_json(dst, replay)
                    private.commit()
                # Evidence remains in the per-recording file; aggregation only
                # needs events and warnings, not every posterior for 18h audio.
                replay.pop("evidence", None)
                replays.append(replay)
                print(f"{tier} {job['suite']}/{job['id']}: {len(replay['warnings'])} confirmed warnings", flush=True)
        queue = core.prepare_queue(jobs, replays, json.loads((sdk / "assets/ref-v2.json").read_text()), DATA, OUT)
        core.write_json(OUT / "queue.json", queue)
        core.write_json(OUT / "provenance.json", run_meta | {"models": models, "jobs": len(jobs)})
        summary = core.analyze_directory(OUT)
        private.commit()
        return {"jobs": len(jobs), "triageClips": len(queue["items"]), "summary": summary}


@worker(image=asr_image, gpu="L4", volumes={"/private": private, "/cache": cache},
              memory=16384, timeout=6 * 60 * 60, max_containers=1)
def transcribe(name: str, clips: list[dict]) -> dict:
    """Only opaque clip IDs + paths reach the independent transcriber, never labels."""
    import dataclasses
    import hashlib
    import importlib.metadata
    from huggingface_hub import snapshot_download
    private.reload()
    cache.reload()
    repo = "Qwen/Qwen3-ASR-1.7B" if name == "qwen3" else "Systran/faster-whisper-large-v3"
    output = OUT / "asr" / f"{name}.json"
    previous = json.loads(output.read_text()) if output.exists() else {}
    path = snapshot_download(repo, revision=previous.get("model", {}).get("revision"))
    revision = Path(path).name
    config = {"language": "Arabic" if name == "qwen3" else "ar", "referencePrompt": None,
              "decoding": "max_new_tokens=512" if name == "qwen3" else "beam=5,vad=false,condition_on_previous_text=false"}
    meta = {"id": repo, "revision": revision, "config": config, "provider": "Modal/HuggingFace",
            "torchVersion": importlib.metadata.version("torch"),
            "ctranslate2Version": importlib.metadata.version("ctranslate2"),
            "packageVersion": importlib.metadata.version("qwen-asr" if name == "qwen3" else "faster-whisper")}
    if previous and previous["model"] != meta:
        raise ValueError("ASR revision/config changed; archive previous outputs before replacing")
    results = previous.get("results", {})
    if name == "qwen3":
        import torch
        from qwen_asr import Qwen3ASRModel
        model = Qwen3ASRModel.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0", max_inference_batch_size=1, max_new_tokens=512)
    else:
        from faster_whisper import WhisperModel
        model = WhisperModel(path, device="cuda", compute_type="float16")
    for clip in clips:
        audio = core.within(DATA, clip["path"])
        sha = hashlib.sha256(audio.read_bytes()).hexdigest()
        if clip["id"] in results:
            if results[clip["id"]]["audioSha256"] != sha:
                raise ValueError("stale ASR audio")
            continue
        if name == "qwen3":
            r = model.transcribe(audio=str(audio), language="Arabic")[0]
            raw = dataclasses.asdict(r) if dataclasses.is_dataclass(r) else {"text": r.text, "language": r.language}
            transcript = r.text
        else:
            segs, info = model.transcribe(str(audio), language="ar", beam_size=5, condition_on_previous_text=False, vad_filter=False, word_timestamps=True)
            raw = {"segments": [{"start": s.start, "end": s.end, "text": s.text, "avgLogprob": s.avg_logprob,
                                  "words": [{"word": w.word, "start": w.start, "end": w.end, "probability": w.probability} for w in s.words or []]} for s in segs],
                   "languageProbability": info.language_probability}
            transcript = " ".join(s["text"].strip() for s in raw["segments"])
        results[clip["id"]] = {"audioSha256": sha, "transcript": transcript, "raw": raw, "prompt": None}
        # Persist incrementally so a timeout does not lose a completed batch.
        core.write_json(output, {"model": meta, "results": results})
        private.commit()
    cache.commit()
    return {"model": meta, "results": results}


@worker(image=cpu, volumes={"/private": private}, timeout=30 * 60, memory=4096)
def asr_plan(calibration_only: bool = False) -> list[dict]:
    """Calibration is transcribed first and kept separate from label-blind inputs."""
    private.reload()
    cal_path = OUT / "calibration-input.json"
    calibration = json.loads(cal_path.read_text())["items"] if cal_path.exists() else []
    clips = []
    for item in calibration:
        if not item.get("humanReview") or item.get("kind") not in ("clean", "omission", "substitution") or item.get("verdict") != ("match" if item.get("kind") == "clean" else "mismatch"):
            raise ValueError("calibration requires reviewed clean/omission/substitution findings")
        ident = "calibration." + item["id"]
        if not __import__("re").fullmatch(r"[A-Za-z0-9_.-]+", ident):
            raise ValueError("unsafe calibration id")
        dst = OUT / "clips" / f"{ident}.wav"
        core.clip_audio(core.within(DATA, item["path"]), dst, item["startS"], item["endS"])
        clips.append({"id": ident, "path": str(dst.relative_to(DATA))})
    if not calibration_only:
        queue = json.loads((OUT / "queue.json").read_text())
        clips += [{"id": i["id"], "path": "baseline-rc1/" + i["clip"]} for i in queue["items"]]
    private.commit()
    return clips


@worker(image=cpu, volumes={"/private": private}, timeout=30 * 60, memory=4096)
def finish_asr() -> dict:
    private.reload()
    cal_path = OUT / "calibration-input.json"
    calibration = json.loads(cal_path.read_text())["items"] if cal_path.exists() else []
    calibration = [c | {"id": "calibration." + c["id"]} for c in calibration]
    assessments = {}
    for p in (OUT / "asr").glob("*.json"):
        data = json.loads(p.read_text())
        assessments[p.stem] = core.calibrate(calibration, data["results"]) | {"model": data["model"]}
    core.write_json(OUT / "calibration.json", assessments)
    summary = core.analyze_directory(OUT)
    private.commit()
    return summary


@app.local_entrypoint()
def main(models: str = "full,lite", execute: bool = False, asr: bool = False):
    tiers = models.split(",")
    if not tiers or len(set(tiers)) != len(tiers) or any(t not in ("full", "lite") for t in tiers):
        raise ValueError("--models full,lite (or full / lite)")
    if not execute:
        print(json.dumps({"dryRun": True, "models": tiers, "sdkCommit": core.FROZEN, "engineCommit": core.ENGINE,
                          "expected": {"juz-1-13": 14, "help-v2": 108}, "asrRequested": asr, "gpuStarted": False}, indent=2))
        return
    print(json.dumps(replay_all.remote(core.frozen_archive(), tiers), ensure_ascii=False, indent=2))
    if asr:
        calibration = asr_plan.remote(True)
        if calibration:
            for name in ("qwen3", "whisper"):
                transcribe.remote(name, calibration)
            finish_asr.remote()
        clips = asr_plan.remote()
        if clips:
            for name in ("qwen3", "whisper"):
                transcribe.remote(name, clips)
        print(json.dumps(finish_asr.remote(), ensure_ascii=False, indent=2))
