"""Build and run `timing-bench-v3` (PLAN-v3.md §6 Phase 2 item 1, §7 Word Timing gate). Engine: tools/v3_timing_bench.py.

Studio: Quran.com QDC word segments, tools/v3_timing_bench.py QDC_RECITERS x SURAHS, frozen under
tilawa-private-eval:/phase5-inputs/timing-bench-v3/ (manifest.json, audio/*.flac 16 kHz mono, qdc/*.json as fetched).
Phone: clean lab-v1.5 sessions on the phone channel from tilawa-lab, timed by `said[].startS/endS`. lab-practice (dev)
always; lab-exam (eval) only with --include-eval.

    python3 modal/v3_timing_bench.py --dry-run         # local: plan + reference tokens from repo files, no volumes
    python3 modal/v3_timing_bench.py --local-smoke     # local: synthetic +80/+240 ms posteriors through every metric
    modal run modal/v3_timing_bench.py --build [--overwrite]
    modal run modal/v3_timing_bench.py --model /student/v1/onnx-c16 --kind onnx --tag v1
    modal run modal/v3_timing_bench.py --model /student/v3-runs/lite/ckpt_avg.pt --kind student --tag v3-lite \\
        --chunk 16 --left 256 --baseline v1
    modal run modal/v3_timing_bench.py --model /teacher/runs/t1/ckpt_avg3.pt --kind teacher --tag teacher1

Each run writes runs/<tag>.json (report + gate) and runs/<tag>.predictions.json (word times, re-scorable with
`tools/v3_timing_bench.py score`) under the suite. --export-posteriors adds posteriors/<tag>/<file>.json for an SDK
`startMemorization` cross-check, which then scores its own word times with `tools/v3_timing_bench.py score`.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable
import urllib.request

try:
    import modal
    if not hasattr(modal, "App"):  # repo modal/ shadows SDK when invoked from root
        modal = None
except ImportError:
    modal = None

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "tools"), "/repo/tools"):
    if _p not in sys.path and os.path.isdir(_p):
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402


def _load_engine():
    """tools/v3_timing_bench.py by path: this file shares its module name, so a plain import could find itself."""
    for path in (ROOT / "tools/v3_timing_bench.py", Path("/repo/tools/v3_timing_bench.py")):
        if path.exists():
            spec = importlib.util.spec_from_file_location("v3_timing_bench_engine", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod
    raise ImportError("tools/v3_timing_bench.py not found")


tb = _load_engine()

SR = 16_000
INPUTS_DIR = "phase5-inputs"
LAB_ROOT = Path("/lab/data/lab-v1.5")
FBANK = dict(num_mel_bins=80, sample_frequency=SR, dither=0.0, energy_floor=1e-10, high_freq=-400)
FBANK_LOG_EPS = -23.0259
STREAMING_PAD = 7 + 2 * 3
TEACHER_WINDOW_S, TEACHER_CONTEXT_S = 20.0, 2.0
USER_AGENT = "tilawa-timing-bench/1"
Posteriors = dict[str, np.ndarray]
Runner = Callable[[np.ndarray], Posteriors]


def suite_dir(root: Path = Path("/private")) -> Path:
    return root / INPUTS_DIR / tb.SUITE


# ---------------------------------------------------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------------------------------------------------

def read_audio(path: Path) -> np.ndarray:
    """Any audio file -> float32 16 kHz mono in [-1, 1]."""
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(pcm, dtype=np.float32).copy()


def to_flac(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", str(SR),
                    "-sample_fmt", "s16", "-map_metadata", "-1", "-fflags", "+bitexact", str(dst)], check=True)


def fbank(wave: np.ndarray):
    import torch
    import torchaudio

    return torchaudio.compliance.kaldi.fbank(torch.from_numpy(np.ascontiguousarray(wave)).unsqueeze(0), **FBANK)


# ---------------------------------------------------------------------------------------------------------------------
# Model runners: wave -> {"log_probs": [T40, V], "timing_log_probs": [T20, V]} (whichever the model has)
# ---------------------------------------------------------------------------------------------------------------------

def stream_frames(feats: np.ndarray, chunk: int, step: Callable[[np.ndarray], dict[str, np.ndarray]]) -> Posteriors:
    """Chunked streaming over a [T10, 80] fbank exactly as the SDK feeds the ONNX graph."""
    T_win, shift = chunk * 2 + STREAMING_PAD, chunk * 2
    n = int(feats.shape[0])
    need_20 = max(1, (n - 7) // 2)
    need_40 = (need_20 + 1) // 2
    total = T_win + (max(1, -(-need_40 // (chunk // 2))) - 1) * shift
    f = np.concatenate([feats, np.full((max(0, total - n), feats.shape[1]), FBANK_LOG_EPS, dtype=np.float32)])
    parts: dict[str, list[np.ndarray]] = defaultdict(list)
    for a in range(0, total - T_win + 1, shift):
        for h, v in step(f[None, a: a + T_win]).items():
            parts[h].append(v)
    return {h: np.concatenate(v)[: need_40 if tb.FRAME_MS[h] == 40.0 else need_20] for h, v in parts.items()}


def onnx_runner(model_dir: Path) -> tuple[str, Runner]:
    """A v1 or v2/v3 streaming ONNX export directory (manifest.json + model file)."""
    import onnxruntime as ort

    man = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    vocab = {"muaalem-v3_2-phonemes": "legacy_43", "tilawa-atomic-v3": "ref_v3"}[man["inventory"]]
    sess = ort.InferenceSession(str(model_dir / man.get("file", "model.onnx")), providers=["CPUExecutionProvider"])
    outs = [o.name for o in sess.get_outputs() if not o.name.startswith("new_")]
    states = man["states"]

    def run(wave: np.ndarray) -> Posteriors:
        st = {s["name"]: np.zeros(s["shape"], dtype=np.int64 if s["dtype"] == "int64" else np.float32) for s in states}

        def step(x: np.ndarray) -> dict[str, np.ndarray]:
            nonlocal st
            res = sess.run(None, {"x": x, **st})
            st = {s["name"]: r for s, r in zip(states, res[len(outs):])}
            return {h: res[i][0] for i, h in enumerate(outs) if h in tb.FRAME_MS}

        return stream_frames(fbank(wave).numpy().astype(np.float32), int(man["chunk"]), step)

    return vocab, run


def student_runner(ckpt: Path, chunk: int, left: int) -> tuple[str, Runner]:
    """A `TilawaV2Student` checkpoint (v2/v3 full, lite or bridge), streamed chunk by chunk in PyTorch."""
    import torch
    from v2_student_model import load_student_checkpoint

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_student_checkpoint(ckpt, map_location="cpu")
    model = model.to(dev).eval()

    def run(wave: np.ndarray) -> Posteriors:
        with torch.no_grad():
            out = model.stream_utterance_pytorch(fbank(wave).to(dev), chunk=chunk, left=left)
        return {h: out[h].float().cpu().numpy() for h in tb.FRAME_MS if h in out}

    return model.config.vocab, run


def teacher_runner(ckpt: Path) -> tuple[str, Runner]:
    """An offline Super-Teacher checkpoint (w2v-bert or wav2vec2), run over TEACHER_WINDOW_S windows with
    TEACHER_CONTEXT_S context each side; each window keeps the frames of its centre."""
    import torch
    from v3_teacher_ensemble import feature_extractor_for, load_any_teacher

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_any_teacher(ckpt, dev)
    model = model.to(dev).eval()
    fe = feature_extractor_for(model)

    def run(wave: np.ndarray) -> Posteriors:
        hop, ctx = int(TEACHER_WINDOW_S * SR), int(TEACHER_CONTEXT_S * SR)
        parts: dict[str, list[np.ndarray]] = defaultdict(list)
        for a in range(0, len(wave), hop):
            lo, hi = max(0, a - ctx), min(len(wave), a + hop + ctx)
            enc = fe([wave[lo:hi]], sampling_rate=SR, return_tensors="pt")
            inp = enc["input_features"] if "input_features" in enc else enc["input_values"]
            mask = enc.get("attention_mask")
            with torch.no_grad():
                out = model(inp.to(dev), mask.to(dev) if mask is not None else None)
            for h, frame_ms in tb.FRAME_MS.items():
                x = out[h][0].float().cpu().numpy()
                keep_lo = round((a - lo) / SR * 1000 / frame_ms)
                keep_hi = keep_lo + round((min(a + hop, len(wave)) - a) / SR * 1000 / frame_ms)
                parts[h].append(x[keep_lo:keep_hi])
        return {h: np.concatenate(v) for h, v in parts.items()}

    return "ref_v3", run


def ensemble_runner(ckpt1: Path, ckpt2: Path, *, w1: float = 0.45, w2: float = 0.55,
                    temp1: float = 1.4123, temp2: float = 1.5451, anchor: str = "teacher2") -> tuple[str, Runner]:
    """Two-teacher calibrated ensemble scored over TEACHER_WINDOW_S windows with TEACHER_CONTEXT_S context."""
    import torch
    from v3_teacher_ensemble import EnsembleTeacher, WaveFeatureExtractor, load_any_teacher

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t1, _ = load_any_teacher(ckpt1, dev)
    t2, _ = load_any_teacher(ckpt2, dev)
    ens = EnsembleTeacher(t1, t2, w1=w1, w2=w2, temp1=temp1, temp2=temp2, anchor=anchor).to(dev).eval()
    fe = WaveFeatureExtractor(normalize=False)

    def run(wave: np.ndarray) -> Posteriors:
        hop, ctx = int(TEACHER_WINDOW_S * SR), int(TEACHER_CONTEXT_S * SR)
        parts: dict[str, list[np.ndarray]] = defaultdict(list)
        for a in range(0, len(wave), hop):
            lo, hi = max(0, a - ctx), min(len(wave), a + hop + ctx)
            enc = fe([wave[lo:hi]], sampling_rate=SR, return_tensors="pt")
            with torch.no_grad():
                out = ens(enc["input_features"].to(dev), enc["attention_mask"].to(dev))
            for h, frame_ms in tb.FRAME_MS.items():
                x = out[h][0].float().cpu().numpy()
                keep_lo = round((a - lo) / SR * 1000 / frame_ms)
                keep_hi = keep_lo + round((min(a + hop, len(wave)) - a) / SR * 1000 / frame_ms)
                parts[h].append(x[keep_lo:keep_hi])
        return {h: np.concatenate(v) for h, v in parts.items()}

    return "ref_v3", run


def load_runner(kind: str, model: str, chunk: int, left: int) -> tuple[str, Runner]:
    path = Path(model)
    if kind == "onnx":
        return onnx_runner(path)
    if kind == "student":
        return student_runner(path, chunk, left)
    if kind == "teacher":
        return teacher_runner(path)
    raise ValueError(f"--kind must be onnx, student or teacher, not {kind!r}")


# ---------------------------------------------------------------------------------------------------------------------
# Scoring a model over the slices
# ---------------------------------------------------------------------------------------------------------------------

def lab_items(split: str) -> tuple[list[dict[str, Any]], int]:
    """Clean lab-v1.5 sessions of a split as phone-channel timing items, and how many sessions were skipped."""
    manifest = json.loads((LAB_ROOT / "manifest-v1.json").read_text(encoding="utf-8"))
    items, skipped = [], 0
    for s in manifest["sessions"]:
        if s.get("split") != split:
            continue
        sess = json.loads((LAB_ROOT / "sessions" / f"{s['id']}.json").read_text(encoding="utf-8"))
        words = tb.lab_timed_words(sess)
        if words is None:
            skipped += 1
            continue
        items.append({"id": f"{s['id']}.phone", "reciter": sess.get("speaker"), "surah": (sess.get("meta") or {}).get("surah"),
                      "audio": LAB_ROOT / "sessions" / f"{s['id']}.phone.wav", "words": words})
    return items, skipped


def score_items(items: list[dict[str, Any]], run: Runner, ref: tb.RefText, export: Path | None) -> list[dict[str, Any]]:
    out = []
    for it in items:
        post = run(read_audio(it["audio"]))
        out.append({"id": it["id"], "reciter": it["reciter"], "surah": it["surah"],
                    "score": tb.score_file(it["words"], post, ref)})
        if export is not None:
            export.mkdir(parents=True, exist_ok=True)
            (export / f"{it['id']}.json").write_text(
                json.dumps(tb.posteriors_doc(it["id"], it["words"], ref.vocab, post)), encoding="utf-8")
    return out


def studio_items(manifest: dict[str, Any], root: Path) -> list[dict[str, Any]]:
    return [{"id": f["id"], "reciter": f["reciter"], "surah": f["surah"], "audio": root / f["audio"],
             "words": tb.words_from_json(f["words"])}
            for f in manifest["files"] if not f.get("excluded")]


def evaluate(*, run: Runner, vocab: str, model: str, suite: Path, ref_root: Path, include_eval: bool,
             baseline_v1: dict[str, Any] | None, export: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """(report, predictions) for one model over the studio suite and the lab phone slices."""
    ref = tb.RefText.load(vocab, ref_root)
    manifest = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
    studio = score_items(studio_items(manifest, suite), run, ref, export)
    phone, lab_skipped = {}, {}
    for name in ("lab-practice", "lab-exam") if include_eval else ("lab-practice",):
        items, lab_skipped[name] = lab_items(tb.LAB_SPLITS[name])
        phone[f"{name}-phone"] = score_items(items, run, ref, export)
    excluded = [{"id": f["id"], "reason": f["excluded"]} for f in manifest["files"] if f.get("excluded")]
    report = tb.build_report(model=model, vocab=vocab, studio=studio, phone=phone, excluded=excluded,
                             baseline_v1=baseline_v1)
    report["labSessionsSkipped"] = lab_skipped
    report["manifestSha256"] = hashlib.sha256((suite / "manifest.json").read_bytes()).hexdigest()
    preds = {"schema": tb.PREDICTIONS_SCHEMA, "model": model, "head": tb.PRIMARY_HEAD,
             "files": {r["id"]: r["score"][tb.PRIMARY_HEAD]["pred"] for r in studio + [x for v in phone.values() for x in v]
                       if tb.PRIMARY_HEAD in r["score"]}}
    return report, preds


# ---------------------------------------------------------------------------------------------------------------------
# QDC suite build
# ---------------------------------------------------------------------------------------------------------------------

def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def build_file(rid: int, surah: int, out: Path, ref: tb.RefText) -> dict[str, Any]:
    """Fetch one reciter x surah, store FLAC + the QDC JSON, and judge it by FILE_RULES (bar the reciter rule)."""
    fid = f"qdc-r{rid}-s{surah:03d}"
    af = json.loads(fetch(tb.QDC_API.format(rid=rid, surah=surah)))["audio_files"][0]
    (out / "qdc").mkdir(parents=True, exist_ok=True)
    (out / "qdc" / f"{fid}.json").write_text(json.dumps(af, ensure_ascii=False), encoding="utf-8")
    flac = out / "audio" / f"{fid}.flac"
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src.mp3"
        src.write_bytes(fetch(af["audio_url"]))
        to_flac(src, flac)
    wave = read_audio(flac)
    duration_ms = len(wave) / SR * 1000.0
    words, partial = tb.parse_qdc_file(af, ref.words_per_ayah())
    onset = tb.onset_offset_ms(tb.energy_vad(wave), words)
    problem = tb.file_problem(words, duration_ms, ref.ayahs(surah))
    if problem is None and tb.wholesale_shifted(onset["offset_ms"]):
        problem = "wholesale_shift"
    return {"id": fid, "recitationId": rid, "reciter": tb.QDC_RECITERS[rid], "surah": surah,
            "audio": f"audio/{fid}.flac", "sha256": hashlib.sha256(flac.read_bytes()).hexdigest(),
            "durationMs": round(duration_ms, 1), "sourceUrl": af["audio_url"], "onset": onset,
            "partialVerses": partial, "scoredWords": sum(1 for w in words[1:] if w.timed),
            "excluded": problem, "words": tb.words_to_json(words)}


def build_manifest(files: list[dict[str, Any]], ref_sha: str) -> dict[str, Any]:
    """Apply the reciter rule and summarize. Pure, so the smoke test runs it."""
    offsets: dict[int, list] = defaultdict(list)
    for f in files:
        offsets[f["recitationId"]].append(f["onset"]["offset_ms"])
    shifted = tb.shifted_reciters(offsets)
    for f in files:
        if f["recitationId"] in shifted and not f["excluded"]:
            f["excluded"] = "reciter_shift"
    kept = [f for f in files if not f["excluded"]]
    reciters = sorted({f["reciter"] for f in kept})
    warnings = [] if len(reciters) == tb.TARGET_RECITERS else [
        f"{len(reciters)} reciters survive the rules, not the {tb.TARGET_RECITERS} of Qira'ah's run"]
    return {
        "schema": tb.SCHEMA, "suite": tb.SUITE, "builtAt": datetime.now(timezone.utc).isoformat(),
        "source": {"api": tb.QDC_API, "reciters": tb.QDC_RECITERS, "surahs": list(tb.SURAHS)},
        "refV3Sha256": ref_sha, "rules": tb.FILE_RULES,
        "thresholds": {"wholesaleShiftMs": tb.WHOLESALE_SHIFT_MS, "onsetSilenceMs": tb.ONSET_SILENCE_MS,
                       "maxOnsetMatchMs": tb.MAX_ONSET_MATCH_MS, "minOnsetMatches": tb.MIN_ONSET_MATCHES,
                       "outsideAudioFrac": tb.OUTSIDE_AUDIO_FRAC, "nonMonotonicFrac": tb.NON_MONOTONIC_FRAC},
        "shiftedReciters": {tb.QDC_RECITERS[k]: v for k, v in shifted.items()},
        "summary": {"files": len(files), "kept": len(kept), "reciters": reciters,
                    "scoredWords": sum(f["scoredWords"] for f in kept)},
        "excluded": [{"id": f["id"], "reason": f["excluded"], "onsetOffsetMs": f["onset"]["offset_ms"]}
                     for f in files if f["excluded"]],
        "warnings": warnings,
        "files": files,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Modal app
# ---------------------------------------------------------------------------------------------------------------------

if modal is not None:
    app = modal.App("tilawa-v3-timing-bench")
    private_vol = modal.Volume.from_name("tilawa-private-eval")
    volumes = {
        "/private": private_vol,
        "/student": modal.Volume.from_name("tilawa-student"),
        "/teacher": modal.Volume.from_name("tilawa-v2-teacher"),
        "/lab": modal.Volume.from_name("tilawa-lab").read_only(),
    }
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "libsndfile1")
        .pip_install("torch==2.8.0", "torchaudio==2.8.0", "numpy>=1.26.0", "soundfile>=0.12.1",
                     "onnxruntime==1.22.1", "transformers==4.55.2", "rapidfuzz==3.14.1")
        .env({"PYTHONPATH": "/repo/tools"})
        .add_local_file(ROOT / "packages/core/assets/ref-v3.json", "/repo/packages/core/assets/ref-v3.json")
        .add_local_file(ROOT / "packages/core/assets/ref-v2.json", "/repo/packages/core/assets/ref-v2.json")
        .add_local_file(ROOT / "tools/v3_timing_bench.py", "/repo/tools/v3_timing_bench.py")
        .add_local_file(ROOT / "tools/v3_teacher_ensemble.py", "/repo/tools/v3_teacher_ensemble.py")
        .add_local_file(ROOT / "tools/v2_teacher_model.py", "/repo/tools/v2_teacher_model.py")
        .add_local_file(ROOT / "tools/v2_student_model.py", "/repo/tools/v2_student_model.py")
        .add_local_file(ROOT / "tools/student.py", "/repo/tools/student.py")
        .add_local_dir(ROOT / "tools/_icefall_zipformer", "/repo/tools/_icefall_zipformer")
    )
    fn = app.function
else:
    app = image = volumes = private_vol = None
    fn = lambda **_kw: lambda f: f  # noqa: E731


@fn(image=image, volumes=volumes, cpu=8, memory=16384, timeout=7200)
def build_qdc_suite(overwrite: bool = False) -> dict[str, Any]:
    """Download QDC audio + word segments, normalize to 16 kHz mono FLAC, apply FILE_RULES, write manifest.json.
    A built suite is frozen: rebuilding needs overwrite=True."""
    private_vol.reload()
    out = suite_dir()
    if (out / "manifest.json").exists() and not overwrite:
        raise RuntimeError(f"{out}/manifest.json exists and is frozen; pass --overwrite to rebuild")
    ref = tb.RefText.load("ref_v3", Path("/repo"))
    jobs = [(rid, s) for rid in tb.QDC_RECITERS for s in tb.SURAHS]
    with ThreadPoolExecutor(max_workers=8) as ex:
        files = list(ex.map(lambda j: build_file(j[0], j[1], out, ref), jobs))
    ref_sha = hashlib.sha256(Path("/repo/packages/core/assets/ref-v3.json").read_bytes()).hexdigest()
    manifest = build_manifest(files, ref_sha)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    private_vol.commit()
    return {k: manifest[k] for k in ("summary", "shiftedReciters", "excluded", "warnings")}


def _evaluate_remote(model: str, kind: str, tag: str, chunk: int, left: int, include_eval: bool, baseline: str,
                     export_posteriors: bool) -> dict[str, Any]:
    private_vol.reload()
    suite = suite_dir()
    runs = suite / "runs"
    base = tb.studio_overall(json.loads((runs / f"{baseline}.json").read_text(encoding="utf-8"))) if baseline else None
    vocab, run = load_runner(kind, model, chunk, left)
    report, preds = evaluate(run=run, vocab=vocab, model=f"{kind}:{model}", suite=suite, ref_root=Path("/repo"),
                             include_eval=include_eval, baseline_v1=base,
                             export=suite / "posteriors" / tag if export_posteriors else None)
    report.update({"tag": tag, "kind": kind, "chunk": chunk, "left": left, "baseline": baseline or None})
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (runs / f"{tag}.predictions.json").write_text(json.dumps(preds) + "\n", encoding="utf-8")
    private_vol.commit()
    return report


@fn(image=image, volumes=volumes, cpu=16, memory=32768, timeout=4 * 3600)
def evaluate_model(model: str, kind: str, tag: str, chunk: int = 16, left: int = 128, include_eval: bool = False,
                   baseline: str = "", export_posteriors: bool = False) -> dict[str, Any]:
    """Score a student checkpoint or a streaming ONNX export (CPU) on the studio suite and the lab phone slice."""
    return _evaluate_remote(model, kind, tag, chunk, left, include_eval, baseline, export_posteriors)


@fn(image=image, volumes=volumes, gpu="L4", cpu=8, memory=32768, timeout=4 * 3600)
def evaluate_student_gpu(model: str, tag: str, chunk: int = 16, left: int = 128, include_eval: bool = False,
                         baseline: str = "", export_posteriors: bool = False) -> dict[str, Any]:
    """Score a PyTorch student checkpoint on L4 GPU (~20x faster than CPU streaming)."""
    return _evaluate_remote(model, "student", tag, chunk, left, include_eval, baseline, export_posteriors)


@fn(image=image, volumes=volumes, gpu="L4", cpu=8, memory=32768, timeout=4 * 3600)
def evaluate_teacher(model: str, tag: str, include_eval: bool = False, baseline: str = "",
                     export_posteriors: bool = False) -> dict[str, Any]:
    """Score an offline Super-Teacher checkpoint (GPU)."""
    return _evaluate_remote(model, "teacher", tag, 0, 0, include_eval, baseline, export_posteriors)


@fn(image=image, volumes=volumes, gpu="L4", cpu=8, memory=49152, timeout=4 * 3600)
def evaluate_ensemble(ckpt1: str, ckpt2: str, tag: str, w1: float = 0.45, w2: float = 0.55,
                      temp1: float = 1.4123, temp2: float = 1.5451, anchor: str = "teacher2",
                      include_eval: bool = False, baseline: str = "", export_posteriors: bool = False) -> dict[str, Any]:
    """Score a calibrated two-teacher ensemble on L4 GPU (verifies anchor clock & madd word endings)."""
    private_vol.reload()
    suite = suite_dir()
    runs = suite / "runs"
    base = tb.studio_overall(json.loads((runs / f"{baseline}.json").read_text(encoding="utf-8"))) if baseline else None
    vocab, run = ensemble_runner(Path(ckpt1), Path(ckpt2), w1=w1, w2=w2, temp1=temp1, temp2=temp2, anchor=anchor)
    report, preds = evaluate(run=run, vocab=vocab, model=f"ensemble({anchor}):{ckpt1}+{ckpt2}", suite=suite,
                             ref_root=Path("/repo"), include_eval=include_eval, baseline_v1=base,
                             export=suite / "posteriors" / tag if export_posteriors else None)
    report.update({"tag": tag, "kind": "ensemble", "anchor": anchor, "weights": [w1, w2], "temps": [temp1, temp2],
                   "baseline": baseline or None})
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (runs / f"{tag}.predictions.json").write_text(json.dumps(preds) + "\n", encoding="utf-8")
    private_vol.commit()
    return report


def _modal_main(build: bool = False, overwrite: bool = False, model: str = "", kind: str = "onnx", tag: str = "",
                chunk: int = 16, left: int = 128, include_eval: bool = False, baseline: str = "",
                export_posteriors: bool = False) -> None:
    if build:
        print(json.dumps(build_qdc_suite.remote(overwrite), ensure_ascii=False, indent=2), flush=True)
    if model:
        if not tag:
            raise SystemExit("--tag names the run (runs/<tag>.json)")
        if kind == "teacher":
            rep = evaluate_teacher.remote(model, tag, include_eval, baseline, export_posteriors)
        else:
            rep = evaluate_model.remote(model, kind, tag, chunk, left, include_eval, baseline, export_posteriors)
        print(json.dumps({"gate": rep["gate"], "heads": {h: {s: v["overall"] for s, v in sl.items()}
                                                          for h, sl in rep["heads"].items()}}, indent=2), flush=True)
    if not build and not model:
        raise SystemExit("pass --build and/or --model")


if app is not None:
    main = app.local_entrypoint()(_modal_main)


# ---------------------------------------------------------------------------------------------------------------------
# Local checks (no volumes, no network)
# ---------------------------------------------------------------------------------------------------------------------

def dry_run() -> int:
    """Plan from repo files: every QDC surah tokenizes in both vocabularies, and the rules and gate in force."""
    refs = {v: tb.RefText.load(v) for v in ("ref_v3", "legacy_43")}
    tokens = {}
    for surah in tb.SURAHS:
        words = [tb.Word(surah, a, w, None, None) for a in range(1, refs["ref_v3"].ayahs(surah) + 1)
                 for w in range(1, refs["ref_v3"].words_per_ayah()[(surah, a)] + 1)]
        row = {}
        for vocab, ref in refs.items():
            ids, owner = ref.tokens(words)
            row[vocab] = {"words": len(words), "tokens": len(ids)}
            if max(owner) + 1 != len(words):
                raise SystemExit(f"surah {surah} {vocab}: token owners do not cover every word")
        tokens[str(surah)] = row
    print(json.dumps({
        "target": f"tilawa-private-eval:/{INPUTS_DIR}/{tb.SUITE}/",
        "volumesTouched": False,
        "reciters": tb.QDC_RECITERS, "targetReciters": tb.TARGET_RECITERS, "surahs": list(tb.SURAHS),
        "files": len(tb.QDC_RECITERS) * len(tb.SURAHS), "rules": tb.FILE_RULES,
        "gate": {k: list(v) for k, v in tb.GATE_V1_STUDIO.items()},
        "phoneSlices": {"default": ["lab-practice"], "--include-eval": ["lab-practice", "lab-exam"]},
        "referenceTokens": tokens,
    }, ensure_ascii=False, indent=2))
    return 0


def synthetic_file(ref: tb.RefText, words: list[tb.Word], delay_ms: float, lead_frames: int = 3,
                   phone_frames: int = 2, pause_frames: int = 0) -> tuple[list[tb.Word], Posteriors]:
    """Words with exact reference times and near-one-hot posteriors that emit them `delay_ms` late, at 40 ms and 20 ms.

    Each phone holds `phone_frames` 40 ms frames, a phone that repeats the one before it gets a blank frame first, and
    each word is followed by `pause_frames` blank frames and one separator frame (`|` for ref-v3, blank for legacy
    models, which never emit `|`). Word 0's reference start is 0 ms, as QDC times it."""
    ids, owner = ref.tokens(words)
    seq: list[int] = [0] * lead_frames
    start: dict[int, int] = {}
    end: dict[int, int] = {}
    for i, (t, j) in enumerate(zip(ids, owner)):
        if i and j != owner[i - 1] and owner[i - 1] >= 0:  # a word just ended
            seq += [0] * pause_frames + ([] if ref.boundary is not None else [0])
        if j < 0:
            seq.append(t)
            continue
        start.setdefault(j, len(seq))
        if seq[-1] == t:
            seq.append(0)
        seq += [t] * phone_frames
        end[j] = len(seq)
    seq += [0] * 4
    V = 38 if ref.vocab == "ref_v3" else 43
    timed = [w._replace(start_ms=0.0 if j == 0 else start[j] * 40.0, end_ms=end[j] * 40.0) for j, w in enumerate(words)]
    post = {}
    for head, frame_ms in tb.FRAME_MS.items():
        if ref.vocab != "ref_v3" and head != tb.PRIMARY_HEAD:
            continue
        per = int(40.0 / frame_ms)
        frames = [0] * round(delay_ms / frame_ms) + [t for t in seq for _ in range(per)]
        lp = np.full((len(frames), V), np.log(0.02 / (V - 1)), dtype=np.float32)
        lp[np.arange(len(frames)), frames] = np.log(0.98)
        post[head] = lp
    return timed, post


def local_smoke() -> int:
    """Synthetic +80 ms and +240 ms models through alignment, every metric, word-0 exclusion, the shift rules and the
    gate; plus a v1-style legacy_43 model. Prints the checks; exit 1 if any fails."""
    checks: dict[str, bool] = {}
    ref3, ref2 = tb.RefText.load("ref_v3"), tb.RefText.load("legacy_43")
    canon = [tb.Word(112, a, w, None, None) for a in range(1, 5) for w in range(1, ref3.words_per_ayah()[(112, a)] + 1)]
    reports = {}
    for name, ref, delay in (("v3-80ms", ref3, 80.0), ("v3-240ms", ref3, 240.0), ("v1-80ms", ref2, 80.0)):
        results = []
        for reciter in ("synthetic-a", "synthetic-b"):
            words, post = synthetic_file(ref, canon, delay)
            results.append({"id": f"{reciter}-112", "reciter": reciter, "surah": 112,
                            "score": tb.score_file(words, post, ref)})
        reports[name] = tb.build_report(model=name, vocab=ref.vocab, studio=results, phone={}, excluded=[])
    for name, delay in (("v3-80ms", 80.0), ("v3-240ms", 240.0), ("v1-80ms", 80.0)):
        heads = reports[name]["heads"]
        for head, by_slice in heads.items():
            m = by_slice["studio"]["overall"]
            checks[f"{name} {head}: words exclude word 0"] = m["n_words"] == 2 * (len(canon) - 1)
            checks[f"{name} {head}: raw start = delay"] = m["median_start_err_ms"] == delay
            checks[f"{name} {head}: offset = +delay"] = m["median_offset_ms"] == delay
            checks[f"{name} {head}: de-biased = 0"] = m["median_start_err_debiased_ms"] == 0.0
            checks[f"{name} {head}: end = delay"] = m["median_end_err_ms"] == delay
            checks[f"{name} {head}: within 100"] = m["pct_within_100ms"] == (1.0 if delay <= 100 else 0.0)
            checks[f"{name} {head}: within 250"] = m["pct_within_250ms"] == 1.0
            checks[f"{name} {head}: PER 0"] = m.get("per_phone", 0.0) == 0.0
        checks[f"{name}: both heads reported"] = len(heads) == (2 if name.startswith("v3") else 1)
    checks["gate: +80 ms passes"] = reports["v3-80ms"]["gate"]["pass"]
    checks["gate: +240 ms fails"] = not reports["v3-240ms"]["gate"]["pass"]
    v1 = tb.studio_overall(reports["v1-80ms"])
    checks["gate: +80 ms matches a measured v1"] = tb.check_timing_gate(tb.studio_overall(reports["v3-80ms"]), v1)["pass"]
    checks["gate: +240 ms fails a measured v1"] = not tb.check_timing_gate(tb.studio_overall(reports["v3-240ms"]), v1)["pass"]

    # Shift rules on a synthetic VAD: verses separated by 600 ms pauses, the audio late by 0 or 800 ms.
    verses = []
    t = 1000.0
    for a in range(1, 8):
        verses += [tb.Word(1, a, w, t + 400.0 * (w - 1), t + 400.0 * w) for w in range(1, 5)]
        t += 4 * 400.0 + 600.0
    files = []
    for rid, lag in ((7, 0.0), (2, 800.0)):
        vad = np.zeros(int((t + 2000) // tb.VAD_HOP_MS), dtype=bool)
        for w in verses:
            vad[int((w.start_ms + lag) // tb.VAD_HOP_MS): int((w.end_ms + lag) // tb.VAD_HOP_MS)] = True
        onset = tb.onset_offset_ms(vad, verses)
        checks[f"onset offset recovers {lag:.0f} ms"] = onset["offset_ms"] == lag
        for surah in (1, 112):
            files.append({"id": f"qdc-r{rid}-s{surah:03d}", "recitationId": rid, "reciter": tb.QDC_RECITERS[rid],
                          "surah": surah, "onset": onset, "scoredWords": len(verses) - 1,
                          "excluded": "wholesale_shift" if tb.wholesale_shifted(onset["offset_ms"]) else None})
    man = build_manifest(files, "0" * 64)
    checks["shifted file excluded"] = {e["id"] for e in man["excluded"]} == {"qdc-r2-s001", "qdc-r2-s112"}
    checks["shifted reciter recorded"] = list(man["shiftedReciters"]) == [tb.QDC_RECITERS[2]]
    checks["kept reciter count warned"] = bool(man["warnings"])

    print(json.dumps({"checks": checks, "table": tb.format_comparison(
        {"v1": reports["v1-80ms"], "v3-80ms": reports["v3-80ms"], "v3-240ms": reports["v3-240ms"]})},
        ensure_ascii=False, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="timing-bench-v3 builder and runner; use `modal run` for real work")
    ap.add_argument("--dry-run", action="store_true", help="plan + reference tokens from repo files only")
    ap.add_argument("--local-smoke", action="store_true", help="synthetic posteriors through every metric and the gate")
    args = ap.parse_args()
    if args.dry_run:
        sys.exit(dry_run())
    if args.local_smoke:
        sys.exit(local_smoke())
    raise SystemExit("pass --dry-run or --local-smoke, or run with `modal run modal/v3_timing_bench.py`")
