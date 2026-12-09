"""Score a streaming Tilawa student checkpoint on `pronun-bench-v3-dev` (L4 GPU, ~1-2 min).

Never touches `pronun-bench-v3-eval` (strictly dev-only for Phase 2/3 ablation & checkpoint selection).

    modal deploy modal/v3_pronun_eval.py
    modal run modal/v3_pronun_eval.py --model /student/v3-runs/v3-p2-A-tight/ckpt_avg3.pt --tag v3-p2-A-tight --chunk 16 --left 256
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

try:
    import modal
    if not hasattr(modal, "App"):
        modal = None
except ImportError:
    modal = None

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "tools"), "/repo/tools"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SR = 16_000
FBANK = dict(num_mel_bins=80, sample_frequency=SR, dither=0.0, energy_floor=1e-10, high_freq=-400)
PRONUN_DEV_MANIFEST = "/private/phase5-inputs/pronun-bench-v3-dev/manifest.json"
PRONUN_AUX_HEADS = ("gem", "tafkheem", "ghunna", "qalqalah")


def read_audio(path: Path):
    import numpy as np

    pcm = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(pcm, dtype=np.float32).copy()


def ctc_greedy_ids(log_probs) -> list[int]:
    ids = log_probs.argmax(dim=-1).tolist()
    out: list[int] = []
    prev = 0
    for i in ids:
        if i != prev and i != 0:
            out.append(int(i))
        prev = i
    return out


def site_head_error_prob(category: str, subtype: str, logits_20ms, edit_span_ms: list[float]) -> float | None:
    """Mean per-site P(mistake) from a 20 ms auxiliary head over `[start_ms, end_ms]`."""
    import torch

    if logits_20ms is None or len(logits_20ms) == 0 or not edit_span_ms or len(edit_span_ms) != 2:
        return None
    t20 = int(logits_20ms.shape[0])
    s = max(0, min(t20 - 1, int(math.floor(float(edit_span_ms[0]) / 20.0))))
    e = max(s + 1, min(t20, int(math.ceil(float(edit_span_ms[1]) / 20.0))))
    probs = torch.softmax(logits_20ms[s:e].float(), dim=-1).mean(dim=0)
    if category == "shadda":
        return float(probs[1].item()) if subtype == "added" else float(probs[0].item())
    if category == "tafkheem":
        return float(1.0 - probs[0].item()) if subtype == "heavied" else float(1.0 - probs[2].item())
    if category == "ghunna":
        return float(1.0 - probs[2].item())
    if category == "qalqalah":
        return float(probs[0].item())
    return None


if modal is not None:
    app = modal.App("tilawa-v3-pronun-eval")
    private_vol = modal.Volume.from_name("tilawa-private-eval")
    student_vol = modal.Volume.from_name("tilawa-student")
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "libsndfile1")
        .pip_install(
            "torch==2.8.0",
            "torchaudio==2.8.0",
            "numpy>=1.26.0",
            "soundfile>=0.12.1",
            "onnxruntime==1.22.1",
            "transformers==4.55.2",
            "rapidfuzz==3.14.1",
        )
        .env({"PYTHONPATH": "/repo/tools"})
        .add_local_file(ROOT / "packages/core/assets/ref-v3.json", "/repo/packages/core/assets/ref-v3.json")
        .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
        .add_local_file(ROOT / "tools/v3_pronun_bench.py", "/repo/tools/v3_pronun_bench.py")
        .add_local_file(ROOT / "tools/v2_teacher_model.py", "/repo/tools/v2_teacher_model.py")
        .add_local_file(ROOT / "tools/v2_student_model.py", "/repo/tools/v2_student_model.py")
        .add_local_file(ROOT / "tools/student.py", "/repo/tools/student.py")
        .add_local_dir(ROOT / "tools/_icefall_zipformer", "/repo/tools/_icefall_zipformer")
    )

    @app.function(
        image=image,
        volumes={"/private": private_vol, "/student": student_vol},
        gpu="L4",
        cpu=8,
        memory=32768,
        timeout=3600,
    )
    def evaluate_student_pronun(model: str, tag: str, chunk: int = 16, left: int = 256) -> dict[str, Any]:
        import numpy as np
        import torch
        import torchaudio
        from v2_student_model import load_student_checkpoint
        from v2_teacher_model import decode_ref_v3_compact
        from v3_pronun_bench import HEADS, PREDICTIONS_SCHEMA, load_manifest, score

        private_vol.reload()
        student_vol.reload()
        manifest_path = Path(PRONUN_DEV_MANIFEST)
        raw_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        cases = load_manifest(manifest_path)
        if {c.split for c in cases} != {"dev"}:
            raise ValueError(f"{manifest_path} holds non-dev cases")
        case_spans_ms = {
            row["id"]: row["renderMeta"]["editSpanMs"]
            for row in raw_doc.get("cases", [])
            if isinstance(row.get("renderMeta"), dict) and row["renderMeta"].get("editSpanMs")
        }

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        student, _ = load_student_checkpoint(Path(model), map_location="cpu")
        student = student.to(dev).eval()

        root = manifest_path.parent
        items: dict[str, dict[str, Any]] = {}
        with torch.no_grad():
            for c in cases:
                wave = read_audio(root / c.audio)
                feats = torchaudio.compliance.kaldi.fbank(
                    torch.from_numpy(np.ascontiguousarray(wave)).unsqueeze(0),
                    **FBANK,
                )
                out = student.stream_utterance_pytorch(
                    feats.to(dev), chunk=chunk, left=left, export_articulatory=True
                )
                phones = decode_ref_v3_compact(ctc_greedy_ids(out["log_probs"]))
                inter1_lp = out.get("inter1_log_probs", out["log_probs"])
                inter1 = decode_ref_v3_compact(ctc_greedy_ids(inter1_lp))
                head_scores: dict[str, float] = {}
                head_name = HEADS.get(c.category)
                span_ms = case_spans_ms.get(c.id)
                if head_name in PRONUN_AUX_HEADS and head_name in out and span_ms:
                    p_err = site_head_error_prob(str(c.category), c.subtype, out[head_name], span_ms)
                    if p_err is not None:
                        head_scores[head_name] = round(p_err, 6)
                items[c.id] = {"phones": phones, "inter1": inter1, "heads": head_scores}

        report = score(cases, {"schema": PREDICTIONS_SCHEMA, "mode": "raw", "items": items})
        report.update({"tag": tag, "model": model, "chunk": chunk, "left": left})
        out_dir = Path("/student/v3-runs/_pronun_eval")
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{tag}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        student_vol.commit()
        return report

    @app.local_entrypoint()
    def main(model: str, tag: str, chunk: int = 16, left: int = 256):
        rep = evaluate_student_pronun.remote(model=model, tag=tag, chunk=chunk, left=left)
        print(json.dumps({"tag": tag, "overall": rep["overall"], "categories": rep["categories"], "gates": rep["gates"]}, indent=2))
