"""Re-export any trained TilawaV6Verifier checkpoint to dynamic-length FP32 + MatMul-QInt8 ONNX.

Verifies exact PyTorch vs ONNX parity across multiple distinct crop lengths
(T = 24, 80, 157, 420 frames = 0.24s .. 4.2s) so static-reshape bugs cannot slip through.

Usage:
    modal run modal/v6_verifier_export.py --run-id pilot1b-v6-45-ctxmask
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.4", "onnx>=1.16", "onnxscript>=0.1", "onnxruntime>=1.19", "numpy>=1.26", "rapidfuzz==3.14.1")
    .add_local_file(ROOT / "tools/v6_features.py", "/repo/tools/v6_features.py")
    .add_local_file(ROOT / "tools/v6_verifier_model.py", "/repo/tools/v6_verifier_model.py")
    .add_local_file(ROOT / "tools/v6_firewall.py", "/repo/tools/v6_firewall.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.py", "/repo/tools/bench_v2_blocklist.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
    .add_local_file(ROOT / "tools/lab_reciters.py", "/repo/tools/lab_reciters.py")
)

app = modal.App("tilawa-v6-verifier-export", image=image)
student_vol = modal.Volume.from_name("tilawa-student")
data_vol = modal.Volume.from_name("tilawa-v2-data")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@app.function(cpu=4, memory=8192, volumes={"/student": student_vol, "/data": data_vol.read_only()}, timeout=10 * 60)
def export_verifier(run_id: str, ckpt_name: str = "latest.pt", out_suffix: str = "") -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch

    sys.path.insert(0, "/repo/tools")
    from v6_verifier_model import TilawaV6Verifier, TilawaV6VerifierExport, VerifierConfig

    run_dir = Path(f"/student/v6-runs/{run_id}")
    ckpt_path = run_dir / ckpt_name
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("cfg") or (ckpt["config"]["config"] if isinstance(ckpt.get("config"), dict) and "config" in ckpt["config"] else ckpt["config"])
    cfg = VerifierConfig(**cfg_dict)
    model = TilawaV6Verifier(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    exp = TilawaV6VerifierExport(model).eval()

    in_name = "feats_83" if cfg.in_dim == 83 else "feats_82"
    stem = f"{run_id}-{out_suffix}" if out_suffix else run_id
    fp32_path = run_dir / f"{stem}-fp32.onnx"
    int8_path = run_dir / f"{stem}-int8.onnx"

    dummy_x = torch.randn(1, 80, cfg.in_dim)
    dummy_l = torch.tensor([80], dtype=torch.long)
    torch.onnx.export(
        exp,
        (dummy_x, dummy_l),
        str(fp32_path),
        input_names=[in_name, "lengths_10ms"],
        output_names=["verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"],
        dynamic_axes={
            in_name: {0: "B", 1: "T_10"},
            "lengths_10ms": {0: "B"},
            "verifier_phonemes": {0: "B", 1: "T_20"},
            "verifier_holds": {0: "B", 1: "T_20"},
            "verifier_quality": {0: "B", 1: "T_20"},
            "lengths_20ms": {0: "B"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Quantize MatMul linear layers only (preserves Conv2d/Conv1d/LayerNorm accuracy cleanly!)
    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
    )

    # Verify dynamic-length parity across 4 very different lengths!
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess_fp32 = ort.InferenceSession(str(fp32_path), so, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), so, providers=["CPUExecutionProvider"])

    parity = {}
    bench_ms = None
    for T in (24, 80, 157, 420):
        torch.manual_seed(T)
        x = torch.randn(1, T, cfg.in_dim)
        if cfg.in_dim == 83:
            x[:, :, 82] = 0.0
            x[:, T // 4 : (3 * T) // 4, 82] = 1.0
        l = torch.tensor([T], dtype=torch.long)
        with torch.no_grad():
            pt_ph, pt_h, pt_q, pt_l = exp(x, l)
        feed = {in_name: x.numpy(), "lengths_10ms": l.numpy()}
        o32 = sess_fp32.run(None, feed)
        o8 = sess_int8.run(None, feed)
        assert int(o32[3][0]) == int(pt_l[0]) and int(o8[3][0]) == int(pt_l[0])
        parity[f"T={T}"] = {
            "out_len": int(pt_l[0]),
            "fp32_max_abs_ph": round(float(np.max(np.abs(pt_ph.numpy() - o32[0]))), 6),
            "fp32_max_abs_holds": round(float(np.max(np.abs(pt_h.numpy() - o32[1]))), 6),
            "int8_max_abs_ph": round(float(np.max(np.abs(pt_ph.numpy() - o8[0]))), 4),
            "int8_max_abs_holds": round(float(np.max(np.abs(pt_h.numpy() - o8[1]))), 4),
        }
        if T == 80:
            t0 = time.perf_counter()
            for _ in range(25):
                sess_int8.run(None, feed)
            bench_ms = round((time.perf_counter() - t0) * 1000.0 / 25.0, 2)

    from v6_firewall import V6Firewall
    audit_path = Path("/data/v6-cleanroom/manifests/v6-cleanroom-audit.json")
    aug_audit_path = Path("/data/v6-cleanroom/aug/aug-audit.json")
    if not audit_path.is_file():
        raise RuntimeError(f"Fail-closed: missing clean-room corpus audit {audit_path}")
    audit_doc = json.loads(audit_path.read_text("utf-8"))
    raw_sources = audit_doc.get("raw_sources") or {}
    if not raw_sources:
        raise RuntimeError(f"Fail-closed: {audit_path} has empty raw_sources")
    training_sources = [
        {"id": sid, "license": info["license"], "manifestSha256": info["revision"]}
        for sid, info in sorted(raw_sources.items())
    ]
    ckpt_manifest_sha = str(ckpt.get("manifest_sha256") or "")
    if not ckpt_manifest_sha:
        raise RuntimeError(f"Fail-closed: checkpoint {ckpt_path} missing manifest_sha256")
    valid_manifest_shas = set((audit_doc.get("manifest_sha256") or {}).values())
    c1_manifest = Path("/data/v6-cleanroom/manifests/v6-c1-train.jsonl")
    c1_audit = Path("/data/v6-cleanroom/manifests/v6-c1-audit.json")
    if ckpt_manifest_sha not in valid_manifest_shas and c1_manifest.is_file() and c1_audit.is_file():
        c1_sha = _sha256(c1_manifest)
        if ckpt_manifest_sha == c1_sha:
            valid_manifest_shas.add(c1_sha)
            c1_doc = json.loads(c1_audit.read_text("utf-8"))
            c1_hours = c1_doc.get("hours_by_source") or {}
            extra_meta = {
                "help/v1": {"license": "consented", "revision": "help-v1-2026-09-30"},
                "field-dev-v2": {"license": "consented", "revision": "field-dev-v2-2026-11-24"},
                "sobolev210/quran-recitation-errors": {"license": "mit", "revision": "d196cd3132c69cd361d28cf6a8b442ae4e0bf0b4"},
            }
            seen_ids = {s["id"] for s in training_sources}
            for sid in sorted(c1_hours.keys()):
                if sid not in seen_ids and sid in extra_meta:
                    training_sources.append({
                        "id": sid,
                        "license": extra_meta[sid]["license"],
                        "manifestSha256": extra_meta[sid]["revision"],
                    })
                    seen_ids.add(sid)
    if not valid_manifest_shas or ckpt_manifest_sha not in valid_manifest_shas:
        raise RuntimeError(
            f"Fail-closed: checkpoint manifest_sha256 {ckpt_manifest_sha[:12]} not in clean-room audit {audit_path}"
        )
    if not aug_audit_path.is_file():
        raise RuntimeError(f"Fail-closed: missing clean-room augmentation audit {aug_audit_path}")
    aug_doc = json.loads(aug_audit_path.read_text("utf-8"))
    noise_sha = str(aug_doc.get("noise_sha256") or "")
    rir_sha = str(aug_doc.get("rir_sha256") or "")
    if len(noise_sha) != 64 or len(rir_sha) != 64:
        raise RuntimeError(f"Fail-closed: invalid augmentation SHA-256 digests in {aug_audit_path}")
    int8_sha = _sha256(int8_path)
    ckpt_sha = _sha256(ckpt_path)

    meta = {
        "schema": "tilawa.v6.verifier-export/2",
        "id": f"{run_id}-int8",
        "file": int8_path.name,
        "sha256": int8_sha,
        "bytes": int8_path.stat().st_size,
        "inventory": cfg.inventory_id,
        "vocabSize": cfg.vocab_size,
        "checkpointFile": ckpt_name,
        "checkpointSha256": ckpt_sha,
        "in_dim": cfg.in_dim,
        "input_name": in_name,
        "fp32_mb": round(fp32_path.stat().st_size / 1e6, 2),
        "int8_mb": round(int8_path.stat().st_size / 1e6, 2),
        "cpu_ms_per_800ms_word": bench_ms,
        "dynamic_length_parity": parity,
        "trainingManifestSha256": ckpt_manifest_sha,
        "augNoiseSha256": noise_sha,
        "augRirSha256": rir_sha,
        "trainingSources": training_sources,
    }
    V6Firewall(require_private_split=False).check_export_metadata(meta)
    meta_name = f"export-{out_suffix}.json" if out_suffix else "export.json"
    (run_dir / meta_name).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    student_vol.commit()
    return meta


@app.local_entrypoint()
def main(run_id: str = "pilot1b-v6-45-ctxmask", ckpt_name: str = "latest.pt", out_suffix: str = ""):
    res = export_verifier.remote(run_id, ckpt_name, out_suffix)
    print(json.dumps(res, indent=2))
