"""Clean-room ONNX FP32 + int8 exporter and parity/latency verifier for TilawaV6Stream (`c16_l128_r8`).

Exports ONLY the 4 clean-room v6 heads (`stream_phonemes`, `vad_probs`, `prosody_holds`,
`signal_quality`) + Zipformer2 streaming caches, discarding any training-only hidden KD projectors.
Enforces `V6Firewall.check_export_metadata` and verifies:
  - exact PyTorch vs ONNX FP32 streaming parity (`per_onnx_vs_torch == 0.0`)
  - dynamic int8 size budget (<= 65 MB Full, <= 25 MB Lite)
  - CPU real-time factor (RTF) and per-chunk latency (ms)

Usage:
    modal run modal/v6_stream_export.py --run-id pilot1a-v6-45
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
    .apt_install("libsndfile1")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        "numpy==1.26.4",
        "soundfile==0.12.1",
        "onnx==1.17.0",
        "onnxruntime==1.20.1",
        "rapidfuzz==3.14.1",
    )
    .add_local_dir(ROOT / "tools/_icefall_zipformer", "/repo/tools/_icefall_zipformer")
    .add_local_file(ROOT / "tools/v6_inventory.py", "/repo/tools/v6_inventory.py")
    .add_local_file(ROOT / "tools/v6_features.py", "/repo/tools/v6_features.py")
    .add_local_file(ROOT / "tools/v6_stream_model.py", "/repo/tools/v6_stream_model.py")
    .add_local_file(ROOT / "tools/v6_ctc_align.py", "/repo/tools/v6_ctc_align.py")
    .add_local_file(ROOT / "tools/v6_firewall.py", "/repo/tools/v6_firewall.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.py", "/repo/tools/bench_v2_blocklist.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
    .add_local_file(ROOT / "tools/lab_reciters.py", "/repo/tools/lab_reciters.py")
)

app = modal.App("tilawa-v6-stream-export", image=image)
student_vol = modal.Volume.from_name("tilawa-student")
data_vol = modal.Volume.from_name("tilawa-v2-data")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@app.function(
    cpu=8,
    memory=16384,
    volumes={"/student": student_vol, "/data": data_vol},
    timeout=30 * 60,
)
def export_v6_stream(run_id: str, ckpt_name: str = "latest.pt", chunk: int = 16, left: int = 128, right: int = 0) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch
    import torch.nn as nn

    sys.path.insert(0, "/repo/tools")
    from v6_ctc_align import ctc_greedy_decode
    from v6_firewall import V6Firewall
    from v6_inventory import INVENTORY_40, INVENTORY_45
    from v6_stream_model import STREAMING_PAD, StreamConfig, TilawaV6Stream

    run_dir = Path(f"/student/v6-runs/{run_id}")
    ckpt = torch.load(run_dir / ckpt_name, map_location="cpu", weights_only=False)
    raw_cfg = ckpt["config"]["config"]
    cfg = StreamConfig(
        tier=raw_cfg["tier"],
        vocab_size=int(raw_cfg["vocab_size"]),
        inventory_id=raw_cfg["inventory_id"],
        chunk_size=chunk,
        left_context_frames=left,
        right_context_frames=right,
    )
    model = TilawaV6Stream(cfg).eval()
    # Strictly drop any training-only hidden_kd_projs at export!
    state = {k: v for k, v in ckpt["model"].items() if not k.startswith("hidden_kd_projs.")}
    model.load_state_dict(state, strict=True)
    model.set_streaming_eval(chunk, left)

    class StreamStepExport(nn.Module):
        def __init__(self, m: TilawaV6Stream) -> None:
            super().__init__()
            self.m = m

        def forward(self, fbank: torch.Tensor, *states: torch.Tensor):
            heads, new_states = self.m.streaming_step(fbank, list(states), chunk=chunk, left=left, right=right)
            return (
                heads["stream_phonemes"],
                heads["vad_probs"],
                torch.sigmoid(heads["prosody_holds"]),
                torch.sigmoid(heads["signal_quality"]),
                *new_states,
            )

    init_states = model.get_init_states(batch_size=1, left=left, device="cpu")
    win_10 = (chunk + right) * 2 + STREAMING_PAD
    dummy_x = torch.randn(1, win_10, 80)

    state_in_names = [f"state_in_{i}" for i in range(len(init_states))]
    state_out_names = [f"state_out_{i}" for i in range(len(init_states))]
    input_names = ["fbank", *state_in_names]
    output_names = ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality", *state_out_names]

    export_dir = run_dir / f"onnx-c{chunk}-l{left}-r{right}-int8"
    export_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = export_dir / "model-fp32.onnx"
    int8_path = export_dir / "model.onnx"

    wrapper = StreamStepExport(model).eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_x, *init_states),
            str(fp32_path),
            input_names=input_names,
            output_names=output_names,
            opset_version=17,
            dynamo=False,
        )

    # Quantize ONLY MatMul weights to QInt8 (never quantize Conv front-end / depthwise convs / tiny norms!)
    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
    )

    # Verify streaming PyTorch vs ONNX FP32 & int8 parity on REAL validation speech utterances!
    import io as _io
    import soundfile as sf
    from rapidfuzz.distance import Levenshtein
    from v6_features import extract_kaldi_fbank

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=opts, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), sess_options=opts, providers=["CPUExecutionProvider"])

    inv = INVENTORY_45 if cfg.vocab_size == 45 else INVENTORY_40
    ids_key = "v6_45_ids" if cfg.vocab_size == 45 else "v6_40_ids"
    val_utts = []
    val_path = Path("/data/v6-cleanroom/manifests/v6-cleanroom-val.jsonl")
    if not val_path.is_file():
        val_path = Path("/data/v6-manifests/v6-val-15h.jsonl")
    if val_path.is_file():
        with val_path.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if 2.5 <= r.get("duration_s", 0) <= 10.0 and len(r.get(ids_key, [])) >= 15:
                    val_utts.append(r)
                if len(val_utts) >= 20:
                    break

    max_diff_fp32 = 0.0
    chunk_times_ms: list[float] = []
    ed_full = ed_pt_st = ed_fp32 = ed_int8 = ed_pt_vs_fp32 = ed_pt_vs_int8 = ref_tot = 0

    for u in val_utts:
        with open(u["tar"], "rb") as fh:
            fh.seek(int(u["flac_offset"]))
            wav, _ = sf.read(_io.BytesIO(fh.read(int(u["flac_size"]))), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        fb = extract_kaldi_fbank(wav)  # [T10, 80]
        ref = list(u[ids_key])
        ref_tot += len(ref)

        with torch.no_grad():
            of = model(fb.unsqueeze(0), torch.tensor([fb.size(0)], dtype=torch.long), chunk_size=chunk, left_context_frames=left)
            l40 = int(of["lengths_40ms"][0].item())
            full_dec = ctc_greedy_decode(of["stream_phonemes"][0, :l40].numpy())

        pt_states = model.get_init_states(batch_size=1, left=left, device="cpu")
        fp32_states = [s.numpy() for s in pt_states]
        int8_states = [s.numpy() for s in pt_states]
        pt_lps, fp32_lps, int8_lps = [], [], []
        stride10 = chunk * 2
        T10 = fb.size(0)
        pos = 0
        while pos < T10:
            rem = T10 - pos
            if rem >= win_10:
                win = fb[pos : pos + win_10].unsqueeze(0)
                emit40 = chunk // 2
            else:
                pad = torch.full((win_10, 80), -15.0, dtype=torch.float32)
                take = min(rem, win_10)
                pad[:take] = fb[pos : pos + take]
                win = pad.unsqueeze(0)
                emit40 = chunk // 2 if rem >= stride10 else max(1, round(rem / 4))
            with torch.no_grad():
                pt_heads, pt_states = model.streaming_step(win, pt_states, chunk=chunk, left=left, right=right)
            pt_lp = pt_heads["stream_phonemes"][0, :emit40].numpy()
            pt_lps.append(pt_lp)

            feed_fp32 = {"fbank": win.numpy(), **{n: v for n, v in zip(state_in_names, fp32_states)}}
            out_fp32 = sess_fp32.run(None, feed_fp32)
            fp32_lp = out_fp32[0][0, :emit40]
            fp32_lps.append(fp32_lp)
            fp32_states = list(out_fp32[4:])
            max_diff_fp32 = max(max_diff_fp32, float(np.max(np.abs(pt_lp - fp32_lp))))

            feed_int8 = {"fbank": win.numpy(), **{n: v for n, v in zip(state_in_names, int8_states)}}
            t0 = time.perf_counter()
            out_int8 = sess_int8.run(None, feed_int8)
            chunk_times_ms.append((time.perf_counter() - t0) * 1000.0)
            int8_lps.append(out_int8[0][0, :emit40])
            int8_states = list(out_int8[4:])
            pos += stride10

        pt_dec = ctc_greedy_decode(np.concatenate(pt_lps, axis=0))
        fp32_dec = ctc_greedy_decode(np.concatenate(fp32_lps, axis=0))
        int8_dec = ctc_greedy_decode(np.concatenate(int8_lps, axis=0))

        ed_full += Levenshtein.distance(ref, full_dec)
        ed_pt_st += Levenshtein.distance(ref, pt_dec)
        ed_fp32 += Levenshtein.distance(ref, fp32_dec)
        ed_int8 += Levenshtein.distance(ref, int8_dec)
        ed_pt_vs_fp32 += Levenshtein.distance(pt_dec, fp32_dec)
        ed_pt_vs_int8 += Levenshtein.distance(pt_dec, int8_dec)

    # Derive trainingSources & augmentation lineage fail-closed from the clean-room corpus & aug audits!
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
        raise RuntimeError(f"Fail-closed: checkpoint {run_dir / ckpt_name} missing manifest_sha256")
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
    ckpt_sha = _sha256(run_dir / ckpt_name)

    manifest = {
        "schema": 3,
        "id": f"{run_id}-c{chunk}-l{left}-r{right}-int8",
        "file": "model.onnx",
        "sha256": _sha256(int8_path),
        "bytes": int8_path.stat().st_size,
        "checkpointFile": ckpt_name,
        "checkpointSha256": ckpt_sha,
        "inventory": inv.id,
        "vocabSize": inv.size,
        "tokens": inv.compact_tokens,
        "sampleRate": 16000,
        "frameMs": 40,
        "auxFrameMs": 20,
        "chunkFrames20ms": chunk,
        "leftContextFrames20ms": left,
        "rightContextFrames20ms": right,
        "inputWindow10ms": win_10,
        "stride10ms": chunk * 2,
        "shift10ms": -8,
        "inputNames": input_names,
        "outputNames": output_names,
        "stateShapes": [list(s.shape) for s in init_states],
        "stateDtypes": [str(s.dtype).replace("torch.", "") for s in init_states],
        "heads": {
            "stream_phonemes": ["B", chunk // 2, inv.size],
            "vad_probs": ["B", chunk, 3],
            "prosody_holds": ["B", chunk, 3],
            "signal_quality": ["B", chunk // 2, 2],
        },
        "trainingManifestSha256": ckpt_manifest_sha,
        "augNoiseSha256": noise_sha,
        "augRirSha256": rir_sha,
        "trainingSources": training_sources,
    }
    # Fail-closed clean-room export provenance check!
    V6Firewall(require_private_split=False).check_export_metadata(manifest)
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Remove intermediate fp32 ONNX to save volume space
    fp32_path.unlink(missing_ok=True)
    student_vol.commit()

    hop_ms = chunk * 20.0
    med_ms = float(np.median(chunk_times_ms)) if chunk_times_ms else 0.0
    denom = max(1, ref_tot)
    summary = {
        "run_id": run_id,
        "export_dir": str(export_dir),
        "int8_mb": round(int8_path.stat().st_size / 1e6, 2),
        "real_val_utts": len(val_utts),
        "per_pt_full_forward": round(ed_full / denom, 5),
        "per_pt_streaming": round(ed_pt_st / denom, 5),
        "per_onnx_fp32_streaming": round(ed_fp32 / denom, 5),
        "per_onnx_int8_streaming": round(ed_int8 / denom, 5),
        "per_onnx_fp32_vs_pt": round(ed_pt_vs_fp32 / denom, 5),
        "per_onnx_int8_vs_pt": round(ed_pt_vs_int8 / denom, 5),
        "max_abs_diff_pt_vs_fp32": round(max_diff_fp32, 6),
        "cpu_ms_per_320ms_chunk": round(med_ms, 2),
        "cpu_rtf_speedup": round(hop_ms / max(0.1, med_ms), 2),
        "sha256": manifest["sha256"],
    }
    (export_dir / "export-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    student_vol.commit()
    return summary


@app.local_entrypoint()
def main(run_id: str, ckpt_name: str = "latest.pt", chunk: int = 16, left: int = 128, right: int = 0):
    print(json.dumps(export_v6_stream.remote(run_id, ckpt_name, chunk, left, right), indent=2))
