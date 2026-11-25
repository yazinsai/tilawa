"""Phase 1.2: Parallel Multi-GPU Super-Teacher Extraction Pipeline on Modal.

Runs the trained 600M `facebook/w2v-bert-2.0` Multi-Head Super-Teacher across all shards on
Modal volume `tilawa-v2-data` (`/data/shards/<bucket>/<source>/*.parquet`) and exports compact,
streaming-friendly distillation targets to `tilawa-v2-data:/teacher-targets/<tag>/`:

  1. Full-distribution fp16 `log_probs` (`[T_40, 38]` — ZERO top-5 truncation! 76 B/frame)
  2. Compact fp16 intermediate hidden states (`[T_40, D_proj]` @ 40 ms, default layer 12 PCA-256 =
     512 B/frame -> 230.4 GB for 5,000h; configurable layers e.g. `12` or `12,24` & dim `128/256/512/0`)
  3. 20 ms auxiliary soft targets (`timing` aligned IDs + top-4 soft probs or full fp16, `gem_p1`,
     `boundary_p`, `conf_p`, and optional `tafkheem`/`ghunna`/`qalqalah` uint8 soft probs)
  4. Frame-accurate CTC/Viterbi `word_cuts_ms` for Phase 1.3 E3++ random-order & minimal-pair synthesis

Usage:
    # Local dry-run: print exact 5,000h storage footprint table & extraction plan
    python3 modal/v2_teacher_extract.py --dry-run

    # Local CPU smoke test (tiny backbone -> PCA fit -> Parquet write -> unpack verification)
    uv run --python 3.12 --with torch --with transformers --with numpy --with pyarrow \\
        python modal/v2_teacher_extract.py --local-smoke

    # Modal smoke extraction on 1 shard (or synthetic test)
    modal run modal/v2_teacher_extract.py --ckpt /teacher/runs/super-teacher-v2-r1/ckpt_avg3.pt --tag v2-r1 --limit 2

    # Full parallel extraction across all shards (deploy + spawn for long runs!)
    modal deploy modal/v2_teacher_extract.py
    python3 -c "import modal; modal.Function.from_name('tilawa-v2-teacher-extract', 'extract_all').spawn(ckpt='/teacher/runs/super-teacher-v2-r1/ckpt_avg3.pt', tag='v2-r1')"
"""


import argparse
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_THIS_FILE = Path(__file__).resolve()
for _candidate in (str(_THIS_FILE.parent.parent / "tools"), "/root/tools"):
    if _candidate not in sys.path and os.path.isdir(_candidate):
        sys.path.insert(0, _candidate)

try:
    import modal
    if not hasattr(modal, "App"):  # The repo's own `modal/` dir can shadow the package.
        modal = None  # type: ignore[assignment]
except ImportError:
    modal = None  # type: ignore[assignment]

SR = 16_000
from v2_training_data import read_wave, shard_rows, manifest_entries
MAX_BATCH_SECONDS = 120.0
DEFAULT_HIDDEN_LAYERS = "12"
DEFAULT_HIDDEN_DIM = 256
DEFAULT_PCA_FRAMES = 100_000
DEFAULT_TIMING_TOPK = 4

if modal is not None:
    _ROOT = _THIS_FILE.parent.parent
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "libsndfile1")
        .pip_install(
            "torch==2.8.0",
            "torchaudio==2.8.0",
            "transformers==4.55.2",
            "huggingface_hub>=0.30.0",
            "pyarrow>=18.0.0",
            "soundfile>=0.12.1",
            "soxr>=0.5.0",
            "numpy>=1.26.0",
        )
        .env({
            "HF_HOME": "/cache/hf",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONPATH": "/root/tools:/root",
            "TOKENIZERS_PARALLELISM": "false",
        })
        .add_local_file(str(_ROOT / "tools/v2_teacher_model.py"), "/root/tools/v2_teacher_model.py")
        .add_local_file(str(_ROOT / "tools/v2_training_data.py"), "/root/tools/v2_training_data.py")
    )
    app = modal.App("tilawa-v2-teacher-extract", image=image)
    data_vol = modal.Volume.from_name("tilawa-v2-data", create_if_missing=True)
    teacher_vol = modal.Volume.from_name("tilawa-v2-teacher", create_if_missing=True)
    cache_vol = modal.Volume.from_name("tilawa-hf-cache", create_if_missing=True)
    hf_secret = modal.Secret.from_name("huggingface")


# ---------------------------------------------------------------------------
# Shared Helpers (Model Loading, Audio Decoding, Shard Extraction Core)
# ---------------------------------------------------------------------------

def parse_layer_list(spec: str | list[int] | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(spec, str):
        return tuple(sorted({int(x.strip()) for x in spec.split(",") if x.strip()}))
    return tuple(sorted({int(x) for x in spec}))


def load_teacher_from_checkpoint(
    ckpt_path: str | Path,
    device,
    *,
    distill_layers: tuple[int, ...] | None = None,
):
    import torch
    from transformers import Wav2Vec2BertConfig
    from v2_teacher_model import SuperTeacherConfig, SuperTeacherModel

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = SuperTeacherConfig.from_dict(ck["model_config"])
    if distill_layers is not None:
        mcfg = SuperTeacherConfig(**{**mcfg.to_dict(), "distill_layers": distill_layers})

    if ck.get("cfg", {}).get("tiny_backbone"):
        bcfg = Wav2Vec2BertConfig(
            hidden_size=mcfg.hidden_size,
            num_hidden_layers=mcfg.num_hidden_layers,
            num_attention_heads=4,
            intermediate_size=mcfg.hidden_size * 2,
            conv_depthwise_kernel_size=7,
            feature_projection_input_dim=160,
        )
        model = SuperTeacherModel.from_backbone_config(bcfg, mcfg)
    else:
        bcfg = Wav2Vec2BertConfig.from_pretrained(mcfg.pretrained_name, cache_dir=os.environ.get("HF_HOME"))
        model = SuperTeacherModel.from_backbone_config(bcfg, mcfg)

    model.load_state_dict(ck["model"], strict=True)
    model = model.to(device).eval()
    return model, ck


def decode_audio_row(row: dict[str, Any]):
    import numpy as np
    import soundfile as sf

    if row.get("tar_path"):
        return read_wave(row)
    raw = None
    for col in ("flac", "audio", "wav_bytes", "audio_bytes"):
        if col in row and row[col] is not None:
            val = row[col]
            raw = val["bytes"] if isinstance(val, dict) else val
            break
    if raw is not None:
        wave, sr = sf.read(io.BytesIO(raw), dtype="float32")
    elif row.get("audio_path"):
        p = Path(row["audio_path"])
        if not p.is_absolute():
            p = Path("/data") / p
        wave, sr = sf.read(str(p), dtype="float32")
    else:
        return None

    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if sr != SR:
        import soxr

        wave = soxr.resample(wave, sr, SR)
    return np.ascontiguousarray(wave, dtype=np.float32)


def _normalize_ref_ids(raw: Any) -> list[int]:
    from v2_teacher_model import BLANK_ID, encode_ref_v3_compact

    if raw is None:
        return []
    if isinstance(raw, str):
        return encode_ref_v3_compact(raw)
    return [int(x) for x in raw if int(x) != BLANK_ID]


def build_duration_batches(durations_s: list[float], max_batch_s: float = MAX_BATCH_SECONDS) -> list[list[int]]:
    order = sorted(range(len(durations_s)), key=lambda i: durations_s[i])
    out: list[list[int]] = []
    cur: list[int] = []
    longest = 0.0
    for idx in order:
        d = durations_s[idx]
        longest2 = max(longest, d)
        if cur and longest2 * (len(cur) + 1) > max_batch_s:
            out.append(cur)
            cur, longest2 = [], d
        cur.append(idx)
        longest = longest2
    if cur:
        out.append(cur)
    return out


def run_extraction_on_rows(
    model,
    feature_extractor,
    rows: list[dict[str, Any]],
    waves: list[Any],
    *,
    device,
    projectors: dict[int, Any] | None = None,
    timing_topk: int = DEFAULT_TIMING_TOPK,
    full_timing_fp16: bool = False,
    max_batch_s: float = MAX_BATCH_SECONDS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Super-Teacher inference on a shard's rows and produce packed distillation records."""
    import numpy as np
    import torch
    from v2_teacher_model import (
        BLANK_ID,
        corpus_per,
        ctc_greedy_decode,
        ctc_viterbi_align,
        edit_distance,
        extract_word_cuts_ms,
        pack_teacher_targets,
    )

    durations = [len(w) / SR for w in waves]
    batches = build_duration_batches(durations, max_batch_s=max_batch_s)
    out_rows: list[dict[str, Any] | None] = [None] * len(rows)
    per_pairs: list[tuple[list[int], list[int]]] = []
    use_bf16 = device.type == "cuda"

    with torch.no_grad():
        for b_indices in batches:
            enc = feature_extractor(
                [waves[i] for i in b_indices],
                sampling_rate=SR,
                return_tensors="pt",
                padding=True,
            )
            feats = enc["input_features"].to(device, non_blocking=True)
            mask = enc["attention_mask"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(feats, mask, return_hidden_states=True, apply_spec_aug=False)

            lp40_b = out["log_probs"].float().cpu()
            l40_b = out["lengths_40ms"].cpu().tolist()
            tlp20_b = out["timing_log_probs"].float().cpu()
            l20_b = out["lengths_20ms"].cpu().tolist()
            gem_b = out["gem_logits"].float().cpu()
            bnd_b = out["boundary_logits"].float().cpu()
            cnf_b = out["conf_logits"].float().cpu()
            tafk_b = out["tafkheem_logits"].float().cpu() if "tafkheem_logits" in out else None
            ghun_b = out["ghunna_logits"].float().cpu() if "ghunna_logits" in out else None
            qalq_b = out["qalqalah_logits"].float().cpu() if "qalqalah_logits" in out else None
            hid_b = {layer: h.float().cpu() for layer, h in out["hidden_40ms"].items()}

            for local_i, row_i in enumerate(b_indices):
                row = rows[row_i]
                t40 = int(l40_b[local_i])
                t20 = int(l20_b[local_i])

                lp40 = lp40_b[local_i, :t40]
                tlp20 = tlp20_b[local_i, :t20]
                teacher_ids = ctc_greedy_decode(lp40.argmax(dim=-1))

                ref_ids = _normalize_ref_ids(row.get("ref_v3_ids"))
                if ref_ids:
                    aln = ctc_viterbi_align(lp40, ref_ids, T_20=t20)
                    word_cuts = extract_word_cuts_ms(ref_ids, aln)
                    # Build aligned non-spiky 20 ms hard phone occupancy IDs
                    timing_aligned = np.full(t20, BLANK_ID, dtype=np.uint8)
                    for k, (s20, e20) in enumerate(aln.token_spans_20ms):
                        timing_aligned[s20:e20] = int(ref_ids[k])
                    u_per = edit_distance(teacher_ids, ref_ids) / max(1, len(ref_ids))
                    per_pairs.append((teacher_ids, ref_ids))
                else:
                    word_cuts = []
                    timing_aligned = None
                    u_per = -1.0

                packed = pack_teacher_targets(
                    log_probs_40ms=lp40,
                    hidden_40ms={layer: h[local_i, :t40] for layer, h in hid_b.items()},
                    timing_log_probs_20ms=tlp20,
                    gem_logits_20ms=gem_b[local_i, :t20],
                    boundary_logits_20ms=bnd_b[local_i, :t20],
                    conf_logits_20ms=cnf_b[local_i, :t20],
                    tafkheem_logits_20ms=tafk_b[local_i, :t20] if tafk_b is not None else None,
                    ghunna_logits_20ms=ghun_b[local_i, :t20] if ghun_b is not None else None,
                    qalqalah_logits_20ms=qalq_b[local_i, :t20] if qalq_b is not None else None,
                    timing_aligned_ids_20ms=timing_aligned,
                    projectors=projectors,
                    timing_topk=timing_topk,
                    full_timing_fp16=full_timing_fp16,
                )

                out_rows[row_i] = {
                    "uid": str(row.get("uid", f"row-{row_i}")),
                    "bucket": str(row.get("bucket", "unknown")),
                    "source": str(row.get("source", "unknown")),
                    "reciter_id": str(row.get("reciter_id", "")),
                    "surah": int(row.get("surah") or 0),
                    "ayah": int(row.get("ayah") or 0),
                    "duration_s": round(durations[row_i], 4),
                    "teacher_ids": teacher_ids,
                    "teacher_per": round(float(u_per), 5),
                    "word_cuts_ms": json.dumps(word_cuts, separators=(",", ":")),
                    **packed,
                }

    final_rows = [r for r in out_rows if r is not None]
    stats = {
        "rows": len(final_rows),
        "hours": round(sum(durations) / 3600.0, 4),
        "mean_per_full": round(corpus_per(per_pairs, strip_word_boundary=False), 5) if per_pairs else None,
        "mean_per_phone": round(corpus_per(per_pairs, strip_word_boundary=True), 5) if per_pairs else None,
    }
    return final_rows, stats


def corpus_shards_root(shards_root: str | Path) -> Path:
    root = Path(shards_root)
    if root.is_file():
        rows = manifest_entries(root)
        if not rows:
            raise ValueError("Corpus manifest has no indexed shards")
        path = Path(rows[0]["tar_path"])
        return next(parent for parent in path.parents if parent.name == "shards")
    return root


def discover_shards(shards_root: str | Path) -> list[str]:
    root = corpus_shards_root(shards_root)
    if not root.exists():
        return []
    shards = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.suffix in (".tar", ".parquet"))
    if len({str(Path(s).with_suffix(".parquet")) for s in shards}) != len(shards):
        raise ValueError("Tar/parquet shard output collision")
    return shards


def fit_pca_on_shards(model, feature_extractor, shards_root, *, device, layers,
                      hidden_dim, pca_frames=DEFAULT_PCA_FRAMES, seed=42):
    """The same bounded PCA pass for local contracts and Modal extraction."""
    import random
    import torch
    from v2_teacher_model import HiddenStateProjector, StreamingCovariancePCA
    root = corpus_shards_root(shards_root)
    acc = {layer: StreamingCovariancePCA(model.config.hidden_size) for layer in layers}
    shards = discover_shards(shards_root)
    rng = random.Random(seed)
    rng.shuffle(shards)
    collected = 0
    for rel in shards:
        rows = shard_rows(root / rel)
        rng.shuffle(rows)
        waves = [decode_audio_row(row) for row in rows[:64]]
        waves = [wave for wave in waves if wave is not None and len(wave) >= .4 * SR]
        for indices in build_duration_batches([len(wave)/SR for wave in waves]):
            enc = feature_extractor([waves[i] for i in indices], sampling_rate=SR, return_tensors="pt", padding=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(enc["input_features"].to(device), enc["attention_mask"].to(device),
                            return_hidden_states=True, apply_spec_aug=False)
            for batch_index, length in enumerate(out["lengths_40ms"].cpu().tolist()):
                n = min(int(length), pca_frames-collected)
                for layer in layers:
                    acc[layer].update(out["hidden_40ms"][layer][batch_index, :n].float().cpu().numpy())
                collected += n
                if collected >= pca_frames:
                    break
            if collected >= pca_frames:
                break
        if collected >= pca_frames:
            break
    if collected < 2:
        raise ValueError("Insufficient corpus frames for PCA")
    projectors, explained = {}, {}
    for layer in layers:
        fitted = acc[layer].fit(hidden_dim)
        projectors[layer] = HiddenStateProjector(mean=fitted["mean"], components=fitted["components"])
        explained[layer] = float(fitted["explained_variance_ratio"])
    return projectors, {"frames_sampled": collected, "explained": explained}


def extract_shard_targets(model, feature_extractor, src, dst, *, device, projectors=None,
                          timing_topk=DEFAULT_TIMING_TOPK, full_timing_fp16=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows, waves = [], []
    for row in shard_rows(src):
        wave = decode_audio_row(row)
        if wave is not None and len(wave) >= .2 * SR:
            rows.append(row)
            waves.append(wave)
    if len({row["uid"] for row in rows}) != len(rows):
        raise ValueError("Duplicate corpus shard UID")
    if not rows:
        raise ValueError("No extractable audio in corpus shard")
    packed, stats = run_extraction_on_rows(model, feature_extractor, rows, waves, device=device,
        projectors=projectors, timing_topk=timing_topk, full_timing_fp16=full_timing_fp16)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(packed), tmp, compression="zstd", compression_level=3)
    os.replace(tmp, dst)
    return {**stats, "path": str(dst), "size_mb": round(dst.stat().st_size / 1024**2, 2)}


def write_targets_manifest(out_dir, results, **metadata):
    ok = [r for r in results if "error" not in r]
    manifest = {"schema": "tilawa-teacher-targets-v2/1", "uid_key": "uid", **metadata,
                "shards_total": len(results), "shards_succeeded": len(ok),
                "shards_failed": len(results)-len(ok),
                "total_rows": sum(int(r.get("rows", 0)) for r in ok),
                "total_hours": round(sum(float(r.get("hours", 0)) for r in ok), 4),
                "total_size_gb": round(sum(float(r.get("size_mb", 0)) for r in ok)/1024, 3),
                "shards": results}
    path = Path(out_dir) / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, path)
    return manifest


# ---------------------------------------------------------------------------
# Modal Remote Jobs: Stage 1 (PCA Basis Fit) & Stage 2 (Parallel Shard Export)
# ---------------------------------------------------------------------------

if modal is not None:
    @app.function(
        gpu="L40S",
        cpu=8,
        memory=32768,
        volumes={"/data": data_vol, "/teacher": teacher_vol, "/cache": cache_vol},
        secrets=[hf_secret],
        timeout=2 * 60 * 60,
    )
    def fit_hidden_pca(
        ckpt: str,
        tag: str,
        hidden_layers: str = DEFAULT_HIDDEN_LAYERS,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        pca_frames: int = DEFAULT_PCA_FRAMES,
        shards_root: str = "/data/shards",
        seed: int = 42,
    ) -> dict[str, Any]:
        """Fit incremental PCA projection basis on stratified 40 ms hidden frames and save to `/data/teacher-targets/<tag>/`."""
        import torch
        from transformers import SeamlessM4TFeatureExtractor

        data_vol.reload()
        teacher_vol.reload()
        layers = parse_layer_list(hidden_layers)
        out_dir = Path(f"/data/teacher-targets/{tag}")
        out_dir.mkdir(parents=True, exist_ok=True)

        if hidden_dim <= 0:
            return {"tag": tag, "hidden_dim": 0, "skipped_pca": True, "layers": list(layers)}

        device = torch.device("cuda")
        model, _ = load_teacher_from_checkpoint(ckpt, device, distill_layers=layers)
        fe = SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=SR, num_mel_bins=80, padding_value=0.0, stride=2)
        projectors, info = fit_pca_on_shards(model, fe, shards_root, device=device,
            layers=layers, hidden_dim=hidden_dim, pca_frames=pca_frames, seed=seed)
        results = {"tag": tag, "frames_sampled": info["frames_sampled"], "hidden_dim": hidden_dim, "layers": {}}
        for layer, proj in projectors.items():
            npz_path = out_dir / f"pca_l{layer}.npz"
            proj.save_npz(npz_path, layer_idx=layer, explained_ratio=info["explained"][layer])
            results["layers"][str(layer)] = {"path": str(npz_path), "explained_variance_ratio": info["explained"][layer]}

        data_vol.commit()
        return results

    @app.cls(
        gpu="L40S",
        cpu=8,
        memory=32768,
        volumes={"/data": data_vol, "/teacher": teacher_vol, "/cache": cache_vol},
        secrets=[hf_secret],
        timeout=3 * 60 * 60,
        max_containers=16,
    )
    class ExtractorWorker:
        ckpt: str = modal.parameter()
        tag: str = modal.parameter()
        hidden_layers: str = modal.parameter(default=DEFAULT_HIDDEN_LAYERS)
        hidden_dim: int = modal.parameter(default=DEFAULT_HIDDEN_DIM)
        timing_topk: int = modal.parameter(default=DEFAULT_TIMING_TOPK)
        full_timing_fp16: bool = modal.parameter(default=False)

        @modal.enter()
        def load(self):
            import torch
            from transformers import SeamlessM4TFeatureExtractor
            from v2_teacher_model import HiddenStateProjector

            data_vol.reload()
            teacher_vol.reload()
            self.device = torch.device("cuda")
            self.layers = parse_layer_list(self.hidden_layers)
            self.model, _ = load_teacher_from_checkpoint(self.ckpt, self.device, distill_layers=self.layers)
            self.fe = SeamlessM4TFeatureExtractor(
                feature_size=80, sampling_rate=SR, num_mel_bins=80, padding_value=0.0, stride=2
            )
            self.projectors: dict[int, HiddenStateProjector] = {}
            if self.hidden_dim > 0:
                base = Path(f"/data/teacher-targets/{self.tag}")
                for layer in self.layers:
                    npz_path = base / f"pca_l{layer}.npz"
                    if not npz_path.exists():
                        raise FileNotFoundError(f"Missing PCA basis {npz_path}; run fit_hidden_pca first.")
                    self.projectors[layer] = HiddenStateProjector.load_npz(npz_path)

        @modal.method()
        def extract_shard(self, rel_shard: str, shards_root: str = "/data/shards", overwrite: bool = False) -> dict[str, Any]:
            import pyarrow.parquet as pq

            src = corpus_shards_root(shards_root) / rel_shard
            dst = Path(f"/data/teacher-targets/{self.tag}") / Path(rel_shard).with_suffix(".parquet")
            if dst.exists() and not overwrite:
                # Read saved metadata so resumed manifests retain complete counts.
                durations = pq.read_table(dst, columns=["duration_s"]).column(0).to_pylist()
                stats = {"rows": len(durations), "hours": sum(durations)/3600,
                         "size_mb": round(dst.stat().st_size / 1024**2, 2)}
                return {"shard": rel_shard, "skipped": True, **stats}
            t0 = time.time()
            stats = extract_shard_targets(self.model, self.fe, src, dst, device=self.device,
                projectors=self.projectors or None, timing_topk=self.timing_topk,
                full_timing_fp16=self.full_timing_fp16)
            data_vol.commit()
            return {"shard": rel_shard, "elapsed_s": round(time.time()-t0, 1), **stats}

    @app.function(
        volumes={"/data": data_vol, "/teacher": teacher_vol},
        cpu=4,
        memory=16384,
        timeout=12 * 60 * 60,
    )
    def extract_all(
        ckpt: str,
        tag: str,
        hidden_layers: str = DEFAULT_HIDDEN_LAYERS,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        pca_frames: int = DEFAULT_PCA_FRAMES,
        timing_topk: int = DEFAULT_TIMING_TOPK,
        full_timing_fp16: bool = False,
        shards_root: str = "/data/shards",
        limit: int = 0,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Orchestrate PCA fitting + parallel multi-GPU extraction + manifest write."""
        data_vol.reload()
        shards = discover_shards(shards_root)
        if limit > 0:
            shards = shards[:limit]
        if not shards:
            raise RuntimeError(f"No shards found under {shards_root}. Wait for Phase 1.1 ingestion.")

        pca_info = fit_hidden_pca.remote(
            ckpt=ckpt,
            tag=tag,
            hidden_layers=hidden_layers,
            hidden_dim=hidden_dim,
            pca_frames=pca_frames,
            shards_root=shards_root,
        )
        print(json.dumps({"event": "pca_ready", **pca_info}), flush=True)

        worker = ExtractorWorker(
            ckpt=ckpt,
            tag=tag,
            hidden_layers=hidden_layers,
            hidden_dim=hidden_dim,
            timing_topk=timing_topk,
            full_timing_fp16=full_timing_fp16,
        )
        results = []
        for res in worker.extract_shard.starmap(
            [(s, shards_root, overwrite) for s in shards],
            return_exceptions=True,
            wrap_returned_exceptions=False,
        ):
            rec = res if isinstance(res, dict) else {"error": repr(res)}
            print(json.dumps(rec), flush=True)
            results.append(rec)

        data_vol.reload()
        manifest = write_targets_manifest(f"/data/teacher-targets/{tag}", results,
            tag=tag, ckpt=ckpt, hidden_layers=list(parse_layer_list(hidden_layers)),
            hidden_dim=hidden_dim, timing_topk=timing_topk,
            full_timing_fp16=full_timing_fp16, pca=pca_info)
        data_vol.commit()
        if manifest["shards_failed"]:
            raise RuntimeError(f"Teacher target extraction failed for {manifest['shards_failed']} shards")
        return manifest

    @app.local_entrypoint()
    def modal_main(
        ckpt: str = "/teacher/runs/super-teacher-v2-r1/ckpt_avg3.pt",
        tag: str = "v2-r1",
        hidden_layers: str = DEFAULT_HIDDEN_LAYERS,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        timing_topk: int = DEFAULT_TIMING_TOPK,
        full_timing_fp16: bool = False,
        limit: int = 0,
        overwrite: bool = False,
        dry_run: bool = False,
        shards_root: str = "/data/shards",
        pca_frames: int = DEFAULT_PCA_FRAMES,
    ):
        if dry_run:
            _print_dry_run(hidden_layers, hidden_dim, timing_topk, full_timing_fp16)
            return
        print(
            json.dumps(
                extract_all.remote(
                    ckpt=ckpt,
                    tag=tag,
                    hidden_layers=hidden_layers,
                    hidden_dim=hidden_dim,
                    timing_topk=timing_topk,
                    full_timing_fp16=full_timing_fp16,
                    limit=limit,
                    overwrite=overwrite,
                    shards_root=shards_root,
                    pca_frames=pca_frames,
                ),
                indent=2,
            )
        )


# ---------------------------------------------------------------------------
# Dry-Run Storage Footprint Table & Local CPU Smoke Verification
# ---------------------------------------------------------------------------

def _print_dry_run(hidden_layers: str, hidden_dim: int, timing_topk: int, full_timing_fp16: bool) -> None:
    from v2_teacher_model import estimate_storage_budget

    layers = parse_layer_list(hidden_layers)
    eff_dim = hidden_dim if hidden_dim > 0 else 1024
    presets = {
        "configured": estimate_storage_budget(
            5000.0,
            num_hidden_layers_exported=len(layers),
            hidden_dim=eff_dim,
            timing_topk=timing_topk,
            full_timing_fp16=full_timing_fp16,
        ),
        "recommended_l12_pca256_5000h": estimate_storage_budget(
            5000.0, num_hidden_layers_exported=1, hidden_dim=256, timing_topk=4, full_timing_fp16=False
        ),
        "dual_l12_l24_pca128_5000h": estimate_storage_budget(
            5000.0, num_hidden_layers_exported=2, hidden_dim=128, timing_topk=4, full_timing_fp16=False
        ),
        "dual_l12_l24_pca256_5000h": estimate_storage_budget(
            5000.0, num_hidden_layers_exported=2, hidden_dim=256, timing_topk=4, full_timing_fp16=False
        ),
        "native_l12_1024d_5000h": estimate_storage_budget(
            5000.0, num_hidden_layers_exported=1, hidden_dim=1024, timing_topk=4, full_timing_fp16=False
        ),
    }
    print(json.dumps({"mode": "dry-run", "layers": list(layers), "storage_budgets": presets}, indent=2))


def _run_local_smoke() -> None:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertConfig
    from v2_teacher_model import (
        HiddenStateProjector,
        StreamingCovariancePCA,
        SuperTeacherConfig,
        SuperTeacherModel,
        unpack_teacher_targets,
    )

    device = torch.device("cpu")
    bcfg = Wav2Vec2BertConfig(
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=128,
        conv_depthwise_kernel_size=7,
        feature_projection_input_dim=160,
    )
    tcfg = SuperTeacherConfig(distill_layers=(2, 4))
    model = SuperTeacherModel.from_backbone_config(bcfg, tcfg).eval()
    fe = SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=SR, num_mel_bins=80, padding_value=0.0, stride=2)

    rng = np.random.default_rng(0)
    waves = [rng.standard_normal(int(1.5 * SR)).astype(np.float32) * 0.1 for _ in range(3)]
    ref_ids = [3, 32, 13, 25, 32, 1, 24, 34, 27, 32]
    rows = [{"uid": f"smoke-{i}", "bucket": "clean_mushaf", "source": "smoke", "surah": 1, "ayah": 1, "ref_v3_ids": ref_ids} for i in range(3)]

    # Fit tiny PCA 64 -> 16
    enc = fe(waves, sampling_rate=SR, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model(enc["input_features"], enc["attention_mask"], return_hidden_states=True)
    projectors = {}
    for layer in (2, 4):
        pca = StreamingCovariancePCA(64)
        pca.update(out["hidden_40ms"][layer])
        fit = pca.fit(16)
        projectors[layer] = HiddenStateProjector(fit["mean"], fit["components"])

    packed_rows, stats = run_extraction_on_rows(
        model, fe, rows, waves, device=device, projectors=projectors, timing_topk=4
    )
    with tempfile.TemporaryDirectory() as tmp:
        pq_path = Path(tmp) / "smoke.parquet"
        pq.write_table(pa.Table.from_pylist(packed_rows), pq_path, compression="zstd")
        reloaded = pq.read_table(pq_path).to_pylist()
        unpacked = unpack_teacher_targets(reloaded[0])
        word_cuts = json.loads(reloaded[0]["word_cuts_ms"])
        print(
            json.dumps(
                {
                    "mode": "local-smoke",
                    "stats": stats,
                    "log_probs_shape": list(unpacked["log_probs_40ms"].shape),
                    "hidden_shapes": {str(k): list(v.shape) for k, v in unpacked["hidden_40ms"].items()},
                    "timing_ids_shape": list(unpacked["timing_ids_20ms"].shape),
                    "word_cuts_ms": word_cuts,
                },
                indent=2,
            )
        )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Tilawa v2 Super-Teacher Extraction Pipeline")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    parser.add_argument("--hidden-layers", type=str, default=DEFAULT_HIDDEN_LAYERS)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--timing-topk", type=int, default=DEFAULT_TIMING_TOPK)
    parser.add_argument("--full-timing-fp16", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        _print_dry_run(args.hidden_layers, args.hidden_dim, args.timing_topk, args.full_timing_fp16)
    elif args.local_smoke:
        _run_local_smoke()
    else:
        parser.print_help()


if __name__ == "__main__":
    _cli()
