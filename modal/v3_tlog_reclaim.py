"""Phase 1C: reclaim ~455k discarded `tarteel-ai/tlog` phone clips as an as-said-only bucket.

Runs Teacher 1 and Teacher 2 over every non-clean, non-ingested `tlog` clip that pass 1 decoded,
keeps a clip only when the two teachers agree (`tools/v3_tlog_reclaim.py` gates), and labels it with
the ensemble's as-said decode. Canonical ayah text is never used.

Outputs (`tilawa-v2-data`):
  /data/shards/phone_crowd/tlog_reclaimed_v3/<shard>.tar          UID.flac + UID.json (final corpus layout)
  /data/teacher-targets/v3-tlog-reclaimed/phone_crowd/tlog_reclaimed_v3/<shard>.parquet
  /data/teacher-targets/v3-tlog-reclaimed/uid_index.sqlite3, manifest.json, summary.json
  /data/manifests/corpus-v3-reclaimed.json                         overlay; corpus-v2.json is never touched

Usage:
    # Plan only (no Modal, no audio)
    uv run --python 3.12 --with torch --with transformers --with numpy --with scipy --with pyarrow \\
        --with soundfile python modal/v3_tlog_reclaim.py --dry-run

    # CPU smoke: synthetic waves + 2 tiny teachers -> gates, tar+parquet roundtrip, overlay
    uv run --python 3.12 --with torch --with transformers --with numpy --with scipy --with pyarrow \\
        --with soundfile python modal/v3_tlog_reclaim.py --local-smoke

    # Bounded Modal smoke on one shard (64 candidate rows, separate *-smoke outputs)
    modal run modal/v3_tlog_reclaim.py --t1-ckpt <t1.pt> --t2-ckpt <t2.pt> --smoke-shard unclean-00000-of-00332

    # Full run: deploy and spawn, a plain `modal run` dies with the local process
    modal deploy modal/v3_tlog_reclaim.py
    python3 -c "import modal; modal.Function.from_name('tilawa-v3-tlog-reclaim', 'reclaim_all').spawn(t1_ckpt='<t1.pt>', t2_ckpt='<t2.pt>', pca_dir='/data/teacher-targets/<tag>')"

Teachers load through `v3_teacher_ensemble.load_any_teacher` when that module exists, else through
`v2_teacher_extract.load_teacher_from_checkpoint`. A teacher must return the v2 Super-Teacher output
dict; one with a different frontend exposes it as `model.feature_extractor`.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Iterable

_THIS_FILE = Path(__file__).resolve()
for _candidate in (str(_THIS_FILE.parent.parent / "tools"), str(_THIS_FILE.parent), "/root/tools", "/root"):
    if _candidate not in sys.path and os.path.isdir(_candidate):
        sys.path.insert(0, _candidate)

_RECLAIM_LIB_MOD = None


def _reclaim_lib():
    """Load `tools/v3_tlog_reclaim.py` explicitly so Modal's `/root/v3_tlog_reclaim.py` never shadows it."""
    global _RECLAIM_LIB_MOD
    if _RECLAIM_LIB_MOD is not None:
        return _RECLAIM_LIB_MOD
    import importlib.util
    for cand in (_THIS_FILE.parent.parent / "tools/v3_tlog_reclaim.py", Path("/root/tools/v3_tlog_reclaim.py")):
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("_tilawa_tools_v3_tlog_reclaim", cand)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            _RECLAIM_LIB_MOD = mod
            return mod
    raise FileNotFoundError("Could not locate tools/v3_tlog_reclaim.py")

try:
    import modal
    if not hasattr(modal, "App"):  # The repo's own `modal/` dir can shadow the package.
        modal = None  # type: ignore[assignment]
except ImportError:
    modal = None  # type: ignore[assignment]

SR = 16_000
CHUNK_SECONDS = 120.0
CHUNK_ROWS = 128
SMOKE_ROWS = 64
BASE_MANIFEST = "/data/manifests/corpus-v2.json"
TLOG_CLEAN = "/student/manifest-s1.jsonl"
PASS1_DIR = "/tlog/pass1"
HOLDOUT_HASHES = "/data/manifests/holdout-normalized-hashes.json"
PASS1_COLUMNS = ["shard", "row", "status", "duration_s", "hyp", "rec_id"]
EXPECTED_INPUT = {"deviant": 115_613, "ambiguous_approx": 340_000}


def output_paths(smoke: bool = False, root: str | Path = "/data") -> dict[str, Path]:
    suffix = "-smoke" if smoke else ""
    root = Path(root)
    return {
        "shards": root / f"shards/phone_crowd/tlog_reclaimed_v3{suffix.replace('-', '_')}",
        "targets": root / f"teacher-targets/v3-tlog-reclaimed{suffix}",
        "overlay": root / f"manifests/corpus-v3-reclaimed{suffix}.json",
    }


if modal is not None:
    _ROOT = _THIS_FILE.parent.parent
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "libsndfile1")
        .pip_install("torch==2.8.0", "torchaudio==2.8.0", "transformers==4.55.2", "huggingface_hub>=0.30.0",
                     "pyarrow>=18.0.0", "soundfile>=0.12.1", "soxr>=0.5.0", "numpy>=1.26.0", "scipy>=1.11",
                     "rapidfuzz>=3.0")
        .env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1", "PYTHONPATH": "/root/tools:/root",
              "TOKENIZERS_PARALLELISM": "false"})
        .add_local_dir(str(_ROOT / "tools"), "/root/tools", ignore=["__pycache__", "*.pyc", "test_*"])
        .add_local_file(str(_ROOT / "modal/v2_teacher_extract.py"), "/root/v2_teacher_extract.py")
    )
    app = modal.App("tilawa-v3-tlog-reclaim", image=image)
    data_vol = modal.Volume.from_name("tilawa-v2-data", create_if_missing=True)
    teacher_vol = modal.Volume.from_name("tilawa-v2-teacher", create_if_missing=True)
    tlog_vol = modal.Volume.from_name("tilawa-tlog")
    cache_vol = modal.Volume.from_name("tilawa-hf-cache", create_if_missing=True)
    student_vol = modal.Volume.from_name("tilawa-student")
    hf_secret = modal.Secret.from_name("huggingface")
    VOLUMES = {"/data": data_vol, "/teacher": teacher_vol, "/tlog": tlog_vol, "/cache": cache_vol,
               "/student": student_vol}


# ---------------------------------------------------------------------------
# Teachers, audio and the per-shard pipeline (shared by Modal and --local-smoke)
# ---------------------------------------------------------------------------

def default_feature_extractor():
    from transformers import SeamlessM4TFeatureExtractor
    return SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=SR, num_mel_bins=80,
                                       padding_value=0.0, stride=2)


def load_teacher(ckpt: str, device, *, distill_layers: tuple[int, ...] | None = None):
    """`(model, feature_extractor)`, preferring the v3 ensemble loader for w2v-bert and wav2vec2."""
    try:
        from v3_teacher_ensemble import feature_extractor_for, load_any_teacher
    except ImportError:
        load_any_teacher = None
        feature_extractor_for = None
    if load_any_teacher is not None:
        loaded = load_any_teacher(ckpt, device, distill_layers=distill_layers)
    else:
        from v2_teacher_extract import load_teacher_from_checkpoint
        loaded = load_teacher_from_checkpoint(ckpt, device, distill_layers=distill_layers)
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    fe = getattr(model, "feature_extractor", None) or (
        feature_extractor_for(model) if feature_extractor_for is not None else default_feature_extractor()
    )
    return model.eval(), fe


def teacher_outputs(model, feature_extractor, waves, *, device, keep_hidden: bool) -> list[dict[str, Any]]:
    """Unpadded per-clip CPU outputs, batched by the v2 extraction memory policy."""
    from v2_teacher_extract import teacher_batches
    outs: list[dict[str, Any] | None] = [None] * len(waves)
    for indices, out in teacher_batches(model, feature_extractor, waves, device=device):
        l40, l20 = out["lengths_40ms"].cpu().tolist(), out["lengths_20ms"].cpu().tolist()
        heads = {k: v.float().cpu() for k, v in out.items()
                 if hasattr(v, "float") and k not in ("lengths_40ms", "lengths_20ms")}
        hidden = {layer: h.float().cpu() for layer, h in out["hidden_40ms"].items()} if keep_hidden else {}
        del out
        for j, i in enumerate(indices):
            t40, t20 = int(l40[j]), int(l20[j])
            clip = {k: v[j, :t40] if k == "log_probs" else v[j, :t20] for k, v in heads.items()}
            clip["hidden_40ms"] = {layer: h[j, :t40] for layer, h in hidden.items()}
            outs[i] = clip
    return outs  # type: ignore[return-value]


def decode_tlog_audio(audio: dict) -> Any:
    """16 kHz mono float32, the same decode path as `v2_corpus_ingest.Aligner.wave`."""
    import io
    import subprocess
    import numpy as np
    import soundfile as sf
    value = audio.get("bytes") if isinstance(audio, dict) else None
    if not value:
        raise ValueError("no audio bytes")
    try:
        x, sr = sf.read(io.BytesIO(value), dtype="float32")
    except Exception:
        cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"]
        r = subprocess.run(cmd, input=value, capture_output=True, check=True)
        x, sr = np.frombuffer(r.stdout, dtype="<f4").copy(), SR
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        import soxr
        x = soxr.resample(x, sr, SR)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite audio")
    return np.ascontiguousarray(x, dtype=np.float32)


def reclaim_shard_rows(
    name: str,
    pass1_rows: list[dict],
    audio_rows: Iterable[tuple[int, dict]],
    teachers: tuple[tuple[Any, Any], tuple[Any, Any]],
    *,
    ingested: set[str],
    blocklist: dict,
    blocked_hashes: set[str],
    tar_path: Path,
    parquet_path: Path,
    volume_root: str | Path,
    device,
    thresholds=None,
    w1: float = 0.55,
    w2: float = 0.45,
    temp1: float = 1.0,
    temp2: float = 1.0,
    projectors: dict | None = None,
    limit_rows: int = 0,
    extraction_config: dict | None = None,
) -> tuple[list[dict], dict]:
    """Gate, run both teachers, and write one reclaimed shard. Returns `(index_entries, report)`."""
    lib = _reclaim_lib()
    ReclaimThresholds = lib.ReclaimThresholds
    evaluate_consensus_clip = lib.evaluate_consensus_clip
    flac_bytes = lib.flac_bytes
    is_candidate_tlog_row = lib.is_candidate_tlog_row
    pcm_sha256 = lib.pcm_sha256
    reclaimed_record = lib.reclaimed_record
    write_reclaimed_shard = lib.write_reclaimed_shard
    thresholds = thresholds or ReclaimThresholds()
    counts: Counter = Counter()
    candidates: dict[int, dict] = {}
    for row in pass1_rows:
        ok, why = is_candidate_tlog_row(row, already_ingested_keys=ingested, blocklist=blocklist,
                                        thresholds=thresholds)
        counts[f"row:{why}"] += 1
        if ok:
            candidates[int(row["row"])] = row
    if limit_rows:
        candidates = dict(sorted(candidates.items())[:limit_rows])

    (m1, fe1), (m2, fe2) = teachers
    accepted: list[tuple[dict, bytes, dict]] = []
    pending: list[tuple[dict, Any, str]] = []
    seen: set[int] = set()

    def flush() -> None:
        waves = [w for _, w, _ in pending]
        o1 = teacher_outputs(m1, fe1, waves, device=device, keep_hidden=bool(projectors))
        o2 = teacher_outputs(m2, fe2, waves, device=device, keep_hidden=False)
        for (row, wave, digest), a, b in zip(pending, o1, o2):
            if projectors:
                a["hidden_40ms"] = {k: v for k, v in a["hidden_40ms"].items() if k in projectors}
            ok, why, rec = evaluate_consensus_clip(a, b, thresholds=thresholds, w1=w1, w2=w2, temp1=temp1,
                                                   temp2=temp2, duration_s=len(wave) / SR, projectors=projectors)
            counts[f"clip:{why}"] += 1
            if ok:
                accepted.append((reclaimed_record(row, digest, rec), flac_bytes(wave), rec["teacher"]))
        pending.clear()

    seconds = 0.0
    for idx, audio in audio_rows:
        row = candidates.get(int(idx))
        if row is None:
            continue
        seen.add(int(idx))
        try:
            wave = decode_tlog_audio(audio)
        except Exception:
            counts["clip:audio_decode_failure"] += 1
            continue
        digest = pcm_sha256(wave)
        if digest in blocked_hashes:
            counts["clip:qdat_eval_hash"] += 1
            continue
        if digest in ingested:
            counts["clip:duplicate_audio"] += 1
            continue
        duration = len(wave) / SR
        if not thresholds.min_duration_s <= duration <= thresholds.max_duration_s:
            counts["clip:decoded_duration_out_of_range"] += 1
            continue
        if pending and (seconds + duration > CHUNK_SECONDS or len(pending) >= CHUNK_ROWS):
            flush()
            seconds = 0.0
        pending.append((row, wave, digest))
        seconds += duration
    if pending:
        flush()
    counts["clip:missing_audio"] += len(set(candidates) - seen)

    index: list[dict] = []
    if accepted:
        index = write_reclaimed_shard(tar_path, parquet_path, accepted, volume_root=volume_root,
                                      extraction_config=extraction_config)
    hours = sum(r["duration_s"] for r, _, _ in accepted) / 3600
    report = {"shard": name, "pass1_rows": len(pass1_rows), "candidates": len(candidates),
              "accepted": len(accepted), "hours": round(hours, 6),
              "reasons": dict(sorted((k, v) for k, v in counts.items() if v))}
    if accepted:
        report.update(rows=len(accepted), path=str(parquet_path), tar=str(tar_path),
                      size_mb=round(parquet_path.stat().st_size / 1024**2, 3))
    return index, report


def _read_keys(path: Path) -> set[str]:
    with open(path) as f:
        return {line.rstrip("\n") for line in f if line.strip()}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(tmp, path)


def checkpoint_identity(path: str) -> dict:
    stat = Path(path).stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def finish_run(paths: dict[str, Path], results: list[dict], *, base_manifest: str | Path, **metadata) -> dict:
    """Teacher index + targets manifest, reclaimed index, overlay, summary. Overlay only when all ran."""
    from v2_teacher_extract import write_targets_manifest
    merge_reclaimed_into_manifest_overlay = _reclaim_lib().merge_reclaimed_into_manifest_overlay
    targets = paths["targets"]
    failed = [r for r in results if "error" in r]
    written = [r for r in results if r.get("path")]
    manifest = write_targets_manifest(targets, written + failed, schema_note="tlog as-said reclaimed",
                                      **metadata)
    index_path = targets / "reclaimed-entries.jsonl"
    tmp = index_path.with_name(index_path.name + ".tmp")
    with open(tmp, "w") as out:
        for r in sorted(written, key=lambda r: r["shard"]):
            with open(targets / "entries" / f"{r['shard']}.jsonl") as src:
                out.write(src.read())
    os.replace(tmp, index_path)
    overlay = None
    if not failed:
        overlay = merge_reclaimed_into_manifest_overlay(
            base_manifest, index_path, paths["overlay"], dedup_audio_hashes=True,
        )
    reasons: Counter = Counter()
    for r in results:
        reasons.update(r.get("reasons", {}))
    summary = {"shards": len(results), "shards_failed": len(failed), "shards_with_output": len(written),
               "pass1_rows": sum(r.get("pass1_rows", 0) for r in results),
               "candidates": sum(r.get("candidates", 0) for r in results),
               "accepted": sum(r.get("accepted", 0) for r in results),
               "hours": round(sum(r.get("hours", 0) for r in results), 4),
               "reasons": dict(sorted(reasons.items())), "overlay": str(paths["overlay"]) if overlay else None,
               "targets_manifest_rows": manifest["total_rows"], **metadata}
    _write_json(targets / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Modal jobs
# ---------------------------------------------------------------------------

if modal is not None:
    @app.cls(gpu=["H100", "A100-80GB", "L40S"], cpu=8, memory=32768, volumes=VOLUMES, secrets=[hf_secret],
             timeout=3 * 60 * 60, max_containers=16)
    class Reclaimer:
        t1_ckpt: str = modal.parameter()
        t2_ckpt: str = modal.parameter()
        pca_dir: str = modal.parameter(default="")
        hidden_layers: str = modal.parameter(default="12")

        @modal.enter()
        def load(self):
            import torch
            from v2_teacher_model import HiddenStateProjector
            load_firewall = _reclaim_lib().load_firewall
            for vol in (data_vol, teacher_vol, tlog_vol, student_vol):
                vol.reload()
            self.device = torch.device("cuda")
            layers = tuple(int(x) for x in self.hidden_layers.split(",") if x.strip())
            self.teachers = (load_teacher(self.t1_ckpt, self.device, distill_layers=layers),
                             load_teacher(self.t2_ckpt, self.device))
            self.projectors = {layer: HiddenStateProjector.load_npz(Path(self.pca_dir) / f"pca_l{layer}.npz")
                               for layer in layers} if self.pca_dir else None
            self.blocklist = load_firewall()
            self.blocked = set(self.blocklist["pcm_sha256"])
            if Path(HOLDOUT_HASHES).exists():
                self.blocked |= set(json.loads(Path(HOLDOUT_HASHES).read_text())["pcm_sha256"])
            self.keys: dict[str, set[str]] = {}

        @modal.method()
        def reclaim_shard(self, name: str, cfg: dict) -> dict:
            import pyarrow.parquet as pq
            from huggingface_hub import hf_hub_download
            lib = _reclaim_lib()
            TLOG_REPO, TLOG_REVISION, ReclaimThresholds = lib.TLOG_REPO, lib.TLOG_REVISION, lib.ReclaimThresholds
            paths = {k: Path(v) for k, v in cfg["paths"].items()}
            report_path = paths["targets"] / "reports" / f"{name}.json"
            if report_path.exists() and not cfg.get("overwrite"):
                prior = json.loads(report_path.read_text())
                if prior.get("config") != cfg["extraction_config"]:
                    raise ValueError(f"{report_path} came from another config; pass overwrite")
                return {**prior, "skipped": True}
            if cfg["keys_path"] not in self.keys:
                self.keys = {cfg["keys_path"]: _read_keys(Path(cfg["keys_path"]))}
            pass1 = pq.read_table(f"{PASS1_DIR}/{name}.parquet", columns=PASS1_COLUMNS).to_pylist()
            rel = f"data/{name}.parquet"
            try:
                local = hf_hub_download(TLOG_REPO, rel, revision=TLOG_REVISION, repo_type="dataset",
                                        local_files_only=True)
            except Exception:
                local = hf_hub_download(TLOG_REPO, rel, revision=TLOG_REVISION, repo_type="dataset")

            def audio_rows():
                idx = 0
                for batch in pq.ParquetFile(local).iter_batches(batch_size=8, columns=["audio"]):
                    for audio in batch.column(0).to_pylist():
                        yield idx, audio
                        idx += 1

            t0 = time.time()
            index, report = reclaim_shard_rows(
                name, pass1, audio_rows(), self.teachers, ingested=self.keys[cfg["keys_path"]],
                blocklist=self.blocklist, blocked_hashes=self.blocked,
                tar_path=paths["shards"] / f"{name}.tar",
                parquet_path=paths["targets"] / "phone_crowd/tlog_reclaimed_v3" / f"{name}.parquet",
                volume_root="/data", device=self.device, thresholds=ReclaimThresholds(**cfg["thresholds"]),
                w1=cfg["w1"], w2=cfg["w2"], temp1=cfg["temp1"], temp2=cfg["temp2"],
                projectors=self.projectors, limit_rows=int(cfg.get("limit_rows") or 0),
                extraction_config=cfg["extraction_config"])
            entries = paths["targets"] / "entries" / f"{name}.jsonl"
            entries.parent.mkdir(parents=True, exist_ok=True)
            tmp = entries.with_name(entries.name + ".tmp")
            tmp.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in index))
            os.replace(tmp, entries)
            report.update(elapsed_s=round(time.time() - t0, 1), config=cfg["extraction_config"])
            _write_json(report_path, report)  # written last: the shard's completion marker
            data_vol.commit()
            print(json.dumps({k: v for k, v in report.items() if k != "config"}), flush=True)
            return report

    @app.function(volumes=VOLUMES, cpu=4, memory=32768, timeout=24 * 60 * 60)
    def reclaim_all(t1_ckpt: str, t2_ckpt: str, pca_dir: str = "", hidden_layers: str = "12",
                    shards: str = "", limit_shards: int = 0, limit_rows: int = 0, smoke: bool = False,
                    overwrite: bool = False, w1: float = 0.55, w2: float = 0.45,
                    temp1: float = 1.0, temp2: float = 1.0) -> dict:
        lib = _reclaim_lib()
        TLOG_REVISION, ReclaimThresholds, load_ingested_keys = lib.TLOG_REVISION, lib.ReclaimThresholds, lib.load_ingested_keys
        for vol in (data_vol, teacher_vol, tlog_vol, student_vol):
            vol.reload()
        paths = output_paths(smoke)
        names = [s.strip() for s in shards.split(",") if s.strip()] or sorted(
            p.stem for p in Path(PASS1_DIR).glob("*.parquet"))
        if limit_shards:
            names = names[:limit_shards]
        if not names:
            raise RuntimeError(f"No pass1 shards under {PASS1_DIR}")
        keys_path = paths["targets"] / "ingested-keys.txt"
        keys = load_ingested_keys(BASE_MANIFEST, TLOG_CLEAN)
        keys_path.parent.mkdir(parents=True, exist_ok=True)
        keys_path.with_suffix(".tmp").write_text("".join(k + "\n" for k in sorted(keys)))
        os.replace(keys_path.with_suffix(".tmp"), keys_path)
        data_vol.commit()
        thresholds = asdict(ReclaimThresholds())
        pca_sha = ({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(Path(pca_dir).glob("pca_l*.npz"))} if pca_dir else {})
        extraction_config = {"version": "v3-tlog-reclaim/1", "t1": checkpoint_identity(t1_ckpt),
                             "t2": checkpoint_identity(t2_ckpt), "w1": w1, "w2": w2, "temp1": temp1,
                             "temp2": temp2, "thresholds": thresholds, "pca_sha256": pca_sha,
                             "hidden_layers": hidden_layers if pca_dir else "", "tlog_revision": TLOG_REVISION,
                             "limit_rows": limit_rows}
        cfg = {"paths": {k: str(v) for k, v in paths.items()}, "keys_path": str(keys_path),
               "thresholds": thresholds, "w1": w1, "w2": w2, "temp1": temp1, "temp2": temp2,
               "limit_rows": limit_rows, "overwrite": overwrite, "extraction_config": extraction_config}
        worker = Reclaimer(t1_ckpt=t1_ckpt, t2_ckpt=t2_ckpt, pca_dir=pca_dir, hidden_layers=hidden_layers)
        results = []
        for name, res in zip(names, worker.reclaim_shard.starmap([(n, cfg) for n in names],
                                                                 return_exceptions=True,
                                                                 wrap_returned_exceptions=False)):
            results.append(res if isinstance(res, dict) else {"shard": name, "error": repr(res)[:500]})
        data_vol.reload()
        summary = finish_run(paths, results, base_manifest=BASE_MANIFEST,
                             t1_ckpt=t1_ckpt, t2_ckpt=t2_ckpt, smoke=smoke, extraction_config=extraction_config)
        data_vol.commit()
        print(json.dumps(summary, indent=2), flush=True)
        if summary["shards_failed"]:
            raise RuntimeError(f"{summary['shards_failed']} shards failed; rerun to resume")
        return summary

    @app.local_entrypoint()
    def modal_main(t1_ckpt: str = "", t2_ckpt: str = "", pca_dir: str = "", hidden_layers: str = "12",
                   smoke_shard: str = "", limit_shards: int = 0, overwrite: bool = False, dry_run: bool = False,
                   w1: float = 0.55, w2: float = 0.45, temp1: float = 1.0, temp2: float = 1.0):
        if dry_run:
            print_dry_run()
            return
        if not t1_ckpt or not t2_ckpt:
            raise SystemExit("--t1-ckpt and --t2-ckpt are both required: reclaiming needs two teachers")
        print(json.dumps(reclaim_all.remote(
            t1_ckpt=t1_ckpt, t2_ckpt=t2_ckpt, pca_dir=pca_dir, hidden_layers=hidden_layers,
            shards=smoke_shard, limit_shards=limit_shards, limit_rows=SMOKE_ROWS if smoke_shard else 0,
            smoke=bool(smoke_shard), overwrite=overwrite, w1=w1, w2=w2, temp1=temp1, temp2=temp2), indent=2))


# ---------------------------------------------------------------------------
# Dry run and local smoke
# ---------------------------------------------------------------------------

def print_dry_run() -> None:
    import importlib.util
    lib = _reclaim_lib()
    SOURCE, TARGET_KIND, TLOG_REPO, TLOG_REVISION, ReclaimThresholds = (
        lib.SOURCE, lib.TARGET_KIND, lib.TLOG_REPO, lib.TLOG_REVISION, lib.ReclaimThresholds
    )
    plan = {
        "mode": "dry-run", "app": "tilawa-v3-tlog-reclaim", "source": SOURCE, "target_kind": TARGET_KIND,
        "tlog": {"repo": TLOG_REPO, "revision": TLOG_REVISION, "pass1": f"{PASS1_DIR}/<shard>.parquet",
                 "expected_input_clips": EXPECTED_INPUT},
        "thresholds": asdict(ReclaimThresholds()),
        "ensemble_defaults": {"w1": 0.55, "w2": 0.45, "temp1": 1.0, "temp2": 1.0},
        "teacher_loader": ("v3_teacher_ensemble.load_any_teacher" if importlib.util.find_spec("v3_teacher_ensemble")
                           else "v2_teacher_extract.load_teacher_from_checkpoint (fallback)"),
        "volumes": ["tilawa-v2-data", "tilawa-v2-teacher", "tilawa-tlog", "tilawa-hf-cache", "tilawa-student"],
        "firewall": ["tools/bench_v2_blocklist.json (gold-per-v1 tlog keys, held-out speakers, qdat hashes)",
                     f"dedup: {BASE_MANIFEST} UIDs + audio hashes, {TLOG_CLEAN} clean-match keys"],
        "outputs": {k: str(v) for k, v in output_paths().items()},
        "smoke_outputs": {k: str(v) for k, v in output_paths(smoke=True).items()},
        "base_manifest_untouched": BASE_MANIFEST,
    }
    print(json.dumps(plan, indent=2))


def build_tiny_teacher(seed: int, *, copy_from=None, noise: float = 0.0):
    """CPU teacher for smoke tests; heads biased so clips read as confident speech."""
    import torch
    from transformers import Wav2Vec2BertConfig
    from v2_teacher_model import SuperTeacherConfig, SuperTeacherModel
    torch.manual_seed(seed)
    bcfg = Wav2Vec2BertConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
                              conv_depthwise_kernel_size=7, feature_projection_input_dim=160)
    model = SuperTeacherModel.from_backbone_config(bcfg, SuperTeacherConfig(distill_layers=(2,)))
    with torch.no_grad():
        if copy_from is not None:
            model.load_state_dict(copy_from.state_dict())
            for p in model.parameters():
                p.add_(noise * torch.randn_like(p))
        model.speech_state_head.weight.zero_()
        model.speech_state_head.bias.copy_(torch.tensor([-6.0, 6.0, -6.0]))
        model.conf_head.weight.zero_()
        model.conf_head.bias.fill_(6.0)
    return model.eval()


def run_local_smoke() -> dict:
    import numpy as np
    import torch
    from v2_teacher_model import unpack_teacher_targets
    from v2_training_data import TeacherTargetIndex, full_record, iter_manifest_entries, iter_shard_rows, read_wave
    lib = _reclaim_lib()
    TARGET_KIND, flac_bytes, load_firewall, load_ingested_keys, pcm_sha256, reclaimed_uid = (
        lib.TARGET_KIND, lib.flac_bytes, lib.load_firewall, lib.load_ingested_keys, lib.pcm_sha256, lib.reclaimed_uid
    )

    device = torch.device("cpu")
    t1 = build_tiny_teacher(0)
    agree = build_tiny_teacher(1, copy_from=t1, noise=1e-6)
    disagree = build_tiny_teacher(2)
    fe = default_feature_extractor()
    blocklist = load_firewall()
    gold_shard, gold_row = sorted(k for k in blocklist["uids"] if k.startswith("unclean-"))[0].rsplit(":", 1)

    rng = np.random.default_rng(0)
    waves = [(rng.standard_normal(int(d * SR)) * 0.1).astype(np.float32) for d in (1.6, 2.2, 3.0, 1.2, 2.5)]
    name = "unclean-99999-of-00332"

    def row(i, **kw):
        return {"shard": name, "row": i, "status": "ok", "duration_s": len(waves[i % 5]) / SR,
                "hyp": "abc", "rec_id": f"spk{i}", **kw}

    pass1 = [row(0), row(1), row(2), row(3),
             row(4, shard=gold_shard, row=int(gold_row)),       # gold-per-v1 firewall
             row(5, duration_s=0.4),                             # too short
             row(6, status="decode_failed"), row(7, hyp=""),    # pass1 failures
             row(8)]                                             # already-ingested clean-match key
    # Rows 0..3 have audio; row 3's audio is already in corpus-v2 (audio-hash dedup).
    audio = [(i, {"bytes": flac_bytes(waves[i])}) for i in range(4)]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base = root / "manifests/corpus-v2.json"
        base.parent.mkdir(parents=True)
        base_tar = root / "shards/phone_crowd/tarteel-ai--tlog/shard-0000.tar"
        base_tar.parent.mkdir(parents=True)
        base_tar.touch()
        base.write_text(json.dumps({"schema": "tilawa-corpus-v2/1", "entries": [
            {"uid": "a" * 64, "source": "tarteel-ai/tlog", "bucket": "phone_crowd", "duration_s": 2.0,
             "audio_sha256": "b" * 64, "original_audio_sha256": pcm_sha256(waves[3]),
             "tar": str(base_tar.relative_to(root))}]}))
        clean = root / "manifest-s1.jsonl"
        clean.write_text(json.dumps({"bucket": "clean-match", "shard": name, "row": 8, "per": 0.0,
                                     "meanConf": 0.9, "ref": "x", "cluster": 0}) + "\n")
        ingested = load_ingested_keys(base, clean)
        paths = output_paths(root=root)
        reports, indexes = [], []
        for label, second in (("agree", agree), ("disagree", disagree)):
            shard_name = f"{name}-{label}"
            parquet = paths["targets"] / "phone_crowd/tlog_reclaimed_v3" / f"{shard_name}.parquet"
            index, report = reclaim_shard_rows(
                shard_name, pass1, iter(audio), ((t1, fe), (second, fe)), ingested=ingested,
                blocklist=blocklist, blocked_hashes=blocklist["pcm_sha256"],
                tar_path=paths["shards"] / f"{shard_name}.tar", parquet_path=parquet, volume_root=root,
                device=device, extraction_config={"version": "smoke"})
            reports.append(report)
            indexes.append(index)
            entries = paths["targets"] / "entries" / f"{shard_name}.jsonl"
            entries.parent.mkdir(parents=True, exist_ok=True)
            entries.write_text("".join(json.dumps(e) + "\n" for e in index))
        agree_report, disagree_report = reports
        assert agree_report["accepted"] == 3, agree_report
        assert disagree_report["accepted"] == 0, disagree_report
        reasons = agree_report["reasons"]
        assert reasons["row:gold_tlog_row"] == 1 and reasons["row:too_short"] == 1
        assert reasons["row:decode_failed"] == 1 and reasons["row:empty"] == 1
        assert reasons["row:already_ingested"] == 1 and reasons["clip:duplicate_audio"] == 1
        assert all(k.startswith(("clip:inter_teacher", "row:", "clip:duplicate"))
                   for k in disagree_report["reasons"]), disagree_report

        tar_rows = list(iter_shard_rows(agree_report["tar"]))
        assert [r["uid"] for r in tar_rows] == [reclaimed_uid(name, i) for i in range(3)]
        assert all(r["target_kind"] == TARGET_KIND and r["aux"] is None and r["surah"] is None for r in tar_rows)
        assert all(len(read_wave(r)) == len(waves[i]) for i, r in enumerate(tar_rows))

        summary = finish_run(paths, reports, base_manifest=base)
        lookup = TeacherTargetIndex(paths["targets"])
        assert len(lookup) == 3 and summary["accepted"] == 3
        import pyarrow.parquet as pq
        rec = pq.read_table(agree_report["path"]).to_pylist()[0]
        unpacked = unpack_teacher_targets(rec)
        assert unpacked["log_probs_40ms"].shape[1] == 38 and "speech_state_p_20ms" in unpacked
        assert rec["teacher_ids"] == tar_rows[0]["ref_v3_ids"]

        overlay = json.loads(paths["overlay"].read_text())
        merged = list(iter_manifest_entries(paths["overlay"]))
        reclaimed = [e for e in merged if e.get("target_kind") == TARGET_KIND]
        assert len(merged) == 4 and len(reclaimed) == 3
        assert full_record(reclaimed[0])["ref_v3_ids"] == tar_rows[0]["ref_v3_ids"]
        result = {"mode": "local-smoke", "agree": agree_report, "disagree": disagree_report,
                  "overlay": {k: overlay[k] for k in ("schema", "utterances", "reclaimed", "verification")},
                  "teacher_index_rows": len(lookup), "log_probs_shape": list(unpacked["log_probs_40ms"].shape),
                  "word_cuts_ms": tar_rows[0]["word_cuts_ms"]}
    print(json.dumps(result, indent=2, default=str))
    return result


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Tilawa v3 tlog as-said reclamation")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print_dry_run()
    elif args.local_smoke:
        run_local_smoke()
    else:
        parser.print_help()


if __name__ == "__main__":
    _cli()
