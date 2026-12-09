"""Phase 1.2: Parallel Multi-GPU Super-Teacher Extraction Pipeline on Modal.

Runs the trained 600M `facebook/w2v-bert-2.0` Multi-Head Super-Teacher across the tar shards
indexed by `/data/manifests/corpus-v2.json` (or an explicit tar/parquet directory) and exports compact,
streaming-friendly distillation targets to `tilawa-v2-data:/teacher-targets/<tag>/`:

  1. Full-distribution fp16 `log_probs` (`[T_40, 38]` — ZERO top-5 truncation! 76 B/frame)
  2. Compact fp16 intermediate hidden states (`[T_40, D_proj]` @ 40 ms, default layer 12 PCA-256 =
     512 B/frame -> 230.4 GB for 5,000h; configurable layers e.g. `12` or `12,24` & dim `128/256/512/0`)
  3. 20 ms auxiliary soft targets (`timing` aligned IDs + top-4 soft probs or full fp16, `gem_p1`,
     `boundary_p`, `conf_p`, and optional `tafkheem`/`ghunna`/`qalqalah`/`speech_state` uint8 soft probs)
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

    # Stage 2 learner targets (teacher as-said IDs for the acoustic pseudo-label learner clips)
    modal run modal/v2_teacher_extract.py::extract_learner_shards
"""


import argparse
from functools import lru_cache
import hashlib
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
from v2_training_data import read_wave, iter_shard_rows, iter_manifest_entries
MAX_BATCH_SECONDS = 120.0
# Attention grows quadratically. Long clips run alone and batches stay within
# the attention footprint of four 30-second clips; never truncate a target.
MAX_CLIP_SECONDS = 120.0
DEFAULT_HIDDEN_LAYERS = "12"
DEFAULT_HIDDEN_DIM = 256
DEFAULT_PCA_FRAMES = 100_000
DEFAULT_TIMING_TOPK = 4
# Learner sources whose corpus targets are boundaryless acoustic pseudo labels (Phase 3.1b).
DEFAULT_LEARNER_SOURCES = ("help/v1", "field-dev-v2", "sobolev210/quran-recitation-errors",
                           "azizbekphd/ikhlas_recitations", "obadx/qdat")
BLOCKLIST_PATH = next((p for p in (_THIS_FILE.parent.parent / "tools/bench_v2_blocklist.json",
                                   Path("/root/tools/bench_v2_blocklist.json")) if p.exists()),
                      Path("/root/tools/bench_v2_blocklist.json"))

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
        .add_local_file(str(_ROOT / "tools/bench_v2_blocklist.json"), "/root/tools/bench_v2_blocklist.json")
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
    from v2_teacher_model import BLANK_ID, VOCAB_SIZE, encode_ref_v3_compact

    if raw is None:
        return []
    if isinstance(raw, str):
        return encode_ref_v3_compact(raw)
    ids = [int(x) for x in raw if int(x) != BLANK_ID]
    if any(i < 1 or i >= VOCAB_SIZE for i in ids):
        raise ValueError("Expected atomic ref-v3 labels (1..37), received legacy/invalid IDs")
    return ids


def build_duration_batches(durations_s: list[float], max_batch_s: float = MAX_BATCH_SECONDS) -> list[list[int]]:
    order = sorted(range(len(durations_s)), key=lambda i: durations_s[i])
    out: list[list[int]] = []
    cur: list[int] = []
    longest = 0.0
    for idx in order:
        d = durations_s[idx]
        longest2 = max(longest, d)
        if d <= 0 or d > MAX_CLIP_SECONDS:
            raise ValueError(f"Clip duration {d}s outside (0, {MAX_CLIP_SECONDS}]s; resegment before extraction")
        if cur and (longest2 * (len(cur) + 1) > max_batch_s or
                    longest2**2 * (len(cur) + 1) > max_batch_s * 30):
            out.append(cur)
            cur, longest2 = [], d
        cur.append(idx)
        longest = longest2
    if cur:
        out.append(cur)
    return out


def teacher_batches(model, feature_extractor, waves, *, device, max_batch_s=MAX_BATCH_SECONDS, uids=None):
    """One memory policy for both PCA and export, including allocation retries."""
    import torch
    durations = [len(wave) / SR for wave in waves]
    pending = list(reversed(build_duration_batches(durations, max_batch_s)))
    while pending:
        indices = pending.pop()
        enc = feats = mask = None
        try:
            enc = feature_extractor([waves[i] for i in indices], sampling_rate=SR,
                                    return_tensors="pt", padding=True)
            feats = enc["input_features"].to(device, non_blocking=True)
            mask = enc["attention_mask"].to(device, non_blocking=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(feats, mask, return_hidden_states=True, apply_spec_aug=False)
        except torch.cuda.OutOfMemoryError:
            enc = feats = mask = None
            torch.cuda.empty_cache()
            if len(indices) == 1:
                i = indices[0]
                uid = uids[i] if uids is not None else i
                raise RuntimeError(f"Teacher OOM for UID {uid}, {durations[i]:.1f}s; resegment clip") from None
            mid = len(indices) // 2
            pending.extend([indices[mid:], indices[:mid]])
            continue
        yield indices, out
        # Release the generator's references before allocating the next batch.
        del out, enc, feats, mask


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
    align_pseudo_to_teacher: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Super-Teacher inference on a shard's rows and produce packed distillation records.

    With `align_pseudo_to_teacher`, acoustic pseudo-label rows are aligned to the teacher's own
    greedy as-said IDs (word boundaries included); rows where the teacher hears nothing are dropped.
    """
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
    out_rows: list[dict[str, Any] | None] = [None] * len(rows)
    per_pairs: list[tuple[list[int], list[int]]] = []

    with torch.no_grad():
        for b_indices, out in teacher_batches(model, feature_extractor, waves, device=device,
                max_batch_s=max_batch_s, uids=[row.get("uid") for row in rows]):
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
            ss_b = out["speech_state_logits"].float().cpu() if "speech_state_logits" in out else None
            hid_b = {layer: h.float().cpu() for layer, h in out["hidden_40ms"].items()}
            # Do not keep the last batch's activations live during the next forward.
            del out

            for local_i, row_i in enumerate(b_indices):
                row = rows[row_i]
                t40 = int(l40_b[local_i])
                t20 = int(l20_b[local_i])

                lp40 = lp40_b[local_i, :t40]
                tlp20 = tlp20_b[local_i, :t20]
                teacher_ids = ctc_greedy_decode(lp40.argmax(dim=-1))

                pseudo = row.get("target_kind") == "acoustic_pseudo_label"
                if pseudo and align_pseudo_to_teacher and not teacher_ids:
                    continue
                ref_ids = [] if pseudo else _normalize_ref_ids(row.get("ref_v3_ids"))
                align_ids = teacher_ids if pseudo and align_pseudo_to_teacher else ref_ids
                word_cuts, timing_aligned, u_per = [], None, -1.0
                if align_ids:
                    aln = ctc_viterbi_align(lp40, align_ids, T_20=t20)
                    word_cuts = extract_word_cuts_ms(align_ids, aln)
                    # Build aligned non-spiky 20 ms hard phone occupancy IDs
                    timing_aligned = np.full(t20, BLANK_ID, dtype=np.uint8)
                    for k, (s20, e20) in enumerate(aln.token_spans_20ms):
                        timing_aligned[s20:e20] = int(align_ids[k])
                if ref_ids:
                    u_per = edit_distance(teacher_ids, ref_ids) / max(1, len(ref_ids))
                    per_pairs.append((teacher_ids, ref_ids))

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
                    speech_state_logits_20ms=ss_b[local_i, :t20] if ss_b is not None else None,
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


@lru_cache(maxsize=8)
def _corpus_shards(shards_root: str | Path) -> tuple[Path, tuple[str, ...]]:
    root = Path(shards_root)
    if root.is_file():
        paths = sorted({str(row.get("tar_path") or row.get("shard_path"))
                        for row in iter_manifest_entries(root) if row.get("tar_path") or row.get("shard_path")})
        if not paths:
            raise ValueError("Corpus manifest has no indexed shards")
        root = Path(os.path.commonpath([str(Path(p).parent) for p in paths]))
        root = next((p for p in (root, *root.parents) if p.name == "shards"), root)
        shards = tuple(str(Path(p).relative_to(root)) for p in paths)
    else:
        shards = tuple(sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.suffix in (".tar", ".parquet")))
    if len({str(Path(s).with_suffix(".parquet")) for s in shards}) != len(shards):
        raise ValueError("Tar/parquet shard output collision")
    return root, shards


def corpus_shards_root(shards_root: str | Path) -> Path:
    root = Path(shards_root)
    return _corpus_shards(shards_root)[0] if root.is_file() else root


def discover_shards(shards_root: str | Path) -> list[str]:
    return list(_corpus_shards(shards_root)[1])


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
        # Reservoir sampling keeps PCA metadata bounded even for large shards.
        rows, eligible = [], 0
        for row in iter_shard_rows(root / rel):
            if row.get("target_kind") == "acoustic_pseudo_label":
                continue
            eligible += 1
            if len(rows) < 64:
                rows.append(row)
            else:
                index = rng.randrange(eligible)
                if index < 64:
                    rows[index] = row
        rng.shuffle(rows)
        # Decode only a bounded duration window, not 64 potentially minute-long clips.
        selected, seconds = [], 0.
        for row in rows[:64]:
            wave = decode_audio_row(row)
            if wave is not None:
                selected.append(wave)
                seconds += len(wave) / SR
                if seconds >= MAX_BATCH_SECONDS:
                    break
        waves = selected
        waves = [wave for wave in waves if wave is not None and len(wave) >= .4 * SR]
        for indices, out in teacher_batches(model, feature_extractor, waves, device=device):
            for batch_index, length in enumerate(out["lengths_40ms"].cpu().tolist()):
                n = min(int(length), pca_frames-collected)
                for layer in layers:
                    acc[layer].update(out["hidden_40ms"][layer][batch_index, :n].float().cpu().numpy())
                collected += n
                if collected >= pca_frames:
                    break
            del out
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
                          timing_topk=DEFAULT_TIMING_TOPK, full_timing_fp16=False, extraction_config=None,
                          learner_uids=None):
    """Export one shard's targets. With `learner_uids`, export only those acoustic pseudo-label
    rows, aligned to the teacher's own as-said IDs; every other row already has primary targets."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".parquet.tmp")
    learner = learner_uids is not None
    rows, waves, seen, uids = [], [], set(), []
    seconds, hours, count, skipped, invalid_audio = 0., 0., 0, 0, 0
    not_selected, empty_teacher = 0, 0
    writer = None
    def flush():
        nonlocal writer, hours, count, empty_teacher
        packed, stats = run_extraction_on_rows(model, feature_extractor, rows, waves, device=device,
            projectors=projectors, timing_topk=timing_topk, full_timing_fp16=full_timing_fp16,
            align_pseudo_to_teacher=learner)
        empty_teacher += len(rows) - len(packed)
        if not packed:
            return
        # Explicit list types keep an all-empty teacher_ids batch from
        # inferring null types and breaking the next streaming batch.
        table = pa.Table.from_pylist(packed)
        for name in ("teacher_ids",):
            idx = table.schema.get_field_index(name)
            if idx >= 0:
                table = table.set_column(idx, name, table.column(name).cast(pa.list_(pa.int64())))
        if writer is None:
            # Binary min/max statistics would duplicate whole target blobs in
            # every single-row footer. Dictionaries cannot help singleton rows.
            writer = pq.ParquetWriter(tmp, table.schema, compression="zstd", compression_level=3,
                                      write_statistics=False, use_dictionary=False)
        writer.write_table(table, row_group_size=1)
        uids.extend(row["uid"] for row in packed)
        count += stats["rows"]
        kept = {row["uid"] for row in packed}
        hours += sum(len(w) / SR for row, w in zip(rows, waves) if str(row["uid"]) in kept) / 3600
    try:
        for row in iter_shard_rows(src):
            if row["uid"] in seen:
                raise ValueError("Duplicate corpus shard UID")
            seen.add(row["uid"])
            pseudo = row.get("target_kind") == "acoustic_pseudo_label"
            if learner:
                if not pseudo or str(row["uid"]) not in learner_uids:
                    not_selected += 1
                    continue
            elif pseudo:
                skipped += 1
                continue
            else:
                # Validate before expensive inference; no silent legacy alignment.
                _normalize_ref_ids(row.get("ref_v3_ids"))
            wave = decode_audio_row(row)
            if wave is None or len(wave) < .2 * SR:
                invalid_audio += 1
                continue
            duration = len(wave) / SR
            build_duration_batches([duration])
            if rows and (seconds + duration > MAX_BATCH_SECONDS or len(rows) >= 128):
                flush()
                rows, waves, seconds = [], [], 0.
            rows.append(row)
            waves.append(wave)
            seconds += duration
        if rows:
            flush()
        if writer is None:
            writer = pq.ParquetWriter(tmp, pa.schema([("uid", pa.string()), ("duration_s", pa.float64())]))
        stats = {"rows": count, "hours": hours, "skipped_pseudo_labels": skipped, "invalid_audio": invalid_audio}
        if learner:
            stats.update(not_selected=not_selected, skipped_empty_teacher=empty_teacher)
        writer.add_key_value_metadata({"tilawa_stats": json.dumps(stats),
                                       "tilawa_config": json.dumps(extraction_config, sort_keys=True),
                                       "tilawa_uids": json.dumps(uids, separators=(",", ":"))})
        writer.close()
        writer = None
        os.replace(tmp, dst)
    finally:
        if writer is not None:
            writer.close()
        tmp.unlink(missing_ok=True)
    return {**stats, "path": str(dst), "size_mb": round(dst.stat().st_size / 1024**2, 2)}


def checkpoint_identity(path):
    path = Path(path)
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def resume_shard_stats(path, extraction_config):
    """Footer-only validation; reject mixing checkpoints, formats, or PCA bases."""
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as pf:
        metadata = pf.metadata.metadata or {}
        if json.loads(metadata.get(b"tilawa_config", b"null")) != extraction_config or b"tilawa_stats" not in metadata:
            raise ValueError(f"Incompatible existing targets at {path}; use a new tag or overwrite all shards")
        stats = json.loads(metadata[b"tilawa_stats"])
        if pf.metadata.num_rows != stats["rows"]:
            raise ValueError(f"Incomplete teacher shard {path}")
    return {**stats, "path": str(path), "size_mb": round(Path(path).stat().st_size / 1024**2, 2)}


def reusable_pca(out_dir, config, *, overwrite=False):
    out_dir = Path(out_dir)
    saved = out_dir / "pca.json"
    if saved.exists() and not overwrite:
        prior = json.loads(saved.read_text())
        if prior["config"] != config:
            raise ValueError("Existing PCA configuration differs; use a new tag or overwrite all shards")
        for layer in config["layers"]:
            basis = out_dir / f"pca_l{layer}.npz"
            if hashlib.sha256(basis.read_bytes()).hexdigest() != prior["basis_sha256"][str(layer)]:
                raise ValueError(f"PCA basis changed: {basis}")
        return prior
    if not overwrite and any(out_dir.rglob("*.parquet")):
        raise ValueError("Existing targets have no reusable PCA metadata; use a new tag or overwrite all shards")
    return None


def write_targets_manifest(out_dir, results, **metadata):
    from v2_training_data import write_teacher_index
    if all("error" not in r for r in results):
        write_teacher_index(out_dir, [Path(r["path"]) for r in results])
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


def learner_shard_uids(manifest_path, learner_sources=DEFAULT_LEARNER_SOURCES, blocklist_path=BLOCKLIST_PATH):
    """`{relative shard: allowed UIDs}` for the learner sources, minus holdout splits and blocklisted clips."""
    from v2_training_data import FORBIDDEN_DEV, is_blocked_entry, load_blocklist_sets
    if not Path(blocklist_path).exists():
        raise FileNotFoundError(f"Missing blocklist {blocklist_path}")
    blocklist = load_blocklist_sets(blocklist_path)
    root = corpus_shards_root(manifest_path)
    sources = set(learner_sources)
    plan: dict[str, set[str]] = {}
    for row in iter_manifest_entries(manifest_path):
        if row.get("source") not in sources:
            continue
        split = str(row.get("split") or "train").strip().lower().replace("_", "-")
        if split in FORBIDDEN_DEV or is_blocked_entry(row, blocklist):
            continue
        shard = str(Path(row.get("tar_path") or row["shard_path"]).relative_to(root))
        plan.setdefault(shard, set()).add(str(row["uid"]))
    return dict(sorted(plan.items()))


def extract_learner_targets(model, feature_extractor, manifest_path, out_dir, *, device, projectors=None,
                            learner_sources=DEFAULT_LEARNER_SOURCES, blocklist_path=BLOCKLIST_PATH,
                            timing_topk=DEFAULT_TIMING_TOPK, full_timing_fp16=False,
                            extraction_config=None, overwrite=False, **manifest_metadata):
    """Export learner targets (parquet per shard, UID index, manifest) into their own directory."""
    plan = learner_shard_uids(manifest_path, learner_sources, blocklist_path)
    if not plan:
        raise RuntimeError(f"No learner rows for {sorted(learner_sources)} in {manifest_path}")
    root, out_dir = corpus_shards_root(manifest_path), Path(out_dir)
    results = []
    for rel, uids in plan.items():
        dst = out_dir / Path(rel).with_suffix(".parquet")
        if dst.exists() and not overwrite:
            results.append({"shard": rel, "skipped": True, **resume_shard_stats(dst, extraction_config)})
            continue
        t0 = time.time()
        stats = extract_shard_targets(model, feature_extractor, root / rel, dst, device=device,
            projectors=projectors, timing_topk=timing_topk, full_timing_fp16=full_timing_fp16,
            extraction_config=extraction_config, learner_uids=uids)
        results.append({"shard": rel, "elapsed_s": round(time.time() - t0, 1), **stats})
        print(json.dumps(results[-1]), flush=True)
    return write_targets_manifest(out_dir, results, learner_sources=sorted(learner_sources),
                                  pseudo_label_targets="teacher_greedy_as_said", timing_topk=timing_topk,
                                  full_timing_fp16=full_timing_fp16, **manifest_metadata)


# ---------------------------------------------------------------------------
# Modal Remote Jobs: Stage 1 (PCA Basis Fit) & Stage 2 (Parallel Shard Export)
# ---------------------------------------------------------------------------

if modal is not None:
    @app.function(
        gpu=["H100", "L40S", "A100-80GB"],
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
        shards_root: str = "/data/manifests/corpus-v2.json",
        seed: int = 42,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Fit incremental PCA projection basis on stratified 40 ms hidden frames and save to `/data/teacher-targets/<tag>/`."""
        import torch
        from transformers import SeamlessM4TFeatureExtractor

        data_vol.reload()
        teacher_vol.reload()
        _corpus_shards.cache_clear()
        layers = parse_layer_list(hidden_layers)
        out_dir = Path(f"/data/teacher-targets/{tag}")
        out_dir.mkdir(parents=True, exist_ok=True)

        if hidden_dim <= 0:
            return {"tag": tag, "hidden_dim": 0, "skipped_pca": True, "layers": list(layers)}

        config = {"ckpt": checkpoint_identity(ckpt), "layers": list(layers), "hidden_dim": hidden_dim,
                  "pca_frames": pca_frames, "seed": seed, "shards_root": shards_root}
        saved = out_dir / "pca.json"
        prior = reusable_pca(out_dir, config, overwrite=overwrite)
        if prior is not None:
            return prior

        device = torch.device("cuda")
        model, _ = load_teacher_from_checkpoint(ckpt, device, distill_layers=layers)
        fe = SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=SR, num_mel_bins=80, padding_value=0.0, stride=2)
        projectors, info = fit_pca_on_shards(model, fe, shards_root, device=device,
            layers=layers, hidden_dim=hidden_dim, pca_frames=pca_frames, seed=seed)
        results = {"tag": tag, "frames_sampled": info["frames_sampled"], "hidden_dim": hidden_dim,
                   "layers": {}, "config": config, "basis_sha256": {}}
        for layer, proj in projectors.items():
            npz_path = out_dir / f"pca_l{layer}.npz"
            temporary = npz_path.with_suffix(".tmp.npz")
            proj.save_npz(temporary, layer_idx=layer, explained_ratio=info["explained"][layer])
            os.replace(temporary, npz_path)
            results["basis_sha256"][str(layer)] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
            results["layers"][str(layer)] = {"path": str(npz_path), "explained_variance_ratio": info["explained"][layer]}

        temporary = saved.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(results, sort_keys=True))
        os.replace(temporary, saved)
        data_vol.commit()
        return results

    @app.cls(
        gpu=["H100", "L40S", "A100-80GB"],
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
        artifact_key: str = modal.parameter(default="")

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
            self.extraction_config = {"version": 2, "ckpt": checkpoint_identity(self.ckpt),
                "layers": list(self.layers), "hidden_dim": self.hidden_dim, "timing_topk": self.timing_topk,
                "full_timing_fp16": self.full_timing_fp16, "skip_pseudo_labels": True, "pca_sha256": {}}
            if self.hidden_dim > 0:
                base = Path(f"/data/teacher-targets/{self.tag}")
                for layer in self.layers:
                    npz_path = base / f"pca_l{layer}.npz"
                    if not npz_path.exists():
                        raise FileNotFoundError(f"Missing PCA basis {npz_path}; run fit_hidden_pca first.")
                    self.projectors[layer] = HiddenStateProjector.load_npz(npz_path)
                    self.extraction_config["pca_sha256"][str(layer)] = hashlib.sha256(npz_path.read_bytes()).hexdigest()

        @modal.method()
        def extract_shard(self, rel_shard: str, shards_root: str = "/data/shards", overwrite: bool = False) -> dict[str, Any]:
            data_vol.reload()
            src = corpus_shards_root(shards_root) / rel_shard
            dst = Path(f"/data/teacher-targets/{self.tag}") / Path(rel_shard).with_suffix(".parquet")
            if dst.exists() and not overwrite:
                stats = resume_shard_stats(dst, self.extraction_config)
                return {"shard": rel_shard, "skipped": True, **stats}
            t0 = time.time()
            stats = extract_shard_targets(self.model, self.fe, src, dst, device=self.device,
                projectors=self.projectors or None, timing_topk=self.timing_topk,
                full_timing_fp16=self.full_timing_fp16, extraction_config=self.extraction_config)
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
        shards_root: str = "/data/manifests/corpus-v2.json",
        limit: int = 0,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Orchestrate PCA fitting + parallel multi-GPU extraction + manifest write."""
        data_vol.reload()
        teacher_vol.reload()
        _corpus_shards.cache_clear()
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
            overwrite=overwrite,
        )
        print(json.dumps({"event": "pca_ready", **pca_info}), flush=True)

        worker = ExtractorWorker(
            ckpt=ckpt,
            tag=tag,
            hidden_layers=hidden_layers,
            hidden_dim=hidden_dim,
            timing_topk=timing_topk,
            full_timing_fp16=full_timing_fp16,
            # Warm workers must reload weights/bases after an overwrite, even
            # when the checkpoint path, tag and projection dimensions match.
            artifact_key=hashlib.sha256(json.dumps({"ckpt": checkpoint_identity(ckpt), "pca": pca_info},
                                                   sort_keys=True).encode()).hexdigest(),
        )
        results = []
        for res in worker.extract_shard.starmap(
            [(s, str(corpus_shards_root(shards_root)), overwrite) for s in shards],
            return_exceptions=True,
            wrap_returned_exceptions=False,
            order_outputs=False,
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

    @app.function(
        gpu=["H100", "A100-80GB"],
        cpu=8,
        memory=32768,
        volumes={"/data": data_vol, "/teacher": teacher_vol, "/cache": cache_vol},
        secrets=[hf_secret],
        timeout=60 * 60,
    )
    def extract_learner_shards(
        ckpt: str = "/teacher/runs/super-teacher-v2-r1/ckpt_avg3.pt",
        manifest_path: str = "/data/manifests/corpus-v2.json",
        base_targets_dir: str = "/data/teacher-targets/v2-r1",
        out_dir: str = "/data/teacher-targets/v2-r1-learners",
        learner_sources: str = ",".join(DEFAULT_LEARNER_SOURCES),
        hidden_layers: str = DEFAULT_HIDDEN_LAYERS,
        timing_topk: int = DEFAULT_TIMING_TOPK,
        full_timing_fp16: bool = False,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Stage 2 learner targets: the teacher's as-said IDs replace the old acoustic pseudo labels.

        Reuses the primary extraction's PCA basis and writes to its own directory; neither the
        corpus manifest nor `base_targets_dir` is touched.
        """
        import torch
        from transformers import SeamlessM4TFeatureExtractor
        from v2_teacher_model import HiddenStateProjector

        base, out = Path(base_targets_dir).resolve(), Path(out_dir).resolve()
        if out == base or base in out.parents:
            raise ValueError("out_dir must be separate from base_targets_dir")
        data_vol.reload()
        teacher_vol.reload()
        _corpus_shards.cache_clear()
        sources = tuple(s.strip() for s in learner_sources.split(",") if s.strip())
        layers = parse_layer_list(hidden_layers)
        pca = json.loads((base / "pca.json").read_text())
        projectors, pca_sha256 = {}, {}
        if int(pca["hidden_dim"]) > 0:
            for layer in layers:
                npz_path = base / f"pca_l{layer}.npz"
                projectors[layer] = HiddenStateProjector.load_npz(npz_path)
                pca_sha256[str(layer)] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        extraction_config = {"version": 2, "ckpt": checkpoint_identity(ckpt), "layers": list(layers),
            "hidden_dim": int(pca["hidden_dim"]), "timing_topk": timing_topk, "full_timing_fp16": full_timing_fp16,
            "skip_pseudo_labels": False, "pseudo_label_targets": "teacher_greedy_as_said",
            "learner_sources": sorted(sources), "pca_sha256": pca_sha256}
        device = torch.device("cuda")
        model, _ = load_teacher_from_checkpoint(ckpt, device, distill_layers=layers)
        fe = SeamlessM4TFeatureExtractor(feature_size=80, sampling_rate=SR, num_mel_bins=80, padding_value=0.0, stride=2)
        manifest = extract_learner_targets(model, fe, manifest_path, out, device=device,
            projectors=projectors or None, learner_sources=sources, timing_topk=timing_topk,
            full_timing_fp16=full_timing_fp16, extraction_config=extraction_config, overwrite=overwrite,
            ckpt=ckpt, base_targets_dir=str(base), hidden_layers=list(layers),
            hidden_dim=int(pca["hidden_dim"]), pca=pca)
        data_vol.commit()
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
        shards_root: str = "/data/manifests/corpus-v2.json",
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
            include_speech_state=True,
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
        "v3_l12_l24_pca256_speech_state_5000h": estimate_storage_budget(
            5000.0, num_hidden_layers_exported=2, hidden_dim=256, timing_topk=4, full_timing_fp16=False,
            include_speech_state=True,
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
                    "speech_state_shape": list(unpacked["speech_state_p_20ms"].shape),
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
