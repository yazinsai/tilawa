"""Phase 1.2: 8x H100 DDP training script for Tilawa v2 600M `facebook/w2v-bert-2.0` Super-Teacher.

Reads OSI-clean shards and manifest from Modal volume `tilawa-v2-data` (`/data/shards/<bucket>/<source>/`
and `/data/manifests/corpus-v2.json`), enforces `bench_v2_blocklist.json`, trains the multi-head
Super-Teacher (`tools/v2_teacher_model.py`) with `torchrun` DDP in bf16, validates ONLY on allowed
dev splits (`gold-dev`, `lab-practice`, `field-dev-v2`, synthetic minimal-pair E1b checks), and
writes resumable checkpoints + last-3 averaged weights to Modal volume `tilawa-v2-teacher`.

Usage:
    # Local dry-run (verifies config, bucket weights, storage budget — zero GPU spend)
    python3 modal/v2_teacher_train.py --dry-run

    # Local CPU smoke test with tiny Conformer backbone (zero GPU spend)
    uv run --python 3.12 --with torch --with transformers --with numpy --with scipy \\
        python modal/v2_teacher_train.py --smoke --local-smoke

    # Modal 1x GPU smoke test (verifies container, HF cache, forward/backward, online Viterbi, ckpt)
    modal run modal/v2_teacher_train.py --name smoke-v2 --smoke

    # Full 8x H100 DDP Super-Teacher training (deploy + spawn for long runs!)
    modal deploy modal/v2_teacher_train.py
    python3 -c "import modal; modal.Function.from_name('tilawa-v2-teacher-train', 'train_ddp').spawn(dict(name='super-teacher-v2-r1'))"
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

# Ensure `tools/v2_teacher_model.py` is importable both locally and inside Modal containers.
_THIS_FILE = Path(__file__).resolve()
for _candidate in (str(_THIS_FILE.parent.parent / "tools"), "/root/tools"):
    if _candidate not in sys.path and os.path.isdir(_candidate):
        sys.path.insert(0, _candidate)

try:
    import modal
    if not hasattr(modal, "App"):  # The repo's own `modal/` dir can shadow the package.
        modal = None  # type: ignore[assignment]
except ImportError:  # Allow local CPU smoke/dry-run even if `modal` is not installed locally.
    modal = None  # type: ignore[assignment]

SR = 16_000
from v2_training_data import (manifest_entries, full_record, tar_member, read_wave,
                              OnlineE3PP, paired_bucket_sample, prepare_training_data, FORBIDDEN_DEV)

# Target bucket proportions from PLAN-v2.md Section 2.B (phone-first 40-45% mix).
DEFAULT_BUCKET_WEIGHTS: dict[str, float] = {
    "phone_crowd": 0.425,   # 40-45%: tlog, qdat train, /help/v1 train, field-dev-v2
    "clean_mushaf": 0.325,  # 30-35%: muaalem-annotated-v3, zaibihassan train, everyayah
    "e3pp": 0.175,          # 15-20%: random-order words, minimal-pair splices, multi-ayah
    "broad_arabic": 0.075,  # 5-10%: permissive diacritized Arabic (Common Voice, FLEURS-ar, etc.)
}

BUCKET_ALIASES: dict[str, str] = {
    "phone": "phone_crowd",
    "crowd": "phone_crowd",
    "webrtc": "phone_crowd",
    "phone_crowd": "phone_crowd",
    "phone-crowd": "phone_crowd",
    "tlog": "phone_crowd",
    "clean": "clean_mushaf",
    "studio": "clean_mushaf",
    "mushaf": "clean_mushaf",
    "clean_mushaf": "clean_mushaf",
    "clean-mushaf": "clean_mushaf",
    "e3pp": "e3pp",
    "e3pp_random": "e3pp",
    "e3pp_minimal_pair": "e3pp",
    "e3pp_multi_ayah": "e3pp",
    "synthetic": "e3pp",
    "broad": "broad_arabic",
    "arabic": "broad_arabic",
    "broad_arabic": "broad_arabic",
    "broad-arabic": "broad_arabic",
}

# Strictly allowed validation splits (NEVER peek at frozen holdouts!)
ALLOWED_DEV_SPLITS: frozenset[str] = frozenset({
    "dev",
    "val",
    "gold-dev",
    "gold_dev",
    "lab-practice",
    "lab_practice",
    "field-dev-v2",
    "field_dev_v2",
    "e1b-dev",
    "e1b_dev",
    "minimal-pair-dev",
    "minimal_pair_dev",
})

FORBIDDEN_HOLDOUT_SPLITS: frozenset[str] = frozenset({
    "test",
    "eval",
    "holdout",
    "field-eval-v2",
    "field_eval_v2",
    "lab-exam",
    "lab_exam",
    "help-eval",
    "help_eval",
    "juz-1-13",
    "juz_1_13",
    "qdat-bench",
    "qdat_bench",
    "zaibihassan-eval",
    "zaibihassan_eval",
})
FORBIDDEN_HOLDOUT_SPLITS |= FORBIDDEN_DEV

DEFAULTS: dict[str, Any] = {
    "name": "super-teacher-v2",
    "pretrained_name": "facebook/w2v-bert-2.0",
    # Warm start (polish): a checkpoint whose "model" weights seed a fresh run (new optimizer, LR schedule from
    # step 0). Ignored once the run has its own ckpt.pt, so a crashed polish resumes from that.
    "init_from": "",
    "manifest_path": "/data/manifests/corpus-v2.json",
    "shards_root": "/data/shards",
    "out_root": "/teacher/runs",
    "blocklist_path": "/root/tools/bench_v2_blocklist.json",
    "ref_v3_path": "/root/ref-v3.json",
    "aug_bank_dir": "/student/aug",  # tilawa-student:/aug/{noise,rir}.npz
    "distill_layers": [12, 24],
    "enable_articulatory_heads": True,
    "enable_speech_state": True,
    "head_dropout": 0.1,
    "max_clip_s": 30.0,
    "min_clip_s": 0.4,
    "max_hours": 0.0,
    "exclude_pseudo_labels": True,
    "epochs": 8,
    "max_steps": 0,
    "max_batch_s_per_gpu": 160.0,  # ~1,280 s global batch across 8x H100
    "grad_accum": 2,               # ~2,560 s effective batch (~42 min/step)
    "backbone_lr": 3e-5,
    "head_lr": 3e-4,
    "weight_decay": 0.01,
    "warmup_steps": 1500,
    "min_lr_ratio": 0.05,
    "freeze_backbone_steps": 500,
    "max_grad_norm": 1.0,
    "gradient_checkpointing": True,
    # Two-stage online Viterbi alignment schedule
    "aux_warmup_steps": 2000,
    "aux_ramp_steps": 1000,
    "w_ctc": 1.0,
    "w_timing": 0.25,
    "w_gem": 0.15,
    "w_boundary": 0.15,
    "w_conf": 0.10,
    "w_tafkheem": 0.05,
    "w_ghunna": 0.05,
    "w_qalqalah": 0.05,
    "w_speech_state": 0.10,
    # SpecAugment & phone augmentation
    "spec_aug": True,
    "spec_aug_time_prob": 0.05,
    "spec_aug_time_len": 10,
    "spec_aug_feat_prob": 0.02,
    "spec_aug_feat_len": 16,
    "phone_aug_preset": "v2",
    "codec_backend": "auto",
    "codec_cache_dir": "",
    "e3pp_modes": "",
    "e3pp_mode_weights": None,
    "phone_aug_p": 0.45,
    "noise_p": 0.50,
    "snr_db_min": 0.0,
    "snr_db_max": 25.0,
    "clip_p": 0.10,
    "rir_p": 0.20,
    "lead_trail_sil_p": 0.35,
    "lead_trail_sil_max_s": 1.5,
    # Sampling, eval, checkpointing
    "bucket_weights": dict(DEFAULT_BUCKET_WEIGHTS),
    "eval_every": 1000,
    "eval_max_per_split": 0,
    "ckpt_every": 1000,
    "avg_last_k": 3,
    "log_every": 25,
    "num_workers": 4,
    "dev_manifests": "auto",
    "private_eval_root": "/private",
    "e1b_dev_pairs": 24,
    "seed": 42,
    "wandb_project": "",
    "wandb_entity": "",
    "smoke": False,
    "tiny_backbone": False,
}


# ---------------------------------------------------------------------------
# Modal App & Image Definition (Safe for Local Import)
# ---------------------------------------------------------------------------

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
            "accelerate>=1.0.0",
            "pyarrow>=18.0.0",
            "soundfile>=0.12.1",
            "soxr>=0.5.0",
            "numpy>=1.26.0",
            "scipy>=1.13.0",
            "rapidfuzz==3.14.1",
            "wandb>=0.18.0",
        )
        .env({
            "HF_HOME": "/cache/hf",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONPATH": "/root/tools:/root",
            "TOKENIZERS_PARALLELISM": "false",
            "NCCL_ASYNC_ERROR_HANDLING": "1",
        })
        .add_local_file(str(_ROOT / "tools/v2_teacher_model.py"), "/root/tools/v2_teacher_model.py")
        .add_local_file(str(_ROOT / "tools/bench_v2_blocklist.json"), "/root/tools/bench_v2_blocklist.json")
        .add_local_file(str(_ROOT / "packages/core/assets/ref-v3.json"), "/root/ref-v3.json")
        .add_local_file(str(_THIS_FILE), "/root/v2_teacher_train.py")
    )

    for _tool in ("v2_training_data.py", "v2_e3pp.py", "splice.py", "v2_phone_aug.py",
                  "v2_arabic_g2p.py", "bench_v2_blocklist.py", "lab_reciters.py"):
        image = image.add_local_file(str(_ROOT / "tools" / _tool), f"/root/tools/{_tool}")

    app = modal.App("tilawa-v2-teacher-train", image=image)
    data_vol = modal.Volume.from_name("tilawa-v2-data", create_if_missing=True)
    teacher_vol = modal.Volume.from_name("tilawa-v2-teacher", create_if_missing=True)
    cache_vol = modal.Volume.from_name("tilawa-hf-cache", create_if_missing=True)
    # Read-only by convention: training never writes or commits this volume.
    private_vol = modal.Volume.from_name("tilawa-private-eval")
    # Read-only by convention: only the phone aug bank (`/student/aug/{noise,rir}.npz`).
    student_vol = modal.Volume.from_name("tilawa-student")
    hf_secret = modal.Secret.from_name("huggingface")


# ---------------------------------------------------------------------------
# Blocklist Firewall & Manifest Loader
# ---------------------------------------------------------------------------

def canonical_bucket(raw: str) -> str:
    key = (raw or "clean_mushaf").strip().lower()
    return BUCKET_ALIASES.get(key, key)


def load_blocklist_sets(blocklist_path: str | Path) -> dict[str, set[str]]:
    """Load frozen `bench_v2_blocklist.json` (`bench-v2-blocklist-v1`) into fast O(1) lookup sets."""
    p = Path(blocklist_path)
    if not p.exists():
        return {"forbidden_patterns": set(), "reciters": set(), "uids": set()}
    doc = json.loads(p.read_text(encoding="utf-8"))

    fw = doc.get("licenseFirewall") or {}
    forbidden_sources = fw.get("forbiddenSources") or doc.get("forbidden_sources") or []
    forbidden_patterns = {
        item["pattern"].lower()
        for item in forbidden_sources
        if item.get("pattern")
    }

    reciters: set[str] = set()
    named = doc.get("namedReciters") or {}
    for r in named.get("labV1", []):
        for key in ("nameEn", "nameAr", "readId"):
            if r.get(key) is not None:
                reciters.add(str(r[key]).strip().lower())
    for r in (named.get("zaibihassanV1") or {}).get("reciters", []):
        for key in ("nameEn", "folder"):
            if r.get(key):
                reciters.add(str(r[key]).strip().lower())
    for r in (named.get("quranLabV1") or {}).get("reciters", []):
        for key in ("nameEn", "nameAr", "readId"):
            if r.get(key) is not None:
                reciters.add(str(r[key]).strip().lower())
        if r.get("readId") is not None:
            reciters.add(f"lab:{r['readId']}".lower())
        for list_key in ("reciterIds", "aliases"):
            for val in r.get(list_key) or []:
                if val:
                    reciters.add(str(val).strip().lower())
    for spk in (doc.get("helpV1Eval") or {}).get("speakersAll", []):
        reciters.add(str(spk).strip().lower())
    for spk in (doc.get("qdatBench") or {}).get("speakerPrefixes", []):
        reciters.add(str(spk).strip().lower())
    for spk in (doc.get("juz1To13Private") or {}).get("speakers", []):
        reciters.add(str(spk).strip().lower())
    for spk in (doc.get("fieldEvalV2") or {}).get("contributorHashes", []):
        reciters.add(str(spk).strip().lower())

    uids: set[str] = set()
    for v in (doc.get("goldPerV1") or {}).get("tlogKeys", []):
        uids.add(str(v).strip().lower())
    for v in (doc.get("goldPerV1") or {}).get("helpClipIds", []):
        uids.add(str(v).strip().lower())
    for v in (doc.get("qdatBench") or {}).get("clipIds", []):
        uids.add(str(v).strip().lower())
    for v in (doc.get("qdatBench") or {}).get("originalIds", []):
        uids.add(str(v).strip().lower())
    for v in (doc.get("helpV1Eval") or {}).get("clipIdsAll", []):
        uids.add(str(v).strip().lower())
    for v in (doc.get("fieldEvalV2") or {}).get("sessionIds", []):
        uids.add(str(v).strip().lower())

    return {"forbidden_patterns": forbidden_patterns, "reciters": reciters, "uids": uids}


def is_blocked_entry(entry: dict[str, Any], blocklist: dict[str, set[str]]) -> bool:
    source = str(entry.get("source", "")).lower()
    for pat in blocklist["forbidden_patterns"]:
        if pat in source:
            return True
    uid = str(entry.get("uid", "")).strip().lower()
    if uid and uid in blocklist["uids"]:
        return True
    reciter = str(entry.get("reciter_id", "")).strip().lower()
    if reciter and reciter in blocklist["reciters"]:
        return True
    return False


def normalize_ref_v3_ids(raw: Any) -> list[int]:
    """Accept list[int], numpy array, or compact ref-v3 string."""
    from v2_teacher_model import BLANK_ID, encode_ref_v3_compact

    if raw is None:
        return []
    if isinstance(raw, str):
        return encode_ref_v3_compact(raw)
    return [int(x) for x in raw if int(x) != BLANK_ID]


def load_corpus_manifest(
    manifest_path: str | Path,
    shards_root: str | Path,
    blocklist_path: str | Path,
    *,
    min_clip_s: float = 0.4,
    max_clip_s: float = 30.0,
    max_hours: float = 0.0,
    exclude_pseudo_labels: bool = True,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load Phase 1.1 `corpus-v2.json` (or shard scan fallback), enforcing holdout firewall.

    Returns:
        (train_entries, dev_splits_dict, stats)
    """
    blocklist = load_blocklist_sets(blocklist_path)
    mpath = Path(manifest_path)
    raw_entries: list[dict[str, Any]] = []

    if mpath.exists():
        raw_entries = manifest_entries(mpath)
    elif Path(shards_root).exists():
        # Fallback: scan shard parquet metadata directly if manifest is per-shard
        import pyarrow.parquet as pq

        for pq_file in sorted(Path(shards_root).rglob("*.parquet")):
            rel_parts = pq_file.relative_to(shards_root).parts
            bucket_guess = rel_parts[0] if len(rel_parts) >= 2 else "clean_mushaf"
            source_guess = rel_parts[1] if len(rel_parts) >= 3 else pq_file.stem
            schema_names = set(pq.read_schema(pq_file).names)
            cols = [c for c in ("uid", "bucket", "source", "reciter_id", "surah", "ayah",
                                "duration_s", "ref_v3_ids", "aux", "waqf_final", "word_cuts_ms", "split")
                    if c in schema_names]
            table = pq.read_table(pq_file, columns=cols).to_pylist()
            for r_idx, row in enumerate(table):
                row.setdefault("bucket", bucket_guess)
                row.setdefault("source", source_guess)
                row["shard_path"] = str(pq_file)
                row["row_idx"] = r_idx
                raw_entries.append(row)

    train_entries: list[dict[str, Any]] = []
    dev_splits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stats: dict[str, Any] = {
        "raw_total": len(raw_entries),
        "blocked": 0,
        "skipped_duration": 0,
        "skipped_holdout_split": 0,
        "skipped_empty_target": 0,
        "skipped_pseudo_label": 0,
        "train_by_bucket": defaultdict(int),
        "train_hours_by_bucket": defaultdict(float),
    }

    for entry in raw_entries:
        if entry.get("tar_path") and "ref_v3_ids" not in entry:
            entry = full_record(entry)
        split = str(entry.get("split", "train")).strip().lower()
        if split in FORBIDDEN_HOLDOUT_SPLITS:
            stats["skipped_holdout_split"] += 1
            continue

        dur = float(entry.get("duration_s", 0.0))
        if dur < min_clip_s or dur > max_clip_s:
            stats["skipped_duration"] += 1
            continue

        ids = normalize_ref_v3_ids(entry.get("ref_v3_ids"))
        if not ids:
            stats["skipped_empty_target"] += 1
            continue

        norm = dict(entry)
        norm["ref_v3_ids"] = ids
        norm["bucket_canonical"] = canonical_bucket(str(entry.get("bucket", "clean_mushaf")))

        if split in ALLOWED_DEV_SPLITS:
            dev_splits[split].append(norm)
            continue

        if is_blocked_entry(norm, blocklist):
            stats["blocked"] += 1
            continue

        if exclude_pseudo_labels and norm.get("target_kind") == "acoustic_pseudo_label":
            stats["skipped_pseudo_label"] += 1
            continue

        train_entries.append(norm)

    if max_hours > 0 and train_entries:
        rng = random.Random(seed)
        indices = list(range(len(train_entries)))
        rng.shuffle(indices)
        kept: list[dict[str, Any]] = []
        acc_s = 0.0
        cap_s = max_hours * 3600.0
        for idx in indices:
            kept.append(train_entries[idx])
            acc_s += float(train_entries[idx]["duration_s"])
            if acc_s >= cap_s:
                break
        train_entries = kept

    for e in train_entries:
        b = e["bucket_canonical"]
        stats["train_by_bucket"][b] += 1
        stats["train_hours_by_bucket"][b] += float(e["duration_s"]) / 3600.0

    stats["train_by_bucket"] = dict(stats["train_by_bucket"])
    stats["train_hours_by_bucket"] = {k: round(v, 3) for k, v in stats["train_hours_by_bucket"].items()}
    stats["dev_counts"] = {k: len(v) for k, v in dev_splits.items()}
    return train_entries, dict(dev_splits), stats


# ---------------------------------------------------------------------------
# Bucket-Balanced Distributed Duration Sampler
# ---------------------------------------------------------------------------

class BucketBalancedBatchSampler:
    """Bucket-balanced, duration-packed, DDP-sharded batch sampler.

    Samples utterances according to `bucket_weights` (default: 42.5% phone_crowd, 32.5% clean_mushaf,
    17.5% e3pp, 7.5% broad_arabic), packs them into duration-bounded batches (`max_batch_s`), and
    distributes an equal number of batches to every DDP rank.
    """

    def __init__(
        self,
        entries: list[dict[str, Any]],
        *,
        bucket_weights: dict[str, float] = DEFAULT_BUCKET_WEIGHTS,
        e3pp_mode_weights: dict[str, float] | None = None,
        max_batch_s: float = 160.0,
        epoch_size: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        shuffle: bool = True,
        pool_size: int = 2048,
    ):
        self.entries = entries
        self.bucket_weights = dict(bucket_weights)
        self.e3pp_mode_weights = dict(e3pp_mode_weights) if e3pp_mode_weights else None
        self.max_batch_s = float(max_batch_s)
        default_epoch_size = sum(1 for e in entries if not e.get("_e3pp")) or len(entries)
        self.epoch_size = epoch_size or default_epoch_size
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.seed = int(seed)
        self.shuffle = shuffle
        self.pool_size = int(pool_size)
        self.epoch = 0

        self.by_bucket: dict[str, list[int]] = defaultdict(list)
        for idx, e in enumerate(entries):
            b = e.get("bucket_canonical") or canonical_bucket(str(e.get("bucket", "clean_mushaf")))
            self.by_bucket[b].append(idx)

        self._plan = self._build_epoch_batches(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._plan = self._build_epoch_batches(self.epoch)

    def _sample_epoch_indices(self, epoch: int) -> list[int]:
        if not self.entries:
            return []
        if not self.shuffle:
            return list(range(len(self.entries)))

        rng = random.Random(self.seed + epoch * 1009)
        present = [b for b, idxs in self.by_bucket.items() if idxs]
        if not present:
            return []

        # Renormalize configured weights over present buckets (unlisted buckets share a small fallback).
        raw_w = {b: float(self.bucket_weights.get(b, 0.05)) for b in present}
        total_w = sum(raw_w.values())
        probs = {b: w / total_w for b, w in raw_w.items()}

        sampled: list[int] = []
        for b in present:
            target_n = max(1, int(round(self.epoch_size * probs[b])))
            mw = self.e3pp_mode_weights if b == "e3pp" else None
            sampled.extend(paired_bucket_sample(self.entries, self.by_bucket[b], target_n, rng, mode_weights=mw))
        rng.shuffle(sampled)
        return sampled

    def _build_epoch_batches(self, epoch: int) -> list[list[int]]:
        indices = self._sample_epoch_indices(epoch)
        if not indices:
            return []

        rng = random.Random(self.seed + epoch * 7919 + 17)
        batches: list[list[int]] = []
        for p in range(0, len(indices), self.pool_size):
            pool = sorted(indices[p : p + self.pool_size], key=lambda i: float(self.entries[i]["duration_s"]))
            cur: list[int] = []
            longest = 0.0
            for idx in pool:
                dur = float(self.entries[idx]["duration_s"])
                longest2 = max(longest, dur)
                if cur and longest2 * (len(cur) + 1) > self.max_batch_s:
                    batches.append(cur)
                    cur, longest2 = [], dur
                cur.append(idx)
                longest = longest2
            if cur:
                batches.append(cur)

        if self.shuffle:
            rng.shuffle(batches)

        # Ensure every DDP rank receives the exact same batch count (truncate remainder).
        if self.world_size > 1:
            n_keep = (len(batches) // self.world_size) * self.world_size
            if n_keep == 0 and batches:
                while len(batches) < self.world_size:
                    batches.append(batches[-1])
                n_keep = self.world_size
            batches = batches[:n_keep]
            batches = batches[self.rank :: self.world_size]

        return batches

    def __len__(self) -> int:
        return len(self._plan)

    def __iter__(self):
        return iter(self._plan)


# ---------------------------------------------------------------------------
# Pluggable E3++ & Phone Augmentation Hooks (Phase 1.3 Interop)
# ---------------------------------------------------------------------------

class TeacherAugmenter:
    """Waveform augmentation returning `(wave, conf_target, meta)`.

    Pads leading/trailing silence or room tone, then runs `tools/v2_phone_aug.PhoneAug` (MEMS EQ, AGC,
    codecs, tempo, noise, RIR, clipping) whose `conf` is one float per 20 ms frame. Falls back to the
    built-in bandpass / noise / RIR / clipping chain with a scalar `conf` when `v2_phone_aug` is missing.
    """

    def __init__(self, cfg: dict[str, Any]):
        import numpy as np

        self.cfg = cfg
        self.phone_aug = None
        self.phone_aug_source_kw: str | None = None
        self.noise_bank = None
        self.rir_bank = None
        aug_dir = Path(cfg.get("aug_bank_dir", "/student/aug"))
        try:
            from v2_phone_aug import PhoneAug, V3 as PHONE_AUG_V3, load_bank  # type: ignore

            extra = dict(PHONE_AUG_V3) if str(cfg.get("phone_aug_preset", "v2")).lower() == "v3" else {}
            extra["snr_db"] = (float(cfg["snr_db_min"]), float(cfg["snr_db_max"]))
            extra["codec_backend"] = str(cfg.get("codec_backend", extra.get("codec_backend", "auto")))
            if cfg.get("codec_cache_dir"):
                extra["cache_dir"] = str(cfg["codec_cache_dir"])
            self.phone_aug = PhoneAug(
                load_bank(aug_dir / "noise.npz") if (aug_dir / "noise.npz").exists() else [],
                load_bank(aug_dir / "rir.npz") if (aug_dir / "rir.npz").exists() else [],
                **extra,
            )
            # Source-aware augmentation (light chain on already-degraded buckets) when PhoneAug offers it.
            sig_params = inspect.signature(self.phone_aug.__call__).parameters
            self.phone_aug_source_kw = "source" if "source" in sig_params else ("bucket" if "bucket" in sig_params else None)
            self.bank_counts = {"noise": len(self.phone_aug.noises), "rir": len(self.phone_aug.rirs)}
            return
        except ImportError:
            pass

        if (aug_dir / "noise.npz").exists():
            self.noise_bank = dict(np.load(aug_dir / "noise.npz"))
        if (aug_dir / "rir.npz").exists():
            self.rir_bank = dict(np.load(aug_dir / "rir.npz"))
        self.bank_counts = {k: len(b["offsets"]) - 1 if b else 0
                            for k, b in (("noise", self.noise_bank), ("rir", self.rir_bank))}

    @staticmethod
    def _pick(bank: dict[str, Any], rng) -> Any:
        k = int(rng.integers(len(bank["offsets"]) - 1))
        return bank["data"][bank["offsets"][k] : bank["offsets"][k + 1]].astype("float32")

    def _pad_silence(self, w, rng):
        """Optional leading/trailing silence or low room tone (real phone recordings start with 0.5-2.0 s
        of silence; this prevents frame-0 CTC onset hallucinations)."""
        import numpy as np

        sil_p = float(self.cfg.get("lead_trail_sil_p", 0.35))
        sil_max_s = float(self.cfg.get("lead_trail_sil_max_s", 1.5))
        max_samples = int(float(self.cfg.get("max_clip_s", 30.0)) * SR)
        if sil_p > 0.0 and sil_max_s > 0.0 and len(w) < max_samples - int(0.2 * SR) and rng.random() < sil_p:
            room_std = float(rng.choice([0.0, 1e-4, 5e-4, 1.5e-3]))
            headroom = max_samples - len(w)
            lead_n = min(int(float(rng.uniform(0.15, sil_max_s)) * SR), headroom) if rng.random() < 0.85 else 0
            trail_n = min(int(float(rng.uniform(0.15, sil_max_s)) * SR), max(0, headroom - lead_n)) if rng.random() < 0.65 else 0
            if lead_n > 0 or trail_n > 0:
                lead = (rng.standard_normal(lead_n) * room_std).astype(np.float32)
                trail = (rng.standard_normal(trail_n) * room_std).astype(np.float32)
                w = np.concatenate([lead, w, trail])
        return w

    def __call__(self, wave, bucket: str, rng) -> tuple[Any, Any, dict[str, Any]]:
        import numpy as np
        from scipy.signal import butter, fftconvolve, sosfilt
        from v2_teacher_model import snr_to_conf_target

        is_clean = bucket in ("clean_mushaf", "e3pp")
        # Pad before phone aug so room tone gets the same RIR / noise / EQ / codec as speech.
        w = self._pad_silence(np.asarray(wave, dtype=np.float32).copy(), rng)

        if self.phone_aug is not None:
            kw = {self.phone_aug_source_kw: bucket} if self.phone_aug_source_kw else {}
            res = self.phone_aug(w, rng, None, **kw)
            return np.ascontiguousarray(res.wav, dtype=np.float32), res.conf, {"hook": "v2_phone_aug", **res.params}

        snr_db: float | None = None
        clipped_frac = 0.0
        codec_kbps: float | None = None

        # Optional RIR reverb
        if self.rir_bank is not None and rng.random() < self.cfg["rir_p"]:
            rir = self._pick(self.rir_bank, rng)
            peak = int(np.argmax(np.abs(rir)))
            rev = fftconvolve(w, rir[peak:])[: len(w)]
            rms_w = math.sqrt(float(np.mean(w**2)) + 1e-12)
            rms_r = math.sqrt(float(np.mean(rev**2)) + 1e-12)
            w = (rev * (rms_w / rms_r)).astype(np.float32)

        # Optional phone/MEMS bandpass (250-3800 Hz)
        if rng.random() < self.cfg["phone_aug_p"]:
            lo = float(rng.uniform(180.0, 380.0))
            hi = float(rng.uniform(3200.0, 4400.0))
            sos = butter(4, [lo, hi], btype="bandpass", fs=SR, output="sos")
            w = sosfilt(sos, w).astype(np.float32)
            codec_kbps = float(rng.choice([16.0, 24.0, 32.0, 64.0]))

        # Optional additive noise (real bank or synthetic colored noise)
        if rng.random() < self.cfg["noise_p"]:
            snr_db = float(rng.uniform(self.cfg["snr_db_min"], self.cfg["snr_db_max"]))
            if self.noise_bank is not None:
                n = self._pick(self.noise_bank, rng)
                start = int(rng.integers(max(1, len(n))))
                n = np.resize(np.roll(n, -start), len(w)).astype(np.float32)
            else:
                n = rng.standard_normal(len(w)).astype(np.float32)
            p_w = float(np.mean(w.astype(np.float64) ** 2))
            p_n = float(np.mean(n.astype(np.float64) ** 2))
            if p_w > 1e-10 and p_n > 1e-10:
                scale = math.sqrt(p_w / (p_n * (10.0 ** (snr_db / 10.0))))
                w = (w + n * scale).astype(np.float32)

        # Random gain + optional soft/hard mic clipping
        w = w * (10.0 ** (float(rng.uniform(-10.0, 6.0)) / 20.0))
        if rng.random() < self.cfg["clip_p"]:
            thresh = float(rng.uniform(0.35, 0.85)) * max(1e-4, float(np.abs(w).max()))
            clipped_frac = float(np.mean(np.abs(w) > thresh))
            w = np.clip(w, -thresh, thresh)

        conf = snr_to_conf_target(
            snr_db,
            clipped_frac=clipped_frac,
            codec_kbps=codec_kbps,
            is_clean_source=is_clean,
        )
        return np.ascontiguousarray(w, dtype=np.float32), conf, {
            "snr_db": snr_db,
            "clipped_frac": clipped_frac,
            "codec_kbps": codec_kbps,
        }


# ---------------------------------------------------------------------------
# Dataset, Collation & Audio Decoding
# ---------------------------------------------------------------------------

class CorpusV2Dataset:
    """Lazy Parquet/audio-file dataset for Phase 1.1 `tilawa-v2-data` shards."""

    def __init__(self, entries: list[dict[str, Any]], cfg: dict[str, Any], *, train: bool, synthetic: bool = False):
        self.entries = entries
        self.cfg = cfg
        self.train = train
        self.synthetic = synthetic
        self.augmenter = TeacherAugmenter(cfg) if train else None
        self.e3pp = OnlineE3PP(entries, cfg) if any(e.get("_e3pp") for e in entries) else None
        from v2_training_data import load_ref_v3_patch
        self.ref_v3_patch = load_ref_v3_patch(cfg.get("ref_v3_path"))

    def __len__(self) -> int:
        return len(self.entries)

    def _read_waveform(self, entry: dict[str, Any]) -> Any:
        import numpy as np

        if "wave" in entry:
            return read_wave(entry)
        if self.synthetic:
            n_samples = max(int(0.5 * SR), int(round(float(entry["duration_s"]) * SR)))
            rng = np.random.default_rng(abs(hash(entry.get("uid", "0"))) % (2**32))
            t = np.arange(n_samples, dtype=np.float32) / SR
            wave = 0.15 * np.sin(2 * np.pi * 220.0 * t) + 0.05 * rng.standard_normal(n_samples).astype(np.float32)
            return wave.astype(np.float32)

        return read_wave(entry)

    @staticmethod
    def _read_tar_member(entry: dict[str, Any], kind: str) -> bytes:
        return tar_member(entry, kind)

    @staticmethod
    def _normalize_mono_16k(wave, sr: int):
        import numpy as np

        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != SR:
            import soxr

            wave = soxr.resample(wave, sr, SR)
        return np.ascontiguousarray(wave, dtype=np.float32)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import numpy as np
        from v2_teacher_model import AUX_FIELDS, parse_aux_sequence, snr_to_conf_target

        entry = self.entries[idx]
        entry = self.e3pp.generate(entry) if entry.get("_e3pp") and not entry.get("_online_generated") else full_record(entry)
        if getattr(self, "ref_v3_patch", None):
            from v2_training_data import apply_ref_v3_patch
            entry = apply_ref_v3_patch(entry, self.ref_v3_patch)
        wave = self._read_waveform(entry)
        bucket = entry.get("bucket_canonical") or canonical_bucket(str(entry.get("bucket", "clean_mushaf")))

        if self.train and self.augmenter is not None:
            rng = np.random.default_rng()
            wave, conf_val, _ = self.augmenter(wave, bucket, rng)
        else:
            conf_val = snr_to_conf_target(None, is_clean_source=(bucket in ("clean_mushaf", "e3pp")))

        ref_ids = entry["ref_v3_ids"]
        raw_aux = entry.get("aux")
        raw_aux = raw_aux or {}
        aux_parsed = {f: parse_aux_sequence(raw_aux.get(f), len(ref_ids)) for f in AUX_FIELDS}

        return {
            "uid": str(entry.get("uid", idx)),
            "bucket": bucket,
            "wave": wave,
            "ref_ids": ref_ids,
            "aux": aux_parsed,
            "conf": conf_val,  # scalar, or one float per 20 ms frame from v2_phone_aug
            "canonical_ids": entry.get("canonical_ref_v3_ids"),
            "edit_span": entry.get("edit_span"),
        }


class SuperTeacherCollator:
    """Picklable DataLoader collator using `SeamlessM4TFeatureExtractor` (80-dim log-mel, stride-2)."""

    def __init__(self, feature_extractor: Any):
        self.feature_extractor = feature_extractor

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        waves = [x["wave"] for x in items]
        from v2_teacher_model import conf_to_frames

        enc = self.feature_extractor(waves, sampling_rate=SR, return_tensors="pt", padding=True)
        mask = enc["attention_mask"]
        conf_20ms = torch.zeros(mask.shape, dtype=torch.float32)
        for i, (x, n) in enumerate(zip(items, mask.sum(dim=1).tolist())):
            conf_20ms[i, : int(n)] = torch.from_numpy(conf_to_frames(x["conf"], int(n)))
        targets_list = [x["ref_ids"] for x in items]
        ctc_targets_concat = torch.tensor([t for seq in targets_list for t in seq], dtype=torch.long)
        ctc_target_lens = torch.tensor([len(seq) for seq in targets_list], dtype=torch.long)
        return {
            "uids": [x["uid"] for x in items],
            "buckets": [x["bucket"] for x in items],
            "input_features": enc["input_features"],
            "attention_mask": enc["attention_mask"],
            "ctc_targets_concat": ctc_targets_concat,
            "ctc_target_lens": ctc_target_lens,
            "targets_list": targets_list,
            "aux_list": [x["aux"] for x in items],
            "conf_20ms": conf_20ms,
            "canonical_ids": [x["canonical_ids"] for x in items],
            "edit_spans": [x["edit_span"] for x in items],
        }


def make_collate_fn(feature_extractor: Any) -> SuperTeacherCollator:
    return SuperTeacherCollator(feature_extractor)


# ---------------------------------------------------------------------------
# Validation & Minimal-Pair Anti-Canonicalization Check
# ---------------------------------------------------------------------------

def evaluate_split(
    model,
    entries: list[dict[str, Any]],
    feature_extractor: Any,
    cfg: dict[str, Any],
    device,
    *,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Evaluate PER (full & phone-only) + minimal-pair anti-canonicalization faithfulness."""
    import torch
    from v2_teacher_model import corpus_per, ctc_greedy_decode, edit_distance

    if not entries:
        return {"clips": 0, "per_full": None, "per_phone": None}

    cap = int(cfg.get("eval_max_per_split", 1500))
    # Cap scorable rows: unscored rows (planted mistakes, raw field sessions) can fill the head of a split.
    scorable = [e for e in entries if e.get("ref_v3_ids")]
    unscored = len(entries) - len(scorable)
    subset = scorable[:cap] if cap > 0 else scorable
    if not subset:
        return {"clips": 0, "unscored_no_as_said": unscored, "per_full": None, "per_phone": None}
    ds = CorpusV2Dataset(subset, cfg, train=False, synthetic=synthetic)
    eval_max_batch_s = min(24.0, float(cfg["max_batch_s_per_gpu"]))
    sampler = BucketBalancedBatchSampler(subset, max_batch_s=eval_max_batch_s, shuffle=False)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=make_collate_fn(feature_extractor),
        num_workers=0 if synthetic else min(2, int(cfg.get("num_workers", 2))),
    )

    was_training = model.training
    model.eval()
    pairs: list[tuple[list[int], list[int]]] = []
    mp_total = 0
    mp_faithful = 0
    mp_canonicalized = 0

    use_bf16 = device.type == "cuda"
    if use_bf16:
        torch.cuda.empty_cache()
    # Chunk long dev recordings (e.g. >30s lab-practice sessions) to bound O(T^2) attention memory.
    max_eval_frames = int(cfg.get("eval_chunk_frames", 1400))  # 1400 x 20ms = 28s
    with torch.inference_mode():
        for batch in loader:
            feats = batch["input_features"]
            mask = batch["attention_mask"]
            if feats.shape[1] <= max_eval_frames:
                feats_d = feats.to(device, non_blocking=True)
                mask_d = mask.to(device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = model(feats_d, mask_d, return_hidden_states=False, apply_spec_aug=False)
                pred_ids = out["log_probs"].argmax(dim=-1).cpu()
                lens_40 = out["lengths_40ms"].cpu().tolist()
                hyps = [ctc_greedy_decode(pred_ids[b, :t40]) for b, t40 in enumerate(lens_40)]
            else:
                hyps = []
                for b in range(feats.shape[0]):
                    valid_t = int(mask[b].sum().item()) if mask is not None else int(feats.shape[1])
                    chunk_preds: list[int] = []
                    for s in range(0, max(1, valid_t), max_eval_frames):
                        e = min(valid_t, s + max_eval_frames)
                        if e - s < 4:
                            continue
                        f_c = feats[b : b + 1, s:e].to(device, non_blocking=True)
                        m_c = mask[b : b + 1, s:e].to(device, non_blocking=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            out_c = model(f_c, m_c, return_hidden_states=False, apply_spec_aug=False)
                        t40 = int(out_c["lengths_40ms"][0].item())
                        chunk_preds.extend(out_c["log_probs"][0, :t40].argmax(dim=-1).cpu().tolist())
                    hyps.append(ctc_greedy_decode(chunk_preds))
            for b, (hyp, ref_ids) in enumerate(zip(hyps, batch["targets_list"])):
                pairs.append((hyp, ref_ids))

                # Minimal-pair anti-canonicalization check: closer to actual audio (`ref_ids`)
                # than to canonical Quran (`canonical_ids`)!
                canon = batch["canonical_ids"][b]
                if canon:
                    mp_total += 1
                    d_actual = edit_distance(hyp, ref_ids)
                    d_canon = edit_distance(hyp, canon)
                    if d_actual < d_canon:
                        mp_faithful += 1
                    elif d_canon < d_actual:
                        mp_canonicalized += 1

    if use_bf16:
        torch.cuda.empty_cache()
    if was_training:
        model.train()

    res: dict[str, Any] = {
        "clips": len(pairs),
        "unscored_no_as_said": unscored,
        "per_full": round(corpus_per(pairs, strip_word_boundary=False), 5),
        "per_phone": round(corpus_per(pairs, strip_word_boundary=True), 5),
    }
    if mp_total > 0:
        res["minimal_pair_total"] = mp_total
        res["minimal_pair_faithful_rate"] = round(mp_faithful / mp_total, 4)
        res["minimal_pair_canonicalization_rate"] = round(mp_canonicalized / mp_total, 4)
    return res


# ---------------------------------------------------------------------------
# Optimizer, Cosine Schedule, Checkpoint Save / Resume / Last-K Averaging
# ---------------------------------------------------------------------------

def build_optimizer_and_scheduler(model, cfg: dict[str, Any], total_steps: int, device):
    import torch

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    backbone_decay, backbone_no_decay = [], []
    head_decay, head_no_decay = [], []

    for name, p in model.named_parameters():
        is_backbone = name.startswith("backbone.")
        is_nd = any(nd in name for nd in no_decay) or p.ndim < 2
        if is_backbone:
            (backbone_no_decay if is_nd else backbone_decay).append(p)
        else:
            (head_no_decay if is_nd else head_decay).append(p)

    groups = [
        {"params": backbone_decay, "lr": cfg["backbone_lr"], "weight_decay": cfg["weight_decay"], "group": "backbone"},
        {"params": backbone_no_decay, "lr": cfg["backbone_lr"], "weight_decay": 0.0, "group": "backbone_nd"},
        {"params": head_decay, "lr": cfg["head_lr"], "weight_decay": cfg["weight_decay"], "group": "head"},
        {"params": head_no_decay, "lr": cfg["head_lr"], "weight_decay": 0.0, "group": "head_nd"},
    ]
    groups = [g for g in groups if g["params"]]

    use_fused = device.type == "cuda"
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6, fused=use_fused)

    warmup = max(1, int(cfg["warmup_steps"]))
    min_ratio = float(cfg["min_lr_ratio"])
    total = max(warmup + 1, int(total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return opt, sched


def restore_or_init(raw_model, opt, sched, latest_ckpt: Path, cfg: dict[str, Any], emit) -> tuple[dict, list[Path]]:
    """Resume model + optimizer + schedule from the run's own `latest_ckpt`; else warm-start the model weights from
    `cfg["init_from"]` (strict) with the fresh optimizer and schedule. Returns (state, rolling checkpoints)."""
    import torch

    state: dict[str, Any] = {"epoch": 0, "step": 0, "skipped_nonfinite": 0}
    if latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rolling = [Path(p) for p in ck.get("rolling_ckpts", []) if Path(p).exists()]
        emit("resume", **ck["state"], rolling_ckpts=[p.name for p in rolling])
        return ck["state"], rolling
    if cfg.get("init_from"):
        ck = torch.load(cfg["init_from"], map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["model"], strict=True)
        emit("init_from", path=str(cfg["init_from"]), source_step=(ck.get("state") or {}).get("step"))
    return state, []


def average_last_k_checkpoints(ckpt_paths: list[Path], out_path: Path) -> Path:
    import torch
    from v2_teacher_model import average_state_dicts

    loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    avg_sd = average_state_dicts([ck["model"] for ck in loaded])
    latest = loaded[-1]
    payload = {
        "model": avg_sd,
        "model_config": latest["model_config"],
        "cfg": latest["cfg"],
        "state": latest["state"],
        "averaged_from": [str(p.name) for p in ckpt_paths],
    }
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return out_path


# ---------------------------------------------------------------------------
# DDP Worker Entrypoint (Invoked by `torchrun` or Directly in Local Smoke Mode)
# ---------------------------------------------------------------------------

def make_synthetic_smoke_entries(n_train: int = 16, n_dev: int = 4) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Generate deterministic synthetic entries matching the exact Phase 1.1 schema for `--smoke`."""
    buckets = ("phone_crowd", "clean_mushaf", "e3pp", "broad_arabic")
    # Basmala atomic ref-v3 IDs: بiسمi|لAهi|رaحمAنi|رaحIم
    base_ids = [3, 32, 13, 25, 32, 1, 24, 34, 27, 32, 1, 11, 31, 7, 25, 34, 26, 32, 1, 11, 31, 7, 35, 25]
    # Minimal-pair edit: replace ق/ك or ح/ه at index 13
    alt_ids = list(base_ids)
    alt_ids[13] = 27  # ح -> ه

    train_entries = []
    for i in range(n_train):
        b = buckets[i % len(buckets)]
        L = len(base_ids)
        aux = None if b == "broad_arabic" else {
            "gem": "0" * 6 + "1" + "0" * (L - 7),
            "madd": "0" * L,
            "tafkheem": "0" * 11 + "2" + "0" * (L - 12),
            "ghunna": "0" * 3 + "1" + "0" * (L - 4),
            "qalqalah": "0" * L,
        }
        train_entries.append({
            "uid": f"smoke-train-{i:04d}",
            "bucket": b,
            "bucket_canonical": b,
            "source": "smoke_synthetic",
            "reciter_id": f"smoke_reciter_{i % 3}",
            "surah": 1,
            "ayah": 1,
            "duration_s": 1.6 + 0.15 * (i % 5),
            "ref_v3_ids": list(base_ids),
            "aux": aux,
            "waqf_final": True,
            "word_cuts_ms": [],
        })

    dev_entries = []
    for i in range(n_dev):
        entry: dict[str, Any] = {
            "uid": f"smoke-dev-{i:04d}",
            "bucket": "e3pp" if i % 2 == 1 else "clean_mushaf",
            "bucket_canonical": "e3pp" if i % 2 == 1 else "clean_mushaf",
            "source": "smoke_synthetic",
            "reciter_id": "smoke_dev_reciter",
            "surah": 1,
            "ayah": 1,
            "duration_s": 1.8,
            "ref_v3_ids": list(alt_ids if i % 2 == 1 else base_ids),
            "aux": None,
            "waqf_final": True,
            "word_cuts_ms": [],
        }
        if i % 2 == 1:
            entry["canonical_ref_v3_ids"] = list(base_ids)
            entry["edit_span"] = [13, 14]
        dev_entries.append(entry)

    return train_entries, {"gold-dev": dev_entries}


def run_ddp_worker(cfg: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertConfig
    from v2_teacher_model import (
        LossWeights,
        SuperTeacherConfig,
        SuperTeacherCriterion,
        SuperTeacherModel,
        verify_ref_v3_json,
    )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    is_main = rank == 0

    if is_distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    torch.manual_seed(int(cfg["seed"]) + rank)
    np.random.seed(int(cfg["seed"]) + rank)
    random.seed(int(cfg["seed"]) + rank)

    run_dir = Path(cfg["out_root"]) / cfg["name"]
    log_path = run_dir / "log.jsonl"
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)

    wandb_run = None
    if is_main and cfg.get("wandb_project") and os.environ.get("WANDB_API_KEY"):
        try:
            import wandb

            wandb_run = wandb.init(
                project=cfg["wandb_project"],
                entity=cfg.get("wandb_entity") or None,
                name=cfg["name"],
                config=cfg,
                resume="allow",
            )
        except Exception as exc:
            print(f"[warn] wandb init skipped: {exc}", flush=True)

    def emit(event: str, **kw: Any) -> None:
        if not is_main:
            return
        rec = {"event": event, "t": round(time.time(), 3), **kw}
        line = json.dumps(rec, ensure_ascii=False)
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")
        if wandb_run is not None and event in ("train", "eval"):
            prefix = f"{event}/"
            wandb_run.log({f"{prefix}{k}": v for k, v in kw.items() if isinstance(v, (int, float))})

    # Verify ref-v3 contract if present
    ref_v3_path = Path(cfg.get("ref_v3_path", ""))
    if ref_v3_path.exists():
        verify_ref_v3_json(ref_v3_path)

    # Load data (or synthetic fixtures in --smoke mode when manifest not yet populated)
    use_synthetic = bool(cfg.get("smoke")) and not Path(cfg["manifest_path"]).exists()
    if use_synthetic:
        train_entries, dev_splits = make_synthetic_smoke_entries(n_train=16, n_dev=4)
        data_stats = {"synthetic_smoke": True, "train_clips": len(train_entries), "dev_counts": {k: len(v) for k, v in dev_splits.items()}}
    else:
        train_entries, dev_splits, data_stats = load_corpus_manifest(
            cfg["manifest_path"],
            cfg["shards_root"],
            cfg["blocklist_path"],
            min_clip_s=float(cfg["min_clip_s"]),
            max_clip_s=float(cfg["max_clip_s"]),
            max_hours=float(cfg["max_hours"]),
            exclude_pseudo_labels=bool(cfg.get("exclude_pseudo_labels", True)),
            seed=int(cfg["seed"]),
        )
    if not train_entries:
        raise RuntimeError(
            f"No training entries found at manifest={cfg['manifest_path']} shards={cfg['shards_root']}. "
            "Wait for Phase 1.1 `tilawa-v2-data` ingestion or run with `--smoke`."
        )
    if not use_synthetic:
        train_entries, dev_splits = prepare_training_data(train_entries, dev_splits, cfg,
            e3pp=float(cfg["bucket_weights"].get("e3pp", 0)) > 0)
    data_stats["dev_counts"] = {name: len(rows) for name, rows in dev_splits.items()}
    emit("data", world_size=world_size, device=str(device), online_e3pp=sum(bool(e.get("_e3pp")) for e in train_entries), **data_stats)

    # Feature extractor & model
    feature_extractor = SeamlessM4TFeatureExtractor(
        feature_size=80,
        sampling_rate=SR,
        num_mel_bins=80,
        padding_value=0.0,
        stride=2,
    )
    teacher_cfg = SuperTeacherConfig(
        pretrained_name=cfg["pretrained_name"],
        head_dropout=float(cfg["head_dropout"]),
        distill_layers=tuple(int(x) for x in cfg["distill_layers"]),
        enable_articulatory_heads=bool(cfg["enable_articulatory_heads"]),
        enable_speech_state=bool(cfg.get("enable_speech_state", True)),
        spec_aug_time_prob=float(cfg["spec_aug_time_prob"]) if cfg["spec_aug"] else 0.0,
        spec_aug_time_len=int(cfg["spec_aug_time_len"]),
        spec_aug_feat_prob=float(cfg["spec_aug_feat_prob"]) if cfg["spec_aug"] else 0.0,
        spec_aug_feat_len=int(cfg["spec_aug_feat_len"]),
    )

    if cfg.get("tiny_backbone"):
        tiny_cfg = Wav2Vec2BertConfig(
            hidden_size=96,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=192,
            conv_depthwise_kernel_size=7,
            feature_projection_input_dim=160,
        )
        raw_model = SuperTeacherModel.from_backbone_config(tiny_cfg, teacher_cfg)
    else:
        raw_model = SuperTeacherModel.from_pretrained(
            cfg["pretrained_name"],
            teacher_config=teacher_cfg,
            cache_dir=os.environ.get("HF_HOME"),
        )

    if cfg.get("gradient_checkpointing") and device.type == "cuda":
        raw_model.enable_gradient_checkpointing()
    raw_model = raw_model.to(device)
    param_info = raw_model.parameter_summary()
    emit("model", **param_info, distill_layers=list(raw_model.config.distill_layers))

    model = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=True) if is_distributed else raw_model

    sampler = BucketBalancedBatchSampler(
        train_entries,
        bucket_weights=cfg["bucket_weights"],
        e3pp_mode_weights=cfg.get("e3pp_mode_weights"),
        max_batch_s=float(cfg["max_batch_s_per_gpu"]),
        rank=rank,
        world_size=world_size,
        seed=int(cfg["seed"]),
        shuffle=True,
    )
    grad_accum = max(1, int(cfg["grad_accum"]))
    steps_per_epoch = max(1, len(sampler) // grad_accum)
    planned_steps = int(cfg["max_steps"]) if int(cfg["max_steps"]) > 0 else steps_per_epoch * int(cfg["epochs"])

    opt, sched = build_optimizer_and_scheduler(raw_model, cfg, planned_steps, device)
    criterion = SuperTeacherCriterion(
        LossWeights(
            ctc=float(cfg["w_ctc"]),
            timing=float(cfg["w_timing"]),
            gem=float(cfg["w_gem"]),
            boundary=float(cfg["w_boundary"]),
            conf=float(cfg["w_conf"]),
            tafkheem=float(cfg["w_tafkheem"]),
            ghunna=float(cfg["w_ghunna"]),
            qalqalah=float(cfg["w_qalqalah"]),
            speech_state=float(cfg.get("w_speech_state", 0.10)),
            aux_warmup_steps=int(cfg["aux_warmup_steps"]),
            aux_ramp_steps=int(cfg["aux_ramp_steps"]),
        )
    )

    latest_ckpt = run_dir / "ckpt.pt"
    state, rolling_ckpts = restore_or_init(raw_model, opt, sched, latest_ckpt, cfg, emit)

    def commit_vol() -> None:
        if modal is not None and not modal.is_local():
            try:
                teacher_vol.commit()
            except Exception:
                pass

    def save_checkpoint(tag_step: int | None = None) -> None:
        if not is_main:
            return
        payload = {
            "model": raw_model.state_dict(),
            "model_config": raw_model.config.to_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "state": dict(state),
            "cfg": cfg,
            "rolling_ckpts": [str(p) for p in rolling_ckpts],
        }
        tmp = latest_ckpt.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, latest_ckpt)

        if tag_step is not None:
            step_path = run_dir / f"ckpt_step_{tag_step:07d}.pt"
            if not rolling_ckpts or rolling_ckpts[-1] != step_path:
                torch.save(
                    {
                        "model": raw_model.state_dict(),
                        "model_config": raw_model.config.to_dict(),
                        "state": dict(state),
                        "cfg": cfg,
                    },
                    step_path.with_suffix(".pt.tmp"),
                )
                os.replace(step_path.with_suffix(".pt.tmp"), step_path)
                rolling_ckpts.append(step_path)
                keep = max(1, int(cfg["avg_last_k"]))
                while len(rolling_ckpts) > keep:
                    old = rolling_ckpts.pop(0)
                    if old.exists():
                        old.unlink()
        commit_vol()
        emit("ckpt", step=state["step"], path=str(latest_ckpt), kept=[p.name for p in rolling_ckpts])

    ds = CorpusV2Dataset(train_entries, cfg, train=True, synthetic=use_synthetic)
    emit("aug", bank_dir=cfg.get("aug_bank_dir"), hook="v2_phone_aug" if ds.augmenter.phone_aug is not None else "builtin",
         source_aware=ds.augmenter.phone_aug_source_kw is not None, **ds.augmenter.bank_counts)
    collate_fn = make_collate_fn(feature_extractor)
    use_bf16 = device.type == "cuda"
    freeze_steps = int(cfg["freeze_backbone_steps"])
    if freeze_steps > 0 and state["step"] < freeze_steps:
        raw_model.set_backbone_trainable(False)

    model.train()
    opt.zero_grad(set_to_none=True)
    micro_idx = 0
    seen_s = 0.0
    t_tick = time.time()
    max_steps = int(cfg["max_steps"])

    stop_training = False
    while state["epoch"] < int(cfg["epochs"]) and not stop_training:
        sampler.set_epoch(state["epoch"])
        if ds.e3pp:
            ds.e3pp.epoch = state["epoch"]
        loader = torch.utils.data.DataLoader(
            ds,
            batch_sampler=sampler,
            collate_fn=collate_fn,
            num_workers=0 if use_synthetic else int(cfg["num_workers"]),
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
        )

        for batch in loader:
            if freeze_steps > 0 and state["step"] == freeze_steps:
                raw_model.set_backbone_trainable(True)
                emit("unfreeze_backbone", step=state["step"])

            feats = batch["input_features"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            micro_idx += 1
            sync_grad = (micro_idx % grad_accum == 0)

            ctx = model.no_sync() if (is_distributed and not sync_grad) else _nullcontext()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    outputs = model(
                        feats,
                        mask,
                        return_hidden_states=False,
                        apply_spec_aug=bool(cfg["spec_aug"]),
                    )
                losses = criterion(
                    outputs,
                    batch["ctc_targets_concat"],
                    batch["ctc_target_lens"],
                    batch["targets_list"],
                    aux_list=batch["aux_list"],
                    conf_20ms=batch["conf_20ms"],
                    step=state["step"],
                )
                loss_scaled = losses["loss"] / grad_accum
                if not torch.isfinite(loss_scaled):
                    state["skipped_nonfinite"] += 1
                    opt.zero_grad(set_to_none=True)
                    emit("skip_nonfinite", step=state["step"], count=state["skipped_nonfinite"])
                    if state["skipped_nonfinite"] > 50:
                        raise RuntimeError("Too many consecutive/total non-finite losses")
                    continue
                loss_scaled.backward()

            seen_s += float(mask.sum().item()) * 0.020 * world_size

            if sync_grad:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(cfg["max_grad_norm"])))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                state["step"] += 1

                if state["step"] % int(cfg["log_every"]) == 0 or state["step"] == 1:
                    dt = max(1e-6, time.time() - t_tick)
                    metrics = {
                        k: round(float(v.item()), 5)
                        for k, v in losses.items()
                        if k != "frames_40ms"
                    }
                    emit(
                        "train",
                        epoch=state["epoch"],
                        step=state["step"],
                        lr_backbone=opt.param_groups[0]["lr"],
                        lr_head=opt.param_groups[-1]["lr"],
                        grad_norm=round(grad_norm, 4),
                        audio_x_realtime=round(seen_s / dt, 1),
                        **metrics,
                    )
                    seen_s, t_tick = 0.0, time.time()

                if int(cfg["ckpt_every"]) > 0 and state["step"] % int(cfg["ckpt_every"]) == 0:
                    save_checkpoint(tag_step=state["step"])

                if int(cfg["eval_every"]) > 0 and state["step"] % int(cfg["eval_every"]) == 0:
                    if is_main:
                        for split_name, split_entries in dev_splits.items():
                            ev = evaluate_split(raw_model, split_entries, feature_extractor, cfg, device, synthetic=use_synthetic)
                            emit("eval", split=split_name, step=state["step"], **ev)
                    if is_distributed:
                        dist.barrier()

                if max_steps > 0 and state["step"] >= max_steps:
                    stop_training = True
                    break

        state["epoch"] += 1
        save_checkpoint(tag_step=state["step"])
        if is_main and cfg.get("eval_each_epoch", True):
            for split_name, split_entries in dev_splits.items():
                ev = evaluate_split(raw_model, split_entries, feature_extractor, cfg, device, synthetic=use_synthetic)
                emit("eval", split=split_name, epoch=state["epoch"], step=state["step"], **ev)
        if is_distributed:
            dist.barrier()

    # Average last K checkpoints on rank 0 & run final validation on averaged weights
    final_eval: dict[str, Any] = {}
    avg_path: Path | None = None
    if is_main:
        if len(rolling_ckpts) >= 2:
            avg_path = average_last_k_checkpoints(
                rolling_ckpts[-int(cfg["avg_last_k"]) :],
                run_dir / f"ckpt_avg{min(len(rolling_ckpts), int(cfg['avg_last_k']))}.pt",
            )
            ck_avg = torch.load(avg_path, map_location="cpu", weights_only=False)
            raw_model.load_state_dict(ck_avg["model"])
            emit("averaged_ckpt", path=str(avg_path), sources=ck_avg["averaged_from"])

        for split_name, split_entries in dev_splits.items():
            final_eval[split_name] = evaluate_split(
                raw_model, split_entries, feature_extractor, cfg, device, synthetic=use_synthetic
            )
        summary = {
            "name": cfg["name"],
            "step": state["step"],
            "epoch": state["epoch"],
            "params": param_info,
            "avg_checkpoint": str(avg_path) if avg_path else str(latest_ckpt),
            "dev_eval": final_eval,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        commit_vol()
        emit("final", **summary)
        if wandb_run is not None:
            wandb_run.finish()
    else:
        summary = {"rank": rank, "step": state["step"]}

    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()
    return summary


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


# ---------------------------------------------------------------------------
# Modal Remote Entrypoints (1x GPU Smoke & 8x H100 DDP)
# ---------------------------------------------------------------------------

def _launch_torchrun(cfg: dict[str, Any], nproc: int) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(cfg, tf)
        cfg_path = tf.name
    try:
        cmd = [
            "torchrun",
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={nproc}",
            "/root/v2_teacher_train.py",
            "--ddp-worker",
            "--cfg-json",
            cfg_path,
        ]
        subprocess.run(cmd, check=True)
        summary_path = Path(cfg["out_root"]) / cfg["name"] / "summary.json"
        if summary_path.exists():
            return json.loads(summary_path.read_text(encoding="utf-8"))
        return {"name": cfg["name"], "status": "completed"}
    finally:
        if os.path.exists(cfg_path):
            os.unlink(cfg_path)


if modal is not None:
    @app.function(
        gpu=["H100:8", "H200:8", "A100-80GB:8"],
        cpu=32,
        memory=196608,
        volumes={"/data": data_vol, "/teacher": teacher_vol, "/cache": cache_vol, "/private": private_vol,
                 "/student": student_vol},
        secrets=[hf_secret],
        timeout=24 * 60 * 60,
    )
    def train_ddp(args: dict[str, Any]) -> dict[str, Any]:
        """Full 8x H100 DDP Super-Teacher training via `torchrun`."""
        data_vol.reload()
        teacher_vol.reload()
        cfg = {**DEFAULTS, **args}
        return _launch_torchrun(cfg, nproc=8)

    @app.function(
        gpu=["H200:4", "H100:4", "B200:4", "A100-80GB:4"],
        cpu=24,
        memory=131072,
        volumes={"/data": data_vol, "/teacher": teacher_vol, "/cache": cache_vol, "/private": private_vol,
                 "/student": student_vol},
        secrets=[hf_secret],
        timeout=24 * 60 * 60,
    )
    def train_ddp_4gpu(args: dict[str, Any]) -> dict[str, Any]:
        """4-GPU DDP Super-Teacher training (allows Teacher 1 + Teacher 2 in parallel under a 10-GPU quota)."""
        data_vol.reload()
        teacher_vol.reload()
        cfg = {**DEFAULTS, "grad_accum": 4, **args}
        return _launch_torchrun(cfg, nproc=4)

    @app.function(
        gpu=["L40S", "L4", "A100-80GB"],  # Fallbacks: a single scarce type can queue for minutes.
        cpu=8,
        memory=32768,
        volumes={"/data": data_vol, "/teacher": teacher_vol, "/cache": cache_vol, "/private": private_vol,
                 "/student": student_vol},
        secrets=[hf_secret],
        timeout=60 * 60,
    )
    def train_smoke(args: dict[str, Any]) -> dict[str, Any]:
        """Fast 1-GPU smoke run verifying full model forward/backward + online Viterbi + ckpt."""
        data_vol.reload()
        teacher_vol.reload()
        smoke_overrides = {
            "smoke": True,
            "epochs": 2,
            "max_steps": 4,
            "grad_accum": 1,
            "aux_warmup_steps": 2,
            "aux_ramp_steps": 1,
            "freeze_backbone_steps": 1,
            "warmup_steps": 2,
            "ckpt_every": 2,
            "eval_every": 2,
            "log_every": 1,
            "avg_last_k": 2,
            "max_batch_s_per_gpu": 16.0,
        }
        # Smoke bounds win over the entrypoint's full-run defaults (epochs=8, max_steps=0).
        cfg = {**DEFAULTS, **args, **smoke_overrides}
        return _launch_torchrun(cfg, nproc=1)

    @app.local_entrypoint()
    def modal_main(
        name: str = "super-teacher-v2",
        smoke: bool = False,
        dry_run: bool = False,
        tiny_backbone: bool = False,
        max_hours: float = 0.0,
        epochs: int = 8,
        max_steps: int = 0,
        backbone_lr: float = 3e-5,
        head_lr: float = 3e-4,
        aux_warmup_steps: int = 2000,
        wandb_project: str = "",
        dev_manifests: str = "auto",
        manifest_path: str = DEFAULTS["manifest_path"],
        init_from: str = "",
    ):
        cfg = {
            **DEFAULTS,
            "name": name,
            "manifest_path": manifest_path,
            "smoke": smoke,
            "tiny_backbone": tiny_backbone,
            "max_hours": max_hours,
            "epochs": epochs,
            "max_steps": max_steps,
            "backbone_lr": backbone_lr,
            "head_lr": head_lr,
            "aux_warmup_steps": aux_warmup_steps,
            "wandb_project": wandb_project,
            "dev_manifests": dev_manifests,
            "init_from": init_from,
        }
        if dry_run:
            _print_dry_run(cfg)
            return
        if smoke:
            print(json.dumps(train_smoke.remote(cfg), indent=2))
        else:
            print(json.dumps(train_ddp.remote(cfg), indent=2))


def _print_dry_run(cfg: dict[str, Any]) -> None:
    from v2_teacher_model import estimate_storage_budget

    plan = {
        "mode": "dry-run",
        "name": cfg["name"],
        "backbone": cfg["pretrained_name"],
        "init_from": cfg.get("init_from") or None,
        "gpus": "1x L40S/L4 (smoke)" if cfg.get("smoke") else "8x H100 DDP (torchrun)",
        "precision": "bf16 + gradient_checkpointing",
        "bucket_weights": cfg["bucket_weights"],
        "allowed_dev_splits": sorted(ALLOWED_DEV_SPLITS),
        "stage_a_ctc_only_steps": cfg["aux_warmup_steps"],
        "stage_b_aux_ramp_steps": cfg["aux_ramp_steps"],
        "checkpoint_averaging_last_k": cfg["avg_last_k"],
        "phone_aug": f"v2_phone_aug.PhoneAug (codec_backend={cfg['codec_backend']}), built-in chain if missing",
        "speech_state_head": bool(cfg["enable_speech_state"]),
        "storage_budget_5000h_default_l12_256d": estimate_storage_budget(
            5000.0, num_hidden_layers_exported=1, hidden_dim=256
        ),
    }
    print(json.dumps(plan, indent=2))


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Tilawa v2 600M Super-Teacher Trainer")
    parser.add_argument("--ddp-worker", action="store_true", help="Internal torchrun DDP worker mode")
    parser.add_argument("--cfg-json", type=str, default="", help="JSON config path for --ddp-worker")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved training plan & exit")
    parser.add_argument("--smoke", action="store_true", help="Run fast synthetic smoke test")
    parser.add_argument("--local-smoke", action="store_true", help="Run smoke test locally on CPU with tiny backbone")
    parser.add_argument("--name", type=str, default="smoke-local")
    parser.add_argument("--dev-manifests", default="auto")
    args = parser.parse_args()

    if args.ddp_worker:
        cfg = json.loads(Path(args.cfg_json).read_text(encoding="utf-8"))
        run_ddp_worker(cfg)
        return

    if args.dry_run:
        _print_dry_run({**DEFAULTS, "name": args.name, "smoke": args.smoke})
        return

    if args.local_smoke:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {
                **DEFAULTS,
                "name": args.name,
                "out_root": tmp,
                "manifest_path": "/nonexistent/smoke.json",
                "dev_manifests": args.dev_manifests,
                "blocklist_path": str(_THIS_FILE.parent.parent / "tools/bench_v2_blocklist.json"),
                "ref_v3_path": str(_THIS_FILE.parent.parent / "packages/core/assets/ref-v3.json"),
                "smoke": True,
                "tiny_backbone": True,
                "gradient_checkpointing": False,
                "epochs": 2,
                "max_steps": 4,
                "grad_accum": 1,
                "aux_warmup_steps": 2,
                "aux_ramp_steps": 1,
                "freeze_backbone_steps": 1,
                "warmup_steps": 2,
                "ckpt_every": 2,
                "eval_every": 2,
                "log_every": 1,
                "avg_last_k": 2,
                "max_batch_s_per_gpu": 10.0,
            }
            summary = run_ddp_worker(cfg)
            print(json.dumps(summary, indent=2))
            return

    parser.print_help()


if __name__ == "__main__":
    _cli()
