"""Phase 2 & Phase 3 Unified Training Pipeline for `Tilawa-v2` Streaming Zipformer2 Students.

Supports BOTH `Tilawa-v2-full` (Zipformer2-M, ~65M) and `Tilawa-v2-lite` (Zipformer2-S, ~25M)
across every Phase 2 ablation arm (fixed 1,500h / 8-epoch budget) and Phase 3 full-scale
training (5,000h / 15-20 epochs on 8x H100 DDP):

  - Stage 0 Arabic Pretraining (`--stage pretrain_arabic`):
      Pretrains `full` or `lite` encoder on permissive broad-Arabic + clean Quran CTC
      (no English LibriSpeech init).
  - Ablation 1 (`--init scratch|librispeech|arabic_pretrain --init-ckpt ...`):
      Compares scratch, English LibriSpeech-M, and Stage 0 Arabic-pretrained initialization.
  - Ablation 2 (`--vocab ref_v3|legacy_43 --use-aux-20ms --use-inter1`):
      Compares factorized 38-token atomic `ref-v3` + `|` + 20 ms aux + `inter1` vs legacy 43-single.
  - Ablation 3 (`--kd-mode none|posterior|posterior_hidden --kd-delays 0 --hidden-kd-weight`):
      Full-distribution 38-class fp16 delayed monotonic posterior KD (ZERO top-5 truncation!)
      + intermediate hidden-state distillation from 600M `w2v-bert-2.0` (respecting E3++ `kd_mask`).
  - Ablation 4 (`--e3pp-word-ratio 0.0|0.10|0.20 --phone-aug on|off`):
      Pluggable hooks to Phase 1.3 `tools/v2_e3pp.py` (`Clip`, `ReciterPool`) and
      `tools/v2_phone_aug.py` (`PhoneAug`, `load_bank`) with built-in fallbacks.
  - Ablation 5 (`--dynamic-chunks 8,16,24,32,-1 --dynamic-left 64,128,256` vs fixed `c16`):
      Dynamic multi-chunk training with single-checkpoint dev eval at both `c16` and `c24`.
  - Phase 3 Stage 2 Learner Adaptation (`--stage learner_adapt`):
      1-2 low-LR epochs with 15% reviewed real learners (`/help/v1` train + `field-dev-v2`
      training-eligible + disjoint `qdat`) + 85% clean/crowd replay.
  - Phase 3 Lite Dual-Teacher Distillation (`--causal-teacher-ckpt`):
      Jointly distills `lite` from 600M Super-Teacher + frozen Causal `Tilawa-v2-full`
      (zero-lag same-chunk posteriors + intermediate reps + `inter1` + 20 ms aux heads).

Enforces `tools/bench_v2_blocklist.json` strictly and validates ONLY on allowed dev splits
(`gold-dev`, `lab-practice`, `field-dev-v2`, `e1b-dev` — zero peeking at frozen holdouts!).

Usage:
    # Local dry-run (inspect resolved config, stage weights, CLI recipe — zero GPU spend)
    python3 modal/v2_student_train.py --dry-run --size full --kd-mode posterior_hidden

    # Local CPU smoke test with tiny Zipformer2 (zero GPU spend)
    uv run --python 3.12 --with torch --with numpy --with scipy --with pyarrow \\
        python modal/v2_student_train.py --local-smoke --name smoke-tiny

    # Modal 8x H100 DDP run (deploy + spawn for long training runs!)
    modal deploy modal/v2_student_train.py
    python3 -c "import modal; modal.Function.from_name('tilawa-v2-student-train', 'train_ddp').spawn(dict(name='v2-full-r1', size='full'))"
"""

from __future__ import annotations

import argparse
import hashlib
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
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

_THIS_FILE = Path(__file__).resolve()
for _candidate in (str(_THIS_FILE.parent.parent / "tools"), "/root/tools"):
    if _candidate not in sys.path and os.path.isdir(_candidate):
        sys.path.insert(0, _candidate)

try:
    import modal
    if not hasattr(modal, "App"):
        modal = None  # type: ignore[assignment]
except ImportError:
    modal = None  # type: ignore[assignment]

SR = 16_000
ICEFALL_COMMIT = "3f848bb6d0acc970c9b294a30ca0a04a7c9c78d1"
K2_WHEEL = (
    "https://huggingface.co/csukuangfj2/k2/resolve/main/ubuntu-cuda/1.24.4.dev20260625/"
    "k2-1.24.4.dev20260625+cuda12.8.torch2.8.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
)
FBANK_LOG_EPS = -23.0259

# Target bucket mixtures per stage
DEFAULT_FINETUNE_BUCKET_WEIGHTS: dict[str, float] = {
    "phone_crowd": 0.425,
    "clean_mushaf": 0.325,
    "e3pp": 0.175,
    "broad_arabic": 0.075,
}
PRETRAIN_ARABIC_BUCKET_WEIGHTS: dict[str, float] = {
    "broad_arabic": 0.50,
    "clean_mushaf": 0.50,
}
LEARNER_ADAPT_BUCKET_WEIGHTS: dict[str, float] = {
    "learner_real": 0.15,  # /help/v1 train + field-dev-v2 training-eligible + disjoint qdat train
    "phone_crowd": 0.45,
    "clean_mushaf": 0.30,
    "e3pp": 0.10,
}

LEARNER_SOURCE_KEYWORDS: tuple[str, ...] = (
    "help/v1",
    "help_v1",
    "help-v1",
    "field-dev-v2",
    "field_dev_v2",
    "qdat",
    "quran-recitation-errors",
    "ikhlas_recitations",
)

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
    "learner": "learner_real",
    "learner_real": "learner_real",
    "help_train": "learner_real",
}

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

DEFAULTS: dict[str, Any] = {
    "name": "tilawa-v2-student",
    "size": "full",                    # full | lite | bridge | tiny
    "stage": "finetune",               # pretrain_arabic | finetune | learner_adapt
    # Ablation 1: Initialization
    "init": "scratch",                 # scratch | librispeech | arabic_pretrain
    "init_ckpt": "",                   # path to arabic_pretrain or Stage 1 checkpoint
    # Ablation 2: Representation & Multi-Head
    "vocab": "ref_v3",                 # ref_v3 | legacy_43
    "use_aux_20ms": True,
    "use_inter1": True,
    "inter1_stack_idx": 1,
    "enable_articulatory": True,
    "enable_speech_state": True,       # 20 ms silence / speech / non_speech head (PLAN-v3 §2)
    "articulatory_adapter": False,     # v3: residual adapter in front of tafkheem/ghunna/qalqalah
    "detach_articulatory_backbone": False,
    "head_dropout": 0.1,
    # Ablation 3: Foundation Distillation Depth
    "kd_mode": "posterior_hidden",     # none | posterior | posterior_hidden
    "kd_weight": 0.5,
    "kd_delays": "0",                  # v3: zero slack past the teacher; Ablation E compares v2's "0,1,2"
    "fastemit_lambda": 0.0,            # FastEmit on both CTC heads (0 = plain CTC, bit-identical to v2; swept in Ablation E)
    "kd_temp_start": 1.0,              # KD temperature annealed start -> end over the run (v3: 2.0 -> 1.0)
    "kd_temp_end": 1.0,
    "kd_temp_schedule": "cosine",      # cosine | linear
    "hard_phone_weight": 1.0,          # >1 upweights error-prone phones in KD + timing CE
    "hidden_kd_weight": 0.25,
    "teacher_targets_dir": "/data/teacher-targets/v2-r1",
    "teacher_vocab_size": 38,
    "teacher_hidden_layers": "12",     # "12" (256d) or "12,24" (128+128d)
    "teacher_hidden_dim": "256",       # "256" or "128,128"
    # Ablation 4: E3++ Anti-LM & Phone/WebRTC Augmentation
    "e3pp_word_ratio": 0.175,          # 0.0 | 0.10 | 0.20 (random-order word stream share)
    "e3pp_modes": "",                  # "" = v2 E3_MODES; "v3" = E3_MODES_V3; or comma-separated modes
    "e3pp_mode_weights": None,         # optional per-mode weight dict (e.g. E3_V3_POLISH_MODE_WEIGHTS)
    "phone_aug": "on",                 # on | off
    "phone_aug_preset": "v2",          # v2 | v3 (v3 enables VTLP, WebRTC NS dropouts, 12-48 kbps real codecs)
    "codec_backend": "",               # "" = auto under v3 / sim under v2; or explicit "auto" | "ffmpeg" | "sim"
    "codec_cache_dir": "",
    "phone_aug_p": 0.45,
    "noise_p": 0.50,
    "snr_db_min": 0.0,
    "snr_db_max": 25.0,
    "rir_p": 0.20,
    "clip_p": 0.10,
    "tempo_min": 0.85,
    "tempo_max": 1.25,
    "kd_warp_tempo": True,             # KD rows get tempo aug too; cached targets warp to the new grid
    "spec_aug": True,
    # Leading/trailing silence + room-tone padding (matches the teacher fix e49ffdb7). Applied on
    # every train row before phone aug, independent of `phone_aug`, so Stage 0 also learns
    # silence=blank and abl4's aug on/off contrast stays a pure phone-aug comparison.
    "lead_trail_sil_p": 0.35,
    "lead_trail_sil_max_s": 1.5,
    # Ablation 5: Dynamic Multi-Chunk Streaming
    "dynamic_chunks": "8,16,24,32,-1",
    "dynamic_left": "64,128,256",
    "eval_chunks": "16,24",
    "eval_left": 128,
    "eval_lefts": "",                  # e.g. "128,256": eval every (chunk, left); empty = eval_left only
    # Phase 3 Stage 2 Learner Adaptation
    "learner_share": 0.15,
    # Super-Teacher targets for learner clips (`extract_learner_shards`); their greedy as-said
    # IDs replace the old acoustic pseudo labels in `learner_adapt`. Empty = learners stay excluded.
    "learner_targets_dir": "",
    # Phase 3 Lite Dual-Teacher Distillation
    "causal_teacher_ckpt": "",
    "causal_kd_weight": 0.5,
    "causal_inter1_kd_weight": 0.25,
    "causal_hidden_kd_weight": 0.25,
    "causal_aux_kd_weight": 0.30,
    # Loss Weights
    "w_ctc": 1.0,
    "w_inter1": 0.3,
    "w_timing": 0.25,
    "w_gem": 0.15,
    "w_boundary": 0.15,
    "w_conf": 0.10,
    "w_tafkheem": 0.05,
    "w_ghunna": 0.05,
    "w_qalqalah": 0.05,
    "w_speech_state": 0.10,
    "aux_warmup_steps": 0,
    "aux_ramp_steps": 0,
    # Data & Compute
    "manifest_path": "/data/manifests/corpus-v2.json",
    "shards_root": "/data/shards",
    "out_root": "/student/v2-runs",
    "blocklist_path": "/root/tools/bench_v2_blocklist.json",
    "ref_v3_path": "/root/ref-v3.json",
    "ref_v2_path": "/root/ref-v2.json",
    "aug_bank_dir": "/student/aug",    # tilawa-student:/aug/{noise,rir}.npz
    "max_hours": 0.0,                  # 1500.0 for Phase 2 ablations; 0.0 (all ~5000h) for Phase 3
    "exclude_pseudo_labels": True,
    "min_clip_s": 0.4,
    "max_clip_s": 30.0,
    "epochs": 15,
    "max_steps": 0,
    "max_batch_s_per_gpu": 600.0,      # 4,800s global batch across 8x H100
    "grad_accum": 1,
    "base_lr": 0.045,
    "lr_batches": 7500,
    "lr_epochs": 3.5,
    "warmup_batches": 4000.0,
    "clipping_scale": 2.0,
    "avg_last_k": 3,                   # checkpoint averaging over last 3-5 epochs
    "eval_every": 2000,
    "eval_max_per_split": 0,
    "ckpt_every": 1000,
    "log_every": 25,
    "num_workers": 4,
    "e1b_dev_pairs": 64,               # 64 minimal-pair edits + 64 clean controls
    "seed": 42,
    "wandb_project": "",
    "wandb_entity": "",
    "smoke": False,
}


# ---------------------------------------------------------------------------
# Modal App & Container Definition (Safe for Local Import)
# ---------------------------------------------------------------------------

if modal is not None:
    _ROOT = _THIS_FILE.parent.parent
    _img = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "libsndfile1", "ffmpeg")
        .pip_install("torch==2.8.0", "torchaudio==2.8.0", K2_WHEEL)
        .pip_install(
            "lhotse",
            "kaldialign",
            "sentencepiece",
            "tensorboard",
            "pypinyin==0.50.0",  # icefall/utils.py imports it at module load
            "typeguard",
            "dill",
            "pyarrow>=18.0.0",
            "soundfile>=0.12.1",
            "soxr>=0.5.0",
            "numpy>=1.26.0",
            "scipy>=1.13.0",
            "huggingface_hub>=0.30.0",
            "rapidfuzz==3.14.1",
            "wandb>=0.18.0",
        )
        .run_commands(
            f"git clone https://github.com/k2-fsa/icefall /icefall && cd /icefall && git checkout {ICEFALL_COMMIT}"
        )
        .env({
            "PYTHONPATH": "/icefall:/icefall/egs/librispeech/ASR/zipformer:/root/tools:/root",
            "HF_HOME": "/cache/hf",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "NCCL_ASYNC_ERROR_HANDLING": "1",
        })
        .add_local_file(str(_ROOT / "tools/student.py"), "/root/tools/student.py")
        .add_local_file(str(_ROOT / "tools/v2_teacher_model.py"), "/root/tools/v2_teacher_model.py")
        .add_local_file(str(_ROOT / "tools/v2_student_model.py"), "/root/tools/v2_student_model.py")
        .add_local_file(str(_ROOT / "tools/bench_v2_blocklist.json"), "/root/tools/bench_v2_blocklist.json")
        .add_local_file(str(_ROOT / "packages/core/assets/ref-v3.json"), "/root/ref-v3.json")
        .add_local_file(str(_ROOT / "packages/core/assets/ref-v2.json"), "/root/ref-v2.json")
        .add_local_file(str(_THIS_FILE), "/root/v2_student_train.py")
    )
    # Include Phase 1.3 & blocklist modules automatically once present on the branch!
    for _opt_tool in (
        "tools/v2_e3pp.py",
        "tools/v2_phone_aug.py",
        "tools/v2_arabic_g2p.py",
        "tools/bench_v2_blocklist.py",
        "tools/lab_reciters.py",
        "tools/splice.py",
        "tools/v2_training_data.py",
    ):
        if (_ROOT / _opt_tool).exists():
            _img = _img.add_local_file(str(_ROOT / _opt_tool), f"/root/{_opt_tool}")
    image = _img
    app = modal.App("tilawa-v2-student-train", image=image)
    data_vol = modal.Volume.from_name("tilawa-v2-data", create_if_missing=True)
    student_vol = modal.Volume.from_name("tilawa-student", create_if_missing=True)
    cache_vol = modal.Volume.from_name("tilawa-hf-cache", create_if_missing=True)
    # Read-only by convention: training never writes or commits this volume.
    private_vol = modal.Volume.from_name("tilawa-private-eval")
    hf_secret = modal.Secret.from_name("huggingface")


# ---------------------------------------------------------------------------
# Blocklist Firewall & Stage Bucket Mix Resolution
# ---------------------------------------------------------------------------

from v2_training_data import (manifest_entries, full_record, read_wave, OnlineE3PP, paired_bucket_sample,
                              prepare_training_data, FORBIDDEN_DEV, parquet_row, load_blocklist_sets,
                              is_blocked_entry, load_ref_v3_patch, apply_ref_v3_patch)
FORBIDDEN_HOLDOUT_SPLITS |= FORBIDDEN_DEV
DEFAULTS.update(dev_manifests="auto", private_eval_root="/private",
                field_split_path="", eval_each_epoch=True, phase2_dev_only=False, require_legacy_targets=False)


def canonical_bucket(raw: str, source: str = "") -> str:
    low_src = (source or "").lower()
    if any(kw in low_src for kw in LEARNER_SOURCE_KEYWORDS):
        if raw.strip().lower() in ("learner", "learner_real", "help_train", "field-dev-v2", "field_dev_v2"):
            return "learner_real"
    key = (raw or "clean_mushaf").strip().lower()
    return BUCKET_ALIASES.get(key, key)


def is_learner_source(entry: dict[str, Any]) -> bool:
    src = str(entry.get("source", "")).lower()
    bkt = str(entry.get("bucket", "")).lower()
    return bkt == "learner_real" or any(kw in src for kw in LEARNER_SOURCE_KEYWORDS)


def resolve_stage_bucket_weights(cfg: dict[str, Any]) -> dict[str, float]:
    """Compute exact bucket sampling weights for `pretrain_arabic`, `finetune`, or `learner_adapt`."""
    stage = str(cfg.get("stage", "finetune")).strip().lower()
    if stage == "pretrain_arabic":
        return dict(PRETRAIN_ARABIC_BUCKET_WEIGHTS)
    if stage == "learner_adapt":
        share = max(0.01, min(0.50, float(cfg.get("learner_share", 0.15))))
        replay = 1.0 - share
        return {
            "learner_real": share,
            "phone_crowd": replay * (0.45 / 0.85),
            "clean_mushaf": replay * (0.30 / 0.85),
            "e3pp": replay * (0.10 / 0.85),
        }

    # `finetune`: adjust E3++ share dynamically from `--e3pp-word-ratio`
    e3_ratio = max(0.0, min(0.50, float(cfg.get("e3pp_word_ratio", 0.175))))
    base_non_e3 = {
        "phone_crowd": 0.425,
        "clean_mushaf": 0.325,
        "broad_arabic": 0.075,
    }
    non_e3_sum = sum(base_non_e3.values())
    rem = 1.0 - e3_ratio
    weights = {k: rem * (v / non_e3_sum) for k, v in base_non_e3.items()}
    if e3_ratio > 0.0:
        weights["e3pp"] = e3_ratio
    return weights


def _resolve_blocklist_path(blocklist_path: str | Path | None = None) -> Path:
    if blocklist_path:
        p = Path(blocklist_path)
        if p.exists():
            return p
    for cand in (
        _THIS_FILE.parent.parent / "tools/bench_v2_blocklist.json",
        Path("/root/tools/bench_v2_blocklist.json"),
    ):
        if cand.exists():
            return cand
    return Path(blocklist_path) if blocklist_path else (_THIS_FILE.parent.parent / "tools/bench_v2_blocklist.json")


def check_forbidden_source(source_id: str, blocklist_path: str | Path | None = None) -> dict[str, Any] | None:
    """Verify a source ID against `bench_v2_blocklist.py` (with JSON fallback when rapidfuzz is absent)."""
    bl_path = _resolve_blocklist_path(blocklist_path)
    if not bl_path.exists():
        return None
    try:
        from bench_v2_blocklist import is_forbidden_source, load_blocklist  # type: ignore

        return is_forbidden_source(load_blocklist(bl_path), source_id)
    except ImportError:
        doc = json.loads(bl_path.read_text(encoding="utf-8"))
        low = source_id.lower()
        for item in (doc.get("licenseFirewall") or {}).get("forbiddenSources", []):
            pat = str(item.get("pattern", "")).lower()
            if pat and pat in low:
                return item
        return None


def _normalize_license(raw: Any) -> str:
    if isinstance(raw, list):
        vals = [str(x).strip() for x in raw if x]
        return ", ".join(vals) if vals else "unknown"
    return str(raw).strip() if raw else "unknown"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_training_sources(
    train_entries: list[dict[str, Any]],
    cfg: dict[str, Any],
    *,
    inherited: list[dict[str, Any]] | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build verified clean-room `trainingSources` provenance from `corpus-v2.json` and train entries.

    Every source is checked through `bench_v2_blocklist.py` (fail-closed on any forbidden NPL/NC source).
    """
    mpath = Path(str(cfg.get("manifest_path", "")))
    manifest_sha: str | None = None
    manifest_licenses: dict[str, str] = {}
    manifest_accepted: list[str] = []

    if mpath.is_file():
        manifest_sha = _file_sha256(mpath)
        text = mpath.read_text(encoding="utf-8").strip()
        if text.startswith("{"):
            doc = json.loads(text)
            for s in doc.get("sources") or []:
                if not isinstance(s, dict):
                    continue
                sid = str(s.get("source") or s.get("id") or "").strip()
                if not sid:
                    continue
                lic = _normalize_license(s.get("license"))
                if lic != "unknown":
                    manifest_licenses[sid] = lic
                status = str(s.get("status", "")).lower()
                utts = s.get("utterances")
                if status not in ("skipped", "blocked", "rejected", "error") and (utts is None or int(utts) > 0):
                    manifest_accepted.append(sid)

    by_id: dict[str, dict[str, Any]] = {}

    # Preserve provenance inherited from earlier stages (e.g. arabic_pretrain, Stage 1, causal teacher)
    for item in inherited or []:
        if isinstance(item, str):
            sid = item.strip()
            if sid:
                by_id.setdefault(sid, {"id": sid, "license": manifest_licenses.get(sid, "unknown"), "manifestSha256": None})
        elif isinstance(item, dict):
            sid = str(item.get("id") or item.get("source") or "").strip()
            if sid:
                by_id.setdefault(sid, {
                    "id": sid,
                    "license": _normalize_license(item.get("license") or manifest_licenses.get(sid)),
                    "manifestSha256": item.get("manifestSha256"),
                })

    # Record every source present in the active training set
    for e in train_entries:
        sid = str(e.get("source") or "").strip()
        if not sid:
            continue
        entry_lic = _normalize_license(e.get("license"))
        if entry_lic == "unknown":
            entry_lic = manifest_licenses.get(sid, "unknown")
        if entry_lic == "unknown":
            if sid == "smoke_synthetic":
                entry_lic = "mit"
            elif sid in ("help_v1_train", "help/v1", "field-dev-v2"):
                entry_lic = "consented"
        prev = by_id.get(sid)
        if prev is None:
            by_id[sid] = {"id": sid, "license": entry_lic, "manifestSha256": manifest_sha}
        else:
            if prev.get("license") in (None, "", "unknown") and entry_lic != "unknown":
                prev["license"] = entry_lic
            if prev.get("manifestSha256") is None and manifest_sha is not None:
                prev["manifestSha256"] = manifest_sha

    # If entries did not carry explicit source names, fall back to accepted manifest sources
    if not by_id and manifest_accepted:
        for sid in manifest_accepted:
            by_id[sid] = {"id": sid, "license": manifest_licenses.get(sid, "unknown"), "manifestSha256": manifest_sha}

    bl_path = cfg.get("blocklist_path")
    verified: list[dict[str, Any]] = []
    for sid in sorted(by_id):
        hit = check_forbidden_source(sid, bl_path)
        if hit is not None:
            raise ValueError(
                f"Forbidden training source blocked by license firewall: {sid!r} ({hit.get('license', 'forbidden')})"
            )
        verified.append(by_id[sid])
    return verified


def resolve_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve launch configs locally; reject misspelled knobs and unsafe KD."""
    overrides = overrides or {}
    unknown = set(overrides) - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown student config keys: {sorted(unknown)}")
    cfg = {**DEFAULTS, **overrides}
    for key, choices in {
        "size": {"full", "lite", "bridge", "tiny"},
        "stage": {"pretrain_arabic", "finetune", "learner_adapt"},
        "init": {"scratch", "librispeech", "arabic_pretrain", "checkpoint"},
        "vocab": {"ref_v3", "legacy_43"},
        "kd_mode": {"none", "posterior", "posterior_hidden"},
        "phone_aug_preset": {"v2", "v3"},
        "phone_aug": {"on", "off"},
        "kd_temp_schedule": {"cosine", "linear"},
    }.items():
        if cfg[key] not in choices:
            raise ValueError(f"Invalid {key}: {cfg[key]!r}")
    if cfg["init"] == "librispeech" and cfg["size"] != "full":
        raise ValueError("LibriSpeech initialization requires size=full")
    if cfg["init"] in ("arabic_pretrain", "checkpoint") and not cfg["init_ckpt"]:
        raise ValueError(f"{cfg['init']} initialization requires init_ckpt")
    expected = 43 if cfg["vocab"] == "legacy_43" else 38
    if cfg["kd_mode"] != "none" and int(cfg["teacher_vocab_size"]) != expected:
        raise ValueError(f"{cfg['vocab']} student has {expected} classes, but teacher posterior KD has "
                         f"{cfg['teacher_vocab_size']}; use kd_mode='none' or a matching teacher")
    if cfg["vocab"] == "legacy_43" and cfg["use_aux_20ms"]:
        raise ValueError("legacy_43 requires use_aux_20ms=False (aux targets use ref_v3)")
    for key in ("dynamic_chunks", "dynamic_left", "eval_chunks"):
        values = [int(x) for x in str(cfg[key]).split(",")]
        if not values or any(v <= 0 and not (key == "dynamic_chunks" and v == -1) for v in values):
            raise ValueError(f"Invalid {key}: {cfg[key]!r}")
    if int(cfg["epochs"]) < 1 or float(cfg["max_hours"]) < 0:
        raise ValueError("epochs must be positive and max_hours nonnegative")
    if not float(cfg["fastemit_lambda"]) >= 0.0:
        raise ValueError(f"fastemit_lambda must be >= 0, got {cfg['fastemit_lambda']!r}")
    return cfg


@lru_cache(maxsize=4)
def _legacy_reference(path: str) -> dict[tuple[int, int], dict]:
    source = Path(path)
    if not source.exists() and path == DEFAULTS["ref_v2_path"]:
        source = _THIS_FILE.parent.parent / "packages/core/assets/ref-v2.json"
    doc = json.loads(source.read_text(encoding="utf-8"))
    return {(int(a["s"]), int(a["a"])): a for a in doc["ayahs"]}


def normalize_target_ids(entry: dict[str, Any], vocab: str, ref_v2_path: str | Path | None = None) -> list[int]:
    """Resolve native targets. Atomic IDs are never valid legacy labels.

    Phase 1.1 canonical_words retains original zero-based word coordinates even
    after cropping/reindexing word_cuts_ms. Unlocated broad Arabic and as-said
    errors need explicit native labels; canonical text is not their ground truth.
    """
    from v2_teacher_model import BLANK_ID, encode_ref_v3_compact

    if vocab == "legacy_43":
        from student import phoneme_ids
        raw = next((entry[k] for k in ("legacy_43_ids", "ref_v2_ids", "ref_v2")
                    if entry.get(k) is not None), None)
        if raw is not None:
            ids = phoneme_ids(raw) if isinstance(raw, str) else list(raw)
            if any(type(i) is not int or not 0 <= i < 43 for i in ids):
                raise ValueError("legacy_43 targets must contain native integer IDs in [0, 42]")
            return [i for i in ids if i != 0]
        # Never relabel learner mistakes or generated splices as canonical Quran.
        rv = entry.get("refV3") or {}
        if (entry.get("_online_generated") or entry.get("canonical_ref_v3_ids") or
            entry.get("plantedMistakes") or entry.get("asSaid") or rv.get("asSaidIds") or
            entry.get("split") == "field-dev-v2"):
            return []
        if not entry.get("surah") or not entry.get("ayah"):
            return []
        ref = _legacy_reference(str(ref_v2_path or DEFAULTS["ref_v2_path"]))
        keys = entry.get("canonical_words")
        ay = ref.get((int(entry["surah"]), int(entry["ayah"])))
        if not keys:
            if ay is None or int(entry.get("ayah_end") or entry["ayah"]) != int(entry["ayah"]):
                return []  # Multi-ayah segments require canonical_words.
            cuts = entry.get("word_cuts_ms") or []
            if cuts:
                indices = [int(cut[0]) for cut in cuts]
                # Cropped rows reset cut indices. Only canonical_words is safe there.
                if entry.get("is_resegmented") and indices == list(range(len(indices))) and len(indices) != len(ay["w"]):
                    return []
            elif entry.get("complete_ayah", not entry.get("is_resegmented", False)):
                indices = list(range(len(ay["w"])))
            else:
                return []
            keys = [(entry["surah"], entry["ayah"], wi) for wi in indices]
        phones = []
        for surah, ayah, wi in keys:
            ay = ref.get((int(surah), int(ayah)))
            if ay is None or not 0 <= int(wi) < len(ay["o"]):
                raise ValueError(f"Invalid legacy_43 canonical word: {(surah, ayah, wi)}")
            wi = int(wi)
            offsets = [*ay["o"], len(ay["p"])]
            phones.append(ay["p"][offsets[wi]:offsets[wi+1]])
        return phoneme_ids("".join(phones))

    if vocab != "ref_v3":
        raise ValueError(f"Unknown vocabulary: {vocab}")
    raw = entry.get("ref_v3_ids")
    if raw is None:
        return []
    if isinstance(raw, str):
        return encode_ref_v3_compact(raw)
    return [int(x) for x in raw if int(x) != BLANK_ID]


def load_learner_teacher_ids(targets_dir: str | Path) -> dict[str, list[int]]:
    """`{uid: teacher_ids}` from the learner Super-Teacher target parquet files."""
    import pyarrow.parquet as pq

    ids: dict[str, list[int]] = {}
    # Staging splits large shards into `<shard>.parquet/part-*.parquet` directories.
    for path in sorted(p for p in Path(targets_dir).rglob("*.parquet") if p.is_file()):
        if "teacher_ids" not in pq.read_schema(path).names:
            continue  # a shard whose clips were all filtered out
        table = pq.read_table(path, columns=["uid", "teacher_ids"])
        for uid, seq in zip(table.column("uid").to_pylist(), table.column("teacher_ids").to_pylist()):
            if str(uid) in ids:
                raise ValueError(f"Duplicate learner teacher-target UID: {uid}")
            ids[str(uid)] = [int(x) for x in seq]
    return ids


def load_corpus_entries(
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load corpus manifest / shard scan with strict blocklist & stage filtering."""
    blocklist = load_blocklist_sets(cfg["blocklist_path"])
    ref_v3_patch = load_ref_v3_patch(cfg.get("ref_v3_path")) if str(cfg["vocab"]).lower() == "ref_v3" else {}
    mpath = Path(cfg["manifest_path"])
    shards_root = Path(cfg["shards_root"])
    stage = str(cfg["stage"]).lower()
    vocab = str(cfg["vocab"]).lower()

    raw_entries: list[dict[str, Any]] = []
    if mpath.exists():
        raw_entries = manifest_entries(mpath)
    elif shards_root.exists():
        import pyarrow.parquet as pq

        for pq_file in sorted(shards_root.rglob("*.parquet")):
            rel_parts = pq_file.relative_to(shards_root).parts
            bucket_guess = rel_parts[0] if len(rel_parts) >= 2 else "clean_mushaf"
            source_guess = rel_parts[1] if len(rel_parts) >= 3 else pq_file.stem
            schema_names = set(pq.read_schema(pq_file).names)
            cols = [
                c
                for c in (
                    "uid", "bucket", "source", "reciter_id", "surah", "ayah",
                    "duration_s", "ref_v3_ids", "ref_v2_ids", "legacy_43_ids", "ref_v2", "aux", "waqf_final",
                    "canonical_words", "complete_ayah", "is_resegmented", "ayah_end",
                    "word_cuts_ms", "seam_spans_ms", "kd_mask_40ms", "split",
                    "canonical_ref_v3_ids", "edit_span",
                )
                if c in schema_names
            ]
            rows = pq.read_table(pq_file, columns=cols).to_pylist()
            for r_idx, row in enumerate(rows):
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
        "skipped_holdout_split": 0,
        "skipped_duration": 0,
        "skipped_empty_target": 0,
        "skipped_pseudo_label": 0,
        "learner_teacher_labels": 0,
        "train_by_bucket": defaultdict(int),
        "train_hours_by_bucket": defaultdict(float),
    }

    min_s = float(cfg["min_clip_s"])
    max_s = float(cfg["max_clip_s"])
    learner_dir = str(cfg.get("learner_targets_dir") or "")
    learner_ids = (load_learner_teacher_ids(learner_dir)
                   if stage == "learner_adapt" and vocab == "ref_v3" and learner_dir and Path(learner_dir).exists()
                   else {})

    def keep_target(norm: dict[str, Any]) -> bool:
        """Swap a learner pseudo label for the teacher's as-said IDs; False drops the row."""
        if norm.get("target_kind") != "acoustic_pseudo_label":
            return True
        teacher_ids = learner_ids.get(str(norm.get("uid", ""))) if is_learner_source(norm) else None
        if teacher_ids:
            norm.update(target_ids=teacher_ids, ref_v3_ids=teacher_ids,
                        target_kind="super_teacher_as_said", bucket_canonical="learner_real")
            stats["learner_teacher_labels"] += 1
            return True
        if bool(cfg.get("exclude_pseudo_labels", True)):
            stats["skipped_pseudo_label"] += 1
            return False
        return True

    for entry in raw_entries:
        if entry.get("tar_path") and (vocab == "legacy_43" or cfg.get("require_legacy_targets") or "ref_v3_ids" not in entry):
            entry = full_record(entry)
        split = str(entry.get("split", "train")).strip().lower()
        if split in FORBIDDEN_HOLDOUT_SPLITS:
            stats["skipped_holdout_split"] += 1
            continue

        dur = float(entry.get("duration_s", 0.0))
        if dur < min_s or dur > max_s:
            stats["skipped_duration"] += 1
            continue

        if ref_v3_patch:
            entry = apply_ref_v3_patch(entry, ref_v3_patch)
        ids = normalize_target_ids(entry, vocab, cfg.get("ref_v2_path"))
        if cfg.get("require_legacy_targets") and vocab != "legacy_43":
            if not normalize_target_ids(entry, "legacy_43", cfg.get("ref_v2_path")):
                ids = []
        if not ids:
            stats["skipped_empty_target"] += 1
            continue

        norm = dict(entry)
        norm["target_ids"] = ids
        b_canon = canonical_bucket(str(entry.get("bucket", "clean_mushaf")), str(entry.get("source", "")))
        # In `learner_adapt` stage, route training-eligible learner clips into `learner_real`
        if stage == "learner_adapt" and is_learner_source(norm) and split not in ("gold-dev", "lab-practice", "e1b-dev"):
            b_canon = "learner_real"
        norm["bucket_canonical"] = b_canon

        if split in ALLOWED_DEV_SPLITS:
            dev_splits[split].append(norm)
            # In Stage 2 learner adaptation, `field-dev-v2` training-eligible sessions also enter train
            if stage == "learner_adapt" and split in ("field-dev-v2", "field_dev_v2") and norm.get("train_eligible", True):
                if not is_blocked_entry(norm, blocklist):
                    train_copy = dict(norm)
                    train_copy["bucket_canonical"] = "learner_real"
                    if keep_target(train_copy):
                        train_entries.append(train_copy)
            continue

        if is_blocked_entry(norm, blocklist):
            stats["blocked"] += 1
            continue

        if not keep_target(norm):
            continue

        if stage == "pretrain_arabic" and b_canon not in PRETRAIN_ARABIC_BUCKET_WEIGHTS:
            continue

        train_entries.append(norm)

    max_hours = float(cfg.get("max_hours", 0.0))
    if max_hours > 0.0 and train_entries:
        rng = random.Random(int(cfg["seed"]))
        order = list(range(len(train_entries)))
        rng.shuffle(order)
        kept: list[dict[str, Any]] = []
        acc_s = 0.0
        cap_s = max_hours * 3600.0
        for idx in order:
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
# Lazy Extracted Super-Teacher Target Store (`modal/v2_teacher_extract.py`)
# ---------------------------------------------------------------------------

class ChainedTargetIndex(Mapping):
    """Several target stores searched in order as one UID index; a UID lives in exactly one."""

    def __init__(self, indexes: list[Mapping[str, tuple[str, int]]]):
        self.indexes = indexes
        for i, extra in enumerate(indexes[1:], start=1):
            clash = next((uid for uid in extra if any(uid in prior for prior in indexes[:i])), None)
            if clash is not None:
                raise ValueError(f"Duplicate teacher-target UID across stores: {clash}")

    def __getitem__(self, uid: str) -> tuple[str, int]:
        for index in self.indexes:
            if uid in index:
                return index[uid]
        raise KeyError(uid)

    def __contains__(self, uid: object) -> bool:
        return any(uid in index for index in self.indexes)

    def __len__(self) -> int:
        return sum(len(index) for index in self.indexes)

    def __iter__(self):
        for index in self.indexes:
            yield from index


def _target_index(root: Path) -> Mapping[str, tuple[str, int]]:
    from v2_training_data import TEACHER_INDEX, TeacherTargetIndex
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("shards_failed", 0):
        raise ValueError("Teacher target manifest contains failed shards")
    if (root / TEACHER_INDEX).exists():
        return TeacherTargetIndex(root)
    import pyarrow.parquet as pq

    index = {}
    for pq_file in sorted(root.rglob("*.parquet")):
        tbl = pq.read_table(pq_file, columns=["uid"])
        for r_idx, uid in enumerate(tbl.column("uid").to_pylist()):
            if str(uid) in index:
                raise ValueError(f"Duplicate teacher-target UID: {uid}")
            index[str(uid)] = (str(pq_file), r_idx)
    return index


class TeacherTargetStore:
    """Lazy UID-indexed reader over `/data/teacher-targets/<tag>/**/*.parquet`, plus optional
    extra stores (e.g. Stage 2 learner targets) looked up after the primary one."""

    def __init__(self, targets_dir: str | Path | None, extra_dirs: list[str | Path] | None = None):
        self.root = Path(targets_dir) if targets_dir else None
        roots = [r for r in (self.root, *(Path(d) for d in extra_dirs or () if d)) if r is not None and r.exists()]
        indexes = [_target_index(r) for r in roots]
        self.index: Mapping[str, tuple[str, int]] = (
            {} if not indexes else indexes[0] if len(indexes) == 1 else ChainedTargetIndex(indexes))

    def __len__(self) -> int:
        return len(self.index)

    def __contains__(self, uid: object) -> bool:
        return str(uid) in self.index

    def get(self, uid: str) -> dict[str, Any] | None:
        loc = self.index.get(str(uid))
        if loc is None:
            return None
        from v2_teacher_model import unpack_teacher_targets

        path, row_idx = loc
        return unpack_teacher_targets(parquet_row(path, row_idx))


# ---------------------------------------------------------------------------
# Phase 1.3 Pluggable Hooks (`tools/v2_phone_aug.py` & `tools/v2_e3pp.py`)
# ---------------------------------------------------------------------------

class StudentPhoneAugmenter:
    """Pluggable MEMS / WebRTC / codec / tempo phone augmenter (Ablation 4).

    Aligns directly with Phase 1.3 `tools/v2_phone_aug.py`:
      `PhoneAug(noises, rirs, tempo_range=(0.85, 1.25), snr_db=(0, 25), kbps=(16, 64))`
      called as `aug(wav, rng, times_ms) -> AugResult(wav, times_ms, conf, params)`
      where `conf` has one float target per 20 ms frame!
    Falls back cleanly to built-in phone bandpass + additive noise + RIR + clipping when
    `tools/v2_phone_aug.py` is not present.
    """

    def __init__(self, cfg: dict[str, Any]):
        import numpy as np

        self.cfg = cfg
        self.enabled = str(cfg.get("phone_aug", "on")).lower() not in ("off", "false", "0", "none")
        self.v2_phone_aug = None
        self.v2_phone_aug_source_kw: str | None = None
        self.noise_bank = None
        self.rir_bank = None
        self.bank_counts = {"noise": 0, "rir": 0}

        if not self.enabled:
            return

        aug_dir = Path(cfg.get("aug_bank_dir", "/student/aug"))
        try:
            from v2_phone_aug import PhoneAug, V3 as PHONE_AUG_V3, load_bank  # type: ignore

            noises = load_bank(aug_dir / "noise.npz") if (aug_dir / "noise.npz").exists() else []
            rirs = load_bank(aug_dir / "rir.npz") if (aug_dir / "rir.npz").exists() else []
            is_v3 = str(cfg.get("phone_aug_preset", "v2")).lower() == "v3"
            extra = dict(PHONE_AUG_V3) if is_v3 else {"kbps": (16, 64)}
            backend = str(cfg.get("codec_backend") or "").strip() or ("auto" if is_v3 else "sim")
            extra["tempo_range"] = (float(cfg.get("tempo_min", 0.85)), float(cfg.get("tempo_max", 1.25)))
            extra["snr_db"] = (float(cfg.get("snr_db_min", 0.0)), float(cfg.get("snr_db_max", 25.0)))
            extra["codec_backend"] = backend
            if cfg.get("codec_cache_dir"):
                extra["cache_dir"] = str(cfg["codec_cache_dir"])
            self.v2_phone_aug = PhoneAug(noises, rirs, **extra)
            self.bank_counts = {"noise": len(noises), "rir": len(rirs)}
            # Source-aware augmentation (light chain on already-degraded buckets) when PhoneAug offers it.
            sig_params = inspect.signature(self.v2_phone_aug.__call__).parameters
            self.v2_phone_aug_source_kw = "source" if "source" in sig_params else ("bucket" if "bucket" in sig_params else None)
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

    def __call__(
        self,
        wave,
        rng,
        *,
        bucket: str = "clean_mushaf",
        times_ms: list[float] | None = None,
    ) -> tuple[Any, list[float], Any, dict[str, Any]]:
        """Returns `(aug_wave, warped_times_ms, conf_target_or_20ms_array, params)`."""
        import numpy as np
        from scipy.signal import butter, fftconvolve, sosfilt
        from v2_teacher_model import snr_to_conf_target

        is_clean = bucket in ("clean_mushaf", "e3pp")
        t_in = list(times_ms) if times_ms else []

        if not self.enabled:
            c = snr_to_conf_target(None, is_clean_source=is_clean)
            return np.ascontiguousarray(wave, dtype=np.float32), t_in, c, {"phone_aug": False}

        if self.v2_phone_aug is not None:
            kw = {self.v2_phone_aug_source_kw: bucket} if self.v2_phone_aug_source_kw else {}
            res = self.v2_phone_aug(wave, rng, t_in, **kw)
            return (
                np.ascontiguousarray(res.wav, dtype=np.float32),
                list(res.times_ms) if res.times_ms is not None else t_in,
                res.conf,
                dict(res.params) if isinstance(res.params, dict) else {"hook": "v2_phone_aug"},
            )

        w = np.asarray(wave, dtype=np.float32).copy()
        snr_db: float | None = None
        clipped_frac = 0.0
        codec_kbps: float | None = None

        if self.rir_bank is not None and rng.random() < float(self.cfg.get("rir_p", 0.20)):
            rir = self._pick(self.rir_bank, rng)
            peak = int(np.argmax(np.abs(rir)))
            rev = fftconvolve(w, rir[peak:])[: len(w)]
            rms_w = math.sqrt(float(np.mean(w**2)) + 1e-12)
            rms_r = math.sqrt(float(np.mean(rev**2)) + 1e-12)
            w = (rev * (rms_w / rms_r)).astype(np.float32)

        if rng.random() < float(self.cfg.get("phone_aug_p", 0.45)):
            lo = float(rng.uniform(180.0, 380.0))
            hi = float(rng.uniform(3200.0, 4400.0))
            sos = butter(4, [lo, hi], btype="bandpass", fs=SR, output="sos")
            w = sosfilt(sos, w).astype(np.float32)
            codec_kbps = float(rng.choice([16.0, 24.0, 32.0, 64.0]))

        if rng.random() < float(self.cfg.get("noise_p", 0.50)):
            snr_db = float(rng.uniform(float(self.cfg.get("snr_db_min", 0.0)), float(self.cfg.get("snr_db_max", 25.0))))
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

        w = w * (10.0 ** (float(rng.uniform(-10.0, 6.0)) / 20.0))
        if rng.random() < float(self.cfg.get("clip_p", 0.10)):
            thresh = float(rng.uniform(0.35, 0.85)) * max(1e-4, float(np.abs(w).max()))
            clipped_frac = float(np.mean(np.abs(w) > thresh))
            w = np.clip(w, -thresh, thresh)

        conf = snr_to_conf_target(
            snr_db, clipped_frac=clipped_frac, codec_kbps=codec_kbps, is_clean_source=is_clean
        )
        return np.ascontiguousarray(w, dtype=np.float32), t_in, conf, {
            "snr_db": snr_db,
            "clipped_frac": clipped_frac,
            "codec_kbps": codec_kbps,
        }


class E3PPHook:
    """Optional Phase 1.3 `tools/v2_e3pp.py` online synthesizer hook.

    Uses the exact `tools/v2_e3pp.py` API (`Clip`, `ReciterPool`) when present and
    configured with word-aligned clean clips, returning `Example(wav, text, tokens,
    aux, word_ms, word_src, kd_mask, splices, kind, meta)`.
    """

    def __init__(self, ref_v3_path: str | Path | None = None):
        self.available = False
        self._Clip = None
        self._ReciterPool = None
        self.ref_doc = None
        try:
            from v2_e3pp import Clip, ReciterPool  # type: ignore

            self._Clip = Clip
            self._ReciterPool = ReciterPool
            if ref_v3_path and Path(ref_v3_path).exists():
                self.ref_doc = str(ref_v3_path)
            self.available = True
        except ImportError:
            pass

    def build_pool(self, clips_data: list[dict[str, Any]], cfg: Any = None):
        if not self.available or self.ref_doc is None:
            return None
        clips = [
            self._Clip(
                wav=c["wav"],
                s=int(c["surah"]),
                a=int(c["ayah"]),
                word_cuts_ms=[tuple(cut[-2:]) for cut in c["word_cuts_ms"]],
                reciter=str(c["reciter_id"]),
                phone_cuts_ms=c.get("phone_cuts_ms"),
                fresh_start=bool(c.get("fresh_start", True)),
                pausal_end=bool(c.get("pausal_end", True)),
            )
            for c in clips_data
        ]
        from v2_e3pp import CFG
        return self._ReciterPool(clips, cfg or CFG, self.ref_doc)


# ---------------------------------------------------------------------------
# Feature Extraction (Kaldi 80-dim 100 Hz Fbank + SpecAugment)
# ---------------------------------------------------------------------------

def compute_kaldi_fbank(wave) -> Any:
    """Extract 80-dim 100 Hz Kaldi log-mel fbank matching `modal/student_train.py` & SDK `fbank.ts`."""
    import numpy as np
    import torch

    w = torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32))
    try:
        import torchaudio

        return torchaudio.compliance.kaldi.fbank(
            w.unsqueeze(0),
            num_mel_bins=80,
            sample_frequency=SR,
            dither=0.0,
            energy_floor=1e-10,
            high_freq=-400,
        )
    except ImportError:
        # Lightweight pure-PyTorch 80-mel STFT fallback for local CPU unit tests without torchaudio
        frame_len = 400   # 25 ms @ 16 kHz
        frame_shift = 160  # 10 ms @ 16 kHz
        if w.numel() < frame_len:
            w = torch.nn.functional.pad(w, (0, frame_len - w.numel()))
        frames = w.unfold(0, frame_len, frame_shift)
        # Pre-emphasis 0.97 + Povey-like Hann window
        frames = frames - frames.mean(dim=-1, keepdim=True)
        win = torch.hann_window(frame_len, periodic=False).pow(0.85)
        spec = torch.fft.rfft(frames * win, n=512).abs().pow(2)  # [T, 257]
        # Simple 80-bin triangular mel filterbank [257, 80]
        freqs = torch.linspace(0.0, SR / 2.0, 257)
        mel_lo = 2595.0 * math.log10(1.0 + 20.0 / 700.0)
        mel_hi = 2595.0 * math.log10(1.0 + (SR / 2.0 - 400.0) / 700.0)
        mels = torch.linspace(mel_lo, mel_hi, 82)
        hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
        fb = torch.zeros(257, 80)
        for m in range(80):
            left, center, right = hz[m], hz[m + 1], hz[m + 2]
            up = (freqs - left) / (center - left).clamp_min(1e-6)
            down = (right - freqs) / (right - center).clamp_min(1e-6)
            fb[:, m] = torch.minimum(up, down).clamp_min(0.0)
        mel_e = (spec @ fb).clamp_min(1e-10)
        return mel_e.log().float()


def apply_spec_augment(feats, rng, n_freq: int = 2, max_f: int = 27, n_time: int = 10, max_t_frac: float = 0.05):
    feats = feats.clone()
    T = feats.shape[0]
    for _ in range(n_freq):
        f = int(rng.integers(0, max_f + 1))
        f0 = int(rng.integers(0, max(1, 80 - f + 1)))
        feats[:, f0 : f0 + f] = 0.0
    for _ in range(int(rng.integers(0, n_time + 1))):
        t = int(rng.integers(0, max(1, int(T * max_t_frac)) + 1))
        t0 = int(rng.integers(0, max(1, T - t)))
        feats[t0 : t0 + t] = 0.0
    return feats


# ---------------------------------------------------------------------------
# Bucket-Balanced Distributed Duration Sampler
# ---------------------------------------------------------------------------

class BucketBalancedBatchSampler:
    """Bucket-balanced, duration-packed, DDP-sharded batch sampler."""

    def __init__(
        self,
        entries: list[dict[str, Any]],
        *,
        bucket_weights: dict[str, float],
        e3pp_mode_weights: dict[str, float] | None = None,
        max_batch_s: float = 600.0,
        epoch_size: int | None = None,
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        shuffle: bool = True,
        pool_size: int = 4000,
        duration_pad_s: float = 0.0,
        max_clip_s: float = math.inf,
    ):
        self.entries = entries
        self.bucket_weights = dict(bucket_weights)
        self.e3pp_mode_weights = dict(e3pp_mode_weights) if e3pp_mode_weights else None
        self.max_batch_s = float(max_batch_s)
        # Budget train-time silence padding: the dataset may pad a clip by up to this much (capped at
        # max_clip_s), and the collate pads every clip to the batch's longest padded clip.
        self.duration_pad_s = float(duration_pad_s)
        self.max_clip_s = float(max_clip_s)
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
            # Group `_e3pp` and non-`_e3pp` entries before length sorting so the
            # batch-homogeneity split below never fragments pools into 1-clip batches.
            pool = sorted(
                indices[p : p + self.pool_size],
                key=lambda i: (bool(self.entries[i].get("_e3pp")), float(self.entries[i]["duration_s"])),
            )
            cur: list[int] = []
            longest = 0.0
            for idx in pool:
                dur = min(self.max_clip_s, float(self.entries[idx]["duration_s"]) + self.duration_pad_s)
                longest2 = max(longest, dur)
                if cur and (longest2 * (len(cur) + 1) > self.max_batch_s or
                            bool(self.entries[cur[-1]].get("_e3pp")) != bool(self.entries[idx].get("_e3pp"))):
                    batches.append(cur)
                    cur, longest2 = [], dur
                cur.append(idx)
                longest = longest2
            if cur:
                batches.append(cur)

        if self.shuffle:
            rng.shuffle(batches)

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
# Dataset & Collation (Audio + Fbank + E3++ KD Mask + Extracted Teacher Targets)
# ---------------------------------------------------------------------------

PAD_40MS_SAMPLES = 640  # one 40 ms student/teacher frame; padding in these units keeps T40/T20 exact


def pad_lead_trail_silence(wave, rng, cfg: dict[str, Any]):
    """Randomly pad leading/trailing silence or low room tone in whole 40 ms frames.

    Returns `(wave, lead_40, trail_40)`. Since Kaldi fbank frame counts are affine in the
    sample count, adding `k * 640` samples adds exactly `k` 40 ms and `2k` 20 ms frames.
    """
    import numpy as np

    p = float(cfg.get("lead_trail_sil_p", 0.35))
    max_s = float(cfg.get("lead_trail_sil_max_s", 1.5))
    headroom = (int(float(cfg.get("max_clip_s", 30.0)) * SR) - len(wave)) // PAD_40MS_SAMPLES
    if p <= 0.0 or max_s <= 0.0 or headroom < 4 or rng.random() >= p:
        return wave, 0, 0
    room_std = float(rng.choice([0.0, 1e-4, 5e-4, 1.5e-3]))
    hi = max(4, int(max_s * 25))
    lead_40 = min(int(rng.integers(4, hi + 1)), headroom) if rng.random() < 0.85 else 0
    trail_40 = min(int(rng.integers(4, hi + 1)), headroom - lead_40) if rng.random() < 0.65 else 0
    if not (lead_40 or trail_40):
        return wave, 0, 0
    tone = lambda n: (rng.standard_normal(n * PAD_40MS_SAMPLES) * room_std).astype(np.float32)
    return np.concatenate([tone(lead_40), np.asarray(wave, dtype=np.float32), tone(trail_40)]), lead_40, trail_40


def pad_teacher_targets(t: dict[str, Any], lead_40: int, trail_40: int) -> dict[str, Any]:
    """Return a padded copy of cached Super-Teacher targets (never mutates `t`).

    Padded frames sit under a zeroed `kd_mask_40ms`, so their values only need exact shapes;
    they still carry silence-like targets (blank, no boundary/GEM, edge confidence).
    """
    import numpy as np

    from v2_teacher_model import BLANK_ID

    def pad(a, k, fill=0.0):
        a = np.asarray(a)
        if isinstance(fill, str):  # "edge"
            return np.pad(a, [(k * lead_40, k * trail_40)] + [(0, 0)] * (a.ndim - 1), mode="edge")
        f = lambda n: np.broadcast_to(np.asarray(fill, a.dtype), (n, *a.shape[1:]))
        return np.concatenate([f(k * lead_40), a, f(k * trail_40)])

    def blank_row(n_classes):
        row = np.full(n_classes, -20.0, dtype=np.float32)
        row[BLANK_ID] = 0.0
        return row

    out = dict(t)
    out["n_frames_40ms"] = int(t["n_frames_40ms"]) + lead_40 + trail_40
    out["n_frames_20ms"] = int(t["n_frames_20ms"]) + 2 * (lead_40 + trail_40)
    out["log_probs_40ms"] = pad(t["log_probs_40ms"], 1, blank_row(t["log_probs_40ms"].shape[-1]))
    out["hidden_40ms"] = {layer: pad(h, 1) for layer, h in (t.get("hidden_40ms") or {}).items()}
    for key in ("timing_ids_20ms", "gem_p1_20ms", "boundary_p_20ms", "tafkheem_p_20ms",
                "ghunna_p_20ms", "qalqalah_p_20ms"):
        if key in t:
            out[key] = pad(t[key], 2)
    out["conf_p_20ms"] = pad(t["conf_p_20ms"], 2, "edge")
    if "speech_state_p_20ms" in t:  # padding is silence
        out["speech_state_p_20ms"] = pad(t["speech_state_p_20ms"], 2, np.eye(3, dtype=np.float32)[0])
    if "timing_log_probs_20ms" in t:
        out["timing_log_probs_20ms"] = pad(t["timing_log_probs_20ms"], 2, blank_row(t["timing_log_probs_20ms"].shape[-1]))
    if "timing_topk_ids_20ms" in t:
        k = t["timing_topk_p_20ms"].shape[-1]
        out["timing_topk_ids_20ms"] = pad(t["timing_topk_ids_20ms"], 2, BLANK_ID)
        out["timing_topk_p_20ms"] = pad(t["timing_topk_p_20ms"], 2, np.eye(k, dtype=np.float32)[0])
    return out


_WARP_NEAREST = ("log_probs_40ms", "timing_ids_20ms", "timing_log_probs_20ms", "timing_topk_ids_20ms",
                 "timing_topk_p_20ms", "boundary_p_20ms")
_WARP_LINEAR = ("gem_p1_20ms", "conf_p_20ms", "tafkheem_p_20ms", "ghunna_p_20ms", "qalqalah_p_20ms",
                "speech_state_p_20ms")


def _warp_teacher_targets(t_rec: dict[str, Any], target_t40: int, target_t20: int) -> dict[str, Any]:
    """Return a copy of cached teacher targets time-warped to the student's post-tempo frame grid.

    Spiky/discrete targets (CTC posteriors, ids, boundaries) use nearest-neighbour frames so
    spikes stay one frame wide; smooth targets (hidden states, probabilities) interpolate linearly.
    """
    import numpy as np

    if int(t_rec["n_frames_40ms"]) == target_t40 and int(t_rec["n_frames_20ms"]) == target_t20:
        return t_rec

    def grid(t_old, t_new):
        return np.clip((np.arange(t_new) + 0.5) * (t_old / t_new) - 0.5, 0, t_old - 1)

    def nearest(a, t_new):
        a = np.asarray(a)
        return a[np.round(grid(len(a), t_new)).astype(np.int64)]

    def linear(a, t_new):
        a = np.asarray(a)
        pos = grid(len(a), t_new)
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(i0 + 1, len(a) - 1)
        w = (pos - i0).astype(np.float32).reshape(-1, *([1] * (a.ndim - 1)))
        return (a[i0].astype(np.float32) * (1 - w) + a[i1].astype(np.float32) * w).astype(a.dtype)

    out = dict(t_rec, n_frames_40ms=int(target_t40), n_frames_20ms=int(target_t20))
    for key in _WARP_NEAREST + _WARP_LINEAR:
        if key in t_rec:
            resample = nearest if key in _WARP_NEAREST else linear
            out[key] = resample(t_rec[key], target_t40 if key.endswith("_40ms") else target_t20)
    out["hidden_40ms"] = {layer: linear(h, target_t40) for layer, h in (t_rec.get("hidden_40ms") or {}).items()}
    return out


class StudentV2Dataset:
    """Dataset returning Kaldi 80-dim fbank, targets, E3++ `kd_mask_40ms`, and teacher soft targets."""

    def __init__(
        self,
        entries: list[dict[str, Any]],
        cfg: dict[str, Any],
        *,
        train: bool,
        teacher_store: TeacherTargetStore | None = None,
        synthetic: bool = False,
    ):
        self.entries = entries
        self.cfg = cfg
        self.train = train
        self.teacher_store = teacher_store
        self.synthetic = synthetic
        self.augmenter = StudentPhoneAugmenter(cfg) if train else None
        # Cached targets use the original audio clock. With `kd_warp_tempo` KD rows get full
        # tempo aug and their targets are time-warped onto the student grid in __getitem__;
        # otherwise keep tempo unchanged (bounded KD delay cannot undo utterance-wide scaling).
        self.kd_warp_tempo = bool(cfg.get("kd_warp_tempo", False))
        self.kd_augmenter = (StudentPhoneAugmenter({**cfg, "tempo_min": 1., "tempo_max": 1.})
                             if train and teacher_store and not self.kd_warp_tempo else None)
        self.e3pp = OnlineE3PP(entries, cfg) if any(e.get("_e3pp") for e in entries) else None
        self.ref_v3_patch = load_ref_v3_patch(cfg.get("ref_v3_path")) if str(cfg.get("vocab", "ref_v3")).lower() == "ref_v3" else {}

    def __len__(self) -> int:
        return len(self.entries)

    def _read_waveform(self, entry: dict[str, Any]):
        import numpy as np

        if "wave" in entry or entry.get("tar_path"):
            return read_wave(entry)
        if self.synthetic:
            n_samples = max(int(0.6 * SR), int(round(float(entry["duration_s"]) * SR)))
            rng = np.random.default_rng(abs(hash(entry.get("uid", "0"))) % (2**32))
            t = np.arange(n_samples, dtype=np.float32) / SR
            wave = 0.15 * np.sin(2 * np.pi * 220.0 * t) + 0.05 * rng.standard_normal(n_samples).astype(np.float32)
            return wave.astype(np.float32)


        return read_wave(entry)

    @staticmethod
    def _norm_16k(wave, sr: int):
        import numpy as np

        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != SR:
            import soxr

            wave = soxr.resample(wave, sr, SR)
        return np.ascontiguousarray(wave, dtype=np.float32)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import numpy as np
        import torch
        from v2_student_model import build_kd_mask_from_seam_spans_ms
        from v2_teacher_model import AUX_FIELDS, conf_to_frames, parse_aux_sequence, snr_to_conf_target

        entry = self.entries[idx]
        entry = self.e3pp.generate(entry) if entry.get("_e3pp") and not entry.get("_online_generated") else full_record(entry)
        if self.ref_v3_patch:
            entry = apply_ref_v3_patch(entry, self.ref_v3_patch)
        wave = self._read_waveform(entry)
        bucket = entry.get("bucket_canonical") or canonical_bucket(str(entry.get("bucket", "clean_mushaf")))

        if not self.train and entry.get("device") == "studio":
            bucket = "clean_mushaf"
        seam_spans = entry.get("seam_spans_ms") or []
        mask_margin = 80.
        if entry.get("kd_mask_40ms") is not None:
            zero = np.asarray(entry["kd_mask_40ms"]) < .5
            edges = np.flatnonzero(np.diff(np.r_[False, zero, False]))
            seam_spans = [(float(a*40), float(b*40)) for a,b in edges.reshape(-1, 2)]
            mask_margin = 0.  # E3++ already includes its 80 ms seam margin.
        flat_times = [float(t) for span in seam_spans for t in span[:2]]

        t_rec = self.teacher_store.get(entry.get("uid", "")) if (self.teacher_store and self.train and not entry.get("_online_generated")) else None
        pad_edges_ms: list[float] = []  # speech start/end on the padded clock, warped with the seams
        if self.train and self.augmenter is not None:
            rng = np.random.default_rng()
            # Pad before phone aug so room tone gets the same RIR/noise/EQ/AGC/clipping as speech.
            n_orig = len(wave)
            wave, lead_40, trail_40 = pad_lead_trail_silence(wave, rng, self.cfg)
            if lead_40 or trail_40:
                shift = lead_40 * 40.0
                flat_times = [t + shift for t in flat_times]
                pad_edges_ms = [shift, shift + n_orig * 1000.0 / SR]
                if t_rec is not None:
                    t_rec = pad_teacher_targets(t_rec, lead_40, trail_40)
            augmenter = self.kd_augmenter if t_rec is not None and not self.kd_warp_tempo else self.augmenter
            wave, warped_times, conf_val, _ = augmenter(wave, rng, bucket=bucket, times_ms=flat_times + pad_edges_ms)
            if len(warped_times) != len(flat_times) + len(pad_edges_ms):
                warped_times = flat_times + pad_edges_ms
            if pad_edges_ms:
                pad_edges_ms = warped_times[-2:]
                warped_times = warped_times[:-2]
            seam_spans = [(warped_times[i], warped_times[i + 1]) for i in range(0, len(warped_times), 2)]
        else:
            conf_val = snr_to_conf_target(None, is_clean_source=(bucket in ("clean_mushaf", "e3pp")))

        feats = compute_kaldi_fbank(wave)
        if self.train and self.cfg.get("spec_aug", True):
            feats = apply_spec_augment(feats, np.random.default_rng())

        T10 = int(feats.shape[0])
        T20 = max(1, (T10 - 7) // 2)
        T40 = (T20 + 1) // 2
        if t_rec is not None and self.kd_warp_tempo:
            t_rec = _warp_teacher_targets(t_rec, T40, T20)

        # Respect E3++ `kd_mask` (either explicit frame array or seam spans)
        kd_mask = build_kd_mask_from_seam_spans_ms(T40, seam_spans, margin_ms=mask_margin)
        if pad_edges_ms:  # no KD on synthetic padding; CTC alone teaches silence=blank there
            lead_f = int(pad_edges_ms[0] // 40.0)
            trail_f = int((len(wave) * 1000.0 / SR - pad_edges_ms[1]) // 40.0)
            kd_mask[:lead_f] = 0.0
            kd_mask[max(0, T40 - trail_f):] = 0.0

        # Post-augmentation reliability on the student's 20 ms grid (scalar or PhoneAug per-frame array)
        conf_20ms = conf_to_frames(conf_val, T20)

        target_ids = entry["target_ids"]
        raw_aux = (entry.get("aux") or {}) if self.cfg["vocab"] == "ref_v3" else {}
        aux_parsed = {f: parse_aux_sequence(raw_aux.get(f), len(target_ids)) for f in AUX_FIELDS}

        return {
            "uid": str(entry.get("uid", idx)),
            "bucket": bucket,
            "feats": feats,
            "target_ids": target_ids,
            "aux": aux_parsed,
            "conf_20ms": torch.from_numpy(conf_20ms),
            "kd_mask_40ms": torch.from_numpy(kd_mask),
            "teacher": t_rec,
            "canonical_ids": entry.get("canonical_ref_v3_ids"),
        }


def collate_student_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    import torch
    from torch.nn.utils.rnn import pad_sequence

    feats = pad_sequence([x["feats"] for x in items], batch_first=True, padding_value=FBANK_LOG_EPS)
    feat_lens = torch.tensor([x["feats"].shape[0] for x in items], dtype=torch.long)
    targets_list = [x["target_ids"] for x in items]
    ctc_targets_concat = torch.tensor([t for seq in targets_list for t in seq], dtype=torch.long)
    ctc_target_lens = torch.tensor([len(seq) for seq in targets_list], dtype=torch.long)
    kd_mask_40ms = pad_sequence([x["kd_mask_40ms"] for x in items], batch_first=True, padding_value=0.0)

    out: dict[str, Any] = {
        "uids": [x["uid"] for x in items],
        "buckets": [x["bucket"] for x in items],
        "feats": feats,
        "feat_lens": feat_lens,
        "ctc_targets_concat": ctc_targets_concat,
        "ctc_target_lens": ctc_target_lens,
        "targets_list": targets_list,
        "aux_list": [x["aux"] for x in items],
        "conf_20ms": pad_sequence([x["conf_20ms"] for x in items], batch_first=True, padding_value=0.0),
        "kd_mask_40ms": kd_mask_40ms,
        "canonical_ids": [x["canonical_ids"] for x in items],
        "teacher_batch": None,
    }

    # Collate extracted Super-Teacher targets if ALL items in the batch have them
    if all(x["teacher"] is not None for x in items):
        teachers = [x["teacher"] for x in items]
        tb: dict[str, Any] = {
            "lengths_40ms": torch.tensor([t["n_frames_40ms"] for t in teachers], dtype=torch.long),
            "lengths_20ms": torch.tensor([t["n_frames_20ms"] for t in teachers], dtype=torch.long),
            "log_probs_40ms": pad_sequence(
                [torch.from_numpy(t["log_probs_40ms"].astype("float32")) for t in teachers],
                batch_first=True,
                padding_value=0.0,
            ),
            "timing_ids_20ms": pad_sequence(
                [torch.from_numpy(t["timing_ids_20ms"].astype("int64")) for t in teachers],
                batch_first=True,
                padding_value=0,
            ),
            "gem_p1_20ms": pad_sequence(
                [torch.from_numpy(t["gem_p1_20ms"].astype("float32")) for t in teachers],
                batch_first=True,
                padding_value=0.0,
            ),
            "boundary_p_20ms": pad_sequence(
                [torch.from_numpy(t["boundary_p_20ms"].astype("float32")) for t in teachers],
                batch_first=True,
                padding_value=0.0,
            ),
            "conf_p_20ms": pad_sequence(
                [torch.from_numpy(t["conf_p_20ms"].astype("float32")) for t in teachers],
                batch_first=True,
                padding_value=0.9,
            ),
        }
        if all("timing_log_probs_20ms" in t for t in teachers):
            tb["timing_log_probs_20ms"] = pad_sequence(
                [torch.from_numpy(t["timing_log_probs_20ms"].astype("float32")) for t in teachers],
                batch_first=True,
                padding_value=0.0,
            )
        elif all("timing_topk_ids_20ms" in t for t in teachers):
            tb["timing_topk_ids_20ms"] = pad_sequence(
                [torch.from_numpy(t["timing_topk_ids_20ms"].astype("int64")) for t in teachers],
                batch_first=True,
                padding_value=0,
            )
            tb["timing_topk_p_20ms"] = pad_sequence(
                [torch.from_numpy(t["timing_topk_p_20ms"].astype("float32")) for t in teachers],
                batch_first=True,
                padding_value=0.0,
            )

        # Intermediate hidden states dict {layer_idx: [B, T40_max, D]}
        common_layers = set.intersection(*(set(t.get("hidden_40ms", {}).keys()) for t in teachers))
        if common_layers:
            tb["hidden_40ms"] = {
                layer: pad_sequence(
                    [torch.from_numpy(t["hidden_40ms"][layer].astype("float32")) for t in teachers],
                    batch_first=True,
                    padding_value=0.0,
                )
                for layer in sorted(common_layers)
            }

        for art in ("tafkheem", "ghunna", "qalqalah", "speech_state"):
            k = f"{art}_p_20ms"
            if all(k in t for t in teachers):
                tb[k] = pad_sequence(
                    [torch.from_numpy(t[k].astype("float32")) for t in teachers],
                    batch_first=True,
                    padding_value=0.0,
                )
        out["teacher_batch"] = tb

    return out


# ---------------------------------------------------------------------------
# Dev-Only Multi-Chunk Evaluation (Primary + Inter1 + Minimal-Pair Retention)
# ---------------------------------------------------------------------------

def dev_alignment_counts(hyp: list[int], ref: list[int], boundary_id: int | None = None) -> dict:
    """Optimal Levenshtein alignment counts for dev diagnostics.

    Uses C++ rapidfuzz when installed (1000x faster on 3.5-min lab-practice
    sessions, preventing multi-minute rank-0 stalls during DDP eval), with a
    pure-Python DP fallback. Boundary precision counts correctly aligned CTC
    `|` tokens, not timestamps.
    """
    predicted_boundaries = hyp.count(boundary_id) if boundary_id is not None else 0
    try:
        from rapidfuzz.distance import Levenshtein
        ops = Levenshtein.editops(ref, hyp)
        deletions = 0
        changed_ref: set[int] = set()
        for op in ops:
            if op.tag == "delete":
                deletions += 1
                changed_ref.add(op.src_pos)
            elif op.tag == "replace":
                changed_ref.add(op.src_pos)
        if boundary_id is not None:
            correct_boundaries = sum(
                1 for idx, tok in enumerate(ref) if tok == boundary_id and idx not in changed_ref
            )
        else:
            correct_boundaries = 0
        return {
            "deletions": deletions,
            "correct_boundaries": correct_boundaries,
            "predicted_boundaries": predicted_boundaries,
        }
    except ImportError:
        pass
    dp = [list(range(len(hyp)+1))]
    for i, target in enumerate(ref, 1):
        row = [i]
        for j, token in enumerate(hyp, 1):
            row.append(min(dp[i-1][j-1] + (target != token), dp[i-1][j]+1, row[-1]+1))
        dp.append(row)
    i, j, deletions, correct_boundaries = len(ref), len(hyp), 0, 0
    while i or j:
        if i and j and dp[i][j] == dp[i-1][j-1] + (ref[i-1] != hyp[j-1]):
            correct_boundaries += int(boundary_id is not None and ref[i-1] == hyp[j-1] == boundary_id)
            i, j = i-1, j-1
        elif i and dp[i][j] == dp[i-1][j]+1:
            deletions += 1
            i -= 1
        else:
            j -= 1
    return {"deletions": deletions, "correct_boundaries": correct_boundaries,
            "predicted_boundaries": predicted_boundaries}


def evaluate_student_split(
    model,
    entries: list[dict[str, Any]],
    cfg: dict[str, Any],
    device,
    *,
    chunk: int = 16,
    left: int = 128,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Streaming-equivalent eval of `log_probs` & `inter1_log_probs` on one allowed dev split."""
    import torch
    from v2_teacher_model import corpus_per, ctc_greedy_decode, edit_distance

    if not entries:
        return {"clips": 0, "chunk": chunk, "left": left, "per_full": None, "per_phone": None}

    cap = int(cfg.get("eval_max_per_split", 1500))
    # Cap scorable rows: unscored rows (planted mistakes, raw field sessions) can fill the head of a split.
    scorable = [e for e in entries if e.get("target_ids")]
    unscored = len(entries) - len(scorable)
    subset = scorable[:cap] if cap > 0 else scorable
    if not subset:
        return {"clips": 0, "unscored_no_as_said": unscored, "per_full": None, "per_phone": None}
    ds = StudentV2Dataset(subset, cfg, train=False, teacher_store=None, synthetic=synthetic)
    sampler = BucketBalancedBatchSampler(
        subset, bucket_weights=DEFAULT_FINETUNE_BUCKET_WEIGHTS, max_batch_s=600.0, shuffle=False
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=collate_student_batch,
        num_workers=0 if synthetic else min(4, int(cfg.get("num_workers", 4))),
    )

    was_training = model.training
    model.eval()
    model.streaming_eval(chunk=chunk, left=left)

    pairs: list[tuple[list[int], list[int]]] = []
    inter1_pairs: list[tuple[list[int], list[int]]] = []
    studio_pairs, phone_pairs = [], []
    deletions = correct_boundaries = predicted_boundaries = 0
    boundary_id = 1 if cfg["vocab"] == "ref_v3" else None
    mp_total = mp_faithful = mp_canon = 0
    inter1_mp_faithful = inter1_mp_canon = 0

    use_bf16 = device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            feats = batch["feats"].to(device, non_blocking=True)
            feat_lens = batch["feat_lens"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(feats, feat_lens)
            pred = out["log_probs"].argmax(dim=-1).cpu()
            lens_40 = out["lengths_40ms"].cpu().tolist()
            has_inter1 = "inter1_log_probs" in out
            inter1_pred = out["inter1_log_probs"].argmax(dim=-1).cpu() if has_inter1 else None

            for b, (t40, ref_ids) in enumerate(zip(lens_40, batch["targets_list"])):
                hyp = ctc_greedy_decode(pred[b, :t40])
                pairs.append((hyp, ref_ids))
                bucket = batch["buckets"][b]
                if bucket == "clean_mushaf":
                    studio_pairs.append((hyp, ref_ids))
                elif bucket == "phone_crowd":
                    phone_pairs.append((hyp, ref_ids))
                aligned = dev_alignment_counts(hyp, ref_ids, boundary_id)
                correct_boundaries += aligned["correct_boundaries"]
                predicted_boundaries += aligned["predicted_boundaries"]
                phone_hyp = [t for t in hyp if t != boundary_id]
                phone_ref = [t for t in ref_ids if t != boundary_id]
                deletions += dev_alignment_counts(phone_hyp, phone_ref)["deletions"]
                ihyp = ctc_greedy_decode(inter1_pred[b, :t40]) if inter1_pred is not None else None
                if ihyp is not None:
                    inter1_pairs.append((ihyp, ref_ids))

                canon = batch["canonical_ids"][b]
                if canon:
                    mp_total += 1
                    d_act, d_can = edit_distance(hyp, ref_ids), edit_distance(hyp, canon)
                    if d_act < d_can:
                        mp_faithful += 1
                    elif d_can < d_act:
                        mp_canon += 1
                    if ihyp is not None:
                        di_act, di_can = edit_distance(ihyp, ref_ids), edit_distance(ihyp, canon)
                        if di_act < di_can:
                            inter1_mp_faithful += 1
                        elif di_can < di_act:
                            inter1_mp_canon += 1

    model.training_mode()
    if was_training:
        model.train()

    strip_wb = cfg.get("vocab", "ref_v3") == "ref_v3"
    res: dict[str, Any] = {
        "clips": len(pairs),
        "unscored_no_as_said": unscored,
        "chunk": chunk,
        "left": left,
        "per_studio": round(corpus_per(studio_pairs, strip_word_boundary=strip_wb), 5) if studio_pairs else None,
        "per_phone_audio": round(corpus_per(phone_pairs, strip_word_boundary=strip_wb), 5) if phone_pairs else None,
        "deletion_count": deletions,
        "word_boundary_precision": correct_boundaries / predicted_boundaries if predicted_boundaries else None,
        "per_full": round(corpus_per(pairs, strip_word_boundary=False), 5),
        "per_phone": round(corpus_per(pairs, strip_word_boundary=strip_wb), 5),
    }
    if inter1_pairs:
        res["inter1_per_phone"] = round(corpus_per(inter1_pairs, strip_word_boundary=strip_wb), 5)
    if mp_total > 0:
        res["e1b_total"] = mp_total
        res["e1b_faithful_rate"] = round(mp_faithful / mp_total, 4)
        res["e1b_canon_rate"] = round(mp_canon / mp_total, 4)
        if inter1_pairs:
            res["inter1_e1b_faithful_rate"] = round(inter1_mp_faithful / mp_total, 4)
            res["inter1_e1b_canon_rate"] = round(inter1_mp_canon / mp_total, 4)
    return res


# ---------------------------------------------------------------------------
# Optimizer, Initialization & Checkpoint Averaging
# ---------------------------------------------------------------------------

def build_optimizer_and_scheduler(model, cfg: dict[str, Any], total_steps: int):
    """Use icefall `ScaledAdam` + `Eden` on Modal, or `AdamW` + cosine fallback locally."""
    import torch

    try:
        from icefall.utils import get_parameter_groups_with_lrs  # type: ignore
        from optim import Eden, ScaledAdam  # type: ignore

        opt = ScaledAdam(
            get_parameter_groups_with_lrs(model, lr=float(cfg["base_lr"]), include_names=True),
            lr=float(cfg["base_lr"]),
            clipping_scale=float(cfg["clipping_scale"]),
        )
        sched = Eden(opt, int(cfg["lr_batches"]), float(cfg["lr_epochs"]))
        return opt, sched, "scaled_adam_eden"
    except ImportError:
        lr = min(float(cfg["base_lr"]), 1e-3)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        warmup = max(1, min(100, total_steps // 5))
        total = max(warmup + 1, total_steps)

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return float(step + 1) / float(warmup)
            prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return opt, sched, "adamw_cosine"


def apply_init_weights(model, cfg: dict[str, Any]) -> dict[str, Any]:
    """Initialize student encoder weights per Ablation 1 (`scratch|librispeech|arabic_pretrain`)."""
    import torch
    from v2_student_model import LIBRISPEECH_M_INIT, load_encoder_weights_from_state_dict

    init_mode = str(cfg.get("init", "scratch")).strip().lower()
    if init_mode in ("", "scratch"):
        return {"init": "scratch", "loaded_keys": 0}

    if init_mode in ("librispeech", "librispeech-m"):
        if cfg["size"] != "full":
            raise ValueError("--init librispeech only applies to --size full (Zipformer2-M)")
        from huggingface_hub import hf_hub_download

        repo, filename = LIBRISPEECH_M_INIT
        ckpt_file = hf_hub_download(repo, filename)
        sd = torch.load(ckpt_file, map_location="cpu", weights_only=False)["model"]
        info = load_encoder_weights_from_state_dict(model, sd)
        return {"init": "librispeech", "source": f"{repo}/{filename}", **info}

    if init_mode in ("arabic_pretrain", "checkpoint"):
        ckpt_path = str(cfg.get("init_ckpt", "")).strip()
        if not ckpt_path or not Path(ckpt_path).exists():
            raise FileNotFoundError(f"--init {init_mode} requires existing --init-ckpt, got '{ckpt_path}'")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        # In learner_adapt stage, load the full model (encoder + every trained head); in finetune from
        # arabic_pretrain, encoder only. Causal-teacher projectors depend on that run's teacher.
        prefixes = (("encoder_embed.", "encoder.", "ctc_output.", "inter1_", "aux_", "timing_", "gem_", "boundary_",
                     "conf_", "speech_state_", "articulatory_adapter.", "tafkheem_", "ghunna_", "qalqalah_",
                     "hidden_projectors.")
                    if cfg.get("stage") == "learner_adapt" else ("encoder_embed.", "encoder."))
        info = load_encoder_weights_from_state_dict(model, sd, prefixes=prefixes)
        return {"init": init_mode, "source": ckpt_path, **info}

    raise ValueError(f"Unknown --init '{init_mode}'. Expected scratch|librispeech|arabic_pretrain|checkpoint")


def average_last_k_checkpoints(ckpt_paths: list[Path], out_path: Path) -> Path:
    import torch
    from v2_teacher_model import average_state_dicts

    loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    avg_sd = average_state_dicts([ck["model"] for ck in loaded])
    latest = loaded[-1]
    merged_sources: dict[str, dict[str, Any]] = {}
    for ck in loaded:
        for src in ck.get("training_sources") or ck.get("trainingSources") or []:
            if isinstance(src, dict) and src.get("id"):
                merged_sources[str(src["id"])] = dict(src)
            elif isinstance(src, str) and src:
                merged_sources.setdefault(src, {"id": src, "license": "unknown", "manifestSha256": None})
    payload = {
        "model": avg_sd,
        "student_config": latest["student_config"],
        "cfg": latest["cfg"],
        "state": latest["state"],
        "averaged_from": [p.name for p in ckpt_paths],
        "training_sources": [merged_sources[k] for k in sorted(merged_sources)],
    }
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Build StudentConfig & LossWeights from Unified Config Dict
# ---------------------------------------------------------------------------

def build_student_and_criterion(cfg: dict[str, Any], *, causal_teacher=None):
    from v2_student_model import (
        StudentConfig,
        StudentDistillationCriterion,
        StudentLossWeights,
        TilawaV2Student,
        parse_hidden_spec,
        parse_int_tuple,
    )

    cfg = resolve_config(cfg)
    stage = str(cfg.get("stage", "finetune")).lower()
    kd_mode = "none" if stage == "pretrain_arabic" else str(cfg.get("kd_mode", "posterior_hidden")).lower()

    teacher_hidden_spec: dict[int, int] = {}
    if kd_mode == "posterior_hidden" and float(cfg.get("hidden_kd_weight", 0.0)) > 0.0:
        teacher_hidden_spec = parse_hidden_spec(
            cfg.get("teacher_hidden_layers", "12"),
            cfg.get("teacher_hidden_dim", "256"),
        )

    causal_hidden_spec: dict[int, int] = {}
    if causal_teacher is not None and float(cfg.get("causal_hidden_kd_weight", 0.0)) > 0.0:
        ct_dims = causal_teacher.encoder_dims
        causal_hidden_spec = {3: ct_dims[3], -1: causal_teacher.full_dim}

    use_aux = False if stage == "pretrain_arabic" else bool(cfg.get("use_aux_20ms", True))
    scfg = StudentConfig(
        profile=str(cfg["size"]),
        vocab=str(cfg["vocab"]),
        chunk_sizes=parse_int_tuple(cfg["dynamic_chunks"]),
        left_context_frames=parse_int_tuple(cfg["dynamic_left"]),
        use_inter1=bool(cfg.get("use_inter1", True)),
        inter1_stack_idx=int(cfg.get("inter1_stack_idx", 1)),
        use_aux_20ms=use_aux,
        enable_articulatory_heads=bool(cfg.get("enable_articulatory", True)) and use_aux,
        enable_speech_state=bool(cfg.get("enable_speech_state", True)) and use_aux,
        articulatory_adapter=bool(cfg.get("articulatory_adapter", False)),
        detach_articulatory_backbone=bool(cfg.get("detach_articulatory_backbone", False)),
        head_dropout=float(cfg.get("head_dropout", 0.1)),
        warmup_batches=float(cfg.get("warmup_batches", 4000.0)),
        teacher_hidden_spec=teacher_hidden_spec,
        causal_hidden_spec=causal_hidden_spec,
    )
    model = TilawaV2Student(scfg)

    lw = StudentLossWeights(
        ctc=float(cfg.get("w_ctc", 1.0)),
        inter1_ctc=float(cfg.get("w_inter1", 0.3)) if scfg.use_inter1 else 0.0,
        fastemit_lambda=float(cfg.get("fastemit_lambda", 0.0)),
        kd_mode=kd_mode,
        kd_weight=float(cfg.get("kd_weight", 0.5)) if kd_mode != "none" else 0.0,
        kd_delays=parse_int_tuple(cfg.get("kd_delays", "0")),
        kd_temperature=float(cfg.get("kd_temp_start", 1.0)),
        hard_phone_weight=float(cfg.get("hard_phone_weight", 1.0)),
        hidden_kd_weight=float(cfg.get("hidden_kd_weight", 0.25)) if kd_mode == "posterior_hidden" else 0.0,
        timing=float(cfg.get("w_timing", 0.25)),
        gem=float(cfg.get("w_gem", 0.15)),
        boundary=float(cfg.get("w_boundary", 0.15)),
        conf=float(cfg.get("w_conf", 0.10)),
        tafkheem=float(cfg.get("w_tafkheem", 0.05)),
        ghunna=float(cfg.get("w_ghunna", 0.05)),
        qalqalah=float(cfg.get("w_qalqalah", 0.05)),
        speech_state=float(cfg.get("w_speech_state", 0.10)),
        causal_kd_weight=float(cfg.get("causal_kd_weight", 0.5)),
        causal_inter1_kd_weight=float(cfg.get("causal_inter1_kd_weight", 0.25)),
        causal_hidden_kd_weight=float(cfg.get("causal_hidden_kd_weight", 0.25)),
        causal_aux_kd_weight=float(cfg.get("causal_aux_kd_weight", 0.30)),
        aux_warmup_steps=int(cfg.get("aux_warmup_steps", 0)),
        aux_ramp_steps=int(cfg.get("aux_ramp_steps", 0)),
    )
    return model, StudentDistillationCriterion(lw)


# ---------------------------------------------------------------------------
# Synthetic Smoke Fixtures & Core DDP Worker Loop
# ---------------------------------------------------------------------------

def make_synthetic_smoke_entries(
    n_train: int = 12,
    n_dev: int = 4,
    *,
    vocab: str = "ref_v3",
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    buckets = ("phone_crowd", "clean_mushaf", "e3pp", "broad_arabic")
    base_ids = [3, 32, 13, 25, 32, 1, 24, 34, 27, 32, 1, 11, 31, 7, 25, 34, 26, 32]
    alt_ids = list(base_ids)
    alt_ids[13] = 27

    train_entries = []
    for i in range(n_train):
        b = buckets[i % len(buckets)]
        L = len(base_ids)
        train_entries.append({
            "uid": f"smoke-student-train-{i:04d}",
            "bucket": b,
            "bucket_canonical": b,
            "source": "help_v1_train" if i % 4 == 0 else "smoke_synthetic",
            "reciter_id": f"smoke_reciter_{i % 3}",
            "surah": 1,
            "ayah": 1,
            "duration_s": 1.6 + 0.1 * (i % 4),
            "target_ids": list(base_ids),
            "ref_v3_ids": list(base_ids),
            "aux": None if b == "broad_arabic" else {
                "gem": "0" * 6 + "1" + "0" * (L - 7),
                "tafkheem": "0" * 11 + "2" + "0" * (L - 12),
                "ghunna": "0" * 3 + "1" + "0" * (L - 4),
                "qalqalah": "0" * L,
            },
            "seam_spans_ms": [(400.0, 600.0)] if b == "e3pp" else [],
        })

    dev_entries = []
    for i in range(n_dev):
        e: dict[str, Any] = {
            "uid": f"smoke-student-dev-{i:04d}",
            "bucket": "e3pp" if i % 2 == 1 else "clean_mushaf",
            "bucket_canonical": "e3pp" if i % 2 == 1 else "clean_mushaf",
            "source": "smoke_synthetic",
            "reciter_id": "smoke_dev_reciter",
            "duration_s": 1.8,
            "target_ids": list(alt_ids if i % 2 == 1 else base_ids),
            "ref_v3_ids": list(alt_ids if i % 2 == 1 else base_ids),
        }
        if i % 2 == 1:
            e["canonical_ref_v3_ids"] = list(base_ids)
        dev_entries.append(e)

    return train_entries, {"gold-dev": dev_entries}


def run_ddp_worker(cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = resolve_config(cfg)
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from v2_student_model import kd_temperature_at, load_student_checkpoint, parse_int_tuple
    from v2_teacher_model import verify_ref_v3_json

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed = world_size > 1
    is_main = rank == 0

    if is_distributed:
        import datetime
        dist.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo",
            timeout=datetime.timedelta(minutes=60),
        )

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

    def emit(event: str, **kw: Any) -> None:
        if not is_main:
            return
        rec = {"event": event, "t": round(time.time(), 3), **kw}
        line = json.dumps(rec, ensure_ascii=False)
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(line + "\n")

    if cfg.get("vocab", "ref_v3") == "ref_v3" and Path(cfg.get("ref_v3_path", "")).exists():
        verify_ref_v3_json(cfg["ref_v3_path"])

    use_synthetic = bool(cfg.get("smoke")) and not Path(cfg["manifest_path"]).exists()
    if use_synthetic:
        train_entries, dev_splits = make_synthetic_smoke_entries(vocab=cfg["vocab"])
        data_stats = {"synthetic_smoke": True, "train_clips": len(train_entries), "dev_counts": {k: len(v) for k, v in dev_splits.items()}}
    else:
        train_entries, dev_splits, data_stats = load_corpus_entries(cfg)

    if not train_entries:
        raise RuntimeError(f"No training entries at manifest={cfg['manifest_path']} shards={cfg['shards_root']}.")

    bucket_weights = resolve_stage_bucket_weights(cfg)
    if cfg["vocab"] == "legacy_43" and bucket_weights.get("e3pp", 0) > 0:
        raise ValueError("legacy_43 online E3++ needs native as-said targets; set e3pp_word_ratio=0")
    if not use_synthetic:
        train_entries, dev_splits = prepare_training_data(train_entries, dev_splits, cfg,
            e3pp=float(bucket_weights.get("e3pp", 0)) > 0)
        if cfg["vocab"] == "legacy_43" or cfg.get("require_legacy_targets"):
            for rows in dev_splits.values():
                for row in rows:
                    native = normalize_target_ids(row, "legacy_43", cfg["ref_v2_path"])
                    if cfg["vocab"] == "legacy_43":
                        row["target_ids"] = native
                        # Explicit legacy canonical labels permit native E1b scoring.
                        row["canonical_ref_v3_ids"] = row.get("canonical_legacy_43_ids")
                    elif not native:
                        row["target_ids"] = []
        if cfg.get("phase2_dev_only"):
            from v2_training_data import DEV_SUITES
            if set(dev_splits) - DEV_SUITES:
                raise ValueError("Phase 2 evaluation requires explicit allowed dev splits")
    data_stats["dev_counts"] = {name: len(rows) for name, rows in dev_splits.items()}
    emit("data", stage=cfg["stage"], bucket_weights=bucket_weights, world_size=world_size, device=str(device),
         online_e3pp=sum(bool(e.get("_e3pp")) for e in train_entries), **data_stats)

    # Optional frozen Causal `Tilawa-v2-full` teacher for Phase 3 `lite` dual-teacher distillation
    inherited_sources: list[Any] = []
    init_ckpt_path = str(cfg.get("init_ckpt", "")).strip()
    if init_ckpt_path and Path(init_ckpt_path).exists():
        init_ck = torch.load(init_ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(init_ck, dict):
            inherited_sources.extend(init_ck.get("training_sources") or init_ck.get("trainingSources") or [])

    causal_teacher = None
    ct_path = str(cfg.get("causal_teacher_ckpt", "")).strip()
    if ct_path:
        causal_teacher, ct_ck = load_student_checkpoint(ct_path, map_location="cpu", strict=False)
        if isinstance(ct_ck, dict):
            inherited_sources.extend(ct_ck.get("training_sources") or ct_ck.get("trainingSources") or [])
        causal_teacher = causal_teacher.to(device).eval()
        for p in causal_teacher.parameters():
            p.requires_grad = False
        emit("causal_teacher", ckpt=ct_path, profile=causal_teacher.config.profile, **causal_teacher.parameter_summary())

    training_sources = collect_training_sources(train_entries, cfg, inherited=inherited_sources)
    emit("training_sources", count=len(training_sources), sources=training_sources)

    # Optional extracted Super-Teacher target store(s): comma-separated dirs combine clean + reclaimed targets.
    teacher_store = None
    if str(cfg["stage"]).lower() != "pretrain_arabic" and str(cfg["kd_mode"]).lower() != "none":
        raw_tdirs = [d.strip() for d in str(cfg.get("teacher_targets_dir") or "").split(",") if d.strip()]
        tdirs = [d for d in raw_tdirs if Path(d).exists()]
        if tdirs:
            ldir = str(cfg.get("learner_targets_dir") or "")
            extra = list(tdirs[1:])
            if str(cfg["stage"]).lower() == "learner_adapt" and ldir and Path(ldir).exists():
                extra.append(ldir)
            teacher_store = TeacherTargetStore(tdirs[0], extra_dirs=extra)
            # Collation drops KD for any batch with one uncovered row, so a UID gap
            # (e.g. corpus regenerated after extraction) silently disables KD.
            cached = [e for e in train_entries if not e.get("_e3pp")]
            covered = sum(str(e.get("uid", "")) in teacher_store for e in cached)
            emit("teacher_targets", dir=tdirs[0], extra_dirs=extra, indexed_uids=len(teacher_store),
                 train_rows=len(cached), covered_rows=covered, coverage=round(covered / max(1, len(cached)), 4))

    raw_model, criterion = build_student_and_criterion(cfg, causal_teacher=causal_teacher)
    raw_model = raw_model.to(device)
    init_info = apply_init_weights(raw_model, cfg)
    emit("model", profile=raw_model.config.profile, vocab=raw_model.config.vocab, init=init_info, **raw_model.parameter_summary())

    model = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=True) if is_distributed else raw_model

    sampler = BucketBalancedBatchSampler(
        train_entries,
        bucket_weights=bucket_weights,
        e3pp_mode_weights=cfg.get("e3pp_mode_weights"),
        max_batch_s=float(cfg["max_batch_s_per_gpu"]),
        rank=rank,
        world_size=world_size,
        seed=int(cfg["seed"]),
        shuffle=True,
        duration_pad_s=(min(2.0, float(cfg.get("lead_trail_sil_max_s", 1.5)))
                        if float(cfg.get("lead_trail_sil_p", 0.0)) > 0 else 0.0),
        max_clip_s=float(cfg["max_clip_s"]),
    )
    grad_accum = max(1, int(cfg["grad_accum"]))
    steps_per_epoch = max(1, len(sampler) // grad_accum)
    planned_steps = int(cfg["max_steps"]) if int(cfg["max_steps"]) > 0 else steps_per_epoch * int(cfg["epochs"])

    opt, sched, opt_kind = build_optimizer_and_scheduler(raw_model, cfg, planned_steps)
    emit("optim", kind=opt_kind, base_lr=cfg["base_lr"], planned_steps=planned_steps)

    state: dict[str, Any] = {"epoch": 0, "step": 0, "skipped_nonfinite": 0}
    rolling_ckpts: list[Path] = []
    latest_ckpt = run_dir / "ckpt.pt"
    if latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        training_sources = collect_training_sources(
            train_entries, cfg,
            inherited=training_sources + (ck.get("training_sources") or ck.get("trainingSources") or []),
        )
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        rolling_ckpts = [Path(p) for p in ck.get("rolling_ckpts", []) if Path(p).exists()]
        emit("resume", **state)

    def commit_student_vol() -> None:
        if modal is not None and not modal.is_local():
            try:
                student_vol.commit()
            except Exception:
                pass

    def save_checkpoint(tag: str | None = None) -> Path | None:
        if not is_main:
            return None
        payload = {
            "model": raw_model.state_dict(),
            "student_config": raw_model.config.to_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "state": dict(state),
            "cfg": cfg,
            "rolling_ckpts": [str(p) for p in rolling_ckpts],
            "training_sources": training_sources,
        }
        tmp = latest_ckpt.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, latest_ckpt)
        tagged_path = None
        if tag:
            tagged_path = run_dir / f"ckpt_{tag}.pt"
            tmp2 = tagged_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp2)
            os.replace(tmp2, tagged_path)
        commit_student_vol()
        return tagged_path

    def run_dev_eval(eval_tag: str) -> dict[str, Any]:
        if not is_main:
            return {}
        eval_chunks = parse_int_tuple(cfg.get("eval_chunks", "16,24"))
        eval_lefts = parse_int_tuple(cfg.get("eval_lefts") or str(int(cfg.get("eval_left", 128))))
        summary: dict[str, Any] = {"step": state["step"], "epoch": state["epoch"], "splits": {}}
        for split_name, split_entries in dev_splits.items():
            summary["splits"][split_name] = {}
            for ch in eval_chunks:
                for lf in eval_lefts:
                    res = evaluate_student_split(
                        raw_model, split_entries, cfg, device, chunk=ch, left=lf, synthetic=use_synthetic
                    )
                    summary["splits"][split_name][f"c{ch}_l{lf}"] = res
        (run_dir / f"eval-{eval_tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        emit("eval", tag=eval_tag, **summary)
        commit_student_vol()
        return summary

    ds = StudentV2Dataset(train_entries, cfg, train=True, teacher_store=teacher_store, synthetic=use_synthetic)
    emit("aug", phone_aug=ds.augmenter.enabled, bank_dir=cfg.get("aug_bank_dir"),
         hook="v2_phone_aug" if ds.augmenter.v2_phone_aug is not None else "builtin", **ds.augmenter.bank_counts)
    use_bf16 = device.type == "cuda"
    eval_results: dict[str, Any] = {}
    max_steps = int(cfg["max_steps"])

    model.train()
    seen_s = 0.0
    t_tick = time.time()

    while state["epoch"] < int(cfg["epochs"]):
        if max_steps > 0 and state["step"] >= max_steps:
            break
        sampler.set_epoch(state["epoch"])
        if ds.e3pp:
            ds.e3pp.epoch = state["epoch"]
        if opt_kind == "scaled_adam_eden":
            sched.step_epoch(state["epoch"])

        loader = torch.utils.data.DataLoader(
            ds,
            batch_sampler=sampler,
            collate_fn=collate_student_batch,
            num_workers=0 if use_synthetic else int(cfg["num_workers"]),
            pin_memory=(device.type == "cuda"),
        )
        opt.zero_grad(set_to_none=True)
        accum_count = 0

        for batch in loader:
            if max_steps > 0 and state["step"] >= max_steps:
                break

            # Deterministic per-step dynamic multi-chunk sampling (synchronized across DDP ranks!)
            step_rng = random.Random(int(cfg["seed"]) + state["step"] * 131 + accum_count)
            cs, lf, _ = raw_model.sample_chunk_config(step_rng)
            raw_model.set_chunk_override(cs, lf)

            if state["step"] % 10 == 0:
                raw_model.set_batch_count(state["step"] * float(cfg["max_batch_s_per_gpu"]) * world_size / 600.0)

            feats = batch["feats"].to(device, non_blocking=True)
            feat_lens = batch["feat_lens"].to(device, non_blocking=True)

            # Optional frozen Causal `Tilawa-v2-full` teacher on the EXACT same chunk config!
            ct_out = None
            if causal_teacher is not None:
                causal_teacher.set_chunk_override(cs, lf)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    ct_out = causal_teacher(feats, feat_lens, return_raw_taps=True)

            need_hidden = len(raw_model.hidden_projectors) > 0 or len(raw_model.causal_hidden_projectors) > 0
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(feats, feat_lens, return_hidden_states=need_hidden)

            criterion.w.kd_temperature = kd_temperature_at(
                state["step"], planned_steps, float(cfg["kd_temp_start"]), float(cfg["kd_temp_end"]),
                str(cfg["kd_temp_schedule"]),
            )
            loss_dict = criterion(
                outputs,
                batch["ctc_targets_concat"],
                batch["ctc_target_lens"],
                targets_list=batch["targets_list"],
                aux_list=batch["aux_list"],
                conf_20ms=batch["conf_20ms"],
                teacher_batch=batch["teacher_batch"],
                causal_teacher_outputs=ct_out,
                kd_mask_40ms=batch["kd_mask_40ms"],
                step=state["step"],
            )
            loss = loss_dict["loss"] / grad_accum
            if not torch.isfinite(loss):
                state["skipped_nonfinite"] = state.get("skipped_nonfinite", 0) + 1
                opt.zero_grad(set_to_none=True)
                accum_count = 0
                emit("skip_nonfinite", **state)
                if state["skipped_nonfinite"] > 100:
                    raise RuntimeError("Aborting: >100 consecutive/total non-finite student losses")
                continue

            loss.backward()
            accum_count += 1
            seen_s += float(batch["feat_lens"].sum().item()) / 100.0

            if accum_count >= grad_accum:
                if opt_kind != "scaled_adam_eden":
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if opt_kind == "scaled_adam_eden":
                    sched.step_batch(state["step"])
                else:
                    sched.step()
                state["step"] += 1
                accum_count = 0

                if state["step"] % int(cfg["log_every"]) == 0 or state["step"] == 1:
                    el = max(1e-3, time.time() - t_tick)
                    lr_now = sched.get_last_lr()[0] if hasattr(sched, "get_last_lr") else opt.param_groups[0]["lr"]
                    emit(
                        "train",
                        epoch=state["epoch"],
                        step=state["step"],
                        chunk=cs,
                        left=lf,
                        lr=round(float(lr_now), 7),
                        kd_temp=round(criterion.w.kd_temperature, 4),
                        audio_x_rt=round(seen_s / el, 1),
                        **{k: round(float(v.detach()), 5) for k, v in loss_dict.items() if k != "frames_40ms"},
                    )
                    seen_s, t_tick = 0.0, time.time()

                if int(cfg["ckpt_every"]) > 0 and state["step"] % int(cfg["ckpt_every"]) == 0:
                    save_checkpoint()

                if int(cfg["eval_every"]) > 0 and state["step"] % int(cfg["eval_every"]) == 0:
                    eval_results = run_dev_eval(f"step-{state['step']}")

        state["epoch"] += 1
        if cfg.get("eval_each_epoch", True) and dev_splits:
            eval_results = run_dev_eval(f"epoch-{state['epoch']}")
        if is_distributed:
            dist.barrier()
        ep_path = save_checkpoint(tag=f"epoch_{state['epoch']:02d}")
        if is_main and ep_path is not None:
            rolling_ckpts.append(ep_path)
            keep_k = max(1, int(cfg.get("avg_last_k", 3)))
            if len(rolling_ckpts) > keep_k:
                rolling_ckpts = rolling_ckpts[-keep_k:]

    avg_path: Path | None = None
    if is_main and len(rolling_ckpts) >= 2:
        avg_path = run_dir / f"ckpt_avg{len(rolling_ckpts)}.pt"
        average_last_k_checkpoints(rolling_ckpts, avg_path)
        ck_avg = torch.load(avg_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck_avg["model"])
        emit("checkpoint_avg", path=str(avg_path), sources=[p.name for p in rolling_ckpts])

    final_eval = run_dev_eval("final") if dev_splits else eval_results
    summary = {
        "name": cfg["name"],
        "size": cfg["size"],
        "stage": cfg["stage"],
        "step": state["step"],
        "epoch": state["epoch"],
        "ckpt_latest": str(latest_ckpt),
        "ckpt_avg": str(avg_path) if avg_path else None,
        "training_sources": training_sources,
        "final_eval": final_eval,
    }
    if is_main:
        emit("done", **summary)

    if is_distributed:
        dist.destroy_process_group()
    return summary


# ---------------------------------------------------------------------------
# Modal Remote Entrypoints (8x H100 DDP & 1x GPU Smoke)
# ---------------------------------------------------------------------------

if modal is not None:
    def _stage_targets_once(src_dir: Path, cache_root: Path, label: str) -> str:
        """Copy a target store onto local SSD once per warm container; returns the staged dir."""
        import shutil
        from v2_training_data import stage_teacher_targets
        man_file = src_dir / "manifest.json"
        sig_src = man_file.read_bytes() if man_file.exists() else str(src_dir).encode()
        cache_key = hashlib.sha1(str(src_dir).encode() + b"\0" + sig_src).hexdigest()[:16]
        cache_dir = cache_root / cache_key
        ready_flag = cache_dir / ".READY"
        if ready_flag.exists():
            print(json.dumps({"event": f"{label}_cache_hit", "dir": str(cache_dir)}), flush=True)
            return str(cache_dir)
        if cache_root.exists():
            shutil.rmtree(cache_root, ignore_errors=True)
        tmp_dir = cache_root / f"{cache_key}.tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        staged = stage_teacher_targets(src_dir, tmp_dir)
        os.replace(tmp_dir, cache_dir)
        ready_flag.write_text(cache_key, encoding="utf-8")
        print(json.dumps({"event": f"{label}_staged", **staged, "dir": str(cache_dir)}), flush=True)
        return str(cache_dir)

    def _launch_torchrun(cfg: dict[str, Any], nproc: int) -> dict[str, Any]:
        data_vol.reload()
        student_vol.reload()
        cfg = dict(cfg)
        # Stage once per warm container onto local SSD (supports comma-separated clean + reclaimed stores).
        if (str(cfg.get("stage", "")).lower() != "pretrain_arabic" and
                str(cfg.get("kd_mode", "none")).lower() != "none" and
                cfg.get("teacher_targets_dir")):
            raw_tdirs = [d.strip() for d in str(cfg["teacher_targets_dir"]).split(",") if d.strip()]
            staged_tdirs = [
                _stage_targets_once(Path(d), Path(f"/tmp/tilawa-teacher-targets-cache-{i}"), f"teacher_targets_{i}")
                if Path(d).exists() else d
                for i, d in enumerate(raw_tdirs)
            ]
            cfg["teacher_targets_dir"] = ",".join(staged_tdirs)
        # Learner targets get their own cache root, so they never evict the primary cache.
        if (str(cfg.get("stage", "")).lower() == "learner_adapt" and
                cfg.get("learner_targets_dir") and Path(cfg["learner_targets_dir"]).exists()):
            cfg["learner_targets_dir"] = _stage_targets_once(
                Path(cfg["learner_targets_dir"]), Path("/tmp/tilawa-learner-targets-cache"), "learner_targets")
        return _run_torchrun(cfg, nproc)

    def _run_torchrun(cfg: dict[str, Any], nproc: int) -> dict[str, Any]:
        cfg_file = Path(f"/tmp/v2_student_cfg_{cfg['name']}.json")
        cfg_file.write_text(json.dumps(cfg), encoding="utf-8")
        cmd = [
            "torchrun",
            "--standalone",
            f"--nproc_per_node={nproc}",
            "/root/v2_student_train.py",
            "--worker-config",
            str(cfg_file),
        ]
        subprocess.run(cmd, check=True)
        student_vol.commit()
        final_eval = Path(cfg["out_root"]) / cfg["name"] / "eval-final.json"
        return json.loads(final_eval.read_text(encoding="utf-8")) if final_eval.exists() else {"name": cfg["name"], "status": "done"}

    @app.function(
        gpu=["H100:8", "H200:8", "A100-80GB:8"],
        cpu=32,
        memory=196608,
        volumes={"/data": data_vol, "/student": student_vol, "/cache": cache_vol, "/private": private_vol},
        secrets=[hf_secret],
        timeout=24 * 60 * 60,
    )
    def train_ddp(args: dict[str, Any]) -> dict[str, Any]:
        cfg = {**DEFAULTS, **args}
        return _launch_torchrun(cfg, nproc=8)

    @app.function(
        gpu=["H200:4", "H100:4", "B200:4", "A100-80GB:4"],
        cpu=24,
        memory=131072,
        volumes={"/data": data_vol, "/student": student_vol, "/cache": cache_vol, "/private": private_vol},
        secrets=[hf_secret],
        timeout=24 * 60 * 60,
    )
    def train_ddp_4gpu(args: dict[str, Any]) -> dict[str, Any]:
        """4-GPU DDP student training (allows 2 Phase 2 ablations in parallel inside a 10-GPU quota)."""
        cfg = {**DEFAULTS, "grad_accum": 2, **args}
        return _launch_torchrun(cfg, nproc=4)

    @app.function(
        gpu="H100:1",
        cpu=16,
        memory=131072,
        volumes={"/data": data_vol, "/student": student_vol, "/cache": cache_vol, "/private": private_vol},
        secrets=[hf_secret],
        timeout=24 * 60 * 60,
    )
    def train_single(args: dict[str, Any]) -> dict[str, Any]:
        cfg = {**DEFAULTS, **args}
        return _launch_torchrun(cfg, nproc=1)

    @app.local_entrypoint()
    def modal_main(
        name: str = "tilawa-v2-ablation",
        size: str = "full",
        stage: str = "finetune",
        init: str = "scratch",
        init_ckpt: str = "",
        vocab: str = "ref_v3",
        use_aux_20ms: bool = True,
        use_inter1: bool = True,
        kd_mode: str = "posterior_hidden",
        kd_weight: float = 0.5,
        kd_delays: str = DEFAULTS["kd_delays"],
        fastemit_lambda: float = 0.0,
        kd_temp_start: float = 1.0,
        kd_temp_end: float = 1.0,
        hard_phone_weight: float = 1.0,
        enable_speech_state: bool = True,
        articulatory_adapter: bool = False,
        detach_articulatory_backbone: bool = False,
        hidden_kd_weight: float = 0.25,
        teacher_targets_dir: str = "/data/teacher-targets/v2-r1",
        learner_targets_dir: str = "",
        teacher_hidden_layers: str = "12",
        teacher_hidden_dim: str = "256",
        e3pp_word_ratio: float = 0.175,
        phone_aug: str = "on",
        dynamic_chunks: str = "8,16,24,32,-1",
        dynamic_left: str = "64,128,256",
        causal_teacher_ckpt: str = "",
        max_hours: float = 0.0,
        epochs: int = 15,
        base_lr: float = 0.045,
        avg_last_k: int = 3,
        gpus: int = 8,
        smoke: bool = False,
        dry_run: bool = False,
        dev_manifests: str = "auto",
        manifest_path: str = DEFAULTS["manifest_path"],
        phase2_dev_only: bool = False,
    ):
        cfg = {
            **DEFAULTS,
            "name": name,
            "manifest_path": manifest_path,
            "phase2_dev_only": phase2_dev_only,
            "size": size,
            "stage": stage,
            "init": init,
            "init_ckpt": init_ckpt,
            "vocab": vocab,
            "use_aux_20ms": use_aux_20ms,
            "use_inter1": use_inter1,
            "kd_mode": kd_mode,
            "kd_weight": kd_weight,
            "kd_delays": kd_delays,
            "fastemit_lambda": fastemit_lambda,
            "kd_temp_start": kd_temp_start,
            "kd_temp_end": kd_temp_end,
            "hard_phone_weight": hard_phone_weight,
            "enable_speech_state": enable_speech_state,
            "articulatory_adapter": articulatory_adapter,
            "detach_articulatory_backbone": detach_articulatory_backbone,
            "hidden_kd_weight": hidden_kd_weight,
            "teacher_targets_dir": teacher_targets_dir,
            "learner_targets_dir": learner_targets_dir,
            "teacher_hidden_layers": teacher_hidden_layers,
            "teacher_hidden_dim": teacher_hidden_dim,
            "e3pp_word_ratio": e3pp_word_ratio,
            "phone_aug": phone_aug,
            "dynamic_chunks": dynamic_chunks,
            "dynamic_left": dynamic_left,
            "causal_teacher_ckpt": causal_teacher_ckpt,
            "max_hours": max_hours,
            "epochs": epochs,
            "base_lr": base_lr,
            "avg_last_k": avg_last_k,
            "smoke": smoke,
            "dev_manifests": dev_manifests,
        }
        if smoke:  # Bounded 1-GPU run: a few steps, one epoch checkpoint, dev eval at c16/c24.
            cfg.update(epochs=1, max_steps=6, eval_every=0, ckpt_every=0, log_every=1, eval_max_per_split=8)
        cfg = resolve_config(cfg)
        if dry_run:
            print(json.dumps({"mode": "dry-run", "bucket_weights": resolve_stage_bucket_weights(cfg), "cfg": cfg}, indent=2))
            return
        fn = train_single if (gpus == 1 or smoke) else train_ddp
        print(json.dumps(fn.remote(cfg), indent=2))


# ---------------------------------------------------------------------------
# Local CLI (Dry-Run, Local CPU Smoke, and `torchrun` Worker)
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tilawa v2 Phase 2 & Phase 3 Streaming Zipformer2 Trainer")
    p.add_argument("--worker-config", type=str, default="", help="JSON config path when launched via torchrun")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--local-smoke", action="store_true")
    p.add_argument("--name", type=str, default=DEFAULTS["name"])
    p.add_argument("--size", choices=["full", "lite", "bridge", "tiny"], default=DEFAULTS["size"])
    p.add_argument("--stage", choices=["pretrain_arabic", "finetune", "learner_adapt"], default=DEFAULTS["stage"])
    p.add_argument("--init", choices=["scratch", "librispeech", "arabic_pretrain", "checkpoint"], default=DEFAULTS["init"])
    p.add_argument("--init-ckpt", type=str, default=DEFAULTS["init_ckpt"])
    p.add_argument("--vocab", choices=["ref_v3", "legacy_43"], default=DEFAULTS["vocab"])
    p.add_argument("--use-aux-20ms", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-inter1", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--enable-articulatory", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--kd-mode", choices=["none", "posterior", "posterior_hidden"], default=DEFAULTS["kd_mode"])
    p.add_argument("--kd-weight", type=float, default=DEFAULTS["kd_weight"])
    p.add_argument("--kd-delays", type=str, default=DEFAULTS["kd_delays"])
    p.add_argument("--fastemit-lambda", type=float, default=DEFAULTS["fastemit_lambda"])
    p.add_argument("--kd-temp-start", type=float, default=DEFAULTS["kd_temp_start"])
    p.add_argument("--kd-temp-end", type=float, default=DEFAULTS["kd_temp_end"])
    p.add_argument("--kd-temp-schedule", choices=["cosine", "linear"], default=DEFAULTS["kd_temp_schedule"])
    p.add_argument("--hard-phone-weight", type=float, default=DEFAULTS["hard_phone_weight"])
    p.add_argument("--enable-speech-state", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--articulatory-adapter", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--detach-articulatory-backbone", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--hidden-kd-weight", type=float, default=DEFAULTS["hidden_kd_weight"])
    p.add_argument("--teacher-targets-dir", type=str, default=DEFAULTS["teacher_targets_dir"])
    p.add_argument("--learner-targets-dir", type=str, default=DEFAULTS["learner_targets_dir"])
    p.add_argument("--teacher-hidden-layers", type=str, default=DEFAULTS["teacher_hidden_layers"])
    p.add_argument("--teacher-hidden-dim", type=str, default=DEFAULTS["teacher_hidden_dim"])
    p.add_argument("--e3pp-word-ratio", type=float, default=DEFAULTS["e3pp_word_ratio"])
    p.add_argument("--phone-aug", choices=["on", "off"], default=DEFAULTS["phone_aug"])
    p.add_argument("--dynamic-chunks", type=str, default=DEFAULTS["dynamic_chunks"])
    p.add_argument("--dynamic-left", type=str, default=DEFAULTS["dynamic_left"])
    p.add_argument("--eval-chunks", type=str, default=DEFAULTS["eval_chunks"])
    p.add_argument("--causal-teacher-ckpt", type=str, default=DEFAULTS["causal_teacher_ckpt"])
    p.add_argument("--max-hours", type=float, default=DEFAULTS["max_hours"])
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--base-lr", type=float, default=DEFAULTS["base_lr"])
    p.add_argument("--avg-last-k", type=int, default=DEFAULTS["avg_last_k"])
    p.add_argument("--dev-manifests", default="auto")
    return p


def _cli() -> None:
    args = _build_arg_parser().parse_args()
    if args.worker_config:
        cfg = json.loads(Path(args.worker_config).read_text(encoding="utf-8"))
        run_ddp_worker(cfg)
        return

    cfg = {**DEFAULTS}
    for k in (
        "name", "size", "stage", "init", "init_ckpt", "vocab", "use_aux_20ms", "use_inter1",
        "enable_articulatory", "kd_mode", "kd_weight", "kd_delays", "fastemit_lambda", "hidden_kd_weight",
        "kd_temp_start", "kd_temp_end", "kd_temp_schedule", "hard_phone_weight", "enable_speech_state",
        "articulatory_adapter", "detach_articulatory_backbone",
        "teacher_targets_dir", "learner_targets_dir", "teacher_hidden_layers", "teacher_hidden_dim",
        "e3pp_word_ratio", "phone_aug", "dynamic_chunks", "dynamic_left", "eval_chunks",
        "causal_teacher_ckpt", "max_hours", "epochs", "base_lr", "avg_last_k", "dev_manifests",
    ):
        cfg[k] = getattr(args, k)

    cfg = resolve_config(cfg)
    if args.dry_run:
        print(json.dumps({"mode": "dry-run", "bucket_weights": resolve_stage_bucket_weights(cfg), "cfg": cfg}, indent=2))
        return

    if args.local_smoke:
        with tempfile.TemporaryDirectory() as tmp:
            smoke_cfg = {
                **cfg,
                "size": "tiny",
                "out_root": tmp,
                "manifest_path": str(Path(tmp) / "missing.json"),
                "shards_root": str(Path(tmp) / "missing_shards"),
                "epochs": 2,
                "max_steps": 0,
                "max_batch_s_per_gpu": 10.0,
                "eval_every": 0,
                "ckpt_every": 2,
                "log_every": 1,
                "avg_last_k": 2,
                "smoke": True,
            }
            res = run_ddp_worker(smoke_cfg)
            print(json.dumps(res, indent=2))
        return

    _build_arg_parser().print_help()


if __name__ == "__main__":
    _cli()
