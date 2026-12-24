"""100% Clean-Room Corpus Builder directly from raw cached sources (Stage A1 -> A2 -> A3).

Eliminates all legacy corpus dependencies:
  - NEVER reads `/data/generations/*` (zero inherited `per_est`, `len_ratio`, `mean_conf`, `word_cuts_ms`)
  - NEVER reads `/student/manifest-s1.jsonl` (does not even mount `tilawa-student`!)
  - NEVER uses `obadx/muaalem-model-v3_2` or `ref-v2.json` / `ref-v3.json`
  - Reads ONLY raw verified permissive datasets from `/cache` + clean-room `ref-v6-45.json` + `V6Firewall`

Three stages:
  1. `pack-raw-studio`: Parallel CPU workers read the 6 raw studio/MSA sources directly from `/cache`,
     enforce `V6Firewall` + non-Hafs filter + physical checks ONLY, and pack unaligned raw FLACs to
     `/data/v6-cleanroom/raw-studio/` (and `>30s` raw studio ayahs to `/data/v6-cleanroom/raw-long/`).
  2. `train-bootstrap`: Trains a fresh 100% clean-room 23M Bidirectional Zipformer2 CTC aligner
     (25 Hz / 40 ms, relative positional encoding — 100% length-invariant up to 30s+, ZERO external
     pretrained weights, ZERO `word_cuts_ms`, ZERO WSOLA!) from random initialization on Stage A1's
     raw `<=28s` studio Quran ayahs across ALL 5 studio datasets (+ per-sample CTC outlier masking +
     online zero-WSOLA phone augmentation) -> saves immutable checkpoint + SHA-256 to
     `/teacher/v6-bootstrap-aligner/bootstrap-zipformer-aligner.pt`.
  3. `align-and-select`: Parallel L4 GPUs run ONLY our own clean-room `bootstrap-aligner.pt` to:
     (a) align all raw studio ayahs (including cleanly word-slicing `>30s` ayahs to `<=29.5s`),
         computing fresh clean-room `word_cuts_ms` and rejecting corrupted raw files (`per > 0.08`),
     (b) independently scan ALL raw `tarteel-ai/tlog` parquets from `/cache/hf` (parsing `(surah, ayah,
         speaker_id)` directly from raw audio filenames), enforcing `V6Firewall`, filtering with our own
         bootstrap aligner (`per <= 0.08`, `0.85 <= len_ratio <= 1.15`, `mean_conf >= 0.75`), and packing
         clean-room FLACs + fresh `word_cuts_ms` into `/data/v6-cleanroom/tlog-tars/`,
     (c) merge, globally deduplicate `audio_sha256`, build speaker-disjoint `v6-cleanroom-full.jsonl` &
         `v6-cleanroom-val.jsonl` (`0` speaker overlap), and write immutable `v6-cleanroom-audit.json`.

Usage:
    modal run modal/v6_clean_corpus.py --stage pack-raw-studio
    modal run modal/v6_clean_corpus.py --stage train-bootstrap
    modal run modal/v6_clean_corpus.py --stage align-and-select
    modal run modal/v6_clean_corpus.py --stage all
"""

from __future__ import annotations

from collections import Counter, defaultdict
import glob
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tarfile
import time
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent.parent

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "pyarrow==21.0.0",
        "soundfile==0.13.1",
        "soxr==0.5.0.post1",
        "numpy==2.2.6",
        "rapidfuzz==3.14.1",
        "quran-transcript==0.6.4",
        "av==14.2.0",
    )
    .add_local_file(ROOT / "tools/v6_firewall.py", "/repo/tools/v6_firewall.py")
    .add_local_file(ROOT / "tools/v6_inventory.py", "/repo/tools/v6_inventory.py")
    .add_local_file(ROOT / "tools/v6_arabic_g2p.py", "/repo/tools/v6_arabic_g2p.py")
    .add_local_file(ROOT / "tools/v6_raw_helpers.py", "/repo/tools/v6_raw_helpers.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.py", "/repo/tools/bench_v2_blocklist.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
    .add_local_file(ROOT / "tools/lab_reciters.py", "/repo/tools/lab_reciters.py")
    .add_local_file(ROOT / "packages/core/assets/ref-v6-45.json", "/repo/assets/ref-v6-45.json")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        "transformers==4.49.0",
        "pyarrow==21.0.0",
        "soundfile==0.13.1",
        "soxr==0.5.0.post1",
        "numpy==1.26.4",
        "scipy==1.14.1",
        "rapidfuzz==3.14.1",
        "av==14.2.0",
    )
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(ROOT / "tools/_icefall_zipformer", "/repo/tools/_icefall_zipformer")
    .add_local_file(ROOT / "tools/v6_firewall.py", "/repo/tools/v6_firewall.py")
    .add_local_file(ROOT / "tools/v6_inventory.py", "/repo/tools/v6_inventory.py")
    .add_local_file(ROOT / "tools/v6_arabic_g2p.py", "/repo/tools/v6_arabic_g2p.py")
    .add_local_file(ROOT / "tools/v6_raw_helpers.py", "/repo/tools/v6_raw_helpers.py")
    .add_local_file(ROOT / "tools/v6_ctc_align.py", "/repo/tools/v6_ctc_align.py")
    .add_local_file(ROOT / "tools/v6_features.py", "/repo/tools/v6_features.py")
    .add_local_file(ROOT / "tools/v6_stream_model.py", "/repo/tools/v6_stream_model.py")
    .add_local_file(ROOT / "tools/v2_phone_aug.py", "/repo/tools/v2_phone_aug.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.py", "/repo/tools/bench_v2_blocklist.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
    .add_local_file(ROOT / "tools/lab_reciters.py", "/repo/tools/lab_reciters.py")
    .add_local_file(ROOT / "packages/core/assets/ref-v6-45.json", "/repo/assets/ref-v6-45.json")
)

app = modal.App("tilawa-v6-clean-corpus")
# Note: `tilawa-student` is NEVER mounted anywhere in this clean-room pipeline.
data_vol = modal.Volume.from_name("tilawa-v2-data")
cache_vol = modal.Volume.from_name("tilawa-hf-cache")
private_vol = modal.Volume.from_name("tilawa-private-eval")
teacher_vol = modal.Volume.from_name("tilawa-v2-teacher")

RAW_SOURCES = {
    "zaibihassan/Quranic-Recitation-Data": {"license": "apache-2.0", "revision": "38cd909ac076", "bucket": "clean_mushaf"},
    "obadx/muaalem-annotated-v3": {"license": "mit", "revision": "8e3fe50ec5efcc4beab054acdbd0178bc690c246", "bucket": "clean_mushaf"},
    "fawazahmed0/quran-audio": {"license": "cc0-1.0", "revision": "9d5921942a8358b46ebfe7a32f95522fa96b50c1", "bucket": "clean_mushaf"},
    "rabah2026/Quran-Ayah-Corpus": {"license": "apache-2.0", "revision": "80cad1ab411c2e54ba3411553c8bb7fab5f47042", "bucket": "clean_mushaf"},
    "Salama1429/tarteel-ai-everyayah-Quran": {"license": "cc-by-4.0", "revision": "f52cc1f0daadb3b69ac1aea519717f4a449b13cd", "bucket": "clean_mushaf"},
    "MBZUAI/ArVoice": {"license": "cc-by-4.0", "revision": "98ade23b24851329f0a528dac4edc0f453f71121", "bucket": "broad_arabic"},
    "tarteel-ai/tlog": {"license": "cc-by-4.0", "revision": "9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51", "bucket": "phone_crowd"},
}

CLEAN_ROOT = Path("/data/v6-cleanroom")
BOOTSTRAP_CKPT = Path("/teacher/v6-bootstrap-aligner/bootstrap-zipformer-aligner.pt")


def _load_firewall():
    sys.path.insert(0, "/repo/tools")
    from v6_firewall import FirewallError, V6Firewall

    fw = V6Firewall(
        blocklist_path=Path("/repo/tools/bench_v2_blocklist.json"),
        private_split_path=Path("/private/splits/help-v2-split.json"),
    )
    norm_path = Path("/data/manifests/holdout-normalized-hashes.json")
    if not norm_path.is_file():
        raise FirewallError("Missing /data/manifests/holdout-normalized-hashes.json")
    hdoc = json.loads(norm_path.read_text("utf-8"))
    bl_doc = json.loads(Path("/repo/tools/bench_v2_blocklist.json").read_text("utf-8"))
    expected_orig_sha = hashlib.sha256(json.dumps(sorted(bl_doc["qdatBench"]["originalIds"])).encode("utf-8")).hexdigest()
    expected_rows = len(bl_doc["qdatBench"]["originalIds"])
    expected_unique = len(set(bl_doc["qdatBench"]["pcmSha256"]))
    norm_hashes = hdoc.get("pcm_sha256", [])
    rows_n = int(hdoc.get("rows", 0))
    if hdoc.get("qdat_original_ids_sha256") != expected_orig_sha:
        raise FirewallError(
            f"holdout-normalized-hashes.json qdat_original_ids_sha256={hdoc.get('qdat_original_ids_sha256')} != expected {expected_orig_sha}"
        )
    if (
        not isinstance(norm_hashes, list)
        or rows_n != expected_rows
        or len(norm_hashes) != expected_unique
        or len(set(norm_hashes)) != expected_unique
    ):
        raise FirewallError(
            f"Invalid holdout-normalized-hashes.json counts: rows={rows_n}/{expected_rows}, unique={len(set(norm_hashes)) if isinstance(norm_hashes, list) else -1}/{expected_unique}"
        )
    if not all(isinstance(h, str) and len(h) == 64 and all(c in "0123456789abcdef" for c in h.lower()) for h in norm_hashes):
        raise FirewallError("Malformed SHA-256 entry in holdout-normalized-hashes.json")
    fw.private.blocked_audio_sha256 = fw.private.blocked_audio_sha256 | frozenset(h.lower() for h in norm_hashes)
    return fw, FirewallError


def _canonical_speaker_key(source: str, speaker_id: str) -> str:
    """Source-agnostic canonical speaker identity so the same reciter cannot straddle train/val across datasets."""
    sys.path.insert(0, "/repo/tools")
    from lab_reciters import ar_tokens, en_tokens

    spk = str(speaker_id or "").strip()
    if source == "tarteel-ai/tlog":
        return f"tlog:{spk}"
    raw = spk.split(":", 1)[1] if ":" in spk else spk
    toks = en_tokens(raw) or ar_tokens(raw)
    if toks:
        return "reciter:" + "_".join(toks)
    return f"other:{raw.lower()}"


def _decode_bytes_av(raw_bytes: bytes):
    import av
    import numpy as np

    chunks = []
    with av.open(io.BytesIO(raw_bytes)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                chunks.append(rf.to_ndarray().reshape(-1))
        for rf in resampler.resample(None):
            chunks.append(rf.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)


def _decode_audio_to_16k(audio_obj: Any, sample_rate: int | None = None):
    import numpy as np
    import soundfile as sf
    import soxr

    if isinstance(audio_obj, dict):
        raw_bytes = audio_obj.get("bytes")
        path = audio_obj.get("path")
        if raw_bytes is not None:
            try:
                x, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            except Exception:
                try:
                    x = _decode_bytes_av(raw_bytes)
                    sr = 16000
                except Exception:
                    r = subprocess.run(
                        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
                        input=raw_bytes,
                        capture_output=True,
                        check=True,
                    )
                    x = np.frombuffer(r.stdout, dtype="<f4").copy()
                    sr = 16000
        elif path and Path(path).is_file():
            try:
                x, sr = sf.read(path, dtype="float32")
            except Exception:
                x = _decode_bytes_av(Path(path).read_bytes())
                sr = 16000
        else:
            raise ValueError("Empty audio dict")
    elif isinstance(audio_obj, (bytes, bytearray)):
        try:
            x, sr = sf.read(io.BytesIO(audio_obj), dtype="float32")
        except Exception:
            try:
                x = _decode_bytes_av(bytes(audio_obj))
                sr = 16000
            except Exception:
                r = subprocess.run(
                    ["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
                    input=bytes(audio_obj),
                    capture_output=True,
                    check=True,
                )
                x = np.frombuffer(r.stdout, dtype="<f4").copy()
                sr = 16000
    else:
        x = np.asarray(audio_obj, dtype=np.float32)
        sr = int(sample_rate or 16000)

    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        x = soxr.resample(x, sr, 16000)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite audio")
    return np.ascontiguousarray(x, dtype=np.float32)


def _encode_flac_bytes(wav) -> bytes:
    import numpy as np
    import soundfile as sf

    pcm = np.round(np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    sf.write(buf, pcm, 16000, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def _append_tar_flac(tf: tarfile.TarFile, uid: str, flac_bytes: bytes) -> tuple[int, int]:
    info = tarfile.TarInfo(f"{uid}.flac")
    info.size = len(flac_bytes)
    info.mtime = 0
    tf.addfile(info, io.BytesIO(flac_bytes))
    pad_size = ((len(flac_bytes) + 511) // 512) * 512
    offset = tf.offset - pad_size
    return offset, len(flac_bytes)


def _discover_raw_jobs() -> list[dict[str, Any]]:
    """Build deterministic list of raw studio + ArVoice jobs strictly from `/cache`."""
    jobs: list[dict[str, Any]] = []

    # 1. zaibihassan prefetched per-reciter tars
    z_root = Path("/cache/zaibihassan-38cd909a")
    for tar_p in sorted(z_root.glob("*.tar")):
        idx_p = tar_p.with_suffix(".idx.json")
        if idx_p.is_file():
            jobs.append({"source": "zaibihassan/Quranic-Recitation-Data", "files": [str(tar_p)]})

    # 2. Cached HF parquet datasets (studio + ArVoice)
    hf_specs = [
        ("obadx/muaalem-annotated-v3", lambda rel: rel.startswith("moshaf_") and rel.endswith(".parquet"), 6),
        ("fawazahmed0/quran-audio", lambda rel: rel.endswith(".parquet"), 10),
        ("rabah2026/Quran-Ayah-Corpus", lambda rel: rel.endswith(".parquet"), 8),
        ("Salama1429/tarteel-ai-everyayah-Quran", lambda rel: rel.endswith(".parquet") and "train" in rel.lower(), 10),
        ("MBZUAI/ArVoice", lambda rel: rel.endswith(".parquet") and "train" in rel.lower(), 8),
    ]
    for source, pred, chunk_sz in hf_specs:
        rev = RAW_SOURCES[source]["revision"]
        snap = Path("/cache/hf/hub") / ("datasets--" + source.replace("/", "--")) / "snapshots" / rev
        if not snap.is_dir():
            raise FileNotFoundError(
                f"Fail-closed: pinned HF snapshot missing for {source} revision={rev} at {snap} (silent fallback forbidden!)"
            )
        pqs = sorted(
            str(p)
            for p in snap.rglob("*.parquet")
            if pred(str(p.relative_to(snap)))
        )
        for i in range(0, len(pqs), chunk_sz):
            jobs.append({"source": source, "files": pqs[i : i + chunk_sz]})

    return jobs


@app.function(
    image=cpu_image,
    cpu=4,
    memory=8192,
    volumes={"/data": data_vol, "/cache": cache_vol, "/private": private_vol},
    timeout=45 * 60,
    max_containers=64,
)
def pack_raw_studio_worker(job: dict[str, Any], worker_id: int) -> dict[str, Any]:
    """Stage A1 worker: read raw audio from `/cache`, apply V6Firewall + physical checks ONLY, pack FLACs."""
    import numpy as np
    import pyarrow.parquet as pq

    sys.path.insert(0, "/repo/tools")
    from v6_arabic_g2p import g2p_v6
    from v6_raw_helpers import (
        RefV6CleanIndex,
        ctc_min_frames,
        is_non_hafs_name,
        parse_zaibihassan_rel,
        pcm_sha256,
        sha256_bytes,
    )

    source = job["source"]
    meta = RAW_SOURCES[source]
    bucket = meta["bucket"]
    fw, FirewallError = _load_firewall()
    ref45 = RefV6CleanIndex(Path("/repo/assets/ref-v6-45.json"), load_imlaey=True)

    out_short_dir = CLEAN_ROOT / "raw-studio"
    out_long_dir = CLEAN_ROOT / "raw-long"
    out_short_dir.mkdir(parents=True, exist_ok=True)
    out_long_dir.mkdir(parents=True, exist_ok=True)

    short_tar_p = out_short_dir / f"raw-{worker_id:04d}.tar"
    short_man_p = out_short_dir / f"raw-{worker_id:04d}.jsonl"
    long_tar_p = out_long_dir / f"long-{worker_id:04d}.tar"
    long_man_p = out_long_dir / f"long-{worker_id:04d}.jsonl"
    done_p = out_short_dir / f"raw-{worker_id:04d}.done.json"
    if done_p.is_file():
        return json.loads(done_p.read_text("utf-8"))

    stats = Counter()
    hours_short = 0.0
    hours_long = 0.0

    def _check_and_write(
        tf_short: tarfile.TarFile,
        mf_short,
        tf_long: tarfile.TarFile,
        mf_long,
        *,
        identity: str,
        wav: np.ndarray,
        reciter_en: str,
        reciter_ar: str,
        speaker_id: str,
        surah: int | None,
        ayah: int | None,
        ayah_end: int | None,
        canonical_words: list[list[int]] | None,
        complete_ayah: bool,
        text_ar: str = "",
    ) -> None:
        nonlocal hours_short, hours_long
        dur = len(wav) / 16000.0
        if dur < 0.25:
            stats["rej:too_short"] += 1
            return
        if dur > 300.0:
            stats["rej:too_long_300s"] += 1
            return
        rms = float(np.sqrt(np.mean(wav * wav)))
        if rms < 1e-3:
            stats["rej:silent"] += 1
            return

        orig_sha = pcm_sha256(wav)
        clean_in = {
            "source": source,
            "license": meta["license"],
            "revision": meta["revision"],
            "audio_sha256": orig_sha,
            "original_audio_sha256": orig_sha,
            "reciter_id": reciter_en or reciter_ar or speaker_id,
            "reciter_name_en": reciter_en,
            "reciter_name_ar": reciter_ar,
            "speaker_id": speaker_id,
            "surah": surah,
            "ayah": ayah,
        }
        try:
            fw.check_manifest_entry(clean_in, deduplicate_audio=False)
        except FirewallError as exc:
            stats["rej:fw:" + str(exc).split(":")[0][:40]] += 1
            return

        uid = sha256_bytes(f"v6clean:{source}:{identity}".encode("utf-8"))[:32]
        if bucket == "broad_arabic":
            if dur > 30.0:
                stats["rej:broad_over_30s"] += 1
                return
            g45 = g2p_v6(text_ar, variant=45)
            if len(g45.ids) < 3:
                stats["rej:g2p_short"] += 1
                return
            t_40 = max(1, (int(dur * 100) - 7) // 4)
            if t_40 < ctc_min_frames(list(g45.ids)):
                stats["rej:ctc_infeasible"] += 1
                return
            flac = _encode_flac_bytes(wav)
            off, sz = _append_tar_flac(tf_short, uid, flac)
            rec = {
                "uid": uid,
                "source": source,
                "license": meta["license"],
                "revision": meta["revision"],
                "bucket": "broad_arabic",
                "tar": str(short_tar_p),
                "flac_offset": off,
                "flac_size": sz,
                "audio_sha256": orig_sha,
                "original_audio_sha256": orig_sha,
                "speaker_id": speaker_id,
                "surah": None,
                "ayah": None,
                "ayah_end": None,
                "duration_s": round(dur, 4),
                "waqf_final": True,
                "complete_ayah": False,
                "canonical_words": [],
                "word_cuts_ms": [],
                "v6_45_ids": list(g45.ids),
                "word_token_spans": [],
                "holds": {
                    "gem": "".join(str(x) for x in g45.gem),
                    "nasal": "0" * len(g45.ids),
                    "madd": "0" * len(g45.ids),
                    "qalqalah_ctx": "0" * len(g45.ids),
                },
                "supervise_holds": {
                    "gem": g45.supervise_gem,
                    "nasal": g45.supervise_nasal,
                    "madd": g45.supervise_madd,
                    "qalqalah": g45.supervise_qalqalah,
                },
            }
            mf_short.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["accepted_short"] += 1
            hours_short += dur / 3600.0
            return

        if not canonical_words:
            stats["rej:no_canonical_words"] += 1
            return
        enc45 = ref45.encode_words(canonical_words, waqf_final=True)
        if enc45 is None:
            stats["rej:ref_encode_failed"] += 1
            return
        t_40 = max(1, (int(dur * 100) - 7) // 4)
        if t_40 < ctc_min_frames(enc45["ids"]):
            stats["rej:ctc_infeasible"] += 1
            return

        flac = _encode_flac_bytes(wav)
        base_rec = {
            "uid": uid,
            "source": source,
            "license": meta["license"],
            "revision": meta["revision"],
            "bucket": bucket,
            "audio_sha256": orig_sha,
            "original_audio_sha256": orig_sha,
            "speaker_id": speaker_id,
            "surah": surah,
            "ayah": ayah,
            "ayah_end": ayah_end or ayah,
            "duration_s": round(dur, 4),
            "waqf_final": True,
            "complete_ayah": complete_ayah,
            "canonical_words": canonical_words,
            "word_cuts_ms": [],
            "v6_45_ids": enc45["ids"],
            "word_token_spans": enc45["word_token_spans"],
            "holds": {
                "gem": "".join(str(x) for x in enc45["gem"]),
                "nasal": "".join(str(x) for x in enc45["nasal"]),
                "madd": "".join(str(x) for x in enc45["madd"]),
                "qalqalah_ctx": "".join(str(x) for x in enc45["qalqalah_ctx"]),
            },
            "supervise_holds": {"gem": True, "nasal": True, "madd": True, "qalqalah": True},
        }
        if dur <= 30.0:
            off, sz = _append_tar_flac(tf_short, uid, flac)
            base_rec["tar"] = str(short_tar_p)
            base_rec["flac_offset"] = off
            base_rec["flac_size"] = sz
            mf_short.write(json.dumps(base_rec, ensure_ascii=False) + "\n")
            stats["accepted_short"] += 1
            hours_short += dur / 3600.0
        else:
            off, sz = _append_tar_flac(tf_long, uid, flac)
            base_rec["tar"] = str(long_tar_p)
            base_rec["flac_offset"] = off
            base_rec["flac_size"] = sz
            mf_long.write(json.dumps(base_rec, ensure_ascii=False) + "\n")
            stats["accepted_long"] += 1
            hours_long += dur / 3600.0

    with (
        tarfile.open(short_tar_p.with_suffix(".tar.tmp"), "w") as tf_s,
        short_man_p.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as mf_s,
        tarfile.open(long_tar_p.with_suffix(".tar.tmp"), "w") as tf_l,
        long_man_p.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as mf_l,
    ):
        if source == "zaibihassan/Quranic-Recitation-Data":
            for tar_str in job["files"]:
                tar_p = Path(tar_str)
                reciter = tar_p.stem
                if is_non_hafs_name(reciter):
                    stats["rej:non_hafs_reciter"] += 1
                    continue
                # Pre-check reciter through firewall before reading audio!
                from bench_v2_blocklist import is_blocked_reciter
                if is_blocked_reciter(fw.blocklist, name_en=reciter, reciter_id=reciter) is not None:
                    stats["rej:fw:blocked_reciter"] += 1
                    continue

                idx_data = json.loads(tar_p.with_suffix(".idx.json").read_text("utf-8"))["files"]
                with tar_p.open("rb") as stream:
                    for rel, loc in sorted(idx_data.items()):
                        sa = parse_zaibihassan_rel(rel)
                        if sa is None:
                            stats["rej:bad_rel"] += 1
                            continue
                        surah, ayah = sa
                        cw = ref45.resolve_ayah(surah, ayah)
                        if not cw:
                            stats["rej:unresolved_ayah"] += 1
                            continue
                        stream.seek(int(loc[0]))
                        payload = stream.read(int(loc[1]))
                        try:
                            wav = _decode_audio_to_16k(payload)
                        except Exception:
                            stats["rej:decode_err"] += 1
                            continue
                        _check_and_write(
                            tf_s, mf_s, tf_l, mf_l,
                            identity=f"{reciter}/{rel}",
                            wav=wav,
                            reciter_en=reciter,
                            reciter_ar="",
                            speaker_id=f"zaibihassan:{reciter}",
                            surah=surah,
                            ayah=ayah,
                            ayah_end=ayah,
                            canonical_words=cw,
                            complete_ayah=True,
                        )
        else:
            for pq_str in job["files"]:
                pq_p = Path(pq_str)
                pf = pq.ParquetFile(pq_p)
                # NEVER read legacy phoneme/sifat labels from muaalem-annotated-v3!
                skip = {"phonemes", "sifat", "original_wav"}
                cols = [c for c in pf.schema_arrow.names if c not in skip]
                row_idx = 0
                for batch in pf.iter_batches(batch_size=16, columns=cols):
                    for row in batch.to_pylist():
                        ident = f"{pq_p.name}:{row_idx}"
                        row_idx += 1
                        rec_en = str(row.get("reciter_english_name") or row.get("reciter") or "").strip()
                        rec_ar = str(row.get("reciter_arabic_name") or "").strip()
                        moshaf = str(row.get("moshaf_name") or "").strip()
                        if is_non_hafs_name(rec_en) or is_non_hafs_name(rec_ar) or is_non_hafs_name(moshaf):
                            stats["rej:non_hafs_reciter"] += 1
                            continue

                        audio = row.get("normalized_wav") if source == "MBZUAI/ArVoice" else row.get("audio")
                        if audio is None:
                            stats["rej:missing_audio"] += 1
                            continue

                        if source == "MBZUAI/ArVoice":
                            text_ar = str(row.get("transcription") or row.get("text") or "").strip()
                            spk = f"arvoice:{row.get('speaker_id') or ident}"
                            if not text_ar:
                                stats["rej:missing_text"] += 1
                                continue
                            try:
                                wav = _decode_audio_to_16k(audio)
                            except Exception:
                                stats["rej:decode_err"] += 1
                                continue
                            _check_and_write(
                                tf_s, mf_s, tf_l, mf_l,
                                identity=ident,
                                wav=wav,
                                reciter_en="",
                                reciter_ar="",
                                speaker_id=spk,
                                surah=None,
                                ayah=None,
                                ayah_end=None,
                                canonical_words=None,
                                complete_ayah=False,
                                text_ar=text_ar,
                            )
                            continue

                        if source == "obadx/muaalem-annotated-v3":
                            if not row.get("has_quran") or row.get("has_istiaatha") or row.get("has_sadaka") or row.get("has_bismillah"):
                                stats["rej:non_quran_or_leadin"] += 1
                                continue
                            st_sp = row.get("start_span") or {}
                            en_sp = row.get("end_span") or {}
                            s = st_sp.get("sura_idx")
                            a = st_sp.get("aya_idx")
                            ae = en_sp.get("aya_idx")
                            if not s or not a or not ae or en_sp.get("sura_idx") != s or int(ae) < int(a):
                                stats["rej:bad_span"] += 1
                                continue
                            cw = ref45.resolve_subspan(int(s), int(a), int(ae), str(row.get("uthmani") or ""))
                            if not cw:
                                stats["rej:subspan_unresolved"] += 1
                                continue
                            full_cw = ref45.resolve_ayah(int(s), int(a), int(ae))
                            complete = bool(full_cw and len(cw) == len(full_cw))
                            surah, ayah, ayah_end = int(s), int(a), int(ae)
                            spk = f"muaalem:{rec_en or rec_ar or row.get('reciter_id') or ident}"
                        elif source == "fawazahmed0/quran-audio":
                            surah = int(row["chapter"])
                            ayah = int(row["verse"])
                            ayah_end = ayah
                            cw = ref45.resolve_ayah(surah, ayah)
                            complete = True
                            spk = f"fawaz:{rec_en or ident}"
                        else:
                            # rabah2026 / Salama1429: resolve strictly via unique Tanzil / Imlaey text match
                            txt = str(row.get("text") or row.get("transcription") or "").strip()
                            sa = ref45.resolve_unique_text(txt)
                            if sa is None:
                                stats["rej:ambiguous_or_unknown_text"] += 1
                                continue
                            surah, ayah = sa
                            ayah_end = ayah
                            cw = ref45.resolve_ayah(surah, ayah)
                            complete = True
                            spk = f"{source.split('/')[0]}:{rec_en or ident}"

                        try:
                            wav = _decode_audio_to_16k(audio, row.get("sample_rate"))
                        except Exception:
                            stats["rej:decode_err"] += 1
                            continue
                        _check_and_write(
                            tf_s, mf_s, tf_l, mf_l,
                            identity=ident,
                            wav=wav,
                            reciter_en=rec_en,
                            reciter_ar=rec_ar,
                            speaker_id=spk,
                            surah=surah,
                            ayah=ayah,
                            ayah_end=ayah_end,
                            canonical_words=cw,
                            complete_ayah=complete,
                        )

    os.replace(short_tar_p.with_suffix(".tar.tmp"), short_tar_p)
    os.replace(short_man_p.with_suffix(".jsonl.tmp"), short_man_p)
    os.replace(long_tar_p.with_suffix(".tar.tmp"), long_tar_p)
    os.replace(long_man_p.with_suffix(".jsonl.tmp"), long_man_p)
    res = {
        "worker_id": worker_id,
        "source": source,
        "short_tar": str(short_tar_p),
        "short_manifest": str(short_man_p),
        "long_tar": str(long_tar_p),
        "long_manifest": str(long_man_p),
        "hours_short": round(hours_short, 3),
        "hours_long": round(hours_long, 3),
        "stats": dict(stats),
    }
    done_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    data_vol.commit()
    return res


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    volumes={"/data": data_vol, "/cache": cache_vol, "/private": private_vol},
    timeout=3 * 3600,
)
def run_stage_a1() -> dict[str, Any]:
    """Orchestrate Stage A1: pack all raw studio + ArVoice sources directly from `/cache`."""
    t0 = time.time()
    jobs = _discover_raw_jobs()
    print(f"[Stage A1] Discovered {len(jobs)} raw studio/MSA jobs from /cache", flush=True)
    calls = [pack_raw_studio_worker.spawn(job, i) for i, job in enumerate(jobs)]
    results = [c.get() for c in calls]
    data_vol.reload()

    seen_sha: set[str] = set()
    by_source_h: Counter[str] = Counter()
    by_source_n: Counter[str] = Counter()
    rej_all: Counter[str] = Counter()

    CLEAN_ROOT.mkdir(parents=True, exist_ok=True)
    raw_short_all = CLEAN_ROOT / "raw-studio-all.jsonl"
    raw_long_all = CLEAN_ROOT / "raw-long-all.jsonl"
    raw_arvoice_all = CLEAN_ROOT / "raw-arvoice-all.jsonl"
    n_short = n_long = n_arvoice = dup_n = 0
    h_short = h_long = h_arvoice = 0.0

    with (
        raw_short_all.open("w", encoding="utf-8") as fs,
        raw_long_all.open("w", encoding="utf-8") as fl,
        raw_arvoice_all.open("w", encoding="utf-8") as fa,
    ):
        for r in results:
            for k, v in r["stats"].items():
                if k.startswith("rej:"):
                    rej_all[k] += v
            for man_key, is_long in (("short_manifest", False), ("long_manifest", True)):
                mp = Path(r[man_key])
                if not mp.is_file():
                    continue
                with mp.open("r", encoding="utf-8") as fin:
                    for line in fin:
                        rec = json.loads(line)
                        sha = rec["audio_sha256"]
                        if sha in seen_sha:
                            dup_n += 1
                            continue
                        seen_sha.add(sha)
                        dh = rec["duration_s"] / 3600.0
                        by_source_h[rec["source"]] += dh
                        by_source_n[rec["source"]] += 1
                        if rec["bucket"] == "broad_arabic":
                            fa.write(line)
                            n_arvoice += 1
                            h_arvoice += dh
                        elif is_long:
                            fl.write(line)
                            n_long += 1
                            h_long += dh
                        else:
                            fs.write(line)
                            n_short += 1
                            h_short += dh

    summary = {
        "schema": "tilawa.v6.cleanroom-stage-a1/1",
        "elapsed_s": round(time.time() - t0, 1),
        "jobs": len(jobs),
        "short_studio_utts": n_short,
        "short_studio_hours": round(h_short, 2),
        "long_studio_utts": n_long,
        "long_studio_hours": round(h_long, 2),
        "arvoice_utts": n_arvoice,
        "arvoice_hours": round(h_arvoice, 2),
        "dedup_dropped": dup_n,
        "hours_by_source": {k: round(v, 2) for k, v in sorted(by_source_h.items())},
        "utts_by_source": dict(sorted(by_source_n.items())),
        "rejected": dict(rej_all.most_common(30)),
    }
    (CLEAN_ROOT / "stage-a1-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    data_vol.commit()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage A2: Clean-Room 23M Bidirectional Zipformer2 Bootstrap Aligner
# (Relative pos attention = 100% length-invariant 0.25s..300s, ZERO BatchNorm,
#  ZERO external weights, ZERO word_cuts_ms, ZERO WSOLA!)
# ---------------------------------------------------------------------------

BOOTSTRAP_META = BOOTSTRAP_CKPT.parent / "zipformer-meta.json"
BOOTSTRAP_R2_CKPT = BOOTSTRAP_CKPT.parent / "bootstrap-zipformer-r2.pt"
BOOTSTRAP_R2_META = BOOTSTRAP_CKPT.parent / "zipformer-r2-meta.json"


def _build_bootstrap_zipformer(vocab_size: int = 45, dropout: float = 0.1):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    sys.path.insert(0, "/repo/tools")
    from _icefall_zipformer import make_pad_mask
    from _icefall_zipformer.subsampling import Conv2dSubsampling
    from _icefall_zipformer.zipformer import Zipformer2
    from v6_stream_model import StreamConfig

    class CleanBootstrapZipformer(nn.Module):
        """100% clean-room Bidirectional Zipformer2 CTC aligner (25 Hz / 40 ms, ~23M params)."""

        def __init__(self) -> None:
            super().__init__()
            cfg = StreamConfig(tier="pilot", vocab_size=vocab_size, dropout=dropout)
            a = cfg.arch()
            self.full_dim = max(a["encoder_dim"])
            self.encoder_embed = Conv2dSubsampling(
                in_channels=80,
                out_channels=a["encoder_dim"][0],
                dropout=dropout,
            )
            self.encoder = Zipformer2(
                output_downsampling_factor=2,
                downsampling_factor=a["downsampling_factor"],
                encoder_dim=a["encoder_dim"],
                num_encoder_layers=a["num_encoder_layers"],
                encoder_unmasked_dim=a["encoder_unmasked_dim"],
                query_head_dim=a["query_head_dim"],
                pos_head_dim=a["pos_head_dim"],
                value_head_dim=a["value_head_dim"],
                pos_dim=a["pos_dim"],
                num_heads=a["num_heads"],
                feedforward_dim=a["feedforward_dim"],
                cnn_module_kernel=a["cnn_module_kernel"],
                dropout=dropout,
                causal=False,
                chunk_size=(-1,),
                left_context_frames=(-1,),
            )
            self.norm = nn.LayerNorm(self.full_dim)
            self.drop = nn.Dropout(dropout)
            self.head_phonemes = nn.Linear(self.full_dim, vocab_size)

        def forward(self, fbank: torch.Tensor, lengths_10ms: torch.Tensor):
            x, x_lens = self.encoder_embed(fbank, lengths_10ms)
            x = x.permute(1, 0, 2)  # [T_20, B, D_0]
            pad_mask = make_pad_mask(x_lens, max_len=x.size(0))
            out, out_lens = self.encoder(x, x_lens, src_key_padding_mask=pad_mask)
            h = self.drop(self.norm(out.transpose(0, 1)))  # [B, T_40, D]
            return F.log_softmax(self.head_phonemes(h), dim=-1), out_lens

    return CleanBootstrapZipformer()


class _RawStudioCtcDataset:
    """Module-level picklable dataset for `mp.spawn` + multi-worker `DataLoader` (zero-WSOLA PhoneAug)."""

    def __init__(self, recs: list[tuple[str, int, int, list[int]]], is_train: bool, eval_phone: bool = False) -> None:
        self.recs = recs
        self.is_train = is_train
        self.eval_phone = eval_phone
        self._fhs: dict[str, Any] = {}
        self._aug = None

    def _get_aug(self):
        if self._aug is None:
            sys.path.insert(0, "/repo/tools")
            from v2_phone_aug import PhoneAug

            # Strict ZERO-WSOLA clean-room phone augmentation (`p_tempo=0.0`, `p_vtlp=0.0`), zero legacy banks!
            self._aug = PhoneAug(noises=[], rirs=[], p_tempo=0.0, p_vtlp=0.0, p_rir=0.0, p_noise=0.0, p_codec=0.15, p_eq=0.65)
        return self._aug

    def _read_wav(self, tar_p: str, offset: int, size: int):
        import numpy as np
        import soundfile as sf

        fh = self._fhs.get(tar_p)
        if fh is None:
            if len(self._fhs) > 48:
                k0 = next(iter(self._fhs))
                self._fhs.pop(k0).close()
            fh = open(tar_p, "rb")
            self._fhs[tar_p] = fh
        fh.seek(offset)
        wav, _ = sf.read(io.BytesIO(fh.read(size)), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return np.ascontiguousarray(wav, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import numpy as np
        import torch

        sys.path.insert(0, "/repo/tools")
        from v6_features import extract_kaldi_fbank

        tar_p, offset, size, ids = self.recs[idx]
        wav = self._read_wav(tar_p, offset, size)
        do_phone = (self.is_train and random.random() < 0.55) or (not self.is_train and self.eval_phone)
        if do_phone:
            np_rng = np.random.default_rng(idx * 7919 + 13 if not self.is_train else random.randrange(1 << 62))
            res = self._get_aug()(wav, np_rng, source="clean_mushaf")
            if abs(float(res.params.get("tempo", 1.0)) - 1.0) > 1e-6 or abs(float(res.params.get("vtlp", 1.0)) - 1.0) > 1e-6:
                raise RuntimeError(f"Zero-WSOLA violation in Stage A2: {res.params}")
            wav = res.wav
            rms = float(np.sqrt(np.mean(wav * wav)) + 1e-6)
            snr_db = float(np_rng.uniform(8.0, 26.0))
            n = np_rng.standard_normal(len(wav)).astype(np.float32)
            if float(np_rng.random()) < 0.5 and len(n) > 4:
                n = np.convolve(n, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
            n = n * (rms / (float(np.sqrt(np.mean(n * n)) + 1e-6) * (10.0 ** (snr_db / 20.0))))
            wav = np.clip(wav + n, -1.0, 1.0).astype(np.float32)
        elif self.is_train:
            g = float(10.0 ** (random.uniform(-12.0, 6.0) / 20.0))
            wav = np.clip(wav * g, -1.0, 1.0)

        fb = extract_kaldi_fbank(wav)
        if self.is_train and fb.size(0) > 20:
            for _ in range(2):
                fw = random.randint(0, 10)
                f0 = random.randint(0, max(0, 80 - fw))
                fb[:, f0 : f0 + fw] = 0.0
            for _ in range(2):
                tw = random.randint(0, min(20, fb.size(0) // 8))
                t0 = random.randint(0, max(0, fb.size(0) - tw))
                fb[t0 : t0 + tw, :] = 0.0
        return {
            "fbank": fb,
            "t_ids": torch.tensor(ids, dtype=torch.long),
        }


def _bootstrap_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    B = len(batch)
    max_t = max(b["fbank"].size(0) for b in batch)
    x = torch.zeros(B, max_t, 80, dtype=torch.float32)
    lens10 = torch.tensor([b["fbank"].size(0) for b in batch], dtype=torch.long)
    for i, b in enumerate(batch):
        x[i, : b["fbank"].size(0)] = b["fbank"]
    t_lens = torch.tensor([b["t_ids"].numel() for b in batch], dtype=torch.long)
    t_cat = torch.cat([b["t_ids"] for b in batch], dim=0)
    return {"fbank": x, "lens10": lens10, "t_cat": t_cat, "t_lens": t_lens}


class _LengthBucketBatchSampler:
    """Deterministic DDP length-bucketed batch sampler (safe for Zipformer2 since Zipformer2 has ZERO BatchNorm!)."""

    def __init__(self, lengths: list[float], batch_size: int, num_replicas: int, rank: int, seed: int = 202606) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int) -> None:
        self.epoch = ep

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 9973)
        order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i] + rng.uniform(-0.35, 0.35))
        batches = [order[i : i + self.batch_size] for i in range(0, len(order) - self.batch_size + 1, self.batch_size)]
        rng.shuffle(batches)
        n_keep = (len(batches) // self.num_replicas) * self.num_replicas
        for b in batches[self.rank : n_keep : self.num_replicas]:
            yield b

    def __len__(self) -> int:
        return (len(self.lengths) // self.batch_size) // self.num_replicas


def _bootstrap_worker(rank: int, world_size: int, max_steps: int, seed: int, resume: bool = False):
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader
    from rapidfuzz.distance import Levenshtein

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29561"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)

    raw_path = CLEAN_ROOT / "raw-studio-all.jsonl"
    # Train across ALL 5 raw studio datasets (200+ speakers, <=28s) with per-sample CTC outlier masking
    # after step 800 so corrupted/shifted raw files are ignored automatically while generalizing across ALL reciters!
    train_recs: list[tuple[str, int, int, list[int]]] = []
    train_durs: list[float] = []
    val_obadx: list[tuple[str, int, int, list[int]]] = []
    val_other: list[tuple[str, int, int, list[int]]] = []
    train_spks: set[str] = set()
    val_spks: set[str] = set()
    with raw_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            dur_s = float(rec.get("duration_s") or 0.0)
            if dur_s > 28.0:
                continue
            item = (rec["tar"], int(rec["flac_offset"]), int(rec["flac_size"]), rec["v6_45_ids"])
            spk = str(rec["speaker_id"])
            h = int(hashlib.sha256(spk.encode("utf-8")).hexdigest()[:8], 16) % 100
            is_obadx = rec.get("source") == "obadx/muaalem-annotated-v3"
            if (is_obadx and h < 12) or (not is_obadx and h < 3):
                val_spks.add(spk)
                if is_obadx:
                    val_obadx.append(item)
                else:
                    val_other.append(item)
            else:
                train_spks.add(spk)
                train_recs.append(item)
                train_durs.append(dur_s)
    rng = random.Random(seed)
    rng.shuffle(val_obadx)
    rng.shuffle(val_other)
    val_obadx = val_obadx[:800]
    val_other = val_other[:800]
    assert len(train_spks & val_spks) == 0, "Speaker overlap in Stage A2!"
    if rank == 0:
        print(
            f"[Stage A2] Loaded {len(train_recs)} train ({len(train_spks)} spks) / {len(val_obadx)} obadx + {len(val_other)} multi-source val ({len(val_spks)} unseen spks) raw <=28s studio ayahs (Bidirectional Zipformer2, ZERO external weights!)",
            flush=True,
        )

    model = _build_bootstrap_zipformer(45, dropout=0.1).to(device)
    prior_steps = 0
    if resume and BOOTSTRAP_CKPT.is_file():
        ck = torch.load(BOOTSTRAP_CKPT, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        prior_steps = int(ck.get("steps", 0))
        if rank == 0:
            print(f"[Stage A2] Resumed clean-room Zipformer2 from {BOOTSTRAP_CKPT} (prior_steps={prior_steps}, prev_val_per={ck.get('val_per')})", flush=True)

    ddp = DDP(model, device_ids=[rank], find_unused_parameters=True)
    base_lr = 6.0e-4 if (resume and prior_steps > 0) else 1.5e-3
    opt = torch.optim.AdamW(ddp.parameters(), lr=base_lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=1e-2)

    train_ds = _RawStudioCtcDataset(train_recs, is_train=True)
    batch_sampler = _LengthBucketBatchSampler(train_durs, batch_size=24, num_replicas=world_size, rank=rank, seed=seed)
    train_loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=6, collate_fn=_bootstrap_collate, pin_memory=True, persistent_workers=True)

    def _eval_subset(subset: list[tuple[str, int, int, list[int]]], eval_phone: bool = False) -> tuple[float, float, float]:
        ddp.eval()
        vds = _RawStudioCtcDataset(subset, is_train=False, eval_phone=eval_phone)
        vdl = DataLoader(vds, batch_size=24, shuffle=False, num_workers=4, collate_fn=_bootstrap_collate)
        ed = tot = 0
        pers: list[float] = []
        blanks = frames = 0
        with torch.inference_mode():
            for vb in vdl:
                vx = vb["fbank"].to(device)
                vl = vb["lens10"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vlp, vlen = ddp.module(vx, vl)
                preds = vlp.argmax(-1).cpu().numpy()
                lens_np = vlen.cpu().numpy()
                off = 0
                t_cat_np = vb["t_cat"].numpy()
                for i, tl in enumerate(vb["t_lens"].tolist()):
                    tgt = t_cat_np[off : off + tl].tolist()
                    off += tl
                    sl = preds[i, : int(lens_np[i])]
                    blanks += int((sl == 0).sum())
                    frames += int(len(sl))
                    hyp, prev = [], -1
                    for tok in sl:
                        ti = int(tok)
                        if ti != prev and ti != 0:
                            hyp.append(ti)
                        prev = ti
                    d = Levenshtein.distance(tgt, hyp)
                    ed += d
                    tot += len(tgt)
                    pers.append(d / max(1, len(tgt)))
        ddp.train()
        return ed / max(1, tot), float(np.median(pers)) if pers else 1.0, blanks / max(1, frames)

    warmup = 200 if (resume and prior_steps > 0) else 500
    step = 0
    ep = 0
    best_score = 1.0
    t0 = time.time()
    ddp.train()
    stop_early = False

    while step < max_steps and not stop_early:
        batch_sampler.set_epoch(ep)
        ep += 1
        for batch in train_loader:
            x = batch["fbank"].to(device, non_blocking=True)
            l10 = batch["lens10"].to(device, non_blocking=True)
            t_cat = batch["t_cat"].to(device, non_blocking=True)
            t_lens = batch["t_lens"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp, out_lens = ddp(x, l10)
                raw_l = F.ctc_loss(lp.float().transpose(0, 1), t_cat, out_lens, t_lens, blank=0, reduction="none", zero_infinity=True)
                norm_l = raw_l / t_lens.clamp_min(1).float()
                valid = torch.isfinite(norm_l) & (norm_l >= 0.0)
                if (prior_steps + step) >= 800:
                    valid = valid & (norm_l <= 2.5)
                if valid.any():
                    loss = norm_l[valid].mean()
                else:
                    loss = norm_l[torch.isfinite(norm_l)].mean()
            is_fin = torch.tensor([1 if torch.isfinite(loss) else 0], device=device, dtype=torch.int32)
            dist.all_reduce(is_fin, op=dist.ReduceOp.MIN)
            if int(is_fin.item()) != 1:
                continue
            loss.backward()
            step += 1
            if step <= warmup:
                scale = max(0.02, step / float(warmup))
            else:
                prog = (step - warmup) / max(1, max_steps - warmup)
                scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            opt.param_groups[0]["lr"] = base_lr * scale
            torch.nn.utils.clip_grad_norm_(ddp.parameters(), 2.0)
            opt.step()
            if rank == 0 and (step % 200 == 0 or step == 1 or step == max_steps):
                kept = float(valid.float().mean().item())
                print(
                    f"[Stage A2 Zipformer2] step={step}/{max_steps} loss={loss.item():.4f} kept={kept*100:.0f}% lr={opt.param_groups[0]['lr']:.2e} elapsed={(time.time()-t0)/60:.1f}m",
                    flush=True,
                )
            if step % 1000 == 0:
                stop_flag = torch.tensor([0], device=device, dtype=torch.int32)
                if rank == 0:
                    oc_mean, oc_med, bfrac = _eval_subset(val_obadx[:400], eval_phone=False)
                    op_mean, _, _ = _eval_subset(val_obadx[:400], eval_phone=True)
                    _, mo_med_c, _ = _eval_subset(val_other[:400], eval_phone=False)
                    _, mo_med_p, _ = _eval_subset(val_other[:400], eval_phone=True)
                    print(
                        f"[Stage A2 EVAL] step={step} obadx_clean={oc_mean*100:.2f}%(med={oc_med*100:.2f}%) obadx_phone={op_mean*100:.2f}% | multi_src_med: clean={mo_med_c*100:.2f}% phone={mo_med_p*100:.2f}% blank={bfrac*100:.1f}% elapsed={(time.time()-t0)/60:.1f}m",
                        flush=True,
                    )
                    score = 0.5 * oc_mean + 0.5 * mo_med_c
                    if score < best_score:
                        best_score = score
                        BOOTSTRAP_CKPT.parent.mkdir(parents=True, exist_ok=True)
                        tmp_p = BOOTSTRAP_CKPT.with_suffix(".pt.tmp")
                        torch.save(
                            {
                                "schema": "tilawa.v6.bootstrap-zipformer-aligner/1",
                                "base_model": "scratch-bidir-zipformer2-pilot-40ms",
                                "vocab_size": 45,
                                "steps": prior_steps + step,
                                "val_per": round(oc_mean, 5),
                                "val_phone_per": round(op_mean, 5),
                                "multi_src_med_clean_per": round(mo_med_c, 5),
                                "multi_src_med_phone_per": round(mo_med_p, 5),
                                "state_dict": ddp.module.state_dict(),
                            },
                            tmp_p,
                        )
                        os.replace(tmp_p, BOOTSTRAP_CKPT)
                    if (prior_steps + step) >= 4000 and oc_mean <= 0.018 and mo_med_c <= 0.025 and op_mean <= 0.045:
                        stop_flag[0] = 1
                dist.broadcast(stop_flag, src=0)
                if int(stop_flag.item()) == 1:
                    stop_early = True
                    break
            if step >= max_steps:
                break

    # Final validation across all unseen-speaker val splits on rank 0
    if rank == 0:
        oc_mean, oc_med, bfrac = _eval_subset(val_obadx, eval_phone=False)
        op_mean, _, _ = _eval_subset(val_obadx[:600], eval_phone=True)
        _, mo_med_c, _ = _eval_subset(val_other, eval_phone=False)
        _, mo_med_p, _ = _eval_subset(val_other[:600], eval_phone=True)
        BOOTSTRAP_CKPT.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = BOOTSTRAP_CKPT.with_suffix(".pt.tmp")
        torch.save(
            {
                "schema": "tilawa.v6.bootstrap-zipformer-aligner/1",
                "base_model": "scratch-bidir-zipformer2-pilot-40ms",
                "vocab_size": 45,
                "steps": prior_steps + step,
                "val_per": round(oc_mean, 5),
                "val_phone_per": round(op_mean, 5),
                "multi_src_med_clean_per": round(mo_med_c, 5),
                "multi_src_med_phone_per": round(mo_med_p, 5),
                "state_dict": ddp.module.state_dict(),
            },
            tmp_p,
        )
        os.replace(tmp_p, BOOTSTRAP_CKPT)
        h = hashlib.sha256()
        with BOOTSTRAP_CKPT.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        meta = {
            "schema": "tilawa.v6.bootstrap-aligner-meta/1",
            "architecture": "scratch-bidir-zipformer2-pilot-40ms",
            "ckpt_path": str(BOOTSTRAP_CKPT),
            "ckpt_sha256": h.hexdigest(),
            "steps": prior_steps + step,
            "val_per": round(oc_mean, 5),
            "val_phone_per": round(op_mean, 5),
            "multi_src_med_clean_per": round(mo_med_c, 5),
            "multi_src_med_phone_per": round(mo_med_p, 5),
            "blank_frac": round(bfrac, 4),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        BOOTSTRAP_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[Stage A2 DONE] obadx_clean={oc_mean*100:.2f}% obadx_phone={op_mean*100:.2f}% multi_med_clean={mo_med_c*100:.2f}% multi_med_phone={mo_med_p*100:.2f}% steps={prior_steps+step} ckpt_sha={h.hexdigest()[:16]}",
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()


def _adapt_r2_worker(rank: int, world_size: int, max_steps: int, seed: int):
    """Round-2 clean-room phone adaptation of our own Round-1 Zipformer2 aligner (ZERO external weights, ZERO legacy data)."""
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader
    from rapidfuzz.distance import Levenshtein

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29562"
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(f"cuda:{rank}")
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)

    tlog_train: list[tuple[str, int, int, list[int]]] = []
    tlog_durs: list[float] = []
    tlog_val: list[tuple[str, int, int, list[int]]] = []
    studio_train: list[tuple[str, int, int, list[int]]] = []
    studio_durs: list[float] = []
    studio_val: list[tuple[str, int, int, list[int]]] = []

    for mp in sorted((CLEAN_ROOT / "tlog-tars-v2").glob("tlog-*.jsonl")):
        with mp.open("r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                rec = json.loads(line)
                dur_s = float(rec.get("duration_s") or 0.0)
                if dur_s > 28.0:
                    continue
                item = (rec["tar"], int(rec["flac_offset"]), int(rec["flac_size"]), rec["v6_45_ids"])
                sb = int(hashlib.sha256(str(rec["speaker_id"]).encode("utf-8")).hexdigest()[:8], 16) % 100
                if sb < 2:
                    tlog_val.append(item)
                else:
                    tlog_train.append(item)
                    tlog_durs.append(dur_s)

    rng = random.Random(seed)
    for mp in sorted((CLEAN_ROOT / "aligned-studio-v2").glob("studio-*.jsonl")):
        with mp.open("r", encoding="utf-8") as fin:
            for idx_l, line in enumerate(fin):
                if idx_l % 12 != 0 or not line.strip():
                    continue
                rec = json.loads(line)
                dur_s = float(rec.get("duration_s") or 0.0)
                if dur_s > 28.0:
                    continue
                item = (rec["tar"], int(rec["flac_offset"]), int(rec["flac_size"]), rec["v6_45_ids"])
                sb = int(hashlib.sha256(str(rec["speaker_id"]).encode("utf-8")).hexdigest()[:8], 16) % 100
                if sb < 2:
                    studio_val.append(item)
                else:
                    studio_train.append(item)
                    studio_durs.append(dur_s)

    rng.shuffle(tlog_val)
    rng.shuffle(studio_val)
    tlog_val = tlog_val[:800]
    studio_val = studio_val[:800]

    # Oversample Round-1 clean-room tlog 3x (~60% real crowd phone, ~40% clean studio)
    train_recs = tlog_train * 3 + studio_train[: max(len(tlog_train) * 2, 60_000)]
    train_durs = tlog_durs * 3 + studio_durs[: max(len(tlog_durs) * 2, 60_000)]
    if rank == 0:
        print(
            f"[Stage A2-R2] Adapting Round-1 Zipformer2 on {len(tlog_train)} clean-room tlog (x3) + {len(train_recs)-3*len(tlog_train)} clean studio | val: {len(tlog_val)} unseen tlog + {len(studio_val)} unseen studio",
            flush=True,
        )

    model = _build_bootstrap_zipformer(45, dropout=0.1).to(device)
    ck = torch.load(BOOTSTRAP_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"], strict=True)
    ddp = DDP(model, device_ids=[rank], find_unused_parameters=True)
    base_lr = 4.0e-4
    opt = torch.optim.AdamW(ddp.parameters(), lr=base_lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=1e-2)

    train_ds = _RawStudioCtcDataset(train_recs, is_train=True)
    batch_sampler = _LengthBucketBatchSampler(train_durs, batch_size=24, num_replicas=world_size, rank=rank, seed=seed)
    train_loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=6, collate_fn=_bootstrap_collate, pin_memory=True, persistent_workers=True)

    def _eval_subset(subset: list[tuple[str, int, int, list[int]]]) -> float:
        ddp.eval()
        vds = _RawStudioCtcDataset(subset, is_train=False, eval_phone=False)
        vdl = DataLoader(vds, batch_size=24, shuffle=False, num_workers=4, collate_fn=_bootstrap_collate)
        ed = tot = 0
        with torch.inference_mode():
            for vb in vdl:
                vx = vb["fbank"].to(device)
                vl = vb["lens10"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vlp, vlen = ddp.module(vx, vl)
                preds = vlp.argmax(-1).cpu().numpy()
                lens_np = vlen.cpu().numpy()
                off = 0
                t_cat_np = vb["t_cat"].numpy()
                for i, tl in enumerate(vb["t_lens"].tolist()):
                    tgt = t_cat_np[off : off + tl].tolist()
                    off += tl
                    hyp, prev = [], -1
                    for tok in preds[i, : int(lens_np[i])]:
                        ti = int(tok)
                        if ti != prev and ti != 0:
                            hyp.append(ti)
                        prev = ti
                    ed += Levenshtein.distance(tgt, hyp)
                    tot += len(tgt)
        ddp.train()
        return ed / max(1, tot)

    warmup = 150
    step = 0
    ep = 0
    t0 = time.time()
    ddp.train()
    while step < max_steps:
        batch_sampler.set_epoch(ep)
        ep += 1
        for batch in train_loader:
            x = batch["fbank"].to(device, non_blocking=True)
            l10 = batch["lens10"].to(device, non_blocking=True)
            t_cat = batch["t_cat"].to(device, non_blocking=True)
            t_lens = batch["t_lens"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lp, out_lens = ddp(x, l10)
                loss = F.ctc_loss(lp.float().transpose(0, 1), t_cat, out_lens, t_lens, blank=0, zero_infinity=True)
            is_fin = torch.tensor([1 if torch.isfinite(loss) else 0], device=device, dtype=torch.int32)
            dist.all_reduce(is_fin, op=dist.ReduceOp.MIN)
            if int(is_fin.item()) != 1:
                continue
            loss.backward()
            step += 1
            if step <= warmup:
                scale = max(0.05, step / float(warmup))
            else:
                prog = (step - warmup) / max(1, max_steps - warmup)
                scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            opt.param_groups[0]["lr"] = base_lr * scale
            torch.nn.utils.clip_grad_norm_(ddp.parameters(), 2.0)
            opt.step()
            if rank == 0 and (step % 250 == 0 or step == 1 or step == max_steps):
                print(f"[Stage A2-R2] step={step}/{max_steps} loss={loss.item():.4f} lr={opt.param_groups[0]['lr']:.2e} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
            if step >= max_steps:
                break

    if rank == 0:
        tlog_per = _eval_subset(tlog_val)
        stud_per = _eval_subset(studio_val)
        tmp_p = BOOTSTRAP_R2_CKPT.with_suffix(".pt.tmp")
        torch.save(
            {
                "schema": "tilawa.v6.bootstrap-zipformer-r2/1",
                "base_model": "scratch-bidir-zipformer2-pilot-40ms-phone-r2",
                "parent_sha256": json.loads(BOOTSTRAP_META.read_text("utf-8"))["ckpt_sha256"],
                "vocab_size": 45,
                "steps": step,
                "val_tlog_per": round(tlog_per, 5),
                "val_studio_per": round(stud_per, 5),
                "state_dict": ddp.module.state_dict(),
            },
            tmp_p,
        )
        os.replace(tmp_p, BOOTSTRAP_R2_CKPT)
        h = hashlib.sha256()
        with BOOTSTRAP_R2_CKPT.open("rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""):
                h.update(ch)
        meta = {
            "schema": "tilawa.v6.bootstrap-aligner-r2-meta/1",
            "architecture": "scratch-bidir-zipformer2-pilot-40ms-phone-r2",
            "ckpt_path": str(BOOTSTRAP_R2_CKPT),
            "ckpt_sha256": h.hexdigest(),
            "steps": step,
            "val_per": round(stud_per, 5),
            "val_tlog_per": round(tlog_per, 5),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }
        BOOTSTRAP_R2_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"[Stage A2-R2 DONE] val_tlog_per={tlog_per*100:.2f}% val_studio_per={stud_per*100:.2f}% ckpt_sha={h.hexdigest()[:16]}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


@app.function(
    image=gpu_image,
    gpu="H100:4",
    cpu=24,
    memory=65536,
    volumes={"/data": data_vol, "/cache": cache_vol, "/teacher": teacher_vol},
    timeout=2 * 3600,
)
def run_stage_a2_r2(max_steps: int = 2000, seed: int = 202606) -> dict[str, Any]:
    import torch.multiprocessing as mp

    data_vol.reload()
    teacher_vol.reload()
    mp.spawn(_adapt_r2_worker, args=(4, max_steps, seed), nprocs=4, join=True)
    teacher_vol.commit()
    return json.loads(BOOTSTRAP_R2_META.read_text("utf-8"))


@app.function(
    image=gpu_image,
    gpu="H100:4",
    cpu=24,
    memory=65536,
    volumes={"/data": data_vol, "/cache": cache_vol, "/teacher": teacher_vol},
    timeout=3 * 3600,
)
def run_stage_a2(max_steps: int = 8000, seed: int = 202606, resume: bool = False) -> dict[str, Any]:
    import torch.multiprocessing as mp

    data_vol.reload()
    teacher_vol.reload()
    mp.spawn(_bootstrap_worker, args=(4, max_steps, seed, resume), nprocs=4, join=True)
    teacher_vol.commit()
    return json.loads(BOOTSTRAP_META.read_text("utf-8"))


# ---------------------------------------------------------------------------
# Stage A3: Clean-Room Studio Alignment + Independent Raw tlog Selection
# ---------------------------------------------------------------------------

@app.cls(
    image=gpu_image,
    gpu=["L4", "A10G"],
    cpu=4,
    memory=16384,
    volumes={"/data": data_vol, "/cache": cache_vol, "/private": private_vol, "/teacher": teacher_vol},
    timeout=45 * 60,
    max_containers=48,
    scaledown_window=60,
)
class CleanRoomAligner:
    @modal.enter()
    def load(self):
        import torch

        sys.path.insert(0, "/repo/tools")
        from v6_features import extract_kaldi_fbank
        from v6_raw_helpers import RefV6CleanIndex

        self.torch = torch
        self.extract_fbank = extract_kaldi_fbank
        torch.backends.cuda.matmul.allow_tf32 = True
        self.fw, self.FirewallError = _load_firewall()
        self.ref45 = RefV6CleanIndex(Path("/repo/assets/ref-v6-45.json"), load_imlaey=False)

        ckpt = torch.load(BOOTSTRAP_CKPT, map_location="cpu", weights_only=False)
        self.ckpt_meta = json.loads(BOOTSTRAP_META.read_text("utf-8"))

        model = _build_bootstrap_zipformer(45, dropout=0.0)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model = model.to("cuda").eval()

    def infer_batch(self, waves: list[Any]) -> list[Any]:
        import numpy as np

        torch = self.torch
        fbs = [
            self.extract_fbank(
                np.pad(w, (0, max(0, 3200 - len(w)))) if len(w) < 3200 else w
            )
            for w in waves
        ]
        B = len(fbs)
        max_t = max(16, max(fb.size(0) for fb in fbs))
        x = torch.zeros(B, max_t, 80, dtype=torch.float32)
        lens10 = torch.tensor([max(16, fb.size(0)) for fb in fbs], dtype=torch.long)
        for i, fb in enumerate(fbs):
            x[i, : fb.size(0)] = fb
        x = x.to("cuda", non_blocking=True)
        lens10 = lens10.to("cuda", non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lp, lens = self.model(x, lens10)
        lp_np = lp.float().cpu().numpy()
        lens_np = lens.cpu().numpy()
        return [lp_np[i, : max(1, int(lens_np[i]))] for i in range(B)]

    def _align_and_slice_one(
        self,
        wav,
        canonical_words: list[list[int]],
        *,
        is_tlog: bool,
        complete_ayah: bool,
    ) -> tuple[list[dict[str, Any]], str | None]:
        import numpy as np
        from rapidfuzz.distance import Levenshtein
        from v6_ctc_align import ctc_forced_align, ctc_greedy_decode
        from v6_raw_helpers import SR, group_words_under_limit, pause_split_long_wave

        enc = self.ref45.encode_words(canonical_words, waqf_final=True)
        if enc is None:
            return [], "encode_failed"
        target_ids = enc["ids"]
        word_spans = enc["word_token_spans"]

        parts = pause_split_long_wave(wav)
        lps = []
        for i in range(0, len(parts), 4):
            grp = parts[i : i + 4]
            lps.extend(self.infer_batch([wav[a:b] for a, b in grp]))

        lp = np.concatenate(lps, axis=0)
        hyp = ctc_greedy_decode(lp, blank=0)
        per = Levenshtein.distance(target_ids, hyp) / max(1, len(target_ids))
        ratio = len(hyp) / max(1, len(target_ids))
        # Mean confidence over non-blank greedy frames
        top_ids = lp.argmax(axis=-1)
        nb = top_ids > 0
        mean_conf = float(np.exp(lp[nb, top_ids[nb]]).mean()) if np.any(nb) else 0.0

        if is_tlog:
            if per > 0.08 or not (0.85 <= ratio <= 1.15) or mean_conf < 0.75:
                return [], "tlog_v6_quality_reject"
        else:
            if per > 0.08 or not (0.85 <= ratio <= 1.15):
                return [], "studio_v6_quality_reject"

        tok_spans = ctc_forced_align(lp, target_ids, blank=0)
        if tok_spans is None:
            return [], "ctc_align_failed"

        # Piecewise sample clocks matching each pause-split segment
        clocks = []
        for (a, b), seg_lp in zip(parts, lps):
            clocks.extend(np.linspace(a, b, len(seg_lp) + 1)[:-1])
        clocks.append(len(wav))
        clocks_arr = np.asarray(clocks, dtype=np.float64)

        word_samp: list[tuple[int, int]] = []
        for lo, hi in word_spans:
            if hi <= lo:
                return [], "empty_word_span"
            s_f = tok_spans[lo][0]
            e_f = tok_spans[hi - 1][1] + 1
            word_samp.append((int(round(clocks_arr[s_f])), int(round(clocks_arr[min(len(clocks_arr) - 1, e_f)]))))

        groups = group_words_under_limit(word_samp)
        if not groups:
            return [], "word_over_29.5s"

        out_items: list[dict[str, Any]] = []
        n_words = len(word_samp)
        for first, last in groups:
            a = max(0, word_samp[first][0] - 3200)
            b = min(len(wav), word_samp[last][1] + 3200)
            if first > 0:
                a = max(a, (word_samp[first - 1][1] + word_samp[first][0]) // 2)
            if last + 1 < n_words:
                b = min(b, (word_samp[last][1] + word_samp[last + 1][0]) // 2)
            sub_wav = np.ascontiguousarray(wav[a:b], dtype=np.float32)
            dur = len(sub_wav) / SR
            if dur < 0.25 or dur > 30.0:
                continue
            sub_cw = canonical_words[first : last + 1]
            waqf = last == n_words - 1
            sub_enc = self.ref45.encode_words(sub_cw, waqf_final=waqf)
            if sub_enc is None:
                continue
            cuts = [
                [wi - first, round((word_samp[wi][0] - a) * 1000.0 / SR, 2), round((word_samp[wi][1] - a) * 1000.0 / SR, 2)]
                for wi in range(first, last + 1)
            ]
            out_items.append({
                "wav": sub_wav,
                "canonical_words": sub_cw,
                "word_cuts_ms": cuts,
                "waqf_final": waqf,
                "complete_ayah": complete_ayah and len(groups) == 1,
                "enc45": sub_enc,
                "v6_align_per": round(per, 4),
                "v6_align_ratio": round(ratio, 4),
                "v6_align_conf": round(mean_conf, 4),
                "slice_bounds": (a, b),
            })
        return out_items, None if out_items else "empty_slices"

    @modal.method()
    def align_studio_shard(self, shard_idx: int, short_man_str: str, long_man_str: str) -> dict[str, Any]:
        import soundfile as sf
        from v6_raw_helpers import pcm_sha256, sha256_bytes

        out_dir = CLEAN_ROOT / "aligned-studio-v2"
        out_dir.mkdir(parents=True, exist_ok=True)
        done_p = out_dir / f"studio-{shard_idx:04d}.done.json"
        if done_p.is_file():
            return json.loads(done_p.read_text("utf-8"))

        man_p = out_dir / f"studio-{shard_idx:04d}.jsonl"
        long_tar_p = out_dir / f"studio-sliced-{shard_idx:04d}.tar"
        stats = Counter()
        hours = 0.0
        fhs: dict[str, Any] = {}

        def _read_flac(rec: dict[str, Any]):
            tp = rec["tar"]
            fh = fhs.get(tp)
            if fh is None:
                fh = open(tp, "rb")
                fhs[tp] = fh
            fh.seek(int(rec["flac_offset"]))
            wav, _ = sf.read(io.BytesIO(fh.read(int(rec["flac_size"]))), dtype="float32")
            return wav

        try:
            with (
                man_p.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as mf,
                tarfile.open(long_tar_p.with_suffix(".tar.tmp"), "w") as tf_sliced,
            ):
                # 1. Short studio records: length-sorted dynamic batching (4x-5x faster, zero OOM!) + reuse existing raw FLAC bytes!
                short_p = Path(short_man_str)
                if short_p.is_file():
                    short_recs = [json.loads(l) for l in short_p.open("r", encoding="utf-8") if l.strip()]
                    short_recs = [r for r in short_recs if r.get("bucket") != "broad_arabic"]
                    short_recs.sort(key=lambda r: float(r.get("duration_s") or 0.0))
                    idx_s = 0
                    while idx_s < len(short_recs):
                        d0 = float(short_recs[idx_s].get("duration_s") or 0.0)
                        bs = 12 if d0 > 20.0 else 24 if d0 > 12.0 else 48
                        chunk = short_recs[idx_s : idx_s + bs]
                        idx_s += len(chunk)
                        waves = [_read_flac(r) for r in chunk]
                        lps = self.infer_batch(waves)
                        from rapidfuzz.distance import Levenshtein
                        from v6_ctc_align import ctc_forced_align, ctc_greedy_decode
                        import numpy as np

                        for rec, wav, lp in zip(chunk, waves, lps):
                            target_ids = rec["v6_45_ids"]
                            hyp = ctc_greedy_decode(lp, blank=0)
                            per = Levenshtein.distance(target_ids, hyp) / max(1, len(target_ids))
                            ratio = len(hyp) / max(1, len(target_ids))
                            if per > 0.08 or not (0.85 <= ratio <= 1.15):
                                stats["rej:studio_v6_quality"] += 1
                                continue
                            tok_spans = ctc_forced_align(lp, target_ids, blank=0)
                            if tok_spans is None:
                                stats["rej:ctc_align_failed"] += 1
                                continue
                            dur_ms = len(wav) * 1000.0 / 16000.0
                            clocks_ms = np.linspace(0.0, dur_ms, len(lp) + 1)
                            cuts = []
                            ok = True
                            for wi, (lo, hi) in enumerate(rec["word_token_spans"]):
                                if hi <= lo or hi > len(tok_spans):
                                    ok = False
                                    break
                                s_ms = float(clocks_ms[tok_spans[lo][0]])
                                e_ms = float(clocks_ms[min(len(clocks_ms) - 1, tok_spans[hi - 1][1] + 1)])
                                cuts.append([wi, round(s_ms, 2), round(e_ms, 2)])
                            if not ok:
                                stats["rej:bad_word_span"] += 1
                                continue
                            rec["word_cuts_ms"] = cuts
                            rec["v6_align_per"] = round(per, 4)
                            rec["v6_align_ratio"] = round(ratio, 4)
                            rec["v6_aligner_sha"] = self.ckpt_meta["ckpt_sha256"][:16]
                            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            stats["accepted_short"] += 1
                            hours += rec["duration_s"] / 3600.0

                # 2. Long >30s studio ayahs: pause-split + clean-room word-boundary slice into <=29.5s segments!
                long_p = Path(long_man_str)
                if long_p.is_file():
                    for line in long_p.open("r", encoding="utf-8"):
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        wav = _read_flac(rec)
                        items, why = self._align_and_slice_one(
                            wav,
                            rec["canonical_words"],
                            is_tlog=False,
                            complete_ayah=bool(rec.get("complete_ayah", False)),
                        )
                        if why:
                            stats["rej:long:" + why] += 1
                            continue
                        for it in items:
                            sub_wav = it["wav"]
                            sub_sha = pcm_sha256(sub_wav)
                            if sub_sha in self.fw.private.blocked_audio_sha256:
                                stats["rej:long:blocked_sha"] += 1
                                continue
                            a, b = it["slice_bounds"]
                            sub_uid = sha256_bytes(f"{rec['uid']}:{a}:{b}".encode("utf-8"))[:32]
                            flac = _encode_flac_bytes(sub_wav)
                            off, sz = _append_tar_flac(tf_sliced, sub_uid, flac)
                            enc = it["enc45"]
                            sub_rec = {
                                **rec,
                                "uid": sub_uid,
                                "tar": str(long_tar_p),
                                "flac_offset": off,
                                "flac_size": sz,
                                "audio_sha256": sub_sha,
                                "duration_s": round(len(sub_wav) / 16000.0, 4),
                                "waqf_final": it["waqf_final"],
                                "complete_ayah": it["complete_ayah"],
                                "canonical_words": it["canonical_words"],
                                "word_cuts_ms": it["word_cuts_ms"],
                                "v6_45_ids": enc["ids"],
                                "word_token_spans": enc["word_token_spans"],
                                "holds": {
                                    "gem": "".join(str(x) for x in enc["gem"]),
                                    "nasal": "".join(str(x) for x in enc["nasal"]),
                                    "madd": "".join(str(x) for x in enc["madd"]),
                                    "qalqalah_ctx": "".join(str(x) for x in enc["qalqalah_ctx"]),
                                },
                                "v6_align_per": it["v6_align_per"],
                                "v6_align_ratio": it["v6_align_ratio"],
                                "v6_aligner_sha": self.ckpt_meta["ckpt_sha256"][:16],
                            }
                            mf.write(json.dumps(sub_rec, ensure_ascii=False) + "\n")
                            stats["accepted_long_sliced"] += 1
                            hours += sub_rec["duration_s"] / 3600.0
        finally:
            for fh in fhs.values():
                fh.close()

        os.replace(man_p.with_suffix(".jsonl.tmp"), man_p)
        os.replace(long_tar_p.with_suffix(".tar.tmp"), long_tar_p)
        res = {
            "shard_idx": shard_idx,
            "manifest": str(man_p),
            "hours": round(hours, 3),
            "stats": dict(stats),
        }
        done_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        data_vol.commit()
        return res

    @modal.method()
    def select_tlog_batch(self, batch_idx: int, pq_paths: list[str]) -> dict[str, Any]:
        """Independently scan raw `tarteel-ai/tlog` parquets from `/cache/hf` using ONLY our clean-room bootstrap aligner."""
        import numpy as np
        import pyarrow.parquet as pq
        from rapidfuzz.distance import Levenshtein
        from v6_ctc_align import ctc_forced_align, ctc_greedy_decode
        from v6_raw_helpers import ctc_min_frames, parse_tlog_audio_path, pcm_sha256, sha256_bytes

        out_dir = CLEAN_ROOT / "tlog-tars-v2"
        out_dir.mkdir(parents=True, exist_ok=True)
        done_p = out_dir / f"tlog-{batch_idx:04d}.done.json"
        if done_p.is_file():
            return json.loads(done_p.read_text("utf-8"))

        tar_p = out_dir / f"tlog-{batch_idx:04d}.tar"
        man_p = out_dir / f"tlog-{batch_idx:04d}.jsonl"
        meta = RAW_SOURCES["tarteel-ai/tlog"]
        stats = Counter()
        hours = 0.0

        with (
            tarfile.open(tar_p.with_suffix(".tar.tmp"), "w") as tf,
            man_p.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as mf,
        ):
            for pq_str in pq_paths:
                pq_p = Path(pq_str)
                shard_stem = pq_p.stem
                pf = pq.ParquetFile(pq_p)
                row_idx = 0
                short_buf: list[dict[str, Any]] = []

                def _flush_short_buf():
                    nonlocal hours
                    if not short_buf:
                        return
                    short_buf.sort(key=lambda b: b["dur"])
                    idx_b = 0
                    while idx_b < len(short_buf):
                        d0 = short_buf[idx_b]["dur"]
                        bs = 12 if d0 > 20.0 else 24 if d0 > 12.0 else 48
                        sub = short_buf[idx_b : idx_b + bs]
                        idx_b += len(sub)
                        waves = [b["wav"] for b in sub]
                        lps = self.infer_batch(waves)
                        for b, lp in zip(sub, lps):
                            enc = b["enc45"]
                            target_ids = enc["ids"]
                            hyp = ctc_greedy_decode(lp, blank=0)
                            per = Levenshtein.distance(target_ids, hyp) / max(1, len(target_ids))
                            ratio = len(hyp) / max(1, len(target_ids))
                            top_ids = lp.argmax(axis=-1)
                            nb = top_ids > 0
                            mean_conf = float(np.exp(lp[nb, top_ids[nb]]).mean()) if np.any(nb) else 0.0
                            if per > 0.08 or not (0.85 <= ratio <= 1.15) or mean_conf < 0.75:
                                stats["rej:v6_quality"] += 1
                                continue
                            tok_spans = ctc_forced_align(lp, target_ids, blank=0)
                            if tok_spans is None:
                                stats["rej:ctc_align_failed"] += 1
                                continue
                            dur_ms = len(b["wav"]) * 1000.0 / 16000.0
                            clocks_ms = np.linspace(0.0, dur_ms, len(lp) + 1)
                            cuts = []
                            ok = True
                            for wi, (lo, hi) in enumerate(enc["word_token_spans"]):
                                if hi <= lo or hi > len(tok_spans):
                                    ok = False
                                    break
                                s_ms = float(clocks_ms[tok_spans[lo][0]])
                                e_ms = float(clocks_ms[min(len(clocks_ms) - 1, tok_spans[hi - 1][1] + 1)])
                                cuts.append([wi, round(s_ms, 2), round(e_ms, 2)])
                            if not ok:
                                stats["rej:bad_word_span"] += 1
                                continue
                            flac = _encode_flac_bytes(b["wav"])
                            off, sz = _append_tar_flac(tf, b["uid"], flac)
                            rec = {
                                "uid": b["uid"],
                                "source": "tarteel-ai/tlog",
                                "license": meta["license"],
                                "revision": meta["revision"],
                                "bucket": "phone_crowd",
                                "tar": str(tar_p),
                                "flac_offset": off,
                                "flac_size": sz,
                                "audio_sha256": b["orig_sha"],
                                "original_audio_sha256": b["orig_sha"],
                                "speaker_id": b["speaker_id"],
                                "tlog_shard": b["shard_stem"],
                                "tlog_row": b["row_idx"],
                                "surah": b["surah"],
                                "ayah": b["ayah"],
                                "ayah_end": b["ayah"],
                                "duration_s": round(b["dur"], 4),
                                "waqf_final": True,
                                "complete_ayah": True,
                                "canonical_words": b["cw"],
                                "word_cuts_ms": cuts,
                                "v6_45_ids": enc["ids"],
                                "word_token_spans": enc["word_token_spans"],
                                "holds": {
                                    "gem": "".join(str(x) for x in enc["gem"]),
                                    "nasal": "".join(str(x) for x in enc["nasal"]),
                                    "madd": "".join(str(x) for x in enc["madd"]),
                                    "qalqalah_ctx": "".join(str(x) for x in enc["qalqalah_ctx"]),
                                },
                                "supervise_holds": {"gem": True, "nasal": True, "madd": True, "qalqalah": True},
                                "v6_align_per": round(per, 4),
                                "v6_align_ratio": round(ratio, 4),
                                "v6_align_conf": round(mean_conf, 4),
                                "v6_aligner_sha": self.ckpt_meta["ckpt_sha256"][:16],
                            }
                            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            stats["accepted"] += 1
                            hours += b["dur"] / 3600.0
                    short_buf.clear()

                for batch in pf.iter_batches(batch_size=32, columns=["audio"]):
                    for row in batch.to_pylist():
                        cur_idx = row_idx
                        row_idx += 1
                        audio = row.get("audio")
                        if not isinstance(audio, dict):
                            stats["rej:no_audio"] += 1
                            continue
                        parsed = parse_tlog_audio_path(str(audio.get("path") or ""))
                        if parsed is None:
                            stats["rej:bad_filename"] += 1
                            continue
                        surah, ayah, spk_raw = parsed
                        cw = self.ref45.resolve_ayah(surah, ayah)
                        if not cw:
                            stats["rej:unresolved_ayah"] += 1
                            continue
                        try:
                            wav = _decode_audio_to_16k(audio)
                        except Exception:
                            stats["rej:decode_err"] += 1
                            continue
                        dur = len(wav) / 16000.0
                        if dur < 0.25 or dur > 180.0:
                            stats["rej:duration"] += 1
                            continue
                        if float(np.sqrt(np.mean(wav * wav))) < 1e-3:
                            stats["rej:silent"] += 1
                            continue
                        orig_sha = pcm_sha256(wav)
                        spk = f"tlog:{spk_raw}"
                        try:
                            self.fw.check_manifest_entry(
                                {
                                    "source": "tarteel-ai/tlog",
                                    "license": meta["license"],
                                    "revision": meta["revision"],
                                    "audio_sha256": orig_sha,
                                    "original_audio_sha256": orig_sha,
                                    "speaker_id": spk,
                                    "tlog_shard": shard_stem,
                                    "tlog_row": cur_idx,
                                    "surah": surah,
                                    "ayah": ayah,
                                },
                                deduplicate_audio=False,
                            )
                        except self.FirewallError as exc:
                            stats["rej:fw:" + str(exc).split(":")[0][:40]] += 1
                            continue

                        if dur <= 30.0:
                            enc45 = self.ref45.encode_words(cw, waqf_final=True)
                            if enc45 is None:
                                stats["rej:encode_failed"] += 1
                                continue
                            t_40 = max(1, (int(dur * 100) - 7) // 4)
                            if t_40 < ctc_min_frames(enc45["ids"]):
                                stats["rej:ctc_infeasible"] += 1
                                continue
                            uid = sha256_bytes(f"v6clean:tlog:{shard_stem}:{cur_idx}".encode("utf-8"))[:32]
                            short_buf.append({
                                "uid": uid,
                                "wav": wav,
                                "dur": dur,
                                "orig_sha": orig_sha,
                                "speaker_id": spk,
                                "shard_stem": shard_stem,
                                "row_idx": cur_idx,
                                "surah": surah,
                                "ayah": ayah,
                                "cw": cw,
                                "enc45": enc45,
                            })
                            if len(short_buf) >= 64:
                                _flush_short_buf()
                        else:
                            # Long tlog ayah (>30s): clean-room align & slice at word boundaries!
                            items, why = self._align_and_slice_one(wav, cw, is_tlog=True, complete_ayah=True)
                            if why:
                                stats["rej:long:" + why] += 1
                                continue
                            for it in items:
                                sub_wav = it["wav"]
                                sub_sha = pcm_sha256(sub_wav)
                                if sub_sha in self.fw.private.blocked_audio_sha256:
                                    continue
                                a, b = it["slice_bounds"]
                                sub_uid = sha256_bytes(f"v6clean:tlog:{shard_stem}:{cur_idx}:{a}:{b}".encode("utf-8"))[:32]
                                flac = _encode_flac_bytes(sub_wav)
                                off, sz = _append_tar_flac(tf, sub_uid, flac)
                                enc = it["enc45"]
                                rec = {
                                    "uid": sub_uid,
                                    "source": "tarteel-ai/tlog",
                                    "license": meta["license"],
                                    "revision": meta["revision"],
                                    "bucket": "phone_crowd",
                                    "tar": str(tar_p),
                                    "flac_offset": off,
                                    "flac_size": sz,
                                    "audio_sha256": sub_sha,
                                    "original_audio_sha256": orig_sha,
                                    "speaker_id": spk,
                                    "tlog_shard": shard_stem,
                                    "tlog_row": cur_idx,
                                    "surah": surah,
                                    "ayah": ayah,
                                    "ayah_end": ayah,
                                    "duration_s": round(len(sub_wav) / 16000.0, 4),
                                    "waqf_final": it["waqf_final"],
                                    "complete_ayah": it["complete_ayah"],
                                    "canonical_words": it["canonical_words"],
                                    "word_cuts_ms": it["word_cuts_ms"],
                                    "v6_45_ids": enc["ids"],
                                    "word_token_spans": enc["word_token_spans"],
                                    "holds": {
                                        "gem": "".join(str(x) for x in enc["gem"]),
                                        "nasal": "".join(str(x) for x in enc["nasal"]),
                                        "madd": "".join(str(x) for x in enc["madd"]),
                                        "qalqalah_ctx": "".join(str(x) for x in enc["qalqalah_ctx"]),
                                    },
                                    "supervise_holds": {"gem": True, "nasal": True, "madd": True, "qalqalah": True},
                                    "v6_align_per": it["v6_align_per"],
                                    "v6_align_ratio": it["v6_align_ratio"],
                                    "v6_align_conf": it["v6_align_conf"],
                                    "v6_aligner_sha": self.ckpt_meta["ckpt_sha256"][:16],
                                }
                                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                stats["accepted_long_sliced"] += 1
                                hours += rec["duration_s"] / 3600.0
                _flush_short_buf()

        os.replace(tar_p.with_suffix(".tar.tmp"), tar_p)
        os.replace(man_p.with_suffix(".jsonl.tmp"), man_p)
        res = {
            "batch_idx": batch_idx,
            "manifest": str(man_p),
            "hours": round(hours, 3),
            "stats": dict(stats),
        }
        done_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        data_vol.commit()
        return res


    @modal.method()
    def select_tlog_batch_r2(self, batch_idx: int, pq_paths: list[str]) -> dict[str, Any]:
        """Round-2 phone-adapted scan of clean-* tlog parquets (per<=0.12, 0.85<=ratio<=1.15, conf>=0.72)."""
        import numpy as np
        import pyarrow.parquet as pq
        from rapidfuzz.distance import Levenshtein
        from v6_ctc_align import ctc_forced_align, ctc_greedy_decode
        from v6_raw_helpers import ctc_min_frames, parse_tlog_audio_path, pcm_sha256, sha256_bytes

        # Load Round-2 phone-adapted weights lazily once per container
        if not getattr(self, "_r2_loaded", False):
            ck_r2 = self.torch.load(BOOTSTRAP_R2_CKPT, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ck_r2["state_dict"], strict=True)
            self.ckpt_meta = json.loads(BOOTSTRAP_R2_META.read_text("utf-8"))
            self._r2_loaded = True

        out_dir = CLEAN_ROOT / "tlog-tars-r2"
        out_dir.mkdir(parents=True, exist_ok=True)
        done_p = out_dir / f"tlog-{batch_idx:04d}.done.json"
        if done_p.is_file():
            return json.loads(done_p.read_text("utf-8"))

        tar_p = out_dir / f"tlog-{batch_idx:04d}.tar"
        man_p = out_dir / f"tlog-{batch_idx:04d}.jsonl"
        meta = RAW_SOURCES["tarteel-ai/tlog"]
        stats = Counter()
        hours = 0.0

        with (
            tarfile.open(tar_p.with_suffix(".tar.tmp"), "w") as tf,
            man_p.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as mf,
        ):
            for pq_str in pq_paths:
                pq_p = Path(pq_str)
                shard_stem = pq_p.stem
                pf = pq.ParquetFile(pq_p)
                row_idx = 0
                short_buf: list[dict[str, Any]] = []

                def _flush_short_buf():
                    nonlocal hours
                    if not short_buf:
                        return
                    short_buf.sort(key=lambda b: b["dur"])
                    idx_b = 0
                    while idx_b < len(short_buf):
                        d0 = short_buf[idx_b]["dur"]
                        bs = 12 if d0 > 20.0 else 24 if d0 > 12.0 else 48
                        sub = short_buf[idx_b : idx_b + bs]
                        idx_b += len(sub)
                        waves = [b["wav"] for b in sub]
                        lps = self.infer_batch(waves)
                        for b, lp in zip(sub, lps):
                            enc = b["enc45"]
                            target_ids = enc["ids"]
                            hyp = ctc_greedy_decode(lp, blank=0)
                            per = Levenshtein.distance(target_ids, hyp) / max(1, len(target_ids))
                            ratio = len(hyp) / max(1, len(target_ids))
                            top_ids = lp.argmax(axis=-1)
                            nb = top_ids > 0
                            mean_conf = float(np.exp(lp[nb, top_ids[nb]]).mean()) if np.any(nb) else 0.0
                            if per > 0.12 or not (0.85 <= ratio <= 1.15) or mean_conf < 0.72:
                                stats["rej:v6_r2_quality"] += 1
                                continue
                            tok_spans = ctc_forced_align(lp, target_ids, blank=0)
                            if tok_spans is None:
                                stats["rej:ctc_align_failed"] += 1
                                continue
                            dur_ms = len(b["wav"]) * 1000.0 / 16000.0
                            clocks_ms = np.linspace(0.0, dur_ms, len(lp) + 1)
                            cuts = []
                            ok = True
                            for wi, (lo, hi) in enumerate(enc["word_token_spans"]):
                                if hi <= lo or hi > len(tok_spans):
                                    ok = False
                                    break
                                s_ms = float(clocks_ms[tok_spans[lo][0]])
                                e_ms = float(clocks_ms[min(len(clocks_ms) - 1, tok_spans[hi - 1][1] + 1)])
                                cuts.append([wi, round(s_ms, 2), round(e_ms, 2)])
                            if not ok:
                                stats["rej:bad_word_span"] += 1
                                continue
                            flac = _encode_flac_bytes(b["wav"])
                            off, sz = _append_tar_flac(tf, b["uid"], flac)
                            rec = {
                                "uid": b["uid"],
                                "source": "tarteel-ai/tlog",
                                "license": meta["license"],
                                "revision": meta["revision"],
                                "bucket": "phone_crowd",
                                "tar": str(tar_p),
                                "flac_offset": off,
                                "flac_size": sz,
                                "audio_sha256": b["orig_sha"],
                                "original_audio_sha256": b["orig_sha"],
                                "speaker_id": b["speaker_id"],
                                "tlog_shard": b["shard_stem"],
                                "tlog_row": b["row_idx"],
                                "surah": b["surah"],
                                "ayah": b["ayah"],
                                "ayah_end": b["ayah"],
                                "duration_s": round(b["dur"], 4),
                                "waqf_final": True,
                                "complete_ayah": True,
                                "canonical_words": b["cw"],
                                "word_cuts_ms": cuts,
                                "v6_45_ids": enc["ids"],
                                "word_token_spans": enc["word_token_spans"],
                                "holds": {
                                    "gem": "".join(str(x) for x in enc["gem"]),
                                    "nasal": "".join(str(x) for x in enc["nasal"]),
                                    "madd": "".join(str(x) for x in enc["madd"]),
                                    "qalqalah_ctx": "".join(str(x) for x in enc["qalqalah_ctx"]),
                                },
                                "supervise_holds": {"gem": True, "nasal": True, "madd": True, "qalqalah": True},
                                "v6_align_per": round(per, 4),
                                "v6_align_ratio": round(ratio, 4),
                                "v6_align_conf": round(mean_conf, 4),
                                "v6_aligner_sha": self.ckpt_meta["ckpt_sha256"][:16],
                            }
                            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            stats["accepted"] += 1
                            hours += b["dur"] / 3600.0
                    short_buf.clear()

                for batch in pf.iter_batches(batch_size=32, columns=["audio"]):
                    for row in batch.to_pylist():
                        cur_idx = row_idx
                        row_idx += 1
                        audio = row.get("audio")
                        if not isinstance(audio, dict):
                            stats["rej:no_audio"] += 1
                            continue
                        parsed = parse_tlog_audio_path(str(audio.get("path") or ""))
                        if parsed is None:
                            stats["rej:bad_filename"] += 1
                            continue
                        surah, ayah, spk_raw = parsed
                        cw = self.ref45.resolve_ayah(surah, ayah)
                        if not cw:
                            stats["rej:unresolved_ayah"] += 1
                            continue
                        try:
                            wav = _decode_audio_to_16k(audio)
                        except Exception:
                            stats["rej:decode_err"] += 1
                            continue
                        dur = len(wav) / 16000.0
                        if dur < 0.25 or dur > 180.0:
                            stats["rej:duration"] += 1
                            continue
                        if float(np.sqrt(np.mean(wav * wav))) < 1e-3:
                            stats["rej:silent"] += 1
                            continue
                        orig_sha = pcm_sha256(wav)
                        spk = f"tlog:{spk_raw}"
                        try:
                            self.fw.check_manifest_entry(
                                {
                                    "source": "tarteel-ai/tlog",
                                    "license": meta["license"],
                                    "revision": meta["revision"],
                                    "audio_sha256": orig_sha,
                                    "original_audio_sha256": orig_sha,
                                    "speaker_id": spk,
                                    "tlog_shard": shard_stem,
                                    "tlog_row": cur_idx,
                                    "surah": surah,
                                    "ayah": ayah,
                                },
                                deduplicate_audio=False,
                            )
                        except self.FirewallError as exc:
                            stats["rej:fw:" + str(exc).split(":")[0][:40]] += 1
                            continue

                        if dur <= 30.0:
                            enc45 = self.ref45.encode_words(cw, waqf_final=True)
                            if enc45 is None:
                                stats["rej:encode_failed"] += 1
                                continue
                            t_40 = max(1, (int(dur * 100) - 7) // 4)
                            if t_40 < ctc_min_frames(enc45["ids"]):
                                stats["rej:ctc_infeasible"] += 1
                                continue
                            uid = sha256_bytes(f"v6clean:tlog:{shard_stem}:{cur_idx}".encode("utf-8"))[:32]
                            short_buf.append({
                                "uid": uid,
                                "wav": wav,
                                "dur": dur,
                                "orig_sha": orig_sha,
                                "speaker_id": spk,
                                "shard_stem": shard_stem,
                                "row_idx": cur_idx,
                                "surah": surah,
                                "ayah": ayah,
                                "cw": cw,
                                "enc45": enc45,
                            })
                            if len(short_buf) >= 64:
                                _flush_short_buf()
                        else:
                            items, why = self._align_and_slice_one(wav, cw, is_tlog=True, complete_ayah=True)
                            if why:
                                stats["rej:long:" + why] += 1
                                continue
                            for it in items:
                                sub_wav = it["wav"]
                                sub_sha = pcm_sha256(sub_wav)
                                if sub_sha in self.fw.private.blocked_audio_sha256:
                                    continue
                                a, b = it["slice_bounds"]
                                sub_uid = sha256_bytes(f"v6clean:tlog:{shard_stem}:{cur_idx}:{a}:{b}".encode("utf-8"))[:32]
                                flac = _encode_flac_bytes(sub_wav)
                                off, sz = _append_tar_flac(tf, sub_uid, flac)
                                enc = it["enc45"]
                                rec = {
                                    "uid": sub_uid,
                                    "source": "tarteel-ai/tlog",
                                    "license": meta["license"],
                                    "revision": meta["revision"],
                                    "bucket": "phone_crowd",
                                    "tar": str(tar_p),
                                    "flac_offset": off,
                                    "flac_size": sz,
                                    "audio_sha256": sub_sha,
                                    "original_audio_sha256": orig_sha,
                                    "speaker_id": spk,
                                    "tlog_shard": shard_stem,
                                    "tlog_row": cur_idx,
                                    "surah": surah,
                                    "ayah": ayah,
                                    "ayah_end": ayah,
                                    "duration_s": round(len(sub_wav) / 16000.0, 4),
                                    "waqf_final": it["waqf_final"],
                                    "complete_ayah": it["complete_ayah"],
                                    "canonical_words": it["canonical_words"],
                                    "word_cuts_ms": it["word_cuts_ms"],
                                    "v6_45_ids": enc["ids"],
                                    "word_token_spans": enc["word_token_spans"],
                                    "holds": {
                                        "gem": "".join(str(x) for x in enc["gem"]),
                                        "nasal": "".join(str(x) for x in enc["nasal"]),
                                        "madd": "".join(str(x) for x in enc["madd"]),
                                        "qalqalah_ctx": "".join(str(x) for x in enc["qalqalah_ctx"]),
                                    },
                                    "supervise_holds": {"gem": True, "nasal": True, "madd": True, "qalqalah": True},
                                    "v6_align_per": it["v6_align_per"],
                                    "v6_align_ratio": it["v6_align_ratio"],
                                    "v6_align_conf": it["v6_align_conf"],
                                    "v6_aligner_sha": self.ckpt_meta["ckpt_sha256"][:16],
                                }
                                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                stats["accepted_long_sliced"] += 1
                                hours += rec["duration_s"] / 3600.0
                _flush_short_buf()

        os.replace(tar_p.with_suffix(".tar.tmp"), tar_p)
        os.replace(man_p.with_suffix(".jsonl.tmp"), man_p)
        res = {"batch_idx": batch_idx, "manifest": str(man_p), "hours": round(hours, 3), "stats": dict(stats)}
        done_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        data_vol.commit()
        return res


@app.function(
    image=cpu_image,
    cpu=8,
    memory=24576,
    volumes={"/data": data_vol, "/cache": cache_vol, "/private": private_vol, "/teacher": teacher_vol},
    timeout=3 * 3600,
)
def run_stage_a3_tlog_r2(pilot_seed: int = 202606) -> dict[str, Any]:
    """Re-scan ONLY the 411 clean-* tlog parquets with our Round-2 phone-adapted aligner and rebuild immutable manifests."""
    t0 = time.time()
    data_vol.reload()
    teacher_vol.reload()
    aligner_r1 = json.loads(BOOTSTRAP_META.read_text("utf-8"))
    aligner_r2 = json.loads(BOOTSTRAP_R2_META.read_text("utf-8"))

    tlog_rev = RAW_SOURCES["tarteel-ai/tlog"]["revision"]
    tlog_snap = Path("/cache/hf/hub/datasets--tarteel-ai--tlog/snapshots") / tlog_rev
    tlog_pqs = sorted(str(p) for p in tlog_snap.rglob("*.parquet") if "/clean-" in str(p))
    tlog_batches = [tlog_pqs[i : i + 12] for i in range(0, len(tlog_pqs), 12)]
    print(f"[Stage A3-R2] Re-scanning {len(tlog_pqs)} clean-* tlog parquets in {len(tlog_batches)} parallel GPU batches...", flush=True)

    aligner = CleanRoomAligner()
    tlog_calls = [aligner.select_tlog_batch_r2.spawn(bi, b) for bi, b in enumerate(tlog_batches)]
    tlog_res = [c.get() for c in tlog_calls]
    data_vol.reload()

    man_dir = CLEAN_ROOT / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    full_out = man_dir / "v6-cleanroom-full.jsonl"
    val_out = man_dir / "v6-cleanroom-val.jsonl"
    pilot_out = man_dir / "v6-cleanroom-pilot600h.jsonl"
    m1_out = man_dir / "v6-cleanroom-m1-2800h.jsonl"

    seen_sha: set[str] = set()
    dup_n = 0
    val_speakers: set[str] = set()
    train_speakers: set[str] = set()
    val_lines: list[str] = []
    by_source_h: Counter[str] = Counter()
    by_source_n: Counter[str] = Counter()
    by_bucket: dict[str, list[tuple[str, float]]] = defaultdict(list)
    total_h = 0.0
    total_n = 0

    studio_mans = sorted((CLEAN_ROOT / "aligned-studio-v2").glob("studio-*.jsonl"))
    input_manifests = studio_mans + [Path(r["manifest"]) for r in tlog_res] + [CLEAN_ROOT / "raw-arvoice-all.jsonl"]
    with full_out.open("w", encoding="utf-8") as fout:
        for mp in input_manifests:
            if not mp.is_file():
                continue
            with mp.open("r", encoding="utf-8") as fin:
                for line in fin:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    sha = rec["audio_sha256"]
                    if sha in seen_sha:
                        dup_n += 1
                        continue
                    seen_sha.add(sha)
                    spk = _canonical_speaker_key(rec.get("source", ""), str(rec["speaker_id"]))
                    sb = int(hashlib.sha256(spk.encode("utf-8")).hexdigest()[:8], 16) % 100
                    if sb < 2:
                        val_speakers.add(spk)
                        val_lines.append(line)
                        continue
                    train_speakers.add(spk)
                    fout.write(line)
                    dh = rec["duration_s"] / 3600.0
                    total_h += dh
                    total_n += 1
                    by_source_h[rec["source"]] += dh
                    by_source_n[rec["source"]] += 1
                    by_bucket[rec["bucket"]].append((line, rec["duration_s"]))

    assert len(val_speakers & train_speakers) == 0, "Speaker overlap between train and val!"
    val_overflow = 0
    if len(val_lines) > 5000:
        rng_v = random.Random(pilot_seed)
        rng_v.shuffle(val_lines)
        val_overflow = len(val_lines) - 5000
        val_lines = val_lines[:5000]
    with val_out.open("w", encoding="utf-8") as fv:
        for line in val_lines:
            fv.write(line)

    rng = random.Random(pilot_seed)
    pilot_targets = {"phone_crowd": 250.0, "clean_mushaf": 310.0, "broad_arabic": 44.0}
    pilot_lines: list[str] = []
    pilot_h: dict[str, float] = {}
    for bkt, cap_h in pilot_targets.items():
        pool = list(by_bucket.get(bkt, []))
        rng.shuffle(pool)
        acc = 0.0
        for line, ds in pool:
            if acc >= cap_h:
                break
            pilot_lines.append(line)
            acc += ds / 3600.0
        pilot_h[bkt] = round(acc, 2)
    rng.shuffle(pilot_lines)
    with pilot_out.open("w", encoding="utf-8") as fp:
        for line in pilot_lines:
            fp.write(line)

    rng_m1 = random.Random(pilot_seed + 1)
    m1_lines: list[str] = []
    m1_h: dict[str, float] = {}
    for bkt, cap_h in (("phone_crowd", 10_000.0), ("broad_arabic", 10_000.0), ("clean_mushaf", 2100.0)):
        pool = list(by_bucket.get(bkt, []))
        rng_m1.shuffle(pool)
        acc = 0.0
        for line, ds in pool:
            if acc >= cap_h:
                break
            m1_lines.append(line)
            acc += ds / 3600.0
        m1_h[bkt] = round(acc, 2)
    rng_m1.shuffle(m1_lines)
    with m1_out.open("w", encoding="utf-8") as fm1:
        for line in m1_lines:
            fm1.write(line)

    def _fsha(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""):
                h.update(ch)
        return h.hexdigest()

    audit = {
        "schema": "tilawa.v6.cleanroom-corpus-audit/2",
        "provenance": "100% independent raw /cache ingest + 2-round scratch-trained clean-room Bidirectional Zipformer2 CTC aligner (R1 studio -> R2 phone-adapted on R1 clean-room tlog, ZERO external weights, ZERO legacy generations, ZERO manifest-s1)",
        "aligner_r1_meta": aligner_r1,
        "aligner_r2_meta": aligner_r2,
        "elapsed_s": round(time.time() - t0, 1),
        "tlog_mode": "clean-r2",
        "total_accepted_utts": total_n,
        "total_accepted_hours": round(total_h, 2),
        "train_speakers": len(train_speakers),
        "val_speakers": len(val_speakers),
        "speaker_overlap": len(val_speakers & train_speakers),
        "val_utts": len(val_lines),
        "val_overflow_dropped": val_overflow,
        "global_dedup_dropped": dup_n,
        "pilot_total_hours": round(sum(pilot_h.values()), 2),
        "pilot_hours_by_bucket": pilot_h,
        "m1_total_hours": round(sum(m1_h.values()), 2),
        "m1_hours_by_bucket": m1_h,
        "hours_by_source": {k: round(v, 2) for k, v in sorted(by_source_h.items())},
        "utts_by_source": dict(sorted(by_source_n.items())),
        "manifest_sha256": {
            "full": _fsha(full_out),
            "val": _fsha(val_out),
            "pilot": _fsha(pilot_out),
            "m1_2800h": _fsha(m1_out),
        },
        "raw_sources": RAW_SOURCES,
    }
    (man_dir / "v6-cleanroom-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    data_vol.commit()
    print(json.dumps(audit, indent=2), flush=True)
    return audit


@app.function(
    image=cpu_image,
    cpu=8,
    memory=24576,
    volumes={"/data": data_vol, "/cache": cache_vol, "/private": private_vol, "/teacher": teacher_vol},
    timeout=3 * 3600,
)
def run_stage_a3(tlog_mode: str = "all", pilot_seed: int = 202606) -> dict[str, Any]:
    """Orchestrate Stage A3: align all studio shards + scan all raw tlog shards + write immutable clean-room manifests."""
    t0 = time.time()
    data_vol.reload()
    teacher_vol.reload()
    if not BOOTSTRAP_CKPT.is_file():
        raise FileNotFoundError(f"Missing bootstrap aligner checkpoint: {BOOTSTRAP_CKPT}")
    aligner_meta = json.loads(BOOTSTRAP_META.read_text("utf-8"))
    if float(aligner_meta.get("val_per", 1.0)) > 0.05:
        raise RuntimeError(
            f"Fail-closed: bootstrap aligner val_per={aligner_meta.get('val_per')} exceeds 5% gate! Finish Stage A2 first."
        )

    # 1. Spawn studio alignment workers for every Stage A1 shard
    short_mans = sorted((CLEAN_ROOT / "raw-studio").glob("raw-*.jsonl"))
    aligner = CleanRoomAligner()
    studio_calls = []
    for idx, sm in enumerate(short_mans):
        lm = CLEAN_ROOT / "raw-long" / sm.name.replace("raw-", "long-")
        studio_calls.append(aligner.align_studio_shard.spawn(idx, str(sm), str(lm)))

    # 2. Spawn raw tlog selection workers directly from `/cache/hf`
    tlog_rev = RAW_SOURCES["tarteel-ai/tlog"]["revision"]
    tlog_snap = Path("/cache/hf/hub/datasets--tarteel-ai--tlog/snapshots") / tlog_rev
    tlog_pqs = sorted(str(p) for p in tlog_snap.rglob("*.parquet"))
    if tlog_mode == "clean":
        tlog_pqs = [p for p in tlog_pqs if "/clean-" in p]
    tlog_batches = [tlog_pqs[i : i + 12] for i in range(0, len(tlog_pqs), 12)]
    print(
        f"[Stage A3] Launching {len(studio_calls)} studio aligners + {len(tlog_batches)} raw tlog workers ({len(tlog_pqs)} parquets, mode={tlog_mode})",
        flush=True,
    )
    tlog_calls = [aligner.select_tlog_batch.spawn(bi, b) for bi, b in enumerate(tlog_batches)]

    studio_res = [c.get() for c in studio_calls]
    tlog_res = [c.get() for c in tlog_calls]
    data_vol.reload()

    # 3. Merge, globally dedup audio_sha256, build speaker-disjoint val + full + 600h pilot manifests!
    man_dir = CLEAN_ROOT / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    full_out = man_dir / "v6-cleanroom-full.jsonl"
    val_out = man_dir / "v6-cleanroom-val.jsonl"
    pilot_out = man_dir / "v6-cleanroom-pilot600h.jsonl"
    m1_out = man_dir / "v6-cleanroom-m1-2800h.jsonl"

    seen_sha: set[str] = set()
    dup_n = 0
    val_speakers: set[str] = set()
    train_speakers: set[str] = set()
    val_lines: list[str] = []
    by_source_h: Counter[str] = Counter()
    by_source_n: Counter[str] = Counter()
    by_bucket: dict[str, list[tuple[str, float]]] = defaultdict(list)
    total_h = 0.0
    total_n = 0

    input_manifests = (
        [Path(r["manifest"]) for r in studio_res]
        + [Path(r["manifest"]) for r in tlog_res]
        + [CLEAN_ROOT / "raw-arvoice-all.jsonl"]
    )
    with full_out.open("w", encoding="utf-8") as fout:
        for mp in input_manifests:
            if not mp.is_file():
                continue
            with mp.open("r", encoding="utf-8") as fin:
                for line in fin:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    sha = rec["audio_sha256"]
                    if sha in seen_sha:
                        dup_n += 1
                        continue
                    seen_sha.add(sha)
                    spk = _canonical_speaker_key(rec.get("source", ""), str(rec["speaker_id"]))
                    sb = int(hashlib.sha256(spk.encode("utf-8")).hexdigest()[:8], 16) % 100
                    if sb < 2:
                        val_speakers.add(spk)
                        val_lines.append(line)
                        continue
                    train_speakers.add(spk)
                    fout.write(line)
                    dh = rec["duration_s"] / 3600.0
                    total_h += dh
                    total_n += 1
                    by_source_h[rec["source"]] += dh
                    by_source_n[rec["source"]] += 1
                    by_bucket[rec["bucket"]].append((line, rec["duration_s"]))

    assert len(val_speakers & train_speakers) == 0, "Speaker overlap between train and val!"
    val_overflow = 0
    if len(val_lines) > 5000:
        rng_v = random.Random(pilot_seed)
        rng_v.shuffle(val_lines)
        val_overflow = len(val_lines) - 5000
        val_lines = val_lines[:5000]
    with val_out.open("w", encoding="utf-8") as fv:
        for line in val_lines:
            fv.write(line)

    # Stratified 600h pilot subset for clean-room pilot verification
    rng = random.Random(pilot_seed)
    pilot_targets = {"phone_crowd": 250.0, "clean_mushaf": 310.0, "broad_arabic": 44.0}
    pilot_lines: list[str] = []
    pilot_h: dict[str, float] = {}
    for bkt, cap_h in pilot_targets.items():
        pool = list(by_bucket.get(bkt, []))
        rng.shuffle(pool)
        acc = 0.0
        for line, ds in pool:
            if acc >= cap_h:
                break
            pilot_lines.append(line)
            acc += ds / 3600.0
        pilot_h[bkt] = round(acc, 2)
    rng.shuffle(pilot_lines)
    with pilot_out.open("w", encoding="utf-8") as fp:
        for line in pilot_lines:
            fp.write(line)

    # Balanced Milestone 1 manifest (~2,800h): ALL clean-room phone tlog + ALL ArVoice + stratified ~2,100h clean studio
    rng_m1 = random.Random(pilot_seed + 1)
    m1_lines: list[str] = []
    m1_h: dict[str, float] = {}
    for bkt, cap_h in (("phone_crowd", 10_000.0), ("broad_arabic", 10_000.0), ("clean_mushaf", 2100.0)):
        pool = list(by_bucket.get(bkt, []))
        rng_m1.shuffle(pool)
        acc = 0.0
        for line, ds in pool:
            if acc >= cap_h:
                break
            m1_lines.append(line)
            acc += ds / 3600.0
        m1_h[bkt] = round(acc, 2)
    rng_m1.shuffle(m1_lines)
    with m1_out.open("w", encoding="utf-8") as fm1:
        for line in m1_lines:
            fm1.write(line)

    def _fsha(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""):
                h.update(ch)
        return h.hexdigest()

    audit = {
        "schema": "tilawa.v6.cleanroom-corpus-audit/1",
        "provenance": "100% independent raw /cache ingest + scratch-trained clean-room 23M Bidirectional Zipformer2 CTC aligner (relative pos attention, ZERO external pretrained weights, ZERO legacy generations, ZERO manifest-s1, ZERO muaalem-model)",
        "aligner_meta": aligner_meta,
        "elapsed_s": round(time.time() - t0, 1),
        "tlog_mode": tlog_mode,
        "total_accepted_utts": total_n,
        "total_accepted_hours": round(total_h, 2),
        "train_speakers": len(train_speakers),
        "val_speakers": len(val_speakers),
        "speaker_overlap": len(val_speakers & train_speakers),
        "val_utts": len(val_lines),
        "val_overflow_dropped": val_overflow,
        "global_dedup_dropped": dup_n,
        "pilot_total_hours": round(sum(pilot_h.values()), 2),
        "pilot_hours_by_bucket": pilot_h,
        "m1_total_hours": round(sum(m1_h.values()), 2),
        "m1_hours_by_bucket": m1_h,
        "hours_by_source": {k: round(v, 2) for k, v in sorted(by_source_h.items())},
        "utts_by_source": dict(sorted(by_source_n.items())),
        "manifest_sha256": {
            "full": _fsha(full_out),
            "val": _fsha(val_out),
            "pilot": _fsha(pilot_out),
            "m1_2800h": _fsha(m1_out),
        },
        "raw_sources": RAW_SOURCES,
    }
    (man_dir / "v6-cleanroom-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    data_vol.commit()
    print(json.dumps(audit, indent=2), flush=True)
    return audit


@app.function(
    image=cpu_image,
    cpu=8,
    memory=16384,
    volumes={"/data": data_vol, "/cache": cache_vol},
    timeout=30 * 60,
)
def build_clean_aug_bank(n_sim_rirs: int = 3000, max_noise_s: float = 10.0, seed: int = 202606) -> dict[str, Any]:
    """Build 100% clean-room Apache-2.0 noise & RIR banks strictly from OpenSLR-28 (`RIRS_NOISES`, Ko et al. 2017).

    Zero `obadx/freesound-commercial-50k-noise-only` and zero `/student/aug/` dependency!
    Writes `/data/v6-cleanroom/aug/noise.npz`, `/data/v6-cleanroom/aug/rir.npz`, and `aug-audit.json` with exact SHA-256s.
    """
    import urllib.request
    import zipfile
    import numpy as np
    import soundfile as sf
    import soxr

    SR = 16000
    t0 = time.time()
    aug_dir = CLEAN_ROOT / "aug"
    aug_dir.mkdir(parents=True, exist_ok=True)

    # Prefer cached OpenSLR-28 zip in /cache/hf if present; otherwise download directly from openslr.org/resources/28/rirs_noises.zip (Apache-2.0)
    zpath = None
    for cand in sorted(Path("/cache").rglob("rirs_noises.zip")):
        if cand.is_file() and cand.stat().st_size > 100_000_000:
            zpath = cand
            break
    source_url = "https://www.openslr.org/resources/28/rirs_noises.zip"
    if zpath is None:
        zpath = Path("/tmp/rirs_noises.zip")
        urllib.request.urlretrieve(source_url, zpath)

    zip_sha = hashlib.sha256(zpath.read_bytes()).hexdigest()
    ex_dir = Path("/tmp/openslr28")
    ex_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(ex_dir)

    def _load16k(p: Path) -> np.ndarray | None:
        try:
            w, sr = sf.read(str(p), dtype="float32")
            if w.ndim > 1:
                w = w[:, 0]
            if sr != SR:
                w = soxr.resample(w, sr, SR)
            return np.ascontiguousarray(w, dtype=np.float32)
        except Exception:
            return None

    def _pack(waves: list[np.ndarray]) -> dict[str, np.ndarray]:
        lens = np.array([len(w) for w in waves], dtype=np.int64)
        return {
            "data": np.concatenate(waves).astype(np.float16),
            "offsets": np.concatenate([[0], np.cumsum(lens)]),
        }

    # 1. Clean Apache-2.0 noise bank: OpenSLR-28 pointsource_noises + real_rirs_isotropic_noises (*noise*.wav)
    noise_files = sorted(
        list(ex_dir.rglob("pointsource_noises/*.wav"))
        + [p for p in ex_dir.rglob("real_rirs_isotropic_noises/*.wav") if "noise" in p.name.lower()]
    )
    noises: list[np.ndarray] = []
    for p in noise_files:
        w = _load16k(p)
        if w is None or len(w) < SR:
            continue
        # Slice long noise recordings into <= max_noise_s non-overlapping clips so bank has rich variety
        step = int(max_noise_s * SR)
        for off in range(0, len(w), step):
            seg = w[off : off + step]
            if len(seg) >= SR and float(np.sqrt(np.mean(seg ** 2))) > 1e-4:
                noises.append(seg / max(1e-3, float(np.abs(seg).max())))

    # 2. Clean Apache-2.0 RIR bank: OpenSLR-28 real RIRs + simulated RIRs
    real_rirs = sorted(p for p in ex_dir.rglob("real_rirs_isotropic_noises/*.wav") if "noise" not in p.name.lower())
    sim_rirs = sorted(ex_dir.rglob("simulated_rirs/**/*.wav"))
    random.Random(seed).shuffle(sim_rirs)
    rirs: list[np.ndarray] = []
    for p in real_rirs + sim_rirs[:n_sim_rirs]:
        w = _load16k(p)
        if w is None or len(w) < 64:
            continue
        w = w[:SR]
        rirs.append(w / max(1e-6, float(np.abs(w).max())))

    noise_p = aug_dir / "noise.npz"
    rir_p = aug_dir / "rir.npz"
    np.savez(noise_p, **_pack(noises))
    np.savez(rir_p, **_pack(rirs))

    audit = {
        "schema": "tilawa.v6.cleanroom-aug-audit/1",
        "source": "OpenSLR-28 RIRS_NOISES (Ko et al., ICASSP 2017)",
        "source_url": source_url,
        "license": "apache-2.0",
        "zip_sha256": zip_sha,
        "noise_clips": len(noises),
        "noise_hours": round(sum(len(w) for w in noises) / SR / 3600.0, 3),
        "noise_sha256": hashlib.sha256(noise_p.read_bytes()).hexdigest(),
        "rir_clips": len(rirs),
        "real_rirs": len(real_rirs),
        "rir_sha256": hashlib.sha256(rir_p.read_bytes()).hexdigest(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (aug_dir / "aug-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    data_vol.commit()
    print(json.dumps(audit, indent=2), flush=True)
    return audit


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    volumes={"/data": data_vol},
    timeout=20 * 60,
)
def resplit_canonical_manifests(pilot_seed: int = 202606) -> dict[str, Any]:
    """Re-partition existing clean-room full+val manifests by canonical cross-source reciter identity (0 overlap)."""
    t0 = time.time()
    data_vol.reload()
    man_dir = CLEAN_ROOT / "manifests"
    old_audit_p = man_dir / "v6-cleanroom-audit.json"
    old_audit = json.loads(old_audit_p.read_text("utf-8")) if old_audit_p.is_file() else {}

    all_lines: list[str] = []
    seen_sha: set[str] = set()
    for fname in ("v6-cleanroom-full.jsonl", "v6-cleanroom-val.jsonl"):
        p = man_dir / fname
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                rec = json.loads(line)
                sha = rec["audio_sha256"]
                if sha in seen_sha:
                    continue
                seen_sha.add(sha)
                all_lines.append(line)

    full_out = man_dir / "v6-cleanroom-full.jsonl"
    val_out = man_dir / "v6-cleanroom-val.jsonl"
    pilot_out = man_dir / "v6-cleanroom-pilot600h.jsonl"
    m1_out = man_dir / "v6-cleanroom-m1-2800h.jsonl"

    val_speakers: set[str] = set()
    train_speakers: set[str] = set()
    val_lines: list[str] = []
    by_source_h: Counter[str] = Counter()
    by_source_n: Counter[str] = Counter()
    by_bucket: dict[str, list[tuple[str, float]]] = defaultdict(list)
    total_h = 0.0
    total_n = 0

    with full_out.open("w", encoding="utf-8") as fout:
        for line in all_lines:
            rec = json.loads(line)
            cspk = _canonical_speaker_key(rec.get("source", ""), str(rec["speaker_id"]))
            sb = int(hashlib.sha256(cspk.encode("utf-8")).hexdigest()[:8], 16) % 100
            if sb < 2:
                val_speakers.add(cspk)
                val_lines.append(line)
                continue
            train_speakers.add(cspk)
            fout.write(line)
            dh = rec["duration_s"] / 3600.0
            total_h += dh
            total_n += 1
            by_source_h[rec["source"]] += dh
            by_source_n[rec["source"]] += 1
            by_bucket[rec["bucket"]].append((line, rec["duration_s"]))

    assert len(val_speakers & train_speakers) == 0, "Canonical speaker overlap between train and val!"
    val_overflow = 0
    if len(val_lines) > 5000:
        rng_v = random.Random(pilot_seed)
        rng_v.shuffle(val_lines)
        val_overflow = len(val_lines) - 5000
        val_lines = val_lines[:5000]
    with val_out.open("w", encoding="utf-8") as fv:
        for line in val_lines:
            fv.write(line)

    rng = random.Random(pilot_seed)
    pilot_targets = {"phone_crowd": 250.0, "clean_mushaf": 310.0, "broad_arabic": 44.0}
    pilot_lines: list[str] = []
    pilot_h: dict[str, float] = {}
    for bkt, cap_h in pilot_targets.items():
        pool = list(by_bucket.get(bkt, []))
        rng.shuffle(pool)
        acc = 0.0
        for line, ds in pool:
            if acc >= cap_h:
                break
            pilot_lines.append(line)
            acc += ds / 3600.0
        pilot_h[bkt] = round(acc, 2)
    rng.shuffle(pilot_lines)
    with pilot_out.open("w", encoding="utf-8") as fp:
        for line in pilot_lines:
            fp.write(line)

    rng_m1 = random.Random(pilot_seed + 1)
    m1_lines: list[str] = []
    m1_h: dict[str, float] = {}
    for bkt, cap_h in (("phone_crowd", 10_000.0), ("broad_arabic", 10_000.0), ("clean_mushaf", 2100.0)):
        pool = list(by_bucket.get(bkt, []))
        rng_m1.shuffle(pool)
        acc = 0.0
        for line, ds in pool:
            if acc >= cap_h:
                break
            m1_lines.append(line)
            acc += ds / 3600.0
        m1_h[bkt] = round(acc, 2)
    rng_m1.shuffle(m1_lines)
    with m1_out.open("w", encoding="utf-8") as fm1:
        for line in m1_lines:
            fm1.write(line)

    def _fsha(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for ch in iter(lambda: f.read(1 << 20), b""):
                h.update(ch)
        return h.hexdigest()

    audit = {
        **old_audit,
        "schema": "tilawa.v6.cleanroom-corpus-audit/3",
        "speaker_split_method": "canonical_cross_source_reciter_identity_sha256_mod100",
        "elapsed_s": round(time.time() - t0, 1),
        "total_accepted_utts": total_n,
        "total_accepted_hours": round(total_h, 2),
        "train_canonical_speakers": len(train_speakers),
        "val_canonical_speakers": len(val_speakers),
        "canonical_speaker_overlap": len(val_speakers & train_speakers),
        "val_utts": len(val_lines),
        "val_overflow_dropped": val_overflow,
        "pilot_total_hours": round(sum(pilot_h.values()), 2),
        "pilot_hours_by_bucket": pilot_h,
        "m1_total_hours": round(sum(m1_h.values()), 2),
        "m1_hours_by_bucket": m1_h,
        "hours_by_source": {k: round(v, 2) for k, v in sorted(by_source_h.items())},
        "utts_by_source": dict(sorted(by_source_n.items())),
        "manifest_sha256": {
            "full": _fsha(full_out),
            "val": _fsha(val_out),
            "pilot": _fsha(pilot_out),
            "m1_2800h": _fsha(m1_out),
        },
        "raw_sources": RAW_SOURCES,
    }
    old_audit_p.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    data_vol.commit()
    print(json.dumps(audit, indent=2), flush=True)
    return audit


@app.local_entrypoint()
def main(stage: str = "all", max_steps: int = 8000, tlog_mode: str = "all", resume: bool = False):
    if stage in ("pack-raw-studio", "all"):
        run_stage_a1.remote()
    if stage in ("train-bootstrap", "all"):
        run_stage_a2.remote(max_steps=max_steps, resume=resume)
    if stage in ("align-and-select", "all"):
        run_stage_a3.remote(tlog_mode=tlog_mode)
    if stage in ("adapt-tlog-r2", "tlog-r2"):
        run_stage_a2_r2.remote(max_steps=min(max_steps, 2000))
    if stage in ("reselect-tlog-r2", "tlog-r2"):
        run_stage_a3_tlog_r2.remote()
    if stage == "build-clean-aug":
        build_clean_aug_bank.remote()
    if stage == "resplit-canonical":
        resplit_canonical_manifests.remote()
    if stage not in ("pack-raw-studio", "train-bootstrap", "align-and-select", "adapt-tlog-r2", "reselect-tlog-r2", "tlog-r2", "build-clean-aug", "resplit-canonical", "all"):
        raise ValueError(f"Unknown stage: {stage}")
