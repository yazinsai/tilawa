"""Cycle 1 Independently Redesigned Real-Phone & Consented-Learner Data Recovery Pipeline.

Recovers untapped real-phone & consented learner audio WITHOUT touching any held-out exam
and WITHOUT using any legacy v2-v5 models or targets:
  1. `recover-tlog`: scans all 332 unopened `unclean-*` shards (321,363 rows) + previously
     rejected rows of `clean-*` shards in `tarteel-ai/tlog` (CC-BY-4.0), deduplicating against
     already-accepted `v6-cleanroom-full.jsonl` audio hashes.
     Two-tier honest labeling using TWO completely independent architectures:
       - Model A: fresh `v6-c1-teacher-45` (`facebook/w2v-bert-2.0`, MIT, trained with 45% short
         1-4 word crops & 25% scrambled concats so it cannot memorize ayahs).
       - Model B: scratch `bootstrap-zipformer-r2.pt` (Bidirectional Zipformer2, 1.87% unseen tlog PER).
     * Tier A (`tlog_canonical_teacher`): noisy/accented clean recitation where `PER(hyp_T, canon) <= 0.14`
       and `conf_T >= 0.78` -> canonical `v6_45_ids` + forced-aligned `word_cuts_ms` + holds.
     * Tier B (`tlog_as_spoken_2model`): real mistakes, partials, repeats, stumbles where
       `PER(hyp_T, canon) > 0.14`, `conf_T >= 0.84`, `conf_A >= 0.72`, and `PER(hyp_T, hyp_A) <= 0.10`
       -> labeled strictly with `hyp_T` (AS ACTUALLY SPOKEN!) so the stream learns NOT to auto-correct!
  2. `recover-learners`: ingests strictly approved & consented learner audio with fail-closed `V6Firewall`:
       - `sobolev210/quran-recitation-errors` (MIT)
       - `help/v1` train split ONLY (`split == "train"`, cross-checked against all eval splits)
       - `field-dev-v2` ONLY the 76 `trainingEligibleSessionIds` (`trainingConsented && trainingEligible`),
         pause-segmented into 2-14s utterances and labeled strictly as-spoken via two-model agreement!
  3. `build-manifests`: merges `v6-cleanroom-m1-2800h.jsonl` + Cycle 1 recovered phone & learner shards
     with 0 speaker overlap and 0 audio-hash overlap against `v6-cleanroom-val.jsonl` and all holdouts.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tarfile
import time
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent.parent

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        "transformers==4.49.0",
        "numpy==1.26.4",
        "scipy==1.14.1",
        "soundfile==0.12.1",
        "pyarrow==17.0.0",
        "rapidfuzz==3.14.1",
    )
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(ROOT / "tools/_icefall_zipformer", "/repo/tools/_icefall_zipformer")
    .add_local_file(ROOT / "tools/v6_inventory.py", "/repo/tools/v6_inventory.py")
    .add_local_file(ROOT / "tools/v6_features.py", "/repo/tools/v6_features.py")
    .add_local_file(ROOT / "tools/v6_stream_model.py", "/repo/tools/v6_stream_model.py")
    .add_local_file(ROOT / "tools/v6_ctc_align.py", "/repo/tools/v6_ctc_align.py")
    .add_local_file(ROOT / "tools/v6_firewall.py", "/repo/tools/v6_firewall.py")
    .add_local_file(ROOT / "tools/v6_raw_helpers.py", "/repo/tools/v6_raw_helpers.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.py", "/repo/tools/bench_v2_blocklist.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
    .add_local_file(ROOT / "tools/lab_reciters.py", "/repo/tools/lab_reciters.py")
    .add_local_file(ROOT / "packages/core/assets/ref-v6-45.json", "/repo/assets/ref-v6-45.json")
)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pyarrow==17.0.0", "numpy==1.26.4")
    .add_local_file(ROOT / "tools/v6_firewall.py", "/repo/tools/v6_firewall.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.py", "/repo/tools/bench_v2_blocklist.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
    .add_local_file(ROOT / "tools/lab_reciters.py", "/repo/tools/lab_reciters.py")
)

app = modal.App("tilawa-v6-cycle1-data-recover", image=cpu_image)
data_vol = modal.Volume.from_name("tilawa-v2-data")
cache_vol = modal.Volume.from_name("tilawa-hf-cache")
private_vol = modal.Volume.from_name("tilawa-private-eval")
help_vol = modal.Volume.from_name("tilawa-help")
teacher_vol = modal.Volume.from_name("tilawa-v2-teacher")

CLEAN_ROOT = Path("/data/v6-cleanroom")
TLOG_REV = "9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51"
SOBOLEV_REV = "d196cd3132c69cd361d28cf6a8b442ae4e0bf0b4"
BOOTSTRAP_R2_CKPT = Path("/teacher/v6-bootstrap-aligner/bootstrap-zipformer-r2.pt")


def _load_firewall():
    sys.path.insert(0, "/repo/tools")
    from v6_firewall import FirewallError, V6Firewall

    fw = V6Firewall(
        blocklist_path=Path("/repo/tools/bench_v2_blocklist.json"),
        private_split_path=Path("/private/splits/help-v2-split.json"),
        require_private_split=True,
    )
    norm_path = Path("/data/manifests/holdout-normalized-hashes.json")
    if not norm_path.is_file():
        raise FirewallError("Missing /data/manifests/holdout-normalized-hashes.json")
    hdoc = json.loads(norm_path.read_text("utf-8"))
    norm_hashes = hdoc.get("pcm_sha256", [])
    if not isinstance(norm_hashes, list) or not norm_hashes:
        raise FirewallError("Invalid holdout-normalized-hashes.json")
    extra_blocked = {h.lower() for h in norm_hashes if isinstance(h, str)}
    # Also block all field-eval-v2 audio hashes & eval contributor hashes directly from manifest!
    hm_p = Path("/private/help-v2/manifest.json")
    if hm_p.is_file():
        hm_doc = json.loads(hm_p.read_text("utf-8"))
        for row in hm_doc.get("sessions", []):
            if row.get("split") == "field-eval-v2":
                if row.get("sha256"):
                    extra_blocked.add(str(row["sha256"]).lower())
    fw.private.blocked_audio_sha256 = fw.private.blocked_audio_sha256 | frozenset(extra_blocked)
    return fw, FirewallError


def _encode_flac_bytes(wav) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, wav, 16000, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def _append_tar_flac(tf: tarfile.TarFile, uid: str, flac_bytes: bytes) -> tuple[int, int]:
    ti = tarfile.TarInfo(name=f"{uid}.flac")
    ti.size = len(flac_bytes)
    ti.mtime = 0
    tf.addfile(ti, io.BytesIO(flac_bytes))
    data_off = tf.fileobj.tell() - ((len(flac_bytes) + 511) // 512) * 512
    return int(data_off), len(flac_bytes)


def _decode_audio_to_16k(audio_obj: Any):
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf
    import subprocess

    raw_bytes = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
    audio_path = audio_obj.get("path") if isinstance(audio_obj, dict) else str(audio_obj)
    if raw_bytes:
        try:
            w, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        except Exception:
            p = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
                input=raw_bytes,
                capture_output=True,
                check=True,
            )
            return np.frombuffer(p.stdout, dtype=np.float32).copy()
    else:
        try:
            w, sr = sf.read(audio_path, dtype="float32")
        except Exception:
            p = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", audio_path, "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
                capture_output=True,
                check=True,
            )
            return np.frombuffer(p.stdout, dtype=np.float32).copy()
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != 16000:
        from math import gcd

        g = gcd(int(sr), 16000)
        w = resample_poly(w, 16000 // g, int(sr) // g).astype(np.float32, copy=False)
    return np.ascontiguousarray(w, dtype=np.float32)


def _build_teacher_module(vocab_size: int = 45):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import Wav2Vec2BertModel

    class TilawaV6Teacher(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = Wav2Vec2BertModel.from_pretrained("facebook/w2v-bert-2.0")
            hdim = self.backbone.config.hidden_size
            self.drop = nn.Dropout(0.0)
            self.head_phonemes = nn.Linear(hdim, vocab_size)
            self.head_holds = nn.Linear(hdim, 3)

        def forward(self, input_features: torch.Tensor, attention_mask: torch.Tensor):
            out = self.backbone(input_features=input_features, attention_mask=attention_mask)
            h = out.last_hidden_state
            return {
                "teacher_phonemes": F.log_softmax(self.head_phonemes(h), dim=-1),
                "lengths_20ms": torch.clamp(attention_mask.sum(dim=-1), max=h.size(1)),
            }

    return TilawaV6Teacher()


def _build_bootstrap_zipformer(vocab_size: int = 45):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    sys.path.insert(0, "/repo/tools")
    from _icefall_zipformer import make_pad_mask
    from _icefall_zipformer.subsampling import Conv2dSubsampling
    from _icefall_zipformer.zipformer import Zipformer2
    from v6_stream_model import StreamConfig

    class CleanBootstrapZipformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = StreamConfig(tier="pilot", vocab_size=vocab_size, dropout=0.0)
            a = cfg.arch()
            self.full_dim = max(a["encoder_dim"])
            self.encoder_embed = Conv2dSubsampling(in_channels=80, out_channels=a["encoder_dim"][0], dropout=0.0)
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
                dropout=0.0,
                causal=False,
                chunk_size=(-1,),
                left_context_frames=(-1,),
            )
            self.norm = nn.LayerNorm(self.full_dim)
            self.drop = nn.Dropout(0.0)
            self.head_phonemes = nn.Linear(self.full_dim, vocab_size)

        def forward(self, fbank: torch.Tensor, lengths_10ms: torch.Tensor):
            x, x_lens = self.encoder_embed(fbank, lengths_10ms)
            x = x.permute(1, 0, 2)
            pad_mask = make_pad_mask(x_lens, max_len=x.size(0))
            out, out_lens = self.encoder(x, x_lens, src_key_padding_mask=pad_mask)
            h = self.norm(out.transpose(0, 1))
            return F.log_softmax(self.head_phonemes(h), dim=-1), out_lens

    return CleanBootstrapZipformer()


def _canonical_speaker_key(source: str, speaker_id: str) -> str:
    s = str(speaker_id or "unknown").strip()
    if ":" in s:
        return s
    return f"{source}:{s}"


@app.function(cpu=4, memory=16384, volumes={"/data": data_vol}, timeout=600)
def build_existing_sha_index() -> str:
    """Persist set of already-accepted audio_sha256 from v6-cleanroom-full.jsonl for O(1) dedup."""
    data_vol.reload()
    out_p = CLEAN_ROOT / "cycle1-existing-tlog-shas.json"
    shas: set[str] = set()
    for p in sorted((CLEAN_ROOT / "tlog-tars-r2").glob("tlog-*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("original_audio_sha256"):
                    shas.add(r["original_audio_sha256"])
                if r.get("audio_sha256"):
                    shas.add(r["audio_sha256"])
    out_p.write_text(json.dumps(sorted(shas)) + "\n", encoding="utf-8")
    data_vol.commit()
    print(f"[dedup-index] Saved {len(shas)} existing tlog audio SHAs -> {out_p}", flush=True)
    return str(out_p)


@app.cls(
    image=gpu_image,
    gpu=["L4", "A10G"],
    cpu=4,
    memory=24576,
    volumes={
        "/data": data_vol,
        "/cache": cache_vol.read_only(),
        "/private": private_vol.read_only(),
        "/help": help_vol.read_only(),
        "/teacher": teacher_vol.read_only(),
    },
    timeout=55 * 60,
    max_containers=36,
    scaledown_window=60,
)
class TwoModelHonestLabeler:
    @modal.enter()
    def load(self):
        self.teacher_run_id = "v6-c1-teacher-45"
        import torch
        from transformers import SeamlessM4TFeatureExtractor

        sys.path.insert(0, "/repo/tools")
        from v6_features import extract_kaldi_fbank
        from v6_raw_helpers import RefV6CleanIndex

        self.torch = torch
        self.extract_fbank = extract_kaldi_fbank
        torch.backends.cuda.matmul.allow_tf32 = True
        self.fw, self.FirewallError = _load_firewall()
        self.ref45 = RefV6CleanIndex(Path("/repo/assets/ref-v6-45.json"), load_imlaey=False)

        # Model A: fresh honest w2v-bert-2.0 teacher
        t_ckpt_p = Path(f"/teacher/v6-teachers/{self.teacher_run_id}/latest.pt")
        if not t_ckpt_p.is_file():
            raise FileNotFoundError(f"Missing honest teacher checkpoint: {t_ckpt_p}")
        t_ck = torch.load(t_ckpt_p, map_location="cpu", weights_only=False)
        self.fe = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0", local_files_only=True)
        self.teacher = _build_teacher_module(45)
        self.teacher.load_state_dict(t_ck["model"], strict=True)
        self.teacher = self.teacher.to("cuda").eval()
        self.teacher_tag = f"{self.teacher_run_id}:ep{t_ck.get('epoch', '?')}"

        # Model B: independent scratch Bidirectional Zipformer2 phone aligner
        a_ck = torch.load(BOOTSTRAP_R2_CKPT, map_location="cpu", weights_only=False)
        self.aligner = _build_bootstrap_zipformer(45)
        self.aligner.load_state_dict(a_ck["state_dict"], strict=True)
        self.aligner = self.aligner.to("cuda").eval()

        # Existing tlog audio SHAs for O(1) dedup
        sha_p = CLEAN_ROOT / "cycle1-existing-tlog-shas.json"
        self.existing_shas: set[str] = set(json.loads(sha_p.read_text("utf-8"))) if sha_p.is_file() else set()

    def infer_teacher_batch(self, waves: list[Any]) -> list[Any]:
        import numpy as np

        torch = self.torch
        feats = [
            self.fe(np.pad(w, (0, max(0, 3200 - len(w)))) if len(w) < 3200 else w, sampling_rate=16000, return_tensors="pt")["input_features"][0]
            for w in waves
        ]
        B = len(feats)
        max_t = max(f.size(0) for f in feats)
        x = torch.zeros(B, max_t, feats[0].size(1), dtype=torch.float32)
        mask = torch.zeros(B, max_t, dtype=torch.long)
        for i, f in enumerate(feats):
            x[i, : f.size(0)] = f
            mask[i, : f.size(0)] = 1
        x = x.to("cuda", non_blocking=True)
        mask = mask.to("cuda", non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.teacher(x, mask)
        lps = out["teacher_phonemes"].float().cpu().numpy()
        ls = out["lengths_20ms"].cpu().numpy()
        return [lps[i, : max(1, min(int(ls[i]), lps.shape[1]))] for i in range(B)]

    def infer_aligner_batch(self, waves: list[Any]) -> list[Any]:
        import numpy as np

        torch = self.torch
        fbs = [
            self.extract_fbank(np.pad(w, (0, max(0, 3200 - len(w)))) if len(w) < 3200 else w)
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
            lp, lens = self.aligner(x, lens10)
        lp_np = lp.float().cpu().numpy()
        lens_np = lens.cpu().numpy()
        return [lp_np[i, : max(1, int(lens_np[i]))] for i in range(B)]

    @staticmethod
    def _mean_nonblank_conf(lp) -> float:
        import numpy as np

        top = lp.argmax(axis=-1)
        nb = top > 0
        return float(np.exp(lp[nb, top[nb]]).mean()) if np.any(nb) else 0.0

    def _build_as_spoken_record(
        self,
        *,
        uid: str,
        source: str,
        license_id: str,
        revision: str,
        bucket: str,
        tar_p: Path,
        off: int,
        sz: int,
        audio_sha: str,
        speaker_id: str,
        dur: float,
        hyp_t: list[int],
        conf_t: float,
        conf_a: float,
        agree_per: float,
        recovery_tier: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        z = "0" * len(hyp_t)
        rec: dict[str, Any] = {
            "uid": uid,
            "source": source,
            "license": license_id,
            "revision": revision,
            "bucket": bucket,
            "tar": str(tar_p),
            "flac_offset": off,
            "flac_size": sz,
            "audio_sha256": audio_sha,
            "original_audio_sha256": audio_sha,
            "speaker_id": speaker_id,
            "duration_s": round(dur, 4),
            "as_spoken": True,
            "complete_ayah": False,
            "waqf_final": False,
            "canonical_words": [],
            "word_cuts_ms": [],
            "v6_45_ids": hyp_t,
            "word_token_spans": [],
            "holds": {"gem": z, "nasal": z, "madd": z, "qalqalah_ctx": z},
            "supervise_holds": {"gem": False, "nasal": False, "madd": False, "qalqalah": False},
            "teacher_conf": round(conf_t, 4),
            "aligner_conf": round(conf_a, 4),
            "two_model_agree_per": round(agree_per, 4),
            "recovery_tier": recovery_tier,
            "teacher_tag": self.teacher_tag,
        }
        if extra:
            rec.update(extra)
        return rec

    @modal.method()
    def recover_tlog_batch(self, batch_idx: int, pq_paths: list[str], subset_tag: str = "unclean") -> dict[str, Any]:
        import numpy as np
        import pyarrow.parquet as pq
        from rapidfuzz.distance import Levenshtein
        from v6_ctc_align import ctc_forced_align, ctc_greedy_decode
        from v6_raw_helpers import ctc_min_frames, parse_tlog_audio_path, pcm_sha256, sha256_bytes

        out_dir = CLEAN_ROOT / f"cycle1-tlog-{subset_tag}-v2"
        out_dir.mkdir(parents=True, exist_ok=True)
        done_p = out_dir / f"{subset_tag}-{batch_idx:04d}.done.json"
        if done_p.is_file():
            return json.loads(done_p.read_text("utf-8"))

        tar_p = out_dir / f"{subset_tag}-{batch_idx:04d}.tar"
        man_p = out_dir / f"{subset_tag}-{batch_idx:04d}.jsonl"
        stats = Counter()
        hours_canon = 0.0
        hours_spoken = 0.0

        with (
            tarfile.open(tar_p.with_suffix(".tar.tmp"), "w") as tf,
            man_p.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as mf,
        ):
            for pq_str in pq_paths:
                pq_p = Path(pq_str)
                shard_stem = pq_p.stem
                pf = pq.ParquetFile(pq_p)
                row_idx = 0
                buf: list[dict[str, Any]] = []

                def _flush():
                    nonlocal hours_canon, hours_spoken
                    if not buf:
                        return
                    buf.sort(key=lambda b: b["dur"])
                    i = 0
                    while i < len(buf):
                        d0 = buf[i]["dur"]
                        bs = 8 if d0 > 14.0 else 16 if d0 > 8.0 else 28
                        sub = buf[i : i + bs]
                        i += len(sub)
                        lps_t = self.infer_teacher_batch([b["wav"] for b in sub])

                        need_aligner: list[tuple[dict[str, Any], list[int], float]] = []
                        for b, lp_t in zip(sub, lps_t):
                            hyp_t = ctc_greedy_decode(lp_t, blank=0)
                            conf_t = self._mean_nonblank_conf(lp_t)
                            if len(hyp_t) < 4 or conf_t < 0.72:
                                stats["rej:low_teacher_conf"] += 1
                                continue

                            # Tier A: Canonical teacher-verified noisy/accented recitation
                            enc = b.get("enc45")
                            accepted_canon = False
                            if enc is not None:
                                tgt = enc["ids"]
                                per_c = Levenshtein.distance(tgt, hyp_t) / max(1, len(tgt))
                                ratio_c = len(hyp_t) / max(1, len(tgt))
                                if per_c <= 0.14 and 0.82 <= ratio_c <= 1.18 and conf_t >= 0.78:
                                    tok_spans = ctc_forced_align(lp_t, tgt, blank=0)
                                    if tok_spans is not None:
                                        dur_ms = len(b["wav"]) * 1000.0 / 16000.0
                                        clocks_ms = np.linspace(0.0, dur_ms, len(lp_t) + 1)
                                        cuts = []
                                        ok = True
                                        for wi, (lo, hi) in enumerate(enc["word_token_spans"]):
                                            if hi <= lo or hi > len(tok_spans):
                                                ok = False
                                                break
                                            s_ms = float(clocks_ms[tok_spans[lo][0]])
                                            e_ms = float(clocks_ms[min(len(clocks_ms) - 1, tok_spans[hi - 1][1] + 1)])
                                            cuts.append([wi, round(s_ms, 2), round(e_ms, 2)])
                                        if ok:
                                            flac = _encode_flac_bytes(b["wav"])
                                            off, sz = _append_tar_flac(tf, b["uid"], flac)
                                            rec = {
                                                "uid": b["uid"],
                                                "source": "tarteel-ai/tlog",
                                                "license": "cc-by-4.0",
                                                "revision": TLOG_REV,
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
                                                "v6_45_ids": tgt,
                                                "word_token_spans": enc["word_token_spans"],
                                                "holds": {
                                                    "gem": "".join(str(x) for x in enc["gem"]),
                                                    "nasal": "".join(str(x) for x in enc["nasal"]),
                                                    "madd": "".join(str(x) for x in enc["madd"]),
                                                    "qalqalah_ctx": "".join(str(x) for x in enc["qalqalah_ctx"]),
                                                },
                                                "supervise_holds": {"gem": True, "nasal": True, "madd": True, "qalqalah": True},
                                                "v6_align_per": round(per_c, 4),
                                                "v6_align_ratio": round(ratio_c, 4),
                                                "teacher_conf": round(conf_t, 4),
                                                "recovery_tier": f"tlog_{subset_tag}_canonical_teacher",
                                                "teacher_tag": self.teacher_tag,
                                            }
                                            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                            stats["accepted_canonical"] += 1
                                            hours_canon += b["dur"] / 3600.0
                                            accepted_canon = True

                            if not accepted_canon and len(hyp_t) >= 8 and conf_t >= 0.84:
                                est_t40 = max(1, (int(b["dur"] * 100) - 7) // 4)
                                if est_t40 >= ctc_min_frames(hyp_t) + 2:
                                    need_aligner.append((b, hyp_t, conf_t))
                                else:
                                    stats["rej:spoken_ctc_infeasible"] += 1
                            elif not accepted_canon:
                                stats["rej:tier_a_and_low_conf"] += 1

                        if need_aligner:
                            lps_a = self.infer_aligner_batch([x[0]["wav"] for x in need_aligner])
                            for (b, hyp_t, conf_t), lp_a in zip(need_aligner, lps_a):
                                hyp_a = ctc_greedy_decode(lp_a, blank=0)
                                conf_a = self._mean_nonblank_conf(lp_a)
                                agree_per = Levenshtein.distance(hyp_t, hyp_a) / max(1, len(hyp_t))
                                if agree_per <= 0.10 and conf_a >= 0.72:
                                    flac = _encode_flac_bytes(b["wav"])
                                    off, sz = _append_tar_flac(tf, b["uid"], flac)
                                    rec = self._build_as_spoken_record(
                                        uid=b["uid"],
                                        source="tarteel-ai/tlog",
                                        license_id="cc-by-4.0",
                                        revision=TLOG_REV,
                                        bucket="phone_crowd",
                                        tar_p=tar_p,
                                        off=off,
                                        sz=sz,
                                        audio_sha=b["orig_sha"],
                                        speaker_id=b["speaker_id"],
                                        dur=b["dur"],
                                        hyp_t=hyp_t,
                                        conf_t=conf_t,
                                        conf_a=conf_a,
                                        agree_per=agree_per,
                                        recovery_tier=f"tlog_{subset_tag}_as_spoken_2model",
                                        extra={
                                            "tlog_shard": b["shard_stem"],
                                            "tlog_row": b["row_idx"],
                                            "surah": b["surah"],
                                            "ayah": b["ayah"],
                                        },
                                    )
                                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                    stats["accepted_as_spoken"] += 1
                                    hours_spoken += b["dur"] / 3600.0
                                else:
                                    stats["rej:2model_disagree"] += 1
                    buf.clear()

                for batch in pf.iter_batches(batch_size=32, columns=["audio"]):
                    for row in batch.to_pylist():
                        cur_idx = row_idx
                        row_idx += 1
                        audio = row.get("audio")
                        if not isinstance(audio, dict):
                            stats["rej:no_audio"] += 1
                            continue
                        parsed = parse_tlog_audio_path(str(audio.get("path") or ""))
                        if parsed is not None:
                            surah, ayah, spk_raw = parsed
                            spk = f"tlog:{spk_raw}"
                        else:
                            # Unclean tlog shards use `<uuid>_<ts>_float64_48000_1.wav` without surah/ayah metadata;
                            # still strictly gated by V6Firewall (tlog_shard, tlog_row, normalized audio SHA-256) and
                            # labeled ONLY via two-model independent acoustic agreement!
                            surah, ayah = 0, 0
                            raw_p = Path(str(audio.get("path") or f"row_{cur_idx}")).stem
                            spk = f"tlog-u:{raw_p.split('_')[0][:36]}"
                        try:
                            wav = _decode_audio_to_16k(audio)
                        except Exception:
                            stats["rej:decode_err"] += 1
                            continue
                        dur = len(wav) / 16000.0
                        if dur < 0.4 or dur > 20.0:
                            stats["rej:duration"] += 1
                            continue
                        if float(np.sqrt(np.mean(wav * wav))) < 1e-3:
                            stats["rej:silent"] += 1
                            continue
                        orig_sha = pcm_sha256(wav)
                        if orig_sha in self.existing_shas:
                            stats["skip:already_in_r2"] += 1
                            continue
                        try:
                            self.fw.check_manifest_entry(
                                {
                                    "source": "tarteel-ai/tlog",
                                    "license": "cc-by-4.0",
                                    "revision": TLOG_REV,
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
                            stats["rej:fw:" + str(exc).split(":")[0][:36]] += 1
                            continue

                        cw = self.ref45.resolve_ayah(surah, ayah) if (surah >= 1 and ayah >= 1) else None
                        enc45 = self.ref45.encode_words(cw, waqf_final=True) if cw else None
                        if enc45 is not None:
                            t_40 = max(1, (int(dur * 100) - 7) // 4)
                            if t_40 < ctc_min_frames(enc45["ids"]):
                                enc45 = None  # Still eligible for Tier B as-spoken partial!

                        uid = sha256_bytes(f"v6c1:tlog:{subset_tag}:{shard_stem}:{cur_idx}".encode("utf-8"))[:32]
                        buf.append({
                            "uid": uid,
                            "wav": wav,
                            "dur": dur,
                            "orig_sha": orig_sha,
                            "speaker_id": spk,
                            "shard_stem": shard_stem,
                            "row_idx": cur_idx,
                            "surah": surah,
                            "ayah": ayah,
                            "cw": cw or [],
                            "enc45": enc45,
                        })
                        if len(buf) >= 56:
                            _flush()
                _flush()

        os.replace(tar_p.with_suffix(".tar.tmp"), tar_p)
        os.replace(man_p.with_suffix(".jsonl.tmp"), man_p)
        res = {
            "batch_idx": batch_idx,
            "subset": subset_tag,
            "manifest": str(man_p),
            "hours_canonical": round(hours_canon, 3),
            "hours_as_spoken": round(hours_spoken, 3),
            "stats": dict(stats),
        }
        done_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        data_vol.commit()
        return res

    @modal.method()
    def recover_learners(self) -> dict[str, Any]:
        """Recover strictly approved & consented learner audio (`sobolev210`, `help/v1` train, `field-dev-v2` 76 eligible)."""
        import numpy as np
        import pyarrow.parquet as pq
        from rapidfuzz.distance import Levenshtein
        from v6_ctc_align import ctc_greedy_decode
        from v6_raw_helpers import ctc_min_frames, pause_split_long_wave, pcm_sha256, sha256_bytes

        out_dir = CLEAN_ROOT / "cycle1-learners"
        out_dir.mkdir(parents=True, exist_ok=True)
        tar_p = out_dir / "learners.tar"
        man_p = out_dir / "learners.jsonl"
        stats = Counter()
        hours_by_src: dict[str, float] = defaultdict(float)
        utts_by_src: Counter[str] = Counter()

        candidates: list[dict[str, Any]] = []

        # 1. sobolev210/quran-recitation-errors (MIT)
        sob_snap = Path(f"/cache/hf/hub/datasets--sobolev210--quran-recitation-errors/snapshots/{SOBOLEV_REV}")
        if sob_snap.is_dir():
            for pq_p in sorted(sob_snap.rglob("*.parquet")):
                pf = pq.ParquetFile(pq_p)
                cols = pf.schema_arrow.names
                aud_col = "audio" if "audio" in cols else None
                if not aud_col:
                    continue
                row_i = 0
                for batch in pf.iter_batches(batch_size=32, columns=[aud_col]):
                    for row in batch.to_pylist():
                        row_i += 1
                        try:
                            wav = _decode_audio_to_16k(row[aud_col])
                        except Exception:
                            stats["sob:decode_err"] += 1
                            continue
                        dur = len(wav) / 16000.0
                        if dur < 0.4 or dur > 20.0 or float(np.sqrt(np.mean(wav * wav))) < 1e-3:
                            stats["sob:dur_or_silent"] += 1
                            continue
                        sha = pcm_sha256(wav)
                        spk = f"sobolev:{pq_p.stem}:{row_i}"
                        try:
                            self.fw.check_manifest_entry({
                                "source": "sobolev210/quran-recitation-errors",
                                "license": "mit",
                                "revision": SOBOLEV_REV,
                                "audio_sha256": sha,
                                "original_audio_sha256": sha,
                                "speaker_id": spk,
                            })
                        except self.FirewallError as exc:
                            stats["sob:fw:" + str(exc).split(":")[0][:30]] += 1
                            continue
                        candidates.append({
                            "uid": sha256_bytes(f"v6c1:sob:{pq_p.stem}:{row_i}".encode("utf-8"))[:32],
                            "source": "sobolev210/quran-recitation-errors",
                            "license": "mit",
                            "revision": SOBOLEV_REV,
                            "bucket": "phone_crowd",
                            "wav": wav,
                            "dur": dur,
                            "sha": sha,
                            "speaker_id": spk,
                        })

        # 2. help/v1 train ONLY (split == "train", fail-closed join against /help/raw/submissions.jsonl!)
        help_lbl = Path("/help/labels.jsonl")
        help_sub_p = Path("/help/raw/submissions.jsonl")
        raw_sub_by_id: dict[str, dict[str, Any]] = {}
        if help_sub_p.is_file():
            for sline in help_sub_p.read_text("utf-8").splitlines():
                if not sline.strip():
                    continue
                sr = json.loads(sline)
                sid = str(sr.get("id") or "")
                if sid:
                    raw_sub_by_id[sid] = sr
        if help_lbl.is_file():
            if not raw_sub_by_id:
                raise RuntimeError("Fail-closed: /help/raw/submissions.jsonl missing or empty; refusing to invent help/v1 consent")
            for line in help_lbl.read_text("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("split") != "train":
                    stats["helpv1:skip_non_train"] += 1
                    continue
                clip_id = str(r.get("id") or r.get("clipId") or "")
                spk_raw = str(r.get("speaker") or r.get("contributor") or r.get("sessionId") or "")
                sub = raw_sub_by_id.get(clip_id)
                if not sub:
                    stats["helpv1:missing_raw_submission"] += 1
                    continue
                sub_consent_ver = str(sub.get("consent") or "").strip()
                if sub_consent_ver != "2026-09-30":
                    stats["helpv1:unverified_consent_version"] += 1
                    continue
                wav_rel = r.get("wav") or r.get("audio") or f"wav/{clip_id}.wav"
                wav_p = Path("/help") / str(wav_rel).lstrip("/")
                if not wav_p.is_file():
                    stats["helpv1:missing_wav"] += 1
                    continue
                try:
                    wav = _decode_audio_to_16k(str(wav_p))
                except Exception:
                    stats["helpv1:decode_err"] += 1
                    continue
                dur = len(wav) / 16000.0
                if dur < 0.4 or dur > 20.0 or float(np.sqrt(np.mean(wav * wav))) < 1e-3:
                    stats["helpv1:dur_or_silent"] += 1
                    continue
                sha = pcm_sha256(wav)
                consent_obj = {
                    "send": True,
                    "training": True,
                    "policy": "help-v1-cc-by-4.0",
                    "version": sub_consent_ver,
                }
                entry = {
                    "source": "help/v1",
                    "license": "consented",
                    "revision": "help-v1-2026-09-30",
                    "audio_sha256": sha,
                    "original_audio_sha256": sha,
                    "clip_id": clip_id,
                    "speaker_id": spk_raw,
                    "contributor_hash": spk_raw,
                    "consent": consent_obj,
                }
                try:
                    self.fw.check_manifest_entry(entry)
                except self.FirewallError as exc:
                    stats["helpv1:fw:" + str(exc).split(":")[0][:30]] += 1
                    continue
                candidates.append({
                    "uid": sha256_bytes(f"v6c1:helpv1:{sha}".encode("utf-8"))[:32],
                    "source": "help/v1",
                    "license": "consented",
                    "revision": "help-v1-2026-09-30",
                    "bucket": "phone_crowd",
                    "wav": wav,
                    "dur": dur,
                    "sha": sha,
                    "speaker_id": f"helpv1:{hashlib.sha256(spk_raw.encode('utf-8')).hexdigest()[:16]}",
                    "consent_ref": clip_id,
                    "consent_version": sub_consent_ver,
                })

        # 3. field-dev-v2 strictly the 76 trainingEligibleSessionIds (fail-closed V6Firewall!)
        hm_p = Path("/private/help-v2/manifest.json")
        if hm_p.is_file():
            hm_doc = json.loads(hm_p.read_text("utf-8"))
            for row in hm_doc.get("sessions", []):
                if row.get("split") != "field-dev-v2":
                    stats["fdv2:skip_non_dev"] += 1
                    continue
                if not row.get("trainingConsented") or not row.get("trainingEligible"):
                    stats["fdv2:skip_not_eligible"] += 1
                    continue
                aud_p = Path("/private/help-v2") / str(row["audio"]).lstrip("/")
                if not aud_p.is_file():
                    stats["fdv2:missing_audio"] += 1
                    continue
                try:
                    full_wav = _decode_audio_to_16k(str(aud_p))
                except Exception:
                    stats["fdv2:decode_err"] += 1
                    continue
                full_sha = pcm_sha256(full_wav)
                contrib = str(row.get("contributor") or "")
                sess_id = str(row.get("id") or row.get("sessionId") or "")
                consent_obj = row.get("consent")
                try:
                    self.fw.check_manifest_entry(
                        {
                            "source": "field-dev-v2",
                            "license": "consented",
                            "revision": "field-dev-v2-2026-11-24",
                            "audio_sha256": full_sha,
                            "original_audio_sha256": full_sha,
                            "session_id": sess_id,
                            "report_id": sess_id,
                            "contributor_hash": contrib,
                            "speaker_id": contrib,
                            "consent": consent_obj,
                        },
                        deduplicate_audio=False,
                    )
                except self.FirewallError as exc:
                    stats["fdv2:fw:" + str(exc).split(":")[0][:30]] += 1
                    continue

                # Pause-slice long real-phone sessions into natural 2-14s utterances!
                parts = pause_split_long_wave(full_wav, max_chunk_s=14.0, min_chunk_s=3.0)
                for pi, (a, b) in enumerate(parts):
                    seg = np.ascontiguousarray(full_wav[a:b], dtype=np.float32)
                    dur = len(seg) / 16000.0
                    if dur < 1.0 or dur > 16.0 or float(np.sqrt(np.mean(seg * seg))) < 1e-3:
                        continue
                    seg_sha = pcm_sha256(seg)
                    if seg_sha in self.fw.private.blocked_audio_sha256:
                        continue
                    candidates.append({
                        "uid": sha256_bytes(f"v6c1:fdv2:{seg_sha}:{pi}".encode("utf-8"))[:32],
                        "source": "field-dev-v2",
                        "license": "consented",
                        "revision": "field-dev-v2-2026-11-24",
                        "bucket": "phone_crowd",
                        "wav": seg,
                        "dur": dur,
                        "sha": seg_sha,
                        "speaker_id": f"fdv2:{hashlib.sha256(contrib.encode('utf-8')).hexdigest()[:16]}",
                        "consent_ref": sess_id,
                        "consent_version": str((consent_obj or {}).get("version") or ""),
                    })

        # Label all learner candidates strictly AS-SPOKEN via two-model acoustic agreement!
        candidates.sort(key=lambda c: c["dur"])
        with (
            tarfile.open(tar_p.with_suffix(".tar.tmp"), "w") as tf,
            man_p.with_suffix(".jsonl.tmp").open("w", encoding="utf-8") as mf,
        ):
            i = 0
            while i < len(candidates):
                sub = candidates[i : i + 16]
                i += len(sub)
                waves = [c["wav"] for c in sub]
                lps_t = self.infer_teacher_batch(waves)
                lps_a = self.infer_aligner_batch(waves)
                for c, lp_t, lp_a in zip(sub, lps_t, lps_a):
                    hyp_t = ctc_greedy_decode(lp_t, blank=0)
                    hyp_a = ctc_greedy_decode(lp_a, blank=0)
                    conf_t = self._mean_nonblank_conf(lp_t)
                    conf_a = self._mean_nonblank_conf(lp_a)
                    if len(hyp_t) < 6 or conf_t < 0.80 or conf_a < 0.65:
                        stats[f"{c['source']}:rej_conf"] += 1
                        continue
                    agree_per = Levenshtein.distance(hyp_t, hyp_a) / max(1, len(hyp_t))
                    if agree_per > 0.14:
                        stats[f"{c['source']}:rej_disagree"] += 1
                        continue
                    est_t40 = max(1, (int(c["dur"] * 100) - 7) // 4)
                    if est_t40 < ctc_min_frames(hyp_t) + 2:
                        stats[f"{c['source']}:rej_ctc_infeasible"] += 1
                        continue
                    flac = _encode_flac_bytes(c["wav"])
                    off, sz = _append_tar_flac(tf, c["uid"], flac)
                    rec = self._build_as_spoken_record(
                        uid=c["uid"],
                        source=c["source"],
                        license_id=c["license"],
                        revision=c["revision"],
                        bucket=c["bucket"],
                        tar_p=tar_p,
                        off=off,
                        sz=sz,
                        audio_sha=c["sha"],
                        speaker_id=c["speaker_id"],
                        dur=c["dur"],
                        hyp_t=hyp_t,
                        conf_t=conf_t,
                        conf_a=conf_a,
                        agree_per=agree_per,
                        recovery_tier="learner_as_spoken_2model",
                    )
                    if c.get("consent_ref"):
                        rec["consent_ref"] = c["consent_ref"]
                        rec["consent_version"] = c.get("consent_version", "")
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    hours_by_src[c["source"]] += c["dur"] / 3600.0
                    utts_by_src[c["source"]] += 1

        os.replace(tar_p.with_suffix(".tar.tmp"), tar_p)
        os.replace(man_p.with_suffix(".jsonl.tmp"), man_p)
        summary = {
            "manifest": str(man_p),
            "candidates_total": len(candidates),
            "accepted_utts_by_source": dict(utts_by_src),
            "accepted_hours_by_source": {k: round(v, 3) for k, v in hours_by_src.items()},
            "stats": dict(stats),
        }
        (out_dir / "learners-audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        data_vol.commit()
        return summary


@app.function(cpu=8, memory=24576, volumes={"/data": data_vol, "/private": private_vol}, timeout=1800)
def build_cycle1_manifests() -> dict[str, Any]:
    """Merge v6-cleanroom-m1-2800h + Cycle 1 recovered phone/learner shards with strict 0 speaker/hash overlap vs val."""
    t0 = time.time()
    data_vol.reload()
    man_dir = CLEAN_ROOT / "manifests"
    val_p = man_dir / "v6-cleanroom-val.jsonl"
    base_p = man_dir / "v6-cleanroom-m1-2800h.jsonl"

    val_speakers: set[str] = set()
    val_shas: set[str] = set()
    with val_p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            val_speakers.add(_canonical_speaker_key(r.get("source", ""), str(r.get("speaker_id", ""))))
            if r.get("audio_sha256"):
                val_shas.add(r["audio_sha256"])

    extra_mans = (
        sorted((CLEAN_ROOT / "cycle1-tlog-unclean-v2").glob("unclean-*.jsonl"))
        + sorted((CLEAN_ROOT / "cycle1-tlog-clean-rej-v2").glob("clean-rej-*.jsonl"))
        + ([CLEAN_ROOT / "cycle1-learners/learners.jsonl"] if (CLEAN_ROOT / "cycle1-learners/learners.jsonl").is_file() else [])
    )

    out_train = man_dir / "v6-c1-train.jsonl"
    seen_sha: set[str] = set(val_shas)
    train_speakers: set[str] = set()
    by_src_h: Counter[str] = Counter()
    by_tier_h: Counter[str] = Counter()
    by_bkt_h: Counter[str] = Counter()
    by_tier_n: Counter[str] = Counter()
    skipped_val_spk = 0
    skipped_dup = 0
    tot_h = 0.0
    tot_n = 0

    with out_train.open("w", encoding="utf-8") as fout:
        for mp in [base_p] + extra_mans:
            if not mp.is_file():
                continue
            with mp.open("r", encoding="utf-8") as fin:
                for line in fin:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    sha = r.get("audio_sha256")
                    if not sha or sha in seen_sha:
                        skipped_dup += 1
                        continue
                    spk = _canonical_speaker_key(r.get("source", ""), str(r.get("speaker_id", "")))
                    if spk in val_speakers:
                        skipped_val_spk += 1
                        continue
                    seen_sha.add(sha)
                    train_speakers.add(spk)
                    fout.write(line if line.endswith("\n") else line + "\n")
                    dh = float(r.get("duration_s", 0.0)) / 3600.0
                    tier = str(r.get("recovery_tier") or "base_m1")
                    by_src_h[str(r.get("source"))] += dh
                    by_tier_h[tier] += dh
                    by_bkt_h[str(r.get("bucket"))] += dh
                    by_tier_n[tier] += 1
                    tot_h += dh
                    tot_n += 1

    assert len(train_speakers & val_speakers) == 0, "Fail-closed: speaker overlap with val!"
    audit = {
        "schema": "tilawa.v6.cycle1-corpus-audit/1",
        "elapsed_s": round(time.time() - t0, 1),
        "total_utts": tot_n,
        "total_hours": round(tot_h, 2),
        "train_speakers": len(train_speakers),
        "val_speakers": len(val_speakers),
        "speaker_overlap": 0,
        "skipped_val_speaker": skipped_val_spk,
        "skipped_dup_sha": skipped_dup,
        "hours_by_source": {k: round(v, 2) for k, v in sorted(by_src_h.items())},
        "hours_by_bucket": {k: round(v, 2) for k, v in sorted(by_bkt_h.items())},
        "hours_by_tier": {k: round(v, 2) for k, v in sorted(by_tier_h.items())},
        "utts_by_tier": dict(by_tier_n),
    }
    (man_dir / "v6-c1-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    data_vol.commit()
    print(json.dumps(audit, indent=2), flush=True)
    return audit


@app.function(cpu=1, memory=1024, volumes={"/cache": cache_vol.read_only()}, timeout=60)
def list_tlog_parquets(kind: str) -> list[str]:
    tlog_snap = Path(f"/cache/hf/hub/datasets--tarteel-ai--tlog/snapshots/{TLOG_REV}")
    all_pqs = sorted(str(p) for p in tlog_snap.rglob("*.parquet"))
    if kind == "unclean":
        return [p for p in all_pqs if "/unclean-" in p or Path(p).name.startswith("unclean-")]
    return [p for p in all_pqs if "/clean-" in p or Path(p).name.startswith("clean-")]


@app.local_entrypoint()
def main(
    stage: str = "recover-unclean",
    teacher_run_id: str = "v6-c1-teacher-45",
    max_batches: int = 0,
):
    if stage in ("recover-unclean", "recover-clean-rej"):
        build_existing_sha_index.remote()
        subset = "unclean" if stage == "recover-unclean" else "clean-rej"
        pqs = list_tlog_parquets.remote("unclean" if subset == "unclean" else "clean")
        batches = [pqs[i : i + 10] for i in range(0, len(pqs), 10)]
        if max_batches > 0:
            batches = batches[:max_batches]
        print(f"[{stage}] Scanning {len(pqs)} parquets in {len(batches)} parallel GPU batches with {teacher_run_id}...", flush=True)
        labeler = TwoModelHonestLabeler()
        calls = [labeler.recover_tlog_batch.spawn(bi, b, subset) for bi, b in enumerate(batches)]
        tot_canon = 0.0
        tot_spoken = 0.0
        for c in calls:
            r = c.get()
            tot_canon += r["hours_canonical"]
            tot_spoken += r["hours_as_spoken"]
            print(f"[{subset} batch={r['batch_idx']:03d}] canon={r['hours_canonical']:.2f}h spoken={r['hours_as_spoken']:.2f}h", flush=True)
        print(f"\n[{stage}] DONE! Total recovered: canonical={tot_canon:.2f}h + as_spoken={tot_spoken:.2f}h = {tot_canon+tot_spoken:.2f}h!")
    elif stage == "recover-learners":
        labeler = TwoModelHonestLabeler()
        res = labeler.recover_learners.remote()
        print(json.dumps(res, indent=2))
    elif stage == "build-manifests":
        res = build_cycle1_manifests.remote()
        print(json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unknown stage {stage}")
