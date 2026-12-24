"""Clean-room TilawaV6Stream trainer (Pilot 1A 40-tok vs 45-tok, Pilot 1C hidden-KD A/B, and Stage 3 Full/Lite).

Trains 4-head streaming Zipformer2 (`c16_l128_r8`, 160 ms lookahead) from scratch on
clean-room `tilawa-v2-data:/v6-manifests/` with:
  - Online `PhoneAug` (real phone bandpass, MEMS EQ, RIR, noise, Opus/AAC/AMR codec, VTLP, tempo)
  - 25% scrambled-utterance concatenation (anti-LM memorization regularization)
  - 4 clean-room heads ONLY: `stream_phonemes` (FastEmit CTC), `vad_probs`, `prosody_holds`
    (3 independent overlapping sigmoids, channel-masked for MSA), `signal_quality` (physical only!)
  - Optional Pilot 1C intermediate hidden-feature KD (25 Hz int8 PCA-192)
  - Evaluates clean & phone-augmented PER (both exact and base-folded common units for fair
    40-tok vs 45-tok comparison!) + qalqalah discrimination + streaming ONNX export parity!

Usage (Pilot 1A on 4x H100, ~$10-15/arm):
    modal run modal/v6_stream_train.py --run-id pilot1a-v6-45 --variant 45 --tier pilot --epochs 5 --manifest /data/v6-manifests/v6-pilot-600h.jsonl
    modal run modal/v6_stream_train.py --run-id pilot1a-v6-40 --variant 40 --tier pilot --epochs 5 --manifest /data/v6-manifests/v6-pilot-600h.jsonl
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import io
import json
import math
import multiprocessing as std_mp
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        "numpy==1.26.4",
        "scipy==1.14.1",
        "soundfile==0.12.1",
        "rapidfuzz==3.14.1",
        "onnx==1.17.0",
        "onnxruntime==1.20.1",
    )
    .add_local_dir(ROOT / "tools/_icefall_zipformer", "/repo/tools/_icefall_zipformer")
    .add_local_file(ROOT / "tools/v6_inventory.py", "/repo/tools/v6_inventory.py")
    .add_local_file(ROOT / "tools/v6_features.py", "/repo/tools/v6_features.py")
    .add_local_file(ROOT / "tools/v6_datasets.py", "/repo/tools/v6_datasets.py")
    .add_local_file(ROOT / "tools/v6_stream_model.py", "/repo/tools/v6_stream_model.py")
    .add_local_file(ROOT / "tools/v6_ctc_align.py", "/repo/tools/v6_ctc_align.py")
    .add_local_file(ROOT / "tools/v6_firewall.py", "/repo/tools/v6_firewall.py")
    .add_local_file(ROOT / "tools/v2_phone_aug.py", "/repo/tools/v2_phone_aug.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.py", "/repo/tools/bench_v2_blocklist.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
    .add_local_file(ROOT / "tools/lab_reciters.py", "/repo/tools/lab_reciters.py")
)

app = modal.App("tilawa-v6-stream-train", image=image)
data_vol = modal.Volume.from_name("tilawa-v2-data")
teacher_vol = modal.Volume.from_name("tilawa-v2-teacher")
student_vol = modal.Volume.from_name("tilawa-student")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_save(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    import torch

    torch.save(obj, tmp)
    os.replace(tmp, path)


def _worker_train(rank: int, world_size: int, args: dict[str, Any]) -> None:
    import numpy as np
    from rapidfuzz.distance import Levenshtein
    import soundfile as sf
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    sys.path.insert(0, "/repo/tools")
    from v6_ctc_align import ctc_greedy_decode
    from v6_datasets import CleanRoomStreamDataset, collate_stream_batch
    from v6_firewall import APPROVED_SOURCES
    from v6_inventory import INVENTORY_40, INVENTORY_45
    from v6_stream_model import STREAMING_PAD, StreamConfig, TilawaV6Stream, fastemit_ctc_loss, load_pruned_stream_state

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args["master_port"])
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    variant = int(args["variant"])
    inv = INVENTORY_45 if variant == 45 else INVENTORY_40
    ids_key = "v6_45_ids" if variant == 45 else "v6_40_ids"

    base_fold_code = {v.id: v.base_code for v in inv.tokens}

    # Load clean-room manifest (verified fail-closed at startup + SHA-256 bound to every checkpoint!).
    manifest_path = Path(args["manifest"])
    manifest_sha = _file_sha256(manifest_path)
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("source") not in APPROVED_SOURCES:
                raise RuntimeError(f"Fail-closed: manifest {manifest_path} contains unapproved source {r.get('source')!r} — rebuild manifests!")
            if not str(r.get("tar", "")).startswith("/data/v6-cleanroom/"):
                raise RuntimeError(f"Fail-closed: manifest {manifest_path} references non-clean-room tar {r.get('tar')!r}!")
            if r.get("duration_s", 0) <= 20.0 and len(r.get(ids_key, [])) >= 2:
                records.append(r)

    # Optional duration-aware real-phone & consented-learner upsampling measured strictly post length-filter
    phone_target = float(args.get("phone_target_share", 0.0) or 0.0)
    learner_target = float(args.get("learner_target_share", 0.0) or 0.0)
    LEARNER_SRCS = {"help/v1", "help/v2", "field-dev-v2", "sobolev210/quran-recitation-errors"}
    if learner_target > 0.0:
        lrn_recs = [r for r in records if r.get("source") in LEARNER_SRCS]
        rest_recs = [r for r in records if r.get("source") not in LEARNER_SRCS]
        lrn_h = sum(float(r.get("duration_s", 0.0)) for r in lrn_recs) / 3600.0
        rest_h = sum(float(r.get("duration_s", 0.0)) for r in rest_recs) / 3600.0
        if lrn_h > 0.0 and rest_h > 0.0 and (lrn_h / (lrn_h + rest_h)) < learner_target:
            need_h = (learner_target / (1.0 - learner_target)) * rest_h
            # Cap multiplier at 12x so small consented sets don't overfit!
            mult = min(12.0, need_h / lrn_h)
            full_rep = int(math.floor(mult))
            extra_n = int(round((mult - full_rep) * len(lrn_recs)))
            rng_l = random.Random(int(args["seed"]) + 101)
            extra_l = rng_l.sample(lrn_recs, extra_n) if extra_n > 0 else []
            records = rest_recs + lrn_recs * full_rep + extra_l
            if rank == 0:
                new_lrn_h = lrn_h * full_rep + sum(float(r.get("duration_s", 0.0)) for r in extra_l) / 3600.0
                print(
                    f"[v6-stream] Learner upsampling: {lrn_h/(lrn_h+rest_h):.2%} -> {new_lrn_h/(new_lrn_h+rest_h):.2%} "
                    f"(mult={mult:.2f}x, learner_h={new_lrn_h:.1f}h, utts={len(records)})",
                    flush=True,
                )
    if 0.0 < phone_target < 0.85:
        phone_recs = [r for r in records if r.get("bucket") == "phone_crowd"]
        other_recs = [r for r in records if r.get("bucket") != "phone_crowd"]
        ph_h = sum(float(r.get("duration_s", 0.0)) for r in phone_recs) / 3600.0
        oth_h = sum(float(r.get("duration_s", 0.0)) for r in other_recs) / 3600.0
        if ph_h > 0.0 and oth_h > 0.0:
            cur_share = ph_h / (ph_h + oth_h)
            if cur_share < phone_target:
                need_h = (phone_target / (1.0 - phone_target)) * oth_h
                mult = need_h / ph_h
                full_rep = int(math.floor(mult))
                frac = mult - full_rep
                extra_n = int(round(frac * len(phone_recs)))
                rng_u = random.Random(int(args["seed"]) + 77)
                extra = rng_u.sample(phone_recs, extra_n) if extra_n > 0 else []
                records = other_recs + phone_recs * full_rep + extra
                if rank == 0:
                    new_ph_h = (ph_h * full_rep) + sum(float(r.get("duration_s", 0.0)) for r in extra) / 3600.0
                    print(
                        f"[v6-stream] Post-filter duration-aware phone upsampling: {cur_share:.1%} -> "
                        f"{new_ph_h / (new_ph_h + oth_h):.1%} (mult={mult:.2f}x, phone_h={new_ph_h:.1f}h, other_h={oth_h:.1f}h, utts={len(records)})",
                        flush=True,
                    )

    val_records: list[dict[str, Any]] = []
    with open(args["val_manifest"], "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("source") not in APPROVED_SOURCES:
                raise RuntimeError(f"Fail-closed: val_manifest contains unapproved source {r.get('source')!r}!")
            if not str(r.get("tar", "")).startswith("/data/v6-cleanroom/"):
                raise RuntimeError(f"Fail-closed: val_manifest references non-clean-room tar {r.get('tar')!r}!")
            if r.get("duration_s", 0) <= 20.0 and len(r.get(ids_key, [])) >= 2:
                val_records.append(r)
    val_records = val_records[: int(args["max_val_utts"])]

    kd_dir = str(args.get("teacher_hidden_dir") or "").strip()
    kd_dim = int(args.get("hidden_kd_dim", 0))
    if bool(kd_dir) != (kd_dim > 0):
        raise RuntimeError(f"Fail-closed: incomplete KD config (teacher_hidden_dir={kd_dir!r}, hidden_kd_dim={kd_dim})")
    if kd_dir:
        kd_path = Path(kd_dir)
        if not kd_path.is_dir() or not (kd_path / "pca.npz").is_file():
            raise RuntimeError(f"Fail-closed: teacher_hidden_dir {kd_dir!r} missing directory or pca.npz (check /teacher volume mount!)")
        sample_check = records[: min(500, len(records))]
        found_kd = sum(1 for r in sample_check if (kd_path / f"{r['uid'][:2]}" / f"{r['uid']}.npz").is_file())
        cov = found_kd / max(1, len(sample_check))
        if cov < 0.80:
            raise RuntimeError(f"Fail-closed: teacher hidden coverage {cov:.1%} ({found_kd}/{len(sample_check)}) < 80% in {kd_dir!r}")
        if rank == 0:
            print(f"[v6-stream] Verified KD cache {kd_dir}: sample coverage={cov:.1%}", flush=True)

    if rank == 0:
        print(
            f"[v6-stream] run={args['run_id']} variant={variant} ({inv.id}) tier={args['tier']} "
            f"train_utts={len(records)} val_utts={len(val_records)} manifest_sha={manifest_sha[:12]} world={world_size}",
            flush=True,
        )

    kd_spec = {12: kd_dim, 18: kd_dim} if (kd_dir and kd_dim > 0) else {}

    cfg = StreamConfig(
        tier=args["tier"],
        vocab_size=inv.size,
        inventory_id=inv.id,
        chunk_size=16,
        left_context_frames=128,
        right_context_frames=int(args.get("right", 0)),
        hidden_kd_spec=kd_spec,
    )
    model = TilawaV6Stream(cfg).to(device)
    if rank == 0:
        print(f"[v6-stream] params={model.param_count()/1e6:.2f}M", flush=True)

    ddp = DDP(model, device_ids=[rank], find_unused_parameters=True)
    opt = torch.optim.AdamW(ddp.parameters(), lr=float(args["lr"]), weight_decay=1e-2, betas=(0.9, 0.98))

    epoch_shared = std_mp.Value("i", 0)
    train_ds = CleanRoomStreamDataset(
        records,
        ids_key=ids_key,
        is_train=True,
        seed=int(args["seed"]),
        rank=rank,
        teacher_hidden_dir=kd_dir,
        noise_path=str(args.get("noise_path") or "/data/v6-cleanroom/aug/noise.npz"),
        rir_path=str(args.get("rir_path") or "/data/v6-cleanroom/aug/rir.npz"),
        epoch_shared=epoch_shared,
        concat_prob=float(args.get("concat_prob", 0.25)),
        max_concat_utts=int(args.get("max_concat_utts", 2)),
        short_crop_prob=float(args.get("short_crop_prob", 0.0)),
        phone_strong=bool(args.get("phone_strong", False)),
    )
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=int(args["seed"]), drop_last=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args["batch_size"]),
        sampler=sampler,
        num_workers=6,
        pin_memory=True,
        collate_fn=collate_stream_batch,
        drop_last=True,
        persistent_workers=True,
    )

    max_steps_cap = int(args.get("max_steps", 0) or 0)
    total_steps = max(1, min(max_steps_cap, len(train_loader) * int(args["epochs"])) if max_steps_cap > 0 else len(train_loader) * int(args["epochs"]))
    warmup_arg = int(args.get("warmup_steps", 1500) or 1500)
    warmup_steps = min(warmup_arg, total_steps // 6)
    grad_clip = float(args.get("grad_clip", 5.0) or 5.0)

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return max(0.02, step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    run_dir = Path(f"/student/v6-runs/{args['run_id']}")
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_val(phone_mode: bool) -> dict[str, Any]:
        ds = CleanRoomStreamDataset(
            val_records, ids_key=ids_key, is_train=False, seed=202606, rank=0, eval_phone=phone_mode
        )
        dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, collate_fn=collate_stream_batch)
        model.eval()
        model.set_streaming_eval(16, 128)
        exact_ed, exact_n = 0, 0
        base_ed, base_n = 0, 0
        qal_tp, qal_fp, qal_fn = 0, 0, 0
        qal_id_set = {inv.code_to_id[c] for c in ("Q", "T", "B", "J", "D") if c in inv.code_to_id}
        with torch.no_grad():
            for batch in dl:
                fb = batch["fbank"].to(device, non_blocking=True)
                l10 = batch["lens10"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(fb, l10, chunk_size=16, left_context_frames=128)
                lps = out["stream_phonemes"].float().cpu().numpy()
                l40 = out["lengths_40ms"].cpu().numpy()
                for i in range(len(l40)):
                    hyp = ctc_greedy_decode(lps[i, : l40[i]])
                    ref = batch["raw_ids"][i]
                    exact_ed += Levenshtein.distance(ref, hyp)
                    exact_n += len(ref)
                    ref_b = [base_fold_code.get(x, str(x)) for x in ref]
                    hyp_b = [base_fold_code.get(x, str(x)) for x in hyp]
                    base_ed += Levenshtein.distance(ref_b, hyp_b)
                    base_n += len(ref_b)
                    # Position-aligned qalqalah precision & recall via Levenshtein editops!
                    if qal_id_set:
                        for op in Levenshtein.opcodes(ref, hyp):
                            if op.tag == "equal":
                                for r_i in range(op.src_start, op.src_end):
                                    if ref[r_i] in qal_id_set:
                                        qal_tp += 1
                            else:
                                for r_i in range(op.src_start, op.src_end):
                                    if ref[r_i] in qal_id_set:
                                        qal_fn += 1
                                for h_i in range(op.dest_start, op.dest_end):
                                    if hyp[h_i] in qal_id_set:
                                        qal_fp += 1
        # Streaming parity check on 12 real val utterances (verifies exact streaming_step == forward!)
        from v6_stream_model import STREAMING_PAD
        st_ed, st_vs_fwd_ed, st_n = 0, 0, 0
        with torch.no_grad():
            win10 = (16 + cfg.right_context_frames) * 2 + STREAMING_PAD
            for u_i in range(min(12, len(ds))):
                it = ds[u_i]
                fb1 = it["fbank"]
                ref = it["t_ids"].tolist()
                st_n += len(ref)
                of = model(fb1.unsqueeze(0).to(device), torch.tensor([fb1.size(0)], device=device), chunk_size=16, left_context_frames=128)
                fwd_dec = ctc_greedy_decode(of["stream_phonemes"][0, : int(of["lengths_40ms"][0])].float().cpu().numpy())
                sts = model.get_init_states(1, left=128, device=device)
                slps = []
                pos = 0
                while pos < fb1.size(0):
                    rem = fb1.size(0) - pos
                    if rem >= win10:
                        win = fb1[pos : pos + win10].unsqueeze(0).to(device)
                        e40 = 8
                    else:
                        pad = torch.full((win10, 80), -15.0)
                        take = min(rem, win10)
                        pad[:take] = fb1[pos : pos + take]
                        win = pad.unsqueeze(0).to(device)
                        e40 = 8 if rem >= 32 else max(1, round(rem / 4))
                    hh, sts = model.streaming_step(win, sts, chunk=16, left=128, right=cfg.right_context_frames)
                    slps.append(hh["stream_phonemes"][0, :e40].float().cpu().numpy())
                    pos += 32
                st_dec = ctc_greedy_decode(np.concatenate(slps, axis=0))
                st_ed += Levenshtein.distance(ref, st_dec)
                st_vs_fwd_ed += Levenshtein.distance(fwd_dec, st_dec)

        model.train()
        model._chunk_override = None
        qal_tot = qal_tp + qal_fn
        return {
            "exact_per": round(exact_ed / max(1, exact_n), 5),
            "common_base_per": round(base_ed / max(1, base_n), 5),
            "stream_check_per": round(st_ed / max(1, st_n), 5),
            "stream_vs_fwd_diff": round(st_vs_fwd_ed / max(1, st_n), 5),
            "exact_edits": exact_ed,
            "ref_tokens": exact_n,
            "qalqalah_sites": qal_tot,
            "qalqalah_aligned_recall": round(qal_tp / max(1, qal_tot), 4) if qal_tot else None,
            "qalqalah_aligned_precision": round(qal_tp / max(1, qal_tp + qal_fp), 4) if (qal_tp + qal_fp) else None,
        }

    start_epoch = 0
    global_step = 0
    history: list[dict[str, Any]] = []
    ckpt_path = run_dir / "latest.pt"
    if args.get("resume", True) and ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not ckpt.get("manifest_sha256") or ckpt.get("manifest_sha256") != manifest_sha:
            raise RuntimeError(
                f"Fail-closed resume: checkpoint manifest_sha256={str(ckpt.get('manifest_sha256'))[:12]} != current {manifest_sha[:12]}!"
            )
        model.load_state_dict(ckpt["model"], strict=True)
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        if "sched" in ckpt:
            sched.load_state_dict(ckpt["sched"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        history = list(ckpt.get("history", []))
        if rank == 0:
            print(f"[v6-stream] RESUMED run={args['run_id']} from epoch={start_epoch} global_step={global_step}", flush=True)
    elif args.get("init_ckpt"):
        init_p = Path(str(args["init_ckpt"]))
        if not init_p.is_file():
            raise FileNotFoundError(f"Fail-closed init_ckpt missing: {init_p}")
        ckpt = torch.load(init_p, map_location="cpu", weights_only=False)
        if not ckpt.get("manifest_sha256"):
            raise RuntimeError("Fail-closed init_ckpt: checkpoint missing manifest_sha256 provenance!")
        if not args.get("allow_new_manifest", False) and ckpt.get("manifest_sha256") != manifest_sha:
            raise RuntimeError(
                f"Fail-closed init_ckpt: checkpoint manifest_sha256={str(ckpt.get('manifest_sha256'))[:12]} != current {manifest_sha[:12]}!"
            )
        if args.get("allow_ffn_prune", False):
            pinfo = load_pruned_stream_state(model, ckpt["model"])
            if rank == 0:
                print(
                    f"[v6-stream] INITIALIZED via L2-importance FFN pruning from clean-room ckpt {init_p} "
                    f"(manifest_sha={manifest_sha[:12]}, {pinfo})",
                    flush=True,
                )
        else:
            model.load_state_dict(ckpt["model"], strict=True)
            if rank == 0:
                print(f"[v6-stream] INITIALIZED weights from clean-room ckpt {init_p} (manifest_sha={manifest_sha[:12]})", flush=True)
    dist.barrier()
    max_exp_b = int(args.get("max_export_bytes", 0) or 0)
    if max_exp_b > 0 and rank == 0:
        # Fast pre-training quantized ONNX size assertion on actual initialized/pruned weights!
        from onnxruntime.quantization import QuantType, quantize_dynamic
        m_cpu = TilawaV6Stream(cfg).eval().cpu()
        m_cpu.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()}, strict=True)
        m_cpu.set_streaming_eval(16, 128)
        class _DummyStep(nn.Module):
            def __init__(self, m: TilawaV6Stream) -> None:
                super().__init__()
                self.m = m
            def forward(self, fbank: torch.Tensor, *states: torch.Tensor):
                heads, ns = self.m.streaming_step(fbank, list(states), chunk=16, left=128, right=cfg.right_context_frames)
                return (heads["stream_phonemes"], heads["vad_probs"], torch.sigmoid(heads["prosody_holds"]), torch.sigmoid(heads["signal_quality"]), *ns)
        st0 = m_cpu.get_init_states(1, left=128, device="cpu")
        w10 = (16 + cfg.right_context_frames) * 2 + STREAMING_PAD
        dx = torch.randn(1, w10, 80)
        in_names = ["fbank"] + [f"state_in_{i}" for i in range(len(st0))]
        out_names = ["stream_phonemes", "vad_probs", "prosody_holds", "signal_quality"] + [f"state_out_{i}" for i in range(len(st0))]
        tmp32 = Path("/tmp/v6-size-check-fp32.onnx")
        tmp8 = Path("/tmp/v6-size-check-int8.onnx")
        with torch.no_grad():
            torch.onnx.export(_DummyStep(m_cpu).eval(), (dx, *st0), str(tmp32), input_names=in_names, output_names=out_names, opset_version=17, dynamo=False)
        quantize_dynamic(str(tmp32), str(tmp8), op_types_to_quantize=["MatMul"], weight_type=QuantType.QInt8)
        sz = tmp8.stat().st_size
        tmp32.unlink(missing_ok=True)
        tmp8.unlink(missing_ok=True)
        print(f"[v6-stream] Pre-train int8 ONNX size check: {sz:,} bytes ({sz/1e6:.2f} MB) vs ceiling {max_exp_b:,} bytes", flush=True)
        if sz > max_exp_b:
            raise RuntimeError(f"Fail-closed size gate: int8 ONNX {sz:,} bytes > ceiling {max_exp_b:,} bytes!")
    dist.barrier()

    t_start = time.time()
    n_epochs = int(args["epochs"])
    deploy_only_step = 0 if args.get("deploy_only_all", False) else int(total_steps * 0.75)

    for epoch in range(start_epoch, n_epochs):
        if max_steps_cap > 0 and global_step >= max_steps_cap:
            break
        epoch_shared.value = epoch
        train_ds.epoch = epoch
        sampler.set_epoch(epoch)
        ddp.train()
        ep_loss = 0.0
        ep_ctc = 0.0
        ep_kd = 0.0
        ep_kd_cov = 0.0
        ep_n = 0
        for step_i, batch in enumerate(train_loader):
            if max_steps_cap > 0 and global_step >= max_steps_cap:
                break
            fb = batch["fbank"].to(device, non_blocking=True)
            l10 = batch["lens10"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            t_lens = batch["t_lens"].to(device, non_blocking=True)
            vad_t = batch["vad"].to(device, non_blocking=True)
            holds_t = batch["holds"].to(device, non_blocking=True)
            holds_m = batch["holds_mask"].to(device, non_blocking=True)
            sig_q_t = batch["sig_q"].to(device, non_blocking=True)

            # Final 25% of optimizer steps train exclusively at deployment geometry (c16_l128_r0)!
            if global_step >= deploy_only_step:
                cs, lf = 16, 128
            else:
                cs = random.Random(global_step * 31 + epoch).choice(cfg.chunk_sizes_train)
                lf = random.Random(global_step * 37 + epoch).choice(cfg.left_contexts_train) if cs > 0 else -1

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp(fb, l10, chunk_size=cs, left_context_frames=lf, return_hidden=bool(kd_spec))
                l40 = out["lengths_40ms"]
                l20 = out["lengths_20ms"]

                loss_ctc = fastemit_ctc_loss(
                    out["stream_phonemes"].float(), targets, l40, t_lens, fastemit_lambda=0.004
                )

                t20_out = out["vad_probs"].size(1)
                t20_min = min(t20_out, vad_t.size(1))
                loss_vad = F.nll_loss(
                    out["vad_probs"][:, :t20_min].reshape(-1, 3).float(),
                    vad_t[:, :t20_min].reshape(-1),
                    ignore_index=-100,
                )

                valid20 = (torch.arange(t20_min, device=device).unsqueeze(0) < l20.unsqueeze(1)).unsqueeze(-1).float()
                ch_mask = holds_m.unsqueeze(1) * valid20  # [B, T_20, 3]
                pos_w = torch.tensor([4.0, 4.0, 2.5], device=device)
                bce_raw = F.binary_cross_entropy_with_logits(
                    out["prosody_holds"][:, :t20_min].float(), holds_t[:, :t20_min], pos_weight=pos_w, reduction="none"
                )
                loss_holds = (bce_raw * ch_mask).sum() / ch_mask.sum().clamp_min(1.0)

                t40_min = min(out["signal_quality"].size(1), sig_q_t.size(1))
                valid40 = (torch.arange(t40_min, device=device).unsqueeze(0) < l40.unsqueeze(1)).unsqueeze(-1).float()
                sq_pred = torch.sigmoid(out["signal_quality"][:, :t40_min].float())
                loss_sq = (((sq_pred - sig_q_t[:, :t40_min]) ** 2) * valid40).sum() / valid40.sum().clamp_min(1.0)

                loss_kd = torch.tensor(0.0, device=device)
                batch_kd_hits = 0
                if kd_spec and "kd_hidden" in out:
                    kd_items = batch["kd_hidden"]
                    kd_terms = []
                    for bi, kdict in enumerate(kd_items):
                        if not kdict:
                            continue
                        batch_kd_hits += 1
                        for lk, pred_h in out["kd_hidden"].items():
                            if lk not in kdict:
                                continue
                            tgt_h = torch.from_numpy(kdict[lk]).to(device, non_blocking=True)
                            tm = min(int(l40[bi].item()), pred_h.size(1), tgt_h.size(0))
                            if tm < 4:
                                continue
                            p_s = pred_h[bi, :tm].float()
                            t_s = tgt_h[:tm].float()
                            cos = 1.0 - F.cosine_similarity(p_s, t_s, dim=-1).mean()
                            kd_terms.append(cos)
                    if kd_terms:
                        loss_kd = torch.stack(kd_terms).mean()

                loss = loss_ctc + 0.15 * loss_vad + 0.25 * loss_holds + 0.10 * loss_sq + float(args.get("kd_weight", 0.3)) * loss_kd

            is_fin = torch.tensor([1 if torch.isfinite(loss) else 0], device=device, dtype=torch.int32)
            dist.all_reduce(is_fin, op=dist.ReduceOp.MIN)
            kd_grad_norm = 0.0
            if is_fin.item() == 1:
                loss.backward()
                if kd_spec and len(model.hidden_kd_projs) > 0:
                    g2 = sum(float(p.grad.detach().float().norm().item() ** 2) for p in model.hidden_kd_projs.parameters() if p.grad is not None)
                    kd_grad_norm = math.sqrt(g2)
                torch.nn.utils.clip_grad_norm_(ddp.parameters(), grad_clip)
                opt.step()
                sched.step()
                global_step += 1
                ep_loss += float(loss.item())
                ep_ctc += float(loss_ctc.item())
                ep_kd += float(loss_kd.item())
                ep_kd_cov += batch_kd_hits / max(1, fb.size(0))
                ep_n += 1

            if rank == 0 and (step_i + 1) % 250 == 0 and ep_n > 0:
                kd_msg = f" kd={ep_kd/ep_n:.4f} kd_cov={ep_kd_cov/ep_n:.2f} kd_gn={kd_grad_norm:.3f}" if kd_spec else ""
                print(
                    f"[ep {epoch+1}/{n_epochs} step {step_i+1}/{len(train_loader)}] "
                    f"loss={ep_loss/ep_n:.4f} ctc={ep_ctc/ep_n:.4f}{kd_msg} lr={sched.get_last_lr()[0]:.2e} "
                    f"elapsed={(time.time()-t_start)/60:.1f}m",
                    flush=True,
                )
            if rank == 0 and (step_i + 1) % 1000 == 0:
                _atomic_save(
                    {
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "config": model.export_metadata(),
                        "epoch": epoch,
                        "global_step": global_step,
                        "manifest_sha256": manifest_sha,
                        "history": history,
                    },
                    run_dir / "latest.pt",
                )
                student_vol.commit()

        dist.barrier()
        if rank == 0:
            val_clean = evaluate_val(phone_mode=False)
            val_phone = evaluate_val(phone_mode=True)
            row = {
                "epoch": epoch + 1,
                "train_loss": round(ep_loss / max(1, ep_n), 4),
                "train_ctc": round(ep_ctc / max(1, ep_n), 4),
                "train_kd": round(ep_kd / max(1, ep_n), 4) if kd_spec else None,
                "train_kd_cov": round(ep_kd_cov / max(1, ep_n), 3) if kd_spec else None,
                "val_clean": val_clean,
                "val_phone": val_phone,
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
            }
            history.append(row)
            print(
                f"==> [epoch {epoch+1}] clean PER={val_clean['exact_per']*100:.2f}% (base={val_clean['common_base_per']*100:.2f}%, stream_diff={val_clean['stream_vs_fwd_diff']*100:.2f}%) | "
                f"phone PER={val_phone['exact_per']*100:.2f}% (base={val_phone['common_base_per']*100:.2f}%, stream_diff={val_phone['stream_vs_fwd_diff']*100:.2f}%)",
                flush=True,
            )
            ckpt_payload = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "config": model.export_metadata(),
                "epoch": epoch + 1,
                "global_step": global_step,
                "manifest_sha256": manifest_sha,
                "history": history,
                "metrics": row,
            }
            _atomic_save(ckpt_payload, run_dir / f"ckpt-ep{epoch+1}.pt")
            _atomic_save(ckpt_payload, run_dir / "latest.pt")
            (run_dir / "metrics.json").write_text(json.dumps({"run_id": args["run_id"], "manifest_sha256": manifest_sha, "history": history}, indent=2) + "\n")
            student_vol.commit()
        dist.barrier()

    dist.destroy_process_group()


@app.function(
    gpu="H100:4",
    cpu=32,
    memory=131072,
    volumes={"/data": data_vol, "/teacher": teacher_vol, "/student": student_vol},
    timeout=24 * 60 * 60,
)
def train_v6_stream(args: dict[str, Any]) -> dict[str, Any]:
    import torch
    import torch.multiprocessing as mp

    world = torch.cuda.device_count()
    args["master_port"] = 29500 + (abs(hash(args["run_id"])) % 500)
    mp.spawn(_worker_train, args=(world, args), nprocs=world, join=True)
    metrics_p = Path(f"/student/v6-runs/{args['run_id']}/metrics.json")
    return json.loads(metrics_p.read_text("utf-8")) if metrics_p.is_file() else {"run_id": args["run_id"]}


@app.local_entrypoint()
def main(
    run_id: str,
    variant: int = 45,
    tier: str = "pilot",
    epochs: int = 5,
    batch_size: int = 24,
    lr: float = 1.5e-3,
    manifest: str = "/data/v6-cleanroom/manifests/v6-cleanroom-pilot600h.jsonl",
    val_manifest: str = "/data/v6-cleanroom/manifests/v6-cleanroom-val.jsonl",
    noise_path: str = "/data/v6-cleanroom/aug/noise.npz",
    rir_path: str = "/data/v6-cleanroom/aug/rir.npz",
    phone_target_share: float = 0.0,
    learner_target_share: float = 0.0,
    max_steps: int = 0,
    warmup_steps: int = 1500,
    grad_clip: float = 5.0,
    init_ckpt: str = "",
    allow_new_manifest: bool = False,
    allow_ffn_prune: bool = False,
    max_export_bytes: int = 0,
    concat_prob: float = 0.25,
    max_concat_utts: int = 2,
    short_crop_prob: float = 0.0,
    phone_strong: bool = False,
    deploy_only_all: bool = False,
    max_val_utts: int = 1200,
    teacher_hidden_dir: str = "",
    hidden_kd_dim: int = 0,
    kd_weight: float = 0.3,
    seed: int = 202606,
    resume: bool = True,
):
    args = {
        "run_id": run_id,
        "variant": variant,
        "tier": tier,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "manifest": manifest,
        "val_manifest": val_manifest,
        "noise_path": noise_path,
        "rir_path": rir_path,
        "phone_target_share": phone_target_share,
        "learner_target_share": learner_target_share,
        "max_steps": max_steps,
        "warmup_steps": warmup_steps,
        "grad_clip": grad_clip,
        "init_ckpt": init_ckpt,
        "allow_new_manifest": allow_new_manifest,
        "allow_ffn_prune": allow_ffn_prune,
        "max_export_bytes": max_export_bytes,
        "concat_prob": concat_prob,
        "max_concat_utts": max_concat_utts,
        "short_crop_prob": short_crop_prob,
        "phone_strong": phone_strong,
        "deploy_only_all": deploy_only_all,
        "max_val_utts": max_val_utts,
        "teacher_hidden_dir": teacher_hidden_dir,
        "hidden_kd_dim": hidden_kd_dim,
        "kd_weight": kd_weight,
        "seed": seed,
        "resume": resume,
    }
    res = train_v6_stream.remote(args)
    print(json.dumps(res, indent=2))
