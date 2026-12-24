"""Clean-room TilawaV6Teacher trainer + compact 25 Hz int8 PCA-192 hidden-feature extractor (Stage 1C & Stage 3).

Provenance (`V6-010` in `.scratch/v6/provenance.md`):
- Base weights: fresh `facebook/w2v-bert-2.0` (583M, MIT license per HF model card; verify before redistribution) — NEVER initialized from v2/v3/v4/v5!
- Training data: independently verified complete clean-room recordings from `v6-pilot-600h.jsonl` (Stage 1C)
  or `v6-corpus-manifest.jsonl` (Stage 3), ZERO synthetic splices/WSOLA!
- Clean-room output heads ONLY:
    1. `teacher_phonemes`: [B, T_20, V] (`tilawa-hafs-v6-{45,40}`)
    2. `teacher_holds`:    [B, T_20, 3] (3 overlapping sigmoids: `[geminated, nasal_hold, vowel_elongated]`)
- Compact hidden extraction: downsamples L12 & L18 hidden states 2x -> 25 Hz (40 ms), fits PCA-192 on a
  random 50k-frame sample, and stores int8 + float32 scale per utterance (~45 GB full corpus, ~10 GB pilot).

Usage (Stage 1C limited teacher on 4x H100, ~$40-60):
    modal run modal/v6_teacher_train.py --stage train --run-id pilot1c-teacher-v6-45 --variant 45 --epochs 3 --manifest /data/v6-manifests/v6-pilot-600h.jsonl
    modal run modal/v6_teacher_train.py --stage extract --run-id pilot1c-teacher-v6-45 --variant 45 --manifest /data/v6-manifests/v6-pilot-600h.jsonl
"""

from __future__ import annotations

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
        "transformers==4.49.0",
        "numpy==1.26.4",
        "scipy==1.14.1",
        "soundfile==0.12.1",
        "rapidfuzz==3.14.1",
    )
    .env({"HF_HOME": "/cache/hf"})
    .add_local_file(ROOT / "tools/v6_inventory.py", "/repo/tools/v6_inventory.py")
    .add_local_file(ROOT / "tools/v6_features.py", "/repo/tools/v6_features.py")
    .add_local_file(ROOT / "tools/v6_datasets.py", "/repo/tools/v6_datasets.py")
    .add_local_file(ROOT / "tools/v6_ctc_align.py", "/repo/tools/v6_ctc_align.py")
    .add_local_file(ROOT / "tools/v6_firewall.py", "/repo/tools/v6_firewall.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.py", "/repo/tools/bench_v2_blocklist.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
    .add_local_file(ROOT / "tools/lab_reciters.py", "/repo/tools/lab_reciters.py")
    .add_local_file(ROOT / "tools/v2_phone_aug.py", "/repo/tools/v2_phone_aug.py")
)

app = modal.App("tilawa-v6-teacher", image=image)
data_vol = modal.Volume.from_name("tilawa-v2-data")
teacher_vol = modal.Volume.from_name("tilawa-v2-teacher")
student_vol = modal.Volume.from_name("tilawa-student")
cache_vol = modal.Volume.from_name("tilawa-hf-cache", create_if_missing=True)


def _build_teacher_module(vocab_size: int, freeze_layers: int = 4):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import Wav2Vec2BertModel

    class TilawaV6Teacher(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = Wav2Vec2BertModel.from_pretrained("facebook/w2v-bert-2.0")
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            hdim = self.backbone.config.hidden_size  # 1024
            for i in range(min(freeze_layers, len(self.backbone.encoder.layers))):
                for p in self.backbone.encoder.layers[i].parameters():
                    p.requires_grad = False
            self.drop = nn.Dropout(0.1)
            self.head_phonemes = nn.Linear(hdim, vocab_size)
            self.head_holds = nn.Linear(hdim, 3)

        def forward(self, input_features: torch.Tensor, attention_mask: torch.Tensor, *, output_hidden: bool = False):
            out = self.backbone(
                input_features=input_features,
                attention_mask=attention_mask,
                output_hidden_states=output_hidden,
            )
            h = self.drop(out.last_hidden_state)
            res = {
                "teacher_phonemes": F.log_softmax(self.head_phonemes(h), dim=-1),
                "teacher_holds": self.head_holds(h),
                # SeamlessM4TFeatureExtractor already emits 50 Hz (20 ms) frames; backbone preserves time length.
                "lengths_20ms": torch.clamp(attention_mask.sum(dim=-1), max=h.size(1)),
            }
            if output_hidden:
                res["h12"] = out.hidden_states[12]
                res["h18"] = out.hidden_states[18]
            return res

    return TilawaV6Teacher()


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


def _worker_train_teacher(rank: int, world_size: int, args: dict[str, Any]) -> None:
    from rapidfuzz.distance import Levenshtein
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    sys.path.insert(0, "/repo/tools")
    from v6_ctc_align import ctc_greedy_decode
    from v6_datasets import CleanRoomTeacherDataset, collate_teacher_batch
    from v6_firewall import APPROVED_SOURCES
    from v6_inventory import INVENTORY_40, INVENTORY_45

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args["master_port"])
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.backends.cuda.matmul.allow_tf32 = True

    variant = int(args["variant"])
    inv = INVENTORY_45 if variant == 45 else INVENTORY_40
    ids_key = "v6_45_ids" if variant == 45 else "v6_40_ids"

    manifest_path = Path(args["manifest"])
    manifest_sha = _file_sha256(manifest_path)

    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("source") not in APPROVED_SOURCES:
                raise RuntimeError(f"Fail-closed: manifest {manifest_path} contains unapproved source {r.get('source')!r} — rebuild manifests!")
            if not str(r.get("tar", "")).startswith("/data/v6-cleanroom/"):
                raise RuntimeError(f"Fail-closed: manifest {manifest_path} references non-clean-room tar {r.get('tar')!r}!")
            if r.get("duration_s", 0) <= 16.0 and len(r.get(ids_key, [])) >= 2:
                records.append(r)

    phone_target = float(args.get("phone_target_share", 0.0) or 0.0)
    if 0.0 < phone_target < 0.85:
        phone_recs = [r for r in records if r.get("bucket") == "phone_crowd"]
        other_recs = [r for r in records if r.get("bucket") != "phone_crowd"]
        ph_h = sum(float(r.get("duration_s", 0.0)) for r in phone_recs) / 3600.0
        oth_h = sum(float(r.get("duration_s", 0.0)) for r in other_recs) / 3600.0
        if ph_h > 0.0 and oth_h > 0.0 and (ph_h / (ph_h + oth_h)) < phone_target:
            need_h = (phone_target / (1.0 - phone_target)) * oth_h
            mult = need_h / ph_h
            full_rep = int(math.floor(mult))
            extra_n = int(round((mult - full_rep) * len(phone_recs)))
            rng_u = random.Random(202606 + 77)
            extra = rng_u.sample(phone_recs, extra_n) if extra_n > 0 else []
            records = other_recs + phone_recs * full_rep + extra
            if rank == 0:
                new_ph_h = ph_h * full_rep + sum(float(r.get("duration_s", 0.0)) for r in extra) / 3600.0
                print(
                    f"[v6-teacher] Phone upsampling: {ph_h/(ph_h+oth_h):.1%} -> {new_ph_h/(new_ph_h+oth_h):.1%} "
                    f"(mult={mult:.2f}x, utts={len(records)})",
                    flush=True,
                )

    val_records = []
    with open(args["val_manifest"], "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("source") not in APPROVED_SOURCES:
                raise RuntimeError(f"Fail-closed: val_manifest contains unapproved source {r.get('source')!r}!")
            if not str(r.get("tar", "")).startswith("/data/v6-cleanroom/"):
                raise RuntimeError(f"Fail-closed: val_manifest references non-clean-room tar {r.get('tar')!r}!")
            if r.get("duration_s", 0) <= 16.0 and len(r.get(ids_key, [])) >= 2:
                val_records.append(r)
    val_records = val_records[:600]

    # Download HF weights on rank 0 first so ranks 1..3 read cleanly from shared cache
    if rank == 0:
        from transformers import SeamlessM4TFeatureExtractor
        _ = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
        _ = _build_teacher_module(inv.size)
        cache_vol.commit()
    dist.barrier()
    model = _build_teacher_module(inv.size).to(device)
    ddp = DDP(model, device_ids=[rank], find_unused_parameters=True)
    base_lr = float(args["lr"])
    head_params = list(model.head_phonemes.parameters()) + list(model.head_holds.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": base_lr},
            {"params": head_params, "lr": base_lr * 10.0},
        ],
        weight_decay=1e-2,
    )

    epoch_shared = std_mp.Value("i", 0)
    train_ds = CleanRoomTeacherDataset(
        records,
        ids_key=ids_key,
        is_train=True,
        rank=rank,
        epoch_shared=epoch_shared,
        short_crop_prob=float(args.get("short_crop_prob", 0.0)),
        concat_prob=float(args.get("concat_prob", 0.0)),
        phone_strong=bool(args.get("phone_strong", False)),
        speed_perturb_prob=float(args.get("speed_perturb_prob", 0.0)),
    )
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=202606, drop_last=True)
    loader = DataLoader(
        train_ds,
        batch_size=int(args["batch_size"]),
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_teacher_batch,
        drop_last=True,
        persistent_workers=True,
    )
    total_steps = max(1, len(loader) * int(args["epochs"]))
    warmup = min(500, total_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: max(0.05, s / max(1, warmup)) if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )

    run_dir = Path(f"/teacher/v6-teachers/{args['run_id']}")
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    start_epoch = 0
    global_step = 0
    history: list[dict[str, Any]] = []
    ckpt_path = run_dir / "latest.pt"
    if args.get("resume", True) and ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        if "sched" in ckpt:
            sched.load_state_dict(ckpt["sched"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        history = list(ckpt.get("history", []))
        if rank == 0:
            print(f"[v6-teacher] RESUMED run={args['run_id']} from epoch={start_epoch} global_step={global_step}", flush=True)
    elif rank == 0:
        print(f"[v6-teacher] run={args['run_id']} variant={variant} utts={len(records)} manifest_sha={manifest_sha[:12]}", flush=True)

    t0 = time.time()
    for ep in range(start_epoch, int(args["epochs"])):
        epoch_shared.value = ep
        train_ds.epoch = ep
        sampler.set_epoch(ep)
        ddp.train()
        ep_loss, ep_n = 0.0, 0
        for step_i, batch in enumerate(loader):
            x = batch["feat"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            t_lens = batch["t_lens"].to(device, non_blocking=True)
            holds_t = batch["holds"].to(device, non_blocking=True)
            holds_m = batch["holds_mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp(x, mask)
                lp = out["teacher_phonemes"].float()
                actual_l = out["lengths_20ms"]
                assert lp.size(1) == x.size(1) or abs(lp.size(1) - x.size(1)) <= 2, f"Unexpected teacher frame mismatch: {lp.size(1)} vs {x.size(1)}"
                loss_ctc = F.ctc_loss(lp.transpose(0, 1), targets, actual_l, t_lens, blank=0, zero_infinity=True)
                tm = min(lp.size(1), holds_t.size(1))
                v20 = (torch.arange(tm, device=device).unsqueeze(0) < actual_l.unsqueeze(1)).unsqueeze(-1).float()
                cm = holds_m.unsqueeze(1) * v20
                bce = F.binary_cross_entropy_with_logits(
                    out["teacher_holds"][:, :tm].float(), holds_t[:, :tm], pos_weight=torch.tensor([4.0, 4.0, 2.5], device=device), reduction="none"
                )
                loss_h = (bce * cm).sum() / cm.sum().clamp_min(1.0)
                loss = loss_ctc + 0.25 * loss_h
            is_fin = torch.tensor([1 if torch.isfinite(loss) else 0], device=device, dtype=torch.int32)
            dist.all_reduce(is_fin, op=dist.ReduceOp.MIN)
            if is_fin.item() == 1:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ddp.parameters(), 2.0)
                opt.step()
                sched.step()
                global_step += 1
                ep_loss += float(loss.item())
                ep_n += 1
            if rank == 0 and (step_i + 1) % 300 == 0:
                print(f"[teacher ep {ep+1} step {step_i+1}/{len(loader)}] loss={ep_loss/max(1, ep_n):.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={(time.time()-t0)/60:.1f}m", flush=True)
            if rank == 0 and (step_i + 1) % 1000 == 0:
                _atomic_save(
                    {
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "variant": variant,
                        "epoch": ep,
                        "global_step": global_step,
                        "manifest_sha256": manifest_sha,
                        "history": history,
                    },
                    run_dir / "latest.pt",
                )
                teacher_vol.commit()

        dist.barrier()
        if rank == 0:
            model.eval()
            def eval_t(phone: bool) -> float:
                vds = CleanRoomTeacherDataset(val_records, ids_key=ids_key, is_train=False, rank=0, eval_phone=phone)
                vdl = DataLoader(vds, batch_size=8, shuffle=False, num_workers=2, collate_fn=collate_teacher_batch)
                ed, tot = 0, 0
                with torch.no_grad():
                    for b in vdl:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            o = model(b["feat"].to(device), b["mask"].to(device))
                        lps = o["teacher_phonemes"].float().cpu().numpy()
                        ls = o["lengths_20ms"].cpu().numpy()
                        for i in range(len(ls)):
                            hyp = ctc_greedy_decode(lps[i, : min(int(ls[i]), lps.shape[1])])
                            ref = b["raw_ids"][i]
                            ed += Levenshtein.distance(ref, hyp)
                            tot += len(ref)
                return round(ed / max(1, tot), 5)

            c_per = eval_t(False)
            p_per = eval_t(True)
            row = {"epoch": ep + 1, "loss": round(ep_loss / max(1, ep_n), 4), "val_clean_per": c_per, "val_phone_per": p_per, "elapsed_min": round((time.time() - t0) / 60.0, 2)}
            history.append(row)
            print(f"==> [teacher ep {ep+1}] clean PER={c_per*100:.2f}% | phone PER={p_per*100:.2f}%", flush=True)
            ckpt_payload = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "variant": variant,
                "epoch": ep + 1,
                "global_step": global_step,
                "manifest_sha256": manifest_sha,
                "history": history,
                "metrics": row,
            }
            _atomic_save(ckpt_payload, run_dir / "latest.pt")
            _atomic_save(ckpt_payload, run_dir / f"ckpt-ep{ep+1}.pt")
            (run_dir / "metrics.json").write_text(json.dumps({"run_id": args["run_id"], "manifest_sha256": manifest_sha, "history": history}, indent=2) + "\n")
            teacher_vol.commit()
        dist.barrier()
    dist.destroy_process_group()


@app.function(
    gpu="H100:4",
    cpu=24,
    memory=131072,
    volumes={"/data": data_vol, "/teacher": teacher_vol, "/student": student_vol, "/cache": cache_vol},
    timeout=18 * 60 * 60,
)
def run_teacher_train(args: dict[str, Any]) -> dict[str, Any]:
    import torch
    import torch.multiprocessing as mp

    world = torch.cuda.device_count()
    args["master_port"] = 29700 + (abs(hash(args["run_id"])) % 300)
    mp.spawn(_worker_train_teacher, args=(world, args), nprocs=world, join=True)
    mp_path = Path(f"/teacher/v6-teachers/{args['run_id']}/metrics.json")
    return json.loads(mp_path.read_text("utf-8")) if mp_path.is_file() else {}


@app.function(
    gpu="H100:1",
    cpu=8,
    memory=49152,
    volumes={"/data": data_vol, "/teacher": teacher_vol, "/cache": cache_vol},
    timeout=4 * 60 * 60,
)
def extract_compact_hidden(run_id: str, variant: int, manifest: str, pca_dim: int = 192, max_utts: int = 0) -> dict[str, Any]:
    """Extract compact 25 Hz int8 PCA-192 intermediate hidden features (L12 & L18) for Pilot 1C / Stage 3."""
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import SeamlessM4TFeatureExtractor

    sys.path.insert(0, "/repo/tools")
    from v6_inventory import INVENTORY_40, INVENTORY_45

    inv = INVENTORY_45 if variant == 45 else INVENTORY_40
    run_dir = Path(f"/teacher/v6-teachers/{run_id}")
    ckpt_file = run_dir / "latest.pt"
    ckpt_sha = _file_sha256(ckpt_file)[:12]
    manifest_sha = _file_sha256(Path(manifest))[:12]
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    device = torch.device("cuda")
    model = _build_teacher_module(inv.size).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    fe = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")

    records = []
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("duration_s", 0) <= 20.0:
                records.append(r)
    if max_utts > 0:
        records = records[:max_utts]

    out_dir = Path(f"/teacher/v6-hidden/{run_id}-{ckpt_sha}-pca{pca_dim}")
    out_dir.mkdir(parents=True, exist_ok=True)
    pca_file = out_dir / "pca.npz"

    if pca_file.is_file():
        z_pca = np.load(pca_file)
        pca = {"12": (z_pca["mu12"], z_pca["proj12"]), "18": (z_pca["mu18"], z_pca["proj18"])}
        print(f"[extract] Loaded immutable cached PCA basis from {pca_file}", flush=True)
    else:
        fhs: dict[str, Any] = {}
        def read_wav(rec):
            tp = rec["tar"]
            if tp not in fhs:
                if len(fhs) > 24:
                    fhs.pop(next(iter(fhs))).close()
                fhs[tp] = open(tp, "rb")
            fhs[tp].seek(int(rec["flac_offset"]))
            w, _ = sf.read(io.BytesIO(fhs[tp].read(int(rec["flac_size"]))), dtype="float32")
            return w.mean(axis=1) if w.ndim > 1 else w

        # Fit PCA-192 once on 1,500 random utterances (~50k frames at 25 Hz) and persist immutably.
        rng = random.Random(202606)
        sample_idx = rng.sample(range(len(records)), min(1500, len(records)))
        buf_12, buf_18 = [], []
        with torch.no_grad():
            for i in sample_idx:
                wav = read_wav(records[i])
                feat = fe(wav, sampling_rate=16000, return_tensors="pt")["input_features"].to(device)
                mask = torch.ones(1, feat.size(1), dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(feat, mask, output_hidden=True)
                h12 = out["h12"][0].float()[::2].cpu().numpy()
                h18 = out["h18"][0].float()[::2].cpu().numpy()
                buf_12.append(h12[::4])
                buf_18.append(h18[::4])
        for fh in fhs.values():
            fh.close()

        pca = {}
        for k, arrs in (("12", buf_12), ("18", buf_18)):
            X = np.concatenate(arrs, axis=0)
            mu = X.mean(axis=0, keepdims=True)
            Xc = X - mu
            _, _, vt = np.linalg.svd(Xc, full_matrices=False)
            proj = vt[:pca_dim].T.astype(np.float32)  # [1024, 192]
            pca[k] = (mu.astype(np.float32), proj)

        np.savez(pca_file, mu12=pca["12"][0], proj12=pca["12"][1], mu18=pca["18"][0], proj18=pca["18"][1])
        (out_dir / "meta.json").write_text(json.dumps({"run_id": run_id, "ckpt_sha": ckpt_sha, "manifest_sha": manifest_sha, "pca_dim": pca_dim}, indent=2) + "\n")
        teacher_vol.commit()

    t0 = time.time()
    written = 0
    mu12_t = torch.from_numpy(pca["12"][0]).to(device)
    p12_t = torch.from_numpy(pca["12"][1]).to(device)
    mu18_t = torch.from_numpy(pca["18"][0]).to(device)
    p18_t = torch.from_numpy(pca["18"][1]).to(device)

    from torch.utils.data import DataLoader
    from v6_datasets import CleanRoomTeacherDataset, collate_teacher_batch

    pending = []
    for rec in records:
        uid = rec["uid"]
        dst = out_dir / uid[:2] / f"{uid}.npz"
        if dst.is_file():
            written += 1
        else:
            pending.append(rec)
    for d in {r["uid"][:2] for r in pending}:
        (out_dir / d).mkdir(exist_ok=True)

    ext_ds = CleanRoomTeacherDataset(pending, ids_key="v6_45_ids", is_train=False, for_extract=True)
    ext_dl = DataLoader(ext_ds, batch_size=32, shuffle=False, num_workers=6, pin_memory=True, collate_fn=collate_teacher_batch)

    with torch.no_grad():
        for b_idx, batch in enumerate(ext_dl):
            x = batch["feat"].to(device, non_blocking=True)
            m = batch["mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, m, output_hidden=True)
            h12_all = ((out["h12"].float()[:, ::2] - mu12_t) @ p12_t).cpu().numpy()
            h18_all = ((out["h18"].float()[:, ::2] - mu18_t) @ p18_t).cpu().numpy()
            for j, uid in enumerate(batch["uids"]):
                t25 = max(1, (batch["lens"][j] + 1) // 2)
                h12 = h12_all[j, :t25]
                h18 = h18_all[j, :t25]
                s12 = max(float(np.max(np.abs(h12)) / 127.0) if h12.size else 1.0, 1e-6)
                s18 = max(float(np.max(np.abs(h18)) / 127.0) if h18.size else 1.0, 1e-6)
                np.savez(
                    out_dir / uid[:2] / f"{uid}.npz",
                    **{
                        "12": np.clip(np.round(h12 / s12), -127, 127).astype(np.int8),
                        "12_scale": np.float32(s12),
                        "18": np.clip(np.round(h18 / s18), -127, 127).astype(np.int8),
                        "18_scale": np.float32(s18),
                    },
                )
                written += 1
            if (b_idx + 1) % 200 == 0:
                print(f"[extract] {written}/{len(records)} ({(time.time()-t0)/60:.1f}m)", flush=True)
                teacher_vol.commit()

    teacher_vol.commit()
    return {"out_dir": str(out_dir), "written": written, "elapsed_min": round((time.time() - t0) / 60.0, 2)}


@app.local_entrypoint()
def main(
    stage: str = "train",
    run_id: str = "pilot1c-teacher-v6-45",
    variant: int = 45,
    epochs: int = 3,
    batch_size: int = 12,
    lr: float = 2e-5,
    manifest: str = "/data/v6-cleanroom/manifests/v6-cleanroom-pilot600h.jsonl",
    val_manifest: str = "/data/v6-cleanroom/manifests/v6-cleanroom-val.jsonl",
    max_utts: int = 0,
    resume: bool = True,
    short_crop_prob: float = 0.0,
    concat_prob: float = 0.0,
    phone_strong: bool = False,
    speed_perturb_prob: float = 0.0,
    phone_target_share: float = 0.0,
):
    if stage == "train":
        res = run_teacher_train.remote({
            "run_id": run_id,
            "variant": variant,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "manifest": manifest,
            "val_manifest": val_manifest,
            "resume": resume,
            "short_crop_prob": short_crop_prob,
            "concat_prob": concat_prob,
            "phone_strong": phone_strong,
            "speed_perturb_prob": speed_perturb_prob,
            "phone_target_share": phone_target_share,
        })
    elif stage == "extract":
        res = extract_compact_hidden.remote(run_id, variant, manifest, 192, max_utts)
    else:
        raise ValueError(f"Unknown stage {stage}")
    print(json.dumps(res, indent=2))
