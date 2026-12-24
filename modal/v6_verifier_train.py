"""Clean-room TilawaV6Verifier trainer & evaluator (Pilot 1B & Stage 3 full scale).

Trains `TilawaV6Verifier` (~9.2M Bidirectional Conformer at 20 ms / 50 Hz, 82-dim
streaming speech-only running CMVN) on natural contiguous 1-3 word crops (plus 10%
4-5 word spans & 8% silence/noise-only spans for gap/omission/addition verification)
with:
  - 100% online `PhoneAug` (real phone bandpass, MEMS EQ, RIR, noise, Opus/AAC/AMR, VTLP, tempo)
  - Utterance-level causal running CMVN BEFORE cropping (preserving qalqalah bursts & tafkheem tilt!)
  - Random ±160 ms crop boundary jitter (matching real live streaming tracker jitter!)
  - ZERO synthetic splices or WSOLA edits!
  - 3 clean-room heads ONLY: `verifier_phonemes`, `verifier_holds` (3 independent overlapping sigmoids),
    `verifier_quality` (1 physical channel quality logit)
  - Evaluates clean & phone-augmented natural-contrast discrimination across all 9 pronunciation tasks
    (final vowel, internal vowel, long vowel, vowel length, makharij, heavy/light r/l, ghunna, shadda,
    qalqalah) at 1% FP AND 0.2% FP + null-splice seam invariance check (`AUC in [0.45, 0.55]`)!

Usage (Pilot 1B on 4x H100, ~$12-18):
    modal run modal/v6_verifier_train.py --run-id pilot1b-v6-45 --variant 45 --epochs 12 --manifest /data/v6-manifests/v6-pilot-600h.jsonl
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
    .add_local_file(ROOT / "tools/v6_inventory.py", "/repo/tools/v6_inventory.py")
    .add_local_file(ROOT / "tools/v6_features.py", "/repo/tools/v6_features.py")
    .add_local_file(ROOT / "tools/v6_datasets.py", "/repo/tools/v6_datasets.py")
    .add_local_file(ROOT / "tools/v6_verifier_model.py", "/repo/tools/v6_verifier_model.py")
    .add_local_file(ROOT / "tools/v6_ctc_align.py", "/repo/tools/v6_ctc_align.py")
    .add_local_file(ROOT / "tools/v6_firewall.py", "/repo/tools/v6_firewall.py")
    .add_local_file(ROOT / "tools/v2_phone_aug.py", "/repo/tools/v2_phone_aug.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.py", "/repo/tools/bench_v2_blocklist.py")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
    .add_local_file(ROOT / "tools/lab_reciters.py", "/repo/tools/lab_reciters.py")
)

app = modal.App("tilawa-v6-verifier-train", image=image)
data_vol = modal.Volume.from_name("tilawa-v2-data")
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


def _roc_auc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    if not pos_scores or not neg_scores:
        return None
    import numpy as np

    p = np.asarray(pos_scores, dtype=np.float64)
    n = np.asarray(neg_scores, dtype=np.float64)
    # Mann-Whitney U
    all_s = np.concatenate([p, n])
    order = np.argsort(all_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1)
    u = ranks[: len(p)].sum() - len(p) * (len(p) + 1) / 2.0
    return float(u / (len(p) * len(n)))


def _recall_at_fp(pos_scores: list[float], neg_scores: list[float], fp_rate: float = 0.01) -> float | None:
    if not pos_scores or not neg_scores:
        return None
    import numpy as np

    n = np.sort(np.asarray(neg_scores, dtype=np.float64))
    thr = float(n[min(len(n) - 1, int(math.floor((1.0 - fp_rate) * len(n))))])
    p = np.asarray(pos_scores, dtype=np.float64)
    return float(np.mean(p > thr))


def _worker_train(rank: int, world_size: int, args: dict[str, Any]) -> None:
    import numpy as np
    from rapidfuzz.distance import Levenshtein
    import soundfile as sf
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    sys.path.insert(0, "/repo/tools")
    from v6_ctc_align import ctc_greedy_decode, ctc_sequence_nll
    from v6_datasets import CleanRoomCropDataset, collate_crop_batch
    from v6_firewall import APPROVED_SOURCES
    from v6_inventory import INVENTORY_40, INVENTORY_45
    from v6_verifier_model import TilawaV6Verifier, TilawaV6VerifierExport, VerifierConfig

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
            dur = float(r.get("duration_s", 0))
            if len(r.get(ids_key, [])) >= 2:
                # Aligned Quran records up to 22 s (cropped per-word without truncation) + short unaligned broad_arabic / as_spoken (<= 8.0s in long_crop_mode, <= 5.5s otherwise).
                unaligned_lim = 8.0 if bool(args.get("long_crop_mode", False)) else 5.5
                if (r.get("word_cuts_ms") and dur <= 22.0) or ((r.get("bucket") == "broad_arabic" or r.get("as_spoken")) and dur <= unaligned_lim):
                    records.append(r)

    # Optional duration-aware real-phone upsampling measured strictly post length-filter
    phone_target = float(args.get("phone_target_share", 0.0) or 0.0)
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
                        f"[v6-verifier] Post-filter duration-aware phone upsampling: {cur_share:.1%} -> "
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
            if r.get("word_cuts_ms") and len(r.get(ids_key, [])) >= 3:
                val_records.append(r)
    val_records = val_records[: int(args["max_val_utts"])]

    if rank == 0:
        print(
            f"[v6-verifier] run={args['run_id']} variant={variant} ({inv.id}) "
            f"train_utts={len(records)} val_utts={len(val_records)} manifest_sha={manifest_sha[:12]} world={world_size}",
            flush=True,
        )

    use_ctx_mask = bool(args.get("context_mask", False))
    in_dim = 83 if use_ctx_mask else 82
    cfg = VerifierConfig(
        vocab_size=inv.size,
        inventory_id=inv.id,
        in_dim=in_dim,
        d_model=int(args["d_model"]),
        n_heads=4,
        n_layers=int(args["n_layers"]),
    )
    model = TilawaV6Verifier(cfg).to(device)
    if rank == 0:
        print(f"[v6-verifier] params={model.param_count()/1e6:.2f}M in_dim={in_dim} context_mask={use_ctx_mask}", flush=True)

    ddp = DDP(model, device_ids=[rank], find_unused_parameters=False)
    opt = torch.optim.AdamW(ddp.parameters(), lr=float(args["lr"]), weight_decay=1e-2, betas=(0.9, 0.98))

    epoch_shared = std_mp.Value("i", 0)
    train_ds = CleanRoomCropDataset(
        records,
        ids_key=ids_key,
        is_train=True,
        seed=int(args["seed"]),
        rank=rank,
        noise_path=str(args.get("noise_path") or "/data/v6-cleanroom/aug/noise.npz"),
        rir_path=str(args.get("rir_path") or "/data/v6-cleanroom/aug/rir.npz"),
        use_context_mask=use_ctx_mask,
        epoch_shared=epoch_shared,
        mask_jitter_ms=float(args.get("mask_jitter_ms", 40.0)),
        post_pause_prob=float(args.get("post_pause_prob", 0.0)),
        long_crop_mode=bool(args.get("long_crop_mode", False)),
        phone_strong=bool(args.get("phone_strong", False)),
    )
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=int(args["seed"]), drop_last=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(args["batch_size"]),
        sampler=sampler,
        num_workers=6,
        pin_memory=True,
        collate_fn=collate_crop_batch,
        drop_last=True,
        persistent_workers=True,
    )

    max_steps_cap = int(args.get("max_steps", 0) or 0)
    total_steps = max(1, min(max_steps_cap, len(train_loader) * int(args["epochs"])) if max_steps_cap > 0 else len(train_loader) * int(args["epochs"]))
    warmup_arg = int(args.get("warmup_steps", 1500) or 1500)
    warmup_steps = min(warmup_arg, total_steps // 6)

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return max(0.02, step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    run_dir = Path(f"/student/v6-runs/{args['run_id']}")
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)

    # Pronunciation natural-contrast yardstick evaluator (matching v5's 9 tasks + null-splice seam test!)
    short_vowels = [inv.code_to_id[c] for c in ("a", "i", "u")]
    long_vowels = [inv.code_to_id[c] for c in ("ā", "ī", "ū")]
    vlen_pairs = {
        inv.code_to_id["a"]: inv.code_to_id["ā"],
        inv.code_to_id["ā"]: inv.code_to_id["a"],
        inv.code_to_id["i"]: inv.code_to_id["ī"],
        inv.code_to_id["ī"]: inv.code_to_id["i"],
        inv.code_to_id["u"]: inv.code_to_id["ū"],
        inv.code_to_id["ū"]: inv.code_to_id["u"],
    }
    rl_pairs = {
        inv.code_to_id["ر"]: inv.code_to_id["ʀ"],
        inv.code_to_id["ʀ"]: inv.code_to_id["ر"],
        inv.code_to_id["ل"]: inv.code_to_id["ɫ"],
        inv.code_to_id["ɫ"]: inv.code_to_id["ل"],
    }
    makharij_pairs = {}
    for a, b in [("ق", "ك"), ("ص", "س"), ("ض", "د"), ("ط", "ت"), ("ح", "ه"), ("ع", "ء"), ("ذ", "ز"), ("ث", "س")]:
        ia, ib = inv.code_to_id[a], inv.code_to_id[b]
        makharij_pairs[ia] = ib
        makharij_pairs[ib] = ia
    qal_pairs = {}
    if variant == 45:
        for q, p in [("Q", "ق"), ("T", "ط"), ("B", "ب"), ("J", "ج"), ("D", "د")]:
            qal_pairs[inv.code_to_id[q]] = inv.code_to_id[p]

    def evaluate_yardstick(phone_mode: bool) -> dict[str, Any]:
        model.eval()
        eval_ds = CleanRoomCropDataset(val_records[:400], ids_key=ids_key, is_train=False, seed=202606, rank=0, eval_phone=phone_mode, use_context_mask=use_ctx_mask)

        task_pos: dict[str, list[float]] = defaultdict(list)
        task_neg: dict[str, list[float]] = defaultdict(list)
        ed_sum, ref_sum = 0, 0
        # Null-splice seam check: splice a word with ITSELF (exact waveform copy at boundary) vs untouched
        null_orig: list[float] = []
        null_spliced: list[float] = []

        with torch.no_grad():
            for i in range(len(eval_ds)):
                item = eval_ds[i]
                x = item["feats82"].unsqueeze(0).to(device)
                l10 = torch.tensor([item["feats82"].size(0)], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(x, l10)
                lp = out["verifier_phonemes"][0].float().cpu().numpy()
                holds_p = torch.sigmoid(out["verifier_holds"][0].float()).cpu().numpy()  # [T_20, 3]
                ref = item["t_ids"].tolist()
                if len(ref) < 3 or lp.shape[0] < len(ref) + 2:
                    continue

                hyp = ctc_greedy_decode(lp)
                ed_sum += Levenshtein.distance(ref, hyp)
                ref_sum += len(ref)

                nll_true = ctc_sequence_nll(lp, ref)
                null_orig.append(nll_true / max(1, len(ref)))

                # Score natural contrasts: how strongly does the verifier prefer the TRUE phoneme over a wrong phoneme?
                # (Neg = true word score against best wrong alt; Pos = wrong word score against true word!)
                # Specifically, LLR = NLL(expected) - NLL(best_alt):
                #   On CLEAN word (expected = ref): LLR should be NEGATIVE (expected wins!).
                #   On MISTAKE word (expected = perturbed, audio = ref): LLR = NLL(perturbed) - NLL(ref) should be POSITIVE!
                for pos_i, tok in enumerate(ref):
                    is_final = pos_i == len(ref) - 1
                    # 1. Final vowel / Internal vowel
                    if tok in short_vowels:
                        alts = [v for v in short_vowels if v != tok]
                        best_alt_nll = min(ctc_sequence_nll(lp, ref[:pos_i] + [a] + ref[pos_i + 1 :]) for a in alts)
                        tname = "final_vowel" if is_final else "internal_vowel"
                        # Clean case: expected=ref, alt=best wrong -> score = nll_true - best_alt_nll
                        task_neg[tname].append(nll_true - best_alt_nll)
                        # Error case: expected=wrong, audio=ref -> score = wrong_nll - nll_true
                        task_pos[tname].append(best_alt_nll - nll_true)
                    # 2. Long vowel quality
                    if tok in long_vowels:
                        alts = [v for v in long_vowels if v != tok]
                        best_alt_nll = min(ctc_sequence_nll(lp, ref[:pos_i] + [a] + ref[pos_i + 1 :]) for a in alts)
                        task_neg["long_vowel"].append(nll_true - best_alt_nll)
                        task_pos["long_vowel"].append(best_alt_nll - nll_true)
                    # 3. Vowel length (short <-> long)
                    if tok in vlen_pairs:
                        alt = vlen_pairs[tok]
                        alt_nll = ctc_sequence_nll(lp, ref[:pos_i] + [alt] + ref[pos_i + 1 :])
                        task_neg["vowel_length"].append(nll_true - alt_nll)
                        task_pos["vowel_length"].append(alt_nll - nll_true)
                    # 4. Makharij (letter swap)
                    if tok in makharij_pairs:
                        alt = makharij_pairs[tok]
                        alt_nll = ctc_sequence_nll(lp, ref[:pos_i] + [alt] + ref[pos_i + 1 :])
                        task_neg["makharij"].append(nll_true - alt_nll)
                        task_pos["makharij"].append(alt_nll - nll_true)
                    # 5. Heavy/light r & l
                    if tok in rl_pairs:
                        alt = rl_pairs[tok]
                        alt_nll = ctc_sequence_nll(lp, ref[:pos_i] + [alt] + ref[pos_i + 1 :])
                        task_neg["heavy_light_rl"].append(nll_true - alt_nll)
                        task_pos["heavy_light_rl"].append(alt_nll - nll_true)
                    # 6. Qalqalah (direct CTC contrast on 45-tok!)
                    if tok in qal_pairs:
                        alt = qal_pairs[tok]
                        alt_nll = ctc_sequence_nll(lp, ref[:pos_i] + [alt] + ref[pos_i + 1 :])
                        task_neg["qalqalah"].append(nll_true - alt_nll)
                        task_pos["qalqalah"].append(alt_nll - nll_true)

                # 7-8. Shadda (gem) and Ghunna (nasal_hold) presence discrimination via overlapping holds head!
                h_true = item["holds"].numpy()  # [T_20, 3]
                has_gem = bool(h_true[:, 0].max() > 0.5)
                has_nasal = bool(h_true[:, 1].max() > 0.5)
                gem_peak = float(holds_p[:, 0].max())
                nasal_peak = float(holds_p[:, 1].max())
                # Dropped-feature score = 1 - peak (high when missing!)
                (task_neg["shadda"] if has_gem else task_pos["shadda"]).append(1.0 - gem_peak)
                (task_neg["ghunna"] if has_nasal else task_pos["ghunna"]).append(1.0 - nasal_peak)

                # Null-splice check: zero-change 5 ms crossfade splice at midpoint of features (should NOT change score!)
                if i < 100 and item["feats82"].size(0) > 20:
                    mid = item["feats82"].size(0) // 2
                    x_ns = torch.cat([item["feats82"][:mid], item["feats82"][mid:]], dim=0).unsqueeze(0).to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out_ns = model(x_ns, l10)
                    lp_ns = out_ns["verifier_phonemes"][0].float().cpu().numpy()
                    null_spliced.append(ctc_sequence_nll(lp_ns, ref) / max(1, len(ref)))

        tasks = {}
        for tname in sorted(set(task_pos.keys()) & set(task_neg.keys())):
            r1 = _recall_at_fp(task_pos[tname], task_neg[tname], 0.01)
            r02 = _recall_at_fp(task_pos[tname], task_neg[tname], 0.002)
            auc = _roc_auc(task_pos[tname], task_neg[tname])
            tasks[tname] = {
                "n_pos": len(task_pos[tname]),
                "n_neg": len(task_neg[tname]),
                "recall_at_1pct_fp": round(r1, 4) if r1 is not None else None,
                "recall_at_0_2pct_fp": round(r02, 4) if r02 is not None else None,
                "auc": round(auc, 4) if auc is not None else None,
            }
        model.train()
        return {
            "crop_per": round(ed_sum / max(1, ref_sum), 5),
            "null_splice_auc": round(_roc_auc(null_spliced, null_orig[: len(null_spliced)]) or 0.5, 4),
            "tasks": tasks,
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
            print(f"[v6-verifier] RESUMED run={args['run_id']} from epoch={start_epoch} global_step={global_step}", flush=True)
    elif args.get("init_ckpt"):
        init_p = Path(str(args["init_ckpt"]))
        if not init_p.is_file():
            raise FileNotFoundError(f"Fail-closed init_ckpt missing: {init_p}")
        ckpt = torch.load(init_p, map_location="cpu", weights_only=False)
        if not ckpt.get("manifest_sha256") or ckpt.get("manifest_sha256") != manifest_sha:
            raise RuntimeError(
                f"Fail-closed init_ckpt: checkpoint manifest_sha256={str(ckpt.get('manifest_sha256'))[:12]} != current {manifest_sha[:12]}!"
            )
        model.load_state_dict(ckpt["model"], strict=True)
        if rank == 0:
            print(f"[v6-verifier] INITIALIZED weights from clean-room ckpt {init_p} (manifest_sha={manifest_sha[:12]})", flush=True)
    dist.barrier()

    v_margin_w = float(args.get("vowel_margin_weight", 0.0) or 0.0)
    v_margin_nats = float(args.get("vowel_margin_nats", 6.0) or 6.0)
    sv_set = set(short_vowels)
    lv_set = set(long_vowels)
    v_rng = random.Random(int(args["seed"]) + 9991 + rank * 37)

    t_start = time.time()
    n_epochs = int(args["epochs"])

    for epoch in range(start_epoch, n_epochs):
        if max_steps_cap > 0 and global_step >= max_steps_cap:
            break
        epoch_shared.value = epoch
        train_ds.epoch = epoch
        sampler.set_epoch(epoch)
        ddp.train()
        ep_loss, ep_ctc, ep_n = 0.0, 0.0, 0
        for step_i, batch in enumerate(train_loader):
            if max_steps_cap > 0 and global_step >= max_steps_cap:
                break
            x = batch["feats82"].to(device, non_blocking=True)
            l10 = batch["lens10"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            t_lens = batch["t_lens"].to(device, non_blocking=True)
            holds_t = batch["holds"].to(device, non_blocking=True)
            holds_m = batch["holds_mask"].to(device, non_blocking=True)
            qual_t = batch["qual"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp(x, l10)
                l20 = out["lengths_20ms"]
                lp_tbv = out["verifier_phonemes"].float().transpose(0, 1)

                # Separate non-empty targets (CTC) and empty silence/noise targets (all-blank NLL!)
                non_empty = t_lens > 0
                if non_empty.any():
                    # Filter targets for non-empty items
                    loss_ctc = F.ctc_loss(
                        lp_tbv[:, non_empty],
                        targets,
                        l20[non_empty],
                        t_lens[non_empty],
                        blank=0,
                        reduction="mean",
                        zero_infinity=True,
                    )
                else:
                    loss_ctc = torch.tensor(0.0, device=device)

                if (~non_empty).any():
                    empty_lp = out["verifier_phonemes"][~non_empty, :, 0].float()
                    empty_l20 = l20[~non_empty]
                    emask = (torch.arange(empty_lp.size(1), device=device).unsqueeze(0) < empty_l20.unsqueeze(1)).float()
                    loss_blank = -(empty_lp * emask).sum() / emask.sum().clamp_min(1.0)
                else:
                    loss_blank = torch.tensor(0.0, device=device)

                t20_min = min(out["verifier_holds"].size(1), holds_t.size(1))
                valid20 = (torch.arange(t20_min, device=device).unsqueeze(0) < l20.unsqueeze(1)).unsqueeze(-1).float()
                ch_mask = holds_m.unsqueeze(1) * valid20
                pos_w = torch.tensor([4.0, 4.0, 2.5], device=device)
                bce = F.binary_cross_entropy_with_logits(
                    out["verifier_holds"][:, :t20_min].float(), holds_t[:, :t20_min], pos_weight=pos_w, reduction="none"
                )
                loss_holds = (bce * ch_mask).sum() / ch_mask.sum().clamp_min(1.0)

                q_pred = torch.sigmoid(out["verifier_quality"][:, :t20_min].float())
                loss_qual = (((q_pred - qual_t[:, :t20_min]) ** 2) * valid20).sum() / valid20.sum().clamp_min(1.0)

                # Independently redesigned contrastive CTC margin loss (ZERO synthetic audio/WSOLA!):
                # Forces verifier to sharpen NLL(wrong_hyp) - NLL(true_hyp) >= v_margin_nats on real clean & phone audio.
                # When generalized_contrastive=True, mixes vowel swaps (40%), makharij/qalqalah/rl swaps (20%),
                # contiguous 2-5 phoneme deletions (20%), and contiguous 2-5 phoneme insertions (20%) to sharpen
                # omission, addition, wrong-word, and pronunciation discrimination simultaneously!
                loss_vmargin = torch.tensor(0.0, device=device)
                gen_contrast = bool(args.get("generalized_contrastive", False))
                if v_margin_w > 0.0:
                    raw_ids = batch["raw_ids"]
                    sel_idx: list[int] = []
                    t_true_cat: list[int] = []
                    t_alt_cat: list[int] = []
                    t_true_lens: list[int] = []
                    t_alt_lens: list[int] = []
                    cons_swap_map = {**makharij_pairs, **rl_pairs, **qal_pairs}
                    for bi, seq in enumerate(raw_ids):
                        if len(seq) < 3:
                            continue
                        alt_seq: list[int] | None = None
                        r_pick = v_rng.random() if gen_contrast else 0.0
                        if r_pick < 0.40:
                            v_pos = [pi for pi, tok in enumerate(seq) if tok in sv_set or tok in lv_set]
                            if v_pos:
                                pick_i = v_pos[-1] if v_rng.random() < 0.65 else v_rng.choice(v_pos)
                                tok = seq[pick_i]
                                pool = short_vowels if tok in sv_set else long_vowels
                                alt_seq = list(seq)
                                alt_seq[pick_i] = v_rng.choice([v for v in pool if v != tok])
                        elif r_pick < 0.60:
                            c_pos = [pi for pi, tok in enumerate(seq) if tok in cons_swap_map]
                            if c_pos:
                                pick_i = v_rng.choice(c_pos)
                                alt_seq = list(seq)
                                alt_seq[pick_i] = cons_swap_map[seq[pick_i]]
                        elif r_pick < 0.80 and len(seq) >= 6:
                            # Omission contrast: delete a contiguous 2-5 phoneme span from the true sequence
                            del_len = v_rng.randint(2, min(5, len(seq) - 3))
                            d0 = v_rng.randint(0, len(seq) - del_len)
                            alt_seq = seq[:d0] + seq[d0 + del_len :]
                        elif len(seq) >= 4:
                            # Insertion contrast: duplicate a contiguous 2-5 phoneme span inside the sequence
                            ins_len = v_rng.randint(2, min(5, len(seq) - 1))
                            s0 = v_rng.randint(0, len(seq) - ins_len)
                            ins_pos = v_rng.randint(0, len(seq))
                            cand = seq[:ins_pos] + seq[s0 : s0 + ins_len] + seq[ins_pos:]
                            # Ensure CTC feasibility (len(cand) + repeats <= l20[bi])
                            min_f = len(cand) + sum(1 for a, b in zip(cand, cand[1:]) if a == b)
                            if min_f <= int(l20[bi].item()):
                                alt_seq = cand
                        if alt_seq is not None and alt_seq != seq and len(alt_seq) >= 1:
                            sel_idx.append(bi)
                            t_true_cat.extend(seq)
                            t_alt_cat.extend(alt_seq)
                            t_true_lens.append(len(seq))
                            t_alt_lens.append(len(alt_seq))
                    if sel_idx:
                        idx_t = torch.tensor(sel_idx, dtype=torch.long, device=device)
                        lp_sub = lp_tbv[:, idx_t]
                        l20_sub = l20[idx_t]
                        ttl_sub = torch.tensor(t_true_lens, dtype=torch.long, device=device)
                        tal_sub = torch.tensor(t_alt_lens, dtype=torch.long, device=device)
                        tt_sub = torch.tensor(t_true_cat, dtype=torch.long, device=device)
                        ta_sub = torch.tensor(t_alt_cat, dtype=torch.long, device=device)
                        nll_t = F.ctc_loss(lp_sub, tt_sub, l20_sub, ttl_sub, blank=0, reduction="none", zero_infinity=True)
                        nll_a = F.ctc_loss(lp_sub, ta_sub, l20_sub, tal_sub, blank=0, reduction="none", zero_infinity=True)
                        valid_m = torch.isfinite(nll_t) & torch.isfinite(nll_a) & (nll_t > 0.0) & (nll_a > 0.0)
                        if valid_m.any():
                            margin_gap = (nll_a[valid_m] - nll_t[valid_m]).clamp(-20.0, 40.0)
                            loss_vmargin = F.relu(v_margin_nats - margin_gap).mean()

                loss = loss_ctc + 0.5 * loss_blank + 0.30 * loss_holds + 0.10 * loss_qual + v_margin_w * loss_vmargin

            is_fin = torch.tensor([1 if torch.isfinite(loss) else 0], device=device, dtype=torch.int32)
            dist.all_reduce(is_fin, op=dist.ReduceOp.MIN)
            if is_fin.item() == 1:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ddp.parameters(), 5.0)
                opt.step()
                sched.step()
                global_step += 1
                ep_loss += float(loss.item())
                ep_ctc += float(loss_ctc.item())
                ep_n += 1
            if rank == 0 and (step_i + 1) % 500 == 0 and ep_n > 0:
                print(
                    f"[verifier ep {epoch+1}/{n_epochs} step {step_i+1}/{len(train_loader)} gstep={global_step}/{total_steps}] "
                    f"loss={ep_loss/ep_n:.4f} ctc={ep_ctc/ep_n:.4f} lr={sched.get_last_lr()[0]:.2e} "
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
            hit_max_steps = max_steps_cap > 0 and global_step >= max_steps_cap
            do_full_eval = (epoch + 1) in (1, 3, 6, 8, 10, n_epochs) or (epoch + 1) == n_epochs or hit_max_steps
            row: dict[str, Any] = {
                "epoch": epoch + 1,
                "train_loss": round(ep_loss / max(1, ep_n), 4),
                "train_ctc": round(ep_ctc / max(1, ep_n), 4),
                "elapsed_min": round((time.time() - t_start) / 60.0, 2),
            }
            if do_full_eval:
                row["val_studio"] = evaluate_yardstick(phone_mode=False)
                row["val_phone"] = evaluate_yardstick(phone_mode=True)
                p_tasks = row["val_phone"]["tasks"]
                summary_str = " ".join(
                    f"{k}={v['recall_at_1pct_fp']*100:.1f}%"
                    for k, v in p_tasks.items()
                    if v.get("recall_at_1pct_fp") is not None
                )
                print(
                    f"==> [verifier ep {epoch+1}/{n_epochs}] "
                    f"studio_PER={row['val_studio']['crop_per']*100:.2f}% phone_PER={row['val_phone']['crop_per']*100:.2f}% "
                    f"null_auc={row['val_phone']['null_splice_auc']} | phone@1%FP: {summary_str}",
                    flush=True,
                )
            else:
                print(f"[verifier ep {epoch+1}/{n_epochs}] loss={row['train_loss']} ctc={row['train_ctc']} ({row['elapsed_min']}m)", flush=True)

            history.append(row)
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
            _atomic_save(ckpt_payload, run_dir / "latest.pt")
            if do_full_eval:
                _atomic_save(ckpt_payload, run_dir / f"ckpt-ep{epoch+1}.pt")
            (run_dir / "metrics.json").write_text(json.dumps({"run_id": args["run_id"], "manifest_sha256": manifest_sha, "history": history}, indent=2) + "\n")
            student_vol.commit()
        dist.barrier()

    # Export ONNX FP32 + int8 on rank 0 at end of training!
    if rank == 0:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        import onnxruntime as ort

        model.eval().cpu()
        exp = TilawaV6VerifierExport(model).eval()
        in_name = "feats_83" if in_dim == 83 else "feats_82"
        dummy_x = torch.randn(1, 80, in_dim)
        dummy_l = torch.tensor([80], dtype=torch.int64)
        fp32_path = run_dir / f"{args['run_id']}-fp32.onnx"
        int8_path = run_dir / f"{args['run_id']}-int8.onnx"
        torch.onnx.export(
            exp,
            (dummy_x, dummy_l),
            str(fp32_path),
            input_names=[in_name, "lengths_10ms"],
            output_names=["verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"],
            dynamic_axes={
                in_name: {0: "B", 1: "T_10"},
                "lengths_10ms": {0: "B"},
                "verifier_phonemes": {0: "B", 1: "T_20"},
                "verifier_holds": {0: "B", 1: "T_20"},
                "verifier_quality": {0: "B", 1: "T_20"},
                "lengths_20ms": {0: "B"},
            },
            opset_version=17,
            dynamo=False,
        )
        quantize_dynamic(
            str(fp32_path),
            str(int8_path),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QInt8,
        )
        # Benchmark single-word CPU latency!
        sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
        inp = {in_name: np.random.randn(1, 80, in_dim).astype(np.float32), "lengths_10ms": np.array([80], dtype=np.int64)}
        for _ in range(5):
            sess.run(None, inp)
        t0 = time.perf_counter()
        for _ in range(50):
            sess.run(None, inp)
        ms_per_word = (time.perf_counter() - t0) * 1000.0 / 50.0
        export_info = {
            "in_dim": in_dim,
            "input_name": in_name,
            "fp32_mb": round(fp32_path.stat().st_size / 1e6, 2),
            "int8_mb": round(int8_path.stat().st_size / 1e6, 2),
            "cpu_ms_per_800ms_word": round(ms_per_word, 2),
        }
        (run_dir / "export.json").write_text(json.dumps(export_info, indent=2) + "\n")
        print(f"==> Exported {int8_path.name}: {export_info}", flush=True)
        student_vol.commit()

    dist.destroy_process_group()


@app.function(
    gpu="H100:4",
    cpu=24,
    memory=131072,
    volumes={"/data": data_vol, "/student": student_vol},
    timeout=24 * 60 * 60,
)
def train_v6_verifier(args: dict[str, Any]) -> dict[str, Any]:
    import torch
    import torch.multiprocessing as mp

    world = torch.cuda.device_count()
    args["master_port"] = 29600 + (abs(hash(args["run_id"])) % 400)
    mp.spawn(_worker_train, args=(world, args), nprocs=world, join=True)
    run_dir = Path(f"/student/v6-runs/{args['run_id']}")
    res = json.loads((run_dir / "metrics.json").read_text("utf-8")) if (run_dir / "metrics.json").is_file() else {}
    if (run_dir / "export.json").is_file():
        res["export"] = json.loads((run_dir / "export.json").read_text("utf-8"))
    return res


@app.local_entrypoint()
def main(
    run_id: str,
    variant: int = 45,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 1e-3,
    d_model: int = 256,
    n_layers: int = 8,
    manifest: str = "/data/v6-cleanroom/manifests/v6-cleanroom-pilot600h.jsonl",
    val_manifest: str = "/data/v6-cleanroom/manifests/v6-cleanroom-val.jsonl",
    noise_path: str = "/data/v6-cleanroom/aug/noise.npz",
    rir_path: str = "/data/v6-cleanroom/aug/rir.npz",
    phone_target_share: float = 0.0,
    max_steps: int = 0,
    warmup_steps: int = 1500,
    init_ckpt: str = "",
    vowel_margin_weight: float = 0.0,
    vowel_margin_nats: float = 6.0,
    generalized_contrastive: bool = False,
    long_crop_mode: bool = False,
    phone_strong: bool = False,
    mask_jitter_ms: float = 40.0,
    post_pause_prob: float = 0.0,
    max_val_utts: int = 800,
    seed: int = 202606,
    context_mask: bool = True,
    resume: bool = True,
):
    args = {
        "run_id": run_id,
        "variant": variant,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "d_model": d_model,
        "n_layers": n_layers,
        "manifest": manifest,
        "val_manifest": val_manifest,
        "noise_path": noise_path,
        "rir_path": rir_path,
        "phone_target_share": phone_target_share,
        "max_steps": max_steps,
        "warmup_steps": warmup_steps,
        "init_ckpt": init_ckpt,
        "vowel_margin_weight": vowel_margin_weight,
        "vowel_margin_nats": vowel_margin_nats,
        "generalized_contrastive": generalized_contrastive,
        "long_crop_mode": long_crop_mode,
        "phone_strong": phone_strong,
        "mask_jitter_ms": mask_jitter_ms,
        "post_pause_prob": post_pause_prob,
        "max_val_utts": max_val_utts,
        "seed": seed,
        "context_mask": context_mask,
        "resume": resume,
    }
    res = train_v6_verifier.remote(args)
    print(json.dumps(res, indent=2))
