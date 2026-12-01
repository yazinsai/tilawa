"""Phase 1B: DDP trainer for Teacher 2, the Apache-2.0 `facebook/wav2vec2-xls-r-1b` (or `-300m`) Super-Teacher.

Same corpus, holdout firewall, bucket sampler, phone/E3+++ augmentation, criterion and dev splits as Teacher 1
(`modal/v2_teacher_train.py`); only the backbone and front end differ (zero-mean unit-variance raw 16 kHz waveform
via `Wav2Vec2FeatureExtractor`). Checkpoints go to `tilawa-v2-teacher:/runs/<name>/`.

Usage:
    python3 modal/v3_teacher2_train.py --dry-run
    uv run --python 3.12 --with torch --with transformers --with numpy --with scipy --with pyarrow --with soundfile \\
        python modal/v3_teacher2_train.py --local-smoke
    modal run modal/v3_teacher2_train.py --name teacher2-smoke --smoke
    modal deploy modal/v3_teacher2_train.py
    python3 -c "import modal; modal.Function.from_name('tilawa-v3-teacher2-train', 'train_ddp').spawn(dict(name='teacher2-xlsr1b-r1'))"
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_THIS_FILE = Path(__file__).resolve()
for _candidate in (str(_THIS_FILE.parent), str(_THIS_FILE.parent.parent / "tools"), "/root", "/root/tools"):
    if _candidate not in sys.path and os.path.isdir(_candidate):
        sys.path.insert(0, _candidate)

try:
    import modal
    if not hasattr(modal, "App"):  # The repo's own `modal/` dir can shadow the package.
        modal = None  # type: ignore[assignment]
except ImportError:
    modal = None  # type: ignore[assignment]

import v2_teacher_train as v2  # noqa: E402
from v2_training_data import prepare_training_data  # noqa: E402

SR = 16_000
EVAL_CHUNK_SAMPLES = 28 * SR  # `evaluate_split` chunks by input length; Teacher 2's input is samples

DEFAULTS: dict[str, Any] = {
    **v2.DEFAULTS,
    "name": "teacher2-xlsr1b",
    "pretrained_name": "facebook/wav2vec2-xls-r-1b",
    "phone_aug_preset": "v3",
    "e3pp_modes": "v3",
    "codec_backend": "auto",
    "enable_speech_state": True,
    "freeze_feature_encoder": True,
    "layerdrop": 0.0,
    "backbone_lr": 2e-5,
    "head_lr": 3e-4,
    "epochs": 8,
    "max_batch_s_per_gpu": 120.0,
    "grad_accum": 2,
    "e1b_dev_pairs": 64,
    "spec_aug_feat_prob": 0.0,
}

SMOKE_OVERRIDES: dict[str, Any] = {
    "smoke": True, "epochs": 2, "max_steps": 4, "grad_accum": 1, "aux_warmup_steps": 2, "aux_ramp_steps": 1,
    "freeze_backbone_steps": 1, "warmup_steps": 2, "ckpt_every": 2, "eval_every": 2, "log_every": 1,
    "avg_last_k": 2, "max_batch_s_per_gpu": 16.0,
}

if modal is not None:
    _ROOT = _THIS_FILE.parent.parent
    image = (v2.image.add_local_file(str(_ROOT / "tools/v3_teacher_ensemble.py"), "/root/tools/v3_teacher_ensemble.py")
             .add_local_file(str(_THIS_FILE), "/root/v3_teacher2_train.py"))
    app = modal.App("tilawa-v3-teacher2-train", image=image)
    _volumes = {"/data": v2.data_vol, "/teacher": v2.teacher_vol, "/cache": v2.cache_vol,
                "/private": v2.private_vol, "/student": v2.student_vol}


class Wav2Vec2TeacherCollator:
    """Picklable collator: normalized padded waveform plus the 20 ms `conf_20ms` grid Teacher 2 emits."""

    def __init__(self, conv_kernel, conv_stride):
        from v3_teacher_ensemble import WaveFeatureExtractor

        self.fe = WaveFeatureExtractor(normalize=True)
        self.conv_kernel, self.conv_stride = tuple(conv_kernel), tuple(conv_stride)

    def __call__(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        import torch
        from v2_teacher_model import conf_to_frames
        from v3_teacher_ensemble import wav2vec2_frame_lengths

        enc = self.fe([x["wave"] for x in items])
        n20 = [wav2vec2_frame_lengths(n, self.conv_kernel, self.conv_stride) for n in enc["attention_mask"].sum(1).tolist()]
        conf_20ms = torch.zeros((len(items), max(n20)), dtype=torch.float32)
        for i, (x, n) in enumerate(zip(items, n20)):
            conf_20ms[i, :n] = torch.from_numpy(conf_to_frames(x["conf"], n))
        targets_list = [x["ref_ids"] for x in items]
        return {
            "uids": [x["uid"] for x in items],
            "input_features": enc["input_features"],
            "attention_mask": enc["attention_mask"],
            "ctc_targets_concat": torch.tensor([t for seq in targets_list for t in seq], dtype=torch.long),
            "ctc_target_lens": torch.tensor([len(seq) for seq in targets_list], dtype=torch.long),
            "targets_list": targets_list,
            "aux_list": [x["aux"] for x in items],
            "conf_20ms": conf_20ms,
        }


def build_model(cfg: dict[str, Any]):
    from v3_teacher_ensemble import Wav2Vec2SuperTeacher, Wav2Vec2TeacherConfig, tiny_wav2vec2_config

    spec = bool(cfg["spec_aug"])
    tcfg = Wav2Vec2TeacherConfig(
        pretrained_name=cfg["pretrained_name"],
        head_dropout=float(cfg["head_dropout"]),
        distill_layers=tuple(int(x) for x in cfg["distill_layers"]),
        enable_articulatory_heads=bool(cfg["enable_articulatory_heads"]),
        enable_speech_state=bool(cfg["enable_speech_state"]),
        freeze_feature_encoder=bool(cfg["freeze_feature_encoder"]),
        layerdrop=float(cfg["layerdrop"]),
        spec_aug_time_prob=float(cfg["spec_aug_time_prob"]) if spec else 0.0,
        spec_aug_time_len=int(cfg["spec_aug_time_len"]),
        spec_aug_feat_prob=float(cfg["spec_aug_feat_prob"]) if spec else 0.0,
        spec_aug_feat_len=int(cfg["spec_aug_feat_len"]),
    )
    if cfg.get("tiny_backbone"):
        return Wav2Vec2SuperTeacher.from_backbone_config(tiny_wav2vec2_config(), tcfg)
    return Wav2Vec2SuperTeacher.from_pretrained(tcfg.pretrained_name, tcfg, cache_dir=os.environ.get("HF_HOME"))


def run_ddp_worker(cfg: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from v2_teacher_model import LossWeights, SuperTeacherCriterion, verify_ref_v3_json
    from v3_teacher_ensemble import WaveFeatureExtractor, check_backbone_license

    check_backbone_license(cfg["pretrained_name"])
    world_size, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_distributed, is_main = world_size > 1, rank == 0
    if is_distributed:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")
    for seed_fn in (torch.manual_seed, np.random.seed, random.seed):
        seed_fn(int(cfg["seed"]) + rank)

    run_dir = Path(cfg["out_root"]) / cfg["name"]
    log_f = None
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        log_f = open(run_dir / "log.jsonl", "a", encoding="utf-8")

    def emit(event: str, **kw: Any) -> None:
        if is_main:
            line = json.dumps({"event": event, "t": round(time.time(), 3), **kw}, ensure_ascii=False)
            print(line, flush=True)
            log_f.write(line + "\n")
            log_f.flush()

    if Path(cfg.get("ref_v3_path", "")).exists():
        verify_ref_v3_json(cfg["ref_v3_path"])

    use_synthetic = bool(cfg.get("smoke")) and not Path(cfg["manifest_path"]).exists()
    if use_synthetic:
        train_entries, dev_splits = v2.make_synthetic_smoke_entries(n_train=16, n_dev=4)
        data_stats: dict[str, Any] = {"synthetic_smoke": True, "train_clips": len(train_entries)}
    else:
        train_entries, dev_splits, data_stats = v2.load_corpus_manifest(
            cfg["manifest_path"], cfg["shards_root"], cfg["blocklist_path"],
            min_clip_s=float(cfg["min_clip_s"]), max_clip_s=float(cfg["max_clip_s"]),
            max_hours=float(cfg["max_hours"]), exclude_pseudo_labels=bool(cfg["exclude_pseudo_labels"]),
            seed=int(cfg["seed"]))
        train_entries, dev_splits = prepare_training_data(
            train_entries, dev_splits, cfg, e3pp=float(cfg["bucket_weights"].get("e3pp", 0)) > 0)
    if not train_entries:
        raise RuntimeError(f"No training entries at manifest={cfg['manifest_path']}; run with --smoke")
    data_stats["dev_counts"] = {k: len(v) for k, v in dev_splits.items()}
    emit("data", world_size=world_size, device=str(device), **data_stats)

    eval_fe = WaveFeatureExtractor(normalize=True)
    eval_cfg = {**cfg, "eval_chunk_frames": EVAL_CHUNK_SAMPLES}
    raw_model = build_model(cfg)
    if cfg.get("gradient_checkpointing") and device.type == "cuda":
        raw_model.enable_gradient_checkpointing()
    raw_model = raw_model.to(device)
    param_info = raw_model.parameter_summary()
    emit("model", **param_info, backbone=cfg["pretrained_name"], distill_layers=list(raw_model.config.distill_layers))
    model = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None,
                find_unused_parameters=True) if is_distributed else raw_model

    sampler = v2.BucketBalancedBatchSampler(train_entries, bucket_weights=cfg["bucket_weights"],
                                            e3pp_mode_weights=cfg.get("e3pp_mode_weights"),
                                            max_batch_s=float(cfg["max_batch_s_per_gpu"]), rank=rank,
                                            world_size=world_size, seed=int(cfg["seed"]), shuffle=True)
    grad_accum = max(1, int(cfg["grad_accum"]))
    max_steps = int(cfg["max_steps"])
    planned = max_steps if max_steps > 0 else max(1, len(sampler) // grad_accum) * int(cfg["epochs"])
    opt, sched = v2.build_optimizer_and_scheduler(raw_model, cfg, planned, device)
    criterion = SuperTeacherCriterion(LossWeights(
        **{k: float(cfg[f"w_{k}"]) for k in ("ctc", "timing", "gem", "boundary", "conf", "tafkheem", "ghunna",
                                            "qalqalah", "speech_state")},
        aux_warmup_steps=int(cfg["aux_warmup_steps"]), aux_ramp_steps=int(cfg["aux_ramp_steps"])))

    state = {"epoch": 0, "step": 0, "skipped_nonfinite": 0}
    rolling: list[Path] = []
    latest = run_dir / "ckpt.pt"
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        rolling = [Path(p) for p in ck.get("rolling_ckpts", []) if Path(p).exists()]
        emit("resume", **state)

    def atomic_save(payload: dict[str, Any], path: Path) -> None:
        torch.save(payload, path.with_suffix(".pt.tmp"))
        os.replace(path.with_suffix(".pt.tmp"), path)

    def save_checkpoint(tag_step: int | None = None) -> None:
        if not is_main:
            return
        weights = {"model": raw_model.state_dict(), "model_config": raw_model.config.to_dict(),
                   "state": dict(state), "cfg": cfg}
        if tag_step is not None:
            step_path = run_dir / f"ckpt_step_{tag_step:07d}.pt"
            if not rolling or rolling[-1] != step_path:
                atomic_save(weights, step_path)
                rolling.append(step_path)
                while len(rolling) > max(1, int(cfg["avg_last_k"])):
                    rolling.pop(0).unlink(missing_ok=True)
        atomic_save({**weights, "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "rolling_ckpts": [str(p) for p in rolling]}, latest)
        if modal is not None and not modal.is_local():
            v2.teacher_vol.commit()
        emit("ckpt", step=state["step"], kept=[p.name for p in rolling])

    def run_eval(**tags: Any) -> dict[str, Any]:
        res = {}
        for split, rows in dev_splits.items():
            res[split] = v2.evaluate_split(raw_model, rows, eval_fe, eval_cfg, device, synthetic=use_synthetic)
            emit("eval", split=split, **tags, **res[split])
        return res

    ds = v2.CorpusV2Dataset(train_entries, cfg, train=True, synthetic=use_synthetic)
    emit("aug", hook="v2_phone_aug" if ds.augmenter.phone_aug is not None else "builtin", **ds.augmenter.bank_counts)
    bcfg = raw_model.backbone.config
    collate = Wav2Vec2TeacherCollator(bcfg.conv_kernel, bcfg.conv_stride)
    use_bf16 = device.type == "cuda"
    freeze_steps = int(cfg["freeze_backbone_steps"])
    if freeze_steps > 0 and state["step"] < freeze_steps:
        raw_model.set_backbone_trainable(False)

    model.train()
    opt.zero_grad(set_to_none=True)
    micro, seen_s, t_tick, stop = 0, 0.0, time.time(), False
    while state["epoch"] < int(cfg["epochs"]) and not stop:
        sampler.set_epoch(state["epoch"])
        if ds.e3pp:
            ds.e3pp.epoch = state["epoch"]
        loader = torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=collate,
                                             num_workers=0 if use_synthetic else int(cfg["num_workers"]),
                                             pin_memory=use_bf16)
        for batch in loader:
            if freeze_steps > 0 and state["step"] == freeze_steps:
                raw_model.set_backbone_trainable(True)
                emit("unfreeze_backbone", step=state["step"])
            wave = batch["input_features"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            micro += 1
            sync = micro % grad_accum == 0
            with model.no_sync() if (is_distributed and not sync) else contextlib.nullcontext():
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    outputs = model(wave, mask, return_hidden_states=False, apply_spec_aug=bool(cfg["spec_aug"]))
                losses = criterion(outputs, batch["ctc_targets_concat"], batch["ctc_target_lens"], batch["targets_list"],
                                   aux_list=batch["aux_list"], conf_20ms=batch["conf_20ms"], step=state["step"])
                loss = losses["loss"] / grad_accum
                if not torch.isfinite(loss):
                    state["skipped_nonfinite"] += 1
                    opt.zero_grad(set_to_none=True)
                    emit("skip_nonfinite", step=state["step"], count=state["skipped_nonfinite"])
                    if state["skipped_nonfinite"] > 50:
                        raise RuntimeError("Too many non-finite losses")
                    continue
                loss.backward()
            seen_s += float(mask.sum().item()) / SR * world_size
            if not sync:
                continue
            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(cfg["max_grad_norm"])))
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            state["step"] += 1
            if state["step"] % int(cfg["log_every"]) == 0 or state["step"] == 1:
                dt = max(1e-6, time.time() - t_tick)
                emit("train", epoch=state["epoch"], step=state["step"], lr_backbone=opt.param_groups[0]["lr"],
                     lr_head=opt.param_groups[-1]["lr"], grad_norm=round(grad_norm, 4),
                     audio_x_realtime=round(seen_s / dt, 1),
                     **{k: round(float(v.item()), 5) for k, v in losses.items() if k != "frames_40ms"})
                seen_s, t_tick = 0.0, time.time()
            if int(cfg["ckpt_every"]) > 0 and state["step"] % int(cfg["ckpt_every"]) == 0:
                save_checkpoint(tag_step=state["step"])
            if int(cfg["eval_every"]) > 0 and state["step"] % int(cfg["eval_every"]) == 0:
                if is_main:
                    run_eval(step=state["step"])
                if is_distributed:
                    dist.barrier()
            if max_steps > 0 and state["step"] >= max_steps:
                stop = True
                break
        state["epoch"] += 1
        save_checkpoint(tag_step=state["step"])
        if is_main and cfg.get("eval_each_epoch", True):
            run_eval(epoch=state["epoch"], step=state["step"])
        if is_distributed:
            dist.barrier()

    summary: dict[str, Any] = {"rank": rank, "step": state["step"]}
    if is_main:
        k = int(cfg["avg_last_k"])
        avg_path = None
        if len(rolling) >= 2:
            avg_path = v2.average_last_k_checkpoints(rolling[-k:], run_dir / f"ckpt_avg{min(len(rolling), k)}.pt")
            raw_model.load_state_dict(torch.load(avg_path, map_location="cpu", weights_only=False)["model"])
            emit("averaged_ckpt", path=str(avg_path))
        summary = {"name": cfg["name"], "backbone": cfg["pretrained_name"], "step": state["step"],
                   "epoch": state["epoch"], "params": param_info,
                   "avg_checkpoint": str(avg_path or latest), "dev_eval": run_eval(final=True)}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        if modal is not None and not modal.is_local():
            v2.teacher_vol.commit()
        emit("final", **summary)
        log_f.close()
    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()
    return summary


def _launch_torchrun(cfg: dict[str, Any], nproc: int) -> dict[str, Any]:
    import subprocess

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(cfg, tf)
    try:
        subprocess.run(["torchrun", "--standalone", "--nnodes=1", f"--nproc_per_node={nproc}",
                        "/root/v3_teacher2_train.py", "--ddp-worker", "--cfg-json", tf.name], check=True)
        summary = Path(cfg["out_root"]) / cfg["name"] / "summary.json"
        return json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {"name": cfg["name"]}
    finally:
        os.unlink(tf.name)


if modal is not None:
    @app.function(gpu=["H100:8", "H200:8", "A100-80GB:8"], cpu=32, memory=196608, volumes=_volumes,
                  secrets=[v2.hf_secret], timeout=24 * 60 * 60)
    def train_ddp(args: dict[str, Any]) -> dict[str, Any]:
        """Full 8-GPU DDP Teacher 2 training via `torchrun`."""
        v2.data_vol.reload()
        v2.teacher_vol.reload()
        return _launch_torchrun({**DEFAULTS, **args}, nproc=8)

    @app.function(gpu=["H200:4", "H100:4", "B200:4", "A100-80GB:4"], cpu=24, memory=131072, volumes=_volumes,
                  secrets=[v2.hf_secret], timeout=24 * 60 * 60)
    def train_ddp_4gpu(args: dict[str, Any]) -> dict[str, Any]:
        """4-GPU DDP Teacher 2 training (runs in parallel with Teacher 1 under a 10-GPU quota)."""
        v2.data_vol.reload()
        v2.teacher_vol.reload()
        return _launch_torchrun({**DEFAULTS, "grad_accum": 4, **args}, nproc=4)

    @app.function(gpu=["L40S", "A100-80GB", "H100"], cpu=8, memory=49152, volumes=_volumes,
                  secrets=[v2.hf_secret], timeout=60 * 60)
    def train_smoke(args: dict[str, Any]) -> dict[str, Any]:
        """1-GPU smoke: real backbone forward/backward, online Viterbi, checkpoint, averaging, eval."""
        v2.data_vol.reload()
        v2.teacher_vol.reload()
        return _launch_torchrun({**DEFAULTS, **args, **SMOKE_OVERRIDES}, nproc=1)

    @app.local_entrypoint()
    def modal_main(name: str = DEFAULTS["name"], pretrained_name: str = DEFAULTS["pretrained_name"],
                   smoke: bool = False, dry_run: bool = False, max_hours: float = 0.0, epochs: int = 8,
                   max_steps: int = 0, manifest_path: str = DEFAULTS["manifest_path"]):
        cfg = {**DEFAULTS, "name": name, "pretrained_name": pretrained_name, "smoke": smoke, "max_hours": max_hours,
               "epochs": epochs, "max_steps": max_steps, "manifest_path": manifest_path}
        if dry_run:
            _print_dry_run(cfg)
        elif smoke:
            print(json.dumps(train_smoke.remote(cfg), indent=2))
        else:
            print(json.dumps(train_ddp.remote(cfg), indent=2))


def _print_dry_run(cfg: dict[str, Any]) -> None:
    from v3_teacher_ensemble import check_backbone_license

    print(json.dumps({
        "mode": "dry-run",
        "app": "tilawa-v3-teacher2-train",
        "name": cfg["name"],
        "backbone": cfg["pretrained_name"],
        "backbone_license": check_backbone_license(cfg["pretrained_name"]),
        "front_end": "Wav2Vec2FeatureExtractor (zero-mean unit-variance 16 kHz waveform) -> CNN -> Transformer @ 20 ms",
        "gpus": "1x L40S/L4/A100 (smoke)" if cfg.get("smoke") else "8x H100/H200/A100-80GB DDP (torchrun)",
        "out_dir": f"tilawa-v2-teacher:/runs/{cfg['name']}/",
        "freeze_feature_encoder": cfg["freeze_feature_encoder"],
        "lr": {"backbone": cfg["backbone_lr"], "head": cfg["head_lr"]},
        "epochs": cfg["epochs"],
        "batch": {"max_s_per_gpu": cfg["max_batch_s_per_gpu"], "grad_accum": cfg["grad_accum"]},
        "augmentation": {"phone_aug_preset": cfg["phone_aug_preset"], "e3pp_modes": cfg["e3pp_modes"],
                         "codec_backend": cfg["codec_backend"]},
        "speech_state_head": cfg["enable_speech_state"],
        "e1b_dev_pairs": cfg["e1b_dev_pairs"],
        "allowed_dev_splits": sorted(v2.ALLOWED_DEV_SPLITS),
    }, indent=2))


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Tilawa v3 Teacher 2 (XLS-R) trainer")
    parser.add_argument("--ddp-worker", action="store_true")
    parser.add_argument("--cfg-json", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true", help="CPU smoke with a tiny XLS-R-shaped backbone")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--name", default="teacher2-smoke-local")
    parser.add_argument("--pretrained-name", default=DEFAULTS["pretrained_name"])
    parser.add_argument("--out-root", default="", help="--local-smoke checkpoint dir (default: a temp dir)")
    args = parser.parse_args()

    if args.ddp_worker:
        run_ddp_worker(json.loads(Path(args.cfg_json).read_text(encoding="utf-8")))
    elif args.dry_run:
        _print_dry_run({**DEFAULTS, "name": args.name, "pretrained_name": args.pretrained_name, "smoke": args.smoke})
    elif args.local_smoke:
        with tempfile.TemporaryDirectory() as tmp:
            root = _THIS_FILE.parent.parent
            cfg = {**DEFAULTS, **SMOKE_OVERRIDES, "name": args.name, "pretrained_name": args.pretrained_name,
                   "out_root": args.out_root or tmp, "manifest_path": "/nonexistent/smoke.json",
                   "blocklist_path": str(root / "tools/bench_v2_blocklist.json"),
                   "ref_v3_path": str(root / "packages/core/assets/ref-v3.json"), "tiny_backbone": True,
                   "gradient_checkpointing": False, "max_batch_s_per_gpu": 10.0}
            print(json.dumps(run_ddp_worker(cfg), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    _cli()
