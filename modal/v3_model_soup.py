"""WiSE-FT weight interpolation ("model soup") between Tilawa v3 Stage 1 and Stage 2 on Modal.

Creates linear weight blends `W(a) = (1 - a) * W_s1 + a * W_s2` for each alpha, saves them to
`tilawa-student:/v3-runs/<out_prefix>-a<pct>/ckpt.pt`, and evaluates each strictly on dev splits
(`gold-dev`, `lab-practice`, `e1b-dev`) at `c16_l256`.

    modal run modal/v3_model_soup.py --tier full --alphas 0.0,0.3,0.5,0.7,1.0
    modal run modal/v3_model_soup.py --tier lite --alphas 0.0,0.3,0.5,0.7,1.0
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_student_train as st

app = modal.App("tilawa-v3-model-soup")

image = st.image.add_local_file(Path(st.__file__), "/root/v2_student_train.py")

TIER_PATHS = {
    "full": (
        "/student/v3-runs/tilawa-v3-full/ckpt_avg5.pt",
        "/student/v3-runs/tilawa-v3-full-s2/ckpt_avg2.pt",
        "tilawa-v3-full-soup",
    ),
    "lite": (
        "/student/v3-runs/tilawa-v3-lite/ckpt_avg5.pt",
        "/student/v3-runs/tilawa-v3-lite-s2/ckpt_avg2.pt",
        "tilawa-v3-lite-soup",
    ),
}


def blend_state_dicts(sd1: dict[str, Any], sd2: dict[str, Any], alpha: float) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    for k, v2 in sd2.items():
        if k not in sd1:
            out[k] = v2.clone()
            continue
        v1 = sd1[k]
        if torch.is_floating_point(v2):
            out[k] = ((1.0 - alpha) * v1.float() + alpha * v2.float()).to(v2.dtype)
        else:
            out[k] = v2.clone() if alpha > 0.0 else v1.clone()
    return out


@app.function(
    image=image,
    volumes={
        "/data": st.data_vol.read_only(),
        "/student": st.student_vol,
        "/private": st.private_vol.read_only(),
    },
    gpu="A100-80GB",
    cpu=8,
    memory=32768,
    timeout=3600,
)
def run_soup(tier: str, alphas: list[float], chunk: int = 16, left: int = 256) -> dict[str, Any]:
    import torch
    import v2_student_train as st_mod
    from v2_student_model import load_student_checkpoint
    from v2_training_data import prepare_training_data

    st.data_vol.reload()
    st.student_vol.reload()
    st.private_vol.reload()

    s1_path, s2_path, prefix = TIER_PATHS[tier]
    ck1 = torch.load(s1_path, map_location="cpu", weights_only=False)
    ck2 = torch.load(s2_path, map_location="cpu", weights_only=False)
    sd1 = ck1["model"] if "model" in ck1 else ck1["state_dict"]
    sd2 = ck2["model"] if "model" in ck2 else ck2["state_dict"]

    cfg = copy.deepcopy(st_mod.DEFAULTS)
    cfg.update({
        "stage": "finetune",
        "vocab": "ref_v3",
        "manifest_path": "/data/manifests/corpus-v3-reclaimed.json",
        "shards_root": "/data/shards",
        "blocklist_path": "/root/tools/bench_v2_blocklist.json",
        "ref_v3_path": "/root/packages/core/assets/ref-v3.json",
        "dev_manifests": "auto",
        "private_eval_root": "/private",
        "eval_max_per_split": 1500,
        "num_workers": 4,
    })
    _, dev_splits = prepare_training_data([], {}, cfg, e3pp=False)
    print(f"[{tier}] Loaded dev splits:", {k: len(v) for k, v in dev_splits.items()}, flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_student_checkpoint(Path(s2_path), map_location="cpu")
    model = model.to(dev).eval()

    results: dict[str, Any] = {"tier": tier, "chunk": chunk, "left": left, "alphas": {}}
    for a in alphas:
        a_key = f"{a:.2f}"
        sd = blend_state_dicts(sd1, sd2, a)
        model.load_state_dict(sd, strict=True)

        # Save blended checkpoint for intermediate alphas
        saved_path = None
        if 0.0 < a < 1.0:
            pct = int(round(a * 100))
            out_dir = Path(f"/student/v3-runs/{prefix}-a{pct}")
            out_dir.mkdir(parents=True, exist_ok=True)
            out_ck = copy.deepcopy(ck2)
            out_ck["model"] = sd
            out_ck["soup"] = {"stage1": s1_path, "stage2": s2_path, "alpha_s2": a}
            ckpt_file = out_dir / "ckpt.pt"
            torch.save(out_ck, ckpt_file)
            saved_path = str(ckpt_file)

        splits_out: dict[str, Any] = {}
        for sname in ("gold-dev", "lab-practice", "e1b-dev"):
            entries = dev_splits.get(sname, [])
            if not entries:
                continue
            res = st_mod.evaluate_student_split(model, entries, cfg, dev, chunk=chunk, left=left)
            splits_out[sname] = res
        results["alphas"][a_key] = {"ckpt": saved_path, "splits": splits_out}
        print(
            f"[{tier} a={a_key}] "
            f"gold-dev={splits_out.get('gold-dev', {}).get('per_phone')} "
            f"lab-practice={splits_out.get('lab-practice', {}).get('per_phone')} "
            f"(studio={splits_out.get('lab-practice', {}).get('per_studio')}, "
            f"phone={splits_out.get('lab-practice', {}).get('per_phone_audio')}) "
            f"e1b-dev={splits_out.get('e1b-dev', {}).get('per_phone')}",
            flush=True,
        )

    out_summary = Path(f"/student/v3-runs/_soup_{tier}.json")
    out_summary.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    st.student_vol.commit()
    return results


@app.local_entrypoint()
def main(tier: str = "both", alphas: str = "0.0,0.3,0.5,0.7,1.0", chunk: int = 16, left: int = 256):
    alpha_list = [float(x.strip()) for x in alphas.split(",") if x.strip()]
    tiers = ["full", "lite"] if tier == "both" else [tier]
    outs = list(run_soup.starmap([(t, alpha_list, chunk, left) for t in tiers]))
    for out in outs:
        print(json.dumps({
            "tier": out["tier"],
            "summary": {
                a: {
                    s: {k: d.get(k) for k in ("per_phone", "per_studio", "per_phone_audio", "inter1_per_phone", "e1b_faithful_rate") if d.get(k) is not None}
                    for s, d in row["splits"].items()
                }
                for a, row in out["alphas"].items()
            },
        }, indent=2))
