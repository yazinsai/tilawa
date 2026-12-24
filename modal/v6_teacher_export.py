"""Export the v6 teacher (`v6-c1-teacher-45`) for public release: weights only, fp16, Hugging Face layout.

Drops the optimizer state and training metadata, writes a `Wav2Vec2BertForCTC` folder plus the small holds head,
then reloads the exported files and compares them with the fp32 checkpoint on the clean validation clips.

    modal run modal/v6_teacher_export.py
    modal volume get tilawa-v2-teacher v6-teachers/v6-c1-teacher-45/release <dir>
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import modal

from v6_teacher_train import _build_teacher_module, _file_sha256, cache_vol, data_vol, image, teacher_vol

app = modal.App("tilawa-v6-teacher-export")
image = image.add_local_python_source("v6_teacher_train")

RUN = "/teacher/v6-teachers/v6-c1-teacher-45"
MANIFESTS = "/data/v6-cleanroom/manifests"


@app.function(
    image=image,
    gpu="A10G",
    cpu=8,
    memory=32768,
    volumes={"/data": data_vol, "/teacher": teacher_vol, "/cache": cache_vol},
    timeout=2 * 60 * 60,
)
def export(n_val: int = 600) -> dict[str, Any]:
    from collections import defaultdict

    from rapidfuzz.distance import Levenshtein
    from safetensors.torch import load_file, save_file
    import torch
    from torch.utils.data import DataLoader
    from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertConfig, Wav2Vec2BertForCTC

    sys.path.insert(0, "/repo/tools")
    from v6_ctc_align import ctc_greedy_decode
    from v6_datasets import CleanRoomTeacherDataset, collate_teacher_batch
    from v6_inventory import INVENTORY_45

    ckpt = torch.load(f"{RUN}/latest.pt", map_location="cpu", weights_only=False)
    sd = ckpt["model"]

    # What it was trained on, from the manifest the checkpoint names (same filter as the trainer).
    manifest = next(p for p in Path(MANIFESTS).glob("*.jsonl") if _file_sha256(p) == ckpt["manifest_sha256"])
    hours: dict[str, float] = defaultdict(float)
    for line in manifest.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("duration_s", 0) <= 16.0 and len(r.get("v6_45_ids", [])) >= 2:
            hours[r["source"]] += r["duration_s"] / 3600.0

    out = Path(RUN) / "release"
    out.mkdir(exist_ok=True)
    cfg = Wav2Vec2BertConfig.from_pretrained("facebook/w2v-bert-2.0")
    cfg.vocab_size, cfg.pad_token_id = INVENTORY_45.size, 0  # CTC blank is id 0
    cfg.bos_token_id = cfg.eos_token_id = None
    ctc = Wav2Vec2BertForCTC(cfg)
    ctc_sd = {"wav2vec2_bert." + k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
    ctc_sd |= {"lm_head." + k[len("head_phonemes."):]: v for k, v in sd.items() if k.startswith("head_phonemes.")}
    ctc.load_state_dict(ctc_sd, strict=True)
    ctc.half().save_pretrained(out, max_shard_size="10GB")
    save_file({k[len("head_holds."):]: v.half().contiguous() for k, v in sd.items() if k.startswith("head_holds.")}, out / "holds_head.safetensors")
    fe = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
    fe.save_pretrained(out)
    (out / "vocab.json").write_text(json.dumps({t.symbol: t.id for t in INVENTORY_45.tokens}, ensure_ascii=False, indent=2) + "\n")

    ref = _build_teacher_module(INVENTORY_45.size)
    ref.load_state_dict(sd, strict=True)
    ref = ref.to("cuda").eval()
    new = Wav2Vec2BertForCTC.from_pretrained(out, torch_dtype=torch.float16).to("cuda").eval()
    holds = {k: v.to("cuda").float() for k, v in load_file(out / "holds_head.safetensors").items()}

    recs = [json.loads(l) for l in open(f"{MANIFESTS}/v6-cleanroom-val.jsonl", encoding="utf-8")]
    recs = [r for r in recs if r.get("duration_s", 0) <= 16.0 and len(r.get("v6_45_ids", [])) >= 2][:n_val]
    ds = CleanRoomTeacherDataset(recs, ids_key="v6_45_ids", is_train=False, rank=0, eval_phone=False)
    ed_ref = ed_new = tot = same = n = 0
    holds_max = 0.0
    with torch.inference_mode():
        for b in DataLoader(ds, batch_size=8, num_workers=4, collate_fn=collate_teacher_batch):
            x, m = b["feat"].to("cuda"), b["mask"].to("cuda")
            o = ref(x, m)
            q = new(input_features=x.half(), attention_mask=m, output_hidden_states=True)
            a, c = o["teacher_phonemes"].float().cpu().numpy(), q.logits.float().log_softmax(-1).cpu().numpy()
            h = q.hidden_states[-1].float() @ holds["weight"].T + holds["bias"]
            mask = m.bool()
            holds_max = max(holds_max, (h.sigmoid() - o["teacher_holds"].float().sigmoid())[mask].abs().max().item())
            for i, ln in enumerate(m.sum(-1).tolist()):
                ha, hc = ctc_greedy_decode(a[i, :ln]), ctc_greedy_decode(c[i, :ln])
                t = b["raw_ids"][i]
                ed_ref += Levenshtein.distance(t, ha)
                ed_new += Levenshtein.distance(t, hc)
                tot += len(t)
                same += list(ha) == list(hc)
                n += 1
    teacher_vol.commit()
    return {
        "epoch": ckpt["epoch"],
        "manifest": manifest.name,
        "train_hours_by_source": {k: round(v, 2) for k, v in sorted(hours.items(), key=lambda kv: -kv[1])},
        "val_clips": n,
        "per_fp32": ed_ref / tot,
        "per_release_fp16": ed_new / tot,
        "identical_transcripts": same,
        "holds_max_prob_diff": holds_max,
        "files": {p.name: [p.stat().st_size, _file_sha256(p)] for p in sorted(out.iterdir())},
    }


@app.local_entrypoint()
def main(n_val: int = 600):
    print(json.dumps(export.remote(n_val), indent=2, ensure_ascii=False))
