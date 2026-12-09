"""Phase 1B: Checkpoint 1 evaluator and calibrated two-teacher ensemble target extraction.

`evaluate_checkpoint1` scores Teacher 1 (w2v-bert-2.0), Teacher 2 (XLS-R) and their calibrated ensemble on the allowed
dev splits only (`gold-dev`, `lab-practice`, `e1b-dev`, plus `pronun-bench-v3-dev` when built), fits each teacher's CTC
temperature on `gold-dev` + `lab-practice`, and reports the PLAN-v3 Checkpoint 1 go/no-go gates.

`extract_all` fits PCA on Teacher 1's L12 + L24 hidden states, runs both teachers on every shard in parallel GPU
containers, and writes ensemble targets to `tilawa-v2-data:/teacher-targets/<tag>/` in the exact Parquet schema
`modal/v2_student_train.py` reads (`pack_teacher_targets` + `uid_index.sqlite3`), plus `inter_teacher_per` and
`active_speech_ratio` columns for consensus filtering.

Usage:
    python3 modal/v3_ensemble_extract.py --dry-run
    uv run --python 3.12 --with torch --with transformers --with numpy --with scipy --with pyarrow --with soundfile \\
        python modal/v3_ensemble_extract.py --local-smoke
    modal run modal/v3_ensemble_extract.py::evaluate_checkpoint1 --ckpt1 /teacher/runs/<t1>/ckpt_avg3.pt \\
        --ckpt2 /teacher/runs/<t2>/ckpt_avg3.pt
    modal deploy modal/v3_ensemble_extract.py
    python3 -c "import modal; modal.Function.from_name('tilawa-v3-ensemble-extract', 'extract_all').spawn(\\
        ckpt1='...', ckpt2='...', temp1=1.0, temp2=1.0, tag='v3-ens')"
"""

# No `from __future__ import annotations`: Modal reads `modal.parameter()` types at runtime.
import argparse
import hashlib
import json
import os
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

import v2_teacher_extract as v2x  # noqa: E402
import v2_teacher_train as v2t  # noqa: E402

SR = 16_000
DEFAULT_TAG = "v3-ens"
DEFAULT_HIDDEN_LAYERS = "12,24"
DEFAULT_HIDDEN_DIM = 256
DEFAULT_W1, DEFAULT_W2 = 0.55, 0.45
CHUNK_S = 28.0  # long dev sessions are scored in chunks to bound attention memory
CHECKPOINT1_SPLITS = ("gold-dev", "lab-practice", "e1b-dev")
CALIBRATION_SPLITS = ("gold-dev", "lab-practice")
PRONUN_DEV = "pronun-bench-v3-dev"
PRONUN_DEV_MANIFEST = f"/private/phase5-inputs/{PRONUN_DEV}/manifest.json"
# PLAN-v3.md §6 Checkpoint 1 (PER without word boundaries, as in pronun-bench-v3): beat the v2 teacher's 3.8% studio /
# 4.2% phone PER and more than double its 37.5% e1b-dev minimal-pair honesty.
GATES = {"studio_per": ("<", 0.035), "phone_per": ("<", 0.040), "minimal_pair_honesty": (">=", 0.85)}

if modal is not None:
    _ROOT = _THIS_FILE.parent.parent
    image = v2t.image
    for _src, _dst in (("modal/v2_teacher_extract.py", "/root/v2_teacher_extract.py"),
                       ("tools/v3_teacher_ensemble.py", "/root/tools/v3_teacher_ensemble.py"),
                       ("tools/v3_pronun_bench.py", "/root/tools/v3_pronun_bench.py"),
                       ("modal/v3_ensemble_extract.py", "/root/v3_ensemble_extract.py")):
        image = image.add_local_file(str(_ROOT / _src), _dst)
    app = modal.App("tilawa-v3-ensemble-extract", image=image)
    data_vol, teacher_vol, cache_vol, private_vol = v2t.data_vol, v2t.teacher_vol, v2t.cache_vol, v2t.private_vol
    hf_secret = v2t.hf_secret


# ---------------------------------------------------------------------------
# Dev posteriors and Checkpoint 1 metrics
# ---------------------------------------------------------------------------

def chunk_starts(n_samples: int, chunk: int) -> list[int]:
    """Chunk starts every `chunk` samples; a tail under 1 s joins the previous chunk."""
    starts = list(range(0, max(1, n_samples - SR), chunk))
    return starts or [0]


def ensemble_posteriors(ens, waves: list[Any], device, *, chunk_s: float = CHUNK_S) -> list[dict[str, Any]]:
    """Per wave, stitched over chunks: uncalibrated 40 ms `lp1` and spike-aligned `lp2` on Teacher 1's grid,
    `lp2_raw` on Teacher 2's own grid, and `lag_40ms` (mean of the chunks' median Teacher 2 - Teacher 1 spike lag)."""
    import torch
    from v3_teacher_ensemble import WaveFeatureExtractor

    pieces, owner = [], []
    for i, w in enumerate(waves):
        starts = chunk_starts(len(w), int(chunk_s * SR))
        for s, e in zip(starts, starts[1:] + [len(w)]):
            pieces.append(w[s:e])
            owner.append(i)
    got: list[Any] = [None] * len(pieces)
    with torch.no_grad():
        for idx, out in v2x.teacher_batches(ens, WaveFeatureExtractor(normalize=False), pieces, device=device):
            for j, p in enumerate(idx):
                t, t2 = int(out["lengths_40ms"][j]), int(out["lengths_40ms_t2"][j])
                got[p] = {"lp1": out["log_probs_t1"][j, :t].float().cpu(),
                          "lp2": out["log_probs_t2"][j, :t].float().cpu(),
                          "lp2_raw": out["log_probs_t2_raw"][j, :t2].float().cpu(),
                          "lag_40ms": float(out["median_lag_40ms"][j])}
    parts: list[list[Any]] = [[] for _ in waves]
    for g, o in zip(got, owner):
        parts[o].append(g)
    return [{**{k: torch.cat([x[k] for x in p]) for k in ("lp1", "lp2", "lp2_raw")},
             "lag_40ms": sum(x["lag_40ms"] for x in p) / len(p)} for p in parts]


def collect_split_items(ens, entries: list[dict[str, Any]], cfg: dict[str, Any], device, *,
                        synthetic: bool = False, group: int = 64) -> list[dict[str, Any]]:
    """Posteriors + truth for one dev split, read with Teacher 1's own eval dataset (never augmented)."""
    cap = int(cfg.get("eval_max_per_split", 0))
    rows = [e for e in entries if e.get("ref_v3_ids")]
    rows = rows[:cap] if cap > 0 else rows
    ds = v2t.CorpusV2Dataset(rows, cfg, train=False, synthetic=synthetic)
    items = []
    for g in range(0, len(rows), group):
        batch = [ds[i] for i in range(g, min(len(rows), g + group))]
        for row, item, post in zip(rows[g:], batch, ensemble_posteriors(ens, [x["wave"] for x in batch], device)):
            items.append({"uid": item["uid"], **post, "ref": list(item["ref_ids"]),
                          "canonical": item.get("canonical_ids"), "device": row.get("device")})
    return items


def _decoders(w1: float, w2: float, temp1: float, temp2: float) -> dict[str, Any]:
    from v3_teacher_ensemble import fuse_ctc_log_probs, greedy_ids

    return {
        "teacher1": lambda it: greedy_ids(it["lp1"]),
        "teacher2": lambda it: greedy_ids(it.get("lp2_raw", it["lp2"])),  # its own grid, untouched by the warp
        "ensemble": lambda it: greedy_ids(fuse_ctc_log_probs(it["lp1"], it["lp2"], w1=w1, w2=w2, temp1=temp1, temp2=temp2)),
    }


def system_metrics(items: list[dict[str, Any]], decode) -> dict[str, Any]:
    """PER (with / without word boundaries) and minimal-pair honesty, as in `v2_teacher_train.evaluate_split`."""
    from v2_teacher_model import corpus_per, edit_distance

    if not items:
        return {"clips": 0, "per_full": None, "per_phone": None}
    hyps = [decode(it) for it in items]
    pairs = [(h, it["ref"]) for h, it in zip(hyps, items)]
    res: dict[str, Any] = {"clips": len(items), "per_full": round(corpus_per(pairs), 5),
                           "per_phone": round(corpus_per(pairs, strip_word_boundary=True), 5)}
    mp = [(h, it) for h, it in zip(hyps, items) if it.get("canonical")]
    if mp:
        faithful = sum(edit_distance(h, it["ref"]) < edit_distance(h, it["canonical"]) for h, it in mp)
        res.update(minimal_pair_total=len(mp), minimal_pair_faithful_rate=round(faithful / len(mp), 4))
    return res


PRONUN_AUX_HEADS = ("gem", "tafkheem", "ghunna", "qalqalah")


def site_head_error_prob(category: str, subtype: str, logits_20ms: Any, edit_span_ms: list[float] | tuple[float, float]) -> float | None:
    """Mean per-site P(mistake) from a 20 ms auxiliary head over `[start_ms, end_ms]`."""
    import math
    import torch

    if logits_20ms is None or len(logits_20ms) == 0 or not edit_span_ms or len(edit_span_ms) != 2:
        return None
    t20 = int(logits_20ms.shape[0])
    s = max(0, min(t20 - 1, int(math.floor(float(edit_span_ms[0]) / 20.0))))
    e = max(s + 1, min(t20, int(math.ceil(float(edit_span_ms[1]) / 20.0))))
    probs = torch.softmax(logits_20ms[s:e].float(), dim=-1).mean(dim=0)
    if category == "shadda":
        return float(probs[1].item()) if subtype == "added" else float(probs[0].item())
    if category == "tafkheem":
        return float(1.0 - probs[0].item()) if subtype == "heavied" else float(1.0 - probs[2].item())
    if category == "ghunna":
        return float(1.0 - probs[2].item())
    if category == "qalqalah":
        return float(probs[0].item())
    return None


def ensemble_pronun_outputs(ens, waves: list[Any], device, *, chunk_s: float = CHUNK_S) -> list[dict[str, Any]]:
    """Per wave: 40 ms `lp1`, spike-aligned `lp2`, own-grid `lp2_raw` and `lag_40ms` as in `ensemble_posteriors`, plus
    20 ms contrastive head logits for teacher1, teacher2 and ensemble, all on Teacher 1's grid (Teacher 2's heads warped
    by the same spike map, so `editSpanMs` indexes every system alike)."""
    import torch
    from v3_teacher_ensemble import SAMPLE_RATE, _prob_average, align_teacher_outputs, warp_teacher2_to_teacher1

    pieces, owner = [], []
    for i, w in enumerate(waves):
        starts = chunk_starts(len(w), int(chunk_s * SR))
        for s, e in zip(starts, starts[1:] + [len(w)]):
            pieces.append(w[s:e])
            owner.append(i)

    got: list[dict[str, Any] | None] = [None] * len(pieces)
    order = v2x.build_duration_batches([len(w) / SR for w in pieces])
    with torch.no_grad():
        for indices in order:
            batch_waves = [pieces[i] for i in indices]
            outs = []
            for model, fe in ((ens.teacher1, ens.fe1), (ens.teacher2, ens.fe2)):
                enc = fe(batch_waves, sampling_rate=SAMPLE_RATE, return_tensors="pt", padding=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    outs.append(model(enc["input_features"].to(device), enc["attention_mask"].to(device),
                                      return_hidden_states=False, apply_spec_aug=False))
            o1, o2 = ({k: v.float().cpu() if v.is_floating_point() else v.cpu() for k, v in o.items()} for o in outs)
            l40_1, l20_1, l40_2 = o1["lengths_40ms"], o1["lengths_20ms"], o2["lengths_40ms"]
            aligns = align_teacher_outputs(o1, o2)
            idx20 = [a.idx20 for a in aligns]
            lp1_b = o1["log_probs"]
            lp2_b = warp_teacher2_to_teacher1(o2["log_probs"], [a.idx40 for a in aligns], lp1_b.shape[1])
            h1_b, h2_b, he_b = {}, {}, {}
            for name in PRONUN_AUX_HEADS:
                key = f"{name}_logits"
                if key in o1:
                    h1_b[name] = o1[key]
                if key in o2:
                    t20_max = h1_b[name].shape[1] if name in h1_b else int(l20_1.max().item())
                    h2_b[name] = warp_teacher2_to_teacher1(o2[key], idx20, t20_max)
                if name in h1_b and name in h2_b:
                    p = _prob_average(h1_b[name].softmax(-1), h2_b[name].softmax(-1), ens.w1, ens.w2)
                    he_b[name] = torch.log(p.clamp_min(1e-8))
                elif name in h1_b:
                    he_b[name] = h1_b[name]
                elif name in h2_b:
                    he_b[name] = h2_b[name]
            for j, p_idx in enumerate(indices):
                t40, t20 = int(l40_1[j]), int(l20_1[j])
                got[p_idx] = {
                    "lp1": lp1_b[j, :t40],
                    "lp2": lp2_b[j, :t40],
                    "lp2_raw": o2["log_probs"][j, :int(l40_2[j])],
                    "lag_40ms": aligns[j].lag_40ms,
                    "heads": {
                        "teacher1": {k: v[j, :t20] for k, v in h1_b.items()},
                        "teacher2": {k: v[j, :t20] for k, v in h2_b.items()},
                        "ensemble": {k: v[j, :t20] for k, v in he_b.items()},
                    },
                }

    parts: list[list[dict[str, Any]]] = [[] for _ in waves]
    for g, o in zip(got, owner):
        assert g is not None
        parts[o].append(g)
    stitched: list[dict[str, Any]] = []
    for p in parts:
        stitched.append({
            **{k: torch.cat([x[k] for x in p]) for k in ("lp1", "lp2", "lp2_raw")},
            "lag_40ms": sum(x["lag_40ms"] for x in p) / len(p),
            "heads": {
                sys_name: {k: torch.cat([x["heads"][sys_name][k] for x in p]) for k in p[0]["heads"][sys_name]}
                for sys_name in ("teacher1", "teacher2", "ensemble")
            },
        })
    return stitched


def pronun_bench_report(cases, posteriors: dict[str, Any], decode, *, system_name: str = "ensemble",
                        case_spans_ms: dict[str, list[float]] | None = None) -> dict[str, Any]:
    """Raw-mode pronun-bench-v3 dev score with per-site contrastive head AUCs when `renderMeta.editSpanMs` is available."""
    from v2_teacher_model import decode_ref_v3_compact
    from v3_pronun_bench import HEADS, PREDICTIONS_SCHEMA, score

    items = {}
    for c in cases:
        rec = posteriors[c.id]
        if isinstance(rec, tuple):
            post, sys_heads = {"lp1": rec[0], "lp2": rec[1]}, {}
        else:
            post = {k: rec[k] for k in ("lp1", "lp2", "lp2_raw") if k in rec}
            sys_heads = (rec.get("heads") or {}).get(system_name, {})
        phones = decode_ref_v3_compact(decode(post))
        head_scores: dict[str, float] = {}
        head_name = HEADS.get(c.category)
        span_ms = (case_spans_ms or {}).get(c.id)
        if head_name in PRONUN_AUX_HEADS and head_name in sys_heads and span_ms:
            p_err = site_head_error_prob(str(c.category), c.subtype, sys_heads[head_name], span_ms)
            if p_err is not None:
                head_scores[head_name] = round(p_err, 6)
        items[c.id] = {"phones": phones, "inter1": phones, "heads": head_scores}
    return score(cases, {"schema": PREDICTIONS_SCHEMA, "mode": "raw", "items": items})


def checkpoint1_report(
    split_items: dict[str, list[dict[str, Any]]],
    *,
    w1: float = DEFAULT_W1,
    w2: float = DEFAULT_W2,
    pronun: tuple[list[Any], dict[str, tuple[Any, Any]]] | None = None,
) -> dict[str, Any]:
    """Fit temperatures on the calibration splits, score every system, and gate the ensemble.

    Items carry `lp2` already spike-aligned to `lp1` (`ensemble_posteriors`), so Teacher 2's temperature and the
    ensemble decode read the same frames; `alignment` reports the per-split Teacher 2 - Teacher 1 spike lag."""
    import numpy as np
    from v3_teacher_ensemble import ctc_nll, fit_temperature

    if bad := sorted(set(split_items) & v2t.FORBIDDEN_HOLDOUT_SPLITS):
        raise ValueError(f"Holdout splits must never reach Checkpoint 1: {bad}")
    calib = [it for s in CALIBRATION_SPLITS for it in split_items.get(s, [])]
    if not calib:
        raise ValueError(f"No calibration items in {CALIBRATION_SPLITS}")
    refs = [it["ref"] for it in calib]
    temps = {}
    for key, name in (("lp1", "teacher1"), ("lp2_raw", "teacher2")):
        lps = [it.get(key, it["lp2"]) for it in calib]
        t = fit_temperature(lps, refs)
        temps[name] = {"temp": t, "nll_t1": round(ctc_nll(lps, refs, 1.0), 5), "nll_fit": round(ctc_nll(lps, refs, t), 5)}
    decoders = _decoders(w1, w2, temps["teacher1"]["temp"], temps["teacher2"]["temp"])

    pools = {**split_items,
             "studio": [it for it in calib if it.get("device") == "studio"],
             "phone": [it for it in calib if it.get("device") != "studio"]}
    systems = {name: {pool: system_metrics(items, dec) for pool, items in pools.items()}
               for name, dec in decoders.items()}

    if pronun is not None:
        if len(pronun) == 3:
            cases, post, case_spans_ms = pronun
        else:
            cases, post, case_spans_ms = pronun[0], pronun[1], None
        for name, dec in decoders.items():
            systems[name][PRONUN_DEV] = pronun_bench_report(cases, post, dec, system_name=name,
                                                            case_spans_ms=case_spans_ms)

    ens = systems["ensemble"]
    values = {"studio_per": ens["studio"]["per_phone"], "phone_per": ens["phone"]["per_phone"],
              "minimal_pair_honesty": ens.get("e1b-dev", {}).get("minimal_pair_faithful_rate")}
    ops = {"<": lambda a, b: a < b, ">=": lambda a, b: a >= b}
    rows = [{"gate": f"{k} {op} {bar}", "value": values[k], "pass": values[k] is not None and ops[op](values[k], bar)}
            for k, (op, bar) in GATES.items()]
    bench = ens.get(PRONUN_DEV)
    if bench is None:
        rows.append({"gate": f"{PRONUN_DEV} checkpoint1 gates", "value": None, "pass": False, "note": "bench not built"})
    else:
        rows += bench["gates"]["rows"]
    lags = {s: [it["lag_40ms"] for it in items if "lag_40ms" in it] for s, items in split_items.items()}
    alignment = {s: {"clips": len(v), "median_lag_40ms": float(np.median(v)),
                     "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}
                 for s, v in lags.items() if v}
    return {"weights": {"w1": w1, "w2": w2}, "temperatures": temps, "alignment": alignment, "systems": systems,
            "gates": {"go": all(r["pass"] for r in rows), "rows": rows}}


def load_checkpoint1_dev(cfg: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The Checkpoint 1 dev splits from the corpus manifest + prepared dev suites (holdouts are filtered upstream)."""
    from v2_training_data import prepare_training_data

    train, dev, _ = v2t.load_corpus_manifest(cfg["manifest_path"], cfg["shards_root"], cfg["blocklist_path"],
                                             seed=int(cfg["seed"]))
    _, dev = prepare_training_data(train, dev, cfg, e3pp=False)
    return {s: dev[s] for s in CHECKPOINT1_SPLITS if dev.get(s)}


# ---------------------------------------------------------------------------
# Ensemble target extraction (same Parquet contract as `modal/v2_teacher_extract.py`)
# ---------------------------------------------------------------------------

def run_ensemble_extraction_on_rows(ens, feature_extractor, rows, waves, *, device, projectors=None,
                                    timing_topk: int = v2x.DEFAULT_TIMING_TOPK, full_timing_fp16: bool = False,
                                    max_batch_s: float = v2x.MAX_BATCH_SECONDS):
    """`v2_teacher_extract.run_extraction_on_rows` for the ensemble, adding `inter_teacher_per` and
    `active_speech_ratio` (-1 without a speech_state head). Acoustic pseudo-label rows are not handled here."""
    import numpy as np
    import torch
    from v2_teacher_model import (BLANK_ID, corpus_per, ctc_greedy_decode, ctc_viterbi_align, edit_distance,
                                  extract_word_cuts_ms, pack_teacher_targets)

    durations = [len(w) / SR for w in waves]
    out_rows: list[dict[str, Any] | None] = [None] * len(rows)
    per_pairs = []
    with torch.no_grad():
        for idx, out in v2x.teacher_batches(ens, feature_extractor, waves, device=device, max_batch_s=max_batch_s,
                                            uids=[r.get("uid") for r in rows]):
            cpu = {k: out[k].float().cpu() for k in (
                "log_probs", "lengths_40ms", "timing_log_probs", "lengths_20ms", "gem_logits", "boundary_logits",
                "conf_logits", "tafkheem_logits", "ghunna_logits", "qalqalah_logits", "speech_state_logits",
                "inter_teacher_per", "active_speech_ratio") if k in out}
            hid = {layer: h.float().cpu() for layer, h in out["hidden_40ms"].items()}
            del out
            for j, i in enumerate(idx):
                row = rows[i]
                t40, t20 = int(cpu["lengths_40ms"][j]), int(cpu["lengths_20ms"][j])
                lp40 = cpu["log_probs"][j, :t40]
                teacher_ids = ctc_greedy_decode(lp40.argmax(dim=-1))
                is_pseudo = row.get("target_kind") == "acoustic_pseudo_label"
                ref_ids = teacher_ids if is_pseudo else v2x._normalize_ref_ids(row.get("ref_v3_ids"))
                word_cuts, timing_aligned, u_per = [], None, -1.0
                if ref_ids:
                    aln = ctc_viterbi_align(lp40, ref_ids, T_20=t20)
                    word_cuts = extract_word_cuts_ms(ref_ids, aln)
                    timing_aligned = np.full(t20, BLANK_ID, dtype=np.uint8)
                    for k, (s20, e20) in enumerate(aln.token_spans_20ms):
                        timing_aligned[s20:e20] = int(ref_ids[k])
                    if not is_pseudo:
                        u_per = edit_distance(teacher_ids, ref_ids) / max(1, len(ref_ids))
                        per_pairs.append((teacher_ids, ref_ids))

                def head(name: str):
                    return cpu[name][j, :t20] if name in cpu else None

                packed = pack_teacher_targets(
                    log_probs_40ms=lp40,
                    hidden_40ms={layer: h[j, :t40] for layer, h in hid.items()},
                    timing_log_probs_20ms=cpu["timing_log_probs"][j, :t20],
                    gem_logits_20ms=head("gem_logits"),
                    boundary_logits_20ms=head("boundary_logits"),
                    conf_logits_20ms=head("conf_logits"),
                    tafkheem_logits_20ms=head("tafkheem_logits"),
                    ghunna_logits_20ms=head("ghunna_logits"),
                    qalqalah_logits_20ms=head("qalqalah_logits"),
                    speech_state_logits_20ms=head("speech_state_logits"),
                    timing_aligned_ids_20ms=timing_aligned,
                    projectors=projectors,
                    timing_topk=timing_topk,
                    full_timing_fp16=full_timing_fp16,
                )
                out_rows[i] = {
                    "uid": str(row.get("uid", f"row-{i}")),
                    "bucket": str(row.get("bucket", "unknown")),
                    "source": str(row.get("source", "unknown")),
                    "reciter_id": str(row.get("reciter_id", "")),
                    "surah": int(row.get("surah") or 0),
                    "ayah": int(row.get("ayah") or 0),
                    "duration_s": round(durations[i], 4),
                    "teacher_ids": teacher_ids,
                    "teacher_per": round(float(u_per), 5),
                    "inter_teacher_per": round(float(cpu["inter_teacher_per"][j]), 5),
                    "active_speech_ratio": round(float(cpu["active_speech_ratio"][j]), 4)
                    if "active_speech_ratio" in cpu else -1.0,
                    "word_cuts_ms": json.dumps(word_cuts, separators=(",", ":")),
                    **packed,
                }
    final = [r for r in out_rows if r is not None]
    stats = {"rows": len(final), "hours": round(sum(durations) / 3600.0, 4),
             "mean_per_full": round(corpus_per(per_pairs), 5) if per_pairs else None,
             "mean_per_phone": round(corpus_per(per_pairs, strip_word_boundary=True), 5) if per_pairs else None}
    return final, stats


def extract_ensemble_shard(ens, feature_extractor, src, dst, *, device, projectors=None,
                           timing_topk: int = v2x.DEFAULT_TIMING_TOPK, full_timing_fp16: bool = False,
                           extraction_config: dict[str, Any] | None = None,
                           skip_pseudo_labels: bool = True, only_uids: set[str] | None = None) -> dict[str, Any]:
    """`v2_teacher_extract.extract_shard_targets` for the ensemble: same streaming single-row
    groups, footer stats/config/UID list, atomic publish."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from v2_training_data import iter_shard_rows

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".parquet.tmp")
    rows, waves, seen, uids = [], [], set(), []
    seconds, hours, count, skipped, invalid_audio = 0.0, 0.0, 0, 0, 0
    writer = None

    def flush() -> None:
        nonlocal writer, hours, count
        packed, stats = run_ensemble_extraction_on_rows(ens, feature_extractor, rows, waves, device=device,
                                                        projectors=projectors, timing_topk=timing_topk,
                                                        full_timing_fp16=full_timing_fp16)
        if not packed:
            return
        table = pa.Table.from_pylist(packed)
        idx = table.schema.get_field_index("teacher_ids")
        table = table.set_column(idx, "teacher_ids", table.column("teacher_ids").cast(pa.list_(pa.int64())))
        if writer is None:
            writer = pq.ParquetWriter(tmp, table.schema, compression="zstd", compression_level=3,
                                      write_statistics=False, use_dictionary=False)
        writer.write_table(table, row_group_size=1)
        uids.extend(r["uid"] for r in packed)
        count += stats["rows"]
        hours += sum(len(w) for w in waves) / SR / 3600

    try:
        for row in iter_shard_rows(src):
            if row["uid"] in seen:
                raise ValueError("Duplicate corpus shard UID")
            seen.add(row["uid"])
            if only_uids is not None and str(row["uid"]) not in only_uids:
                continue
            if skip_pseudo_labels and row.get("target_kind") == "acoustic_pseudo_label":
                skipped += 1
                continue
            if skip_pseudo_labels:
                v2x._normalize_ref_ids(row.get("ref_v3_ids"))  # validate before expensive inference
            wave = v2x.decode_audio_row(row)
            if wave is None or len(wave) < 0.2 * SR:
                invalid_audio += 1
                continue
            duration = len(wave) / SR
            v2x.build_duration_batches([duration])
            if rows and (seconds + duration > v2x.MAX_BATCH_SECONDS or len(rows) >= 128):
                flush()
                rows, waves, seconds = [], [], 0.0
            rows.append(row)
            waves.append(wave)
            seconds += duration
        if rows:
            flush()
        if writer is None:
            writer = pq.ParquetWriter(tmp, pa.schema([("uid", pa.string()), ("duration_s", pa.float64())]))
        stats = {"rows": count, "hours": hours, "skipped_pseudo_labels": skipped, "invalid_audio": invalid_audio}
        writer.add_key_value_metadata({"tilawa_stats": json.dumps(stats),
                                       "tilawa_config": json.dumps(extraction_config, sort_keys=True),
                                       "tilawa_uids": json.dumps(uids, separators=(",", ":"))})
        writer.close()
        writer = None
        os.replace(tmp, dst)
    finally:
        if writer is not None:
            writer.close()
        tmp.unlink(missing_ok=True)
    return {**stats, "path": str(dst), "size_mb": round(dst.stat().st_size / 1024**2, 2)}


def save_pca(out_dir: Path, projectors: dict[int, Any], info: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Write `pca_l<layer>.npz` + `pca.json` exactly as `v2_teacher_extract.fit_hidden_pca` does."""
    results: dict[str, Any] = {"frames_sampled": info["frames_sampled"], "hidden_dim": config["hidden_dim"],
                               "layers": {}, "config": config, "basis_sha256": {}}
    for layer, proj in projectors.items():
        npz = out_dir / f"pca_l{layer}.npz"
        proj.save_npz(npz.with_suffix(".tmp.npz"), layer_idx=layer, explained_ratio=info["explained"][layer])
        os.replace(npz.with_suffix(".tmp.npz"), npz)
        results["basis_sha256"][str(layer)] = hashlib.sha256(npz.read_bytes()).hexdigest()
        results["layers"][str(layer)] = {"path": str(npz), "explained_variance_ratio": info["explained"][layer]}
    (out_dir / "pca.json.tmp").write_text(json.dumps(results, sort_keys=True))
    os.replace(out_dir / "pca.json.tmp", out_dir / "pca.json")
    return results


def load_projectors(out_dir: Path, layers) -> tuple[dict[int, Any], dict[str, str]]:
    from v2_teacher_model import HiddenStateProjector

    projectors, sha = {}, {}
    for layer in layers:
        npz = out_dir / f"pca_l{layer}.npz"
        if not npz.exists():
            raise FileNotFoundError(f"Missing PCA basis {npz}; run fit_teacher1_pca first")
        projectors[layer] = HiddenStateProjector.load_npz(npz)
        sha[str(layer)] = hashlib.sha256(npz.read_bytes()).hexdigest()
    return projectors, sha


def load_ensemble(ckpt1: str, ckpt2: str, device, layers, *, w1: float, w2: float, temp1: float, temp2: float,
                  anchor: str = "teacher1"):
    from v3_teacher_ensemble import EnsembleTeacher, load_any_teacher

    t1, _ = load_any_teacher(ckpt1, device, distill_layers=tuple(layers) if anchor == "teacher1" else None)
    t2, _ = load_any_teacher(ckpt2, device, distill_layers=tuple(layers) if anchor == "teacher2" else None)
    return EnsembleTeacher(t1, t2, w1=w1, w2=w2, temp1=temp1, temp2=temp2, anchor=anchor).eval()


# ---------------------------------------------------------------------------
# Modal jobs
# ---------------------------------------------------------------------------

if modal is not None:
    _gpu_volumes = {"/data": data_vol, "/teacher": teacher_vol, "/cache": cache_vol}

    @app.function(gpu=["H100", "A100-80GB", "L40S"], cpu=8, memory=65536,
                  volumes={**_gpu_volumes, "/private": private_vol}, secrets=[hf_secret], timeout=4 * 60 * 60)
    def evaluate_checkpoint1(ckpt1: str, ckpt2: str, w1: float = DEFAULT_W1, w2: float = DEFAULT_W2,
                             manifest_path: str = v2t.DEFAULTS["manifest_path"], eval_max_per_split: int = 0,
                             report_name: str = "") -> dict[str, Any]:
        """Teacher 1, Teacher 2 and the calibrated ensemble on the allowed dev splits; writes the go/no-go report."""
        import torch
        from v3_pronun_bench import load_manifest

        data_vol.reload()
        teacher_vol.reload()
        device = torch.device("cuda")
        cfg = {**v2t.DEFAULTS, "manifest_path": manifest_path, "e1b_dev_pairs": 64,
               "eval_max_per_split": eval_max_per_split}
        ens = load_ensemble(ckpt1, ckpt2, device, (), w1=w1, w2=w2, temp1=1.0, temp2=1.0)
        split_items = {s: collect_split_items(ens, rows, cfg, device) for s, rows in load_checkpoint1_dev(cfg).items()}
        pronun = None
        if Path(PRONUN_DEV_MANIFEST).exists():
            raw_doc = json.loads(Path(PRONUN_DEV_MANIFEST).read_text(encoding="utf-8"))
            cases = load_manifest(Path(PRONUN_DEV_MANIFEST))
            if {c.split for c in cases} != {"dev"}:
                raise ValueError(f"{PRONUN_DEV_MANIFEST} holds non-dev cases")
            case_spans_ms = {
                row["id"]: row["renderMeta"]["editSpanMs"]
                for row in raw_doc.get("cases", [])
                if isinstance(row.get("renderMeta"), dict) and row["renderMeta"].get("editSpanMs")
            }
            root = Path(PRONUN_DEV_MANIFEST).parent
            waves = [v2x.decode_audio_row({"audio_path": str(root / c.audio)}) for c in cases]
            pronun = (cases, dict(zip([c.id for c in cases], ensemble_pronun_outputs(ens, waves, device))), case_spans_ms)
        report = checkpoint1_report(split_items, w1=w1, w2=w2, pronun=pronun)
        report.update(ckpt1=ckpt1, ckpt2=ckpt2, splits={s: len(v) for s, v in split_items.items()})
        name = report_name or f"{Path(ckpt1).parent.name}+{Path(ckpt2).parent.name}"
        out = Path("/teacher/checkpoint1") / f"{name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        teacher_vol.commit()
        print(json.dumps({"report": str(out), "temperatures": report["temperatures"], "gates": report["gates"]}, indent=2))
        return report

    @app.function(gpu=["H100", "L40S", "A100-80GB"], cpu=8, memory=32768, volumes=_gpu_volumes,
                  secrets=[hf_secret], timeout=2 * 60 * 60)
    def fit_teacher1_pca(ckpt1: str, tag: str, hidden_layers: str = DEFAULT_HIDDEN_LAYERS,
                         hidden_dim: int = DEFAULT_HIDDEN_DIM, pca_frames: int = v2x.DEFAULT_PCA_FRAMES,
                         shards_root: str = "/data/manifests/corpus-v2.json", seed: int = 42,
                         overwrite: bool = False) -> dict[str, Any]:
        """PCA basis on Teacher 1's hidden states (the ensemble keeps Teacher 1's hidden KD targets)."""
        import torch
        from v3_teacher_ensemble import feature_extractor_for, load_any_teacher

        data_vol.reload()
        teacher_vol.reload()
        v2x._corpus_shards.cache_clear()
        layers = v2x.parse_layer_list(hidden_layers)
        out_dir = Path(f"/data/teacher-targets/{tag}")
        out_dir.mkdir(parents=True, exist_ok=True)
        if hidden_dim <= 0:
            return {"tag": tag, "hidden_dim": 0, "skipped_pca": True, "layers": list(layers)}
        config = {"ckpt": v2x.checkpoint_identity(ckpt1), "layers": list(layers), "hidden_dim": hidden_dim,
                  "pca_frames": pca_frames, "seed": seed, "shards_root": shards_root}
        prior = v2x.reusable_pca(out_dir, config, overwrite=overwrite)
        if prior is not None:
            return prior
        device = torch.device("cuda")
        t1, _ = load_any_teacher(ckpt1, device, distill_layers=layers)
        projectors, info = v2x.fit_pca_on_shards(t1, feature_extractor_for(t1), shards_root, device=device,
                                                 layers=layers, hidden_dim=hidden_dim, pca_frames=pca_frames, seed=seed)
        results = {"tag": tag, **save_pca(out_dir, projectors, info, config)}
        data_vol.commit()
        return results

    @app.cls(gpu=["H100", "L40S", "A100-80GB"], cpu=8, memory=49152, volumes=_gpu_volumes, secrets=[hf_secret],
             timeout=3 * 60 * 60, max_containers=16)
    class EnsembleExtractorWorker:
        ckpt1: str = modal.parameter()
        ckpt2: str = modal.parameter()
        tag: str = modal.parameter()
        hidden_layers: str = modal.parameter(default=DEFAULT_HIDDEN_LAYERS)
        hidden_dim: int = modal.parameter(default=DEFAULT_HIDDEN_DIM)
        timing_topk: int = modal.parameter(default=v2x.DEFAULT_TIMING_TOPK)
        full_timing_fp16: bool = modal.parameter(default=False)
        weights: str = modal.parameter(default=f"{DEFAULT_W1},{DEFAULT_W2}")
        temps: str = modal.parameter(default="1.0,1.0")
        anchor: str = modal.parameter(default="teacher1")
        artifact_key: str = modal.parameter(default="")

        @modal.enter()
        def load(self):
            import torch
            from v3_teacher_ensemble import WaveFeatureExtractor

            data_vol.reload()
            teacher_vol.reload()
            self.device = torch.device("cuda")
            layers = v2x.parse_layer_list(self.hidden_layers)
            w1, w2 = (float(x) for x in self.weights.split(","))
            temp1, temp2 = (float(x) for x in self.temps.split(","))
            self.ens = load_ensemble(self.ckpt1, self.ckpt2, self.device, layers, w1=w1, w2=w2, temp1=temp1, temp2=temp2,
                                     anchor=self.anchor)
            self.fe = WaveFeatureExtractor(normalize=False)
            self.projectors, pca_sha = ({}, {}) if self.hidden_dim <= 0 else load_projectors(
                Path(f"/data/teacher-targets/{self.tag}"), layers)
            self.extraction_config = {
                "version": 3, "ensemble": True, "anchor": self.anchor, "ckpt1": v2x.checkpoint_identity(self.ckpt1),
                "ckpt2": v2x.checkpoint_identity(self.ckpt2), "weights": [w1, w2], "temperatures": [temp1, temp2],
                "layers": list(layers), "hidden_dim": self.hidden_dim, "timing_topk": self.timing_topk,
                "full_timing_fp16": self.full_timing_fp16, "skip_pseudo_labels": True, "pca_sha256": pca_sha}

        @modal.method()
        def extract_shard(self, rel_shard: str, shards_root: str, overwrite: bool = False) -> dict[str, Any]:
            data_vol.reload()
            dst = Path(f"/data/teacher-targets/{self.tag}") / Path(rel_shard).with_suffix(".parquet")
            if dst.exists() and not overwrite:
                return {"shard": rel_shard, "skipped": True, **v2x.resume_shard_stats(dst, self.extraction_config)}
            t0 = time.time()
            stats = extract_ensemble_shard(self.ens, self.fe, Path(shards_root) / rel_shard, dst, device=self.device,
                                           projectors=self.projectors or None, timing_topk=self.timing_topk,
                                           full_timing_fp16=self.full_timing_fp16,
                                           extraction_config=self.extraction_config)
            data_vol.commit()
            return {"shard": rel_shard, "elapsed_s": round(time.time() - t0, 1), **stats}

    @app.function(volumes={"/data": data_vol, "/teacher": teacher_vol}, cpu=4, memory=16384, timeout=12 * 60 * 60)
    def extract_all(ckpt1: str, ckpt2: str, tag: str = DEFAULT_TAG, hidden_layers: str = DEFAULT_HIDDEN_LAYERS,
                    hidden_dim: int = DEFAULT_HIDDEN_DIM, w1: float = DEFAULT_W1, w2: float = DEFAULT_W2,
                    temp1: float = 1.0, temp2: float = 1.0, pca_frames: int = v2x.DEFAULT_PCA_FRAMES,
                    timing_topk: int = v2x.DEFAULT_TIMING_TOPK, full_timing_fp16: bool = False,
                    shards_root: str = "/data/manifests/corpus-v2.json", limit: int = 0,
                    overwrite: bool = False, anchor: str = "teacher1") -> dict[str, Any]:
        """Anchor-teacher PCA, then both teachers on every shard in parallel, then manifest + `uid_index.sqlite3`.
        Pass the temperatures `evaluate_checkpoint1` fitted."""
        data_vol.reload()
        teacher_vol.reload()
        v2x._corpus_shards.cache_clear()
        shards = v2x.discover_shards(shards_root)[: limit or None]
        if not shards:
            raise RuntimeError(f"No shards under {shards_root}")
        pca_ckpt = ckpt2 if anchor == "teacher2" else ckpt1
        pca_info = fit_teacher1_pca.remote(ckpt1=pca_ckpt, tag=tag, hidden_layers=hidden_layers, hidden_dim=hidden_dim,
                                           pca_frames=pca_frames, shards_root=shards_root, overwrite=overwrite)
        print(json.dumps({"event": "pca_ready", **pca_info}), flush=True)
        worker = EnsembleExtractorWorker(
            ckpt1=ckpt1, ckpt2=ckpt2, tag=tag, hidden_layers=hidden_layers, hidden_dim=hidden_dim,
            timing_topk=timing_topk, full_timing_fp16=full_timing_fp16, weights=f"{w1},{w2}", temps=f"{temp1},{temp2}",
            anchor=anchor,
            # Warm workers must reload weights/bases after an overwrite.
            artifact_key=hashlib.sha256(json.dumps({"anchor": anchor, "ckpt1": v2x.checkpoint_identity(ckpt1),
                                                    "ckpt2": v2x.checkpoint_identity(ckpt2), "pca": pca_info},
                                                   sort_keys=True).encode()).hexdigest())
        root = str(v2x.corpus_shards_root(shards_root))
        results = []
        for res in worker.extract_shard.starmap([(s, root, overwrite) for s in shards], return_exceptions=True,
                                                wrap_returned_exceptions=False, order_outputs=False):
            rec = res if isinstance(res, dict) else {"error": repr(res)}
            print(json.dumps(rec), flush=True)
            results.append(rec)
        data_vol.reload()
        manifest = v2x.write_targets_manifest(
            f"/data/teacher-targets/{tag}", results, tag=tag, ensemble=True, anchor=anchor, ckpt1=ckpt1, ckpt2=ckpt2,
            weights=[w1, w2], temperatures=[temp1, temp2], hidden_layers=list(v2x.parse_layer_list(hidden_layers)),
            hidden_dim=hidden_dim, timing_topk=timing_topk, full_timing_fp16=full_timing_fp16, pca=pca_info)
        data_vol.commit()
        if manifest["shards_failed"]:
            raise RuntimeError(f"Ensemble extraction failed for {manifest['shards_failed']} shards")
        return manifest

    @app.function(gpu=["H100", "A100-80GB", "L40S"], cpu=8, memory=49152, volumes=_gpu_volumes,
                  secrets=[hf_secret], timeout=2 * 60 * 60)
    def extract_learner_shards(
        ckpt1: str,
        ckpt2: str,
        manifest_path: str = "/data/manifests/corpus-v2.json",
        base_targets_dir: str = "/data/teacher-targets/v3-ens-t2",
        out_dir: str = "/data/teacher-targets/v3-ens-t2-learners",
        learner_sources: str = ",".join(v2x.DEFAULT_LEARNER_SOURCES),
        hidden_layers: str = "24,48",
        hidden_dim: int = 256,
        w1: float = 0.45,
        w2: float = 0.55,
        temp1: float = 1.4123,
        temp2: float = 1.5451,
        anchor: str = "teacher2",
        timing_topk: int = v2x.DEFAULT_TIMING_TOPK,
        full_timing_fp16: bool = False,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Extract v3 ensemble as-said targets for Stage 2 learner adaptation (`stage=learner_adapt`)."""
        import torch
        from v3_teacher_ensemble import WaveFeatureExtractor

        base, out = Path(base_targets_dir).resolve(), Path(out_dir).resolve()
        if out == base or base in out.parents:
            raise ValueError("out_dir must be separate from base_targets_dir")
        data_vol.reload()
        teacher_vol.reload()
        v2x._corpus_shards.cache_clear()
        sources = tuple(s.strip() for s in learner_sources.split(",") if s.strip())
        layers = v2x.parse_layer_list(hidden_layers)
        projectors, pca_sha = ({}, {}) if hidden_dim <= 0 else load_projectors(base, layers)
        pca = json.loads((base / "pca.json").read_text()) if (base / "pca.json").exists() else {}
        config = {
            "version": 3, "ensemble": True, "anchor": anchor,
            "ckpt1": v2x.checkpoint_identity(ckpt1), "ckpt2": v2x.checkpoint_identity(ckpt2),
            "weights": [w1, w2], "temperatures": [temp1, temp2], "layers": list(layers),
            "hidden_dim": hidden_dim, "timing_topk": timing_topk, "full_timing_fp16": full_timing_fp16,
            "skip_pseudo_labels": False, "pseudo_label_targets": "teacher_greedy_as_said",
            "learner_sources": sorted(sources), "pca_sha256": pca_sha,
        }
        plan = v2x.learner_shard_uids(manifest_path, sources)
        if not plan:
            raise RuntimeError(f"No learner rows for {sorted(sources)} in {manifest_path}")
        device = torch.device("cuda")
        ens = load_ensemble(ckpt1, ckpt2, device, layers, w1=w1, w2=w2, temp1=temp1, temp2=temp2, anchor=anchor)
        fe = WaveFeatureExtractor(normalize=False)
        root = v2x.corpus_shards_root(manifest_path)
        results = []
        for rel, uids in plan.items():
            dst = out / Path(rel).with_suffix(".parquet")
            if dst.exists() and not overwrite:
                results.append({"shard": rel, "skipped": True, **v2x.resume_shard_stats(dst, config)})
                continue
            t0 = time.time()
            stats = extract_ensemble_shard(
                ens, fe, root / rel, dst, device=device, projectors=projectors or None,
                timing_topk=timing_topk, full_timing_fp16=full_timing_fp16, extraction_config=config,
                skip_pseudo_labels=False, only_uids=uids,
            )
            results.append({"shard": rel, "elapsed_s": round(time.time() - t0, 1), **stats})
            print(json.dumps(results[-1]), flush=True)
        manifest = v2x.write_targets_manifest(
            out, results, ensemble=True, anchor=anchor, ckpt1=ckpt1, ckpt2=ckpt2, weights=[w1, w2],
            temperatures=[temp1, temp2], base_targets_dir=str(base), learner_sources=sorted(sources),
            pseudo_label_targets="teacher_greedy_as_said", hidden_layers=list(layers),
            hidden_dim=hidden_dim, timing_topk=timing_topk, full_timing_fp16=full_timing_fp16, pca=pca,
        )
        data_vol.commit()
        return manifest


# ---------------------------------------------------------------------------
# Dry run and local CPU smoke
# ---------------------------------------------------------------------------

def _print_dry_run() -> None:
    from v2_teacher_model import estimate_storage_budget
    from v3_teacher_ensemble import APACHE_BACKBONES

    layers = v2x.parse_layer_list(DEFAULT_HIDDEN_LAYERS)
    print(json.dumps({
        "mode": "dry-run",
        "app": "tilawa-v3-ensemble-extract",
        "teacher1": "facebook/w2v-bert-2.0 (MIT) SuperTeacherModel",
        "teacher2_allowlist": APACHE_BACKBONES,
        "ensemble": {"w1": DEFAULT_W1, "w2": DEFAULT_W2,
                     "t2_alignment": "spike-anchored monotone map onto Teacher 1's grid (banded match of greedy "
                                     "CTC spikes; 20 ms heads on the same lag curve)",
                     "ctc_timing": "log_softmax(w1 * lp1 / T1 + w2 * lp2 / T2)",
                     "aux_heads": "weighted probability average", "hidden_kd": "Teacher 1 L12 + L24, PCA"},
        "checkpoint1": {"splits": list(CHECKPOINT1_SPLITS) + [f"{PRONUN_DEV} (if built)"],
                        "calibration_splits": list(CALIBRATION_SPLITS),
                        "gates": {k: f"{op} {bar}" for k, (op, bar) in GATES.items()},
                        "pronun_bench_gates": "inter1Honesty >= 0.97; AUC > 0.90 shadda/tafkheem/ghunna/qalqalah"},
        "out_dir": f"tilawa-v2-data:/teacher-targets/{DEFAULT_TAG}/",
        "extra_columns": ["inter_teacher_per", "active_speech_ratio"],
        "storage_5000h": estimate_storage_budget(5000.0, num_hidden_layers_exported=len(layers),
                                                 hidden_dim=DEFAULT_HIDDEN_DIM, include_speech_state=True),
    }, indent=2))


def run_local_smoke(work: Path) -> dict[str, Any]:
    """Tiny Teacher 1 + tiny Teacher 2 checkpoints -> `load_any_teacher` -> Teacher 1 PCA -> ensemble Parquet shard ->
    manifest + UID index -> student-side unpack; then Checkpoint 1 on synthetic dev audio."""
    import io

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf
    import torch
    from transformers import Wav2Vec2BertConfig
    from v2_teacher_model import SuperTeacherConfig, SuperTeacherModel, unpack_teacher_targets
    from v2_training_data import TeacherTargetIndex, parquet_row
    from v3_teacher_ensemble import (Wav2Vec2SuperTeacher, Wav2Vec2TeacherConfig, WaveFeatureExtractor,
                                     feature_extractor_for, tiny_wav2vec2_config)

    torch.manual_seed(0)
    device = torch.device("cpu")
    layers = (2, 4)
    t1 = SuperTeacherModel.from_backbone_config(
        Wav2Vec2BertConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, intermediate_size=128,
                           conv_depthwise_kernel_size=7, feature_projection_input_dim=160),
        SuperTeacherConfig(distill_layers=layers))
    t2 = Wav2Vec2SuperTeacher.from_backbone_config(tiny_wav2vec2_config(), Wav2Vec2TeacherConfig(distill_layers=layers))
    ckpt1, ckpt2 = work / "t1.pt", work / "t2.pt"
    torch.save({"model": t1.state_dict(), "model_config": t1.config.to_dict(), "cfg": {"tiny_backbone": True}}, ckpt1)
    torch.save({"model": t2.state_dict(), "model_config": t2.config.to_dict(), "cfg": {"tiny_backbone": True}}, ckpt2)
    ens = load_ensemble(str(ckpt1), str(ckpt2), device, layers, w1=DEFAULT_W1, w2=DEFAULT_W2, temp1=1.0, temp2=1.0)

    rng = np.random.default_rng(0)
    ref_ids = [3, 32, 13, 25, 32, 1, 24, 34, 27, 32]
    rows = []
    for i, dur in enumerate((1.5, 2.1, 0.9)):
        buf = io.BytesIO()
        sf.write(buf, (rng.standard_normal(int(dur * SR)) * 0.1).astype(np.float32), SR, format="WAV")
        rows.append({"uid": f"smoke-{i}", "bucket": "clean_mushaf", "source": "smoke", "surah": 1, "ayah": 1,
                     "ref_v3_ids": ref_ids, "duration_s": dur, "audio": buf.getvalue()})
    shards = work / "shards"
    (shards / "clean_mushaf").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), shards / "clean_mushaf/smoke-000.parquet")

    out_dir = work / "teacher-targets" / DEFAULT_TAG
    out_dir.mkdir(parents=True)
    t1_model = ens.teacher1
    projectors, info = v2x.fit_pca_on_shards(t1_model, feature_extractor_for(t1_model), shards, device=device,
                                             layers=layers, hidden_dim=16, pca_frames=10_000)
    pca = save_pca(out_dir, projectors, info, {"layers": list(layers), "hidden_dim": 16})
    projectors, pca_sha = load_projectors(out_dir, layers)
    config = {"version": 3, "ensemble": True, "layers": list(layers), "hidden_dim": 16, "pca_sha256": pca_sha}
    results = []
    for rel in v2x.discover_shards(shards):
        stats = extract_ensemble_shard(ens, WaveFeatureExtractor(normalize=False), shards / rel,
                                       out_dir / Path(rel).with_suffix(".parquet"), device=device,
                                       projectors=projectors, extraction_config=config)
        results.append({"shard": rel, **stats})
    manifest = v2x.write_targets_manifest(out_dir, results, tag=DEFAULT_TAG, ensemble=True, pca=pca)

    index = TeacherTargetIndex(out_dir)
    rec = parquet_row(*index["smoke-1"])
    unpacked = unpack_teacher_targets(rec)

    _, dev = v2t.make_synthetic_smoke_entries(n_train=0, n_dev=4)
    items = {"gold-dev": collect_split_items(ens, dev["gold-dev"], {**v2t.DEFAULTS}, device, synthetic=True)}
    report = checkpoint1_report(items)
    return {
        "mode": "local-smoke",
        "teachers": [type(ens.teacher1).__name__, type(ens.teacher2).__name__],
        "manifest": {k: manifest[k] for k in ("schema", "shards_succeeded", "total_rows")},
        "uid_index_rows": len(index),
        "columns": sorted(rec),
        "inter_teacher_per": rec["inter_teacher_per"],
        "active_speech_ratio": rec["active_speech_ratio"],
        "word_cuts_ms": json.loads(rec["word_cuts_ms"]),
        "log_probs_shape": list(unpacked["log_probs_40ms"].shape),
        "hidden_shapes": {str(k): list(v.shape) for k, v in unpacked["hidden_40ms"].items()},
        "timing_ids_shape": list(unpacked["timing_ids_20ms"].shape),
        "speech_state_shape": list(unpacked["speech_state_p_20ms"].shape),
        "checkpoint1": {"temperatures": report["temperatures"], "gates": report["gates"],
                        "ensemble_gold_dev": report["systems"]["ensemble"]["gold-dev"],
                        "alignment": report["alignment"]},
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Tilawa v3 two-teacher ensemble: Checkpoint 1 + target extraction")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        _print_dry_run()
    elif args.local_smoke:
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(run_local_smoke(Path(tmp)), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    _cli()
