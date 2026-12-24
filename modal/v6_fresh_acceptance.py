"""Fresh Untouched Clean-Room Acceptance Evaluation:
exact shipped Tilawa v5 (@tilawa/core 2.5.1, Full & Lite) vs clean-room Tilawa v6 (Full & Lite).

Evaluates ONLY genuinely untouched holdouts NEVER opened prior to freezing gate-m1-v3b:
  1. `gold-per-v1`   (233 audited real phone/laptop/studio clips; common-base PER + clean warnings)
  2. `zaibihassan`   (99 clean full-surah studio recordings across 15 holdout reciters, 336.9 clean min)
  3. `qud-alignment` (11 continuous clean recordings including studio/prayer/noisy, 197.5 clean min)
  4. `qud-mistakes`  (fresh deterministic memorization mistakes & paired clean controls spliced strictly
                      from human-audited word timestamps in QUD-Technologies/quran-alignment-benchmark)

NEVER runs or compares against any external/competitor model.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
import time
from typing import Any
import wave

import modal

ROOT = Path(__file__).resolve().parent.parent
PNPM = "pnpm@10.18.0"
FILTER = "--filter @tilawa/core... --filter @tilawa/sdk..."
MANIFESTS = [
    "package.json",
    "pnpm-lock.yaml",
    "pnpm-workspace.yaml",
    "packages/core/package.json",
    "packages/sdk/package.json",
    "packages/sample/package.json",
    "packages/probe/package.json",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "ca-certificates", "git")
    .pip_install("pyarrow", "numpy")
    .run_commands(
        "curl -fsSL https://deb.nodesource.com/setup_22.x | bash -",
        "apt-get install -y nodejs",
        f"corepack enable && corepack prepare {PNPM} --activate",
    )
)
for m in MANIFESTS:
    if (ROOT / m).is_file():
        image = image.add_local_file(ROOT / m, f"/app/{m}", copy=True)
image = image.add_local_file(ROOT / "packages/tilawa-core/package.json", "/app/packages/tilawa-core/package.json", copy=True)
image = image.add_local_file(ROOT / "packages/tilawa-core/package-lock.json", "/app/packages/tilawa-core/package-lock.json", copy=True)
image = image.run_commands(
    f"cd /app && CI=1 pnpm install --frozen-lockfile {FILTER}",
    "cd /app/packages/tilawa-core && npm ci --ignore-scripts",
)
image = image.add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/app/tools/bench_v2_blocklist.json", copy=True)

app = modal.App("tilawa-v6-fresh-acceptance", image=image)
private_vol = modal.Volume.from_name("tilawa-private-eval")
student_vol = modal.Volume.from_name("tilawa-student")
lab_vol = modal.Volume.from_name("tilawa-lab")
cache_vol = modal.Volume.from_name("tilawa-hf-cache")

QUD_REV = "76c3d804"


def _pack_repo(root: Path, variant: int = 45) -> bytes:
    buf = io.BytesIO()
    keep_ref = f"ref-v6-{variant}.json"
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for prefix in ("packages/core", "packages/sdk", "packages/tilawa-core", "tools/v6_eval_fresh_acceptance.mjs"):
            p = root / prefix
            if p.is_file():
                t.add(p, arcname=prefix)
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file() and "node_modules" not in f.parts and ".git" not in f.parts:
                        rel = str(f.relative_to(root))
                        if rel.endswith((".ts", ".js", ".mjs", ".json")):
                            if "packages/core/assets/ref-" in rel and not rel.endswith(keep_ref):
                                continue
                            t.add(f, arcname=rel)
    return buf.getvalue()


def _fold_common_base(seq: str) -> str:
    """Fair shared base-phoneme alphabet for v5 vs v6 PER (exact tools/v6_inventory.py symbols: ŋ/ɱ, Q/T/B/J/D, ɫ/ʀ, v5 ں/~)."""
    trans = {
        "ā": "A", "ī": "I", "ū": "U",
        "ɫ": "ل", "ʀ": "ر",
        "ŋ": "ن", "ñ": "ن", "ɱ": "م",
        "ں": "ن",
        "Q": "ق", "T": "ط", "B": "ب", "J": "ج", "D": "د",
        "ǫ": "ق", "ƫ": "ط", "ɓ": "ب", "ɟ": "ج", "ɗ": "د",
    }
    drop = {"|", "§", "~", " ", "\n", "\t", "ْ", "ّ", "ـ"}
    out = []
    for ch in seq:
        if ch in drop:
            continue
        out.append(trans.get(ch, ch))
    return "".join(out)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def _load_gold_jobs() -> list[dict[str, Any]]:
    base = Path("/private/phase5-inputs/gold-per-v1")
    doc = json.loads((base / "manifest.json").read_text("utf-8"))
    out = []
    for it in doc["items"]:
        ref_str = it.get("asSaid") or (it.get("refV3") or {}).get("canonical") or ""
        out.append({
            "id": it["id"],
            "mode": "free",
            "passage": None,
            "device": it.get("device", "unknown"),
            "durationS": float(it.get("durationS", 0.0)),
            "asSaid": ref_str,
            "audioPath": str(base / it["audio"]),
        })
    return out


def _load_zaib_jobs() -> list[dict[str, Any]]:
    base = Path("/private/phase5-inputs/zaibihassan")
    doc = json.loads((base / "manifest.json").read_text("utf-8"))
    return [
        {
            "id": it["id"],
            "reciter": it.get("reciter", "unknown"),
            "mode": "free",
            "passage": None,
            "durationS": float(it.get("durationS", 0.0)),
            "audioPath": str(base / it["audio"]),
        }
        for it in doc["items"]
    ]


def _load_qud_jobs() -> list[dict[str, Any]]:
    base = Path("/private/phase5-inputs/qud-alignment")
    doc = json.loads((base / "manifest.json").read_text("utf-8"))
    return [
        {
            "id": it["id"],
            "reciter": it.get("reciter", "unknown"),
            "device": it.get("device", "studio"),
            "mode": "free",
            "passage": None,
            "durationS": float(it.get("durationS", 0.0)),
            "audioPath": str(base / it["audio"]),
        }
        for it in doc["items"]
    ]


def _read_pcm16(wav_path: Path):
    import numpy as np
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    return np.frombuffer(raw, dtype=np.int16).copy(), sr


def _write_pcm16(wav_path: Path, samples, sr: int = 16000) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.astype("<i2").tobytes())


def _xfade_concat(chunks: list, fade_samples: int = 160):
    import numpy as np
    parts = [c.astype(np.float32) for c in chunks if len(c) > 0]
    if not parts:
        return np.zeros(0, dtype=np.int16)
    out = parts[0]
    for nxt in parts[1:]:
        f = min(fade_samples, len(out) // 2, len(nxt) // 2)
        if f > 4:
            ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
            mid = out[-f:] * (1.0 - ramp) + nxt[:f] * ramp
            out = np.concatenate([out[:-f], mid, nxt[f:]])
        else:
            out = np.concatenate([out, nxt])
    return np.clip(np.round(out), -32768, 32767).astype(np.int16)


def _build_qud_mistakes_jobs(out_dir: Path) -> list[dict[str, Any]]:
    """Build fresh deterministic memorization trials strictly from human-audited QUD word timestamps."""
    import pyarrow.parquet as pq

    qud_base = Path("/private/phase5-inputs/qud-alignment")
    qud_man = json.loads((qud_base / "manifest.json").read_text("utf-8"))
    id_to_item = {it["id"]: it for it in qud_man["items"]}

    pq_candidates = list(Path("/cache/hf/hub").glob("datasets--QUD-Technologies--quran-alignment-benchmark/snapshots/*/v1/test-*.parquet"))
    if not pq_candidates:
        return []
    pf = pq.ParquetFile(pq_candidates[0])
    meta_cols = [c for c in pf.schema_arrow.names if c != "audio"]
    rows = pf.read(columns=meta_cols).to_pylist()

    jobs: list[dict[str, Any]] = []
    # Deterministically extract up to 4 clean non-overlapping 14..22-word contiguous passages per studio/prayer QUD recording
    for r in rows:
        rid = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(r["id"])).strip("-")
        if rid not in id_to_item:
            continue
        it = id_to_item[rid]
        if it.get("device") == "noisy":
            continue
        wav_path = qud_base / it["audio"]
        if not wav_path.is_file():
            continue
        truth = r.get("truth")
        if isinstance(truth, str):
            truth = json.loads(truth)
        words_raw = truth.get("words", []) if isinstance(truth, dict) else (truth or [])
        parsed = []
        for w in words_raw:
            if not isinstance(w, dict):
                continue
            ref_str = w.get("word") or w.get("ref") or w.get("location")
            if isinstance(ref_str, str) and re.fullmatch(r"\d+:\d+:\d+", ref_str):
                s, a, wi = (int(x) for x in ref_str.split(":"))
            elif all(k in w for k in ("surah", "ayah", "word")):
                s, a, wi = int(w["surah"]), int(w["ayah"]), int(w["word"])
            else:
                continue
            st = float(w.get("start_s", w.get("start", 0.0)))
            en = float(w.get("end_s", w.get("end", 0.0)))
            if en > st + 0.08:
                parsed.append({"s": s, "a": a, "w": wi, "st": st, "en": en, "key": f"{s}:{a}:{wi}"})
        if len(parsed) < 40:
            continue

        # Find contiguous runs of consecutive ayah words in the same surah with no huge pauses or repeats
        runs: list[list[dict[str, Any]]] = []
        cur: list[dict[str, Any]] = []
        for w in parsed:
            if not cur:
                cur = [w]
            else:
                p = cur[-1]
                same_s = w["s"] == p["s"]
                next_ok = (w["a"] == p["a"] and w["w"] == p["w"] + 1) or (w["a"] == p["a"] + 1 and w["w"] == 1)
                gap_ok = 0.0 <= (w["st"] - p["en"]) <= 2.5
                if same_s and next_ok and gap_ok:
                    cur.append(w)
                else:
                    if len(cur) >= 16:
                        runs.append(cur)
                    cur = [w]
        if len(cur) >= 16:
            runs.append(cur)
        if not runs:
            continue

        pcm, sr = _read_pcm16(wav_path)
        n_pcm = len(pcm)
        # Collect donor words (0.35s..0.90s duration) from the SAME recording for realistic same-speaker wrong/added splices
        donors = [w for w in parsed if 0.38 <= (w["en"] - w["st"]) <= 0.85]
        if len(donors) < 10:
            continue

        selected_passages = 0
        for run in runs:
            if selected_passages >= 4:
                break
            # Group run into complete whole ayahs (`w == 1` to last word before next ayah's `w == 1`)
            ayah_starts = [i for i, x in enumerate(run) if x["w"] == 1]
            if len(ayah_starts) < 2:
                continue
            ayah_blocks = []
            for k in range(len(ayah_starts) - 1):
                blk = run[ayah_starts[k] : ayah_starts[k + 1]]
                if blk and len({x["a"] for x in blk}) == 1:
                    ayah_blocks.append(blk)
            idx_a = 0
            while idx_a < len(ayah_blocks) and selected_passages < 4:
                win = list(ayah_blocks[idx_a])
                end_a = idx_a
                while len(win) < 16 and end_a + 1 < len(ayah_blocks) and ayah_blocks[end_a + 1][0]["a"] == ayah_blocks[end_a][0]["a"] + 1:
                    end_a += 1
                    win.extend(ayah_blocks[end_a])
                idx_a = end_a + 1
                if len(win) < 14 or len(win) > 45:
                    continue
                surah = win[0]["s"]
                from_ayah = win[0]["a"]
                to_ayah = win[-1]["a"]
                passage = {"surah": surah, "fromAyah": from_ayah, "toAyah": to_ayah}
                t0 = max(0, int((win[0]["st"] - 0.15) * sr))
                t1 = min(n_pcm, int((win[-1]["en"] + 0.15) * sr))
                if t1 - t0 < sr * 4:
                    continue

                pid = f"qudm-{rid}-p{selected_passages:02d}"
                # Target interior word at middle of window (well after lock!) and donor from distant ayah
                tgt_idx = max(6, len(win) // 2)
                if tgt_idx + 3 >= len(win):
                    continue
                tgt = win[tgt_idx]
                donor = None
                for d in donors:
                    if abs(d["a"] - tgt["a"]) >= 3 and d["key"] != tgt["key"]:
                        donor = d
                        break
                if donor is None:
                    continue

                # 1. Clean control
                w_clean = out_dir / f"{pid}__clean.wav"
                _write_pcm16(w_clean, pcm[t0:t1], sr)
                jobs.append({
                    "id": f"{pid}__clean",
                    "pairId": pid,
                    "arm": "clean_control",
                    "expectedClass": None,
                    "targetKey": None,
                    "speaker": rid,
                    "mode": "memorization",
                    "passage": passage,
                    "audioPath": str(w_clean),
                })

                # 2. Omitted word
                cut_l = int(tgt["st"] * sr)
                cut_r = int(tgt["en"] * sr)
                w_om = out_dir / f"{pid}__omitted.wav"
                _write_pcm16(w_om, _xfade_concat([pcm[t0:cut_l], pcm[cut_r:t1]]), sr)
                jobs.append({
                    "id": f"{pid}__omitted",
                    "pairId": pid,
                    "arm": "omitted_word",
                    "expectedClass": "omitted_word",
                    "targetKey": tgt["key"],
                    "speaker": rid,
                    "mode": "memorization",
                    "passage": passage,
                    "audioPath": str(w_om),
                })

                # 3. Wrong word (replace target with distant real word from same speaker)
                d_l = int(donor["st"] * sr)
                d_r = int(donor["en"] * sr)
                w_ww = out_dir / f"{pid}__wrong.wav"
                _write_pcm16(w_ww, _xfade_concat([pcm[t0:cut_l], pcm[d_l:d_r], pcm[cut_r:t1]]), sr)
                jobs.append({
                    "id": f"{pid}__wrong",
                    "pairId": pid,
                    "arm": "wrong_word",
                    "expectedClass": "wrong_word",
                    "targetKey": tgt["key"],
                    "speaker": rid,
                    "mode": "memorization",
                    "passage": passage,
                    "audioPath": str(w_ww),
                })

                # 4. Added word (insert distant real word before target)
                w_ad = out_dir / f"{pid}__added.wav"
                _write_pcm16(w_ad, _xfade_concat([pcm[t0:cut_l], pcm[d_l:d_r], pcm[cut_l:t1]]), sr)
                jobs.append({
                    "id": f"{pid}__added",
                    "pairId": pid,
                    "arm": "added_word",
                    "expectedClass": "added_word",
                    "targetKey": tgt["key"],
                    "speaker": rid,
                    "mode": "memorization",
                    "passage": passage,
                    "audioPath": str(w_ad),
                })

                # 5. Skipped passage (cut out 4 consecutive words starting at tgt_idx-1)
                sk_s = tgt_idx - 1
                sk_e = min(len(win) - 2, sk_s + 3)
                sk_l = int(win[sk_s]["st"] * sr)
                sk_r = int(win[sk_e]["en"] * sr)
                w_sp = out_dir / f"{pid}__skip4.wav"
                _write_pcm16(w_sp, _xfade_concat([pcm[t0:sk_l], pcm[sk_r:t1]]), sr)
                jobs.append({
                    "id": f"{pid}__skip4",
                    "pairId": pid,
                    "arm": "skipped_passage",
                    "expectedClass": "skipped_passage",
                    "targetKey": win[sk_s]["key"],
                    "speaker": rid,
                    "mode": "memorization",
                    "passage": passage,
                    "audioPath": str(w_sp),
                })

                selected_passages += 1
    return jobs


@app.function(
    cpu=2,
    memory=6144,
    volumes={
        "/private": private_vol.read_only(),
        "/student": student_vol.read_only(),
        "/lab": lab_vol.read_only(),
        "/cache": cache_vol.read_only(),
    },
    timeout=35 * 60,
    max_containers=48,
)
def run_fresh_shard(
    src_tar: bytes,
    engine: str,
    suite: str,
    model_dir: str,
    verifier: str,
    gate_json: str,
    shard: int,
    shards: int,
) -> dict[str, Any]:
    with tarfile.open(fileobj=io.BytesIO(src_tar), mode="r:gz") as t:
        t.extractall("/app", filter="data")
    subprocess.run(
        "cd /app && pnpm --filter @tilawa/core build && pnpm --filter @tilawa/sdk build && (cd /app/packages/tilawa-core && npm run build)",
        shell=True,
        check=True,
        capture_output=True,
    )

    if suite == "gold-per-v1":
        jobs = _load_gold_jobs()
    elif suite == "zaibihassan":
        jobs = _load_zaib_jobs()
    elif suite == "qud-alignment":
        jobs = _load_qud_jobs()
    elif suite == "qud-mistakes-v1":
        jobs = _build_qud_mistakes_jobs(Path("/tmp/qud_mistakes_wavs"))
    else:
        raise ValueError(f"Unknown suite {suite}")

    jp = f"/tmp/fresh_jobs_{suite}_{shard}.json"
    Path(jp).write_text(json.dumps(jobs), encoding="utf-8")
    out_p = f"/tmp/fresh_out_{engine}_{suite}_{shard}.json"
    cmd = [
        "node",
        "tools/v6_eval_fresh_acceptance.mjs",
        "--engine", engine,
        "--suite", suite,
        "--model-dir", model_dir,
        "--jobs-json", jp,
        "--shard", str(shard),
        "--shards", str(shards),
        "--out", out_p,
    ]
    if suite == "gold-per-v1":
        cmd.append("--record-evidence")
    if verifier:
        cmd += ["--verifier", verifier]
    if gate_json:
        cmd += ["--gate", gate_json]

    p = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"fresh shard {engine}/{suite}/{shard} failed:\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")
    res = json.loads(Path(out_p).read_text("utf-8"))
    if suite == "qud-mistakes-v1":
        res["jobs_meta"] = [{k: j[k] for k in ("id", "pairId", "arm", "expectedClass", "targetKey", "speaker")} for j in jobs]
    return res


@app.function(
    cpu=2,
    memory=4096,
    volumes={"/private": private_vol.read_only()},
    timeout=300,
)
def score_fresh_results(
    gold_reps: dict[str, list[dict[str, Any]]],
    zaib_reps: dict[str, list[dict[str, Any]]],
    qud_reps: dict[str, list[dict[str, Any]]],
    qudm_reps: dict[str, list[dict[str, Any]]],
    qudm_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    # 1. gold-per-v1 (PER + clean warnings, overall, phone-only, AND strict help-eval-disjoint subset!)
    gjobs = _load_gold_jobs()
    help_eval_ids: set[str] = set()
    he_man = Path("/private/help-v2/eval/manifest.json")
    if he_man.is_file():
        he_doc = json.loads(he_man.read_text("utf-8"))
        for it in (he_doc.get("items") or he_doc.get("clips") or []):
            cid = str(it.get("id") or it.get("clip_id") or "")
            if cid:
                help_eval_ids.add(cid)
    bl_p = Path("/app/tools/bench_v2_blocklist.json")
    if not bl_p.is_file():
        bl_p = ROOT / "tools/bench_v2_blocklist.json"
    if not bl_p.is_file():
        raise RuntimeError(f"Fail-closed: missing bench_v2_blocklist.json for gold-per-v1 strict_disjoint check at {bl_p}")
    bl_doc = json.loads(bl_p.read_text("utf-8"))
    for cid in (bl_doc.get("helpV1Eval", {}).get("clipIdsScored") or []):
        if cid:
            help_eval_ids.add(str(cid))
    gold_out: dict[str, Any] = {}
    for arm, reps in gold_reps.items():
        rmap = {r["id"]: r for r in reps}
        tot_ed, tot_ref, tot_w, tot_s, locks = 0, 0, 0, 0.0, 0
        disj_n, disj_ed, disj_ref, disj_w = 0, 0, 0, 0
        by_dev: dict[str, dict[str, Any]] = defaultdict(lambda: {"clips": 0, "ed": 0, "ref": 0, "warns": 0, "s": 0.0})
        by_cls = Counter()
        for j in gjobs:
            r = rmap[j["id"]]
            ref_b = _fold_common_base(j["asSaid"])
            hyp_b = _fold_common_base(r.get("decoded", ""))
            ed = _levenshtein(ref_b, hyp_b)
            tot_ed += ed
            tot_ref += len(ref_b)
            nw = len(r["warnings"])
            tot_w += nw
            if j["id"] not in help_eval_ids and not any(hid in j["id"] for hid in help_eval_ids if len(hid) >= 8):
                disj_n += 1
                disj_ed += ed
                disj_ref += len(ref_b)
                disj_w += nw
            for w in r["warnings"]:
                by_cls[w["errorClass"]] += 1
            tot_s += r["durationS"]
            if r["tracking"]["firstLockS"] is not None:
                locks += 1
            d = by_dev[j["device"]]
            d["clips"] += 1
            d["ed"] += ed
            d["ref"] += len(ref_b)
            d["warns"] += nw
            d["s"] += r["durationS"]
        gold_out[arm] = {
            "clips": len(gjobs),
            "minutes": round(tot_s / 60.0, 2),
            "common_base_per": round(tot_ed / max(1, tot_ref), 4),
            "clean_warnings": tot_w,
            "clean_fw_per_5min": round(tot_w * 300.0 / tot_s, 4) if tot_s else None,
            "strict_disjoint_clips": disj_n,
            "strict_disjoint_per": round(disj_ed / max(1, disj_ref), 4) if disj_n else None,
            "strict_disjoint_warnings": disj_w if disj_n else None,
            "warnings_by_class": dict(by_cls),
            "locked_clips": locks,
            "by_device": {
                k: {
                    "clips": v["clips"],
                    "common_base_per": round(v["ed"] / max(1, v["ref"]), 4),
                    "clean_warnings": v["warns"],
                }
                for k, v in sorted(by_dev.items())
            },
        }

    # 2. zaibihassan & 3. qud-alignment (continuous clean — report BOTH clean spoken minutes AND raw audio minutes!)
    def _score_continuous(jobs_list, reps_dict):
        out = {}
        for arm, reps in reps_dict.items():
            rmap = {r["id"]: r for r in reps}
            tot_w, tot_clean_s, tot_raw_s, big_jumps = 0, 0.0, 0.0, 0
            by_cls = Counter()
            locks, shares = [], []
            for j in jobs_list:
                r = rmap[j["id"]]
                tot_clean_s += float(j.get("durationS") or r["durationS"])
                tot_raw_s += r["durationS"]
                tot_w += len(r["warnings"])
                for w in r["warnings"]:
                    by_cls[w["errorClass"]] += 1
                tr = r["tracking"]
                if tr["firstLockS"] is not None:
                    locks.append(tr["firstLockS"])
                shares.append(tr["lockedShare"])
                big_jumps += tr["bigJumps"]
            locks.sort()
            shares.sort()
            out[arm] = {
                "recordings": len(jobs_list),
                "clean_minutes": round(tot_clean_s / 60.0, 2),
                "raw_minutes": round(tot_raw_s / 60.0, 2),
                "clean_warnings": tot_w,
                "clean_fw_per_5min": round(tot_w * 300.0 / tot_clean_s, 4) if tot_clean_s else None,
                "warnings_by_class": dict(by_cls),
                "recordings_locked": len(locks),
                "first_lock_median_s": locks[len(locks) // 2] if locks else None,
                "locked_share_median": shares[len(shares) // 2] if shares else None,
                "big_jumps_total": big_jumps,
            }
        return out

    zaib_out = _score_continuous(_load_zaib_jobs(), zaib_reps)
    qud_out = _score_continuous(_load_qud_jobs(), qud_reps)

    # 4. qud-mistakes-v1 (untouched memorization recall & clean-control precision)
    qudm_out: dict[str, Any] = {}
    for arm, reps in qudm_reps.items():
        rmap = {r["id"]: r for r in reps}
        by_arm = defaultdict(lambda: {"trials": 0, "caught_exact_class": 0, "caught_any_class": 0, "clean_fw_trials": 0, "total_warnings": 0, "live_confirmed": 0, "end_confirmed": 0})
        for m in qudm_meta:
            r = rmap.get(m["id"])
            if not r:
                continue
            st = by_arm[m["arm"]]
            st["trials"] += 1
            ws = r["warnings"]
            st["total_warnings"] += len(ws)
            st["live_confirmed"] += int(r.get("liveConfirmed", 0))
            st["end_confirmed"] += int(r.get("endConfirmed", 0))
            if m["arm"] == "clean_control":
                if len(ws) > 0:
                    st["clean_fw_trials"] += 1
            else:
                exp_cls = m["expectedClass"]
                tgt_key = m.get("targetKey") or ""
                tgt_parts = [int(x) for x in tgt_key.split(":")] if tgt_key.count(":") == 2 else None
                def _loc_match(w: dict[str, Any]) -> bool:
                    loc = w.get("location")
                    if not isinstance(loc, dict) or not tgt_parts:
                        return False
                    if int(loc.get("surah", -1)) != tgt_parts[0] or int(loc.get("ayah", -1)) != tgt_parts[1]:
                        return False
                    dw = abs(int(loc.get("word", -999)) - tgt_parts[2])
                    return dw <= (1 if exp_cls in ("added_word", "skipped_passage") else 0)
                if any(w["errorClass"] == exp_cls and _loc_match(w) for w in ws):
                    st["caught_exact_class"] += 1
                if any(_loc_match(w) for w in ws):
                    st["caught_any_class"] += 1
        err_trials = sum(v["trials"] for k, v in by_arm.items() if k != "clean_control")
        err_exact = sum(v["caught_exact_class"] for k, v in by_arm.items() if k != "clean_control")
        err_any = sum(v["caught_any_class"] for k, v in by_arm.items() if k != "clean_control")
        clean_t = by_arm["clean_control"]["trials"]
        clean_fw = by_arm["clean_control"]["clean_fw_trials"]
        qudm_out[arm] = {
            "error_trials": err_trials,
            "caught_exact_class": err_exact,
            "recall_exact_class": round(err_exact / max(1, err_trials), 4),
            "caught_any_class": err_any,
            "recall_any_class": round(err_any / max(1, err_trials), 4),
            "clean_control_trials": clean_t,
            "clean_control_fw_trials": clean_fw,
            "clean_control_fw_rate": round(clean_fw / max(1, clean_t), 4),
            "by_arm": {k: dict(v) for k, v in sorted(by_arm.items())},
        }

    return {
        "gold_per_v1": gold_out,
        "zaibihassan": zaib_out,
        "qud_alignment": qud_out,
        "qud_mistakes_v1": qudm_out,
    }


@app.local_entrypoint()
def main(
    full_stream_dir: str = "",
    full_gate_json: str = "",
    lite_stream_dir: str = "/student/v6-runs/v6-m2-lite-45/onnx-c16-l128-r0-int8",
    lite_gate_json: str = "/student/v6-runs/v6-m2-lite-45/gate-m2-lite-cont.json",
    verifier: str = "/student/v6-runs/v6-m2-verifier-45/v6-m2-verifier-45-int8.onnx",
    out_name: str = "fresh-acceptance-v5-vs-v6-m1-v3b.json",
    lite_only: bool = False,
    v6_only: bool = False,
):
    t0 = time.time()
    src_tar = _pack_repo(ROOT, 45)
    arms = (
        [("v6_m3_lite", "v6", lite_stream_dir, verifier, lite_gate_json)]
        if (lite_only and v6_only)
        else [
            ("v5_shipped_lite", "v5", "/lab/data/pron-ff-v1/models/lite", "", ""),
            ("v6_m2_lite_cont", "v6", lite_stream_dir, verifier, lite_gate_json),
        ]
        if lite_only
        else [
            ("v5_shipped_full", "v5", "/lab/data/pron-ff-v1/models/full", "", ""),
            ("v5_shipped_lite", "v5", "/lab/data/pron-ff-v1/models/lite", "", ""),
            ("v6_m1_full_v3b", "v6", full_stream_dir, verifier, full_gate_json),
            ("v6_m1_lite_v3b", "v6", lite_stream_dir, verifier, lite_gate_json),
        ]
    )
    suite_shards = [
        ("gold-per-v1", 6),
        ("zaibihassan", 12),
        ("qud-alignment", 6),
        ("qud-mistakes-v1", 4),
    ]
    jobs = []
    for arm_name, engine, mdir, ver, gate in arms:
        for suite, nsh in suite_shards:
            for s in range(nsh):
                jobs.append((arm_name, suite, run_fresh_shard.spawn(src_tar, engine, suite, mdir, ver, gate, s, nsh)))

    gold_reps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    zaib_reps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    qud_reps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    qudm_reps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    qudm_meta: list[dict[str, Any]] = []

    for arm_name, suite, call in jobs:
        res = call.get()
        if suite == "gold-per-v1":
            gold_reps[arm_name].extend(res["replays"])
        elif suite == "zaibihassan":
            zaib_reps[arm_name].extend(res["replays"])
        elif suite == "qud-alignment":
            qud_reps[arm_name].extend(res["replays"])
        elif suite == "qud-mistakes-v1":
            qudm_reps[arm_name].extend(res["replays"])
            if not qudm_meta and res.get("jobs_meta"):
                qudm_meta = res["jobs_meta"]

    scored = score_fresh_results.remote(
        dict(gold_reps), dict(zaib_reps), dict(qud_reps), dict(qudm_reps), qudm_meta
    )
    report = {
        "schema": "tilawa.v6.fresh-acceptance/1",
        "note": "100% genuinely untouched clean-room acceptance suites (gold-per-v1, zaibihassan, qud-alignment, qud-mistakes-v1). NEVER opened prior to freezing gate-m1-v3b. Exact shipped v5 (2.5.1) vs clean-room v6.",
        "elapsed_s": round(time.time() - t0, 1),
        "arms": {a: {"engine": e, "model_dir": m, "verifier": v, "gate": g} for a, e, m, v, g in arms},
        **scored,
    }
    out_p = (ROOT / ".scratch/v6" / f"{out_name}")
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
