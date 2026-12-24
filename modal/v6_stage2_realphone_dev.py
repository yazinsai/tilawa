"""Stage 2 Independent Real-Phone DEV Comparison: exact shipped v5 (2.5.1) vs clean-room v6 (pilot1c).

Strictly DEV-only (NEVER touches sealed Stage 5 exams `field-eval-v2`, `help-eval`, `qdat_bench`):
  1. `help-train` (`/help/labels.jsonl`, `split === 'train'` ONLY): short free & declared real-learner phone clips.
     Note: shipped v5 saw `/help/v1 train` during v2/v3 training while v6 NEVER saw it (conservatively favors v5!).
  2. `field-dev-v2` (`/private/help-v2`, verified against `/private/splits/help-v2-split.json` `field-dev-v2` ONLY):
     84 long real WebRTC phone sessions (174.2 min, 67 speakers). v5 saw training-eligible sessions; v6 NEVER saw any!

Usage:
    modal run modal/v6_stage2_realphone_dev.py
"""

from __future__ import annotations

from collections import defaultdict
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from typing import Any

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
image = image.add_local_file(ROOT / "tools/v2_phase0_pareto.py", "/harness/v2_phase0_pareto.py")

app = modal.App("tilawa-v6-stage2-realphone-dev", image=image)
private_vol = modal.Volume.from_name("tilawa-private-eval")
help_vol = modal.Volume.from_name("tilawa-help")
student_vol = modal.Volume.from_name("tilawa-student")
lab_vol = modal.Volume.from_name("tilawa-lab")
data_vol = modal.Volume.from_name("tilawa-v2-data")


def _pack_repo(root: Path, variant: int = 45) -> bytes:
    buf = io.BytesIO()
    keep_ref = f"ref-v6-{variant}.json"
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for prefix in ("packages/core", "packages/sdk", "packages/tilawa-core", "tools/v6_eval_realphone_dev.mjs"):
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


def _load_validated_field_dev_jobs() -> list[dict[str, Any]]:
    """Load ONLY verified `field-dev-v2` sessions (hard-aborts if split invalid or any eval session present)."""
    sys.path.insert(0, "/harness")
    import v2_phase0_pareto as p0

    root = Path("/private")
    base = root / "help-v2"
    doc = json.loads((base / "manifest.json").read_text("utf-8"))
    split = json.loads((root / "splits/help-v2-split.json").read_text("utf-8"))
    dev_ids = set(split["field-dev-v2"])
    eval_ids = set(split["field-eval-v2"])
    if dev_ids & eval_ids:
        raise RuntimeError("Fail-closed: field-dev-v2 and field-eval-v2 overlap!")
    rows = [r for r in doc["sessions"] if r["split"] == "field-dev-v2"]
    if {r["id"] for r in rows} != dev_ids:
        raise RuntimeError("Fail-closed: field-dev-v2 manifest mismatch!")
    jobs = []
    for row in rows:
        audio = p0.within(base, row["audio"])
        rep_p = p0.within(base, row["report"])
        rep = json.loads(rep_p.read_text("utf-8"))
        jobs.append({
            "id": row["id"],
            "contributor": row.get("contributor"),
            "split": "field-dev-v2",
            "mode": row.get("mode", "free"),
            "passage": row.get("passage"),
            "policy": row.get("policy") or {},
            "durationS": float(row.get("durationS", 0.0)),
            "audioPath": str(audio),
            "clockOffsetMs": rep["audio"]["startMs"],
            "originalReport": rep,
        })
    return jobs


@app.function(
    cpu=2,
    memory=6144,
    volumes={
        "/private": private_vol.read_only(),
        "/help": help_vol.read_only(),
        "/student": student_vol.read_only(),
        "/lab": lab_vol.read_only(),
    },
    timeout=25 * 60,
    max_containers=40,
)
def run_realphone_shard(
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
    subprocess.run("cd /app && pnpm --filter @tilawa/core build && pnpm --filter @tilawa/sdk build", shell=True, check=True, capture_output=True)
    subprocess.run("cd /app/packages/tilawa-core && npm run build", shell=True, check=True, capture_output=True)

    out_p = f"/tmp/rp_{engine}_{suite}_{shard}.json"
    cmd = [
        "node", "tools/v6_eval_realphone_dev.mjs",
        "--engine", engine,
        "--suite", suite,
        "--model-dir", model_dir,
        "--shard", str(shard),
        "--shards", str(shards),
        "--out", out_p,
    ]
    if verifier:
        cmd += ["--verifier", verifier]
    if gate_json:
        cmd += ["--gate", gate_json]
    if suite == "field-dev-v2":
        jobs = _load_validated_field_dev_jobs()
        # Strip originalReport before handing jobs to node runner (label-blind inference!)
        blind = [{k: v for k, v in j.items() if k != "originalReport"} for j in jobs]
        jp = "/tmp/field_dev_jobs.json"
        Path(jp).write_text(json.dumps(blind), encoding="utf-8")
        cmd += ["--jobs-json", jp]

    p = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"shard {engine}/{suite}/{shard} failed:\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")
    return json.loads(Path(out_p).read_text("utf-8"))


@app.function(
    cpu=2,
    memory=4096,
    volumes={"/private": private_vol.read_only(), "/data": data_vol.read_only()},
    timeout=300,
)
def score_field_dev_results(replays_by_arm: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    import hashlib
    sys.path.insert(0, "/harness")
    import v2_phase0_pareto as p0

    jobs = _load_validated_field_dev_jobs()
    # Deterministic contributor-disjoint 60/20/20 split of field-dev-v2 speakers (`train_adapt` / `calibrate` / `dev_eval`).
    # Match `v6-field-splits.json` when present; otherwise derive deterministically from contributor hash.
    splits_path = Path("/data/v6-manifests/v6-field-splits.json")
    raw_splits = json.loads(splits_path.read_text("utf-8")) if splits_path.is_file() else {}
    def _split_for(job: dict[str, Any]) -> str:
        contrib = str(job.get("contributor") or job["id"])
        if contrib in raw_splits:
            return raw_splits[contrib]
        # `v2_corpus_ingest` hashed speaker_id as sha256("field-dev-v2:" + contributor)
        h_spk = hashlib.sha256(f"field-dev-v2:{contrib}".encode("utf-8")).hexdigest()
        if h_spk in raw_splits:
            return raw_splits[h_spk]
        b = int(hashlib.sha256(f"v6-field-split:{contrib}".encode("utf-8")).hexdigest()[:8], 16) % 100
        return "train_adapt" if b < 60 else "calibrate" if b < 80 else "dev_eval"

    split_buckets: dict[str, list[dict[str, Any]]] = {"all_84": jobs, "dev_eval_20pct": []}
    split_counts: dict[str, int] = defaultdict(int)
    for j in jobs:
        sp = _split_for(j)
        split_counts[sp] += 1
        if sp == "dev_eval":
            split_buckets["dev_eval_20pct"].append(j)

    tol_ms = 3000

    def _score_subset(sub_jobs: list[dict[str, Any]]) -> dict[str, Any]:
        sub_out: dict[str, Any] = {}
        for arm, reps in replays_by_arm.items():
            rmap = {r["id"]: r for r in reps}
            statuses = defaultdict(int)
            hits = {"confirmed": [0, 0], "missed": [0, 0]}
            total_warns = 0
            total_s = 0.0
            locks = []
            locked_shares = []
            big_jumps = 0
            ambiguous_details = []
            for j in sub_jobs:
                r = rmap[j["id"]]
                warns = r["warnings"]
                total_warns += len(warns)
                total_s += r["durationS"]
                tr = r["tracking"]
                if tr["firstLockS"] is not None:
                    locks.append(tr["firstLockS"])
                locked_shares.append(tr["lockedShare"])
                big_jumps += tr["bigJumps"]
                wmap = {w["id"]: w for w in warns}
                _, recs = p0.match_denied(j, warns, tol_ms)
                for rec in recs:
                    statuses[rec["status"]] += 1
                    if rec["status"] in ("surviving", "ambiguous"):
                        cand_cls = [wmap[cid]["errorClass"] for cid in rec.get("temporalCandidateIds", []) if cid in wmap]
                        ambiguous_details.append({
                            "status": rec["status"],
                            "mode": j["mode"],
                            "temporalCandidateCount": len(cand_cls),
                            "temporalCandidateClasses": cand_cls,
                        })
                for it in (j.get("originalReport") or {}).get("incidents", []):
                    kind = ("confirmed" if it["kind"] == "warning" and it.get("claim", {}).get("answer") == "yes"
                            else "missed" if it["kind"] == "missed_mistake" else None)
                    if kind:
                        hits[kind][1] += 1
                        hits[kind][0] += int(any(
                            it["startMs"] - tol_ms <= w["timeMs"] + j["clockOffsetMs"] <= it["endMs"] + tol_ms
                            for w in warns
                        ))
            locks.sort()
            locked_shares.sort()
            sub_out[arm] = {
                "sessions": len(sub_jobs),
                "minutes": round(total_s / 60.0, 2),
                "total_warnings": total_warns,
                "warnings_per_5min": round(total_warns * 300.0 / total_s, 3) if total_s else None,
                "surviving_denied": statuses["surviving"],
                "surviving_denied_per_5min": round(statuses["surviving"] * 300.0 / total_s, 4) if total_s else None,
                "denied_status": dict(statuses),
                "ambiguous_or_surviving_details": ambiguous_details,
                "confirmed_recall": {"hit": hits["confirmed"][0], "of": hits["confirmed"][1], "value": round(hits["confirmed"][0] / max(1, hits["confirmed"][1]), 4)},
                "missed_recall": {"hit": hits["missed"][0], "of": hits["missed"][1], "value": round(hits["missed"][0] / max(1, hits["missed"][1]), 4)},
                "first_lock_median_s": locks[len(locks) // 2] if locks else None,
                "sessions_locked": len(locks),
                "locked_share_median": locked_shares[len(locked_shares) // 2] if locked_shares else None,
                "big_jumps_total": big_jumps,
            }
        return sub_out

    return {
        "split_session_counts": dict(split_counts),
        "dev_eval_20pct": _score_subset(split_buckets["dev_eval_20pct"]),
        "all_84": _score_subset(split_buckets["all_84"]),
    }


def _agg_help_train(shards_out: list[dict[str, Any]]) -> dict[str, Any]:
    clips = [c for s in shards_out for c in s["clips"]]
    out = {"clips": len(clips), "audio_min": round(sum(c["audioS"] for c in clips) / 60.0, 2)}
    for mode in ("declared", "free"):
        tp = sum(c[mode]["tp"] for c in clips)
        fp = sum(c[mode]["fp"] for c in clips)
        fn = sum(c[mode]["fn"] for c in clips)
        rep_fp = sum(c[mode]["repeatFp"] for c in clips)
        clean_clips = [c for c in clips if c["isClean"]]
        clean_fw = sum(c[mode]["fp"] for c in clean_clips)
        locks = sorted(c[mode]["firstLockMs"] for c in clips if c[mode]["firstLockMs"] is not None)
        out[mode] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, tp + fn), 4),
            "clean_clips": len(clean_clips),
            "clean_warnings": clean_fw,
            "repeat_fp": rep_fp,
            "locked_clips": len(locks),
            "first_lock_median_ms": locks[len(locks) // 2] if locks else None,
        }
    return out


@app.local_entrypoint()
def main(
    arm_name: str = "v6_clean2a_nokd_vet",
    stream_dir: str = "/student/v6-runs/clean2a-stream-45-nokd/onnx-c16-l128-r0-int8",
    verifier: str = "/student/v6-runs/clean2a-verifier-45-ctxmask/clean2a-verifier-45-ctxmask-int8.onnx",
    gate_json: str = "/student/v6-runs/clean2a-nokd-calibrated/gate.json",
    out_name: str = "stage2-realphone-dev-v5-vs-clean2a.json",
):
    t0 = time.time()
    src_tar = _pack_repo(ROOT, 45)
    arms = [
        ("v5_shipped_full", "v5", "/lab/data/pron-ff-v1/models/full", "", ""),
        (arm_name, "v6", stream_dir, verifier, gate_json),
    ]
    jobs = []
    for a_name, engine, mdir, ver, gate in arms:
        for suite, nshards in (("help-train", 6), ("field-dev-v2", 6)):
            for s in range(nshards):
                jobs.append((a_name, suite, run_realphone_shard.spawn(src_tar, engine, suite, mdir, ver, gate, s, nshards)))

    help_shards: dict[str, list[dict[str, Any]]] = defaultdict(list)
    field_reps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a_name, suite, call in jobs:
        res = call.get()
        if suite == "help-train":
            help_shards[a_name].append(res)
        else:
            field_reps[a_name].extend(res["replays"])

    field_scored = score_field_dev_results.remote(dict(field_reps))
    report = {
        "schema": "tilawa.v6.stage2-realphone-dev/1",
        "note": "Strictly DEV-only real phone suites (`help-train` + `field-dev-v2`). Sealed Stage 5 exams untouched. Shipped v5 saw both during historical training; v6 NEVER saw either!",
        "elapsed_s": round(time.time() - t0, 1),
        "help_train": {arm: _agg_help_train(sh) for arm, sh in help_shards.items()},
        "field_dev_v2": field_scored,
    }
    out_p = (ROOT / ".scratch/v6" / f"{out_name}")
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
