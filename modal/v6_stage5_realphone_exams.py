"""Stage 5 Sealed Real-Phone & Continuous Clean Exam Comparison:
exact shipped Tilawa v5 (2.5.1, Full & Lite) vs clean-room Tilawa v6 (Full & Lite).

Strictly gated behind `--confirm-open-sealed-exams`.
NEVER runs or compares against any external/competitor model.

Suites:
  1. `help-eval` (`/help/labels.jsonl`, `split === 'eval' && scored`): short free & declared real-learner phone clips.
  2. `field-eval-v2` (`/private/help-v2`, verified strictly against `/private/splits/help-v2-split.json["field-eval-v2"]`):
     84 long real WebRTC phone sessions (174.22 min).
  3. `qdat-bench` (`/private/phase5-inputs/qdat-bench/manifest.json`): 159 real learner as-said clips of 5:109,
     scored on a shared base Arabic phoneme alphabet (100% apples-to-apples v5 vs v6 PER).
  4. `juz-1-13` (`/private/juz-1-13/manifest.json`): 14 continuous clean recordings (449.4 min, long-session FW/5m & lock).

Usage:
    modal run modal/v6_stage5_realphone_exams.py --confirm-open-sealed-exams \
        --full-stream-dir /student/v6-runs/v6-m1-full-45-v2/onnx-c16-l128-r0-int8 \
        --full-gate-json /student/v6-runs/v6-m1-full-45-v2/gate-m1-final.json \
        --lite-stream-dir /student/v6-runs/v6-m1-lite-45-multi/onnx-c16-l128-r0-int8 \
        --lite-gate-json /student/v6-runs/v6-m1-lite-45-multi/gate-m1-final.json \
        --verifier /student/v6-runs/v6-m1-verifier-45/v6-m1-verifier-45-int8.onnx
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

app = modal.App("tilawa-v6-stage5-realphone-exams", image=image)
private_vol = modal.Volume.from_name("tilawa-private-eval")
help_vol = modal.Volume.from_name("tilawa-help")
student_vol = modal.Volume.from_name("tilawa-student")
lab_vol = modal.Volume.from_name("tilawa-lab")


def _pack_repo(root: Path, variant: int = 45) -> bytes:
    buf = io.BytesIO()
    keep_ref = f"ref-v6-{variant}.json"
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for prefix in ("packages/core", "packages/sdk", "packages/tilawa-core", "tools/v6_eval_stage5_realphone.mjs"):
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


def _load_validated_field_eval_jobs() -> list[dict[str, Any]]:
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
    rows = [r for r in doc["sessions"] if r["split"] == "field-eval-v2"]
    if {r["id"] for r in rows} != eval_ids:
        raise RuntimeError("Fail-closed: field-eval-v2 manifest mismatch!")
    jobs = []
    for row in rows:
        audio = p0.within(base, row["audio"])
        rep_p = p0.within(base, row["report"])
        rep = json.loads(rep_p.read_text("utf-8"))
        jobs.append({
            "id": row["id"],
            "contributor": row.get("contributor"),
            "split": "field-eval-v2",
            "mode": row.get("mode", "free"),
            "passage": row.get("passage"),
            "policy": row.get("policy") or {},
            "durationS": float(row.get("durationS", 0.0)),
            "audioPath": str(audio),
            "clockOffsetMs": rep["audio"]["startMs"],
            "originalReport": rep,
        })
    return jobs


def _load_qdat_jobs() -> list[dict[str, Any]]:
    base = Path("/private/phase5-inputs/qdat-bench")
    doc = json.loads((base / "manifest.json").read_text("utf-8"))
    jobs = []
    for r in doc["items"]:
        jobs.append({
            "id": r["id"],
            "mode": "free",
            "passage": None,
            "policy": {},
            "durationS": float(r.get("durationS", 0.0)),
            "audioPath": str(base / r["audio"]),
            "asSaid": r.get("asSaid") or (r.get("refV3") or {}).get("asSaid") or "",
        })
    return jobs


def _load_juz_jobs() -> list[dict[str, Any]]:
    base = Path("/private/juz-1-13")
    doc = json.loads((base / "manifest.json").read_text("utf-8"))
    jobs = []
    for r in doc["recordings"]:
        jobs.append({
            "id": r["id"],
            "mode": "free",
            "passage": None,
            "policy": {},
            "durationS": float(r.get("durationS", 0.0)),
            "audioPath": str(base / r["audio"]),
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
    timeout=35 * 60,
    max_containers=40,
)
def run_stage5_shard(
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

    out_p = f"/tmp/s5_{engine}_{suite}_{shard}.json"
    cmd = [
        "node", "tools/v6_eval_stage5_realphone.mjs",
        "--confirm-open-sealed-exams", "YES",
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

    if suite == "field-eval-v2":
        jobs = _load_validated_field_eval_jobs()
        blind = [{k: v for k, v in j.items() if k != "originalReport"} for j in jobs]
        jp = "/tmp/s5_jobs.json"
        Path(jp).write_text(json.dumps(blind), encoding="utf-8")
        cmd += ["--jobs-json", jp]
    elif suite == "qdat-bench":
        jobs = _load_qdat_jobs()
        blind = [{k: v for k, v in j.items() if k != "asSaid"} for j in jobs]
        jp = "/tmp/s5_jobs.json"
        Path(jp).write_text(json.dumps(blind), encoding="utf-8")
        cmd += ["--jobs-json", jp]
    elif suite == "juz-1-13":
        jobs = _load_juz_jobs()
        jp = "/tmp/s5_jobs.json"
        Path(jp).write_text(json.dumps(jobs), encoding="utf-8")
        cmd += ["--jobs-json", jp]

    p = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"shard {engine}/{suite}/{shard} failed:\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")
    return json.loads(Path(out_p).read_text("utf-8"))


def _fold_common_base(seq: str) -> str:
    """Fold both ref-v3 and tilawa-hafs-v6-45 onto the exact shared 34-symbol base Arabic phoneme set."""
    table = {
        "ɫ": "ل", "ʀ": "ر",
        "Q": "ق", "T": "ط", "B": "ب", "J": "ج", "D": "د",
        "ŋ": "ن", "ɱ": "م", "ں": "ن",
        "ā": "A", "ī": "I", "ū": "U",
    }
    drop = {"|", "§", "~", " ", "\t", "\n"}
    return "".join(table.get(c, c) for c in seq if c not in drop)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


@app.function(
    cpu=2,
    memory=4096,
    volumes={"/private": private_vol.read_only()},
    timeout=300,
)
def score_private_stage5(
    field_reps: dict[str, list[dict[str, Any]]],
    qdat_reps: dict[str, list[dict[str, Any]]],
    juz_reps: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    sys.path.insert(0, "/harness")
    import v2_phase0_pareto as p0

    # 1. field-eval-v2
    fjobs = _load_validated_field_eval_jobs() if field_reps else []
    tol_ms = 3000
    field_out: dict[str, Any] = {}
    for arm, reps in field_reps.items():
        rmap = {r["id"]: r for r in reps}
        statuses = defaultdict(int)
        hits = {"confirmed": [0, 0], "missed": [0, 0]}
        total_warns = 0
        total_s = 0.0
        locks = []
        locked_shares = []
        big_jumps = 0
        for j in fjobs:
            r = rmap[j["id"]]
            warns = r["warnings"]
            total_warns += len(warns)
            total_s += r["durationS"]
            tr = r["tracking"]
            if tr["firstLockS"] is not None:
                locks.append(tr["firstLockS"])
            locked_shares.append(tr["lockedShare"])
            big_jumps += tr["bigJumps"]
            _, recs = p0.match_denied(j, warns, tol_ms)
            for rec in recs:
                statuses[rec["status"]] += 1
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
        field_out[arm] = {
            "sessions": len(fjobs),
            "minutes": round(total_s / 60.0, 2),
            "total_warnings": total_warns,
            "warnings_per_5min": round(total_warns * 300.0 / total_s, 3) if total_s else None,
            "surviving_denied": statuses["surviving"],
            "surviving_denied_per_5min": round(statuses["surviving"] * 300.0 / total_s, 4) if total_s else None,
            "denied_status": dict(statuses),
            "confirmed_recall": {"hit": hits["confirmed"][0], "of": hits["confirmed"][1], "value": round(hits["confirmed"][0] / max(1, hits["confirmed"][1]), 4)},
            "missed_recall": {"hit": hits["missed"][0], "of": hits["missed"][1], "value": round(hits["missed"][0] / max(1, hits["missed"][1]), 4)},
            "first_lock_median_s": locks[len(locks) // 2] if locks else None,
            "sessions_locked": len(locks),
            "locked_share_median": locked_shares[len(locked_shares) // 2] if locked_shares else None,
            "big_jumps_total": big_jumps,
        }

    # 2. qdat-bench (shared base-phoneme PER + warnings + lock)
    qjobs = _load_qdat_jobs() if qdat_reps else []
    qdat_out: dict[str, Any] = {}
    for arm, reps in qdat_reps.items():
        rmap = {r["id"]: r for r in reps}
        edits = 0
        ref_len = 0
        warns = 0
        total_s = 0.0
        locks = 0
        for j in qjobs:
            r = rmap[j["id"]]
            ref_b = _fold_common_base(j["asSaid"])
            hyp_b = _fold_common_base(r.get("decoded", ""))
            edits += _levenshtein(ref_b, hyp_b)
            ref_len += len(ref_b)
            warns += len(r["warnings"])
            total_s += r["durationS"]
            if r["tracking"]["firstLockS"] is not None:
                locks += 1
        qdat_out[arm] = {
            "items": len(qjobs),
            "minutes": round(total_s / 60.0, 2),
            "common_base_per": round(edits / max(1, ref_len), 4),
            "edits": edits,
            "ref_tokens": ref_len,
            "warnings": warns,
            "locked_clips": locks,
        }

    # 3. juz-1-13 (continuous clean)
    jjobs = _load_juz_jobs() if juz_reps else []
    juz_out: dict[str, Any] = {}
    for arm, reps in juz_reps.items():
        rmap = {r["id"]: r for r in reps}
        total_warns = 0
        total_s = 0.0
        by_cls = defaultdict(int)
        locks = []
        locked_shares = []
        big_jumps = 0
        for j in jjobs:
            r = rmap[j["id"]]
            total_s += r["durationS"]
            total_warns += len(r["warnings"])
            for w in r["warnings"]:
                by_cls[w["errorClass"]] += 1
            tr = r["tracking"]
            if tr["firstLockS"] is not None:
                locks.append(tr["firstLockS"])
            locked_shares.append(tr["lockedShare"])
            big_jumps += tr["bigJumps"]
        locks.sort()
        locked_shares.sort()
        juz_out[arm] = {
            "recordings": len(jjobs),
            "minutes": round(total_s / 60.0, 2),
            "clean_warnings": total_warns,
            "clean_fw_per_5min": round(total_warns * 300.0 / total_s, 4) if total_s else None,
            "warnings_by_class": dict(by_cls),
            "recordings_locked": len(locks),
            "first_lock_median_s": locks[len(locks) // 2] if locks else None,
            "locked_share_median": locked_shares[len(locked_shares) // 2] if locked_shares else None,
            "big_jumps_total": big_jumps,
        }

    return {"field_eval_v2": field_out, "qdat_bench": qdat_out, "juz_1_13": juz_out}


def _agg_help(shards_out: list[dict[str, Any]]) -> dict[str, Any]:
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
    confirm_open_sealed_exams: bool = False,
    full_stream_dir: str = "/student/v6-runs/v6-m1-full-45-v2/onnx-c16-l128-r0-int8",
    full_gate_json: str = "/student/v6-runs/v6-m1-full-45-v2/gate-m1-final.json",
    lite_stream_dir: str = "/student/v6-runs/v6-m1-lite-45-multi/onnx-c16-l128-r0-int8",
    lite_gate_json: str = "/student/v6-runs/v6-m1-lite-45-multi/gate-m1-final.json",
    verifier: str = "/student/v6-runs/v6-m1-verifier-45/v6-m1-verifier-45-int8.onnx",
    only_suite: str = "",
    out_name: str = "stage5-realphone-and-clean-v5-vs-v6-m1.json",
    lite_only: bool = False,
    v6_only: bool = False,
):
    if not confirm_open_sealed_exams:
        raise RuntimeError("Refused: pass --confirm-open-sealed-exams to open Stage 5 sealed exams.")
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
            ("v6_m1_full", "v6", full_stream_dir, verifier, full_gate_json),
            ("v6_m1_lite", "v6", lite_stream_dir, verifier, lite_gate_json),
        ]
    )
    suites = [
        ("help-eval", 4),
        ("field-eval-v2", 6),
        ("qdat-bench", 4),
        ("juz-1-13", 7),
    ]
    if only_suite:
        suites = [(s, n) for s, n in suites if s == only_suite]
    jobs = []
    for a_name, engine, mdir, ver, gate in arms:
        for suite, nshards in suites:
            for s in range(nshards):
                jobs.append((a_name, suite, run_stage5_shard.spawn(src_tar, engine, suite, mdir, ver, gate, s, nshards)))

    help_shards: dict[str, list[dict[str, Any]]] = defaultdict(list)
    field_reps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    qdat_reps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    juz_reps: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for a_name, suite, call in jobs:
        res = call.get()
        if suite == "help-eval":
            help_shards[a_name].append(res)
        elif suite == "field-eval-v2":
            field_reps[a_name].extend(res["replays"])
        elif suite == "qdat-bench":
            qdat_reps[a_name].extend(res["replays"])
        elif suite == "juz-1-13":
            juz_reps[a_name].extend(res["replays"])

    priv = score_private_stage5.remote(dict(field_reps), dict(qdat_reps), dict(juz_reps))
    report = {
        "schema": "tilawa.v6.stage5-realphone-and-clean/1",
        "elapsed_s": round(time.time() - t0, 1),
        "arms": {
            "v6_m1_full": {"stream_dir": full_stream_dir, "verifier": verifier, "gate": full_gate_json},
            "v6_m1_lite": {"stream_dir": lite_stream_dir, "verifier": verifier, "gate": lite_gate_json},
        },
        "help_eval": {arm: _agg_help(sh) for arm, sh in help_shards.items()},
        **priv,
    }
    out_p = (ROOT / ".scratch/v6" / f"{out_name}")
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
