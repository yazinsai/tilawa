"""Stage 2 / Stage 4 / Stage 5: Integrated Clean-Room Tilawa v6 Evaluator on Modal CPU (~$3-6/run).

Runs any exported `TilawaV6Stream` (4 heads, c16_l128_r8) + `TilawaV6Verifier` (3 heads, 82-dim
running CMVN) end-to-end across `lab-v1.5` (practice or exam) and pronunciation suites
(`pron-ff-v1`, `madd-recall-v1`, `final-harakah-v1`), reporting exact memorization & site-exact
pronunciation metrics plus all 3 separated latency metrics.

Usage:
    modal run modal/v6_stage2_pilot_eval.py --run-name pilot2-v6-45 --stream-dir /student/v6-runs/pilot1a-v6-45/onnx-c16-l128-r8-int8 --verifier /student/v6-runs/pilot1b-v6-45/pilot1b-v6-45-int8.onnx --variant 45 --split practice
"""

from __future__ import annotations

from collections import Counter, defaultdict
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
image = image.run_commands(f"cd /app && CI=1 pnpm install --frozen-lockfile {FILTER}")

app = modal.App("tilawa-v6-integrated-eval", image=image)
lab_vol = modal.Volume.from_name("tilawa-lab")
student_vol = modal.Volume.from_name("tilawa-student")


def _pack_repo(root: Path, variant: int) -> bytes:
    buf = io.BytesIO()
    keep_ref = f"ref-v6-{variant}.json"
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for prefix in ("packages/core", "packages/sdk", "tools/v6_eval_dev_integrated.mjs", "tools/v6_pron_eval_utils.mjs"):
            p = root / prefix
            if p.is_file():
                t.add(p, arcname=prefix)
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file() and "node_modules" not in f.parts and ".git" not in f.parts:
                        rel = str(f.relative_to(root))
                        if rel.endswith((".ts", ".js", ".mjs", ".json")):
                            if "assets/ref-" in rel and not rel.endswith(keep_ref):
                                continue
                            t.add(f, arcname=rel)
    return buf.getvalue()


@app.function(
    cpu=2,
    memory=6144,
    volumes={"/lab": lab_vol, "/student": student_vol},
    timeout=30 * 60,
    max_containers=40,
)
def run_v6_shard(
    src_tar: bytes,
    suite: str,
    stream_dir: str,
    verifier_onnx: str,
    variant: int,
    split: str,
    shard: int,
    shards: int,
    kind: str = "",
    gate_json: str = "",
    oof_gates_json: str = "",
    live_session: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    with tarfile.open(fileobj=io.BytesIO(src_tar), mode="r:gz") as t:
        t.extractall("/app", filter="data")
    subprocess.run("cd /app && pnpm --filter @tilawa/core build && pnpm --filter @tilawa/sdk build", shell=True, check=True, capture_output=True)

    out_file = f"/tmp/v6_out_{suite}_{kind}_{shard}.json"
    cmd = [
        "node",
        "tools/v6_eval_dev_integrated.mjs",
        "--suite", suite,
        "--stream-dir", stream_dir,
        "--variant", str(variant),
        "--split", split,
        "--shard", str(shard),
        "--shards", str(shards),
        "--out", out_file,
    ]
    if verifier_onnx:
        cmd += ["--verifier", verifier_onnx]
    if gate_json:
        cmd += ["--gate", gate_json]
    if oof_gates_json:
        cmd += ["--oof-gates", oof_gates_json]
    if live_session and suite == "lab":
        cmd.append("--live-session")

    if suite == "lab":
        cmd += [
            "--manifest", "/lab/data/lab-v1.5/manifest-v1.json",
            "--exclude", "/lab/data/lab-v1.5/flags-v1.json",
        ]
    elif suite == "pron-dev":
        cmd += ["--kind", kind]
        if kind == "pron-ff":
            cmd += ["--cases", "/lab/data/pron-ff-v1/cases.json", "--base", "/lab/data/pron-ff-v1"]
        elif kind == "madd-recall":
            cmd += ["--cases", "/lab/data/madd-recall-v1/cases.json", "--base", "/lab/data/madd-recall-v1"]
        elif kind == "final-harakah":
            cmd += [
                "--cases", "/lab/data/final-harakah-v1/cases.json",
                "--judge", "/lab/data/final-harakah-v1/judge.json",
                "--base", "/lab/data/final-harakah-v1",
            ]
        else:
            raise ValueError(f"Unknown kind {kind}")

    p = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"v6 shard {suite}/{kind}/{shard} failed:\nSTDOUT:\n{p.stdout[-2000:]}\nSTDERR:\n{p.stderr[-2000:]}")
    data = json.loads(Path(out_file).read_text("utf-8"))
    data["elapsed_s"] = round(time.time() - t0, 1)
    return data


def _agg_lab(shards_out: list[dict[str, Any]]) -> dict[str, Any]:
    results = [r for s in shards_out for r in s["results"]]
    vetted_only = [r for s in shards_out for r in s.get("vettedOnlyResults", [])]
    no_om_veto = [r for s in shards_out for r in s.get("noOmissionVetoResults", [])]
    stream_only = [r for s in shards_out for r in s.get("streamOnlyResults", [])]
    lats = [l for s in shards_out for l in s.get("latencies", [])]
    planted = [r for r in results if r.get("source") != "realuser"]
    realuser = [r for r in results if r.get("source") == "realuser"]
    planted_vetted = [r for r in vetted_only if r.get("source") != "realuser"]
    planted_no_om_veto = [r for r in no_om_veto if r.get("source") != "realuser"]
    planted_stream = [r for r in stream_only if r.get("source") != "realuser"]

    def _agg(rs: list[dict[str, Any]], variant: str) -> dict[str, Any]:
        vs = [r["variants"][variant] for r in rs if variant in r.get("variants", {})]
        recited_s = sum(r["recitedS"] for r in rs if variant in r.get("variants", {}))
        mistakes = sum(v["mistakes"] for v in vs)
        missed = sum(v["missed"] for v in vs)
        fw = sum(v["falseWarnings"] for v in vs)
        edits = sum(v["listener"]["edits"] for v in vs)
        ph = sum(v["listener"]["phonemes"] for v in vs)
        by_cls: dict[str, dict[str, int]] = defaultdict(lambda: {"mistakes": 0, "missed": 0, "listener": 0, "tracker": 0, "checker": 0})
        for v in vs:
            for cls, c in v["byClass"].items():
                for k in ("mistakes", "missed", "listener", "tracker", "checker"):
                    by_cls[cls][k] += c[k]
        return {
            "sessions": len(vs),
            "recited_minutes": round(recited_s / 60.0, 2),
            "mistakes": mistakes,
            "caught": mistakes - missed,
            "missed": missed,
            "recall": round((mistakes - missed) / mistakes, 4) if mistakes else None,
            "false_warnings": fw,
            "fw_per_5_min": round(fw * 300.0 / recited_s, 4) if recited_s else None,
            "listener_per": round(edits / ph, 4) if ph else None,
            "by_class": dict(by_cls),
        }

    rtfs = sorted(l["rtf"] for l in lats)
    pos_delays = sorted(l.get("posUpdateDelayMs", 0.0) for l in lats)
    v_ms = sorted(l.get("verifierMs", 0.0) for l in lats)
    rescue = {
        "total_candidates": sum(s.get("rescueSummary", {}).get("totalCandidates", 0) for s in shards_out),
        "rescued_confirmed": sum(s.get("rescueSummary", {}).get("rescuedConfirmed", 0) for s in shards_out),
        "vetted_kept": sum(s.get("rescueSummary", {}).get("vettedKept", 0) for s in shards_out),
        "vetted_rejected": sum(s.get("rescueSummary", {}).get("vettedRejected", 0) for s in shards_out),
        "verifier_ms_total": round(sum(s.get("rescueSummary", {}).get("verifierMsTotal", 0.0) for s in shards_out), 1),
    }
    return {
        "planted_phone": _agg(planted, "phone"),
        "planted_studio": _agg(planted, "studio"),
        "vetted_only_planted_phone": _agg(planted_vetted, "phone") if planted_vetted else None,
        "vetted_only_planted_studio": _agg(planted_vetted, "studio") if planted_vetted else None,
        "no_omission_veto_planted_phone": _agg(planted_no_om_veto, "phone") if planted_no_om_veto else None,
        "no_omission_veto_planted_studio": _agg(planted_no_om_veto, "studio") if planted_no_om_veto else None,
        "stream_only_planted_phone": _agg(planted_stream, "phone") if planted_stream else None,
        "stream_only_planted_studio": _agg(planted_stream, "studio") if planted_stream else None,
        "realuser_phone": _agg(realuser, "phone") if realuser else None,
        "rescue_summary": rescue,
        "latency": {
            "n_sessions": len(lats),
            "cpu_rtf_p50": rtfs[len(rtfs) // 2] if rtfs else None,
            "cpu_speedup_x": round(1.0 / rtfs[len(rtfs) // 2], 2) if rtfs and rtfs[len(rtfs) // 2] > 0 else None,
            "pos_update_delay_ms_p50": pos_delays[len(pos_delays) // 2] if pos_delays else None,
            "verifier_session_ms_p50": v_ms[len(v_ms) // 2] if v_ms else None,
        },
    }


def _agg_pron(shards_out: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    from v6_pron_agg import aggregate_pron_cases
    cases = [c for s in shards_out for c in s["cases"]]
    return aggregate_pron_cases(cases, kind)


@app.local_entrypoint()
def main(
    run_name: str,
    stream_dir: str,
    verifier: str = "",
    variant: int = 45,
    split: str = "practice",
    gate_json: str = "",
    oof_gates_json: str = "",
    live_session: bool = False,
    lab_shards: int = 10,
    only_lab: bool = False,
):
    t0 = time.time()
    src_tar = _pack_repo(ROOT, variant)
    jobs = []
    for s in range(lab_shards):
        jobs.append(("lab", run_v6_shard.spawn(src_tar, "lab", stream_dir, verifier, variant, split, s, lab_shards, "", gate_json, oof_gates_json, live_session)))
    if not only_lab:
        for kind in ("pron-ff", "madd-recall", "final-harakah"):
            for s in range(4):
                jobs.append((kind, run_v6_shard.spawn(src_tar, "pron-dev", stream_dir, verifier, variant, split, s, 4, kind, gate_json, oof_gates_json, False)))

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for tag, call in jobs:
        grouped[tag].append(call.get())

    report = {
        "schema": "tilawa.v6.integrated-eval-report/1",
        "run_name": run_name,
        "variant": variant,
        "split": split,
        "stream_dir": stream_dir,
        "verifier": verifier,
        "elapsed_s": round(time.time() - t0, 1),
        "lab": _agg_lab(grouped["lab"]),
        "pron": {} if only_lab else {kind: _agg_pron(grouped[kind], kind) for kind in ("pron-ff", "madd-recall", "final-harakah")},
    }
    out_local = ROOT.parent.parent / f".scratch/v6/{run_name}.json"
    if not out_local.parent.exists():
        out_local = ROOT / f".scratch/v6/{run_name}.json"
        out_local.parent.mkdir(parents=True, exist_ok=True)
    out_local.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
