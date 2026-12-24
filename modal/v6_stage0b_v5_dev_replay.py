"""Stage 0B: Exact shipped Tilawa v5 (@tilawa/core 2.5.1 / pinned engine) dev replay on Modal CPU (~$4-8).

Replays the exact shipped v5 Full, Lite, and WordMicroscope int8 ONNX models through the
exact vendored `@tilawa/core` 2.5.1 package (verifying SHA-256 against models-v3.json) across:
  1. lab-v1.5 practice (100 sessions, phone + studio) -> Full & Lite + ALL oracle checker misses
  2. pron-ff-v1 practice (studio clean reciters + recall) -> Full & Lite with real audio + WordMicroscope
  3. madd-recall-v1 (practice/dev split) -> Full & Lite with real audio + WordMicroscope
  4. final-harakah-v1 (281 cases including judge-audible subset) -> Full & Lite with real audio + WordMicroscope

Usage:
    modal run modal/v6_stage0b_v5_dev_replay.py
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

# Exact shipped v5 SHA-256s from packages/tilawa-core/src/models-v3.json
SHIPPED_V5_SHAS = {
    "full": "411d8e8b2767953c",
    "lite": "532f6195f75e4801",
    "verifier": "419d9d508b8898e0",
}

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
for m in ("packages/tilawa-core/package.json", "packages/tilawa-core/package-lock.json"):
    if (ROOT / m).is_file():
        image = image.add_local_file(ROOT / m, f"/app/{m}", copy=True)
image = image.run_commands(
    f"cd /app && CI=1 pnpm install --frozen-lockfile {FILTER}",
    "cd /app/packages/tilawa-core && npm ci && npm install --no-save onnxruntime-node",
)

app = modal.App("tilawa-v6-stage0b-v5-replay", image=image)
lab_vol = modal.Volume.from_name("tilawa-lab")
student_vol = modal.Volume.from_name("tilawa-student")


def _pack_repo(root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for prefix in (
            "packages/tilawa-core",
            "packages/core",
            "packages/sdk",
            "tools/v6_replay_v5_dev.mjs",
            "tools/v6_pron_eval_utils.mjs",
        ):
            p = root / prefix
            if p.is_file():
                t.add(p, arcname=prefix)
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file() and "node_modules" not in f.parts and ".git" not in f.parts and "dist" not in f.parts:
                        rel = str(f.relative_to(root))
                        if rel.endswith((".ts", ".js", ".mjs", ".json")) and not rel.endswith("ref-v6-40.json") and not rel.endswith("ref-v6-45.json") and not rel.endswith("ref-v2.json"):
                            t.add(f, arcname=rel)
    return buf.getvalue()


@app.function(
    cpu=2,
    memory=6144,
    volumes={"/lab": lab_vol, "/student": student_vol},
    timeout=30 * 60,
    max_containers=40,
)
def run_replay_shard(
    src_tar: bytes,
    suite: str,
    tier: str,
    shard: int,
    shards: int,
    kind: str = "",
    expected_model_sha: str = "",
    expected_verifier_sha: str = "",
    split: str = "practice",
) -> dict[str, Any]:
    t0 = time.time()
    with tarfile.open(fileobj=io.BytesIO(src_tar), mode="r:gz") as t:
        t.extractall("/app", filter="data")
    subprocess.run(
        "cd /app/packages/tilawa-core && npx tsc -p tsconfig.json && cd /app && pnpm --filter @tilawa/core build",
        shell=True,
        check=True,
        capture_output=True,
    )

    model_dir = f"/lab/data/pron-ff-v1/models/{tier}"
    verifier_onnx = "/student/v5-runs/tilawa-v5-release/tilawa-v5-word-microscope-int8.onnx"
    verifier_manifest = "/student/v5-runs/tilawa-v5-release/word-microscope-manifest.json"
    out_file = f"/tmp/out_{suite}_{kind}_{tier}_{shard}.json"

    cmd = [
        "node",
        "tools/v6_replay_v5_dev.mjs",
        "--suite", suite,
        "--tier", tier,
        "--model", model_dir,
        "--verifier", verifier_onnx,
        "--verifier-manifest", verifier_manifest,
        "--split", split,
        "--shard", str(shard),
        "--shards", str(shards),
        "--out", out_file,
    ]
    if expected_model_sha:
        cmd += ["--expected-model-sha", expected_model_sha]
    if expected_verifier_sha:
        cmd += ["--expected-verifier-sha", expected_verifier_sha]

    if suite == "lab-practice":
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
        raise RuntimeError(f"shard {suite}/{kind}/{tier}/{shard} failed:\nSTDOUT:\n{p.stdout[-2000:]}\nSTDERR:\n{p.stderr[-2000:]}")
    data = json.loads(Path(out_file).read_text("utf-8"))
    data["elapsed_s"] = round(time.time() - t0, 1)
    return data


@app.function(
    cpu=2,
    memory=4096,
    volumes={"/lab": lab_vol},
    timeout=10 * 60,
)
def save_report(report: dict[str, Any], out_rel: str = "/lab/v6-stage0b/shipped-v5-dev-baseline.json") -> str:
    out = Path(out_rel)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lab_vol.commit()
    return str(out)


def _aggregate_lab(shards_out: list[dict[str, Any]]) -> dict[str, Any]:
    results = [r for s in shards_out for r in s["results"]]
    oracle_misses = [m for s in shards_out for m in s["oracleMissDetails"]]
    engine_misses = [m for s in shards_out for m in s["engineMissDetails"]]
    planted = [r for r in results if r.get("source") != "realuser"]
    realuser = [r for r in results if r.get("source") == "realuser"]

    def _agg(rs: list[dict[str, Any]], variant: str) -> dict[str, Any]:
        vs = [r["variants"][variant] for r in rs if variant in r.get("variants", {})]
        recited_s = sum(r["recitedS"] for r in rs if variant in r.get("variants", {}))
        mistakes = sum(v["mistakes"] for v in vs)
        missed = sum(v["missed"] for v in vs)
        fw = sum(v["falseWarnings"] for v in vs)
        edits = sum(v["listener"]["edits"] for v in vs)
        ph = sum(v["listener"]["phonemes"] for v in vs)
        oracle_m = sum(r["checker"]["missed"] for r in rs if variant in r.get("variants", {}))
        oracle_fw = sum(r["checker"]["falseWarnings"] for r in rs if variant in r.get("variants", {}))
        by_cls: dict[str, dict[str, int]] = defaultdict(lambda: {"mistakes": 0, "missed": 0, "listener": 0, "tracker": 0, "checker": 0})
        for v in vs:
            for cls, c in v["byClass"].items():
                for k in ("mistakes", "missed", "listener", "tracker", "checker"):
                    by_cls[cls][k] += c[k]
        attr_m = {c: sum(v["attribution"][c]["missed"] for v in vs) for c in ("listener", "tracker", "checker")}
        attr_fw = {c: sum(v["attribution"][c]["falseWarnings"] for v in vs) for c in ("listener", "tracker", "checker")}
        return {
            "sessions": len(vs),
            "recited_minutes": round(recited_s / 60.0, 2),
            "mistakes": mistakes,
            "caught": mistakes - missed,
            "missed": missed,
            "recall": round((mistakes - missed) / mistakes, 4) if mistakes else None,
            "false_warnings": fw,
            "fw_per_5_min": round(fw * 300.0 / recited_s, 4) if recited_s else None,
            "wrong_calls_per_5_min": round((missed + fw) * 300.0 / recited_s, 4) if recited_s else None,
            "listener_per": round(edits / ph, 4) if ph else None,
            "oracle_checker_missed": oracle_m,
            "oracle_checker_fw": oracle_fw,
            "attribution_missed": attr_m,
            "attribution_fw": attr_fw,
            "by_class": dict(by_cls),
        }

    return {
        "model_sha": shards_out[0]["modelSha"],
        "verifier_sha": shards_out[0]["verifierSha"],
        "planted_phone": _agg(planted, "phone"),
        "planted_studio": _agg(planted, "studio"),
        "realuser_phone": _agg(realuser, "phone"),
        "oracle_miss_count": len(oracle_misses),
        "oracle_misses_by_class": dict(Counter(m["errorClass"] for m in oracle_misses)),
        "oracle_miss_details": oracle_misses,
        "engine_miss_count": len(engine_misses),
        "engine_misses_by_class": dict(Counter(m["errorClass"] for m in engine_misses)),
    }


def _aggregate_pron(shards_out: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    if str(ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(ROOT / "tools"))
    from v6_pron_agg import aggregate_pron_cases
    cases = [c for s in shards_out for c in s["cases"]]
    agg = aggregate_pron_cases(cases, kind)
    agg["shipped_version"] = shards_out[0].get("shippedVersion")
    agg["model_sha"] = shards_out[0]["modelSha"]
    agg["verifier_sha"] = shards_out[0]["verifierSha"]
    return agg


@app.local_entrypoint()
def main(pron_only: bool = False, split: str = "practice", out_name: str = ""):
    t0 = time.time()
    models_v3 = json.loads((ROOT / "packages/tilawa-core/src/models-v3.json").read_text("utf-8"))
    sha_map = {t["tier"]: t["sha256"] for t in models_v3["tiers"]}
    verifier_sha = models_v3["verifier"]["sha256"]

    src_tar = _pack_repo(ROOT)
    print(f"Packed repo ({len(src_tar) / 1e6:.2f} MB). Launching shipped v5 replay (split={split}, pron_only={pron_only})...")

    jobs = []
    for tier in ("full", "lite"):
        if not pron_only:
            for s in range(10):
                jobs.append(("lab", tier, run_replay_shard.spawn(src_tar, "lab-practice", tier, s, 10, "", sha_map[tier], verifier_sha, split)))
        for kind in ("pron-ff", "madd-recall", "final-harakah"):
            for s in range(4):
                jobs.append((kind, tier, run_replay_shard.spawn(src_tar, "pron-dev", tier, s, 4, kind, sha_map[tier], verifier_sha, split)))

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for tag, tier, call in jobs:
        grouped[(tag, tier)].append(call.get())

    fname = out_name or ("stage0b-v5-dev-baseline.json" if split == "practice" else f"stage5-v5-{split}-baseline.json")
    local_out = ROOT.parent.parent / f".scratch/v6/{fname}"
    if not local_out.parent.exists():
        local_out = ROOT / f".scratch/v6/{fname}"
        local_out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(local_out.read_text("utf-8")) if (pron_only and local_out.is_file()) else {}

    report = {
        "schema": "tilawa.v6.stage0b-shipped-v5-dev-baseline/1",
        "split": split,
        "elapsed_s": round(time.time() - t0, 1),
        "expected_shas": {"full": sha_map["full"], "lite": sha_map["lite"], "verifier": verifier_sha},
        "lab_v1_5_practice": prev.get("lab_v1_5_practice") if pron_only else {
            tier: _aggregate_lab(grouped[("lab", tier)]) for tier in ("full", "lite")
        },
        "pron_dev": {
            kind: {tier: _aggregate_pron(grouped[(kind, tier)], kind) for tier in ("full", "lite")}
            for kind in ("pron-ff", "madd-recall", "final-harakah")
        },
    }
    vol_path = save_report.remote(report, f"/lab/v6-stage0b/{fname}")
    local_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n=== Stage 0B Complete in {report['elapsed_s']}s (saved {vol_path} & {local_out}) ===")
    if report.get("lab_v1_5_practice"):
        for tier in ("full", "lite"):
            p = report["lab_v1_5_practice"][tier]["planted_phone"]
            print(
                f"[lab-v1.5 practice phone | v5 {tier.upper()}] "
                f"caught {p['caught']}/{p['mistakes']} (missed {p['missed']}, recall {p['recall']}), "
                f"FW {p['false_warnings']} ({p['fw_per_5_min']}/5m), PER {p['listener_per']}, "
                f"oracle checker misses: {p['oracle_checker_missed']}"
            )
    for kind in ("pron-ff", "madd-recall", "final-harakah"):
        for tier in ("full", "lite"):
            d = report["pron_dev"][kind][tier]
            print(
                f"[{kind} | v5 {tier.upper()}] missing={d['missing_audio']} "
                f"studio FW={d['studio_fw_distinct_words']}w ({d['studio_fw_events']} ev, {d['studio_fw_pct_words']}% w, {d['studio_fw_per_5m']}/5m), "
                f"exact={d['error_hits_exact_site_and_class']}/{d['error_cases']} (site_any={d['error_hits_site_any_class']}, wrong_cls={d['error_wrong_class_on_site_fw']}, other_fw={d['error_other_word_fw_distinct']}), "
                f"audible={d['audible_hits_exact']}/{d['audible_cases']}, ctrl_fw={d['control_fw_distinct_words']}w/{d['control_cases']}"
            )
