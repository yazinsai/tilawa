"""20-second Modal diagnostic: verify CTC Viterbi word spans + optimal shift10 on 3 clean pron-ff studio clips."""

from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import tarfile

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

app = modal.App("tilawa-v6-align-diag", image=image)
lab_vol = modal.Volume.from_name("tilawa-lab")
student_vol = modal.Volume.from_name("tilawa-student")


def _pack_repo(root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for prefix in ("packages/core", "packages/sdk", "tools/v6_eval_dev_integrated.mjs", "tools/v6_pron_eval_utils.mjs"):
            p = root / prefix
            if p.is_file():
                t.add(p, arcname=prefix)
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file() and "node_modules" not in f.parts and ".git" not in f.parts and "dist" not in f.parts:
                        rel = str(f.relative_to(root))
                        if rel.endswith((".ts", ".js", ".mjs", ".json")):
                            if "assets/ref-" in rel and not rel.endswith("ref-v6-45.json"):
                                continue
                            t.add(f, arcname=rel)
    return buf.getvalue()


@app.function(cpu=4, memory=6144, volumes={"/lab": lab_vol, "/student": student_vol}, timeout=10 * 60)
def run_diag(src_tar: bytes) -> dict:
    with tarfile.open(fileobj=io.BytesIO(src_tar), mode="r:gz") as t:
        t.extractall("/app", filter="data")
    subprocess.run("cd /app && pnpm --filter @tilawa/core build && pnpm --filter @tilawa/sdk build", shell=True, check=True, capture_output=True)

    # Pick first 3 practice studio cases from pron-ff-v1
    cases = json.loads(Path("/lab/data/pron-ff-v1/cases.json").read_text("utf-8"))["cases"]
    studio3 = [c for c in cases if c.get("split") == "practice" and c.get("set") == "studio"][:3]
    mini = Path("/tmp/mini_pron.json")
    mini.write_text(json.dumps({"cases": studio3}), encoding="utf-8")

    results = {}
    for shift in (-2, 0):
        out_f = f"/tmp/diag_s{shift}.json"
        cmd = [
            "node", "tools/v6_eval_dev_integrated.mjs",
            "--suite", "pron-dev",
            "--stream-dir", "/student/v6-runs/pilot1a-v6-45-c16r0/onnx-c16-l128-r0-int8",
            "--verifier", "/student/v6-runs/pilot1b-v6-45-ctxmask/pilot1b-v6-45-ctxmask-int8.onnx",
            "--variant", "45",
            "--split", "practice",
            "--kind", "pron-ff",
            "--cases", str(mini),
            "--base", "/lab/data/pron-ff-v1",
            f"--shift10={shift}",
            "--diag-clips", "2",
            "--out", out_f,
        ]
        p = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"shift={shift} failed:\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")
        doc = json.loads(Path(out_f).read_text("utf-8"))
        tot_w = sum(c["words"] for c in doc["cases"])
        fw_w = sum(len({n["at"] for n in c["pronConfirmed"]}) for c in doc["cases"])
        fw_ev = sum(len(c["pronConfirmed"]) for c in doc["cases"])
        results[f"shift={shift}"] = {
            "words": tot_w,
            "fw_distinct_words": fw_w,
            "fw_pct": round(100.0 * fw_w / max(1, tot_w), 2),
            "fw_events": fw_ev,
            "stderr_diag": p.stderr[-1800:],
        }
    return results


@app.local_entrypoint()
def main():
    res = run_diag.remote(_pack_repo(ROOT))
    for k, v in res.items():
        print(f"\n=== {k}: {v['fw_distinct_words']}/{v['words']} ({v['fw_pct']}%) | events={v['fw_events']} ===")
        print(v["stderr_diag"])
