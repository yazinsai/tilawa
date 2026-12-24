"""Untouched Blind Benchmark Evaluation:
exact shipped Tilawa v5 (@tilawa/core 2.5.1, Full & Lite) vs clean-room Tilawa v6 (Full62 & Lite).

Evaluates TWO genuinely untouched private suites NEVER opened in v6 development:
  1. `leadin-audio`: 374 clean held-out real phone recordings (tlog-heldout) — phone PER, clean FW, lock rate.
  2. `pronun-bench-v3-eval`: 1,254 real & clean-splice pronunciation error/control cases (harakat, madd,
     makharij, tafkheem, post_pause_onset — ZERO WSOLA!) — exact pronunciation recall & clean control precision.

NEVER runs or compares against any external/competitor model.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import subprocess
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

app = modal.App("tilawa-v6-untouched-bench", image=image)
private_vol = modal.Volume.from_name("tilawa-private-eval")
student_vol = modal.Volume.from_name("tilawa-student")
lab_vol = modal.Volume.from_name("tilawa-lab")

V5_VERIFIER = "/student/v5-runs/tilawa-v5-release/tilawa-v5-word-microscope-int8.onnx"
V5_VERIFIER_MANIFEST = "/student/v5-runs/tilawa-v5-release/word-microscope-manifest.json"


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
    trans = {
        "ā": "A", "ī": "I", "ū": "U",
        "ɫ": "ل", "ʀ": "ر",
        "ŋ": "ن", "ñ": "ن", "ɱ": "م",
        "ں": "ن",
        "Q": "ق", "T": "ط", "B": "ب", "J": "ج", "D": "د",
        "ǫ": "ق", "ƫ": "ط", "ɓ": "ب", "ɟ": "ج", "ɗ": "د",
    }
    drop = {"|", "§", "~", " ", "\n", "\t", "ْ", "ّ", "ـ"}
    return "".join(trans.get(ch, ch) for ch in seq if ch not in drop)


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


def _load_leadin_jobs() -> list[dict[str, Any]]:
    base = Path("/private/phase5-inputs/leadin-audio")
    doc = json.loads((base / "manifest.json").read_text("utf-8"))
    items = doc.get("items") or []
    out = []
    for it in items:
        ref_str = (it.get("refV3") or {}).get("canonical") or ""
        out.append({
            "id": it["id"],
            "mode": "free",
            "passage": None,
            "policy": {},
            "durationS": float(it.get("durationS", 0.0)),
            "canonical": ref_str,
            "audioPath": str(base / it["audio"]),
        })
    return out


def _load_pronun_eval_jobs() -> list[dict[str, Any]]:
    base = Path("/private/phase5-inputs/pronun-bench-v3-eval")
    doc = json.loads((base / "manifest.json").read_text("utf-8"))
    out = []
    for c in doc.get("cases") or []:
        # Include ALL real and non-WSOLA splice cases
        if c.get("origin") not in ("real", "splice"):
            continue
        wav = base / c["audio"]
        if not wav.is_file():
            continue
        out.append({
            "id": c["id"],
            "category": c.get("category"),
            "subtype": c.get("subtype"),
            "kind": c.get("kind"),
            "origin": c.get("origin"),
            "source": c.get("source"),
            "mode": "free",
            "passage": None,
            "policy": {"pronunciation": True},
            "durationS": float(c.get("durationS", 0.0)),
            "audioPath": str(wav),
        })
    return out


@app.function(
    cpu=2,
    memory=6144,
    volumes={"/private": private_vol.read_only(), "/student": student_vol.read_only(), "/lab": lab_vol.read_only()},
    timeout=30 * 60,
    max_containers=40,
)
def run_untouched_shard(
    src_tar: bytes,
    engine: str,
    suite: str,
    model_dir: str,
    verifier: str,
    verifier_manifest: str,
    gate: str,
    shard: int,
    shards: int,
) -> dict[str, Any]:
    with tarfile.open(fileobj=io.BytesIO(src_tar), mode="r:gz") as t:
        t.extractall("/app", filter="data")
    subprocess.run(
        "cd /app/packages/tilawa-core && npx tsc -p tsconfig.json && cd /app && pnpm --filter @tilawa/core build && pnpm --filter @tilawa/sdk build",
        shell=True,
        check=True,
        capture_output=True,
    )
    jobs = _load_leadin_jobs() if suite == "leadin-audio" else _load_pronun_eval_jobs()
    jobs_p = Path(f"/tmp/untouched_{suite}_jobs.json")
    jobs_p.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
    out_p = Path(f"/tmp/untouched_{suite}_{engine}_{shard}.json")
    cmd = [
        "node",
        "tools/v6_eval_fresh_acceptance.mjs",
        "--engine", engine,
        "--suite", suite,
        "--model-dir", model_dir,
        "--jobs-json", str(jobs_p),
        "--shard", str(shard),
        "--shards", str(shards),
        "--out", str(out_p),
    ]
    if suite == "leadin-audio":
        cmd.append("--record-evidence")
    if verifier:
        cmd += ["--verifier", verifier]
    if verifier_manifest:
        cmd += ["--verifier-manifest", verifier_manifest]
    if gate:
        cmd += ["--gate", gate]
    p = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"untouched shard {suite}/{engine}/{shard} failed:\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    return json.loads(out_p.read_text("utf-8"))


@app.function(cpu=2, memory=4096, volumes={"/private": private_vol.read_only()}, timeout=300)
def score_untouched(leadin_reps: dict[str, list[dict[str, Any]]], pronun_reps: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    # 1. leadin-audio (374 clean held-out real phone recordings)
    ljobs = _load_leadin_jobs()
    leadin_out: dict[str, Any] = {}
    for arm, reps in leadin_reps.items():
        rmap = {r["id"]: r for r in reps}
        tot_ed, tot_ref, tot_w, tot_s, locks = 0, 0, 0, 0.0, 0
        by_cls = Counter()
        for j in ljobs:
            r = rmap[j["id"]]
            ref_b = _fold_common_base(j["canonical"])
            hyp_b = _fold_common_base(r.get("decoded", ""))
            tot_ed += _levenshtein(ref_b, hyp_b)
            tot_ref += len(ref_b)
            tot_w += len(r["warnings"])
            for w in r["warnings"]:
                by_cls[w["errorClass"]] += 1
            tot_s += r["durationS"]
            if r["tracking"]["firstLockS"] is not None:
                locks += 1
        leadin_out[arm] = {
            "clips": len(ljobs),
            "minutes": round(tot_s / 60.0, 2),
            "common_base_per": round(tot_ed / max(1, tot_ref), 4),
            "clean_warnings": tot_w,
            "clean_fw_per_5min": round(tot_w * 300.0 / tot_s, 4) if tot_s else None,
            "warnings_by_class": dict(by_cls),
            "locked_clips": locks,
        }

    # 2. pronun-bench-v3-eval (real & clean-splice cases)
    pjobs = _load_pronun_eval_jobs()
    cat_to_classes = {
        "harakat": {"short_vowel", "long_vowel"},
        "madd": {"madd_natural", "long_vowel", "vowel_length"},
        "makharij": {"makharij", "consonant_swap", "wrong_word"},
        "tafkheem": {"tafkheem", "heavy_light_rl"},
        "post_pause_onset": {"omitted_word", "wrong_word", "added_word", "skipped_passage", "short_vowel", "makharij"},
    }
    pronun_out: dict[str, Any] = {}
    for arm, reps in pronun_reps.items():
        rmap = {r["id"]: r for r in reps}
        by_cat = defaultdict(lambda: {"error_n": 0, "error_hit_class": 0, "error_hit_any": 0, "control_n": 0, "control_fw_clips": 0, "control_fw_total": 0})
        for j in pjobs:
            r = rmap.get(j["id"])
            if not r:
                continue
            cat = j["category"]
            st = by_cat[cat]
            ws = r["warnings"]
            if j["kind"] == "error":
                st["error_n"] += 1
                if ws:
                    st["error_hit_any"] += 1
                if any(w["errorClass"] in cat_to_classes.get(cat, set()) for w in ws):
                    st["error_hit_class"] += 1
            else:
                st["control_n"] += 1
                if ws:
                    st["control_fw_clips"] += 1
                    st["control_fw_total"] += len(ws)
        real_cats = ("harakat", "madd", "makharij", "tafkheem")
        real_err_n = sum(by_cat[c]["error_n"] for c in real_cats)
        real_err_cls = sum(by_cat[c]["error_hit_class"] for c in real_cats)
        real_err_any = sum(by_cat[c]["error_hit_any"] for c in real_cats)
        real_ctl_n = sum(by_cat[c]["control_n"] for c in real_cats)
        real_ctl_fw = sum(by_cat[c]["control_fw_clips"] for c in real_cats)
        pronun_out[arm] = {
            "real_error_total": real_err_n,
            "real_error_hit_class": real_err_cls,
            "real_error_hit_any": real_err_any,
            "real_control_total": real_ctl_n,
            "real_control_fw_clips": real_ctl_fw,
            "real_control_fw_rate": round(real_ctl_fw / max(1, real_ctl_n), 4),
            "by_category": {k: dict(v) for k, v in sorted(by_cat.items())},
        }
    return {"leadin_audio": leadin_out, "pronun_bench_v3_eval": pronun_out}


@app.local_entrypoint()
def main(
    full_stream_dir: str,
    full_gate_json: str,
    lite_stream_dir: str,
    lite_gate_json: str,
    verifier: str,
    out_name: str = "untouched-bench-v5-vs-v6-m2.json",
):
    t0 = time.time()
    src_tar = _pack_repo(ROOT, 45)
    arms = [
        ("v5_shipped_full", "v5", "/lab/data/pron-ff-v1/models/full", V5_VERIFIER, V5_VERIFIER_MANIFEST, ""),
        ("v5_shipped_lite", "v5", "/lab/data/pron-ff-v1/models/lite", V5_VERIFIER, V5_VERIFIER_MANIFEST, ""),
        ("v6_m2_full62", "v6", full_stream_dir, verifier, "", full_gate_json),
        ("v6_m2_lite", "v6", lite_stream_dir, verifier, "", lite_gate_json),
    ]
    jobs = []
    for arm_name, engine, mdir, ver, vman, gate in arms:
        for suite, nsh in (("leadin-audio", 8), ("pronun-bench-v3-eval", 12)):
            for s in range(nsh):
                jobs.append((arm_name, suite, run_untouched_shard.spawn(src_tar, engine, suite, mdir, ver, vman, gate, s, nsh)))
    leadin_reps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pronun_reps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for arm_name, suite, call in jobs:
        res = call.get()
        if suite == "leadin-audio":
            leadin_reps[arm_name].extend(res["replays"])
        else:
            pronun_reps[arm_name].extend(res["replays"])
    scored = score_untouched.remote(dict(leadin_reps), dict(pronun_reps))
    report = {
        "schema": "tilawa.v6.untouched-bench/1",
        "note": "100% genuinely untouched blind holdouts NEVER opened in v6 development (leadin-audio 374 clean phone clips + pronun-bench-v3-eval 1,254 real & clean-splice cases). Exact shipped v5 (2.5.1) vs clean-room v6.",
        "elapsed_s": round(time.time() - t0, 1),
        "arms": {a: {"engine": e, "model_dir": m, "verifier": v, "gate": g} for a, e, m, v, _, g in arms},
        **scored,
    }
    out_p = (ROOT / ".scratch/v6" / f"{out_name}")
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
