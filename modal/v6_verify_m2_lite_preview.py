"""Step 4 Verification: Untouched Continuous Exam (16 exam reciters) + Live Long-Phone Pronunciation Preview Test.

Runs head-to-head exact shipped Tilawa v5 Lite (`@tilawa/core` 2.5.1) vs live frozen v6 M2 Lite (`createV6Session`) on:
  1. `fresh_cont_exam`: ~500+ clean minutes of genuinely UNTOUCHED `exam`-split mp3quran full-surah recordings
     across all 16 exam reciters (explicitly excluding every `(reciterId, surah)` used in `lab-exam` AND
     dropping `excluded` ayahs ±1 by audio time, counting strictly clean spoken minutes!).
  2. `live_long_phone_pron`: long real-phone recordings from `lab-v1.5` (`exam` split, `phone` audio) with
     `policy: { pronunciation: true }`, counting distinct live confirmed warnings (memorization vs pronunciation)
     to verify zero duplicate firing and clean live preview behavior.
"""

from __future__ import annotations

from collections import defaultdict
import io
import json
from pathlib import Path
import re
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

app = modal.App("tilawa-v6-verify-m2-lite-preview", image=image)
lab_vol = modal.Volume.from_name("tilawa-lab")
student_vol = modal.Volume.from_name("tilawa-student")


def _pack_repo(root: Path, variant: int = 45) -> bytes:
    buf = io.BytesIO()
    keep_ref = f"ref-v6-{variant}.json"
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for prefix in ("packages/core", "packages/sdk", "packages/tilawa-core", "tools/v6_dump_continuous_practice.mjs"):
            p = root / prefix
            if p.is_file():
                t.add(p, arcname=prefix)
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file() and "node_modules" not in f.parts and ".git" not in f.parts and "dist" not in f.parts:
                        rel = str(f.relative_to(root))
                        if rel.endswith((".ts", ".js", ".mjs", ".json")):
                            if "packages/core/assets/ref-" in rel and not rel.endswith(keep_ref):
                                continue
                            t.add(f, arcname=rel)
    return buf.getvalue()


@app.function(cpu=1, memory=2048, volumes={"/lab": lab_vol}, timeout=120)
def build_verification_manifests(
    exam_target_clean_minutes: float = 550.0,
    phone_max_clips: int = 12,
    skip_first_per_reciter: int = 0,
) -> dict[str, Any]:
    lab_manifest = json.loads(Path("/lab/data/lab-v1.5/manifest-v1.json").read_text("utf-8"))
    lab_base = Path("/lab/data/lab-v1.5")

    exam_used_pairs: set[tuple[str, int]] = set()
    long_phone_items: list[dict[str, Any]] = []
    for entry in lab_manifest.get("sessions", []):
        if entry.get("split") != "exam":
            continue
        sess = entry.get("session")
        if isinstance(sess, str):
            sp = lab_base / sess
            if sp.is_file():
                sess = json.loads(sp.read_text("utf-8"))
        if not isinstance(sess, dict):
            continue
        spk = str(sess.get("speaker") or "")
        m = re.search(r"(\d+)$", spk)
        rid = m.group(1) if m else ""
        for seg in sess.get("segments") or []:
            ma = re.search(r"mp3quran/(\d+)/0*(\d+)", str(seg.get("audio") or ""))
            if ma:
                exam_used_pairs.add((ma.group(1), int(ma.group(2))))
        if rid:
            for span in sess.get("spans") or []:
                for ek in ("from", "to"):
                    wr = span.get(ek)
                    if isinstance(wr, dict) and wr.get("surah"):
                        exam_used_pairs.add((rid, int(wr["surah"])))
            for w in sess.get("words") or []:
                at = w.get("at")
                if isinstance(at, dict) and at.get("surah"):
                    exam_used_pairs.add((rid, int(at["surah"])))

        # Collect longest real-phone exam sessions for live pronunciation distinct-warning stress test
        rel_phone = (entry.get("audio") or {}).get("phone")
        if rel_phone:
            wav_p = lab_base / rel_phone
            dur = float(sess.get("durationS") or 0.0)
            if wav_p.is_file() and dur >= 180.0:
                long_phone_items.append({
                    "id": entry["id"],
                    "speaker": spk,
                    "wav": str(wav_p),
                    "cleanSeconds": round(dur, 2),
                    "plantedMistakes": len(sess.get("events") or []),
                    "excludedIntervalsS": [],
                })

    long_phone_items.sort(key=lambda x: (-x["cleanSeconds"], x["id"]))
    long_phone_sel = long_phone_items[:phone_max_clips]

    # Build untouched continuous exam mp3quran recordings (split == "exam", disjoint from lab-exam)
    mp3_base = Path("/lab/data/sources/mp3quran")
    by_reciter: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_exam = 0
    excluded_overlap = 0
    for rdir in sorted(mp3_base.iterdir()):
        if not rdir.is_dir():
            continue
        rid = rdir.name
        for af in sorted(rdir.glob("*.align.json")):
            doc = json.loads(af.read_text("utf-8"))
            if doc.get("split") != "exam":
                continue
            surah = int(doc["surah"])
            wav_p = Path("/lab/data") / doc["audio"]
            if not wav_p.is_file():
                continue
            seen_exam += 1
            if (rid, surah) in exam_used_pairs:
                excluded_overlap += 1
                continue
            ayahs = doc.get("ayahs", [])
            excl_nums: set[int] = set()
            for a in ayahs:
                if a.get("excluded"):
                    an = int(a["ayah"])
                    excl_nums.update((an - 1, an, an + 1))
            excl_intervals: list[list[float]] = []
            clean_s = 0.0
            for a in ayahs:
                an = int(a["ayah"])
                s0, s1 = a.get("startS"), a.get("endS")
                if s0 is None or s1 is None or s1 <= s0:
                    continue
                if an in excl_nums:
                    excl_intervals.append([round(float(s0), 3), round(float(s1), 3)])
                else:
                    clean_s += float(s1) - float(s0)
            if clean_s < 30.0:
                continue
            by_reciter[rid].append({
                "id": f"mp3quran-exam-{rid}-s{surah:03d}",
                "speaker": f"lab-reciter:{rid}",
                "reciterId": rid,
                "surah": surah,
                "wav": str(wav_p),
                "cleanSeconds": round(clean_s, 2),
                "excludedIntervalsS": excl_intervals,
            })

    for rid in by_reciter:
        by_reciter[rid].sort(key=lambda x: (-x["cleanSeconds"], x["surah"]))
        if skip_first_per_reciter > 0:
            by_reciter[rid] = by_reciter[rid][skip_first_per_reciter:]

    selected_exam: list[dict[str, Any]] = []
    tot_exam_s = 0.0
    reciters = sorted(by_reciter.keys())
    idx = 0
    while tot_exam_s < exam_target_clean_minutes * 60.0:
        progressed = False
        for rid in reciters:
            if idx < len(by_reciter[rid]):
                it = by_reciter[rid][idx]
                selected_exam.append(it)
                tot_exam_s += it["cleanSeconds"]
                progressed = True
                if tot_exam_s >= exam_target_clean_minutes * 60.0:
                    break
        if not progressed:
            break
        idx += 1

    return {
        "fresh_cont_exam": {
            "seen_exam_files": seen_exam,
            "excluded_lab_exam_overlap": excluded_overlap,
            "selected_recordings": len(selected_exam),
            "selected_reciters": sorted({x["reciterId"] for x in selected_exam}),
            "selected_clean_minutes": round(tot_exam_s / 60.0, 2),
            "items": selected_exam,
        },
        "live_long_phone_pron": {
            "selected_recordings": len(long_phone_sel),
            "total_minutes": round(sum(x["cleanSeconds"] for x in long_phone_sel) / 60.0, 2),
            "total_planted_mistakes": sum(x["plantedMistakes"] for x in long_phone_sel),
            "items": long_phone_sel,
        },
    }


@app.function(
    cpu=2,
    memory=6144,
    volumes={"/lab": lab_vol, "/student": student_vol},
    timeout=30 * 60,
    max_containers=40,
)
def run_verify_shard(
    src_tar: bytes,
    suite_name: str,
    engine: str,
    model_dir: str,
    verifier_onnx: str,
    verifier_manifest: str,
    gate_json_bytes: bytes,
    jobs_json_bytes: bytes,
    pronunciation: bool,
    shard: int,
    shards: int,
) -> dict[str, Any]:
    t0 = time.time()
    with tarfile.open(fileobj=io.BytesIO(src_tar), mode="r:gz") as t:
        t.extractall("/app", filter="data")
    subprocess.run(
        "cd /app && pnpm --filter @tilawa/core build && pnpm --filter @tilawa/sdk build && (cd packages/tilawa-core && npm run build)",
        shell=True,
        check=True,
        capture_output=True,
    )
    jobs_path = Path(f"/tmp/ver_jobs_{suite_name}_{shard}.json")
    jobs_path.write_bytes(jobs_json_bytes)
    out_path = Path(f"/tmp/ver_out_{suite_name}_{engine}_{shard}.json")
    gate_path = Path(f"/tmp/ver_gate_{shard}.json")
    if gate_json_bytes:
        gate_path.write_bytes(gate_json_bytes)

    cmd = [
        "node",
        "tools/v6_dump_continuous_practice.mjs",
        "--engine", engine,
        "--model-dir", model_dir,
        "--jobs-json", str(jobs_path),
        "--shard", str(shard),
        "--shards", str(shards),
        "--out", str(out_path),
    ]
    if verifier_onnx:
        cmd += ["--verifier", verifier_onnx]
    if verifier_manifest:
        cmd += ["--verifier-manifest", verifier_manifest]
    if gate_json_bytes:
        cmd += ["--gate", str(gate_path)]
    if pronunciation:
        cmd.append("--pronunciation")

    p = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"verify shard {suite_name}/{engine}/{shard} failed:\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")
    return {
        "suite": suite_name,
        "engine": engine,
        "shard": shard,
        "elapsed_s": round(time.time() - t0, 1),
        "summary": json.loads(out_path.read_text("utf-8")),
    }


@app.local_entrypoint()
def main(
    stream_dir: str = "/student/v6-runs/v6-m2-lite-45/onnx-c16-l128-r0-int8",
    verifier: str = "/student/v6-runs/v6-m2-verifier-45/v6-m2-verifier-45-int8.onnx",
    gate_local: str = "",
    exam_clean_minutes: float = 550.0,
    skip_first_per_reciter: int = 0,
    out_json: str = "verify-m2-lite-cont-preview.json",
    only_exam: bool = False,
    v6_only: bool = False,
):
    t0 = time.time()
    scratch_v6 = ROOT.parent.parent / ".scratch/v6"
    gate_p = Path(gate_local) if gate_local else (scratch_v6 / "gate-m2-lite-cont-calibrated.json")
    gate_bytes = gate_p.read_bytes()

    mans = build_verification_manifests.remote(exam_clean_minutes, 12, skip_first_per_reciter)
    print("[manifests]", json.dumps({
        "fresh_cont_exam": {k: v for k, v in mans["fresh_cont_exam"].items() if k != "items"},
        "live_long_phone_pron": {k: v for k, v in mans["live_long_phone_pron"].items() if k != "items"},
    }, indent=2))

    src_tar = _pack_repo(ROOT, 45)
    v5_model = "/lab/data/pron-ff-v1/models/lite"
    v5_wm = "/student/v5-runs/tilawa-v5-release/tilawa-v5-word-microscope-int8.onnx"
    v5_wm_man = "/student/v5-runs/tilawa-v5-release/word-microscope-manifest.json"

    exam_bytes = json.dumps(mans["fresh_cont_exam"]).encode("utf-8")
    phone_bytes = json.dumps(mans["live_long_phone_pron"]).encode("utf-8")

    exam_shards = 12
    phone_shards = 6
    calls: dict[str, list[Any]] = {
        "exam_v6": [run_verify_shard.spawn(src_tar, "fresh_cont_exam", "v6", stream_dir, verifier, "", gate_bytes, exam_bytes, False, s, exam_shards) for s in range(exam_shards)],
    }
    if not v6_only:
        calls["exam_v5"] = [run_verify_shard.spawn(src_tar, "fresh_cont_exam", "v5", v5_model, "", "", b"", exam_bytes, False, s, exam_shards) for s in range(exam_shards)]
    if not only_exam:
        if not v6_only:
            calls["phone_v5"] = [run_verify_shard.spawn(src_tar, "live_long_phone_pron", "v5", v5_model, v5_wm, v5_wm_man, b"", phone_bytes, True, s, phone_shards) for s in range(phone_shards)]
        calls["phone_v6"] = [run_verify_shard.spawn(src_tar, "live_long_phone_pron", "v6", stream_dir, verifier, "", gate_bytes, phone_bytes, True, s, phone_shards) for s in range(phone_shards)]

    MEM_SET = {"wrong_word", "omitted_word", "added_word", "skipped_passage"}

    def _agg(clist, label):
        tot_clean_s = 0.0
        tot_raw_s = 0.0
        tot_conf = 0
        tot_live = 0
        by_cls: dict[str, int] = defaultdict(int)
        recs = []
        for c in clist:
            r = c.get()
            sm = r["summary"]
            tot_clean_s += sm["cleanSeconds"]
            tot_raw_s += sm["rawSeconds"]
            tot_conf += sm["confirmedClean"]
            tot_live += sm["distinctLiveConfirmed"]
            for k, v in sm["byClass"].items():
                by_cls[k] += v
            recs.extend(sm["perRecording"])
        clean_m = tot_clean_s / 60.0
        mem_tot = sum(v for k, v in by_cls.items() if k in MEM_SET)
        pron_tot = sum(v for k, v in by_cls.items() if k not in MEM_SET)
        return {
            "label": label,
            "recordings": len(recs),
            "raw_minutes": round(tot_raw_s / 60.0, 2),
            "clean_minutes": round(clean_m, 2),
            "confirmed_total": tot_conf,
            "distinct_live_confirmed": tot_live,
            "memorization_warnings": mem_tot,
            "pronunciation_warnings": pron_tot,
            "warnings_per_5min": round(tot_conf * 5.0 / max(1e-6, clean_m), 4),
            "mem_per_5min": round(mem_tot * 5.0 / max(1e-6, clean_m), 4),
            "pron_per_5min": round(pron_tot * 5.0 / max(1e-6, clean_m), 4),
            "warnings_by_class": dict(by_cls),
            "per_recording": recs,
        }

    out = {
        "schema": "tilawa.v6.verify-m2-lite-preview/1",
        "elapsed_s": round(time.time() - t0, 1),
        "gate_file": str(gate_p),
        "fresh_cont_exam_meta": {k: v for k, v in mans["fresh_cont_exam"].items() if k != "items"},
        "live_long_phone_pron_meta": {k: v for k, v in mans["live_long_phone_pron"].items() if k != "items"},
        "fresh_cont_exam": {
            **({} if v6_only else {"v5_shipped_lite": _agg(calls["exam_v5"], "v5_shipped_lite")}),
            "v6_m3_lite": _agg(calls["exam_v6"], "v6_m3_lite"),
        },
        "live_long_phone_pron": {} if only_exam else {
            **({} if v6_only else {"v5_shipped_lite": _agg(calls["phone_v5"], "v5_shipped_lite")}),
            "v6_m3_lite": _agg(calls["phone_v6"], "v6_m3_lite"),
        },
    }
    dest = scratch_v6 / out_json
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== VERIFICATION SUMMARY ===")
    print(json.dumps({
        "fresh_cont_exam": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_recording"}
            for k, v in out["fresh_cont_exam"].items()
        },
        "live_long_phone_pron": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_recording"}
            for k, v in out["live_long_phone_pron"].items()
        },
    }, indent=2))
