"""Step 3: Clean Continuous Practice Calibration (Disjoint mp3quran practice surahs >= 1,500 clean min).

Zero exam leakage & zero lab-practice audio overlap:
  - Uses ONLY `split == "practice"` full-surah recordings from `/lab/data/sources/mp3quran/`.
  - Explicitly excludes every `(reciterId, surah)` used as a source in `lab-v1.5/manifest-v1.json`.
  - Excludes every ayah marked `excluded` PLUS ±1 neighboring ayah by audio timestamp, counting
    strictly clean non-excluded spoken minutes.
  - Runs BOTH exact shipped v5 Lite (`@tilawa/core` 2.5.1) AND live `createV6Session` M2 Lite
    on the EXACT same recordings across all 16 canonical practice reciters.
  - Fits speaker-disjoint 5-fold CV channel-invariant dual-domain memorization gates
    (`tools/v6_calibrate_gate.py:fit_memorization_dual_domain_cv`) and merges with existing
    M2 Lite pronunciation gates into a frozen candidate gate JSON.
"""

from __future__ import annotations

from collections import defaultdict
import gzip
import io
import json
from pathlib import Path
import re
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

fit_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "scipy")
    .add_local_file(ROOT / "tools/v6_calibrate_gate.py", "/cal/v6_calibrate_gate.py")
    .add_local_file(ROOT / "docs/benchmarks/lab-reciters-v1.json", "/cal/lab-reciters-v1.json")
)

app = modal.App("tilawa-v6-cont-practice-cal", image=image)
lab_vol = modal.Volume.from_name("tilawa-lab")
student_vol = modal.Volume.from_name("tilawa-student")
V5_MODELS_BASE = "/student/v6-eval-v5-251"


def _pack_repo(root: Path, variant: int = 45) -> bytes:
    buf = io.BytesIO()
    keep_ref = f"ref-v6-{variant}.json"
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for prefix in (
            "packages/core",
            "packages/sdk",
            "packages/tilawa-core",
            "tools/v6_dump_continuous_practice.mjs",
        ):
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


def _extract_lab_used_pairs(split: str = "practice") -> set[tuple[str, int]]:
    """Extract every (reciterId, surah) pair referenced by `lab-v1.5/manifest-v1.json` in `split`."""
    lab_manifest = json.loads(Path("/lab/data/lab-v1.5/manifest-v1.json").read_text("utf-8"))
    lab_base = Path("/lab/data/lab-v1.5")
    used_pairs: set[tuple[str, int]] = set()
    for entry in lab_manifest.get("sessions", []):
        if entry.get("split") != split:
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
            aud = str(seg.get("audio") or "")
            ma = re.search(r"mp3quran/(\d+)/0*(\d+)", aud)
            if ma:
                used_pairs.add((ma.group(1), int(ma.group(2))))
        if rid:
            for span in sess.get("spans") or []:
                for end_k in ("from", "to"):
                    wr = span.get(end_k)
                    if isinstance(wr, dict) and wr.get("surah"):
                        used_pairs.add((rid, int(wr["surah"])))
            for w in sess.get("words") or []:
                at = w.get("at")
                if isinstance(at, dict) and at.get("surah"):
                    used_pairs.add((rid, int(at["surah"])))
    return used_pairs


def _build_disjoint_practice_jobs(
    target_clean_minutes: float = 1700.0,
    already_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Select >= target_clean_minutes of clean practice full surahs disjoint from lab-v1.5 practice sources."""
    already_ids = already_ids or set()
    used_pairs = _extract_lab_used_pairs("practice")

    mp3_base = Path("/lab/data/sources/mp3quran")
    by_reciter: dict[str, list[dict[str, Any]]] = defaultdict(list)
    total_avail_files = 0
    excluded_overlap_files = 0
    for rdir in sorted(mp3_base.iterdir()):
        if not rdir.is_dir():
            continue
        rid = rdir.name
        for af in sorted(rdir.glob("*.align.json")):
            doc = json.loads(af.read_text("utf-8"))
            if doc.get("split") != "practice":
                continue
            surah = int(doc["surah"])
            wav_p = Path("/lab/data") / doc["audio"]
            if not wav_p.is_file():
                continue
            total_avail_files += 1
            if (rid, surah) in used_pairs:
                excluded_overlap_files += 1
                continue
            rec_id = f"mp3quran-{rid}-s{surah:03d}"
            if rec_id in already_ids:
                continue

            ayahs = doc.get("ayahs", [])
            excl_ayah_nums: set[int] = set()
            for a in ayahs:
                if a.get("excluded"):
                    an = int(a["ayah"])
                    excl_ayah_nums.update((an - 1, an, an + 1))

            excl_intervals: list[list[float]] = []
            clean_s = 0.0
            for a in ayahs:
                an = int(a["ayah"])
                s0 = a.get("startS")
                s1 = a.get("endS")
                if s0 is None or s1 is None or s1 <= s0:
                    continue
                if an in excl_ayah_nums:
                    excl_intervals.append([round(float(s0), 3), round(float(s1), 3)])
                else:
                    clean_s += float(s1) - float(s0)

            if clean_s < 30.0:
                continue
            by_reciter[rid].append({
                "id": f"mp3quran-{rid}-s{surah:03d}",
                "speaker": f"lab-reciter:{rid}",
                "reciterId": rid,
                "surah": surah,
                "wav": str(wav_p),
                "cleanSeconds": round(clean_s, 2),
                "excludedIntervalsS": excl_intervals,
            })

    # Round-robin across all 16 practice reciters (preferring medium/long surahs evenly) until >= target_clean_minutes!
    for rid in by_reciter:
        by_reciter[rid].sort(key=lambda x: (-x["cleanSeconds"], x["surah"]))

    selected: list[dict[str, Any]] = []
    tot_clean_s = 0.0
    reciters = sorted(by_reciter.keys())
    idx = 0
    while tot_clean_s < target_clean_minutes * 60.0:
        progressed = False
        for rid in reciters:
            if idx < len(by_reciter[rid]):
                item = by_reciter[rid][idx]
                selected.append(item)
                tot_clean_s += item["cleanSeconds"]
                progressed = True
                if tot_clean_s >= target_clean_minutes * 60.0:
                    break
        if not progressed:
            break
        idx += 1

    return {
        "total_practice_files_seen": total_avail_files,
        "excluded_lab_overlap_files": excluded_overlap_files,
        "selected_recordings": len(selected),
        "selected_reciters": sorted({x["reciterId"] for x in selected}),
        "selected_clean_minutes": round(tot_clean_s / 60.0, 2),
        "items": selected,
    }


@app.function(
    cpu=2,
    memory=6144,
    volumes={"/lab": lab_vol, "/student": student_vol},
    timeout=30 * 60,
    max_containers=40,
)
def run_cont_shard(
    src_tar: bytes,
    engine: str,
    model_dir: str,
    verifier_onnx: str,
    verifier_manifest: str,
    gate_json_bytes: bytes,
    jobs_json_bytes: bytes,
    shard: int,
    shards: int,
    dump_features: bool = False,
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
    jobs_path = Path(f"/tmp/cont_jobs_{shard}.json")
    jobs_path.write_bytes(jobs_json_bytes)
    out_path = Path(f"/tmp/cont_out_{engine}_{shard}.json")
    feat_path = Path(f"/tmp/cont_feats_{engine}_{shard}.jsonl")
    gate_path = Path(f"/tmp/cont_gate_{shard}.json")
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
    if dump_features:
        cmd += ["--dump-features", str(feat_path)]

    p = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"cont shard {engine}/{shard} failed:\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")
    summary = json.loads(out_path.read_text("utf-8"))
    raw_bytes = feat_path.read_bytes() if (dump_features and feat_path.is_file()) else b""
    return {
        "engine": engine,
        "shard": shard,
        "elapsed_s": round(time.time() - t0, 1),
        "summary": summary,
        "raw_bytes": len(raw_bytes),
        "gz": gzip.compress(raw_bytes, compresslevel=6) if raw_bytes else b"",
    }


@app.function(cpu=1, memory=2048, volumes={"/lab": lab_vol}, timeout=120)
def build_jobs_manifest(target_clean_minutes: float = 1700.0, already_ids: list[str] | None = None) -> dict[str, Any]:
    res = _build_disjoint_practice_jobs(target_clean_minutes, set(already_ids or []))
    used_pairs = _extract_lab_used_pairs("practice")
    res["lab_used_pairs"] = sorted([list(p) for p in used_pairs])
    return res


@app.function(image=fit_image, cpu=2, memory=4096, volumes={"/student": student_vol}, timeout=300)
def fit_dual_domain_gate(
    lab_gz: bytes,
    cont_gz: bytes,
    base_gate_json: dict[str, Any],
    cont_clean_minutes: float,
    lab_budgets: dict[str, int],
    cont_budgets: dict[str, int],
    dest_path: str = "",
    l2_reg: float = 5.0,
    keep_base_added_word: bool = True,
    max_verifier_llr: float = 30.0,
    max_w_stream_by_class: dict[str, float] | None = None,
) -> dict[str, Any]:
    if "/cal" not in sys.path:
        sys.path.insert(0, "/cal")
    from v6_calibrate_gate import fit_memorization_dual_domain_cv

    lab_rows = [json.loads(l) for l in gzip.decompress(lab_gz).decode("utf-8").splitlines() if l.strip()]
    cont_rows = [json.loads(l) for l in gzip.decompress(cont_gz).decode("utf-8").splitlines() if l.strip()]

    rec_doc = json.loads(Path("/cal/lab-reciters-v1.json").read_text("utf-8"))
    alias_to_canon: dict[str, str] = {}
    practice_canon: set[str] = set()
    for rec in rec_doc.get("heldOut", []):
        rid = str(rec["readId"])
        canon = f"lab-reciter:{rid}"
        if rec.get("split") == "practice":
            practice_canon.add(canon)
        for alias in (
            f"mp3quran-{rid}",
            f"mp3quran:{rid}",
            f"lab:{rid}",
            f"lab-reciter:{rid}",
            rid,
            str(rec.get("nameEn") or ""),
            str(rec.get("nameAr") or ""),
        ):
            if alias:
                alias_to_canon[alias] = canon
                alias_to_canon[alias.strip().lower()] = canon

    def _canon(raw: Any) -> str:
        s = str(raw or "unknown").strip()
        return alias_to_canon.get(s) or alias_to_canon.get(s.lower()) or s

    observed_alias_map: dict[str, str] = {}
    for r in lab_rows + cont_rows:
        raw_s = str(r.get("speaker") or "unknown").strip()
        cs = _canon(raw_s)
        observed_alias_map[raw_s] = cs
        r["speaker"] = cs

    # Explicitly include ALL 16 canonical practice speakers (including reciter 88 even if 0 lab rows!)
    all_speakers = sorted(practice_canon | {str(r["speaker"]) for r in (lab_rows + cont_rows)})
    n_folds = 5
    speaker_to_fold = {s: i % n_folds for i, s in enumerate(all_speakers)}

    classes_out = {k: dict(v) for k, v in base_gate_json["classes"].items()}
    fold_classes = [{k: dict(v) for k, v in base_gate_json["classes"].items()} for _ in range(n_folds)]
    cv_out: dict[str, Any] = {}

    for cls in ("wrong_word", "omitted_word", "added_word", "skipped_passage"):
        if cls == "added_word" and keep_base_added_word:
            # Keep previous conservative added_word gate (0.39412) paired with runtime verifierLlr > 0 guard
            # rather than fitting a loose threshold on only ~10 clean negatives.
            classes_out[cls] = dict(base_gate_json["classes"][cls])
            for fi in range(n_folds):
                fold_classes[fi][cls] = dict(base_gate_json["classes"][cls])
            cv_out[cls] = {"mode": "kept_conservative_base_with_vllr_guard", "confirmThreshold": classes_out[cls]["confirmThreshold"]}
            continue
        l_rows = [
            r for r in lab_rows
            if r.get("errorClass") == cls
            and r.get("source", "vet") == "vet"
            and not r.get("unanchored")
            and not (r.get("anyEventMatch") and not r.get("label"))
            and (cls != "wrong_word" or float(r.get("features", {}).get("verifierLlr", 0.0)) > 0.0)
        ]
        for r in l_rows:
            r["domain"] = "lab_practice_phone"
        c_rows = [
            r for r in cont_rows
            if r.get("errorClass") == cls
            and r.get("source", "vet") == "vet"
            and not r.get("unanchored")
            and (cls != "wrong_word" or float(r.get("features", {}).get("verifierLlr", 0.0)) > 0.0)
        ]
        for r in c_rows:
            r["domain"] = "cont_practice"
            r["label"] = 0

        combined = l_rows + c_rows
        max_ws = float((max_w_stream_by_class or {}).get(cls, 4.0))
        params, cv = fit_memorization_dual_domain_cv(
            combined,
            error_class=cls,
            cont_clean_minutes=cont_clean_minutes,
            max_fw_lab=int(lab_budgets[cls]),
            max_fw_cont=int(cont_budgets[cls]),
            n_folds=n_folds,
            l2_reg=l2_reg,
            min_signal_quality=0.25,
            speaker_to_fold=speaker_to_fold,
            max_verifier_llr=max_verifier_llr,
            max_w_stream=max_ws,
        )
        fparams = cv.pop("_fold_params", {})
        classes_out[cls] = params
        for fi in range(n_folds):
            fold_classes[fi][cls] = fparams.get(fi, base_gate_json["classes"][cls])
        cv_out[cls] = cv

    gate_cfg = {
        "schema": "tilawa.v6.gate/1",
        "calibrationSplit": f"practice_dual_domain_channel_invariant_5fold_cv_{round(cont_clean_minutes,1)}min",
        "classes": classes_out,
    }
    oof_gates = {
        "schema": "tilawa.v6.oof-gates/1",
        "calibrationSplit": gate_cfg["calibrationSplit"],
        "speakerToFold": speaker_to_fold,
        "speakerAliasToCanonical": observed_alias_map,
        "folds": [
            {"schema": "tilawa.v6.gate/1", "calibrationSplit": f"fold_{fi}_excluded", "classes": fold_classes[fi]}
            for fi in range(n_folds)
        ],
    }
    if dest_path:
        p = Path(dest_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(gate_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        oof_p = p.with_name(p.stem + "-oof.json")
        oof_p.write_text(json.dumps(oof_gates, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        student_vol.commit()

    tot_oof_caught = sum(cv_out[c].get("oof_caught", 0) for c in cv_out)
    tot_oof_pos = sum(cv_out[c].get("oof_pos", 0) for c in cv_out)
    tot_oof_lab_fw = sum(cv_out[c].get("oof_lab_fw", 0) for c in cv_out)
    tot_oof_cont_fw = sum(cv_out[c].get("oof_cont_fw", 0) for c in cv_out)
    return {
        "gate": gate_cfg,
        "oof_gates": oof_gates,
        "cv": cv_out,
        "totals": {
            "oof_caught": tot_oof_caught,
            "oof_pos": tot_oof_pos,
            "oof_lab_fw": tot_oof_lab_fw,
            "oof_cont_fw": tot_oof_cont_fw,
            "cont_clean_minutes": round(cont_clean_minutes, 2),
            "oof_cont_fw_per_5min": round(tot_oof_cont_fw * 5.0 / max(1e-6, cont_clean_minutes), 4),
        },
        "dest_path": dest_path,
    }


@app.local_entrypoint()
def main(
    stream_dir: str = "/student/v6-runs/v6-m2-lite-45/onnx-c16-l128-r0-int8",
    verifier: str = "/student/v6-runs/v6-m2-verifier-45/v6-m2-verifier-45-int8.onnx",
    base_gate: str = "",
    target_clean_minutes: float = 1700.0,
    shards: int = 20,
    out_tag: str = "m2-lite-cont",
    lab_dump: str = "",
    topup_disjoint: bool = False,
    redump_disjoint: bool = False,
    fit_only: bool = False,
    keep_base_added: bool = True,
    ww_lab: int = 2,
    om_lab: int = 4,
    ad_lab: int = 1,
    sp_lab: int = 2,
    ww_cont: int = 3,
    om_cont: int = 5,
    ad_cont: int = 1,
    sp_cont: int = 4,
    max_verifier_llr: float = 30.0,
    max_w_stream_ww: float = 4.0,
    max_w_stream_om: float = 4.0,
    max_w_stream_sp: float = 4.0,
    dest_gate: str = "/student/v6-runs/v6-m2-lite-45/gate-m2-lite-cont2.json",
):
    t0 = time.time()
    scratch_v6 = ROOT.parent.parent / ".scratch/v6"
    feat_dir = scratch_v6 / f"{out_tag}-dev-features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    base_gate_local = Path(base_gate) if base_gate else (scratch_v6 / "gate-m2-lite-calibrated.json")
    base_gate_doc = json.loads(base_gate_local.read_text("utf-8"))

    if redump_disjoint:
        disj_man_p = scratch_v6 / "m2-lite-cont-dev-features/cont_practice_disjoint_manifest.json"
        disj_man = json.loads(disj_man_p.read_text("utf-8"))
        src_tar = _pack_repo(ROOT, 45)
        jobs_bytes = json.dumps(disj_man).encode("utf-8")
        gate_bytes = base_gate_local.read_bytes()
        v6_calls = [
            run_cont_shard.spawn(src_tar, "v6", stream_dir, verifier, "", gate_bytes, jobs_bytes, s, shards, True)
            for s in range(shards)
        ]
        parts: list[bytes] = []
        tot_fw = 0
        for c in v6_calls:
            res = c.get()
            if res["gz"]:
                parts.append(gzip.decompress(res["gz"]))
            sm = res["summary"]
            tot_fw += sm["confirmedClean"]
            print(f"[redump-v6] shard={res['shard']:02d} recs={sm['recordings']} clean_m={sm['cleanSeconds']/60:.1f} fw={sm['confirmedClean']} elapsed={res['elapsed_s']}s")
        (feat_dir / "cont_practice_disjoint_manifest.json").write_text(json.dumps(disj_man, indent=2) + "\n", encoding="utf-8")
        (feat_dir / "cont_practice_disjoint.jsonl").write_bytes(b"".join(parts))
        print(f"[redump] Saved {disj_man['selected_recordings']} recordings ({disj_man['selected_clean_minutes']} min), pre-recal fw={tot_fw}!")
        return

    if topup_disjoint:
        prev_manifest = json.loads((feat_dir / "cont_practice_manifest.json").read_text("utf-8"))
        prev_ids = [x["id"] for x in prev_manifest["items"]]
        # Fetch exact lab-v1.5 practice (reciterId, surah) pairs & top up strictly disjoint surahs so total >= target_clean_minutes
        probe = build_jobs_manifest.remote(1.0, [])
        lab_used = {(str(a), int(b)) for a, b in probe["lab_used_pairs"]}
        kept_prev = [x for x in prev_manifest["items"] if (str(x["reciterId"]), int(x["surah"])) not in lab_used]
        kept_min = sum(x["cleanSeconds"] for x in kept_prev) / 60.0
        need_min = max(0.0, target_clean_minutes - kept_min)
        print(f"[topup] lab_used_pairs={len(lab_used)} kept_disjoint_prev={len(kept_prev)} ({kept_min:.1f} min), need_more={need_min:.1f} min")
        topup_jobs = build_jobs_manifest.remote(need_min, [x["id"] for x in kept_prev])
        print(f"[topup] new_recordings={topup_jobs['selected_recordings']} new_clean_min={topup_jobs['selected_clean_minutes']}")
        src_tar = _pack_repo(ROOT, 45)
        jobs_bytes = json.dumps(topup_jobs).encode("utf-8")
        gate_bytes = base_gate_local.read_bytes()
        v6_calls = [
            run_cont_shard.spawn(src_tar, "v6", stream_dir, verifier, "", gate_bytes, jobs_bytes, s, shards, True)
            for s in range(shards)
        ]
        new_parts: list[bytes] = []
        for c in v6_calls:
            res = c.get()
            if res["gz"]:
                new_parts.append(gzip.decompress(res["gz"]))
            sm = res["summary"]
            print(f"[topup-v6] shard={res['shard']:02d} recs={sm['recordings']} clean_m={sm['cleanSeconds']/60:.1f} fw={sm['confirmedClean']} elapsed={res['elapsed_s']}s")

        # Merge strictly disjoint previous + new recordings & feature rows!
        kept_id_set = {x["id"] for x in kept_prev}
        prev_lines = [l for l in (feat_dir / "cont_practice.jsonl").read_text("utf-8").splitlines() if l.strip()]
        kept_lines = [l for l in prev_lines if json.loads(l).get("session") in kept_id_set]
        new_lines = [l for l in b"".join(new_parts).decode("utf-8").splitlines() if l.strip()]
        all_disj_items = kept_prev + topup_jobs["items"]
        tot_disj_min = round(sum(x["cleanSeconds"] for x in all_disj_items) / 60.0, 2)
        disj_manifest = {
            "schema": "tilawa.v6.cont-practice-disjoint/1",
            "lab_used_pairs_count": len(lab_used),
            "selected_recordings": len(all_disj_items),
            "selected_reciters": sorted({str(x["reciterId"]) for x in all_disj_items}),
            "selected_clean_minutes": tot_disj_min,
            "items": all_disj_items,
        }
        (feat_dir / "cont_practice_disjoint_manifest.json").write_text(json.dumps(disj_manifest, indent=2) + "\n", encoding="utf-8")
        (feat_dir / "cont_practice_disjoint.jsonl").write_text("\n".join(kept_lines + new_lines) + "\n", encoding="utf-8")
        print(f"[topup] Merged strictly disjoint continuous pool: {len(all_disj_items)} recordings, {tot_disj_min} clean min, {len(kept_lines)+len(new_lines)} rows!")
        return

    if fit_only:
        lab_path = Path(lab_dump) if lab_dump else (scratch_v6 / "m2-lite-p0check2-dev-features/lab_practice_phone.jsonl")
        disj_jsonl = feat_dir / "cont_practice_disjoint.jsonl"
        disj_man_p = feat_dir / "cont_practice_disjoint_manifest.json"
        if disj_jsonl.is_file() and disj_man_p.is_file():
            cont_bytes = disj_jsonl.read_bytes()
            cont_clean_min = float(json.loads(disj_man_p.read_text("utf-8"))["selected_clean_minutes"])
        else:
            # Filter existing cont_practice.jsonl strictly to non-overlapping lab pairs
            probe = build_jobs_manifest.remote(1.0, [])
            lab_used = {(str(a), int(b)) for a, b in probe["lab_used_pairs"]}
            prev_manifest = json.loads((feat_dir / "cont_practice_manifest.json").read_text("utf-8"))
            kept = [x for x in prev_manifest["items"] if (str(x["reciterId"]), int(x["surah"])) not in lab_used]
            kept_ids = {x["id"] for x in kept}
            cont_clean_min = sum(x["cleanSeconds"] for x in kept) / 60.0
            lines = [l for l in (feat_dir / "cont_practice.jsonl").read_text("utf-8").splitlines() if l.strip() and json.loads(l).get("session") in kept_ids]
            cont_bytes = ("\n".join(lines) + "\n").encode("utf-8")

        lab_budgets = {"wrong_word": ww_lab, "omitted_word": om_lab, "added_word": ad_lab, "skipped_passage": sp_lab}
        cont_budgets = {"wrong_word": ww_cont, "omitted_word": om_cont, "added_word": ad_cont, "skipped_passage": sp_cont}
        max_ws_map = {"wrong_word": max_w_stream_ww, "omitted_word": max_w_stream_om, "skipped_passage": max_w_stream_sp}
        res = fit_dual_domain_gate.remote(
            gzip.compress(lab_path.read_bytes(), compresslevel=6),
            gzip.compress(cont_bytes, compresslevel=6),
            base_gate_doc,
            cont_clean_min,
            lab_budgets,
            cont_budgets,
            dest_gate,
            5.0,
            keep_base_added,
            max_verifier_llr,
            max_ws_map,
        )
        local_gate = scratch_v6 / f"gate-{out_tag}-calibrated.json"
        local_oof = scratch_v6 / f"gate-{out_tag}-oof.json"
        local_cv = scratch_v6 / f"{out_tag}-calibration-cv.json"
        local_gate.write_text(json.dumps(res["gate"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        local_oof.write_text(json.dumps(res["oof_gates"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        local_cv.write_text(json.dumps({"totals": res["totals"], "cv": res["cv"]}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({"totals": res["totals"], "cv": res["cv"]}, indent=2))
        print(f"\nSaved gate -> {local_gate} and Modal -> {res['dest_path']}")
        return

    jobs_doc = build_jobs_manifest.remote(target_clean_minutes)
    print(
        f"[jobs] seen={jobs_doc['total_practice_files_seen']} excluded_lab_overlap={jobs_doc['excluded_lab_overlap_files']} "
        f"selected={jobs_doc['selected_recordings']} reciters={len(jobs_doc['selected_reciters'])} "
        f"clean_minutes={jobs_doc['selected_clean_minutes']}"
    )
    (feat_dir / "cont_practice_manifest.json").write_text(json.dumps(jobs_doc, indent=2) + "\n", encoding="utf-8")
    jobs_bytes = json.dumps(jobs_doc).encode("utf-8")
    src_tar = _pack_repo(ROOT, 45)

    v5_model = "/lab/data/pron-ff-v1/models/lite"
    base_gate_local = scratch_v6 / "gate-m2-lite-calibrated.json"
    gate_bytes = base_gate_local.read_bytes() if base_gate_local.is_file() else b""

    v5_calls = [
        run_cont_shard.spawn(src_tar, "v5", v5_model, "", "", b"", jobs_bytes, s, shards, False)
        for s in range(shards)
    ]
    v6_calls = [
        run_cont_shard.spawn(src_tar, "v6", stream_dir, verifier, "", gate_bytes, jobs_bytes, s, shards, True)
        for s in range(shards)
    ]

    def _agg(calls, eng):
        tot_clean_s = 0.0
        tot_raw_s = 0.0
        tot_conf = 0
        tot_live = 0
        by_cls: dict[str, int] = defaultdict(int)
        recs = []
        feat_parts: list[bytes] = []
        for c in calls:
            res = c.get()
            sm = res["summary"]
            tot_clean_s += sm["cleanSeconds"]
            tot_raw_s += sm["rawSeconds"]
            tot_conf += sm["confirmedClean"]
            tot_live += sm["distinctLiveConfirmed"]
            for k, v in sm["byClass"].items():
                by_cls[k] += v
            recs.extend(sm["perRecording"])
            if res["gz"]:
                feat_parts.append(gzip.decompress(res["gz"]))
            print(f"[{eng}] shard={res['shard']:02d} recs={sm['recordings']} clean_m={sm['cleanSeconds']/60:.1f} fw={sm['confirmedClean']} elapsed={res['elapsed_s']}s")
        clean_m = tot_clean_s / 60.0
        return {
            "engine": eng,
            "recordings": len(recs),
            "raw_minutes": round(tot_raw_s / 60.0, 2),
            "clean_minutes": round(clean_m, 2),
            "confirmed_clean_warnings": tot_conf,
            "distinct_live_confirmed": tot_live,
            "clean_fw_per_5min": round(tot_conf * 5.0 / max(1e-6, clean_m), 4),
            "warnings_by_class": dict(by_cls),
            "per_recording": recs,
        }, b"".join(feat_parts)

    v5_agg, _ = _agg(v5_calls, "v5_shipped_lite")
    v6_agg, v6_feats = _agg(v6_calls, "v6_m2_lite_pre_recal")
    (feat_dir / "cont_practice.jsonl").write_bytes(v6_feats)
    report = {
        "schema": "tilawa.v6.cont-practice-dump/1",
        "elapsed_s": round(time.time() - t0, 1),
        "manifest_summary": {k: v for k, v in jobs_doc.items() if k != "items"},
        "v5_shipped_lite": {k: v for k, v in v5_agg.items() if k != "per_recording"},
        "v6_m2_lite_pre_recal": {k: v for k, v in v6_agg.items() if k != "per_recording"},
    }
    (scratch_v6 / f"cont-practice-dump-{out_tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== CONTINUOUS PRACTICE SUMMARY ===")
    print(json.dumps(report, indent=2))
