"""Stage 2 Pilot Calibration: Collect dev/practice features on Modal CPU & fit speaker-disjoint L2 logistic gate.

Zero exam leakage: touches ONLY `practice` / `dev` reciters (`lab-v1.5 practice`, `pron-ff practice`,
`madd-recall practice`, `final-harakah`, and `parallel-exam dev`). Saves raw feature dumps locally to
`.scratch/v6/pilot2-dev-features/` and fits clean-room sign-constrained L2 logistic weights + exact
Neyman-Pearson thresholds with 5-fold speaker-disjoint cross-validation.

Usage:
    modal run modal/v6_pilot_calibrate.py \
      --stream-dir /student/v6-runs/pilot1a-v6-45-c16r0/onnx-c16-l128-r0-int8 \
      --verifier /student/v6-runs/pilot1b-v6-45-ctxmask/pilot1b-v6-45-ctxmask-int8.onnx
"""

from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from typing import Any
import wave

import modal

ROOT = Path(__file__).resolve().parent.parent
CATALOG_LOCAL = ROOT.parent.parent / ".scratch/v6/parallel-passages-catalog.json"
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
image = (
    image.run_commands(f"cd /app && CI=1 pnpm install --frozen-lockfile {FILTER}")
    .add_local_file(CATALOG_LOCAL, "/repo/parallel-passages-catalog.json")
)

fit_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "scipy")
    .add_local_file(ROOT / "tools/v6_calibrate_gate.py", "/cal/v6_calibrate_gate.py")
    .add_local_file(ROOT / "docs/benchmarks/lab-reciters-v1.json", "/cal/lab-reciters-v1.json")
)

app = modal.App("tilawa-v6-pilot-calibrate", image=image)
lab_vol = modal.Volume.from_name("tilawa-lab")
student_vol = modal.Volume.from_name("tilawa-student")


def _pack_repo(root: Path, variant: int = 45) -> bytes:
    buf = io.BytesIO()
    keep_ref = f"ref-v6-{variant}.json"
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
def dump_v6_shard(
    src_tar: bytes,
    suite: str,
    stream_dir: str,
    verifier_onnx: str,
    variant: int,
    split: str,
    shard: int,
    shards: int,
    kind: str = "",
    live_session: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    with tarfile.open(fileobj=io.BytesIO(src_tar), mode="r:gz") as t:
        t.extractall("/app", filter="data")
    subprocess.run("cd /app && pnpm --filter @tilawa/core build && pnpm --filter @tilawa/sdk build", shell=True, check=True, capture_output=True)

    out_file = f"/tmp/v6_cal_out_{suite}_{kind}_{shard}.json"
    feat_file = f"/tmp/v6_cal_feats_{suite}_{kind}_{shard}.jsonl"
    cmd = [
        "node",
        "tools/v6_eval_dev_integrated.mjs",
        "--suite", suite,
        "--stream-dir", stream_dir,
        "--verifier", verifier_onnx,
        "--variant", str(variant),
        "--split", split,
        "--shard", str(shard),
        "--shards", str(shards),
        "--dump-features", feat_file,
        "--out", out_file,
    ]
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
        raise RuntimeError(f"dump shard {suite}/{kind}/{shard} failed:\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")
    raw_bytes = Path(feat_file).read_bytes() if Path(feat_file).is_file() else b""
    return {
        "suite": suite,
        "kind": kind,
        "shard": shard,
        "elapsed_s": round(time.time() - t0, 1),
        "raw_bytes": len(raw_bytes),
        "gz": gzip.compress(raw_bytes, compresslevel=6),
    }


def _slice_wav(src_wav: Path, start_s: float, end_s: float, out_wav: Path, pad_s: float = 0.15) -> bool:
    with wave.open(str(src_wav), "rb") as r:
        sr, nch, sw, nframes = r.getframerate(), r.getnchannels(), r.getsampwidth(), r.getnframes()
        f0 = max(0, int((start_s - pad_s) * sr))
        f1 = min(nframes, int((end_s + pad_s) * sr))
        if f1 - f0 < int(0.35 * sr):
            return False
        r.setpos(f0)
        raw = r.readframes(f1 - f0)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(sw)
        w.setframerate(sr)
        w.writeframes(raw)
    return True


def _expected_classes_for_category(cat: str, arm: str) -> list[str]:
    if arm in ("A_on_A", "B_on_B", "null_A_on_B", "null_B_on_A", "muted"):
        return []
    if cat == "short_vowel":
        return ["short_vowel"]
    if cat == "letter_swap":
        return ["consonant_*", "makharij"]
    if cat == "madd_length":
        return ["madd_natural", "vowel_length", "long_vowel"]
    if cat == "wrong_word":
        return ["wrong_word"]
    if cat == "omitted_added_word":
        return ["added_word"] if arm == "A_on_B" else ["omitted_word"]
    return []


@app.function(
    cpu=4,
    memory=8192,
    volumes={"/lab": lab_vol, "/student": student_vol},
    timeout=25 * 60,
)
def dump_parallel_dev_features(
    src_tar: bytes,
    stream_dir: str,
    verifier_onnx: str,
    variant: int = 45,
) -> dict[str, Any]:
    t0 = time.time()
    with tarfile.open(fileobj=io.BytesIO(src_tar), mode="r:gz") as t:
        t.extractall("/app", filter="data")
    subprocess.run("cd /app && pnpm --filter @tilawa/core build && pnpm --filter @tilawa/sdk build", shell=True, check=True, capture_output=True)

    cat = json.loads(Path("/repo/parallel-passages-catalog.json").read_text("utf-8"))
    mp3_base = Path("/lab/data/sources/mp3quran")
    align_index: dict[tuple[str, int], dict[str, Any]] = {}
    reciters: set[str] = set()
    for rdir in sorted(mp3_base.iterdir()):
        if not rdir.is_dir():
            continue
        for af in sorted(rdir.glob("*.align.json")):
            doc = json.loads(af.read_text("utf-8"))
            if doc.get("split") != "practice":
                continue
            surah = int(doc["surah"])
            wav_p = Path("/lab/data") / doc["audio"]
            if not wav_p.is_file():
                continue
            excl = {int(a["ayah"]) for a in doc.get("ayahs", []) if a.get("excluded")}
            wmap = {(int(w["ayah"]), int(w["word"])): w for w in doc.get("words", [])}
            align_index[(rdir.name, surah)] = {"wav": wav_p, "words": wmap, "excluded": excl}
            reciters.add(rdir.name)

    reciter_list = sorted(reciters)
    wav_out_dir = Path("/tmp/cal_parallel_wavs")
    trials: list[dict[str, Any]] = []

    def _span(rid: str, side: dict[str, Any]):
        info = align_index.get((rid, int(side["surah"])))
        if not info or int(side["ayah"]) in info["excluded"]:
            return None
        w0 = info["words"].get((int(side["ayah"]), int(side["window"][0])))
        w1 = info["words"].get((int(side["ayah"]), int(side["window"][1])))
        if not w0 or not w1 or w0["startS"] is None or w1["endS"] is None or w1["endS"] <= w0["startS"]:
            return None
        return info["wav"], float(w0["startS"]), float(w1["endS"])

    for cname in ("short_vowel", "letter_swap", "madd_length", "wrong_word", "omitted_added_word", "matched_null_same_word"):
        items = [x for x in cat["pairs_by_category"].get(cname, []) if x["split"] == "dev"]
        sel = 0
        for pair in items:
            if sel >= 35:
                break
            rh = 0
            for rid in reciter_list:
                if rh >= 3:
                    break
                sp_a = _span(rid, pair["a"])
                sp_b = _span(rid, pair["b"])
                if not sp_a or not sp_b:
                    continue
                inst = f"{pair['pairId']}_r{rid}"
                wa = wav_out_dir / f"{inst}_A.wav"
                wb = wav_out_dir / f"{inst}_B.wav"
                if not (_slice_wav(sp_a[0], sp_a[1], sp_a[2], wa) and _slice_wav(sp_b[0], sp_b[1], sp_b[2], wb)):
                    continue
                pa = {"from": {"surah": pair["a"]["surah"], "ayah": pair["a"]["ayah"], "word": pair["a"]["window"][0]}, "to": {"surah": pair["a"]["surah"], "ayah": pair["a"]["ayah"], "word": pair["a"]["window"][1]}}
                pb = {"from": {"surah": pair["b"]["surah"], "ayah": pair["b"]["ayah"], "word": pair["b"]["window"][0]}, "to": {"surah": pair["b"]["surah"], "ayah": pair["b"]["ayah"], "word": pair["b"]["window"][1]}}
                arms = (
                    [("A_on_A", wa, pa, None), ("null_A_on_B", wa, pb, None), ("null_B_on_A", wb, pa, None)]
                    if cname == "matched_null_same_word"
                    else [("A_on_A", wa, pa, None), ("B_on_B", wb, pb, None), ("A_on_B", wa, pb, pair["b"]["site"]), ("B_on_A", wb, pa, pair["a"]["site"])]
                )
                for arm_name, wpath, exp_p, tgt in arms:
                    trials.append({
                        "id": f"{inst}__{arm_name}",
                        "pairId": inst,
                        "category": cname,
                        "arm": arm_name,
                        "speaker": f"mp3quran:{rid}",
                        "wavPath": str(wpath),
                        "expectedPassage": exp_p,
                        "targetSite": tgt,
                        "expectedClasses": _expected_classes_for_category(cname, arm_name),
                    })
                rh += 1
            if rh > 0:
                sel += 1

    cases_json = Path("/tmp/cal_parallel_trials.json")
    cases_json.write_text(json.dumps({"split": "dev", "trials": trials}, ensure_ascii=False), encoding="utf-8")
    feat_file = Path("/tmp/cal_parallel_feats.jsonl")
    out_file = Path("/tmp/cal_parallel_out.json")
    cmd = [
        "node", "tools/v6_eval_dev_integrated.mjs",
        "--suite", "parallel",
        "--stream-dir", stream_dir,
        "--verifier", verifier_onnx,
        "--variant", str(variant),
        "--cases", str(cases_json),
        "--dump-features", str(feat_file),
        "--out", str(out_file),
    ]
    p = subprocess.run(cmd, cwd="/app", capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"parallel dump failed:\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}")
    raw_bytes = feat_file.read_bytes() if feat_file.is_file() else b""
    return {
        "suite": "parallel",
        "trials": len(trials),
        "elapsed_s": round(time.time() - t0, 1),
        "raw_bytes": len(raw_bytes),
        "gz": gzip.compress(raw_bytes, compresslevel=6),
    }


@app.function(image=fit_image, cpu=2, memory=4096, volumes={"/student": student_vol}, timeout=300)
def fit_and_save_gate(
    gz_files: dict[str, bytes],
    dest_path: str,
    mem_budgets: dict[str, int] | None = None,
    pron_budgets_override: dict[str, int] | None = None,
) -> dict[str, Any]:
    if "/cal" not in sys.path:
        sys.path.insert(0, "/cal")
    from v6_calibrate_gate import calibrate_negative_only_class, fit_class_gate_cv

    def _load(name: str) -> list[dict[str, Any]]:
        raw_gz = gz_files.get(name)
        if not raw_gz:
            return []
        text = gzip.decompress(raw_gz).decode("utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    lab_rows = _load("lab_practice_phone")
    pron_rows = (
        _load("pron_ff_practice")
        + _load("madd_recall_practice")
        + _load("final_harakah")
    )

    # Canonicalize speaker identities across ALL datasets (`mp3quran-<id>`, `lab:<id>`, `mp3quran:<id>`,
    # and English/Arabic `nameEn`/`nameAr`) using `docs/benchmarks/lab-reciters-v1.json` so the same
    # human reciter NEVER crosses CV folds under different aliases!
    rec_doc = json.loads(Path("/cal/lab-reciters-v1.json").read_text("utf-8"))
    alias_to_canon: dict[str, str] = {}
    for rec in rec_doc.get("heldOut", []):
        rid = str(rec["readId"])
        canon = f"lab-reciter:{rid}"
        for alias in (
            f"mp3quran-{rid}",
            f"mp3quran:{rid}",
            f"lab:{rid}",
            rid,
            str(rec.get("nameEn") or ""),
            str(rec.get("nameAr") or ""),
        ):
            if alias:
                alias_to_canon[alias] = canon
                alias_to_canon[alias.strip().lower()] = canon

    def _canon_speaker(raw: Any) -> str:
        s = str(raw or "unknown").strip()
        if s in alias_to_canon:
            return alias_to_canon[s]
        sl = s.lower()
        if sl in alias_to_canon:
            return alias_to_canon[sl]
        return s

    observed_alias_map: dict[str, str] = {}
    for r in (lab_rows + pron_rows):
        raw_s = str(r.get("speaker") or "unknown").strip()
        cs = _canon_speaker(raw_s)
        observed_alias_map[raw_s] = cs
        r["speaker"] = cs

    priors = _default_class_priors()
    classes_out: dict[str, Any] = {"skipped_passage": priors["skipped_passage"]}
    cv_out: dict[str, Any] = {}
    n_folds = 5
    all_speakers = sorted({str(r.get("speaker") or "unknown") for r in (lab_rows + pron_rows)})
    speaker_to_fold = {s: i % n_folds for i, s in enumerate(all_speakers)}
    fold_classes: list[dict[str, Any]] = [{"skipped_passage": priors["skipped_passage"]} for _ in range(n_folds)]

    # 1. Memorization classes on `lab-v1.5 practice` phone (429.5 min across planted + realuser, 15 speakers)
    # Vetted-only calibration (blind memorization rescue disabled) including acoustic `skipped_passage` verification!
    mem_budgets = mem_budgets or {"wrong_word": 2, "omitted_word": 5, "added_word": 1, "skipped_passage": 2}
    for cls, max_fw in mem_budgets.items():
        # Exclude misclassified/same-location planted mistakes (`anyEventMatch and not label`) and non-vet rows.
        rows = [
            r for r in lab_rows
            if r.get("errorClass") == cls
            and r.get("source", "vet") == "vet"
            and not (r.get("anyEventMatch") and not r.get("label"))
        ]
        n_pos = sum(1 for r in rows if r.get("label"))
        n_neg = sum(1 for r in rows if not r.get("label"))
        if n_pos >= 10 and n_neg >= 2:
            params, cv = fit_class_gate_cv(
                rows,
                error_class=cls,
                clean_minutes=429.5,
                max_fw_count=max_fw,
                n_folds=n_folds,
                l2_reg=5.0,
                min_signal_quality=0.25,
                speaker_to_fold=speaker_to_fold,
            )
            fparams = cv.pop("_fold_params", {})
            classes_out[cls] = params
            for fi in range(n_folds):
                # Never fall back to the all-data fit (`params`) when a fold lacks training negatives!
                fold_classes[fi][cls] = fparams.get(fi, priors[cls])
            cv_out[cls] = cv
        else:
            classes_out[cls] = priors[cls]
            for fi in range(n_folds):
                fold_classes[fi][cls] = priors[cls]
            cv_out[cls] = {"mode": "default_fallback", "n_pos": n_pos}

    # 2. Pronunciation classes budgeted strictly on clean non-parallel dev negatives (`pron-ff` studio; for sparse
    # `long_vowel`, pool all non-parallel clean studio/control negatives so threshold doesn't cliff on 52 rows!)
    def _is_clean_studio_neg(r: dict[str, Any]) -> bool:
        return r.get("source") == "pron-ff" and r.get("kind") == "studio" and not r.get("label")

    def _is_clean_non_parallel_neg(r: dict[str, Any]) -> bool:
        return r.get("kind") in ("studio", "control") and not r.get("label")

    pron_budgets = {
        "short_vowel": 5,
        "makharij": 4,
        "madd_natural": 10,
        "long_vowel": 2,
        "shadda": 3,
        "ghunna": 3,
        "tafkheem": 1,
        "qalqalah": 2,
    }
    if pron_budgets_override:
        pron_budgets.update(pron_budgets_override)
    single_phoneme_classes = {"short_vowel", "makharij", "long_vowel", "tafkheem", "qalqalah"}
    for cls, max_fw in pron_budgets.items():
        raw_cls = [r for r in pron_rows if r.get("errorClass") == cls]
        rows = []
        for r in raw_cls:
            if cls in single_phoneme_classes and float(r.get("features", {}).get("verifierEditRatio", 0.0)) > 0.50:
                continue
            if r.get("source") == "final-harakah" and r.get("kind") not in ("studio", "control") and r.get("label"):
                if r.get("audible") is False and r.get("hearsSwap") is not True:
                    continue
            rows.append(r)

        bpred = _is_clean_non_parallel_neg if cls == "long_vowel" else _is_clean_studio_neg
        clean_min = 205.8 if cls == "long_vowel" else 50.5
        n_pos = sum(1 for r in rows if r.get("label"))
        n_budget_neg = sum(1 for r in rows if bpred(r))
        min_pos_fit = 5 if cls == "short_vowel" else 10
        if cls in ("short_vowel", "makharij", "madd_natural", "long_vowel") and n_pos >= min_pos_fit and n_budget_neg >= 5:
            params, cv = fit_class_gate_cv(
                rows,
                error_class=cls,
                clean_minutes=clean_min,
                max_fw_count=max_fw,
                n_folds=n_folds,
                l2_reg=10.0,
                min_signal_quality=0.30,
                budget_predicate=bpred,
                speaker_to_fold=speaker_to_fold,
            )
            fparams = cv.pop("_fold_params", {})
            classes_out[cls] = params
            for fi in range(n_folds):
                # Never fall back to the all-data fit (`params`) when a fold lacks training negatives!
                fold_classes[fi][cls] = fparams.get(fi, priors[cls])
            cv_out[cls] = cv
        else:
            neg_rows = [r for r in rows if not r.get("label")]
            params, cv = calibrate_negative_only_class(
                neg_rows,
                priors[cls],
                max_fw_count=max_fw,
                n_folds=n_folds,
                budget_predicate=_is_clean_studio_neg,
                speaker_to_fold=speaker_to_fold,
            )
            fparams = cv.pop("_fold_params", {})
            classes_out[cls] = params
            for fi in range(n_folds):
                # Never fall back to the all-data fit (`params`) when a fold lacks training negatives!
                fold_classes[fi][cls] = fparams.get(fi, priors[cls])
            cv_out[cls] = cv

    gate_cfg = {
        "schema": "tilawa.v6.gate/1",
        "calibrationSplit": "practice_speaker_disjoint_5fold_cv_no_parallel",
        "classes": classes_out,
    }
    oof_gates = {
        "schema": "tilawa.v6.oof-gates/1",
        "calibrationSplit": "practice_speaker_disjoint_5fold_cv_no_parallel_canonical_speakers",
        "speakerToFold": speaker_to_fold,
        "speakerAliasToCanonical": observed_alias_map,
        "folds": [
            {"schema": "tilawa.v6.gate/1", "calibrationSplit": f"fold_{fi}_excluded", "classes": fold_classes[fi]}
            for fi in range(n_folds)
        ],
    }
    p = Path(dest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(gate_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    oof_p = p.with_name(p.stem + "-oof.json")
    oof_p.write_text(json.dumps(oof_gates, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    student_vol.commit()
    return {"gate": gate_cfg, "oof_gates": oof_gates, "cv": cv_out, "dest_path": str(p), "oof_dest_path": str(oof_p)}


def _default_class_priors() -> dict[str, dict[str, Any]]:
    mem = {
        "bias": -4.2, "wVerifierLlr": 0.42, "wStreamLlr": 0.18,
        "wHoldDurationDeficit": 0.0, "wHoldAbsence": 0.0,
        "wVadRecitation": 0.35, "wVadNonSpeech": -2.2, "wSignalQuality": 1.4,
        "wVerifierEditRatio": 2.0, "wDeclaredBonus": 0.35,
        "confirmThreshold": 0.72, "uncertainThreshold": 0.35, "minSignalQuality": 0.25,
    }
    phone = {
        "bias": -4.5, "wVerifierLlr": 0.55, "wStreamLlr": 0.08,
        "wHoldDurationDeficit": 0.0, "wHoldAbsence": 0.0,
        "wVadRecitation": 0.4, "wVadNonSpeech": -2.5, "wSignalQuality": 1.5,
        "wVerifierEditRatio": 1.2, "wDeclaredBonus": 0.25,
        "confirmThreshold": 0.78, "uncertainThreshold": 0.40, "minSignalQuality": 0.30,
    }
    hold = {
        "bias": -3.8, "wVerifierLlr": 0.15, "wStreamLlr": 0.05,
        "wHoldDurationDeficit": 2.6, "wHoldAbsence": 3.2,
        "wVadRecitation": 0.3, "wVadNonSpeech": -2.5, "wSignalQuality": 1.4,
        "wVerifierEditRatio": 0.0, "wDeclaredBonus": 0.2,
        "confirmThreshold": 0.80, "uncertainThreshold": 0.42, "minSignalQuality": 0.32,
    }
    return {
        "wrong_word": dict(mem),
        "omitted_word": {**mem, "wVadRecitation": -0.45, "bias": -3.6},
        "added_word": {**mem, "wVadRecitation": 1.2, "bias": -4.6},
        "skipped_passage": {**mem, "bias": -3.4},
        "makharij": dict(phone),
        "short_vowel": {**phone, "bias": -4.3},
        "long_vowel": {**phone, "bias": -4.3},
        "tafkheem": {**phone, "bias": -4.1},
        "qalqalah": {**phone, "bias": -4.1},
        "shadda": dict(hold),
        "ghunna": dict(hold),
        "madd_natural": {**hold, "wHoldDurationDeficit": 3.4, "wHoldAbsence": 1.8},
    }


def _unused_placeholder():
    pass


@app.local_entrypoint()
def main(
    stream_dir: str = "/student/v6-runs/pilot1c-stream-45-nokd/onnx-c16-l128-r0-int8",
    verifier: str = "/student/v6-runs/pilot1c-verifier-45-ctxmask/pilot1c-verifier-45-ctxmask-int8.onnx",
    variant: int = 45,
    dest_gate: str = "/student/v6-runs/pilot1c-nokd-calibrated/gate.json",
    out_tag: str = "pilot1c-nokd",
    ww_budget: int = 2,
    om_budget: int = 6,
    ad_budget: int = 2,
    sp_budget: int = 2,
    madd_budget: int = 10,
    sv_budget: int = 5,
    mk_budget: int = 4,
    sh_budget: int = 3,
    gh_budget: int = 3,
    lv_budget: int = 2,
    reuse_local_dumps: bool = False,
    only_lab: bool = False,
    live_session: bool = False,
):
    t0 = time.time()
    scratch_v6 = ROOT.parent.parent / ".scratch/v6"
    if not scratch_v6.exists():
        scratch_v6 = ROOT / ".scratch/v6"
        scratch_v6.mkdir(parents=True, exist_ok=True)
    feat_dir = scratch_v6 / f"{out_tag}-dev-features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    if not reuse_local_dumps:
        src_tar = _pack_repo(ROOT, variant)
        jobs = []
        for s in range(10):
            jobs.append(("lab_practice_phone", dump_v6_shard.spawn(src_tar, "lab", stream_dir, verifier, variant, "practice", s, 10, "", live_session)))
        if not only_lab:
            for kind, fname in (("pron-ff", "pron_ff_practice"), ("madd-recall", "madd_recall_practice"), ("final-harakah", "final_harakah")):
                for s in range(4):
                    jobs.append((fname, dump_v6_shard.spawn(src_tar, "pron-dev", stream_dir, verifier, variant, "practice", s, 4, kind, False)))

        chunks_by_name: dict[str, list[bytes]] = defaultdict(list)
        for name, call in jobs:
            res = call.get()
            chunks_by_name[name].append(gzip.decompress(res["gz"]))
            print(f"[dump] {name} shard={res.get('shard', 0)} bytes={res['raw_bytes']} elapsed={res['elapsed_s']}s")

        for name, parts in chunks_by_name.items():
            (feat_dir / f"{name}.jsonl").write_bytes(b"".join(parts))

    if only_lab:
        print(f"\nSaved lab_practice_phone dump -> {feat_dir / 'lab_practice_phone.jsonl'} (elapsed={round(time.time() - t0, 1)}s)")
        return

    gz_files: dict[str, bytes] = {}
    for name in ("lab_practice_phone", "pron_ff_practice", "madd_recall_practice", "final_harakah"):
        p = feat_dir / f"{name}.jsonl"
        if p.is_file():
            gz_files[name] = gzip.compress(p.read_bytes(), compresslevel=6)

    mem_budgets = {"wrong_word": ww_budget, "omitted_word": om_budget, "added_word": ad_budget, "skipped_passage": sp_budget}
    pron_budgets_override = {
        "madd_natural": madd_budget,
        "short_vowel": sv_budget,
        "makharij": mk_budget,
        "shadda": sh_budget,
        "ghunna": gh_budget,
        "long_vowel": lv_budget,
    }
    fit_res = fit_and_save_gate.remote(gz_files, dest_gate, mem_budgets, pron_budgets_override)
    gate_cfg = fit_res["gate"]
    oof_gates = fit_res["oof_gates"]
    cv_report = fit_res["cv"]
    local_gate = scratch_v6 / f"gate-{out_tag}-calibrated.json"
    local_oof = scratch_v6 / f"gate-{out_tag}-oof.json"
    local_cv = scratch_v6 / f"{out_tag}-calibration-cv.json"
    gate_str = json.dumps(gate_cfg, indent=2, ensure_ascii=False) + "\n"
    local_gate.write_text(gate_str, encoding="utf-8")
    local_oof.write_text(json.dumps(oof_gates, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    local_cv.write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "cv": cv_report}, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved calibrated gate locally -> {local_gate} + OOF -> {local_oof} and Modal -> {fit_res['dest_path']} (elapsed={round(time.time() - t0, 1)}s)")
    print(json.dumps(cv_report, indent=2))
