"""Untouched Zero-Splice Parallel Quran Passage Exam — Head-to-Head Exact Shipped v5 vs Tilawa v6.

Slices untouched continuous 3-to-5-word natural windows (ZERO splicing!) from held-out
`practice` reciters on `/lab/data/sources/mp3quran`, builds 4-way contrast trials
(`A_on_A`, `B_on_B`, `A_on_B`, `B_on_A`) + `matched_null_same_word` anti-cheat controls
+ `muted` controls, and runs BOTH exact shipped `@tilawa/core` 2.5.1 AND integrated
Tilawa v6 (`stream + 83-dim context-mask verifier`) on the EXACT SAME trials.

Usage:
    modal run modal/v6_parallel_exam.py --split dev --stream-dir /student/v6-runs/pilot1a-v6-45-c16r0/onnx-c16-l128-r0-int8 --verifier /student/v6-runs/pilot1b-v6-45-ctxmask/pilot1b-v6-45-ctxmask-int8.onnx
"""

from __future__ import annotations

from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import struct
import subprocess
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
for m in ("packages/tilawa-core/package.json", "packages/tilawa-core/package-lock.json"):
    if (ROOT / m).is_file():
        image = image.add_local_file(ROOT / m, f"/app/{m}", copy=True)
image = (
    image.run_commands(
        f"cd /app && CI=1 pnpm install --frozen-lockfile {FILTER}",
        "cd /app/packages/tilawa-core && npm ci && npm install --no-save onnxruntime-node",
    )
    .add_local_file(CATALOG_LOCAL, "/repo/parallel-passages-catalog.json")
)

app = modal.App("tilawa-v6-parallel-exam", image=image)
lab_vol = modal.Volume.from_name("tilawa-lab")
student_vol = modal.Volume.from_name("tilawa-student")


def _pack_both(root: Path, variant: int = 45) -> bytes:
    buf = io.BytesIO()
    keep_ref = f"ref-v6-{variant}.json"
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for prefix in (
            "packages/tilawa-core",
            "packages/core",
            "packages/sdk",
            "tools/v6_replay_v5_dev.mjs",
            "tools/v6_eval_dev_integrated.mjs",
            "tools/v6_pron_eval_utils.mjs",
        ):
            p = root / prefix
            if p.is_file():
                t.add(p, arcname=prefix)
            elif p.is_dir():
                for f in p.rglob("*"):
                    if f.is_file() and "node_modules" not in f.parts and ".git" not in f.parts and "dist" not in f.parts:
                        rel = str(f.relative_to(root))
                        if rel.endswith((".ts", ".js", ".mjs", ".json")):
                            if "assets/ref-" in rel and not (rel.endswith(keep_ref) or rel.endswith("ref-v3.json")):
                                continue
                            t.add(f, arcname=rel)
    return buf.getvalue()


def _expected_classes_for_category(cat: str, arm: str) -> list[str]:
    if arm in ("A_on_A", "B_on_B", "null_A_on_B", "null_B_on_A", "muted"):
        return []
    if cat == "short_vowel":
        return ["short_vowel"]
    if cat == "long_vowel_swap":
        return ["long_vowel"]
    if cat == "letter_swap":
        return ["consonant_*", "makharij"]
    if cat == "madd_length":
        return ["madd_natural", "vowel_length", "long_vowel"]
    if cat == "wrong_word":
        return ["wrong_word"]
    if cat == "omitted_added_word":
        # A has the extra word, B does not:
        # Recording A against Passage B -> extra word in A (`added_word`)
        # Recording B against Passage A -> missing word in B (`omitted_word`)
        return ["added_word"] if arm == "A_on_B" else ["omitted_word"]
    return []


def _slice_wav(src_wav: Path, start_s: float, end_s: float, out_wav: Path, pad_s: float = 0.15) -> bool:
    with wave.open(str(src_wav), "rb") as r:
        sr = r.getframerate()
        nch = r.getnchannels()
        sw = r.getsampwidth()
        nframes = r.getnframes()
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


def _write_silence_wav(out_wav: Path, duration_s: float = 2.0, sr: int = 16000) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(duration_s * sr))


@app.function(
    cpu=4,
    memory=8192,
    volumes={"/lab": lab_vol, "/student": student_vol},
    timeout=25 * 60,
)
def run_parallel_head_to_head(
    src_tar: bytes,
    split: str,
    stream_dir: str,
    verifier_onnx: str,
    variant: int = 45,
    max_pairs_per_cat: int = 35,
    max_reciters_per_pair: int = 3,
    expected_v5_sha: str = "",
    expected_v5_verifier_sha: str = "",
    gate_json: str = "",
) -> dict[str, Any]:
    t0 = time.time()
    with tarfile.open(fileobj=io.BytesIO(src_tar), mode="r:gz") as t:
        t.extractall("/app", filter="data")
    subprocess.run(
        "cd /app/packages/tilawa-core && npx tsc -p tsconfig.json && cd /app && pnpm --filter @tilawa/core build && pnpm --filter @tilawa/sdk build",
        shell=True,
        check=True,
        capture_output=True,
    )

    cat = json.loads(Path("/repo/parallel-passages-catalog.json").read_text("utf-8"))
    rec_split_target = "practice" if split == "dev" else "exam"
    mp3_base = Path("/lab/data/sources/mp3quran")

    # Index all non-excluded aligned surahs for reciters in this split
    # Key: (readId, surah) -> { "wav": Path, "words": { (ayah, word1): {startS, endS, score} }, "excluded_ayahs": set }
    align_index: dict[tuple[str, int], dict[str, Any]] = {}
    reciters_in_split: set[str] = set()
    for rdir in sorted(mp3_base.iterdir()):
        if not rdir.is_dir():
            continue
        for af in sorted(rdir.glob("*.align.json")):
            doc = json.loads(af.read_text("utf-8"))
            if doc.get("split") != rec_split_target:
                continue
            surah = int(doc["surah"])
            wav_p = Path("/lab/data") / doc["audio"]
            if not wav_p.is_file():
                continue
            excl = {int(a["ayah"]) for a in doc.get("ayahs", []) if a.get("excluded")}
            wmap = {}
            for w in doc.get("words", []):
                wmap[(int(w["ayah"]), int(w["word"]))] = w
            align_index[(rdir.name, surah)] = {"wav": wav_p, "words": wmap, "excluded": excl, "reciter": doc.get("reciter", rdir.name)}
            reciters_in_split.add(rdir.name)

    reciter_list = sorted(reciters_in_split)
    wav_out_dir = Path("/tmp/parallel_wavs")
    trials: list[dict[str, Any]] = []
    pair_counts = Counter()

    def _span_for_side(read_id: str, side: dict[str, Any]) -> tuple[Path, float, float] | None:
        info = align_index.get((read_id, int(side["surah"])))
        if not info or int(side["ayah"]) in info["excluded"]:
            return None
        w_lo, w_hi = int(side["window"][0]), int(side["window"][1])
        w0 = info["words"].get((int(side["ayah"]), w_lo))
        w1 = info["words"].get((int(side["ayah"]), w_hi))
        if not w0 or not w1:
            return None
        if w0["startS"] is None or w1["endS"] is None or w1["endS"] <= w0["startS"]:
            return None
        return info["wav"], float(w0["startS"]), float(w1["endS"])

    cats_order = ["short_vowel", "letter_swap", "madd_length", "wrong_word", "omitted_added_word", "matched_null_same_word"]
    for cname in cats_order:
        items = [x for x in cat["pairs_by_category"].get(cname, []) if x["split"] == split]
        selected_pairs = 0
        for pair in items:
            if selected_pairs >= max_pairs_per_cat:
                break
            rec_hits = 0
            for rid in reciter_list:
                if rec_hits >= max_reciters_per_pair:
                    break
                sp_a = _span_for_side(rid, pair["a"])
                sp_b = _span_for_side(rid, pair["b"])
                if not sp_a or not sp_b:
                    continue
                inst_id = f"{pair['pairId']}_r{rid}"
                wav_a = wav_out_dir / f"{inst_id}_A.wav"
                wav_b = wav_out_dir / f"{inst_id}_B.wav"
                if not (_slice_wav(sp_a[0], sp_a[1], sp_a[2], wav_a) and _slice_wav(sp_b[0], sp_b[1], sp_b[2], wav_b)):
                    continue

                pa = {
                    "from": {"surah": pair["a"]["surah"], "ayah": pair["a"]["ayah"], "word": pair["a"]["window"][0]},
                    "to": {"surah": pair["a"]["surah"], "ayah": pair["a"]["ayah"], "word": pair["a"]["window"][1]},
                }
                pb = {
                    "from": {"surah": pair["b"]["surah"], "ayah": pair["b"]["ayah"], "word": pair["b"]["window"][0]},
                    "to": {"surah": pair["b"]["surah"], "ayah": pair["b"]["ayah"], "word": pair["b"]["window"][1]},
                }
                is_null = cname == "matched_null_same_word"
                if is_null:
                    arms = [
                        ("A_on_A", wav_a, pa, None),
                        ("null_A_on_B", wav_a, pb, None),
                        ("null_B_on_A", wav_b, pa, None),
                    ]
                else:
                    arms = [
                        ("A_on_A", wav_a, pa, None),
                        ("B_on_B", wav_b, pb, None),
                        ("A_on_B", wav_a, pb, pair["b"]["site"]),
                        ("B_on_A", wav_b, pa, pair["a"]["site"]),
                    ]
                for arm_name, wpath, exp_p, tgt in arms:
                    trials.append({
                        "id": f"{inst_id}__{arm_name}",
                        "pairId": inst_id,
                        "basePairId": pair["pairId"],
                        "category": cname,
                        "arm": arm_name,
                        "speaker": f"mp3quran:{rid}",
                        "wavPath": str(wpath),
                        "expectedPassage": exp_p,
                        "targetSite": tgt,
                        "expectedClasses": _expected_classes_for_category(cname, arm_name),
                    })
                rec_hits += 1
            if rec_hits > 0:
                selected_pairs += 1
                pair_counts[cname] += rec_hits

    # Add 5 muted audio-silence controls to verify neither engine guesses from reference alone
    sil_wav = wav_out_dir / "muted_control.wav"
    _write_silence_wav(sil_wav, 2.5)
    for t in [x for x in trials if x["arm"] == "A_on_B"][:5]:
        trials.append({
            "id": f"muted__{t['pairId']}",
            "pairId": f"muted__{t['pairId']}",
            "basePairId": t["basePairId"],
            "category": "muted_control",
            "arm": "muted",
            "speaker": "silence",
            "wavPath": str(sil_wav),
            "expectedPassage": t["expectedPassage"],
            "targetSite": None,
            "expectedClasses": [],
        })

    cases_json = Path("/tmp/parallel_trials.json")
    cases_json.write_text(json.dumps({"split": split, "trials": trials}, ensure_ascii=False), encoding="utf-8")

    # Run EXACT SHIPPED v5 (Full + WordMicroscope)
    v5_out = Path("/tmp/parallel_v5.json")
    cmd_v5 = [
        "node", "tools/v6_replay_v5_dev.mjs",
        "--suite", "parallel",
        "--tier", "full",
        "--model", "/lab/data/pron-ff-v1/models/full",
        "--verifier", "/student/v5-runs/tilawa-v5-release/tilawa-v5-word-microscope-int8.onnx",
        "--verifier-manifest", "/student/v5-runs/tilawa-v5-release/word-microscope-manifest.json",
        "--cases", str(cases_json),
        "--out", str(v5_out),
    ]
    if expected_v5_sha:
        cmd_v5 += ["--expected-model-sha", expected_v5_sha]
    if expected_v5_verifier_sha:
        cmd_v5 += ["--expected-verifier-sha", expected_v5_verifier_sha]
    p5 = subprocess.run(cmd_v5, cwd="/app", capture_output=True, text=True)
    if p5.returncode != 0:
        raise RuntimeError(f"v5 parallel failed:\n{p5.stdout[-1500:]}\n{p5.stderr[-1500:]}")
    res_v5 = json.loads(v5_out.read_text("utf-8"))

    # Run INTEGRATED v6 (Streaming + 83-dim Context-Mask Verifier)
    v6_out = Path("/tmp/parallel_v6.json")
    cmd_v6 = [
        "node", "tools/v6_eval_dev_integrated.mjs",
        "--suite", "parallel",
        "--stream-dir", stream_dir,
        "--verifier", verifier_onnx,
        "--variant", str(variant),
        "--cases", str(cases_json),
        "--out", str(v6_out),
    ]
    if gate_json:
        cmd_v6 += ["--gate", gate_json]
    p6 = subprocess.run(cmd_v6, cwd="/app", capture_output=True, text=True)
    if p6.returncode != 0:
        raise RuntimeError(f"v6 parallel failed:\n{p6.stdout[-1500:]}\n{p6.stderr[-1500:]}")
    res_v6 = json.loads(v6_out.read_text("utf-8"))

    def _cls_match(obs: str, exps: list[str]) -> bool:
        for pat in exps:
            if pat == obs or (pat.endswith("*") and obs.startswith(pat[:-1])):
                return True
        return False

    def _score_engine(eng_doc: dict[str, Any]) -> dict[str, Any]:
        by_cat: dict[str, dict[str, Any]] = {}
        grouped_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tr in eng_doc["trials"]:
            grouped_cat[tr["category"]].append(tr)
        for cname, rows in sorted(grouped_cat.items()):
            pass_arms = [r for r in rows if r["arm"] in ("A_on_A", "B_on_B", "null_A_on_B", "null_B_on_A", "muted")]
            err_arms = [r for r in rows if r["arm"] in ("A_on_B", "B_on_A")]
            pass_clean = sum(1 for r in pass_arms if len(r.get("confirmed", [])) == 0)
            pass_fw_trials = len(pass_arms) - pass_clean
            pass_fw_by_cls = Counter(e["errorClass"] for r in pass_arms for e in r.get("confirmed", []))
            pass_fw_samples = [
                {"id": r["id"], "arm": r["arm"], "confirmed": r.get("confirmed", [])}
                for r in pass_arms
                if r.get("confirmed")
            ][:15]

            hit_exact = 0
            hit_site_any = 0
            hit_any_in_clip = 0
            wrong_cls_fw = 0
            locked_err = sum(1 for r in err_arms if r.get("locked"))
            for r in err_arms:
                tgt = r.get("targetSite")
                exps = r.get("expectedClasses") or []
                confs = r.get("confirmed") or []
                he = any(e["at"] == tgt and _cls_match(e["errorClass"], exps) for e in confs)
                ha = any(e["at"] == tgt for e in confs)
                wc = sum(1 for e in confs if e["at"] == tgt and not _cls_match(e["errorClass"], exps))
                if he:
                    hit_exact += 1
                if ha:
                    hit_site_any += 1
                if confs:
                    hit_any_in_clip += 1
                wrong_cls_fw += wc

            # Strict 4-way pair pass rate (for non-null categories)
            by_pair: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
            for r in rows:
                by_pair[r["pairId"]][r["arm"]] = r
            four_way_total = 0
            four_way_pass_exact = 0
            four_way_pass_any = 0
            for pid, amap in by_pair.items():
                if all(k in amap for k in ("A_on_A", "B_on_B", "A_on_B", "B_on_A")):
                    four_way_total += 1
                    ok_aa = len(amap["A_on_A"]["confirmed"]) == 0
                    ok_bb = len(amap["B_on_B"]["confirmed"]) == 0
                    ab_ex = any(e["at"] == amap["A_on_B"]["targetSite"] and _cls_match(e["errorClass"], amap["A_on_B"]["expectedClasses"]) for e in amap["A_on_B"]["confirmed"])
                    ba_ex = any(e["at"] == amap["B_on_A"]["targetSite"] and _cls_match(e["errorClass"], amap["B_on_A"]["expectedClasses"]) for e in amap["B_on_A"]["confirmed"])
                    ab_any = any(e["at"] == amap["A_on_B"]["targetSite"] for e in amap["A_on_B"]["confirmed"])
                    ba_any = any(e["at"] == amap["B_on_A"]["targetSite"] for e in amap["B_on_A"]["confirmed"])
                    if ok_aa and ok_bb and ab_ex and ba_ex:
                        four_way_pass_exact += 1
                    if ok_aa and ok_bb and ab_any and ba_any:
                        four_way_pass_any += 1

            by_cat[cname] = {
                "pass_arms": len(pass_arms),
                "pass_locked": sum(1 for r in pass_arms if r.get("locked")),
                "pass_clean": pass_clean,
                "pass_fw_trials": pass_fw_trials,
                "pass_fw_rate": round(pass_fw_trials / len(pass_arms), 4) if pass_arms else None,
                "pass_fw_by_cls": dict(pass_fw_by_cls),
                "pass_fw_samples": pass_fw_samples,
                "err_arms": len(err_arms),
                "err_locked": locked_err,
                "err_hit_exact_site_and_class": hit_exact,
                "err_recall_exact": round(hit_exact / len(err_arms), 4) if err_arms else None,
                "err_hit_site_any_class": hit_site_any,
                "err_recall_site_any": round(hit_site_any / len(err_arms), 4) if err_arms else None,
                "err_hit_any_in_clip": hit_any_in_clip,
                "err_wrong_cls_on_site_fw": wrong_cls_fw,
                "four_way_pairs": four_way_total,
                "four_way_pass_exact": four_way_pass_exact,
                "four_way_pass_any_site": four_way_pass_any,
            }
        return by_cat

    # Strict matched-lock intersection (trials where BOTH v5 and v6 locked; muted_control always kept)
    v5_locked_ids = {tr["id"] for tr in res_v5["trials"] if tr.get("locked") or tr.get("category") == "muted_control"}
    v6_locked_ids = {tr["id"] for tr in res_v6["trials"] if tr.get("locked") or tr.get("category") == "muted_control"}
    both_locked_ids = v5_locked_ids & v6_locked_ids
    v5_matched = {"trials": [tr for tr in res_v5["trials"] if tr["id"] in both_locked_ids]}
    v6_matched = {"trials": [tr for tr in res_v6["trials"] if tr["id"] in both_locked_ids]}

    return {
        "schema": "tilawa.v6.parallel-exam-h2h/2",
        "split": split,
        "reciters_used": len(reciter_list),
        "pair_instances_by_cat": dict(pair_counts),
        "total_trials": len(trials),
        "matched_lock_trials": len(both_locked_ids),
        "elapsed_s": round(time.time() - t0, 1),
        "v5_shipped_full": {
            "version": res_v5.get("shippedVersion"),
            "model_sha": res_v5.get("modelSha"),
            "verifier_sha": res_v5.get("verifierSha"),
            "summary": _score_engine(res_v5),
            "matched_lock_summary": _score_engine(v5_matched),
        },
        "v6_integrated_pilot": {
            "stream_dir": stream_dir,
            "verifier": verifier_onnx,
            "gate_json": gate_json or "default",
            "summary": _score_engine(res_v6),
            "matched_lock_summary": _score_engine(v6_matched),
        },
    }


@app.local_entrypoint()
def main(
    split: str = "dev",
    stream_dir: str = "/student/v6-runs/pilot1a-v6-45-c16r0/onnx-c16-l128-r0-int8",
    verifier: str = "/student/v6-runs/pilot1b-v6-45-ctxmask/pilot1b-v6-45-ctxmask-int8.onnx",
    variant: int = 45,
    gate_json: str = "",
    out_name: str = "",
):
    models_v3 = json.loads((ROOT / "packages/tilawa-core/src/models-v3.json").read_text("utf-8"))
    sha_map = {t["tier"]: t["sha256"] for t in models_v3["tiers"]}
    verifier_sha = models_v3["verifier"]["sha256"]
    src_tar = _pack_both(ROOT, variant)
    res = run_parallel_head_to_head.remote(
        src_tar, split, stream_dir, verifier, variant, 35, 3, sha_map["full"], verifier_sha, gate_json
    )
    fname = out_name or f"parallel-exam-{split}-v5-vs-v6.json"
    out_p = (ROOT / ".scratch/v6" / f"{fname}")
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_p} (trials={res['total_trials']}, elapsed={res['elapsed_s']}s)")
    for cname in sorted(res["v5_shipped_full"]["summary"].keys()):
        s5 = res["v5_shipped_full"]["summary"][cname]
        s6 = res["v6_integrated_pilot"]["summary"][cname]
        print(
            f"[{cname:22s}] "
            f"v5: exact={s5['err_hit_exact_site_and_class']}/{s5['err_arms']} (site={s5['err_hit_site_any_class']}) pass_FW={s5['pass_fw_trials']}/{s5['pass_arms']} 4way={s5['four_way_pass_exact']}/{s5['four_way_pairs']} | "
            f"v6: exact={s6['err_hit_exact_site_and_class']}/{s6['err_arms']} (site={s6['err_hit_site_any_class']}) pass_FW={s6['pass_fw_trials']}/{s6['pass_arms']} 4way={s6['four_way_pass_exact']}/{s6['four_way_pairs']}"
        )
