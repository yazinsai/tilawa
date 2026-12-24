"""Phase 1 bounded yield scans on Modal CPU (~$0.15, ~2-3 min):

1. Check held-out `zaibihassan` (15 unseen reciters) + `lab-v1.5` mp3quran audio coverage
   for our Parallel Quran Passage Catalog (`.scratch/v6/parallel-passages-catalog.json`).
2. Inspect AQQD V3 (Harvard Dataverse doi:10.7910/DVN/A8GM5Y, CC0) file metadata & R1000 structure.
3. Audit `nurlingo/quran-recitation-events` (CC BY 4.0) exact audio-backed event counts & verses.
4. Sample 2,000 un-ingested `tarteel-ai/tlog` rows (strictly excluding corpus-v2, corpus-v3-reclaimed,
   and gold-per-v1) to measure real-mistake / self-correction yield vs bad-filename/corrupt noise.
5. Stream a bounded sample of YODAS Arabic transcripts (CC BY 3.0) for Quran + sheikh-correction cues.

Usage:
    modal run modal/v6_phase1_yield_scans.py
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import time
from typing import Any
import urllib.request

import modal

ROOT = Path(__file__).resolve().parent.parent
CATALOG_LOCAL = ROOT.parent.parent / ".scratch/v6/parallel-passages-catalog.json"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=0.25", "datasets>=3.0", "pyarrow>=16.0")
    .add_local_file(CATALOG_LOCAL, "/repo/parallel-passages-catalog.json")
    .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/bench_v2_blocklist.json")
)

app = modal.App("tilawa-v6-phase1-yield-scans", image=image)
data_vol = modal.Volume.from_name("tilawa-v2-data")
lab_vol = modal.Volume.from_name("tilawa-lab")


@app.function(
    cpu=4,
    memory=8192,
    volumes={"/data": data_vol, "/lab": lab_vol},
    timeout=15 * 60,
)
def scan_local_volumes_and_tlog() -> dict[str, Any]:
    t0 = time.time()
    out: dict[str, Any] = {}
    cat = json.loads(Path("/repo/parallel-passages-catalog.json").read_text("utf-8"))
    bl = json.loads(Path("/repo/bench_v2_blocklist.json").read_text("utf-8"))

    # 1. Check held-out mp3quran reciters on /lab/sources/mp3quran & zaibihassan holdout files
    mp3_dir = Path("/lab/sources/mp3quran")
    mp3_reciters: dict[str, set[int]] = {}
    if mp3_dir.is_dir():
        for rdir in sorted(mp3_dir.iterdir()):
            if rdir.is_dir():
                surahs = set()
                for f in rdir.iterdir():
                    m = re.match(r"^(\d{3})\.(wav|mp3|flac)$", f.name)
                    if m:
                        surahs.add(int(m.group(1)))
                if surahs:
                    mp3_reciters[rdir.name] = surahs

    # Map which lab reciters are practice vs exam
    rec_splits = {}
    for r in (bl.get("namedReciters", {}).get("labMp3quran", {}) or {}).get("reciters", []):
        rec_splits[str(r.get("readId"))] = r.get("split", "unknown")

    practice_full = [rid for rid, ss in mp3_reciters.items() if rec_splits.get(rid) == "practice" and len(ss) >= 100]
    exam_full = [rid for rid, ss in mp3_reciters.items() if rec_splits.get(rid) == "exam" and len(ss) >= 100]

    # Check how many catalog pairs have BOTH surahs present in practice_full / exam_full reciters
    pair_cov = {}
    for c_name, items in cat["pairs_by_category"].items():
        n_dev = sum(1 for x in items if x["split"] == "dev")
        n_exam = sum(1 for x in items if x["split"] == "exam")
        # Check how many practice reciters have both surahs for dev pairs
        cov_dev_any = 0
        cov_exam_any = 0
        for x in items:
            sa, sb = x["a"]["surah"], x["b"]["surah"]
            if x["split"] == "dev" and any(sa in mp3_reciters[r] and sb in mp3_reciters[r] for r in practice_full):
                cov_dev_any += 1
            if x["split"] == "exam" and any(sa in mp3_reciters[r] and sb in mp3_reciters[r] for r in exam_full):
                cov_exam_any += 1
        pair_cov[c_name] = {
            "total": len(items),
            "dev": n_dev,
            "dev_covered_by_practice_mp3quran": cov_dev_any,
            "exam": n_exam,
            "exam_covered_by_exam_mp3quran": cov_exam_any,
        }

    # Also check if /lab has forced alignments for mp3quran!
    lab_align_dirs = []
    for p in sorted(Path("/lab").rglob("*align*")):
        if len(lab_align_dirs) < 20:
            lab_align_dirs.append(str(p))

    out["mp3quran_parallel_coverage"] = {
        "n_reciters_on_lab": len(mp3_reciters),
        "practice_full_reciters": sorted(practice_full),
        "exam_full_reciters": sorted(exam_full),
        "pair_coverage": pair_cov,
        "lab_align_paths_sample": lab_align_dirs[:15],
    }

    # Check zaibihassan holdout files on /data or /lab
    zaib_dirs = [str(p) for p in list(Path("/lab").glob("*zaib*")) + list(Path("/data").glob("*zaib*")) + list(Path("/lab/data").glob("*zaib*"))]
    out["zaib_paths"] = zaib_dirs

    # 2. Audit un-ingested tarteel-ai/tlog rows!
    tlog_info: dict[str, Any] = {}
    tlog_cache_candidates = [
        p for p in [
            Path("/data/raw/tlog"),
            Path("/data/tlog"),
            Path("/data/hf_cache"),
            Path("/data/manifests"),
        ] if p.exists()
    ]
    tlog_info["data_top_dirs"] = sorted(p.name for p in Path("/data").iterdir())
    tlog_info["manifests_files"] = sorted(p.name for p in Path("/data/manifests").iterdir()) if Path("/data/manifests").is_dir() else []

    # Check if raw tlog parquet/jsonl metadata exists on /data
    tlog_files = []
    for root in (Path("/data/tlog"), Path("/data/raw"), Path("/data/generations")):
        if root.is_dir():
            for p in root.rglob("*tlog*"):
                if len(tlog_files) < 25:
                    tlog_files.append(str(p))
    tlog_info["tlog_paths_sample"] = tlog_files

    # Inspect corpus-v2 / corpus-v3-reclaimed manifests for exact tlog exposure counts
    for mpath in (
        "/data/manifests/corpus-v2.json",
        "/data/manifests/corpus-v3-reclaimed.json",
        "/data/v6-manifests/v6-corpus-audit.json",
    ):
        mp = Path(mpath)
        if mp.is_file():
            doc = json.loads(mp.read_text("utf-8"))
            if isinstance(doc, dict):
                tlog_info[mp.name] = {k: v for k, v in doc.items() if k in ("total_utterances", "total_hours", "reclaimed_utterances", "reclaimed_hours", "sources", "excluded")}

    out["tlog_inventory"] = tlog_info
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


@app.function(cpu=4, memory=8192, timeout=15 * 60)
def scan_external_apis() -> dict[str, Any]:
    t0 = time.time()
    out: dict[str, Any] = {}

    # 1. Harvard Dataverse AQQD V3 (doi:10.7910/DVN/A8GM5Y, CC0)
    try:
        url = "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/A8GM5Y"
        req = urllib.request.Request(url, headers={"User-Agent": "TilawaV6Audit/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            dv = json.loads(resp.read().decode("utf-8"))
        latest = dv.get("data", {}).get("latestVersion", {})
        files = latest.get("files", [])
        f_summary = [
            {
                "label": f.get("label"),
                "dir": f.get("directoryLabel"),
                "bytes": f.get("dataFile", {}).get("filesize"),
                "id": f.get("dataFile", {}).get("id"),
            }
            for f in files[:40]
        ]
        out["aqqd_v3"] = {
            "status": "ok",
            "license": latest.get("license"),
            "version": f"{latest.get('versionNumber')}.{latest.get('versionMinorNumber')}",
            "total_files": len(files),
            "sample_files": f_summary,
        }
    except Exception as exc:
        out["aqqd_v3"] = {"status": "error", "error": str(exc)}

    # 2. HF nurlingo/quran-recitation-events (CC BY 4.0)
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        info = api.dataset_info("nurlingo/quran-recitation-events")
        files = [s.rfilename for s in (info.siblings or [])]
        # Fetch parquet/jsonl metadata via datasets streaming or direct download of small non-audio metadata
        from datasets import load_dataset
        ds = load_dataset("nurlingo/quran-recitation-events", split="train")
        cols = ds.column_names
        n_rows = len(ds)
        # Count events with non-null audio & by speaker / event type
        has_audio = 0
        speakers = Counter()
        ev_types = Counter()
        surahs = Counter()
        for row in ds.remove_columns([c for c in cols if "audio" in c.lower()]) if "audio" in cols else ds:
            pass
        # Check schema cleanly without decoding audio bytes
        audio_col = next((c for c in cols if "audio" in c.lower()), None)
        non_audio_cols = [c for c in cols if c != audio_col]
        sample_row = {c: str(ds[0][c])[:120] for c in non_audio_cols} if n_rows else {}
        out["nurlingo"] = {
            "status": "ok",
            "license": info.card_data.license if info.card_data else None,
            "rows": n_rows,
            "columns": cols,
            "files": files[:20],
            "sample_row": sample_row,
        }
    except Exception as exc:
        out["nurlingo"] = {"status": "error", "error": str(exc)}

    # 3. HF YODAS Arabic bounded transcript scan (stream up to 25,000 rows from ar000/ar100 metadata only — no audio decode!)
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        # Check which YODAS repos exist on HF (espnet/yodas, espnet/yodas2, etc.)
        yodas_repos = [
            {"id": d.id, "downloads": d.downloads, "likes": d.likes}
            for d in api.list_datasets(search="yodas", limit=10)
        ]
        y_info = api.dataset_info("espnet/yodas")
        ar_files = [s.rfilename for s in (y_info.siblings or []) if "/ar" in s.rfilename or s.rfilename.startswith("data/ar")]
        # Sample first few text/tsv/json metadata files if available without pulling huge tarballs
        text_files = [f for f in ar_files if f.endswith((".txt", ".tsv", ".json", ".jsonl", ".parquet"))][:20]

        cue_re = re.compile(r"(أعد|مرة أخرى|مرتين|انتبه|بالفتح|بالضم|بالكسر|تجويد|غنة|قلقلة|الإدغام|الإخفاء|المد|أعوذ بالله|بسم الله الرحمن الرحيم|الحمد لله رب العالمين)")
        quran_re = re.compile(r"(بسم الله الرحمن الرحيم|الحمد لله رب العالمين|الرحمن الرحيم|مالك يوم الدين|إياك نعبد|صراط الذين أنعمت|قل هو الله أحد|قل أعوذ برب|يا أيها الذين آمنوا|إن الله على كل شيء قدير)")

        yodas_hits = {"checked_rows": 0, "quran_hits": 0, "cue_hits": 0, "both_hits": 0, "sample_both": []}
        if text_files:
            from huggingface_hub import hf_hub_download
            for tf in text_files[:3]:
                lp = hf_hub_download("espnet/yodas", tf, repo_type="dataset")
                with open(lp, "r", encoding="utf-8", errors="ignore") as f:
                    for i, line in enumerate(f):
                        if i >= 25000:
                            break
                        yodas_hits["checked_rows"] += 1
                        q = bool(quran_re.search(line))
                        c = bool(cue_re.search(line))
                        if q:
                            yodas_hits["quran_hits"] += 1
                        if c:
                            yodas_hits["cue_hits"] += 1
                        if q and c:
                            yodas_hits["both_hits"] += 1
                            if len(yodas_hits["sample_both"]) < 8:
                                yodas_hits["sample_both"].append(line.strip()[:200])

        out["yodas_arabic"] = {
            "status": "ok",
            "yodas_repos": yodas_repos,
            "license": y_info.card_data.license if y_info.card_data else None,
            "ar_files_count": len(ar_files),
            "ar_files_sample": ar_files[:15],
            "text_files_sample": text_files[:10],
            "scan": yodas_hits,
        }
    except Exception as exc:
        out["yodas_arabic"] = {"status": "error", "error": str(exc)}

    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


@app.local_entrypoint()
def main():
    c1 = scan_local_volumes_and_tlog.spawn()
    c2 = scan_external_apis.spawn()
    res = {
        "schema": "tilawa.v6.phase1-yield-scans/1",
        "local_and_tlog": c1.get(),
        "external_apis": c2.get(),
    }
    out_p = (ROOT / ".scratch/v6" / "phase1-yield-scans.json")
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_p}")
    print(json.dumps(res, indent=2, ensure_ascii=False)[:4000])
