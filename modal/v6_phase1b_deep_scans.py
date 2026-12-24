"""Phase 1B fast deep yield scans on Modal CPU (~$0.05, <60s):
1. Check actual `/lab/data/sources/mp3quran` coverage & `.align.json` schema for our Parallel-Passage Catalog.
2. Fetch AQQD V3 (CC0) `README_FIRST.txt` (6 KB) + `AQQD_V3_audio_manifest.tab` (8 MB) metadata only.
3. Scan actual `text/` transcripts in `espnet/yodas` / `espnet/yodas3.1` Arabic for Quran + teacher-correction cues.
4. Full audio-backed event breakdown of `nurlingo/quran-recitation-events` (train + test).
"""

from __future__ import annotations

from collections import Counter
import csv
import io
import json
from pathlib import Path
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

app = modal.App("tilawa-v6-phase1b-deep-scans", image=image)
lab_vol = modal.Volume.from_name("tilawa-lab")


@app.function(cpu=4, memory=8192, volumes={"/lab": lab_vol}, timeout=10 * 60)
def scan_mp3quran_parallel() -> dict[str, Any]:
    cat = json.loads(Path("/repo/parallel-passages-catalog.json").read_text("utf-8"))
    bl = json.loads(Path("/repo/bench_v2_blocklist.json").read_text("utf-8"))
    rec_splits = {}
    for r in (bl.get("namedReciters", {}).get("labMp3quran", {}) or {}).get("reciters", []):
        rec_splits[str(r.get("readId"))] = r.get("split", "unknown")

    base = Path("/lab/data/sources/mp3quran")
    rec_surahs_wav: dict[str, set[int]] = {}
    rec_surahs_align: dict[str, set[int]] = {}
    sample_align = None
    if base.is_dir():
        for rdir in sorted(base.iterdir()):
            if not rdir.is_dir():
                continue
            ws, als = set(), set()
            for f in rdir.iterdir():
                mw = re.match(r"^(\d{3})\.(wav|mp3|flac)$", f.name)
                if mw:
                    ws.add(int(mw.group(1)))
                ma = re.match(r"^(\d{3})\.align\.json$", f.name)
                if ma:
                    als.add(int(ma.group(1)))
                    if sample_align is None:
                        doc = json.loads(f.read_text("utf-8"))
                        sample_align = {
                            "path": str(f),
                            "type": type(doc).__name__,
                            "keys": list(doc.keys())[:15] if isinstance(doc, dict) else None,
                            "sample": (
                                {k: (v[:2] if isinstance(v, list) else v) for k, v in list(doc.items())[:8]}
                                if isinstance(doc, dict)
                                else doc[:2]
                            ),
                        }
            if ws or als:
                rec_surahs_wav[rdir.name] = ws
                rec_surahs_align[rdir.name] = als

    both_by_rec = {r: rec_surahs_wav.get(r, set()) & rec_surahs_align.get(r, set()) for r in set(rec_surahs_wav) | set(rec_surahs_align)}
    prac_recs = sorted(r for r, s in both_by_rec.items() if rec_splits.get(r) == "practice" and s)
    exam_recs = sorted(r for r, s in both_by_rec.items() if rec_splits.get(r) == "exam" and s)

    cov = {}
    for cname, items in cat["pairs_by_category"].items():
        dev_items = [x for x in items if x["split"] == "dev"]
        exam_items = [x for x in items if x["split"] == "exam"]
        dev_pair_rec_hits = 0
        dev_pairs_covered = 0
        for x in dev_items:
            sa, sb = x["a"]["surah"], x["b"]["surah"]
            hits = [r for r in prac_recs if sa in both_by_rec[r] and sb in both_by_rec[r]]
            if hits:
                dev_pairs_covered += 1
                dev_pair_rec_hits += len(hits)
        exam_pair_rec_hits = 0
        exam_pairs_covered = 0
        for x in exam_items:
            sa, sb = x["a"]["surah"], x["b"]["surah"]
            hits = [r for r in exam_recs if sa in both_by_rec[r] and sb in both_by_rec[r]]
            if hits:
                exam_pairs_covered += 1
                exam_pair_rec_hits += len(hits)
        cov[cname] = {
            "dev_pairs_total": len(dev_items),
            "dev_pairs_with_audio_and_align": dev_pairs_covered,
            "dev_reciter_pair_instances": dev_pair_rec_hits,
            "exam_pairs_total": len(exam_items),
            "exam_pairs_with_audio_and_align": exam_pairs_covered,
            "exam_reciter_pair_instances": exam_pair_rec_hits,
        }

    return {
        "n_reciters_total": len(both_by_rec),
        "practice_reciters": {r: len(both_by_rec[r]) for r in prac_recs},
        "exam_reciters": {r: len(both_by_rec[r]) for r in exam_recs},
        "coverage": cov,
        "sample_align": sample_align,
    }


@app.function(cpu=4, memory=8192, timeout=10 * 60)
def scan_aqqd_yodas_nurlingo() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1. AQQD V3 README + manifest.tab (small text files only!)
    try:
        req1 = urllib.request.Request("https://dataverse.harvard.edu/api/access/datafile/14372559", headers={"User-Agent": "TilawaV6Audit/1.0"})
        readme_txt = urllib.request.urlopen(req1, timeout=30).read().decode("utf-8", errors="replace")

        req2 = urllib.request.Request("https://dataverse.harvard.edu/api/access/datafile/14372549", headers={"User-Agent": "TilawaV6Audit/1.0"})
        tab_txt = urllib.request.urlopen(req2, timeout=60).read().decode("utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(tab_txt), delimiter="\t")
        cols = reader.fieldnames
        n_rows = 0
        styles = Counter()
        reciters_by_style: dict[str, set[str]] = {}
        r1000_rows = 0
        r1000_styles = Counter()
        sample_rows = []
        for row in reader:
            n_rows += 1
            if len(sample_rows) < 5:
                sample_rows.append(dict(row))
            # Guess style/reciter/subset columns dynamically
            st = row.get("style") or row.get("qiraah") or row.get("Style") or row.get("style_id") or ""
            rc = row.get("reciter") or row.get("reciter_id") or row.get("Reciter") or ""
            fp = " ".join(str(v) for v in row.values())
            if st:
                styles[st] += 1
                reciters_by_style.setdefault(st, set()).add(rc)
            if "R1000" in fp or "r1000" in fp.lower():
                r1000_rows += 1
                if st:
                    r1000_styles[st] += 1
        out["aqqd_v3"] = {
            "readme_excerpt": readme_txt[:3500],
            "manifest_cols": cols,
            "manifest_rows": n_rows,
            "styles_counts": dict(styles.most_common(20)),
            "reciters_per_style": {k: len(v) for k, v in reciters_by_style.items()},
            "r1000_rows": r1000_rows,
            "r1000_styles": dict(r1000_styles),
            "sample_rows": sample_rows,
        }
    except Exception as exc:
        out["aqqd_v3"] = {"error": str(exc)}

    # 2. YODAS Arabic actual text/ transcripts scan
    try:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        y_info = api.dataset_info("espnet/yodas")
        all_ar = [s.rfilename for s in (y_info.siblings or []) if "/ar" in s.rfilename or s.rfilename.startswith("data/ar")]
        text_files = [f for f in all_ar if "/text/" in f or "text" in f.lower()]
        # Also check espnet/yodas3.1 Arabic files
        y3_info = api.dataset_info("espnet/yodas3.1")
        y3_ar = [s.rfilename for s in (y3_info.siblings or []) if "/ar" in s.rfilename or "ar0" in s.rfilename or "ar1" in s.rfilename]

        cue_re = re.compile(r"(أعد|مرة أخرى|مرتين|انتبه|بالفتح|بالضم|بالكسر|تجويد|غنة|قلقلة|الإدغام|الإخفاء|المد|خطأ|الصحيح)")
        quran_re = re.compile(r"(بسم الله الرحمن الرحيم|الحمد لله رب العالمين|الرحمن الرحيم|مالك يوم الدين|إياك نعبد|صراط الذين أنعمت|قل هو الله أحد|قل أعوذ برب|يا أيها الذين آمنوا|أعوذ بالله من الشيطان)")

        scan = {"files_checked": 0, "rows_checked": 0, "quran_hits": 0, "cue_hits": 0, "both_hits": 0, "sample_quran": [], "sample_both": []}
        for tf in text_files[:6]:
            lp = hf_hub_download("espnet/yodas", tf, repo_type="dataset")
            scan["files_checked"] += 1
            with open(lp, "r", encoding="utf-8", errors="ignore") as f:
                for i, line in enumerate(f):
                    if i >= 20000:
                        break
                    scan["rows_checked"] += 1
                    q = bool(quran_re.search(line))
                    c = bool(cue_re.search(line))
                    if q:
                        scan["quran_hits"] += 1
                        if len(scan["sample_quran"]) < 6:
                            scan["sample_quran"].append(line.strip()[:180])
                    if c:
                        scan["cue_hits"] += 1
                    if q and c:
                        scan["both_hits"] += 1
                        if len(scan["sample_both"]) < 8:
                            scan["sample_both"].append(line.strip()[:200])

        out["yodas_text_scan"] = {
            "yodas_text_files_total": len(text_files),
            "yodas_text_files_sample": text_files[:10],
            "yodas3_1_ar_files_total": len(y3_ar),
            "yodas3_1_ar_sample": y3_ar[:10],
            "scan": scan,
        }
    except Exception as exc:
        out["yodas_text_scan"] = {"error": str(exc)}

    # 3. Nurlingo full train+test audio-backed breakdown
    try:
        from datasets import load_dataset
        n_stats = {}
        for split in ("train", "test"):
            ds = load_dataset("nurlingo/quran-recitation-events", split=split)
            has_aud = 0
            ev_labels = Counter()
            ev_labels_with_audio = Counter()
            for r in ds:
                ha = bool(r.get("has_audio"))
                if ha:
                    has_aud += 1
                for ev in (r.get("events") or []):
                    lbl = str(ev.get("label") or "unknown")
                    ev_labels[lbl] += 1
                    if ha:
                        ev_labels_with_audio[lbl] += 1
            n_stats[split] = {
                "rows": len(ds),
                "has_audio": has_aud,
                "events_all": dict(ev_labels),
                "events_with_audio": dict(ev_labels_with_audio),
            }
        out["nurlingo_breakdown"] = n_stats
    except Exception as exc:
        out["nurlingo_breakdown"] = {"error": str(exc)}

    return out


@app.local_entrypoint()
def main():
    c1 = scan_mp3quran_parallel.spawn()
    c2 = scan_aqqd_yodas_nurlingo.spawn()
    res = {
        "mp3quran_parallel": c1.get(),
        "external_deep": c2.get(),
    }
    out_p = (ROOT / ".scratch/v6" / "phase1b-deep-scans.json")
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_p}")
    print("\n=== MP3QURAN PARALLEL COVERAGE ===")
    print(json.dumps(res["mp3quran_parallel"]["coverage"], indent=2))
    print("practice reciters:", len(res["mp3quran_parallel"]["practice_reciters"]), "exam reciters:", len(res["mp3quran_parallel"]["exam_reciters"]))
    print("\n=== YODAS TEXT SCAN ===")
    print(json.dumps(res["external_deep"].get("yodas_text_scan"), indent=2, ensure_ascii=False)[:1500])
    print("\n=== NURLINGO ===")
    print(json.dumps(res["external_deep"].get("nurlingo_breakdown"), indent=2))
    print("\n=== AQQD V3 ===")
    aqqd = res["external_deep"].get("aqqd_v3") or {}
    print("cols:", aqqd.get("manifest_cols"), "rows:", aqqd.get("manifest_rows"), "r1000:", aqqd.get("r1000_rows"))
    print("styles:", aqqd.get("styles_counts"))
    print("README:\n", (aqqd.get("readme_excerpt") or "")[:1200])
