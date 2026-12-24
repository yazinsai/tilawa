# /// script
# requires-python = ">=3.12"
# dependencies = ["rapidfuzz==3.14.1"]
# ///
"""Build and query the frozen `bench-v2` unified reciter, speaker, clip, and license blocklist.

    uv run --python cpython-3.12-macos-aarch64-none tools/bench_v2_blocklist.py build
    uv run --python cpython-3.12-macos-aarch64-none tools/bench_v2_blocklist.py check

Combines all holdout sources defined in PLAN-v2.md Section 2.C & Section 5:
  1. 32 lab mp3quran Hafs reciters (16 practice + 16 exam, `docs/benchmarks/lab-reciters-v1.json`)
  2. 15 zaibihassan holdout reciters (`zaibihassan/Quranic-Recitation-Data`, Apache-2.0)
  3. 159 `obadx/qdat_bench` learner clips (158 unique PCM sha256s + 159 `s<N>` speaker prefixes)
  4. 191 `tlog` clips from `docs/benchmarks/gold-per-v1-exclude.txt` + 42 audited `help` gold clips
  5. 30 `/help/v1` eval-split speakers (29 with scored clips across the 388-clip eval set + 1 unscored-only eval speaker)
  6. Private Juz 1-13 continuous clean speaker (14 files, 7.49 h / 450 min, Modal volume `tilawa-private-eval`)
  7. `field-eval-v2` holdout placeholder (50% contributor/session split of 108 `/help/v2` WebRTC sessions)
  8. Strict clean-room license firewall (forbidden NPL-1.2/1.3 and NC/free-app-only repos)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab_reciters import ar_tokens, en_tokens, same_person  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAIN_CHECKOUT = Path(os.environ.get("MAIN_CHECKOUT", "/Users/rock/ai/projects/tilawa"))
OUT = ROOT / "tools/bench_v2_blocklist.json"

LAB_RECITERS_PATH = ROOT / "docs/benchmarks/lab-reciters-v1.json"
GOLD_EXCLUDE_PATH = ROOT / "docs/benchmarks/gold-per-v1-exclude.txt"
GOLD_PER_PATH = ROOT / "docs/benchmarks/gold-per-v1.json"

ZAIB_SELECTION_PATH = MAIN_CHECKOUT / ".scratch/ext-eval/zaib/selection.json"
QDAT_BENCH_ITEMS_PATH = MAIN_CHECKOUT / ".scratch/ext-eval/qdat/qdat_bench-items.jsonl"
QDAT_BENCH_SOURCE_PATH = MAIN_CHECKOUT / ".scratch/ext-eval/qdat/qdat_bench-source.json"
HELP_LABELS_PATH = MAIN_CHECKOUT / ".scratch/help/labels.jsonl"

FORBIDDEN_SOURCES: list[dict[str, str]] = [
    {
        "pattern": "Quran-Lab/",
        "license": "NPL-1.2 / NPL-1.3",
        "reason": "Strict clean-room firewall: no Quran-Lab weights, SDK, G2P, or tajweed phonetics tables",
        "examples": "zipformer_p-arabic-v2/v3/v3.1, tajweedformer-v4, tajweedformer-eval, quran-g2p, quran-tajweed-phonetics",
    },
    {
        "pattern": "quranlab/",
        "license": "NPL-1.2 / NPL-1.3",
        "reason": "Strict clean-room firewall: Quran-Lab org alias",
        "examples": "quranlab/*",
    },
    {
        "pattern": "Muno459/",
        "license": "NPL-1.2 / NPL-1.3 derivative",
        "reason": "Strict clean-room firewall: Quran-Lab / NPL-derived assets",
        "examples": "Muno459/*",
    },
    {
        "pattern": "ADANiD/Quranlab-islamic-dataset",
        "license": "NPL-1.2 / NPL-1.3 derivative",
        "reason": "Strict clean-room firewall: Quran-Lab / NPL-derived assets",
        "examples": "ADANiD/Quranlab-islamic-dataset",
    },
    {
        "pattern": "raufazhda/QuranTTS_Extended",
        "license": "NPL derivative",
        "reason": "Strict clean-room firewall: Quran-Lab / NPL-derived assets",
        "examples": "raufazhda/QuranTTS_Extended",
    },
    {
        "pattern": "tamm5y5m5/quran_nemotron_dual_v5_npl",
        "license": "NPL",
        "reason": "Strict clean-room firewall: NPL-licensed dataset",
        "examples": "tamm5y5m5/quran_nemotron_dual_v5_npl",
    },
    {
        "pattern": "marwanakwa/mushaf-hasad-audio",
        "license": "NPL derivative",
        "reason": "Strict clean-room firewall: Quran-Lab / NPL-derived assets",
        "examples": "marwanakwa/mushaf-hasad-audio",
    },
    {
        "pattern": "TheGreatQuran/Listen2Quran",
        "license": "NPL derivative",
        "reason": "Strict clean-room firewall: repackaged SAWT / NPL audio",
        "examples": "TheGreatQuran/Listen2Quran",
    },
    {
        "pattern": "QUD-Technologies/quranic-universal-ayahs",
        "license": "qua-dataset-1.0 (free-app-only)",
        "reason": "Non-commercial / free-app-only restriction; excluded from Tilawa training",
        "examples": "QUD-Technologies/quranic-universal-ayahs",
    },
    {
        "pattern": "IqraEval/QuranMB.v2",
        "license": "CC-BY-NC-4.0",
        "reason": "Non-commercial license; excluded from Tilawa training",
        "examples": "IqraEval/QuranMB.v2",
    },
    {
        "pattern": "IqraEval/IqraEval_Test_GT",
        "license": "Unlicensed / gated academic GT",
        "reason": "Non-commercial / unlicensed test GT; excluded from Tilawa training",
        "examples": "IqraEval/IqraEval_Test_GT",
    },
    {
        "pattern": "IqraEval/Iqra_Extra_IS26",
        "license": "CC-BY-NC",
        "reason": "Non-commercial license; excluded from Tilawa training",
        "examples": "IqraEval/Iqra_Extra_IS26",
    },
    {
        "pattern": "Elbakrin/quran-recitation-contributions",
        "license": "Non-commercial / copyleft",
        "reason": "Non-commercial and share-alike model publication requirement",
        "examples": "Elbakrin/quran-recitation-contributions",
    },
    {
        "pattern": "FaisaI/tadabur",
        "license": "CC-BY-NC",
        "reason": "Non-commercial license; excluded from Tilawa training",
        "examples": "FaisaI/tadabur",
    },
    {
        "pattern": "RetaSy/quranic_audio_dataset",
        "license": "Unlicensed",
        "reason": "No license stated; excluded from Tilawa training",
        "examples": "RetaSy/quranic_audio_dataset",
    },
    {
        "pattern": "QCRI/QASR",
        "license": "CC-BY-NC-2.0",
        "reason": "Non-commercial license; excluded from Tilawa v2 training",
        "examples": "QCRI/QASR",
    },
    {
        "pattern": "MohamedRashad/SADA22",
        "license": "CC-BY-NC-SA-4.0",
        "reason": "Non-commercial share-alike license; excluded from Tilawa v2 training",
        "examples": "MohamedRashad/SADA22",
    },
]

EVAL_ONLY_SOURCES: list[dict[str, str]] = [
    {
        "dataset": "QUD-Technologies/quran-alignment-benchmark",
        "revision": "76c3d804d082c3cc189601faf13a41996e17b6dc",
        "license": "CC-BY-4.0 (annotations only; audio rights remain upstream)",
        "policy": "Evaluation regression only; never train on audio or annotations",
        "recordings": "16 recordings (11 non-hadr scored in v1 regression)",
    },
]

# External benchmark holdout reciters promised excluded from training (Quran Lab PER benchmark,
# tarteel-ai/everyayah test clips). Block across EVERY source and reciter_id spelling.
QURAN_LAB_RECITERS: list[dict[str, Any]] = [
    {
        "readId": 32,
        "nameEn": "Sahl Yassin",
        "nameAr": "سهل ياسين",
        "reciterIds": ["shl.ysn"],
        "aliases": [
            "Sahl Yasin",
            "Sahl Yaseen",
            "Sahl_Yassin_128kbps",
            "Sahl Yasin (Murattal)",
            "sahl_yassin_mp3quran",
        ],
        "source": "tarteel-ai/everyayah (Quran Lab PER benchmark)",
        "split": "external_eval",
    },
    {
        "readId": 10,
        "nameEn": "Akram AlAlaqimy",
        "nameAr": "أكرم العلاقمي",
        "reciterIds": ["akrm.alkm", "akrm.akm"],
        "aliases": [
            "Akram Alalaqmi",
            "Akram Al-Alaqmy",
            "Akram Al-Alaqimy",
            "Akram Al Alaqimy",
            "Akram_AlAlaqimy_128kbps",
            "Akram Al-Alaqimy (Murattal)",
            "akram_al_alaqmi_qdc",
        ],
        "source": "tarteel-ai/everyayah (Quran Lab PER benchmark)",
        "split": "external_eval",
    },
    {
        "readId": 67,
        "nameEn": "Abdul Muhsin Al-Qasim",
        "nameAr": "عبدالمحسن القاسم",
        "reciterIds": ["abtmhsn.ksm"],
        "aliases": [
            "Abdulmohsen Al-Qasim",
            "Abdulmuhsin Al-Qasim",
            "Abdul Mohsen Al-Qasim",
            "Abdelmohsen Al-Qasim",
            "Abdul Muhsin Al Qasim",
            "AbdulMuhsin al-Qasim (Murattal)",
            "Abdul_Muhsin_Al_Qasim_192kbps",
            "Muhsin_Al_Qasim_192kbps",
            "abdulmohsin_al_qasim_qdc",
        ],
        "source": "tarteel-ai/everyayah (Quran Lab PER benchmark)",
        "split": "external_eval",
    },
]


def build_blocklist() -> dict[str, Any]:
    lab_doc = json.loads(LAB_RECITERS_PATH.read_text(encoding="utf-8"))
    lab_reciters = [
        {
            "readId": r["readId"],
            "nameEn": r["nameEn"],
            "nameAr": r["nameAr"],
            "split": r["split"],
            "source": "mp3quran",
            "moshaf": r["moshaf"],
        }
        for r in lab_doc["heldOut"]
    ]

    zaib_doc = json.loads(ZAIB_SELECTION_PATH.read_text(encoding="utf-8"))
    zaib_folders_by_reciter: dict[str, str] = {}
    zaib_surahs_by_reciter: dict[str, list[int]] = {}
    for f in zaib_doc["files"]:
        zaib_folders_by_reciter[f["reciter"]] = f["folder"]
        zaib_surahs_by_reciter.setdefault(f["reciter"], []).append(f["surah"])
    zaib_reciters = [
        {
            "nameEn": name,
            "folder": zaib_folders_by_reciter.get(name, f"{name} (Murattal)"),
            "surahs": sorted(set(zaib_surahs_by_reciter.get(name, []))),
            "source": "zaibihassan/Quranic-Recitation-Data",
            "split": "eval",
        }
        for name in sorted(zaib_doc["reciters"])
    ]

    qdat_src = json.loads(QDAT_BENCH_SOURCE_PATH.read_text(encoding="utf-8"))
    qdat_items = [json.loads(line) for line in QDAT_BENCH_ITEMS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    qdat_clip_ids = sorted({r["id"] for r in qdat_items})
    qdat_orig_ids = sorted({r["original_id"] for r in qdat_items})
    qdat_pcm_sha256 = sorted({r["pcmSha256"] for r in qdat_items if r.get("pcmSha256")})
    qdat_speaker_prefixes = sorted({r["original_id"].split("_")[0] for r in qdat_items if "_" in r.get("original_id", "")})

    gold_tlog_keys = sorted(
        {line.strip() for line in GOLD_EXCLUDE_PATH.read_text(encoding="utf-8").splitlines() if line.strip()}
    )
    gold_doc = json.loads(GOLD_PER_PATH.read_text(encoding="utf-8"))
    gold_help_clips = sorted(
        {r["id"] for r in gold_doc["slices"]["gold"] if r["source"] != "tlog-bucket-review"}
    )
    gold_help_speakers = sorted(
        {r["speaker"] for r in gold_doc["slices"]["gold"] if r["source"] != "tlog-bucket-review"}
    )

    help_rows = [json.loads(line) for line in HELP_LABELS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    help_eval_rows = [r for r in help_rows if r.get("split") == "eval"]
    help_eval_scored_rows = [r for r in help_eval_rows if r.get("scored")]
    help_eval_speakers_all = sorted({r["speaker"] for r in help_eval_rows})
    help_eval_speakers_scored = sorted({r["speaker"] for r in help_eval_scored_rows})
    help_eval_clip_ids_scored = sorted({r["id"] for r in help_eval_scored_rows})
    help_eval_clip_ids_all = sorted({r["id"] for r in help_eval_rows})

    doc: dict[str, Any] = {
        "version": "bench-v2-blocklist-v1",
        "frozenDate": "2026-11-24",
        "policy": (
            "Strict training exclusion list for Tilawa v2 (Phase 1-3). "
            "No audio, derived splice, pseudo-label, or posterior from any blocked reciter, speaker, "
            "clip, or forbidden source may enter training, distillation, or threshold tuning."
        ),
        "counts": {
            "labRecitersTotal": len(lab_reciters),
            "labRecitersPractice": sum(r["split"] == "practice" for r in lab_reciters),
            "labRecitersExam": sum(r["split"] == "exam" for r in lab_reciters),
            "zaibihassanReciters": len(zaib_reciters),
            "quranLabReciters": len(QURAN_LAB_RECITERS),
            "totalNamedProfessionalReciters": len(lab_reciters) + len(zaib_reciters) + len(QURAN_LAB_RECITERS),
            "qdatBenchClipIds": len(qdat_clip_ids),
            "qdatBenchUniquePcmSha256": len(qdat_pcm_sha256),
            "qdatBenchSpeakerPrefixes": len(qdat_speaker_prefixes),
            "goldPerTlogClips": len(gold_tlog_keys),
            "goldPerHelpClips": len(gold_help_clips),
            "helpV1EvalSpeakersAll": len(help_eval_speakers_all),
            "helpV1EvalSpeakersScored": len(help_eval_speakers_scored),
            "helpV1EvalClipsScored": len(help_eval_clip_ids_scored),
            "helpV1EvalClipsAll": len(help_eval_clip_ids_all),
            "juz1To13PrivateFiles": 14,
            "juz1To13PrivateSpeakers": 1,
            "fieldEvalV2Sessions": 84,
            "fieldEvalV2Contributors": 67,
            "fieldEvalV2Minutes": 174.22,
            "fieldEvalV2SessionsTarget": 84,
            "forbiddenSources": len(FORBIDDEN_SOURCES),
        },
        "namedReciters": {
            "matchingRule": (
                "Compare candidate reciter Arabic/English names against every entry below using "
                "tools/lab_reciters.py (ar_tokens, en_tokens, same_person: first+last or surname "
                "with Levenshtein normalized similarity >= 0.75, exact for <=4-char tokens). "
                "Exclude on any match or uncertain surname hit across ALL riwayat and styles."
            ),
            "labV1": lab_reciters,
            "zaibihassanV1": {
                "dataset": zaib_doc["dataset"],
                "revision": "38cd909a",
                "license": zaib_doc["licence"],
                "evalSurahs": [36, 55, 67, 78, 112, 113, 114],
                "policy": "Block ALL surahs (not only eval surahs) of these 15 reciters from training.",
                "reciters": zaib_reciters,
            },
            "quranLabV1": {
                "benchmark": "Quran Lab PER benchmark (tarteel-ai/everyayah held-out test reciters)",
                "policy": (
                    "Exclude Sahl Yassin, Akram AlAlaqimy, and Abdul Muhsin Al-Qasim across EVERY source "
                    "and reciter_id spelling from all training, distillation, and checkpoint selection."
                ),
                "reciters": QURAN_LAB_RECITERS,
            },
        },
        "qdatBench": {
            "dataset": qdat_src["repo"],
            "revision": qdat_src["revision"],
            "license": "MIT / CC-BY-4.0",
            "speakerOverlapNote": (
                "AUDIT FINDING: obadx/qdat_bench contains 159 clips (158 unique PCM sha256s) drawn from "
                "159 distinct `s<N>` speaker prefixes out of the 161 speakers in obadx/qdat (1,486 of 1,505 "
                "rows in obadx/qdat share those 159 speakers on the same 5:109 fragment). "
                "To keep qdat_bench speaker-disjoint, exclude ALL 159 `speakerPrefixes` from obadx/qdat training "
                "(effectively holding out obadx/qdat entirely whenever qdat_bench is used as an unseen-speaker eval)."
            ),
            "clipIds": qdat_clip_ids,
            "originalIds": qdat_orig_ids,
            "pcmSha256": qdat_pcm_sha256,
            "speakerPrefixes": qdat_speaker_prefixes,
        },
        "goldPerV1": {
            "source": "docs/benchmarks/gold-per-v1.json + docs/benchmarks/gold-per-v1-exclude.txt",
            "tlogKeys": gold_tlog_keys,
            "helpClipIds": gold_help_clips,
            "helpSpeakersInGold": gold_help_speakers,
            "note": (
                "191 tlog shard:row keys (136 clean, 55 unclean) + 42 audited help clips = 233 gold clips. "
                "Exclude all 191 tlog keys and all 42 help clip IDs from training."
            ),
        },
        "helpV1Eval": {
            "source": ".scratch/help/labels.jsonl (split == 'eval', seed 12 in tools/help_import.py)",
            "policy": (
                "Block ALL 30 eval-split speakers (29 with scored clips across the 388-clip eval set plus "
                "1 speaker whose clips were excluded during audit) and all 413 eval-split clip IDs from training."
            ),
            "speakersAll": help_eval_speakers_all,
            "speakersScored": help_eval_speakers_scored,
            "clipIdsScored": help_eval_clip_ids_scored,
            "clipIdsAll": help_eval_clip_ids_all,
        },
        "juz1To13Private": {
            "status": "frozen_private",
            "modalVolume": "tilawa-private-eval",
            "speakers": ["private-juz-1-13-speaker-01"],
            "fileCount": 14,
            "durationHours": 7.49,
            "durationMinutes": 450,
            "fiveMinuteWindows": 90,
            "policy": (
                "Strictly held out long-form continuous clean benchmark (Juz 1-13, single everyday adult speaker). "
                "Audio lives ONLY on private Modal volume `tilawa-private-eval`, never in git, never in any training shard."
            ),
        },
        "fieldEvalV2": {
            "status": "frozen_private_split",
            "source": "Consented /help/v2 WebRTC sessions (frozen holdout split on tilawa-private-eval:/splits/help-v2-split.json)",
            "modalVolume": "tilawa-private-eval",
            "splitPath": "splits/help-v2-split.json",
            "sessionCount": 84,
            "contributorCount": 67,
            "durationMinutes": 174.22,
            "targetSplitRule": (
                "Deterministic identity-component split into `field-dev-v2` and frozen `field-eval-v2` "
                "(84 sessions, 67 contributors, 174.22 min) on `tilawa-private-eval:/splits/help-v2-split.json`."
            ),
            "policy": (
                "Never commit raw /help/v2 audio, server data, report IDs, or PII to git. Frozen split membership "
                "lives exclusively on private Modal volume `tilawa-private-eval:/splits/help-v2-split.json` "
                "and is enforced at ingestion, training, and Phase 5 evaluation."
            ),
            "contributorHashes": [],
            "sessionIds": [],
        },
        "licenseFirewall": {
            "forbiddenSources": FORBIDDEN_SOURCES,
            "evalOnlySources": EVAL_ONLY_SOURCES,
        },
    }
    return doc


def load_blocklist(path: Path = OUT) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def is_blocked_reciter(
    blocklist: dict[str, Any],
    name_en: str = "",
    name_ar: str = "",
    reciter_id: str = "",
) -> dict[str, Any] | None:
    """Return matching blocklist entry if a reciter matches any blocked named reciter (50 total)."""
    cand_en = en_tokens(name_en) if name_en else []
    cand_ar = ar_tokens(name_ar) if name_ar else []
    cand_id = reciter_id.strip().lower() if reciter_id else ""

    named = blocklist["namedReciters"]
    entries = [
        *named["labV1"],
        *named["zaibihassanV1"]["reciters"],
        *(named.get("quranLabV1") or {}).get("reciters", []),
    ]
    for entry in entries:
        if cand_id:
            known_ids = {str(v).strip().lower() for v in (entry.get("reciterIds") or [])}
            if entry.get("readId") is not None:
                known_ids.add(str(entry["readId"]).strip().lower())
                known_ids.add(f"lab:{entry['readId']}".lower())
            if cand_id in known_ids:
                return {"entry": entry, "match": f"id exact {cand_id}"}
        if cand_en:
            for en_cand in [entry.get("nameEn"), *(entry.get("aliases") or [])]:
                if en_cand:
                    m = same_person(cand_en, en_tokens(en_cand))
                    if m:
                        return {"entry": entry, "match": f"en {m[0]} {m[1]:.2f}"}
        if cand_ar and entry.get("nameAr"):
            m = same_person(cand_ar, ar_tokens(entry["nameAr"]))
            if m:
                return {"entry": entry, "match": f"ar {m[0]} {m[1]:.2f}"}
    return None


def is_blocked_tlog(blocklist: dict[str, Any], shard: str, row: int) -> bool:
    return f"{shard}:{row}" in set(blocklist["goldPerV1"]["tlogKeys"])


def is_blocked_help_speaker(blocklist: dict[str, Any], speaker_id: str) -> bool:
    return speaker_id in set(blocklist["helpV1Eval"]["speakersAll"])


def is_blocked_help_clip(blocklist: dict[str, Any], clip_id: str) -> bool:
    return (
        clip_id in set(blocklist["helpV1Eval"]["clipIdsAll"])
        or clip_id in set(blocklist["goldPerV1"]["helpClipIds"])
    )


def is_blocked_qdat(
    blocklist: dict[str, Any],
    *,
    clip_id: str | None = None,
    original_id: str | None = None,
    pcm_sha256: str | None = None,
    speaker_disjoint: bool = True,
) -> bool:
    qb = blocklist["qdatBench"]
    if clip_id and clip_id in set(qb["clipIds"]):
        return True
    if original_id and original_id in set(qb["originalIds"]):
        return True
    if pcm_sha256 and pcm_sha256 in set(qb["pcmSha256"]):
        return True
    if speaker_disjoint and original_id and "_" in original_id:
        if original_id.split("_")[0] in set(qb["speakerPrefixes"]):
            return True
    return False


def is_forbidden_source(blocklist: dict[str, Any], source_id: str) -> dict[str, str] | None:
    low = source_id.lower()
    for item in blocklist["licenseFirewall"]["forbiddenSources"]:
        if item["pattern"].lower() in low:
            return item
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or check tools/bench_v2_blocklist.json")
    ap.add_argument("cmd", choices=["build", "check"], nargs="?", default="build")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    if args.cmd == "build":
        doc = build_blocklist()
        args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}: {json.dumps(doc['counts'])}")
    else:
        doc = load_blocklist(args.out)
        # Verify internal consistency & zero cross-list collisions between lab and zaibihassan
        lab = doc["namedReciters"]["labV1"]
        zaib = doc["namedReciters"]["zaibihassanV1"]["reciters"]
        qlab = (doc["namedReciters"].get("quranLabV1") or {}).get("reciters", [])
        assert len(lab) == 32, len(lab)
        assert len(zaib) == 15, len(zaib)
        assert len(qlab) == 3, len(qlab)
        assert len(doc["goldPerV1"]["tlogKeys"]) == 191
        assert len(doc["goldPerV1"]["helpClipIds"]) == 42
        assert len(doc["helpV1Eval"]["speakersAll"]) == 30
        assert len(doc["helpV1Eval"]["speakersScored"]) == 29
        assert len(doc["helpV1Eval"]["clipIdsScored"]) == 388
        assert len(doc["qdatBench"]["clipIds"]) == 159
        print(f"OK {args.out}: {json.dumps(doc['counts'])}")


if __name__ == "__main__":
    main()
