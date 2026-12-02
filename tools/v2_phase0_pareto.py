#!/usr/bin/env python3
"""Offline analysis and runner for the rc.1 baseline. Standard library only.

  python3 tools/v2_phase0_pareto.py dry-run
  python3 tools/v2_phase0_pareto.py run --models full,lite --execute
  python3 tools/v2_phase0_pareto.py download
  python3 tools/v2_phase0_pareto.py analyze .scratch/v2-phase0/baseline-rc1

`run` only prints its command unless --execute is given. No audio or reports are
uploaded from the Mac. Inputs and outputs stay on tilawa-private-eval. Findings
are provisional; ASR transcripts cannot establish fine pronunciation correctness.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
FROZEN = "6510c794add402585a169b284918e9ab0db6cfbc"
ENGINE = "8cb52cb4af3a6697d600a6f0292c86e17956a246"
SCHEMA = "tilawa.v2.eval-manifest/1"
# Juz is a fixed corpus; help-v2 grows with each server snapshot (108 at Phase 0.3
# design time, 168 at first replay), so it has a floor rather than an exact count.
EXPECTED = {"juz-1-13": ("recordings", 14, True), "help-v2": ("sessions", 108, False)}
CATEGORIES = ("waqf/stop", "boundary bleed", "istiadha/basmala", "noise/AGC/phone",
              "madd/shadda", "mutashabihat", "tracker drift", "unresolved")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def within(base: Path, name: str) -> Path:
    """Reject absolute paths, traversal and symlinks escaping the volume/suite."""
    if Path(name).is_absolute():
        raise ValueError(f"expected relative path: {name}")
    p = (base / name).resolve()
    if not p.is_relative_to(base.resolve()):
        raise ValueError(f"path escapes {base}: {name}")
    return p


def inventory(root: Path, require_complete: bool = True) -> list[dict]:
    root = root.resolve()
    jobs = []
    split_path = root / "splits/help-v2-split.json"
    splits = {}
    if split_path.exists():
        frozen = json.loads(split_path.read_text())
        splits = {i: name for name in ("field-dev-v2", "field-eval-v2") for i in frozen[name]}
    for suite, (field, count, exact) in EXPECTED.items():
        base = root / suite
        manifest = json.loads((base / "manifest.json").read_text())
        if manifest.get("schema") != SCHEMA or manifest.get("suite") != suite:
            raise ValueError(f"{suite}: invalid manifest schema/suite")
        entries = manifest[field]
        if require_complete and (len(entries) != count if exact else len(entries) < count):
            raise ValueError(f"{suite}: expected {'' if exact else '>= '}{count} entries, got {len(entries)}; ingestion incomplete")
        ids = set()
        for entry in entries:
            e = dict(entry)
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", e["id"]) or e["id"] in ids:
                raise ValueError(f"{suite}: unsafe/duplicate id {e['id']}")
            ids.add(e["id"])
            audio = within(base, e["audio"])
            if not audio.is_file():
                raise ValueError(f"missing audio: {audio}")
            with wave.open(str(audio), "rb") as w:
                if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
                    raise ValueError(f"{audio}: expected mono PCM16 16 kHz")
                seconds = w.getnframes() / 16000
            if seconds <= 0 or abs(seconds - e["durationS"]) > 0.1:
                raise ValueError(f"{audio}: duration differs from manifest")
            sha = digest(audio)
            if e.get("sha256") != sha:
                raise ValueError(f"{audio}: hash differs from manifest")
            report = None
            offset = 0
            if suite == "help-v2":
                raw = within(base, e["report"]).read_bytes()
                if e.get("jsonSha256") and hashlib.sha256(raw).hexdigest() != e["jsonSha256"]:
                    raise ValueError(f"{e['id']}: report hash differs from manifest")
                if splits and splits.get(e["id"]) != e.get("split"):
                    raise ValueError(f"{e['id']}: manifest split differs from frozen split")
                report = json.loads(raw)
                if report.get("schema") != "tilawa.report/1" or not report["consent"]["send"]:
                    raise ValueError(f"{e['id']}: invalid/unconsented report")
                if report["audio"]["sha256"] != sha:
                    raise ValueError(f"{e['id']}: report/audio hash mismatch")
                offset = report["audio"]["startMs"]
                for key in ("mode", "passage", "policy"):
                    if e.get(key) != report["session"].get(key):
                        raise ValueError(f"{e['id']}: manifest/report {key} mismatch")
            if e.get("mode", "free") not in ("free", "memorization"):
                raise ValueError("unknown session mode")
            if e.get("mode") == "memorization" and not e.get("passage"):
                raise ValueError("memorization requires passage")
            jobs.append(e | {"suite": suite, "audio": str(audio.relative_to(root)), "audioSha256": sha,
                             "durationS": seconds, "clockOffsetMs": offset, "originalReport": report,
                             "partialSession": bool(offset or (report and report["audio"].get("truncatedStart")))})
    return jobs


def pack_batches(items: list[dict], target_audio_s: float = 600.0, max_items: int = 6) -> list[list[dict]]:
    """Longest-first batch packing so long Juz recordings run standalone and short sessions group cleanly."""
    ordered = sorted(items, key=lambda x: (-float(x.get("durationS", 0)), x.get("tier", ""), x.get("suite", ""), x.get("id", "")))
    batches: list[list[dict]] = []
    cur: list[dict] = []
    cur_s = 0.0
    for item in ordered:
        dur = float(item.get("durationS", 0))
        if dur >= target_audio_s:
            batches.append([item])
            continue
        if cur and (cur_s + dur > target_audio_s or len(cur) >= max_items):
            batches.append(cur)
            cur, cur_s = [], 0.0
        cur.append(item)
        cur_s += dur
    if cur:
        batches.append(cur)
    return batches


def confirmed(events: list[dict]) -> list[dict]:
    """Count each emitted confirmed issue once, including subsequently resolved ones."""
    seen = set()
    out = []
    for row in events:
        e = row.get("event", row)
        if e.get("type") == "checker" and e["state"] == "confirmed" and e["id"] not in seen:
            seen.add(e["id"])
            out.append(e)
    return out


def match_denied(job: dict, warnings: list[dict], tolerance_ms: int = 3000) -> tuple[dict, list[dict]]:
    """Location + error class + session clock, never random event-id equality across replays.

    Keep every source incident and all matching replay ids. Temporal-only matching
    is explicitly ambiguous and must not silently join another word's warning.
    """
    report = job.get("originalReport") or {}
    original = {e.get("id"): e for e in report.get("observations", {}).get("events", []) if e.get("type") == "checker"}
    matched = defaultdict(list)
    records = []
    offset = job["clockOffsetMs"]
    for it in report.get("incidents", []):
        if not (it["kind"] == "false_warning" or (it["kind"] == "warning" and it.get("claim", {}).get("answer") == "no")):
            continue
        source = [original[i] for i in it.get("eventIds", []) if i in original]
        candidates = [w for w in warnings if it["startMs"] - tolerance_ms <= w["timeMs"] + offset <= it["endMs"] + tolerance_ms]
        exact = [w for w in candidates if any(w["location"] == o["location"] and w["errorClass"] == o["errorClass"] for o in source)]
        status = "surviving" if exact else "ambiguous" if candidates or not source else "not-reproduced"
        for w in exact:
            matched[w["id"]].append(it)
        records.append({"incident": it, "status": status, "replayWarningIds": [w["id"] for w in exact],
                        "temporalCandidateIds": [w["id"] for w in candidates]})
    return dict(matched), records


def context_for(warning: dict, positions: list[dict], reference: dict, start_ms: float, end_ms: float) -> dict:
    """Expected text comes from the replay track, after label-blind transcription.

    Track drift makes this hypothesis unreliable; keep the positions and never
    call this an independent ground-truth transcript.
    """
    words = []
    indices = {}
    for ayah in reference["ayahs"]:
        for n, text in enumerate(ayah["w"], 1):
            key = (ayah["s"], ayah["a"], n)
            indices[key] = len(words)
            words.append(text)
    def index(w):
        return indices.get((w["surah"], w["ayah"], w["word"]))
    wi = index(warning["location"])
    nearby = [p for p in positions if start_ms <= p["timeMs"] <= end_ms]
    ix = [index(p["observed"][0]["word"]) for p in nearby if p.get("observed")]
    ix = [i for i in ix if i is not None]
    anchors = ix + ([wi] if wi is not None else [])
    reliable = len(ix) >= 2 and wi is not None and max(anchors) - min(anchors) <= 60 and all(b >= a - 1 for a, b in zip(ix, ix[1:]))
    lo, hi = (max(0, min(anchors) - 1), min(len(words), max(anchors) + 2)) if anchors else (0, 0)
    return {"expectedText": " ".join(words[lo:hi]) if reliable else "", "reliable": reliable,
            "locationWord": words[wi] if wi is not None else "", "positions": nearby,
            "warningWordIndex": wi, "reason": "replay tracker hypothesis, not truth"}


def category_hypothesis(item: dict) -> tuple[str, list[str]]:
    """Trace-backed hypotheses only. Do not invent a phonetic cause from ASR text."""
    w, ctx = item["warning"], item["context"]
    positions = ctx["positions"]
    if any(p["state"] in ("lost", "ambiguous", "acquiring") or p.get("relocated") for p in positions):
        return "tracker drift", ["unsettled/relocated tracker near warning"]
    if w["errorClass"] in ("missing_shadda", "madd_natural"):
        return "madd/shadda", ["pronunciation error class; requires audio judgment"]
    if w["errorClass"] == "skipped_passage":
        return "mutashabihat", ["skip warning; verify parallel passage from audio"]
    # A legal stop hypothesis needs an actual pause, not merely an ayah ending.
    if item.get("audioFeatures", {}).get("trailingSilenceS", 0) >= 0.5:
        return "waqf/stop", ["at least 0.5s trailing low-energy audio in review window"]
    if item.get("audioFeatures", {}).get("clippedFraction", 0) >= 0.01:
        return "noise/AGC/phone", ["at least 1% samples clipped; AGC/noise still unproven"]
    if item.get("clipStartMs", 0) == 0 or item.get("atAudioEnd"):
        return "boundary bleed", ["review window touches recording edge"]
    return "unresolved", ["no diagnostic evidence for a specific acoustic root cause"]


def calibrate(items: list[dict], results: dict[str, dict]) -> dict:
    """Same comparison rule used for triage; assess clean, omission, substitution.

    At least five human-reviewed examples of each kind, >=95% agreement and >=90%
    sensitivity to omissions/substitutions. A missing/failed calibration leaves
    every case in the human queue. Saved raw outputs remain available regardless.
    """
    from review_asr_core import compare
    by = Counter()
    correct = Counter()
    decisions = []
    for it in items:
        kind = it["kind"]
        expected = it["verdict"]
        r = results.get(it["id"], {})
        decision = compare(it["text"], r.get("transcript", ""))["decision"]
        by[kind] += 1
        correct[kind] += decision == expected
        decisions.append({"id": it["id"], "kind": kind, "humanVerdict": expected, "decision": decision,
                          "audioSha256": r.get("audioSha256"), "humanReview": it.get("humanReview")})
    kinds = ("clean", "omission", "substitution")
    passed = all(by[k] >= 5 for k in kinds) and sum(correct.values()) / max(1, sum(by.values())) >= 0.95 and all(correct[k] / max(1, by[k]) >= 0.9 for k in kinds[1:])
    return {"passed": passed, "counts": dict(by), "correct": dict(correct), "decisions": decisions,
            "rule": "compare (review_asr_core), min 5/kind; agreement >=.95; omission/substitution recall >=.90"}


def analyze_item(item: dict, asr: dict, calibration: dict, reviews: dict) -> dict:
    from review_asr_core import compare
    out = dict(item)
    opinions = {}
    for name, data in asr.items():
        r = data.get("results", {}).get(item["id"])
        if r and r.get("audioSha256") != item["audioSha256"]:
            raise ValueError(f"stale ASR audio hash: {item['id']}")
        opinions[name] = {"transcript": (r or {}).get("transcript", ""),
                          "comparison": compare(item["context"]["expectedText"], (r or {}).get("transcript", "")),
                          "calibrated": calibration.get(name, {}).get("passed", False) and calibration[name].get("model") == data.get("model")}
    usable = len(opinions) >= 2 and all(o["calibrated"] for o in opinions.values()) and item["context"]["reliable"]
    decisions = [o["comparison"]["decision"] for o in opinions.values()]
    status = "suspected-false-warning" if usable and all(d == "match" for d in decisions) else "suspected-real-slip" if usable and all(d == "mismatch" for d in decisions) else "unresolved"
    # Same rule without the calibration gate: reported, never used to drop a clip.
    raw_ok = len(opinions) >= 2 and item["context"]["reliable"]
    uncalibrated = "suspected-false-warning" if raw_ok and all(d == "match" for d in decisions) else "suspected-real-slip" if raw_ok and all(d == "mismatch" for d in decisions) else "unresolved"
    category, reasons = category_hypothesis(item)
    # Label-blind independent transcripts may identify introductory phrases;
    # this still identifies a hypothesis, never phonetic correctness.
    from review_asr_core import norm_words
    texts = [" ".join(norm_words(o["transcript"])) for o in opinions.values()]
    if len(texts) >= 2 and all("اعوذ بالله" in t or "بسم الله الرحمن الرحيم" in t for t in texts):
        category, reasons = "istiadha/basmala", ["both independent transcripts contain an introductory phrase"]
    review = reviews.get(item["id"])
    truth = None
    if review:
        if review.get("audioSha256") != item["audioSha256"] or not review.get("verbatim") or review.get("verdict") not in ("false-warning", "real-slip", "unresolved"):
            raise ValueError(f"invalid/stale human review: {item['id']}")
        truth = review["verdict"]
        if review.get("category") in CATEGORIES:
            category = review["category"]
    # Every suspected slip/disagreement and deterministic 10% of provisional
    # agreements goes to spot-listening. Fine pronunciation always stays queued.
    spot = int(hashlib.sha256(item["id"].encode()).hexdigest()[:8], 16) % 10 == 0
    human_queue = truth == "unresolved" or (truth is None and (status != "suspected-false-warning" or spot or category == "madd/shadda" or item.get("partialSession", False)))
    return out | {"opinions": opinions, "automatedStatus": status, "uncalibratedStatus": uncalibrated, "truth": truth, "humanReview": review,
                  "category": category, "categoryEvidence": reasons, "categoryStatus": "human-reviewed" if review else "hypothesis",
                  "humanQueue": human_queue, "listeningQuestion": "Read the clip verbatim, then assess the warned word/slip. Is it valid waqf, a real lexical slip, or a tracking/acoustic error?"}


def groups(rows: list[dict]) -> list[tuple]:
    """(suite, split, tier): whole suite (split None) plus each frozen help split."""
    keys = {(r["suite"], None, r["tier"]) for r in rows} | {(r["suite"], r["split"], r["tier"]) for r in rows if r.get("split")}
    return sorted(keys, key=lambda k: (k[0], k[1] or "", k[2]))


def member(row: dict, key: tuple) -> bool:
    suite, split, tier = key
    return row["suite"] == suite and row["tier"] == tier and (split is None or row.get("split") == split)


def summarize(replays: list[dict], items: list[dict], denied: list[dict]) -> dict:
    metrics, pareto, top = [], [], {}
    for key in groups(replays):
        suite, split, tier = key
        runs = [r for r in replays if member(r, key)]
        seconds = sum(r["durationS"] for r in runs)
        warns = sum(len(r["warnings"]) for r in runs)
        final_mistakes = sum(len(r.get("finalMistakes", [])) for r in runs)
        reviewed = [i for i in items if member(i, key)]
        incidents = [d for d in denied if member(d, key)]
        false = sum(i["truth"] == "false-warning" for i in reviewed)
        unresolved = sum(i["truth"] is None or i["truth"] == "unresolved" for i in reviewed)
        metrics.append({"suite": suite, "split": split, "tier": tier, "recordings": len(runs), "audioS": seconds, "warnings": warns,
                        "warningsPer5min": warns * 300 / seconds if seconds else None,
                        "finalMistakes": final_mistakes, "finalMistakesPer5min": final_mistakes * 300 / seconds if seconds else None,
                        "triageClips": len(reviewed), "reviewedFalseWarnings": false, "unresolvedTriage": unresolved,
                        "reviewedFalseWarningsPer5min": false * 300 / seconds if seconds else None,
                        "fwComplete": suite == "juz-1-13" and len(reviewed) == warns and not unresolved,
                        "automated": dict(Counter(i["automatedStatus"] for i in reviewed)),
                        "uncalibratedAsr": dict(Counter(i.get("uncalibratedStatus", "unresolved") for i in reviewed)),
                        "deniedIncidents": len(incidents), "deniedMatching": dict(Counter(d["status"] for d in incidents)),
                        "survivingDeniedWarnings": len({w for d in incidents for w in d["replayWarningIds"]})})
        if suite == "juz-1-13" and split is None:
            top[tier] = sorted(({"id": r["id"], "warnings": len(r["warnings"]), "minutes": r["durationS"] / 60} for r in runs),
                               key=lambda r: (-r["warnings"], r["id"]))
        for category in CATEGORIES:
            group = [i for i in reviewed if i["category"] == category]
            if group:
                pareto.append({"suite": suite, "split": split, "tier": tier, "category": category, "count": len(group),
                               "humanConfirmedFalse": sum(i["truth"] == "false-warning" for i in group),
                               "hypotheses": sum(i["categoryStatus"] == "hypothesis" for i in group)})
    pareto.sort(key=lambda r: (r["suite"], r["split"] or "", r["tier"], -r["count"]))
    return {"metrics": metrics, "pareto": pareto, "juzFiles": top, "deniedMatching": dict(Counter(r["status"] for r in denied)),
            "automated": dict(Counter(i["automatedStatus"] for i in items)),
            "humanQueue": [i["id"] for i in items if i["humanQueue"]],
            "notice": "ASR opinions and category hypotheses are not benchmark truth. FW rates are incomplete until human review. "
                      "uncalibratedAsr applies the triage rule without the calibration gate; it never removes a clip from the queue. "
                      "Help replay may start after the original session; no prehistory is fabricated."}


def juz_listening_queue(items: list[dict]) -> dict:
    """Prioritized Juz 1-13 human spot-listening queue: suspected real slips first, then unresolved, then spot checks."""
    rank = {"suspected-real-slip": 0, "unresolved": 1, "suspected-false-warning": 2}
    juz_items = [i for i in items if i["suite"] == "juz-1-13" and i["humanQueue"]]
    juz_items.sort(key=lambda i: (
        rank.get(i.get("uncalibratedStatus", "unresolved"), 1),
        i["tier"], i.get("session", ""), i["warning"]["timeMs"], i["id"],
    ))
    entries = []
    for i in juz_items:
        entries.append({
            "id": i["id"],
            "tier": i["tier"],
            "session": i.get("session"),
            "clip": i.get("clip"),
            "audioSha256": i["audioSha256"],
            "clipStartMs": i.get("clipStartMs"),
            "clipEndMs": i.get("clipEndMs"),
            "warning": i["warning"],
            "expectedText": i["context"].get("expectedText", ""),
            "locationWord": i["context"].get("locationWord", ""),
            "contextReliable": i["context"].get("reliable", False),
            "automatedStatus": i["automatedStatus"],
            "uncalibratedStatus": i.get("uncalibratedStatus", "unresolved"),
            "category": i["category"],
            "categoryEvidence": i["categoryEvidence"],
            "opinions": {k: {"transcript": v.get("transcript", ""), "decision": v.get("comparison", {}).get("decision")}
                         for k, v in i.get("opinions", {}).items()},
            "listeningQuestion": i["listeningQuestion"],
        })
    return {
        "suite": "juz-1-13",
        "totalQueued": len(entries),
        "byTier": dict(Counter(e["tier"] for e in entries)),
        "byUncalibratedStatus": dict(Counter(e["uncalibratedStatus"] for e in entries)),
        "items": entries,
    }


def markdown(summary: dict) -> str:
    def name(r):
        return r["suite"] + (f" / {r['split']}" if r.get("split") else "")
    lines = ["# rc.1 baseline replay", "", summary["notice"], "",
             "| Suite | Tier | Files | Minutes | Warnings | Warnings/5min | Reviewed FW/5min | FW complete | Denied incidents | Surviving denied warnings | Uncalibrated ASR (match/mismatch/unresolved) |",
             "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for r in summary["metrics"]:
        u = r["uncalibratedAsr"]
        asr = f"{u.get('suspected-false-warning', 0)}/{u.get('suspected-real-slip', 0)}/{u.get('unresolved', 0)}"
        lines.append(f"| {name(r)} | {r['tier']} | {r['recordings']} | {r['audioS']/60:.2f} | {r['warnings']} | {r['warningsPer5min']:.3f} | "
                     f"{r['reviewedFalseWarningsPer5min']:.3f} | {r['fwComplete']} | {r['deniedIncidents']} | {r['survivingDeniedWarnings']} | {asr} |")
    lines += ["", "## Juz files by warning count", "", "| Tier | File | Warnings | Minutes |", "|---|---|---:|---:|"]
    for tier, rows in summary["juzFiles"].items():
        lines += [f"| {tier} | {r['id']} | {r['warnings']} | {r['minutes']:.1f} |" for r in rows]
    lines += ["", "## Warning Pareto (root-cause hypotheses; counts are exact)", "", "| Suite | Tier | Category | Count | Human-confirmed FW | Hypotheses |", "|---|---|---|---:|---:|---:|"]
    for r in summary["pareto"]:
        lines.append(f"| {name(r)} | {r['tier']} | {r['category']} | {r['count']} | {r['humanConfirmedFalse']} | {r['hypotheses']} |")
    lines += ["", f"Human listening queue: {len(summary['humanQueue'])} clips. All suspected real slips and residual disagreements are included.", "", "Denied incident matching: `" + json.dumps(summary["deniedMatching"]) + "`", ""]
    return "\n".join(lines)


def pareto_svg(rows: list[dict]) -> str:
    """Standalone chart, no browser or local server required."""
    import html
    width, row_h = 920, 30
    high = max((r["count"] for r in rows), default=1)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{80+len(rows)*row_h}" role="img" aria-label="Warning root-cause hypotheses">', '<rect width="100%" height="100%" fill="white"/>', '<text x="16" y="28" font-family="sans-serif" font-size="17">Warning Pareto — provisional root-cause categories</text>']
    for n, r in enumerate(rows):
        y = 60 + n * row_h
        label = html.escape(" / ".join(x for x in (r["suite"], r.get("split"), r["tier"], r["category"]) if x))
        out += [f'<text x="16" y="{y+16}" font-family="sans-serif" font-size="12">{label}</text>', f'<rect x="380" y="{y}" width="{max(1,r["count"]/high*450):.1f}" height="22" fill="#315ca8"/>', f'<text x="850" y="{y+16}" font-family="sans-serif" font-size="12">{r["count"]}</text>']
    return "\n".join(out + ["</svg>"])


def analyze_directory(path: Path) -> dict:
    replays = []
    for replay_path in sorted((path / "replays").glob("*/*.json")):
        replay = json.loads(replay_path.read_text())
        replay.pop("evidence", None)
        replays.append(replay)
    queue = json.loads((path / "queue.json").read_text())
    keys = {tuple(k) for k in queue.get("replayKeys", [])}
    if keys:
        replays = [r for r in replays if (r["suite"], r["id"], r["tier"]) in keys]
        if len(replays) != len(keys):
            raise ValueError("queue references missing replay files")
    asr = {p.stem: json.loads(p.read_text()) for p in (path / "asr").glob("*.json")} if (path / "asr").exists() else {}
    calibration = json.loads((path / "calibration.json").read_text()) if (path / "calibration.json").exists() else {}
    reviews = json.loads((path / "human-reviews.json").read_text()) if (path / "human-reviews.json").exists() else {}
    items = [analyze_item(i, asr, calibration, reviews) for i in queue["items"]]
    summary = summarize(replays, items, queue["denied"])
    write_json(path / "triage.json", {"items": items, "calibration": calibration, "summary": summary})
    write_json(path / "juz-spot-listening-queue.json", juz_listening_queue(items))
    (path / "summary.md").write_text(markdown(summary))
    (path / "pareto.svg").write_text(pareto_svg(sorted((r for r in summary["pareto"] if not r["split"]), key=lambda r: -r["count"])))
    return summary


def clip_audio(src: Path, dst: Path, start_s: float, end_s: float) -> dict:
    """Exact sample cuts, no ffmpeg seeking offsets or uploaded audio bytes."""
    import array
    import math
    with wave.open(str(src), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError("clip input must be mono PCM16 16 kHz")
        a, b = max(0, int(start_s * 16000)), min(w.getnframes(), int(end_s * 16000))
        if b <= a:
            raise ValueError("empty review clip")
        w.setpos(a)
        pcm = w.readframes(b - a)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(pcm)
    x = array.array("h", pcm)
    if sys.byteorder != "little":
        x.byteswap()
    trailing = 0
    for i in range(len(x), 0, -320):
        chunk = x[max(0, i - 320):i]
        rms = math.sqrt(sum(v * v for v in chunk) / len(chunk)) / 32768
        if rms >= 0.005:
            break
        trailing += len(chunk)
    return {"trailingSilenceS": trailing / 16000, "clippedFraction": sum(abs(v) >= 32700 for v in x) / len(x)}


def prepare_queue(jobs: list[dict], replays: list[dict], reference: dict, data: Path, output: Path) -> dict:
    items, denied = [], []
    by = {(j["suite"], j["id"]): j for j in jobs}
    for replay in replays:
        job = by[(replay["suite"], replay["id"])]
        matched, incidents = match_denied(job, replay["warnings"])
        denied += [r | {"session": job["id"], "suite": job["suite"], "split": job.get("split"), "tier": replay["tier"]} for r in incidents]
        positions = [r["event"] for r in replay["events"] if r["event"]["type"] == "position"]
        for n, warning in enumerate(replay["warnings"]):
            if job["suite"] == "help-v2" and warning["id"] not in matched:
                continue
            # timeMs is confirmation time; first suspicion is closer to the word.
            trail = [r["event"] for r in replay["events"] if r["event"].get("id") == warning["id"]]
            anchor = min(e["timeMs"] for e in trail)
            start = max(0, anchor - 5000)
            end = min(job["durationS"] * 1000, anchor + 10000)
            ident = f"{job['suite']}.{job['id']}.{replay['tier']}.{n:04d}"
            dst = output / "clips" / f"{ident}.wav"
            features = clip_audio(data / job["audio"], dst, start / 1000, end / 1000)
            items.append({"id": ident, "suite": job["suite"], "session": job["id"], "tier": replay["tier"],
                          "split": job.get("split"), "warning": warning, "warningTrail": trail,
                          "sourceIncidents": matched.get(warning["id"], []), "audioSha256": digest(dst),
                          "clip": str(dst.relative_to(output)), "clipStartMs": start, "clipEndMs": end,
                          "atAudioEnd": end == job["durationS"] * 1000, "audioFeatures": features,
                          "confirmationOutsideClip": warning["timeMs"] > end,
                          "partialSession": job["partialSession"],
                          "context": context_for(warning, positions, reference, start, end)})
    return {"items": items, "denied": denied, "replayKeys": [[r["suite"], r["id"], r["tier"]] for r in replays]}


def frozen_archive(root: Path = ROOT) -> bytes:
    return subprocess.run(["git", "archive", "--format=tar.gz", FROZEN, "packages/tilawa-core"], cwd=root, capture_output=True, check=True).stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("dry-run")
    d.add_argument("--input-root", type=Path)
    r = sub.add_parser("run")
    r.add_argument("--models", default="full,lite", choices=("full", "lite", "full,lite"))
    r.add_argument("--execute", action="store_true")
    r.add_argument("--asr", action="store_true", help="run calibrated independent ASR after replay")
    sub.add_parser("download")
    a = sub.add_parser("analyze")
    a.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "dry-run":
        arc = frozen_archive()
        print(json.dumps({"sdkCommit": FROZEN, "engineCommit": ENGINE, "archiveBytes": len(arc),
                          "models": ["full", "lite"], "expectedInputs": {"juz-1-13": 14, "help-v2": ">=108"},
                          "volume": "tilawa-private-eval", "output": "/baseline-rc1/", "gpuStarted": False}, indent=2))
        if args.input_root:
            print(f"Validated {len(inventory(args.input_root))} recordings/sessions")
    elif args.command == "run":
        cmd = ["modal", "run", "modal/v2_phase0_baseline.py", "--models", args.models, "--execute"]
        if args.asr:
            cmd.append("--asr")
        print(" ".join(cmd), flush=True)
        if args.execute:
            subprocess.run(cmd, cwd=ROOT, check=True)
    elif args.command == "download":
        dest = ROOT / ".scratch/v2-phase0"
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["modal", "volume", "get", "tilawa-private-eval", "/baseline-rc1", str(dest), "--force"], check=True)
    else:
        print(json.dumps(analyze_directory(args.path), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
