"""Phase 5: the ONE frozen pass of Tilawa-v2 full/lite int8 + the frozen engine over every holdout (PLAN-v2 §4-5).

Dry run is the default. It registers zero Modal workers and reads no volume: it validates the frozen engine commit,
hashes the engine archive and ref-v3, validates any model dir that exists locally and lists every suite input:

    python3 modal/v2_phase5_eval.py dry-run --frozen-sha <40-hex main SHA> \\
        --models full-c16=/v2-runs/full/onnx-c16-int8,lite-c16=/v2-runs/lite/onnx-c16-int8
    modal run modal/v2_phase5_eval.py --frozen-sha <sha> --models <same>          # same plan, still no workers

The single frozen pass, only after Phase 3 models and Phase 4 engine tuning are frozen (both flags, else no workers
are even registered). Run it with the shell tool's own background mode, never `nohup ... &` (AGENTS.md):

    modal run modal/v2_phase5_eval.py --frozen-sha <sha> --models <same> --execute --confirm-frozen-pass

Model paths are directories on the `tilawa-student` volume (export manifest + ONNX, `modal/v2_student_export.py`),
keyed `<tier>-<variant>` with tier full|lite and variant c16|c24. Every model must be int8.

Tamper evidence: before any model runs, `/phase5-frozen/<run_id>/frozen.json` records the frozen commit and tree,
SHA-256 of the engine archive, ref-v3, this harness, every model ONNX + manifest and every suite manifest, and
`/phase5-frozen/ledger.jsonl` records the attempt. A second pass is refused unless `--allow-second-pass '<reason>'`,
which is recorded in the ledger and the results. Outputs: tilawa-private-eval:/phase5-frozen/<run_id>/
{frozen.json, replays/<model>/<suite>/<id>.json, queue.json, clips/, bench/<model>/<suite>/, results.json}.
Render the scorecard with `tools/v2_phase5_scorecard.py`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
from uuid import uuid4

try:
    import modal
    if not hasattr(modal, "App"):  # the repo's own modal/ dir shadows the SDK when run from the root
        modal = None
except ImportError:
    modal = None

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), "/harness"]
import v2_phase0_pareto as p0  # noqa: E402  (inventory, match_denied, prepare_queue, digest, write_json, within)

RESULTS_SCHEMA = "tilawa.v2.phase5-results/1"
RUN_ROOT = "phase5-frozen"
MODEL_KEY = re.compile(r"^(full|lite)-(c16|c24)$")
CHUNK = {"c16": 16, "c24": 24}
SHA = re.compile(r"^[0-9a-f]{40}$")
RUN_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
REPLAY = "tools/v2_phase5_replay.mjs"
INPUTS = "phase5-inputs"  # normalized eval-manifest/1 inputs on tilawa-private-eval, built before the freeze
TOLERANCE_MS = 3000

# Every holdout. `replay` suites stream eval-manifest/1 items through tools/v2_phase5_replay.mjs (ref-v3).
# `bench` suites run the research bench CLIs on their own manifests (auto-selecting ref-v3.json for tilawa-atomic-v3).
SUITES: dict[str, dict] = {
    "juz-1-13": {"kind": "replay", "group": "Juz 1-13 continuous clean", "manifest": "juz-1-13/manifest.json",
                 "items": "recordings", "count": 14, "minutes": 449.4, "clean": True},
    "field-eval-v2": {"kind": "replay", "group": "field-eval-v2", "manifest": "help-v2/manifest.json",
                      "items": "sessions", "split": "field-eval-v2", "splitFile": "splits/help-v2-split.json",
                      "count": 84, "minutes": 174.22, "clean": False},
    "scoreboard": {"kind": "bench", "group": "Scoreboard release gates",
                   "inputs": ["/help", f"/private/{INPUTS}/leadin-audio"],
                   "commands": [
                       "cp docs/benchmarks/*.json $OUT/",
                       "HELP_DIR=/help pnpm --filter @tilawa/sdk bench:help --model $MODEL --out $OUT/help --report $OUT/latency.json",
                       f"pnpm --filter @tilawa/sdk decode --model $MODEL --wavs /private/{INPUTS}/leadin-audio/audio --out $OUT/leadin",
                       "HELP_DIR=/help pnpm --filter @tilawa/core scoreboard --model $MODEL --listener $LISTENER --evidence $OUT/help "
                       "--leadin-evidence $OUT/leadin --latency $OUT/latency.json --out $OUT/scoreboard --sha $FROZEN --clip-dump $OUT/clips"],
                   "clis": ["packages/sdk/src/bench/help-cli.ts", "packages/sdk/src/bench/decode-cli.ts",
                            "packages/core/src/bench/scoreboard-cli.ts"]},
    "gold-per-v1": {"kind": "replay", "group": "Scoreboard release gates", "manifest": f"{INPUTS}/gold-per-v1/manifest.json",
                    "items": "items", "count": 233, "clean": True},
    "lab-exam": {"kind": "bench", "group": "Lab exam", "inputs": ["/lab/data/lab-v1.4/manifest-v1.json"],
                 "commands": [
                     "node tools/v2_phase5_lab.mjs /lab/data/lab-v1.4/manifest-v1.json $MODEL $LISTENER $OUT",
                     "LAB_DATA=/lab/data LAB_OUT=$OUT pnpm --filter @tilawa/core lab --manifest $OUT/manifest.json --split exam --teacher none --model $MODEL --listener $LISTENER"],
                 "clis": ["packages/sdk/src/bench/decode-cli.ts", "packages/core/src/bench/lab-cli.ts"]},
    "zaibihassan": {"kind": "replay", "group": "External holdouts", "manifest": f"{INPUTS}/zaibihassan/manifest.json",
                    "items": "items", "count": 99, "minutes": 336.9, "clean": True},
    "qdat-bench": {"kind": "replay", "group": "External holdouts", "manifest": f"{INPUTS}/qdat-bench/manifest.json",
                   "items": "items", "count": 159, "clean": False},
    "qud-alignment": {"kind": "replay", "group": "External holdouts", "manifest": f"{INPUTS}/qud-alignment/manifest.json",
                      "items": "items", "count": 11, "minutes": 197.5, "clean": True},
}
# Scoreboard row metric ids (packages/core/src/bench/scoreboard-cli.ts) -> canonical scorecard ids.
SCOREBOARD_MAP = {"e2e.leadin.precision": "mem.precision", "e2e.leadin.recall": "mem.recall",
                  "checker.leadin.precision": "mem.declaredPrecision", "checker.leadin.recall": "mem.declaredRecall",
                  "e2e.stitched.falseWords": "fw5.stitched", "e2e.leadin.followWarnings": "fw5.leadout",
                  "e2e.leadin.leadWarnings": "fw5.leadin", "listener.e1b.canon": "e1b.canonRate",
                  "tracker.clean.within5s": "tracker.within5s", "tracker.clean.falseJumps": "tracker.falseJumps",
                  "e2e.leadin.wrong_word.falseReds": "subs.falseReds", "subs.falseReds": "subs.falseReds"}


# ---------------------------------------------------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------------------------------------------------

def workers_enabled(argv: list[str], local: bool) -> bool:
    """Workers exist only inside a container or for an explicitly confirmed frozen pass."""
    return not local or {"--execute", "--confirm-frozen-pass"} <= set(argv)


def guard(execute: bool, confirm: bool) -> bool:
    """Fail closed: a half-confirmed request is an error, never a silent dry run or a silent pass."""
    if execute != confirm:
        raise SystemExit("refusing: the frozen pass needs BOTH --execute and --confirm-frozen-pass "
                         "(Phase 5 is one-shot; see PLAN-v2.md Phase 5). Omit both for a dry run.")
    return execute


def check_ledger(entries: list[dict], allow_second_pass: str = "") -> None:
    if entries and not allow_second_pass.strip():
        prior = ", ".join(f"{e['runId']} ({e['status']})" for e in entries)
        raise SystemExit(f"refusing: a frozen pass was already attempted: {prior}. Holdouts are one-shot; "
                         "pass --allow-second-pass '<reason>' only with the user's approval (it is recorded).")


def parse_models(spec: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in filter(None, (s.strip() for s in spec.split(","))):
        key, _, path = part.partition("=")
        if not MODEL_KEY.match(key) or not path or key in out:
            raise ValueError(f"--models expects <full|lite>-<c16|c24>=<dir>[,...]; bad or duplicate entry {part!r}")
        out[key] = path
    if not out:
        raise ValueError("--models is required")
    return out


def validate_model(model_dir: Path, key: str, require_int8: bool = True) -> dict:
    tier, variant = MODEL_KEY.match(key).groups()
    raw = (model_dir / "manifest.json").read_bytes()
    m = json.loads(raw)
    problems = []
    if m.get("schema") != 2 or m.get("arch") != "zipformer2-streaming-v2-multihead":
        problems.append("not a schema-2 zipformer2-streaming-v2-multihead export")
    if m.get("inventory") != "tilawa-atomic-v3":
        problems.append("inventory is not tilawa-atomic-v3")
    if m.get("chunk") != CHUNK[variant]:
        problems.append(f"chunk {m.get('chunk')} != {CHUNK[variant]} for {variant}")
    if require_int8 and not str(m.get("format", "")).startswith("onnx-int8"):
        problems.append(f"format {m.get('format')!r} is not int8")
    required = {"log_probs": [1, CHUNK[variant] // 2, 38], "inter1_log_probs": [1, CHUNK[variant] // 2, 38],
                "timing_log_probs": [1, CHUNK[variant], 38], "gem": [1, CHUNK[variant], 2],
                "boundary": [1, CHUNK[variant]], "conf": [1, CHUNK[variant]]}
    for name, shape in required.items():
        h = m.get("heads", {}).get(name, {})
        kind = "log_probs" if name.endswith("log_probs") else "logits" if name == "gem" else "logit"
        if (h.get("name"), h.get("shape"), h.get("frameMs"), h.get("dtype"), h.get("kind")) != (
                name, shape, 40 if name in ("log_probs", "inter1_log_probs") else 20, "float32", kind):
            problems.append(f"invalid or missing {name} head")
    if (m.get("frameMs"), m.get("auxFrameMs"), m.get("sampleRate"), m.get("blank"), m.get("wordBoundary"),
        m.get("window"), m.get("shift"), m.get("fbank", {}).get("mels")) != (
            40, 20, 16000, 0, 1, CHUNK[variant] * 2 + 13, CHUNK[variant] * 2, 80):
        problems.append("invalid streaming frame/sample/cache window contract")
    for field, value in {"frameShiftMs": 10, "frameLengthMs": 25, "highFreq": -400,
                         "snipEdges": True, "padValue": -23.0259}.items():
        if m.get("fbank", {}).get(field) != value:
            problems.append(f"invalid fbank {field}")
    if m.get("tokens") != "|ءبتثجحخدذرزسشصضطظعغفقكلمنهويںaiuAIU~":
        problems.append("tokens differ from tilawa-atomic-v3")
    onnx = p0.within(model_dir, m.get("file", ""))
    sha = p0.digest(onnx)
    if sha != m.get("sha256") or onnx.stat().st_size != m.get("bytes"):
        problems.append("ONNX bytes differ from the manifest sha256/bytes")
    if problems:
        raise ValueError(f"{key} ({model_dir}): " + "; ".join(problems))
    validate_onnx_contract(onnx, m)
    return {"key": key, "tier": tier, "variant": variant, "id": m["id"], "format": m["format"],
            "onnxSha256": sha, "manifestSha256": hashlib.sha256(raw).hexdigest(), "bytes": m["bytes"],
            "mb": m["bytes"] / 1e6, "hopMs": m["shift"] * 10, "lookaheadMs": (m["window"] - m["shift"]) * 10,
            "tokens": m["tokens"], "trainingSources": m.get("trainingSources")}


def validate_onnx_contract(path: Path, manifest: dict) -> None:
    """Check the graph itself; a self-consistent JSON manifest is not evidence of runtime compatibility."""
    import onnx
    graph = onnx.load(str(path), load_external_data=False).graph
    states = manifest["states"]
    inputs = {"x": {"shape": [1, manifest["window"], 80], "dtype": "float32"},
              **{s["name"]: s for s in states}}
    outputs = {**manifest["heads"], **{f"new_{s['name']}": s for s in states}}
    for label, actual, expected in (("inputs", graph.input, inputs), ("outputs", graph.output, outputs)):
        if {v.name for v in actual} != set(expected):
            raise ValueError(f"ONNX {label} names differ from manifest")
        for v in actual:
            t = v.type.tensor_type
            shape = [d.dim_value for d in t.shape.dim]
            spec = expected[v.name]
            if shape != spec["shape"] or t.elem_type != {"float32": 1, "int64": 7}.get(spec["dtype"]):
                raise ValueError(f"ONNX {v.name} shape/dtype differs from manifest: {shape}")


def field_eval_jobs(help_jobs: list[dict], split: dict) -> list[dict]:
    """Strictly `split == field-eval-v2`, cross-checked against the frozen split file: zero field-dev-v2 rows."""
    dev, held = set(split["field-dev-v2"]), set(split["field-eval-v2"])
    if dev & held:
        raise ValueError(f"frozen split overlaps: {sorted(dev & held)[:5]}")
    for j in help_jobs:
        if j.get("split") not in ("field-dev-v2", "field-eval-v2"):
            raise ValueError(f"{j['id']}: missing/unknown split {j.get('split')!r}")
        if (j["split"] == "field-eval-v2") != (j["id"] in held) or (j["split"] == "field-dev-v2") != (j["id"] in dev):
            raise ValueError(f"{j['id']}: manifest split disagrees with the frozen split file")
    jobs = [j | {"suite": "field-eval-v2"} for j in help_jobs if j["split"] == "field-eval-v2"]
    if {j["id"] for j in jobs} != held:
        raise ValueError("field-eval-v2 sessions differ from the frozen split file")
    return jobs


def check_expected(suite: str, jobs: list[dict]) -> dict:
    spec = SUITES[suite]
    minutes = sum(j["durationS"] for j in jobs) / 60
    if len(jobs) != spec["count"] or ("minutes" in spec and abs(minutes - spec["minutes"]) > 0.5):
        raise ValueError(f"{suite}: expected {spec['count']} items / {spec.get('minutes')} min, "
                         f"got {len(jobs)} / {minutes:.1f}; inputs changed since the freeze")
    return {"items": len(jobs), "minutes": round(minutes, 2)}


def bench_blockers(read) -> dict[str, list[str]]:
    """Bench CLIs that cannot score a tilawa-atomic-v3 model: they load ref-v2.json and never ref-v3.json."""
    out = {}
    for suite, spec in SUITES.items():
        if spec["kind"] == "bench":
            bad = [f for f in spec["clis"] if "ref-v2.json" in (t := read(f)) and "ref-v3" not in t]
            if bad:
                out[suite] = bad
    return out


def license_audit(ref_v3: dict, license_text: str, models: list[dict], bl: dict) -> dict:
    checks = [("ref-v3 is MIT", ref_v3.get("license") == "MIT"),
              ("repo LICENSE is MIT", license_text.lstrip().startswith("MIT License"))]
    for m in models:
        sources = m.get("trainingSources")
        checks.append((f"{m['key']} manifest lists trainingSources", bool(sources)))
        # Same rule as tools/bench_v2_blocklist.py::is_forbidden_source (which needs rapidfuzz to import).
        patterns = [f["pattern"].lower() for f in bl["licenseFirewall"]["forbiddenSources"]]
        ids = [str(s if isinstance(s, str) else s.get("id", "")).lower() for s in sources or []]
        bad = [i for i in ids if any(pat in i for pat in patterns)]
        checks.append((f"{m['key']} trains on no forbidden (NPL/NC) source", not bad))
        provenance_ok = bool(sources) and all(
            isinstance(s, dict)
            and bool(s.get("id"))
            # Match the Phase 1.1 ingestion policy. Private consent is scoped to
            # our explicitly consented adapters, never an arbitrary dataset.
            and (all(lic.strip() in ("mit", "apache-2.0", "cc0", "cc0-1.0", "cc-by-4.0")
                     for lic in str(s.get("license", "")).lower().split(","))
                 or (str(s.get("license", "")).lower() == "consented" and
                     s.get("id") in ("help/v1", "help_v1_train", "field-dev-v2")))
            and bool(re.fullmatch(r"[0-9a-fA-F]{64}", str(s.get("manifestSha256", ""))))
            for s in sources or []
        )
        checks.append((f"{m['key']} sources have ingestion-approved licenses/consent and manifest hashes", provenance_ok))
    return {"cleanRoom": all(ok for _, ok in checks), "checks": [{"check": c, "pass": ok} for c, ok in checks]}


# ---------------------------------------------------------------------------------------------------------------------
# Metrics (pure)
# ---------------------------------------------------------------------------------------------------------------------

def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def atomic(tokens: str) -> set[str]:
    """ref-v3 ids 2..36: the phonetic tokens. `tokens` starts at id 1 (`|`); id 37 is `foreign`."""
    return set(tokens[1:36])


def ref_phonemes(reference: dict, span: dict) -> str:
    rows = [a["p"] for a in reference["ayahs"]
            if int(a["s"]) == span["surah"] and span["fromAyah"] <= int(a["a"]) <= span["toAyah"]]
    if len(rows) != span["toAyah"] - span["fromAyah"] + 1:
        raise ValueError(f"unknown span {span}")
    return "|".join(rows)


def per_counts(ref: str, hyp: str, keep: set[str]) -> tuple[int, int]:
    r, h = "".join(c for c in ref if c in keep), "".join(c for c in hyp if c in keep)
    return levenshtein(r, h), len(r)


def replay_metrics(jobs: list[dict], replays: dict[str, dict], reference: dict, keep: set[str], clean: bool) -> dict:
    seconds = sum(j["durationS"] for j in jobs)
    warnings = sum(len(replays[j["id"]]["warnings"]) for j in jobs)
    clean_jobs = [j for j in jobs if j.get("clean", clean)]
    clean_s = sum(j["durationS"] for j in clean_jobs)
    clean_w = sum(len(replays[j["id"]]["warnings"]) for j in clean_jobs)
    per = defaultdict(lambda: [0, 0])
    for j in jobs:
        # Prepared QUD truth preserves repeats and partial ayahs; a broad refSpan does not.
        # Learner recordings need as-said truth: a prompted passage is not a transcription.
        rv3 = j.get("refV3") or {}
        truth = j.get("asSaid") or rv3.get("asSaid")
        if truth is None and j.get("clean", clean):
            truth = rv3.get("canonical") or (ref_phonemes(reference, j["refSpan"]) if j.get("refSpan") else None)
        if truth is None:
            continue
        e, n = per_counts(truth, replays[j["id"]]["decoded"], keep)
        for k in ("all", j.get("device", "unknown")):
            per[k][0] += e
            per[k][1] += n
    locks = sorted(r["firstLockS"] for r in replays.values() if r.get("firstLockS") is not None)
    return {"items": len(jobs), "audioMin": seconds / 60, "warnings": warnings,
            "warningsPer5min": warnings * 300 / seconds if seconds else None,
            "cleanMin": clean_s / 60, "cleanWarnings": clean_w,
            "cleanFw5": clean_w * 300 / clean_s if clean_s else None,
            "per": {k: {"edits": e, "refTokens": n, "per": e / n if n else None} for k, (e, n) in per.items()},
            "firstLockMedianS": locks[len(locks) // 2] if locks else None}


def field_metrics(jobs: list[dict], replays: dict[str, dict]) -> dict:
    """User-denied warnings that survive (exact location + class), and temporal recall of reported real mistakes."""
    statuses = defaultdict(int)
    hits = {"confirmed": [0, 0], "missed": [0, 0]}
    seconds = sum(j["durationS"] for j in jobs)
    for j in jobs:
        warns = replays[j["id"]]["warnings"]
        _, records = p0.match_denied(j, warns, TOLERANCE_MS)
        for r in records:
            statuses[r["status"]] += 1
        for it in (j.get("originalReport") or {}).get("incidents", []):
            kind = ("confirmed" if it["kind"] == "warning" and it.get("claim", {}).get("answer") == "yes"
                    else "missed" if it["kind"] == "missed_mistake" else None)
            if kind:
                hits[kind][1] += 1
                hits[kind][0] += any(it["startMs"] - TOLERANCE_MS <= w["timeMs"] + j["clockOffsetMs"] <= it["endMs"] + TOLERANCE_MS
                                     for w in warns)
    return {"deniedStatus": dict(statuses), "survivingDenied": statuses["surviving"],
            "survivingDeniedPer5min": statuses["surviving"] * 300 / seconds if seconds else None,
            **{f"{k}Recall": {"hit": h, "of": n, "value": h / n if n else None} for k, (h, n) in hits.items()},
            "matching": f"temporal ±{TOLERANCE_MS} ms on the session clock for recall; exact location+class for denied"}


def scoreboard_metrics(row: dict) -> dict:
    out = {}
    for m in row.get("metrics", []):
        if m["id"] in SCOREBOARD_MAP and m.get("value") is not None:
            k = SCOREBOARD_MAP[m["id"]]
            out[k] = int(m["value"]) if k == "subs.falseReds" else m["value"]
        if m["id"] == "e2e.leadin.wrong_word.recall" and (x := re.search(r"\((\d+)/(\d+)\)", m.get("display", ""))):
            out["subs.caught"], out["subs.total"] = int(x[1]), int(x[2])
    return out


def build_juz_asr_clips(
    triage_dir: Path,
    data_root: Path,
    calibration_items: list[dict] | None = None,
    *,
    calibration_only: bool = False,
) -> list[dict]:
    """Build label-blind clip list for Juz 1-13 ASR triage (reusing Phase 0's calibration + queue protocol).

    Only opaque `id` and volume-relative `path` leave this function — never reference text or labels.
    """
    root = data_root.resolve()
    clips: list[dict] = []
    for item in calibration_items or []:
        if (
            not item.get("humanReview")
            or item.get("kind") not in ("clean", "omission", "substitution")
            or item.get("verdict") != ("match" if item.get("kind") == "clean" else "mismatch")
        ):
            raise ValueError("calibration requires reviewed clean/omission/substitution findings")
        ident = "calibration." + item["id"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", ident):
            raise ValueError("unsafe calibration id")
        dst = triage_dir / "clips" / f"{ident}.wav"
        p0.clip_audio(p0.within(root, item["path"]), dst, item["startS"], item["endS"])
        clips.append({"id": ident, "path": str(dst.resolve().relative_to(root.resolve()))})
    if not calibration_only:
        queue_path = triage_dir / "queue.json"
        if queue_path.exists():
            queue = json.loads(queue_path.read_text())
            for it in queue.get("items", []):
                clip_path = p0.within(triage_dir, it["clip"])
                clips.append({"id": it["id"], "path": str(clip_path.resolve().relative_to(root.resolve()))})
    return clips


def triage_juz_asr(
    triage_dir: Path,
    replays: list[dict],
    calibration_items: list[dict] | None = None,
) -> dict:
    """Calibrate Qwen3-ASR + Whisper against Phase 0 calibration clips and triage Juz 1-13 warnings."""
    cal_items = [c | {"id": "calibration." + c["id"]} for c in (calibration_items or [])]
    asr_dir = triage_dir / "asr"
    asr = {p.stem: json.loads(p.read_text()) for p in sorted(asr_dir.glob("*.json"))} if asr_dir.exists() else {}
    assessments = {name: p0.calibrate(cal_items, data.get("results", {})) | {"model": data.get("model")}
                   for name, data in asr.items()}
    p0.write_json(triage_dir / "calibration.json", assessments)
    queue = json.loads((triage_dir / "queue.json").read_text())
    reviews_path = triage_dir / "human-reviews.json"
    reviews = json.loads(reviews_path.read_text()) if reviews_path.exists() else {}
    items = [p0.analyze_item(i, asr, assessments, reviews) for i in queue.get("items", [])]
    summary = p0.summarize(replays, items, queue.get("denied", []))
    p0.write_json(triage_dir / "triage.json", {"items": items, "calibration": assessments, "summary": summary})
    (triage_dir / "summary.md").write_text(p0.markdown(summary))
    (triage_dir / "pareto.svg").write_text(p0.pareto_svg(summary["pareto"]))
    return {
        "triageClips": len(items),
        "automated": summary["automated"],
        "humanQueueCount": len(summary["humanQueue"]),
        "calibratedModels": sorted(name for name, a in assessments.items() if a.get("passed")),
        "models": sorted(asr.keys()),
    }


def canonical(model: dict, suites: dict[str, dict], license_ok: bool) -> dict:
    """Flat scorecard metrics for one model. Absent inputs stay absent: the scorecard fails them closed."""
    def pooled(devices, names):
        e = n = 0
        for s in names:
            for d in devices:
                cell = suites.get(s, {}).get("metrics", {}).get("per", {}).get(d)
                if cell:
                    e, n = e + cell["edits"], n + cell["refTokens"]
        return e / n if n else None
    out = {"per.studio": pooled(["studio"], ["zaibihassan", "gold-per-v1", "qud-alignment"]),
           "per.phone": pooled(["phone", "laptop", "tlog"], ["gold-per-v1", "zaibihassan"]),
           "per.goldPhone": pooled(["phone"], ["gold-per-v1"]),
           "per.asSaid": pooled(["all"], ["qdat-bench"]),
           "fw5.juz": suites.get("juz-1-13", {}).get("metrics", {}).get("cleanFw5"),
           "model.mb": model["mb"], "license.cleanRoom": license_ok}
    if (run := suites.get("juz-1-13", {}).get("metrics", {})).get("computeMsPerHop") is not None:
        out["latency.hopMs"] = model["hopMs"] + run["computeMsPerHop"]
    out.update(suites.get("scoreboard", {}).get("metrics", {}))
    return {k: v for k, v in out.items() if v is not None}


# ---------------------------------------------------------------------------------------------------------------------
# Frozen engine + plan (local, no Modal)
# ---------------------------------------------------------------------------------------------------------------------

def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def engine_paths(sha: str) -> list[str]:
    files = set(git("ls-tree", "-r", "--name-only", sha).split())
    manifests = sorted(f for f in files if re.fullmatch(r"packages/[^/]+/package\.json", f) and "tilawa-core" not in f)
    paths = ["package.json", "pnpm-lock.yaml", "pnpm-workspace.yaml", "tsconfig.json", "packages/core", "packages/sdk",
             "docs/benchmarks", "LICENSE", REPLAY, *manifests]
    # Older commits remain plannable, but new passes include the manifest-aware lab decoder.
    if "tools/v2_phase5_lab.mjs" in files:
        paths.append("tools/v2_phase5_lab.mjs")
    missing = [p for p in paths if p not in files and not any(f.startswith(p + "/") for f in files)]
    if missing:
        raise ValueError(f"frozen commit {sha} lacks {missing}")
    return paths


def engine_archive(sha: str) -> bytes:
    return subprocess.run(["git", "archive", "--format=tar.gz", sha, *engine_paths(sha)], cwd=ROOT,
                          capture_output=True, check=True).stdout


def frozen_commit(sha: str) -> dict:
    if not SHA.match(sha):
        raise ValueError("--frozen-sha must be a full 40-hex commit")
    git("cat-file", "-e", f"{sha}^{{commit}}")
    on_main = subprocess.run(["git", "merge-base", "--is-ancestor", sha, "main"], cwd=ROOT).returncode == 0
    ref = subprocess.run(["git", "show", f"{sha}:packages/core/assets/ref-v3.json"], cwd=ROOT, capture_output=True, check=True).stdout
    arc = engine_archive(sha)
    return {"frozenSha": sha, "tree": git("rev-parse", f"{sha}^{{tree}}").strip(), "onMain": on_main,
            "engineArchiveSha256": hashlib.sha256(arc).hexdigest(), "engineArchiveBytes": len(arc),
            "refV3Sha256": hashlib.sha256(ref).hexdigest(),
            "harnessSha256": {"modal/v2_phase5_eval.py": p0.digest(Path(__file__)),
                              REPLAY: hashlib.sha256(git("show", f"{sha}:{REPLAY}").encode()).hexdigest()}}


def plan(frozen_sha: str, models: str, suites: str = ",".join(SUITES), run_id: str = "", execute: bool = False,
         asr: bool = False) -> dict:
    chosen = [s for s in suites.split(",") if s]
    if not chosen or any(s not in SUITES for s in chosen):
        raise ValueError(f"--suites must be a subset of {','.join(SUITES)}")
    specs = parse_models(models)
    run_id = run_id or f"p5-{frozen_sha[:12]}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if not RUN_ID.match(run_id):
        raise ValueError("unsafe --run-id")
    frozen = frozen_commit(frozen_sha)
    if execute and not frozen["onMain"]:
        raise ValueError("the frozen engine must be merged to main before Phase 5 execution")
    if execute and "tools/v2_phase5_lab.mjs" not in engine_paths(frozen_sha):
        raise ValueError("the frozen engine lacks the manifest-aware lab decoder")
    local = {k: validate_model(Path(p), k) for k, p in specs.items() if (Path(p) / "manifest.json").exists()}
    blockers = bench_blockers(lambda f: git("show", f"{frozen_sha}:{f}"))
    return {"dryRun": not execute, "runId": run_id, "frozen": frozen, "models": specs,
            "modelsValidatedLocally": local, "suites": {s: SUITES[s] for s in chosen},
            "benchBlockers": blockers, "asrRequested": asr, "volume": "tilawa-private-eval",
            "output": f"/{RUN_ROOT}/{run_id}/",
            "workersRegistered": bool(modal) and workers_enabled(sys.argv, modal.is_local()), "computeStarted": False}


# ---------------------------------------------------------------------------------------------------------------------
# Modal workers: registered only for a confirmed frozen pass (or inside the container)
# ---------------------------------------------------------------------------------------------------------------------

if modal is not None:
    app = modal.App("tilawa-v2-phase5-eval")
    EXECUTE = workers_enabled(sys.argv, modal.is_local())
    ASR_EXECUTE = EXECUTE and (not modal.is_local() or "--asr" in sys.argv)
    worker = app.function if EXECUTE else (lambda **_kw: lambda fn: fn)
    asr_worker = app.function if ASR_EXECUTE else (lambda **_kw: lambda fn: fn)
    private = modal.Volume.from_name("tilawa-private-eval")
    student = modal.Volume.from_name("tilawa-student")
    lab = modal.Volume.from_name("tilawa-lab")
    help_v1 = modal.Volume.from_name("tilawa-help")
    cache = modal.Volume.from_name("tilawa-hf-cache")
    DATA, OUT = Path("/private"), Path("/private") / RUN_ROOT
    image = (modal.Image.debian_slim(python_version="3.12").apt_install("curl", "ca-certificates", "ffmpeg")
             .pip_install("onnx==1.19.0")
             .run_commands("curl -fsSL https://deb.nodesource.com/setup_22.x | bash -", "apt-get install -y nodejs",
                           "corepack enable && corepack prepare pnpm@10.18.0 --activate")
             .add_local_file(ROOT / "tools/v2_phase0_pareto.py", "/harness/v2_phase0_pareto.py")
             .add_local_file(ROOT / "tools/review_asr_core.py", "/harness/review_asr_core.py")
             .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/harness/bench_v2_blocklist.json"))
    asr_image = (modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.12")
                 .apt_install("ffmpeg").pip_install("qwen-asr==0.0.6", "faster-whisper==1.2.1", "torch==2.8.0",
                                                    "torchaudio==2.8.0", "ctranslate2==4.6.0", "soundfile",
                                                    "huggingface_hub==0.36.0")
                 .env({"HF_HOME": "/cache/hf"})
                 .add_local_file(ROOT / "tools/v2_phase0_pareto.py", "/harness/v2_phase0_pareto.py")
                 .add_local_file(ROOT / "tools/review_asr_core.py", "/harness/review_asr_core.py"))
    mounts = {"/private": private, "/student": student.read_only(), "/lab": lab.read_only(), "/help": help_v1.read_only()}
else:
    app = None
    EXECUTE = False
    ASR_EXECUTE = False
    worker = lambda **_kw: lambda fn: fn  # noqa: E731
    asr_worker = lambda **_kw: lambda fn: fn  # noqa: E731


def _ledger() -> list[dict]:
    path = OUT / "ledger.jsonl"
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def _append_ledger(entry: dict) -> None:
    path = OUT / "ledger.jsonl"
    tmp = path.with_suffix(".tmp")
    lines = [json.dumps(row) for row in [*_ledger(), entry]]
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(path)


def _engine(src: bytes, target: Path) -> Path:
    with tarfile.open(fileobj=io.BytesIO(src), mode="r:gz") as archive:
        archive.extractall(target, filter="data")
    env = os.environ | {"CI": "1"}
    for cmd in ("pnpm install --frozen-lockfile --filter @tilawa/core... --filter @tilawa/sdk...",
                "pnpm --filter @tilawa/core build", "pnpm --filter @tilawa/sdk build"):
        subprocess.run(cmd, shell=True, cwd=target, check=True, env=env)
    return target


def _suite_jobs(suite: str, data_root: Path | None = None) -> list[dict]:
    root = (data_root if data_root is not None else DATA).resolve()
    spec = SUITES[suite]
    if suite in ("juz-1-13", "field-eval-v2"):
        jobs = [j for j in p0.inventory(root) if j["suite"] == ("juz-1-13" if suite == "juz-1-13" else "help-v2")]
        if suite == "field-eval-v2":
            jobs = field_eval_jobs(jobs, json.loads((root / spec["splitFile"]).read_text()))
        return [j | {"clean": spec["clean"]} for j in jobs]
    base = (root / spec["manifest"]).parent
    manifest = json.loads((root / spec["manifest"]).read_text())
    if manifest.get("schema") != p0.SCHEMA or manifest.get("suite") != suite:
        raise ValueError(f"{suite}: invalid manifest schema/suite")
    jobs = []
    for e in manifest[spec["items"]]:
        audio = p0.within(base, e["audio"])
        sha = p0.digest(audio)
        if e.get("sha256") and e["sha256"] != sha:
            raise ValueError(f"{suite}/{e['id']}: audio hash differs from manifest")
        jobs.append(e | {"suite": suite, "audio": str(audio.relative_to(root.resolve())), "audioSha256": sha, "clockOffsetMs": 0})
    return jobs


def _replay(engine: Path, job: dict, model_dir: Path, dst: Path) -> dict:
    if dst.exists():
        replay = json.loads(dst.read_text())
        if replay["audioSha256"] != job["audioSha256"]:
            raise ValueError(f"stale replay {dst}")
        return replay
    with tempfile.TemporaryDirectory() as tmp:
        cfg, raw = Path(tmp) / "config.json", Path(tmp) / "replay.json"
        p0.write_json(cfg, {"engineDir": str(engine), "audio": str(DATA / job["audio"]), "modelDir": str(model_dir),
                            "job": {k: job.get(k) for k in ("id", "suite", "mode", "passage", "policy", "clockOffsetMs")}})
        subprocess.run(["node", str(engine / REPLAY), str(cfg), str(raw)], check=True)
        replay = json.loads(raw.read_text())
    replay |= {"warnings": p0.confirmed(replay["events"]), "audioSha256": job["audioSha256"]}
    p0.write_json(dst, replay)
    return replay


@worker(image=image if modal else None, volumes=mounts if modal else None, cpu=2, memory=4096, timeout=60 * 60)
def register_pass(run_id: str, frozen: dict, models: dict, suites: list[str], allow_second_pass: str,
                  registration_id: str) -> dict:
    """Pre-registers the pass before any model runs: ledger check, input hashes, frozen.json."""
    private.reload()
    OUT.mkdir(parents=True, exist_ok=True)
    run = OUT / run_id
    path = run / "frozen.json"
    ledger = _ledger()
    if path.exists():
        doc = json.loads(path.read_text())
        if doc.get("registrationId") != registration_id:
            raise SystemExit(f"{run} exists; a frozen run is never overwritten")
        _record_start(doc, ledger)
        return doc
    check_ledger(ledger, allow_second_pass)
    if run.exists() and any(p.name != "frozen.json.tmp" for p in run.iterdir()):
        raise SystemExit(f"{run} exists; a frozen run is never overwritten")
    validated = {k: validate_model(Path("/student") / p.lstrip("/"), k) for k, p in models.items()}
    bl = json.loads(Path("/harness/bench_v2_blocklist.json").read_text())
    inputs, manifests = {}, {}
    for s in suites:
        spec = SUITES[s]
        if spec["kind"] == "replay":
            try:
                jobs = _suite_jobs(s)
                inputs[s] = check_expected(s, jobs) | {"status": "ready"}
                manifests[s] = p0.digest(DATA / spec["manifest"])
                if "splitFile" in spec:
                    manifests[f"{s}:split"] = p0.digest(DATA / spec["splitFile"])
            except (OSError, ValueError, KeyError) as e:
                inputs[s] = {"status": "missing", "error": str(e)}
        else:
            absent = [p for p in spec["inputs"] if not Path(p).exists()]
            inputs[s] = {"status": "missing" if absent else "ready", "absent": absent}
    doc = {"runId": run_id, "registrationId": registration_id, "registeredAt": datetime.now(timezone.utc).isoformat(),
           **frozen, "models": validated,
           "suiteInputs": inputs, "manifestSha256": manifests, "allowSecondPass": allow_second_pass or None,
           "blocklistVersion": bl["version"]}
    p0.write_json(path, doc)
    _record_start(doc, ledger)
    return doc


def _record_start(doc: dict, ledger: list[dict]) -> None:
    if any(e["runId"] == doc["runId"] and e["status"] == "started" for e in ledger):
        return
    _append_ledger({"runId": doc["runId"], "status": "started", "at": doc["registeredAt"], "frozenSha": doc["frozenSha"],
                    "models": {k: v["onnxSha256"] for k, v in doc["models"].items()}, "reason": doc["allowSecondPass"]})
    private.commit()


@worker(image=image if modal else None, volumes=mounts if modal else None, cpu=8, memory=16384, timeout=24 * 60 * 60)
def run_model(src: bytes, run_id: str, key: str, model_path: str, suites: list[str], ready: list[str]) -> dict:
    """Every ready suite for one model: replays (6 node processes) and unblocked bench CLIs."""
    private.reload()
    frozen = json.loads((OUT / run_id / "frozen.json").read_text())
    if hashlib.sha256(src).hexdigest() != frozen["engineArchiveSha256"]:
        raise ValueError("engine archive differs from the registered one")
    model_dir = Path("/student") / model_path.lstrip("/")
    model = validate_model(model_dir, key)
    if any(model[h] != frozen["models"][key][h] for h in ("onnxSha256", "manifestSha256")):
        raise ValueError(f"{key}: model changed since registration")
    out = {}
    checkpoint_dir = OUT / run_id / "suite-results" / key
    with tempfile.TemporaryDirectory() as tmp:
        engine = _engine(src, Path(tmp))
        reference = json.loads((engine / "packages/core/assets/ref-v3.json").read_text())
        blockers = bench_blockers(lambda f: (engine / f).read_text())
        for s in suites:
            spec = SUITES[s]
            if s not in ready:
                out[s] = {"status": "missing"}
                continue
            checkpoint = checkpoint_dir / f"{s}.json"
            if checkpoint.exists():
                out[s] = json.loads(checkpoint.read_text())
                continue
            if spec["kind"] == "bench":
                if s in blockers:
                    out[s] = {"status": "blocked", "reason": f"CLIs load ref-v2 only: {blockers[s]}"}
                    continue
                dst = OUT / run_id / "bench" / key / s
                dst.mkdir(parents=True, exist_ok=True)
                env = os.environ | {"MODEL": str(model_dir), "OUT": str(dst), "LISTENER": f"v2-{key}", "FROZEN": frozen["frozenSha"]}
                logs = []
                for cmd in spec["commands"]:
                    r = subprocess.run(cmd, shell=True, cwd=engine, env=env, capture_output=True, text=True)
                    logs.append({"cmd": cmd, "exit": r.returncode, "tail": (r.stdout + r.stderr)[-4000:]})
                    if r.returncode:
                        break
                ok = all(x["exit"] == 0 for x in logs) and len(logs) == len(spec["commands"])
                metrics = {}
                if ok and s == "scoreboard":
                    rows = json.loads((dst / "scoreboard.json").read_text())["rows"]
                    row = next(r for r in rows if r["sha"] == frozen["frozenSha"] and r["listener"] == f"v2-{key}")
                    metrics = scoreboard_metrics(row)
                if ok and s == "lab-exam":
                    report = json.loads((dst / "score.json").read_text())
                    expected = len(json.loads((dst / "manifest.json").read_text())["sessions"])
                    ok = report["sessions"]["scored"] == expected and not report["sessions"]["excluded"]
                out[s] = {"status": "ok" if ok else "failed", "commands": logs, "metrics": metrics}
                if ok:
                    p0.write_json(checkpoint, out[s])
                private.commit()
                continue
            jobs = _suite_jobs(s)
            with ThreadPoolExecutor(6) as pool:
                replays = dict(zip([j["id"] for j in jobs], pool.map(
                    lambda j: _replay(engine, j, model_dir, OUT / run_id / "replays" / key / s / f"{j['id']}.json"), jobs)))
            private.commit()
            metrics = replay_metrics(jobs, replays, reference, atomic(model["tokens"]), spec["clean"])
            audio_ms = sum(r["durationS"] for r in replays.values()) * 1000
            metrics["computeMsPerHop"] = sum(r["runtimeMs"] for r in replays.values()) / (audio_ms / model["hopMs"])
            if s == "field-eval-v2":
                metrics |= field_metrics(jobs, replays)
            if s in ("juz-1-13", "field-eval-v2"):
                for r in replays.values():
                    r |= {"tier": key, "suite": "help-v2" if s == "field-eval-v2" else s}
                queue = p0.prepare_queue([j | {"suite": r["suite"]} for j, r in zip(jobs, replays.values())],
                                         list(replays.values()), reference, DATA, OUT / run_id / "triage" / key / s)
                p0.write_json(OUT / run_id / "triage" / key / s / "queue.json", queue)
                metrics["triageClips"] = len(queue["items"])
            out[s] = {"status": "ok", "metrics": metrics}
            p0.write_json(checkpoint, out[s])
            private.commit()
    return out


def _calibration_items(run_id: str) -> list[dict]:
    for cand in (OUT / run_id / "calibration-input.json", DATA / "baseline-rc1/calibration-input.json"):
        if cand.exists():
            return json.loads(cand.read_text()).get("items", [])
    return []


@worker(image=image if modal else None, volumes=mounts if modal else None, cpu=2, memory=4096, timeout=30 * 60)
def juz_asr_plan(run_id: str, key: str, calibration_only: bool = False) -> list[dict]:
    """Label-blind Juz 1-13 ASR triage clip planner (reuses Phase 0 calibration + queue schema)."""
    private.reload()
    triage_dir = OUT / run_id / "triage" / key / "juz-1-13"
    clips = build_juz_asr_clips(triage_dir, DATA, _calibration_items(run_id), calibration_only=calibration_only)
    private.commit()
    return clips


@asr_worker(image=asr_image if modal else None, gpu="L4",
            volumes={"/private": private, "/cache": cache} if modal else None,
            memory=16384, timeout=6 * 60 * 60, max_containers=1)
def transcribe_juz(run_id: str, key: str, name: str, clips: list[dict]) -> dict:
    """Label-blind Qwen3-ASR 1.7B + faster-whisper-large-v3 transcription reused from Phase 0."""
    import dataclasses
    import importlib.metadata
    from huggingface_hub import snapshot_download
    private.reload()
    cache.reload()
    repo = "Qwen/Qwen3-ASR-1.7B" if name == "qwen3" else "Systran/faster-whisper-large-v3"
    output = OUT / run_id / "triage" / key / "juz-1-13" / "asr" / f"{name}.json"
    previous = json.loads(output.read_text()) if output.exists() else {}
    path = snapshot_download(repo, revision=previous.get("model", {}).get("revision"))
    revision = Path(path).name
    config = {"language": "Arabic" if name == "qwen3" else "ar", "referencePrompt": None,
              "decoding": "max_new_tokens=512" if name == "qwen3" else "beam=5,vad=false,condition_on_previous_text=false"}
    meta = {"id": repo, "revision": revision, "config": config, "provider": "Modal/HuggingFace",
            "torchVersion": importlib.metadata.version("torch"),
            "ctranslate2Version": importlib.metadata.version("ctranslate2"),
            "packageVersion": importlib.metadata.version("qwen-asr" if name == "qwen3" else "faster-whisper")}
    if previous and previous["model"] != meta:
        raise ValueError("ASR revision/config changed; archive previous outputs before replacing")
    results = previous.get("results", {})
    if name == "qwen3":
        import torch
        from qwen_asr import Qwen3ASRModel
        model = Qwen3ASRModel.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0",
                                              max_inference_batch_size=1, max_new_tokens=512)
    else:
        from faster_whisper import WhisperModel
        model = WhisperModel(path, device="cuda", compute_type="float16")
    for clip in clips:
        audio = p0.within(DATA, clip["path"])
        sha = hashlib.sha256(audio.read_bytes()).hexdigest()
        if clip["id"] in results:
            if results[clip["id"]]["audioSha256"] != sha:
                raise ValueError("stale ASR audio")
            continue
        if name == "qwen3":
            r = model.transcribe(audio=str(audio), language="Arabic")[0]
            raw = dataclasses.asdict(r) if dataclasses.is_dataclass(r) else {"text": r.text, "language": r.language}
            transcript = r.text
        else:
            segs, info = model.transcribe(str(audio), language="ar", beam_size=5, condition_on_previous_text=False,
                                          vad_filter=False, word_timestamps=True)
            raw = {"segments": [{"start": s.start, "end": s.end, "text": s.text, "avgLogprob": s.avg_logprob,
                                  "words": [{"word": w.word, "start": w.start, "end": w.end, "probability": w.probability}
                                            for w in s.words or []]} for s in segs],
                   "languageProbability": info.language_probability}
            transcript = " ".join(s["text"].strip() for s in raw["segments"])
        results[clip["id"]] = {"audioSha256": sha, "transcript": transcript, "raw": raw, "prompt": None}
        p0.write_json(output, {"model": meta, "results": results})
        private.commit()
    cache.commit()
    return {"model": meta, "count": len(results)}


@worker(image=image if modal else None, volumes=mounts if modal else None, cpu=2, memory=4096, timeout=30 * 60)
def finish_juz_asr(run_id: str, key: str) -> dict:
    private.reload()
    triage_dir = OUT / run_id / "triage" / key / "juz-1-13"
    replay_dir = OUT / run_id / "replays" / key / "juz-1-13"
    replays = []
    for rp in sorted(replay_dir.glob("*.json")):
        r = json.loads(rp.read_text())
        r.pop("evidence", None)
        replays.append(r | {"tier": key, "suite": "juz-1-13"})
    summary = triage_juz_asr(triage_dir, replays, _calibration_items(run_id))
    private.commit()
    return summary


@worker(image=image if modal else None, volumes=mounts if modal else None, cpu=2, memory=4096, timeout=60 * 60)
def finish(run_id: str, per_model: dict) -> dict:
    private.reload()
    path = OUT / run_id / "results.json"
    if path.exists():
        results = json.loads(path.read_text())
    else:
        results = _phase5_results(run_id, per_model)
        p0.write_json(path, results)
    if not any(e["runId"] == run_id and e["status"] == "completed" for e in _ledger()):
        _append_ledger({"runId": run_id, "status": "completed", "at": results["completedAt"],
                        "resultsSha256": p0.digest(path)})
        private.commit()
    return {"results": f"/{RUN_ROOT}/{run_id}/results.json", "metrics": results["metrics"]}


def _phase5_results(run_id: str, per_model: dict) -> dict:
    frozen = json.loads((OUT / run_id / "frozen.json").read_text())
    bl = json.loads(Path("/harness/bench_v2_blocklist.json").read_text())
    audit = license_audit({"license": frozen["refV3License"]}, frozen["licenseText"], list(frozen["models"].values()), bl)
    return {"schema": RESULTS_SCHEMA, "runId": run_id, "dryRun": False, "provenance": frozen,
            "license": audit, "models": frozen["models"], "suites": per_model,
            "metrics": {k: canonical(m, per_model[k], audit["cleanRoom"]) for k, m in frozen["models"].items()},
            "completedAt": datetime.now(timezone.utc).isoformat()}


def _modal_main(frozen_sha: str = "", models: str = "", suites: str = ",".join(SUITES), run_id: str = "",
                execute: bool = False, confirm_frozen_pass: bool = False, allow_second_pass: str = "",
                asr: bool = False):
    confirmed = guard(execute, confirm_frozen_pass)
    p = plan(frozen_sha, models, suites, run_id, confirmed, asr=asr)
    if not confirmed:
        print(json.dumps(p, indent=2, ensure_ascii=False))
        return
    src = engine_archive(frozen_sha)
    if hashlib.sha256(src).hexdigest() != p["frozen"]["engineArchiveSha256"]:
        raise ValueError("engine archive is not deterministic")
    ref = json.loads(git("show", f"{frozen_sha}:packages/core/assets/ref-v3.json"))
    frozen = p["frozen"] | {"refV3License": ref.get("license"), "licenseText": git("show", f"{frozen_sha}:LICENSE")[:200]}
    chosen = list(p["suites"])
    reg = register_pass.remote(p["runId"], frozen, p["models"], chosen, allow_second_pass, uuid4().hex)
    ready = [s for s, x in reg["suiteInputs"].items() if x["status"] == "ready"]
    keys = list(p["models"])
    outs = list(run_model.starmap([(src, p["runId"], k, p["models"][k], chosen, ready) for k in keys]))
    per_model = dict(zip(keys, outs))
    if asr and "juz-1-13" in ready:
        for k in keys:
            cal_clips = juz_asr_plan.remote(p["runId"], k, True)
            if cal_clips:
                for name in ("qwen3", "whisper"):
                    transcribe_juz.remote(p["runId"], k, name, cal_clips)
                finish_juz_asr.remote(p["runId"], k)
            clips = juz_asr_plan.remote(p["runId"], k, False)
            if clips:
                for name in ("qwen3", "whisper"):
                    transcribe_juz.remote(p["runId"], k, name, clips)
            per_model[k]["juz-1-13"]["metrics"]["asrTriage"] = finish_juz_asr.remote(p["runId"], k)
    print(json.dumps(finish.remote(p["runId"], per_model), indent=2))


if app is not None:
    main = app.local_entrypoint()(_modal_main)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 5 frozen-pass plan (no Modal). Use `modal run` for the pass itself.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dry-run")
    d.add_argument("--frozen-sha", required=True)
    d.add_argument("--models", required=True)
    d.add_argument("--suites", default=",".join(SUITES))
    d.add_argument("--run-id", default="")
    d.add_argument("--asr", action="store_true", help="include label-blind Qwen3-ASR + Whisper triage for Juz 1-13")
    a = ap.parse_args()
    print(json.dumps(plan(a.frozen_sha, a.models, a.suites, a.run_id, asr=a.asr), indent=2, ensure_ascii=False))
