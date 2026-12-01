"""`pronun-bench-v3`: Tilawa v3's pronunciation error benchmark (PLAN-v3.md §6 Phase 0 item 2).

    python3 tools/v3_pronun_bench.py validate --manifest dev.json --manifest eval.json [--train-ids train.json] [--plan]
    python3 tools/v3_pronun_bench.py score --manifest eval.json --predictions preds.json [--out report.json]

Spec: docs/benchmarks/pronun-bench-v3.md. Builder: modal/v3_pronun_bench_prep.py. Stdlib only.

A manifest holds one split's cases. A case is one clip scored for one category: an `error` clip carries that mistake, and
its paired `control` (same `pairId`) is the clean clip it is measured against. Extra unpaired controls add clean minutes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import StrEnum
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BLOCKLIST = ROOT / "tools/bench_v2_blocklist.json"
MANIFEST_SCHEMA = "tilawa.v3.pronun-bench/1"
PREDICTIONS_SCHEMA = "tilawa.v3.pronun-predictions/1"
SPLITS = ("dev", "eval")
KINDS = ("error", "control")
# real: an audited learner mistake. splice: word-level cut of real recitation. synthetic: phone-level edit of donor audio.
ORIGINS = ("real", "splice", "synthetic")
SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class Category(StrEnum):
    MAKHARIJ = "makharij"
    HARAKAT = "harakat"
    SHADDA = "shadda"
    MADD = "madd"
    GHUNNA = "ghunna"
    TAFKHEEM = "tafkheem"
    QALQALAH = "qalqalah"
    POST_PAUSE_ONSET = "post_pause_onset"


# The 14 learner confusion groups of PLAN-v3.md §3.B: the first letter is confused with each of the others, both ways.
CONFUSION_GROUPS = (
    "قك", "صس", "ضد", "طت", "حه", "عء", "ثست", "ذزد", "ظزضذ", "خغح", "غقر", "جشز", "فب", "نم",
)
MAKHARIJ_PAIRS = frozenset(
    f"{a}>{b}" for g in CONFUSION_GROUPS for x in g[1:] for a, b in ((g[0], x), (x, g[0]))
)
SHORT_VOWELS = "aiu"
MADD_CLASSES = ("tabii", "munfasil", "muttasil", "lazim", "aarid")  # ref-v3 aux_schema.madd ids 1..5
LEARNER = "learner"  # an audited real mistake without a finer label

SUBTYPES: dict[Category, frozenset[str]] = {
    Category.MAKHARIJ: MAKHARIJ_PAIRS,
    Category.HARAKAT: frozenset(
        [f"swap:{a}>{b}" for a in SHORT_VOWELS for b in SHORT_VOWELS if a != b] + [f"drop:{v}" for v in SHORT_VOWELS]
    ),
    Category.SHADDA: frozenset({"dropped", "added"}),
    Category.MADD: frozenset(f"{d}:{c}" for d in ("shortened", "overheld") for c in MADD_CLASSES),
    Category.GHUNNA: frozenset({"missing", "shortened"}),  # held ghunna said with none / nasal but not held
    Category.TAFKHEEM: frozenset({"lightened", "heavied"}),
    Category.QALQALAH: frozenset({"missing:sughra", "missing:kubra"}),
    Category.POST_PAUSE_ONSET: frozenset({"after_pause", "after_madd"}),
}
# Categories whose mistake changes the phoneme identity stream (as-said differs from canonical).
IDENTITY = frozenset({Category.MAKHARIJ, Category.HARAKAT, Category.POST_PAUSE_ONSET})
# The raw 20 ms head that scores each category; makharij/harakat are scored by PER and inter1 honesty instead.
HEADS = {
    Category.SHADDA: "gem",
    Category.MADD: "timing",
    Category.GHUNNA: "ghunna",
    Category.TAFKHEEM: "tafkheem",
    Category.QALQALAH: "qalqalah",
    Category.POST_PAUSE_ONSET: "speech_state",
}


@dataclass(frozen=True)
class Source:
    split: str
    namespaces: tuple[str, ...]  # identity prefixes a case from this source may carry


SOURCES = {
    "lab-practice": Source("dev", ("lab",)),
    "help-dev": Source("dev", ("help",)),
    "lab-exam": Source("eval", ("lab",)),
    "qdat-bench": Source("eval", ("qdat",)),
    "gold-per-v1": Source("eval", ("tlog",)),
    "help-eval": Source("eval", ("help",)),
}


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    category: Category
    subtype: str
    kind: str
    pair_id: str | None
    source: str
    origin: str
    upstream: str
    speaker: str | None  # namespaced, e.g. "lab:3", "help:<id>", "qdat:s12"; None only in a plan
    clip_id: str | None  # namespaced upstream donor clip
    audio: str | None
    sha256: str | None
    duration_s: float
    canonical: str  # ref-v3 compact chars
    as_said: str | None  # None when the mistake is not labelled at phoneme level


def parse_case(d: dict[str, Any]) -> Case:
    cat = d["category"]
    if cat not in Category.__members__.values():
        raise ValueError(f"{d.get('id')}: unknown category {cat!r}")
    return Case(
        id=d["id"], split=d["split"], category=Category(cat), subtype=d["subtype"], kind=d["kind"],
        pair_id=d.get("pairId"), source=d["source"], origin=d["origin"], upstream=d["upstream"],
        speaker=d.get("speaker"), clip_id=d.get("clipId"), audio=d.get("audio"), sha256=d.get("sha256"),
        duration_s=float(d.get("durationS") or 0.0), canonical=d["canonical"], as_said=d.get("asSaid"),
    )


def case_json(c: Case, **extra: Any) -> dict[str, Any]:
    return {
        "id": c.id, "split": c.split, "category": str(c.category), "subtype": c.subtype, "kind": c.kind,
        "pairId": c.pair_id, "source": c.source, "origin": c.origin, "upstream": c.upstream, "speaker": c.speaker,
        "clipId": c.clip_id, "audio": c.audio, "sha256": c.sha256, "durationS": c.duration_s,
        "canonical": c.canonical, "asSaid": c.as_said, **extra,
    }


def load_manifest(path: Path) -> list[Case]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{path}: schema {doc.get('schema')!r} != {MANIFEST_SCHEMA!r}")
    return [parse_case(d) for d in doc["cases"]]


# ---------------------------------------------------------------------------------------------------------------------
# Leakage and license firewall
# ---------------------------------------------------------------------------------------------------------------------

def frozen_holdout_ids(bl: dict[str, Any]) -> frozenset[str]:
    """Namespaced speaker and clip ids of every bench-v2 frozen holdout. Lab practice reciters are dev, so not here."""
    hv, gp, qb = bl["helpV1Eval"], bl["goldPerV1"], bl["qdatBench"]
    return frozenset(
        [f"lab:{r['readId']}" for r in bl["namedReciters"]["labV1"] if r["split"] == "exam"]
        + [f"help:{x}" for x in (*hv["speakersAll"], *hv["clipIdsAll"], *gp["helpClipIds"], *gp["helpSpeakersInGold"])]
        + [f"tlog:{x}" for x in gp["tlogKeys"]]
        + [f"qdat:{x}" for x in (*qb["clipIds"], *qb["speakerPrefixes"])]
        + [f"juz:{x}" for x in bl["juz1To13Private"]["speakers"]]
    )


def forbidden_source(bl: dict[str, Any], name: str) -> dict[str, str] | None:
    low = name.lower()
    return next((f for f in bl["licenseFirewall"]["forbiddenSources"] if f["pattern"].lower() in low), None)


def validate(
    cases: list[Case], bl: dict[str, Any], train_ids: dict[str, list[str]] | None = None, plan: bool = False,
) -> list[str]:
    """Every rule the bench must hold; an empty list means it passes. `plan` skips checks that need rendered audio."""
    errs: list[str] = []
    frozen = frozen_holdout_ids(bl)
    seen: set[str] = set()
    for c in cases:
        p = f"{c.id}:"
        if c.id in seen or not SAFE_ID.match(c.id):
            errs.append(f"{p} duplicate or unsafe id")
        seen.add(c.id)
        src = SOURCES.get(c.source)
        if src is None:
            errs.append(f"{p} unregistered source {c.source!r}")
        elif src.split != c.split:
            errs.append(f"{p} source {c.source} belongs to {src.split}, not {c.split}")
        if hit := forbidden_source(bl, c.upstream) or forbidden_source(bl, c.source):
            errs.append(f"{p} license firewall: {c.upstream!r} matches {hit['pattern']!r} ({hit['license']})")
        if c.split not in SPLITS or c.kind not in KINDS or c.origin not in ORIGINS:
            errs.append(f"{p} bad split/kind/origin {c.split}/{c.kind}/{c.origin}")
        if c.subtype not in SUBTYPES[c.category] and c.subtype != LEARNER:
            errs.append(f"{p} subtype {c.subtype!r} not registered for {c.category}")
        if not c.canonical:
            errs.append(f"{p} empty canonical")
        if c.kind == "error" and c.category in IDENTITY and c.as_said == c.canonical:
            errs.append(f"{p} {c.category} error but as-said equals canonical")
        if c.kind == "error" and not c.pair_id:
            errs.append(f"{p} error without a paired control")

        ids = [x for x in (c.speaker, c.clip_id) if x]
        if src and any(x.split(":", 1)[0] not in src.namespaces for x in ids):
            errs.append(f"{p} identity {ids} outside {c.source} namespaces {src.namespaces}")
        if plan:
            continue
        if not c.speaker or not c.clip_id:
            errs.append(f"{p} missing speaker/clipId")
        if not c.audio or not SHA256.match(c.sha256 or "") or c.duration_s <= 0:
            errs.append(f"{p} missing audio/sha256/durationS")
        if c.split == "dev" and (leak := [x for x in ids if x in frozen]):
            errs.append(f"{p} dev case uses frozen bench-v2 holdout {leak}")
        if c.split == "eval" and ids and not any(x in frozen for x in ids):
            errs.append(f"{p} eval case not covered by the bench-v2 blocklist, so training could contain it")

    pairs: dict[str, list[Case]] = {}
    for c in cases:
        if c.pair_id:
            pairs.setdefault(c.pair_id, []).append(c)
    for pid, members in sorted(pairs.items()):
        kinds = sorted(m.kind for m in members)
        if kinds != ["control", "error"] or len({(m.category, m.split) for m in members}) != 1:
            errs.append(f"pair {pid}: needs one error and one control of the same category and split, got "
                        f"{[(m.id, m.kind, str(m.category), m.split) for m in members]}")

    if not plan:
        for field in ("speaker", "clip_id", "sha256"):
            by_split = {s: {getattr(c, field) for c in cases if c.split == s and getattr(c, field)} for s in SPLITS}
            if both := by_split["dev"] & by_split["eval"]:
                errs.append(f"{field} shared by dev and eval: {sorted(both)[:5]}")
    if train_ids:
        train = {*train_ids.get("speakers", []), *train_ids.get("clipIds", []), *train_ids.get("sha256", [])}
        for c in cases:
            if hit := {x for x in (c.speaker, c.clip_id, c.sha256) if x} & train:
                errs.append(f"{c.id}: in a training split: {sorted(hit)}")
    return errs


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------

def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def phones(compact: str) -> str:
    return compact.replace("|", "")


def ratio(n: float, d: float) -> float | None:
    return n / d if d else None


def f1(tp: int, fp: int, fn: int) -> float | None:
    return ratio(2 * tp, 2 * tp + fp + fn)


def auc(labels: list[int], scores: list[float]) -> float | None:
    """ROC AUC as the Mann-Whitney U statistic (ties count half). None without both classes."""
    pos = [s for y, s in zip(labels, scores) if y]
    neg = [s for y, s in zip(labels, scores) if not y]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)  # ponytail: O(P*N), sort-based if cases reach 1e5
    return wins / (len(pos) * len(neg))


def detection(cases: list[Case], flagged: set[str]) -> dict[str, Any]:
    """P/R/F1 on errors; specificity and false flags per 5 min on controls. `flagged`: ids flagged for the category."""
    err = [c for c in cases if c.kind == "error"]
    ctl = [c for c in cases if c.kind == "control"]
    tp = sum(c.id in flagged for c in err)
    fp = sum(c.id in flagged for c in ctl)
    minutes = sum(c.duration_s for c in ctl) / 60
    p, r = ratio(tp, tp + fp), ratio(tp, len(err))
    return {
        "errors": len(err), "controls": len(ctl), "controlMinutes": round(minutes, 3), "tp": tp, "fn": len(err) - tp,
        "fp": fp, "precision": p, "recall": r, "f1": f1(tp, fp, len(err) - tp), "specificity": ratio(len(ctl) - fp, len(ctl)),
        "fw5": ratio(fp, minutes / 5),
    }


def raw_metrics(cases: list[Case], preds: dict[str, dict[str, Any]], head: str | None) -> dict[str, Any]:
    """PER against as-said, inter1 minimal-pair honesty, and the category head's AUC/F1 at 0.5."""
    labelled = [c for c in cases if c.as_said is not None and "phones" in preds[c.id]]
    edits = sum(edit_distance(phones(preds[c.id]["phones"]), phones(c.as_said)) for c in labelled)
    out: dict[str, Any] = {"per": ratio(edits, sum(len(phones(c.as_said)) for c in labelled))}
    pairs = [c for c in cases if c.kind == "error" and c.as_said not in (None, c.canonical) and "inter1" in preds[c.id]]
    honest = sum(
        edit_distance(phones(preds[c.id]["inter1"]), phones(c.as_said))
        < edit_distance(phones(preds[c.id]["inter1"]), phones(c.canonical))
        for c in pairs
    )
    out |= {"honestyPairs": len(pairs), "honest": honest, "inter1Honesty": ratio(honest, len(pairs))}
    if head:
        scored = [c for c in cases if head in preds[c.id].get("heads", {})]
        labels = [int(c.kind == "error") for c in scored]
        scores = [float(preds[c.id]["heads"][head]) for c in scored]
        tp = sum(y and s >= 0.5 for y, s in zip(labels, scores))
        fp, fn = sum(s >= 0.5 for s in scores) - tp, sum(labels) - tp
        out |= {"head": head, "headScored": len(scored), "auc": auc(labels, scores), "headF1": f1(tp, fp, fn)}
    return out


def score(cases: list[Case], doc: dict[str, Any]) -> dict[str, Any]:
    """Score engine events (`mode: events`, item -> {"flags": [category, ...]}) or raw model outputs (`mode: raw`,
    item -> {"phones", "inter1", "heads": {head: P(error at site)}}). Every case needs a prediction."""
    if doc.get("schema") != PREDICTIONS_SCHEMA or doc.get("mode") not in ("events", "raw"):
        raise ValueError(f"predictions need schema {PREDICTIONS_SCHEMA!r} and mode events|raw")
    preds = doc["items"]
    if missing := [c.id for c in cases if c.id not in preds]:
        raise ValueError(f"{len(missing)} cases have no prediction, e.g. {missing[:3]}")
    mode = doc["mode"]
    by_cat = {cat: [c for c in cases if c.category == cat] for cat in Category}
    report: dict[str, Any] = {"mode": mode, "splits": sorted({c.split for c in cases}), "categories": {}}
    if mode == "events":
        for c in cases:
            if bad := set(preds[c.id].get("flags", [])) - set(Category):
                raise ValueError(f"{c.id}: unknown flag categories {sorted(bad)}")
        for cat, cs in by_cat.items():
            report["categories"][str(cat)] = detection(cs, {c.id for c in cs if cat in preds[c.id].get("flags", [])})
        flagged = {c.id for c in cases if c.category in preds[c.id].get("flags", [])}
        report["overall"] = detection(cases, flagged)
    else:
        for cat, cs in by_cat.items():
            report["categories"][str(cat)] = raw_metrics(cs, preds, HEADS.get(cat))
        report["overall"] = raw_metrics([c for c in cases if c.category in IDENTITY - {Category.POST_PAUSE_ONSET}],
                                        preds, None)
    report["gates"] = gates(report)
    return report


# PLAN-v3.md §7 (engine release targets) and §6 Go/No-Go Checkpoint 1 (raw model). Post-pause onset has no PLAN number
# yet, so it is reported, not gated.
RELEASE_GATES = [
    *[(c, m, op, v) for c in ("makharij", "harakat")
      for m, op, v in (("precision", ">=", 0.90), ("recall", ">=", 0.85), ("fw5", "<=", 0.15))],
    *[(c, m, op, v) for c in ("shadda", "madd", "ghunna", "tafkheem", "qalqalah")
      for m, op, v in (("precision", ">=", 0.88), ("recall", ">=", 0.80))],
]
CHECKPOINT1_GATES = [
    ("overall", "inter1Honesty", ">=", 0.97),
    *[(c, "auc", ">", 0.90) for c in ("shadda", "tafkheem", "ghunna", "qalqalah")],
]
OPS = {">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b}


def gates(report: dict[str, Any]) -> dict[str, Any]:
    """A missing metric fails its gate (fail closed)."""
    rows = []
    for where, metric, op, bar in RELEASE_GATES if report["mode"] == "events" else CHECKPOINT1_GATES:
        value = (report["overall"] if where == "overall" else report["categories"][where]).get(metric)
        ok = value is not None and not math.isnan(value) and OPS[op](value, bar)
        rows.append({"gate": f"{where}.{metric} {op} {bar}", "value": value, "pass": ok})
    return {"set": "release" if report["mode"] == "events" else "checkpoint1",
            "pass": all(r["pass"] for r in rows), "rows": rows}


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="pronun-bench-v3: validate manifests or score predictions")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check license, split, pairing and leakage rules (exit 1 on any violation)")
    v.add_argument("--manifest", type=Path, action="append", required=True, help="repeat for dev and eval")
    v.add_argument("--blocklist", type=Path, default=BLOCKLIST)
    v.add_argument("--train-ids", type=Path, help='JSON {"speakers": [...], "clipIds": [...], "sha256": [...]}')
    v.add_argument("--plan", action="store_true", help="unrendered plan: skip audio and identity checks")
    s = sub.add_parser("score", help="score predictions against one manifest; prints the report with its gates")
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--predictions", type=Path, required=True)
    s.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "validate":
        cases = [c for m in args.manifest for c in load_manifest(m)]
        bl = json.loads(args.blocklist.read_text(encoding="utf-8"))
        train = json.loads(args.train_ids.read_text(encoding="utf-8")) if args.train_ids else None
        errs = validate(cases, bl, train, plan=args.plan)
        print(json.dumps({"cases": len(cases), "violations": len(errs), "first": errs[:20]}, ensure_ascii=False, indent=2))
        return 1 if errs else 0
    report = score(load_manifest(args.manifest), json.loads(args.predictions.read_text(encoding="utf-8")))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["gates"]["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
