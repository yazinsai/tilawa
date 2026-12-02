#!/usr/bin/env python3
"""Phase 5 scorecard: a frozen-pass results.json against every PLAN-v2.md §5 target bar. Standard library only.

  python3 tools/v2_phase5_scorecard.py <results.json> [--baseline <phase0 triage.json|summary.json>]
      [--ship c16] [--device full-c16=<v2_device_bench.json> ...] [--out-dir <dir>]

Writes <out-dir>/scorecard.md and scorecard.json (default: next to results.json). Fail closed: a metric that is
missing for a required tier FAILS its gate. Studio PER and latency are gated per evaluated variant (c16/c24); every
other row reads the shipping variant (`--ship`). `--device` replaces a model's latency with the device floor run
(worst of the files given). `--baseline` fills the Tilawa v1 rc.1 Juz 1-13 cell from the Phase 0 replay.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SCHEMA = "tilawa.v2.phase5-scorecard/1"
TIERS = ("full", "lite")
VARIANTS = ("c24", "c16")

# family, metric id, label, op, (full bar, lite bar), unit, (Quran-Lab 3.1, TajweedFormer V4, Tilawa v1 rc.1), variant
# variant: None = shipping variant; "c24"/"c16" = gated on that variant's models.
ROWS = [
    ("Studio PER", "per.studio", "Studio PER (c24)", "<=", (0.008, 0.015), "%", ("1.43% – 1.70%", "0.57%", "—"), "c24"),
    ("Studio PER", "per.studio", "Studio PER (c16)", "<=", (0.011, 0.019), "%", ("—", "1.23%", "4.94% / 7.14%"), "c16"),
    ("Real phone PER", "per.phone", "Real phone PER", "<=", (0.018, 0.028), "%", ("3.65%", "1.98% (c24_l256)", "4.82% gold (10.1% phone)"), None),
    ("Real phone PER", "per.goldPhone", "Gold phone PER", "<=", (0.035, 0.035), "%", ("—", "—", "—"), None),
    ("Juz 1-13 FW", "fw5.juz", "Juz 1-13 false warnings / 5 min (450 min)", "<=", (0.15, 0.30), "", ("—", "~10× studio on phone", "(Phase 0 baseline)"), None),
    ("Stitched / lead-out FW", "fw5.stitched", "Stitched false warnings / 5 min", "<=", (0.35, 0.45), "", ("—", "—", "1.35"), None),
    ("Stitched / lead-out FW", "fw5.leadout", "Lead-out false warnings / 5 min", "<=", (0.35, 0.45), "", ("—", "—", "1.69"), None),
    ("Memorization", "mem.precision", "Memorization precision (help free+leadin)", ">=", (0.93, 0.93), "%", ("—", "—", "81.2%"), None),
    ("Memorization", "mem.recall", "Memorization recall (help free+leadin)", ">=", (0.90, 0.90), "%", ("—", "—", "87.5%"), None),
    ("Substitutions", "subs", "Held-out substitutions caught (≥ 25/30 at ≤ 2 false reds)", "subs", (25, 25), "", ("7/30 (23%)", "46% cons / 32% vowel", "18/30 (60%)"), None),
    ("Substitutions", "e1b.canonRate", "E1b canonicalization rate", "<=", (0.22, 0.22), "%", ("—", "—", "41.7%"), None),
    ("Tracker", "tracker.within5s", "Tracker correct ayah ≤ 5 s", ">=", (0.95, 0.95), "%", ("—", "—", "84.0%"), None),
    ("Tracker", "tracker.falseJumps", "Tracker false jumps", "<=", (0.005, 0.005), "%", ("—", "—", "0.0%"), None),
    ("Size & latency", "model.mb", "Model size int8 (MB)", "<=", (65, 25), "MB", ("72.7 MB", "56.5 MB", "67.8 MB / 24.7 MB"), None),
    ("Size & latency", "latency.hopMs", "Streaming hop latency c24 (ms)", "<=", (600, 600), "ms", ("620 ms", "480–620 ms", "—"), "c24"),
    ("Size & latency", "latency.hopMs", "Streaming hop latency c16 (ms)", "<=", (480, 480), "ms", ("—", "480 ms", "480 ms"), "c16"),
    ("License", "license.cleanRoom", "Clean-room MIT + CC-BY-4.0 audit", "==", (True, True), "", ("NPL-1.3", "NPL-1.3", "MIT + CC BY 4.0"), None),
]
FAMILIES = list(dict.fromkeys(r[0] for r in ROWS))


def fmt(v, unit: str) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "pass" if v else "fail"
    return {"%": f"{100 * v:.2f}%", "MB": f"{v:.1f} MB", "ms": f"{v:.0f} ms"}.get(unit, f"{v:.3f}")


def check(op: str, value, bar, metrics: dict) -> bool:
    if op == "subs":
        return (value is not None and value >= bar and metrics.get("subs.total", 0) >= 30
                and metrics.get("subs.falseReds") is not None and metrics["subs.falseReds"] <= 2)
    if op == "==":
        return value is bar
    return value <= bar if op == "<=" else value >= bar


def baseline_juz(doc: dict) -> str | None:
    summary = doc.get("summary", doc)
    rows = [r for r in summary.get("metrics", []) if r.get("suite") == "juz-1-13"]
    cells = []
    for r in sorted(rows, key=lambda r: r["tier"]):
        if r.get("fwComplete"):
            cells.append(f"{r['tier']} {r['reviewedFalseWarningsPer5min']:.2f}")
        elif r.get("warningsPer5min") is not None:
            cells.append(f"{r['tier']} ≤ {r['warningsPer5min']:.2f} (unreviewed)")
    return " / ".join(cells) or None


def model_metrics(results: dict, devices: dict[str, list[dict]]) -> dict[str, dict]:
    out = {k: dict(v) for k, v in results.get("metrics", {}).items()}
    for key, runs in devices.items():
        out.setdefault(key, {})["latency.hopMs"] = max(r["hopLatencyMs"] for r in runs)
        out[key]["latency.source"] = "device"
    return out


def score(results: dict, ship: str = "c16", baseline: dict | None = None, devices: dict | None = None) -> dict:
    metrics = model_metrics(results, devices or {})
    evaluated = {v for k in metrics for v in VARIANTS if k.endswith("-" + v)}
    rows = []
    for family, mid, label, op, bars, unit, refs, variant in ROWS:
        if variant and variant not in evaluated:
            rows.append({"family": family, "id": mid, "label": label, "variant": variant, "verdict": "NOT EVALUATED",
                         "refs": refs, "targets": dict(zip(TIERS, bars)), "actual": {}, "status": {}})
            continue
        actual, status = {}, {}
        for tier, bar in zip(TIERS, bars):
            m = metrics.get(f"{tier}-{variant or ship}", {})
            value = m.get("subs.caught") if op == "subs" else m.get(mid)
            actual[tier] = value
            status[tier] = "MISSING" if value is None else "PASS" if check(op, value, bar, m) else "FAIL"
        if op == "subs":
            for tier in TIERS:
                m = metrics.get(f"{tier}-{ship}", {})
                if actual[tier] is not None:
                    actual[tier] = f"{actual[tier]}/{m.get('subs.total', '?')}, {m.get('subs.falseReds', '?')} false reds"
        if mid == "fw5.juz" and baseline and (b := baseline_juz(baseline)):
            refs = (*refs[:2], b)
        rows.append({"family": family, "id": mid, "label": label, "variant": variant or ship, "unit": unit, "op": op,
                     "targets": dict(zip(TIERS, bars)), "refs": refs, "actual": actual, "status": status,
                     "verdict": "PASS" if all(s == "PASS" for s in status.values()) else "FAIL"})
    families = {f: "PASS" if all(r["verdict"] in ("PASS", "NOT EVALUATED") for r in rows if r["family"] == f)
                and any(r["verdict"] == "PASS" for r in rows if r["family"] == f) else "FAIL" for f in FAMILIES}
    verdict = "PASS" if all(v == "PASS" for v in families.values()) else "FAIL"
    if results.get("dryRun"):
        verdict = "DRY RUN"
    return {"schema": SCHEMA, "runId": results.get("runId"), "frozenSha": results.get("provenance", {}).get("frozenSha"),
            "ship": ship, "verdict": verdict, "families": families, "rows": rows,
            "missing": sorted({f"{t}: {r['label']}" for r in rows for t, s in r["status"].items() if s == "MISSING"})}


def markdown(card: dict) -> str:
    def target(r):
        sym = {"<=": "≤ ", ">=": "≥ ", "==": "", "subs": "≥ "}.get(r.get("op"), "")
        return [f"{sym}{fmt(r['targets'][t], r.get('unit', '')) if r.get('op') != 'subs' else str(r['targets'][t]) + '/30'}"
                for t in TIERS]
    lines = [f"# Tilawa v2 Phase 5 scorecard: {card['verdict']}", "",
             f"Run `{card['runId']}` at frozen commit `{card['frozenSha']}`; non-variant rows use `{card['ship']}`. "
             "A missing metric fails its gate.", "",
             "| Metric | Quran-Lab 3.1 | TajweedFormer V4 | Tilawa v1 rc.1 | Target full | Target lite | Actual full | Actual lite | Gate |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in card["rows"]:
        if r["verdict"] == "NOT EVALUATED":
            lines.append(f"| {r['label']} | {' | '.join(r['refs'])} | | | | | not evaluated |")
            continue
        act = [a if isinstance(a, str) else fmt(a, r["unit"]) for a in (r["actual"][t] for t in TIERS)]
        cells = [f"{a} ({r['status'][t]})" if r["status"][t] != "PASS" else a for a, t in zip(act, TIERS)]
        lines.append(f"| {r['label']} | {' | '.join(r['refs'])} | {' | '.join(target(r))} | {' | '.join(cells)} | **{r['verdict']}** |")
    lines += ["", "| Family | Gate |", "|---|---|", *(f"| {f} | {v} |" for f, v in card["families"].items())]
    if card["missing"]:
        lines += ["", "Missing (fail closed): " + "; ".join(card["missing"]) + "."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--ship", choices=VARIANTS, default="c16")
    ap.add_argument("--device", action="append", default=[], help="<tier>-<variant>=<v2_device_bench.json>")
    ap.add_argument("--out-dir", type=Path)
    a = ap.parse_args()
    devices: dict[str, list[dict]] = {}
    for d in a.device:
        key, _, path = d.partition("=")
        devices.setdefault(key, []).append(json.loads(Path(path).read_text()))
    card = score(json.loads(a.results.read_text()), a.ship,
                 json.loads(a.baseline.read_text()) if a.baseline else None, devices)
    out = a.out_dir or a.results.parent
    out.mkdir(parents=True, exist_ok=True)
    (out / "scorecard.json").write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n")
    (out / "scorecard.md").write_text(markdown(card))
    print(markdown(card))


if __name__ == "__main__":
    main()
