"""Aggregate a `pron-ff-v1` score (modal/pron_ff.py) into false flags per 1000 words and madd recall, per tier.

    python3 tools/pron_ff_report.py .scratch/pron-ff/<sha> [--base .scratch/pron-ff/<base-sha>]

Studio cases: every pronunciation note is a false flag (held-out professional reciters). Counted per 1000 words by class
and state, for the held-out practice and exam reciters and for named clips apart. Recall cases: a confirmed
`madd_natural` on the edited word is a catch on an error clip and a false flag on its control.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

TIERS = ("lite", "full")
GROUPS = ("practice", "exam", "named")


def load(d: Path) -> dict:
    cases = {c["id"]: c for c in json.loads((d / "cases.json").read_text())["cases"]}
    return {t: (json.loads((d / f"{t}.json").read_text()), cases) for t in TIERS if (d / f"{t}.json").exists()}


def studio(rep: dict, cases: dict, group: str) -> tuple[int, Counter]:
    rows = [c for c in rep["cases"] if cases[c["id"]]["set"] == "studio" and cases[c["id"]]["split"] == group]
    n = Counter()
    for c in rows:
        for note in c["notes"]:
            n[(note["errorClass"], note["state"])] += 1
    return sum(c["words"] for c in rows), n


def recall(rep: dict, cases: dict) -> dict:
    out = defaultdict(lambda: {"errors": 0, "caught": 0, "controls": 0, "falseOnControl": 0})
    for c in rep["cases"]:
        meta = cases[c["id"]]
        if meta["set"] != "recall":
            continue
        s = meta["site"]
        hit = any(n["errorClass"] == "madd_natural" and n["state"] == "confirmed" and n["at"] == f"{s['surah']}:{s['ayah']}:{s['word']}" for n in c["notes"])
        r = out[meta["subtype"]]
        if meta["kind"] == "error":
            r["errors"] += 1
            r["caught"] += hit
        else:
            r["controls"] += 1
            r["falseOnControl"] += hit
    return dict(sorted(out.items()))


def table(runs: dict, label: str) -> list[str]:
    lines = [f"## {label}", ""]
    for g in GROUPS:
        per = {t: studio(*runs[t], g) for t in runs}
        if not any(w for w, _ in per.values()):
            continue
        classes = sorted({k for _, n in per.values() for k in n})
        lines += [f"### studio {g}: " + ", ".join(f"{t} {w} words" for t, (w, _) in per.items()), "",
                  "| class | state | " + " | ".join(f"{t} n | {t} /1000w" for t in per) + " |", "|---|---|" + "---|---|" * len(per)]
        for k in classes:
            lines.append(f"| {k[0]} | {k[1]} | " + " | ".join(f"{n[k]} | {1000 * n[k] / w:.2f}" for w, n in per.values()) + " |")
        for st in ("confirmed", "uncertain"):
            lines.append(f"| **all** | {st} | " + " | ".join(
                f"{sum(v for k, v in n.items() if k[1] == st)} | {1000 * sum(v for k, v in n.items() if k[1] == st) / w:.2f}" for w, n in per.values()) + " |")
        lines.append("")
    for t in runs:
        r = recall(*runs[t])
        if not r:
            continue
        tot = {k: sum(v[k] for v in r.values()) for k in ("errors", "caught", "controls", "falseOnControl")}
        lines += [f"### madd recall ({t}): {tot['caught']}/{tot['errors']} caught, {tot['falseOnControl']}/{tot['controls']} controls flagged", "",
                  "| subtype | caught | controls flagged |", "|---|---|---|"]
        lines += [f"| {k} | {v['caught']}/{v['errors']} | {v['falseOnControl']}/{v['controls']} |" for k, v in r.items()]
        lines.append("")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--base", type=Path)
    a = ap.parse_args()
    out = []
    if a.base:
        out += table(load(a.base), f"before ({a.base.name})")
    out += table(load(a.run), f"{'after' if a.base else 'run'} ({a.run.name})")
    print("\n".join(out))


if __name__ == "__main__":
    main()
