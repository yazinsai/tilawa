"""Aggregate `madd-recall-v1` scores (current vs pre-fix 9519fd27) per madd type, tier, and split.

    python3 tools/madd_recall_report.py --after .scratch/madd-recall/madd-recall-v1-dd6ad873 \
        --before .scratch/madd-recall/madd-recall-v1-9519fd27 \
        [--studio-after .scratch/pron-ff/dd6ad873] [--out report.md]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TIERS = ("lite", "full")


def _load_run(d: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, dict[str, Any]]]]:
    cases = {c["id"]: c for c in json.loads((d / "cases.json").read_text())["cases"]}
    by_tier: dict[str, dict[str, dict[str, Any]]] = {}
    for t in TIERS:
        rows: dict[str, dict[str, Any]] = {}
        for fn in (f"{t}.json", f"{t}-warmed.json"):
            p = d / fn
            if p.exists():
                for c in json.loads(p.read_text())["cases"]:
                    rows[c["id"]] = c
        if rows:
            by_tier[t] = rows
    return cases, by_tier


def _site_at(site: dict[str, Any]) -> str:
    return f"{site['surah']}:{site['ayah']}:{site['word']}"


def _has_madd_note(rec: dict[str, Any] | None, at: str, state: str = "confirmed") -> bool:
    if not rec:
        return False
    return any(n["errorClass"] == "madd_natural" and n["state"] == state and n["at"] == at for n in rec["notes"])


def _has_any_note(rec: dict[str, Any] | None, at: str, state: str = "confirmed") -> list[str]:
    if not rec:
        return []
    return [n["errorClass"] for n in rec["notes"] if n["state"] == state and n["at"] == at]


def _has_mem_err(rec: dict[str, Any] | None, at: str) -> list[str]:
    if not rec:
        return []
    return [m for m in rec.get("memorization") or [] if m.endswith(f"@{at}")]


SUBTYPE_MADD_CLASS = {
    "shortened:muttasil": "muttasil",
    "shortened:lazim": "lazim",
    "shortened:munfasil_qasr": "munfasil",
    "shortened:munfasil_dropped": "munfasil",
    "shortened:tabii_medial": "tabii",
    "shortened:tabii_final": "tabii",
    "overheld:tabii_medial": "tabii",
    "shortened:aarid": "aarid",
    "real:help_muttasil": "muttasil",
    "real:help_lazim": "lazim",
}


def _madd_measurement(rec: dict[str, Any] | None, at: str, madd_class: str | None = None) -> dict[str, Any] | None:
    if not rec:
        return None
    hits = [m for m in rec.get("madds") or [] if m["at"] == at and (madd_class is None or m.get("maddClass") == madd_class)]
    if not hits and madd_class is not None:
        return None
    return hits[0] if hits else None


def _fmt_pct(num: int, den: int) -> str:
    return f"{100.0 * num / den:.1f}%" if den else "n/a"


def score_synthetic(
    cases: dict[str, dict[str, Any]],
    res: dict[str, dict[str, Any]],
    split_filter: str | None = None,
) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "n": 0,
            "measuredErr": 0,
            "measuredCtl": 0,
            "tp": 0,
            "tpUncertain": 0,
            "fp": 0,
            "fpUncertain": 0,
            "memOnErr": 0,
            "memOnCtl": 0,
            "otherPronOnErr": Counter(),
            "errRatios": [],
            "ctlRatios": [],
            "errFrames": [],
            "ctlFrames": [],
        }
    )
    for c in cases.values():
        if c["set"] != "syn":
            continue
        if split_filter and c["split"] != split_filter:
            continue
        sub = c["subtype"]
        st = stats[sub]
        st["n"] += 1
        at = _site_at(c["site"])
        mcls = c["site"].get("maddClass") or SUBTYPE_MADD_CLASS.get(sub)
        e_rec = res.get(c["id"])
        c_rec = res.get(c["controlId"])
        em = _madd_measurement(e_rec, at, mcls)
        cm = _madd_measurement(c_rec, at, mcls)
        if em is not None:
            st["measuredErr"] += 1
            st["errRatios"].append(em["ratio"])
            st["errFrames"].append(em["frames"])
        if cm is not None:
            st["measuredCtl"] += 1
            st["ctlRatios"].append(cm["ratio"])
            st["ctlFrames"].append(cm["frames"])
        if _has_madd_note(e_rec, at, "confirmed"):
            st["tp"] += 1
        elif _has_madd_note(e_rec, at, "uncertain"):
            st["tpUncertain"] += 1
        if _has_madd_note(c_rec, at, "confirmed"):
            st["fp"] += 1
        elif _has_madd_note(c_rec, at, "uncertain"):
            st["fpUncertain"] += 1
        if _has_mem_err(e_rec, at):
            st["memOnErr"] += 1
        if _has_mem_err(c_rec, at):
            st["memOnCtl"] += 1
        for cls in _has_any_note(e_rec, at, "confirmed"):
            if cls != "madd_natural":
                st["otherPronOnErr"][cls] += 1
    return dict(sorted(stats.items()))


def control_ff_rate(cases: dict[str, dict[str, Any]], res: dict[str, dict[str, Any]], split_filter: str | None = None) -> tuple[int, int, int]:
    """Return (madd_confirmed, all_pron_confirmed, total_words) across unique unedited synthetic control passages."""
    madd_n = all_n = words = 0
    for c in cases.values():
        if c["set"] != "control":
            continue
        if split_filter and c["split"] != split_filter:
            continue
        rec = res.get(c["id"])
        if not rec:
            continue
        words += rec["words"]
        for n in rec["notes"]:
            if n["state"] == "confirmed":
                all_n += 1
                if n["errorClass"] == "madd_natural":
                    madd_n += 1
    return madd_n, all_n, words


def score_real_help(cases: dict[str, dict[str, Any]], res: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sl in ("real_help_standalone", "real_help_warmed"):
        rows = []
        for c in sorted(cases.values(), key=lambda x: x["id"]):
            if c.get("slice") != sl or c["kind"] != "error":
                continue
            at = _site_at(c["site"])
            mcls = SUBTYPE_MADD_CLASS.get(c["subtype"])
            rec = res.get(c["id"])
            m = _madd_measurement(rec, at, mcls)
            ctl = next((x for x in cases.values() if x.get("pairId") == c.get("pairId") and x["kind"] == "control"), None)
            ctl_rec = res.get(ctl["id"]) if ctl else None
            ctl_madd = any(n["errorClass"] == "madd_natural" and n["state"] == "confirmed" for n in (ctl_rec["notes"] if ctl_rec else []))
            rows.append(
                {
                    "id": c["id"],
                    "split": c["split"],
                    "subtype": c["subtype"],
                    "at": at,
                    "durationS": c["durationS"],
                    "measured": m is not None,
                    "ratio": m["ratio"] if m else None,
                    "frames": m["frames"] if m else None,
                    "caughtConfirmed": _has_madd_note(rec, at, "confirmed"),
                    "caughtUncertain": _has_madd_note(rec, at, "uncertain"),
                    "memErr": _has_mem_err(rec, at),
                    "controlMaddFlagged": ctl_madd if ctl else None,
                }
            )
        if rows:
            out[sl] = rows
    return out


def score_real_qdat(cases: dict[str, dict[str, Any]], res: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Score obadx/qdat_bench 5:109:8-15 clips against their exact human harakat counts."""
    # 5:109 words 8..15:
    # 8: قَالُوا (qalo_alif_len medial, qalo_waw_len final)
    # 9: لَا (laa_alif_len final)
    # 10: عِلْمَ
    # 11: لَنَا (separate_madd final munfasil)
    # 12: إِنَّكَ
    # 13: أَنتَ
    # 14: عَلَّامُ (allam_alif_len medial)
    # 15: ٱلْغُيُوبِ (madd_aared_len medial aarid)
    sites = [
        ("qalo_alif_len", "5:109:8", "tabii_medial"),
        ("qalo_waw_len", "5:109:8", "tabii_final"),
        ("laa_alif_len", "5:109:9", "tabii_final"),
        ("separate_madd", "5:109:11", "munfasil"),
        ("allam_alif_len", "5:109:14", "tabii_medial"),
        ("madd_aared_len", "5:109:15", "aarid"),
    ]
    by_site: dict[str, dict[int, dict[str, int]]] = {s[0]: defaultdict(lambda: {"n": 0, "measured": 0, "flagged": 0}) for s in sites}
    total = 0
    for c in cases.values():
        if c.get("slice") != "real_qdat":
            continue
        total += 1
        rec = res.get(c["id"])
        lbl = c.get("qdatMeta") or {}
        for col, at, kind in sites:
            v = lbl.get(col)
            if v is None:
                continue
            bucket = by_site[col][int(v)]
            bucket["n"] += 1
            cls = "tabii" if kind.startswith("tabii") else kind
            if _madd_measurement(rec, at, cls) is not None:
                bucket["measured"] += 1
            if _has_madd_note(rec, at, "confirmed"):
                bucket["flagged"] += 1
    return {"total": total, "bySite": {k: dict(sorted(v.items())) for k, v in by_site.items()}}


def score_real_ikhlas(cases: dict[str, dict[str, Any]], res: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out = defaultdict(lambda: {"n": 0, "errMadd": 0, "ctlMadd": 0, "errAnyPron": 0, "ctlAnyPron": 0, "errMem": 0})
    for c in cases.values():
        if c.get("slice") != "real_ikhlas" or c["kind"] != "error":
            continue
        sub = c["subtype"]
        st = out[sub]
        st["n"] += 1
        rec = res.get(c["id"])
        ctl = next((x for x in cases.values() if x.get("pairId") == c.get("pairId") and x["kind"] == "control"), None)
        crec = res.get(ctl["id"]) if ctl else None
        if rec:
            if any(n["errorClass"] == "madd_natural" and n["state"] == "confirmed" for n in rec["notes"]):
                st["errMadd"] += 1
            if any(n["state"] == "confirmed" for n in rec["notes"]):
                st["errAnyPron"] += 1
            if rec.get("memorization"):
                st["errMem"] += 1
        if crec:
            if any(n["errorClass"] == "madd_natural" and n["state"] == "confirmed" for n in crec["notes"]):
                st["ctlMadd"] += 1
            if any(n["state"] == "confirmed" for n in crec["notes"]):
                st["ctlAnyPron"] += 1
    return dict(sorted(out.items()))


def roc_auc(pos: list[float], neg: list[float], higher_is_pos: bool = False) -> float | None:
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if higher_is_pos:
                wins += (p > n) + 0.5 * (p == n)
            else:
                wins += (p < n) + 0.5 * (p == n)
    return wins / (len(pos) * len(neg))


def recoverability_table(
    cases: dict[str, dict[str, Any]],
    after_res: dict[str, dict[str, Any]],
    studio_res: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Evaluate threshold sweeps on onset-span ratios (tabii units) for rules measured by the current engine."""
    lines = []
    # Collect clean madd ratios by class from unedited controls (and studio_res if provided)
    clean_by_class: dict[str, list[float]] = defaultdict(list)
    clean_words = 0
    if studio_res is not None:
        for rec in studio_res:
            clean_words += rec["words"]
            for m in rec.get("madds") or []:
                clean_by_class[m["maddClass"]].append(m["ratio"])
    else:
        for c in cases.values():
            if c["set"] != "control":
                continue
            rec = after_res.get(c["id"])
            if not rec:
                continue
            clean_words += rec["words"]
            for m in rec.get("madds") or []:
                clean_by_class[m["maddClass"]].append(m["ratio"])

    checks = [
        ("shortened:muttasil", "muttasil", False, [1.0, 1.25, 1.5, 1.75, 2.0]),
        ("shortened:lazim", "lazim", False, [1.0, 1.25, 1.5, 2.0, 2.5]),
        ("shortened:munfasil_dropped", "munfasil", False, [0.40, 0.55, 0.70, 0.85, 1.0]),
        ("shortened:tabii_medial", "tabii", False, [0.35, 0.45, 0.55, 0.65, 0.75]),
        ("overheld:tabii_medial", "tabii", True, [2.0, 2.5, 3.0, 3.5]),
        ("shortened:aarid", "aarid", False, [0.40, 0.55, 0.70, 0.85, 1.0]),
    ]
    lines.append(f"Clean pool: {clean_words} words ({'pron-ff-v1 studio' if studio_res is not None else 'madd-recall controls'})")
    lines.append("")
    lines.append("| subtype | measured err | clean sites | AUC | threshold | recall (measured) | recall (all N) | clean FF | clean FF/1000w |")
    lines.append("|---|---|---|---|---|---|---|---|---|")

    for sub, cls, higher, thrs in checks:
        errs = [c for c in cases.values() if c["set"] == "syn" and c["subtype"] == sub]
        pos_ratios = []
        for c in errs:
            m = _madd_measurement(after_res.get(c["id"]), _site_at(c["site"]), cls)
            if m is not None:
                pos_ratios.append(m["ratio"])
        neg_ratios = clean_by_class.get(cls, [])
        auc = roc_auc(pos_ratios, neg_ratios, higher_is_pos=higher)
        auc_s = f"{auc:.3f}" if auc is not None else "n/a"
        op = ">" if higher else "<"
        for thr in thrs:
            hits = sum((r > thr) if higher else (r < thr) for r in pos_ratios)
            fps = sum((r > thr) if higher else (r < thr) for r in neg_ratios)
            ff1k = 1000.0 * fps / clean_words if clean_words else 0.0
            lines.append(
                f"| {sub} | {len(pos_ratios)}/{len(errs)} | {len(neg_ratios)} | {auc_s} | `{op} {thr:.2f}` | "
                f"{_fmt_pct(hits, len(pos_ratios))} ({hits}/{len(pos_ratios)}) | {_fmt_pct(hits, len(errs))} | {fps} | {ff1k:.2f} |"
            )
    return lines


def format_report(
    after_dir: Path,
    before_dir: Path | None = None,
    studio_after_dir: Path | None = None,
) -> str:
    cases_a, runs_a = _load_run(after_dir)
    runs_b = _load_run(before_dir)[1] if before_dir else {}
    lines: list[str] = [f"# madd-recall-v1 report", ""]

    # 1. Edit fidelity summary from cases.json
    syn = [c for c in cases_a.values() if c["set"] == "syn"]
    by_sub = defaultdict(list)
    for c in syn:
        by_sub[c["subtype"]].append(c)
    lines += [
        "## Synthetic set summary and teacher edit fidelity",
        "",
        "| subtype | pairs (prac/exam) | med orig ms | med target ms | med teacher-after ms | med ratio orig->after (tabii units) | teacher vowel flip |",
        "|---|---|---|---|---|---|---|",
    ]
    for sub, rows in sorted(by_sub.items()):
        pr = sum(r["split"] == "practice" for r in rows)
        ex = sum(r["split"] == "exam" for r in rows)
        o_ms = statistics.median(r["edit"]["teacherOrigMs"] for r in rows)
        t_ms = statistics.median(r["edit"]["targetMs"] for r in rows)
        a_ms = statistics.median(r["edit"]["teacherAfterMs"] for r in rows)
        ro = statistics.median(r["edit"]["teacherRatioOrig"] for r in rows)
        ra = statistics.median(r["edit"]["teacherRatioAfter"] for r in rows)
        flips = sum(bool(r["edit"].get("teacherVowelFlipped")) for r in rows)
        lines.append(f"| `{sub}` | {len(rows)} ({pr}/{ex}) | {o_ms:.0f} | {t_ms:.0f} | {a_ms:.0f} | {ro:.2f} -> {ra:.2f} | {flips}/{len(rows)} |")
    lines.append("")

    # 2. Per-tier synthetic recall & precision: BEFORE vs AFTER
    for tier in TIERS:
        if tier not in runs_a:
            continue
        lines += [f"## Synthetic long-context recall and precision ({tier})", ""]
        sa = score_synthetic(cases_a, runs_a[tier])
        sb = score_synthetic(cases_a, runs_b[tier]) if tier in runs_b else {}

        m_a, all_a, w_a = control_ff_rate(cases_a, runs_a[tier])
        if tier in runs_b:
            m_b, all_b, w_b = control_ff_rate(cases_a, runs_b[tier])
            lines.append(
                f"Whole-control false flags ({w_a} words): "
                f"before `madd_natural` {m_b} ({1000 * m_b / max(1, w_b):.2f}/1000w), "
                f"after `madd_natural` {m_a} ({1000 * m_a / max(1, w_a):.2f}/1000w)."
            )
        else:
            lines.append(f"Whole-control false flags ({w_a} words): after `madd_natural` {m_a} ({1000 * m_a / max(1, w_a):.2f}/1000w).")
        lines.append("")

        if sb:
            lines += [
                "| subtype | N | before TP/N (Rec) | before FP (Prec) | after Meas | after TP/N (Rec) | after FP (Prec) | after ctl->err ratio (med) | after memErr |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for sub, va in sa.items():
                vb = sb.get(sub, {"n": va["n"], "tp": 0, "fp": 0})
                prec_b = _fmt_pct(vb["tp"], vb["tp"] + vb["fp"])
                prec_a = _fmt_pct(va["tp"], va["tp"] + va["fp"])
                rc = f"{statistics.median(va['ctlRatios']):.2f}" if va["ctlRatios"] else "-"
                re_ = f"{statistics.median(va['errRatios']):.2f}" if va["errRatios"] else "-"
                lines.append(
                    f"| `{sub}` | {va['n']} | {vb['tp']}/{vb['n']} ({_fmt_pct(vb['tp'], vb['n'])}) | "
                    f"{vb['fp']} ({prec_b}) | {va['measuredErr']}/{va['n']} | "
                    f"{va['tp']}/{va['n']} ({_fmt_pct(va['tp'], va['n'])}) | {va['fp']} ({prec_a}) | "
                    f"{rc} -> {re_} | {va['memOnErr']} |"
                )
        else:
            lines += [
                "| subtype | N | Meas | TP/N (Rec) | FP (Prec) | ctl->err ratio (med) | ctl->err frames (med) | memErr |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for sub, va in sa.items():
                prec_a = _fmt_pct(va["tp"], va["tp"] + va["fp"])
                rc = f"{statistics.median(va['ctlRatios']):.2f}" if va["ctlRatios"] else "-"
                re_ = f"{statistics.median(va['errRatios']):.2f}" if va["errRatios"] else "-"
                fc = f"{statistics.median(va['ctlFrames']):.0f}" if va["ctlFrames"] else "-"
                fe_ = f"{statistics.median(va['errFrames']):.0f}" if va["errFrames"] else "-"
                lines.append(
                    f"| `{sub}` | {va['n']} | {va['measuredErr']}/{va['n']} | "
                    f"{va['tp']}/{va['n']} ({_fmt_pct(va['tp'], va['n'])}) | {va['fp']} ({prec_a}) | "
                    f"{rc} -> {re_} | {fc} -> {fe_} | {va['memOnErr']} |"
                )
        lines.append("")

        # Practice vs Exam split check (after)
        sp_p = score_synthetic(cases_a, runs_a[tier], "practice")
        sp_e = score_synthetic(cases_a, runs_a[tier], "exam")
        lines += [
            f"### Practice vs Exam split ({tier}, after)",
            "",
            "| subtype | practice TP/N (FP) | exam TP/N (FP) |",
            "|---|---|---|",
        ]
        for sub in sa:
            vp, ve = sp_p.get(sub), sp_e.get(sub)
            ps = f"{vp['tp']}/{vp['n']} ({vp['fp']})" if vp else "-"
            es = f"{ve['tp']}/{ve['n']} ({ve['fp']})" if ve else "-"
            lines.append(f"| `{sub}` | {ps} | {es} |")
        lines.append("")

    # 3. Real learner slices
    for tier in TIERS:
        if tier not in runs_a:
            continue
        rh_a = score_real_help(cases_a, runs_a[tier])
        rh_b = score_real_help(cases_a, runs_b[tier]) if tier in runs_b else {}
        if rh_a:
            lines += [f"## Real /help/v1 learner madd clips ({tier})", ""]
            for sl, rows in rh_a.items():
                bmap = {r["id"]: r for r in rh_b.get(sl, [])}
                lines += [
                    f"### {sl}",
                    "",
                    "| id | split | subtype | dur s | before caught (ctl) | after meas | after ratio | after caught (ctl) | memErr |",
                    "|---|---|---|---|---|---|---|---|---|",
                ]
                for r in rows:
                    br = bmap.get(r["id"])
                    bc = f"{int(br['caughtConfirmed'])} ({int(bool(br['controlMaddFlagged'])) if br['controlMaddFlagged'] is not None else '-'})" if br else "-"
                    ac = f"{int(r['caughtConfirmed'])} ({int(bool(r['controlMaddFlagged'])) if r['controlMaddFlagged'] is not None else '-'})"
                    rt = f"{r['ratio']:.2f}" if r["ratio"] is not None else "-"
                    lines.append(
                        f"| `{r['id']}` | {r['split']} | `{r['subtype']}` | {r['durationS']:.1f} | {bc} | {int(r['measured'])} | {rt} | {ac} | {len(r['memErr'])} |"
                    )
                lines.append("")

        rq_a = score_real_qdat(cases_a, runs_a[tier])
        if rq_a["total"]:
            rq_b = score_real_qdat(cases_a, runs_b[tier]) if tier in runs_b else None
            lines += [f"## Real obadx/qdat_bench 5:109:8-15 ({tier}, N={rq_a['total']})", ""]
            lines += ["| site | human harakat | N | before flagged | after measured | after flagged |", "|---|---|---|---|---|---|"]
            for col, buckets in rq_a["bySite"].items():
                bb = rq_b["bySite"].get(col, {}) if rq_b else {}
                for hval, b in buckets.items():
                    bf = bb.get(hval, {}).get("flagged", "-") if rq_b else "-"
                    lines.append(f"| `{col}` | {hval} | {b['n']} | {bf} | {b['measured']} | {b['flagged']} |")
            lines.append("")

        ri_a = score_real_ikhlas(cases_a, runs_a[tier])
        if ri_a:
            ri_b = score_real_ikhlas(cases_a, runs_b[tier]) if tier in runs_b else {}
            lines += [f"## Real Mendeley Al-Ikhlas madd clips ({tier})", ""]
            lines += ["| subtype | N | before err/ctl madd | after err/ctl madd | after err/ctl anyPron | after err memErr |", "|---|---|---|---|---|---|"]
            for sub, va in ri_a.items():
                vb = ri_b.get(sub)
                bs = f"{vb['errMadd']}/{vb['ctlMadd']}" if vb else "-"
                lines.append(f"| `{sub}` | {va['n']} | {bs} | {va['errMadd']}/{va['ctlMadd']} | {va['errAnyPron']}/{va['ctlAnyPron']} | {va['errMem']} |")
            lines.append("")

    # 4. Recoverability analysis on measured onset-span ratios (after)
    for tier in TIERS:
        if tier not in runs_a:
            continue
        studio_cases = None
        if studio_after_dir and (studio_after_dir / f"{tier}.json").exists():
            sc_meta = {c["id"]: c for c in json.loads((studio_after_dir / "cases.json").read_text())["cases"]}
            studio_cases = [
                c
                for c in json.loads((studio_after_dir / f"{tier}.json").read_text())["cases"]
                if sc_meta.get(c["id"], {}).get("set") == "studio" and sc_meta[c["id"]].get("split") in ("practice", "exam")
            ]
        lines += [f"## Recoverability sweep on onset-span ratios ({tier})", ""]
        lines += recoverability_table(cases_a, runs_a[tier], studio_cases)
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--before", type=Path)
    ap.add_argument("--studio-after", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    text = format_report(a.after, a.before, a.studio_after)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
