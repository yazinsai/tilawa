"""Losslessly pack `ref-v6-45.json` (~8.29 MB) into dictionary-indexed form (~1.5 MB).

Preserves every verbatim Tanzil word, phoneme, hold tag, waqf/iso/wasl variant,
and copyright notice with 100% exact round-trip equivalence in `loadReferenceIndex()`.

Usage:
    python3 tools/pack_ref_v6.py packages/core/assets/ref-v6-45.json packages/tilawa-core/assets/ref-v6-45.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def _trim_zeros(s: str) -> str:
    return "" if not s or set(s) == {"0"} else s


def pack_ref_v6(doc: dict[str, Any]) -> dict[str, Any]:
    if "dict" in doc and "packedAyahs" in doc:
        return doc
    word_dict: list[list[Any]] = []
    index_of: dict[str, int] = {}
    packed_ayahs: list[list[Any]] = []

    for ayah in doc["ayahs"]:
        w_list = ayah["w"]
        p = ayah["p"]
        o = ayah["o"]
        holds = ayah["holds"]
        waqf_all = ayah["waqf"]
        iso_all = ayah["iso"]
        wm_all = ayah.get("wm") or [0] * len(w_list)
        w_indices: list[int] = []

        for i, w_text in enumerate(w_list):
            o_start = o[i]
            o_end = o[i + 1] if i + 1 < len(o) else len(p)
            seg = p[o_start:o_end]
            gem = _trim_zeros(holds["gem"][o_start:o_end])
            nasal = _trim_zeros(holds["nasal"][o_start:o_end])
            madd = _trim_zeros(holds["madd"][o_start:o_end])
            qalq = _trim_zeros(holds["qalqalah_ctx"][o_start:o_end])
            taf = _trim_zeros(holds["tafkheem_ctx"][o_start:o_end])
            wq = waqf_all[i]
            iso = iso_all[i]
            wm = int(wm_all[i])

            # Compact per-word record:
            # [w, p, gem, nasal, madd, qalq, taf, waqf_or_0, iso_or_0_or_1, wm]
            # waqf_or_0: 0 means [p]
            # iso_or_0_or_1: 0 means same as waqf; 1 means [p]
            wq_enc: Any = 0 if wq == [seg] else wq
            if iso == wq:
                iso_enc: Any = 0
            elif iso == [seg]:
                iso_enc = 1
            else:
                iso_enc = iso

            rec: list[Any] = [w_text, seg, gem, nasal, madd, qalq, taf, wq_enc, iso_enc, wm]
            # Trim trailing default zeros/empty strings for smaller JSON
            while len(rec) > 2 and rec[-1] in ("", 0):
                rec.pop()

            key = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
            idx = index_of.get(key)
            if idx is None:
                idx = len(word_dict)
                index_of[key] = idx
                word_dict.append(rec)
            w_indices.append(idx)

        last_seg = p[o[-1]:] if o else ""
        we = ayah.get("we") or ""
        row: list[Any] = [ayah["s"], ayah["a"], w_indices]
        if we and we != last_seg:
            row.append(we)
        packed_ayahs.append(row)

    out: dict[str, Any] = {}
    for k, v in doc.items():
        if k == "ayahs":
            continue
        out[k] = v
    out["dict"] = word_dict
    out["packedAyahs"] = packed_ayahs
    return out


def unpack_ref_v6(doc: dict[str, Any]) -> dict[str, Any]:
    if "ayahs" in doc and "packedAyahs" not in doc:
        return doc
    word_dict = doc["dict"]
    ayahs: list[dict[str, Any]] = []
    for row in doc["packedAyahs"]:
        s, a, w_indices = row[0], row[1], row[2]
        we_override = row[3] if len(row) > 3 else ""
        w_list: list[str] = []
        p_parts: list[str] = []
        o: list[int] = []
        h_gem: list[str] = []
        h_nasal: list[str] = []
        h_madd: list[str] = []
        h_qalq: list[str] = []
        h_taf: list[str] = []
        waqf_all: list[list[str]] = []
        iso_all: list[list[str]] = []
        wm_all: list[int] = []
        off = 0
        last_seg = ""
        for idx in w_indices:
            rec = word_dict[idx]
            w_text = rec[0]
            seg = rec[1]
            n = len(seg)
            z = "0" * n
            gem = (rec[2] if len(rec) > 2 and rec[2] else z)
            nasal = (rec[3] if len(rec) > 3 and rec[3] else z)
            madd = (rec[4] if len(rec) > 4 and rec[4] else z)
            qalq = (rec[5] if len(rec) > 5 and rec[5] else z)
            taf = (rec[6] if len(rec) > 6 and rec[6] else z)
            wq_enc = rec[7] if len(rec) > 7 else 0
            iso_enc = rec[8] if len(rec) > 8 else 0
            wm = int(rec[9]) if len(rec) > 9 else 0

            wq = [seg] if wq_enc == 0 else wq_enc
            iso = wq if iso_enc == 0 else ([seg] if iso_enc == 1 else iso_enc)

            w_list.append(w_text)
            o.append(off)
            off += n
            p_parts.append(seg)
            h_gem.append(gem)
            h_nasal.append(nasal)
            h_madd.append(madd)
            h_qalq.append(qalq)
            h_taf.append(taf)
            waqf_all.append(wq)
            iso_all.append(iso)
            wm_all.append(wm)
            last_seg = seg

        ayahs.append({
            "s": s,
            "a": a,
            "w": w_list,
            "p": "".join(p_parts),
            "o": o,
            "holds": {
                "gem": "".join(h_gem),
                "nasal": "".join(h_nasal),
                "madd": "".join(h_madd),
                "qalqalah_ctx": "".join(h_qalq),
                "tafkheem_ctx": "".join(h_taf),
            },
            "waqf": waqf_all,
            "wm": wm_all,
            "iso": iso_all,
            "we": we_override or last_seg,
        })

    out: dict[str, Any] = {}
    for k, v in doc.items():
        if k in ("dict", "packedAyahs"):
            continue
        out[k] = v
    out["ayahs"] = ayahs
    return out


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: pack_ref_v6.py <input.json> <output.json>")
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    orig = json.loads(src.read_text(encoding="utf-8"))
    packed = pack_ref_v6(orig)

    # Fail-closed exact round-trip verification before writing!
    roundtripped = unpack_ref_v6(packed)
    assert len(roundtripped["ayahs"]) == len(orig["ayahs"]), "ayah count mismatch"
    for i, (a, b) in enumerate(zip(orig["ayahs"], roundtripped["ayahs"])):
        for k in ("s", "a", "w", "p", "o", "holds", "waqf", "wm", "iso"):
            assert a[k] == b[k], f"mismatch at ayah {i} ({a['s']}:{a['a']}) field {k}"
        orig_we = a.get("we") or ""
        last_seg = a["p"][a["o"][-1]:] if a["o"] else ""
        norm_orig_we = orig_we if (orig_we and orig_we != last_seg) else last_seg
        assert b["we"] == norm_orig_we, f"mismatch at ayah {i} we: {orig_we!r} vs {b['we']!r}"

    raw = json.dumps(packed, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    dst.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"Packed {src.stat().st_size:,} B -> {len(raw):,} B ({100.0 * (1 - len(raw)/src.stat().st_size):.1f}% smaller), dict={len(packed['dict'])}, sha256={sha}")


if __name__ == "__main__":
    main()
