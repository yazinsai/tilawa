"""Unit tests for clean-room `tilawa-hafs-v6` inventory, `build_ref_v6.py`, and `v6_arabic_g2p.py`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v6_arabic_g2p import g2p_v6  # noqa: E402
from v6_inventory import INVENTORY_40, INVENTORY_45, V6Inventory  # noqa: E402

ASSETS = Path(__file__).resolve().parent.parent / "packages/core/assets"


@pytest.mark.parametrize("inv,expected_size", [(INVENTORY_40, 40), (INVENTORY_45, 45)])
def test_inventory_invariants_and_utf16_single_code_unit(inv: V6Inventory, expected_size: int):
    assert inv.size == expected_size
    assert len(inv.compact_tokens) == expected_size - 1
    assert "|" not in inv.compact_tokens
    assert inv.code_to_id["ء"] == 1  # ID 1 is hamza, never a boundary token!

    # Round-trip encode/decode across every non-blank token ID.
    all_ids = list(range(1, inv.size))
    encoded_str = inv.decode(all_ids)
    assert len(encoded_str) == expected_size - 1
    assert inv.encode(encoded_str) == all_ids

    # Verify UTF-16 code unit length === 1 in Node.js (prevents JS surrogate-pair indexing bugs).
    js_check = (
        f"const s = {json.dumps(inv.compact_tokens)};"
        f"if (s.length !== {expected_size - 1}) process.exit(2);"
        f"for (let i = 0; i < s.length; i++) if (s.codePointAt(i) > 0xFFFF) process.exit(3);"
    )
    p = subprocess.run(["node", "-e", js_check], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_g2p_v6_msa_and_supervision_masks():
    res = g2p_v6("إِنَّ النَّاسَ فِي خَيْرٍ")
    assert "|" not in res.compact
    assert len(res.ids) == len(res.compact) == len(res.gem)
    assert all(1 <= i < 40 for i in res.ids)
    assert res.supervise_gem is True
    assert res.supervise_nasal is False
    assert res.supervise_madd is False
    assert res.supervise_qalqalah is False
    assert any(g == 1 for g in res.gem)  # shadda on نّ
    # Word spans must tile the compact string cleanly.
    assert res.word_spans[0][0] == 0
    assert res.word_spans[-1][1] == len(res.compact)


@pytest.mark.parametrize("variant,size", [("45", 45), ("40", 40)])
def test_built_ref_v6_assets(variant: str, size: int):
    path = ASSETS / f"ref-v6-{variant}.json"
    if not path.is_file():
        pytest.skip(f"{path} not built yet")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["version"] == f"ref-v6-{variant}"
    assert doc["inventory"]["id"] == f"tilawa-hafs-v6-{variant}"
    assert doc["inventory"]["size"] == size
    assert doc["capabilities"]["boundaryToken"] is False
    assert doc["capabilities"]["legalVariants"] is True
    assert doc["capabilities"]["prosodyHolds"] is True
    assert "tanzil.net" in doc["source"].lower()
    assert len(doc["ayahs"]) == 6236

    by_sa = {(a["s"], a["a"]): a for a in doc["ayahs"]}

    # 1:1 Basmala: heavy/light lam & raa check, zero '|' in p.
    a11 = by_sa[(1, 1)]
    assert "|" not in a11["p"]
    assert "ل" in a11["p"]  # light lam in بِسْمِ ٱللَّهِ (after kasra)
    assert "ʀ" in a11["p"]  # heavy raa in ٱلرَّحْمَـٰنِ

    # 112:1 قُلْ هُوَ ٱللَّهُ أَحَدٌ: heavy lam in ٱللَّهُ (after fatha), kubra qalqalah on final د.
    a1121 = by_sa[(112, 1)]
    assert "ɫ" in a1121["p"]
    if variant == "45":
        assert a1121["p"].endswith("D")  # qalqalah daal at waqf!
        assert a1121["we"].endswith("دuن") or a1121["we"].endswith("دu") or "د" in a1121["we"]
    else:
        assert a1121["p"].endswith("د")
        assert a1121["holds"]["qalqalah_ctx"].endswith("2")

    # 108:1 إِنَّآ أَعْطَيْنَـٰكَ ٱلْكَوْثَرَ: overlapping gem=1 AND nasal=1 on mushaddad نّ!
    a1081 = by_sa[(108, 1)]
    has_overlap = any(g == "1" and n == "1" for g, n in zip(a1081["holds"]["gem"], a1081["holds"]["nasal"]))
    assert has_overlap, "Mushaddad noon must carry simultaneous gem=1 and nasal=1!"

    # Vocative يَـٰٓ at 2:179:5 must be munfasil (2), not muttasil (3).
    a2179 = by_sa[(2, 179)]
    w4_s, w4_e = a2179["o"][4], a2179["o"][5]
    assert "3" not in a2179["holds"]["madd"][w4_s:w4_e]
    assert "2" in a2179["holds"]["madd"][w4_s:w4_e]

    # Meem mukhfah (ɱ) appears in 105:4 تَرْمِيهِم بِحِجَارَةٍ.
    a1054 = by_sa[(105, 4)]
    assert "ɱ" in a1054["p"]
