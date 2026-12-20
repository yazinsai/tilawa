"""Builds the web font the Quran text is set in, from DigitalKhatt V2 as Tarteel's QUL publishes it.

    uv run --with fonttools --with brotli python tools/quran_font.py <DigitalKhattV2.otf>

Source: https://qul.tarteel.ai/resources/font/digital-khatt-v2-font (embedded licence: SIL OFL 1.1).

Our text is Tanzil's Uthmani text, which the font draws correctly but for four things, fixed here in the font so that
the text itself is never changed:

- Tanzil puts a space before a pause mark, and the font only lifts a pause mark that directly follows a letter: after a
  space it fell onto the baseline. The marks' outlines move up, and their anchors with them, so marks on a letter stay
  exactly where they were and marks after a space sit above the line.
- U+06EA (11:41) and U+06EB (12:11) have no glyph. They use the font's own low and high dots (U+065C, U+06EC).
- Tanzil writes the staggered tanween (idgham, ikhfa) as a tanween and a small meem, and the meem of iqlab after a full
  tanween. The font drew both literally, so a staggered tanween looked like iqlab. It now draws them as the Madani mushaf
  prints them: the staggered tanween without a meem, and for iqlab a single vowel with the meem.
- The space is very narrow (0.10 em); it is widened.

Outlines are also converted from CFF2 to CFF, which every browser reads, without hints or subroutines (a smaller woff2).
"""

import io
import sys
from pathlib import Path

from fontTools import subset
from fontTools.cffLib.CFF2ToCFF import convertCFF2ToCFF
from fontTools.otlLib import builder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables import otTables

ROOT = Path(__file__).resolve().parent.parent
OUT = [ROOT / "web/frontend/fonts/digital-khatt-v2.woff2", ROOT / "modal/lab_web/fonts/digital-khatt-v2.woff2"]
PAUSE_MARKS = range(0x06D6, 0x06DD)
LIFT = 850
SPACE = 250
HIGH_MEEM, LOW_MEEM = 0x06E2, 0x06ED
STAGGERED = {(0x064B, LOW_MEEM): 0x08F0, (0x064C, LOW_MEEM): 0x08F1, (0x064D, HIGH_MEEM): 0x08F2}
IQLAB = {(0x064B, HIGH_MEEM): 0x064E, (0x064C, HIGH_MEEM): 0x064F, (0x064D, LOW_MEEM): 0x0650}
SAME_AS = {0x06EA: 0x065C, 0x06EB: 0x06EC}


def lift_marks(font: TTFont, marks: set[str]) -> None:
    glyphs = font.getGlyphSet()
    top = font["CFF "].cff.topDictIndex[0]
    for name in marks:
        pen = T2CharStringPen(font["hmtx"][name][0], glyphs)
        glyphs[name].draw(TransformPen(pen, (1, 0, 0, 1, 0, LIFT)))
        old = top.CharStrings[name]
        top.CharStrings[name] = pen.getCharString(old.private, old.globalSubrs)

    moved = set()  # anchors can be shared between records

    def lift(anchor) -> None:
        if anchor is not None and id(anchor) not in moved:
            moved.add(id(anchor))
            anchor.YCoordinate += LIFT

    for lookup in font["GPOS"].table.LookupList.Lookup:
        for sub in lookup.SubTable:
            sub = getattr(sub, "ExtSubTable", sub)
            kind = type(sub).__name__
            if kind in ("MarkBasePos", "MarkLigPos"):
                coverage, array = sub.MarkCoverage, sub.MarkArray
            elif kind == "MarkMarkPos":
                coverage, array = sub.Mark1Coverage, sub.Mark1Array
                for name, record in zip(sub.Mark2Coverage.glyphs, sub.Mark2Array.Mark2Record):
                    if name in marks:
                        for anchor in record.Mark2Anchor:
                            lift(anchor)
            else:
                continue
            for name, record in zip(coverage.glyphs, array.MarkRecord):
                if name in marks:
                    lift(record.MarkAnchor)


def draw_tanween(font: TTFont) -> None:
    """Adds the tanween substitutions to ccmp, which runs before the font's own shaping."""
    cmap = font.getBestCmap()
    gsub = font["GSUB"].table
    lookups = gsub.LookupList.Lookup

    def add(subtables) -> int:
        lookups.append(builder.buildLookup(subtables))
        gsub.LookupList.LookupCount = len(lookups)
        return len(lookups) - 1

    staggered = add([builder.buildLigatureSubstSubtable({tuple(cmap[c] for c in pair): cmap[to] for pair, to in STAGGERED.items()})])
    single = add([builder.buildSingleSubstSubtable({cmap[tanween]: cmap[vowel] for (tanween, _), vowel in IQLAB.items()})])
    order = font.getReverseGlyphMap()
    rules = []
    for tanween, meem in IQLAB:
        rule = otTables.ChainContextSubst()
        rule.Format = 3
        rule.BacktrackGlyphCount, rule.BacktrackCoverage = 0, []
        rule.InputGlyphCount, rule.InputCoverage = 1, [builder.buildCoverage([cmap[tanween]], order)]
        rule.LookAheadGlyphCount, rule.LookAheadCoverage = 1, [builder.buildCoverage([cmap[meem]], order)]
        record = otTables.SubstLookupRecord()
        record.SequenceIndex, record.LookupListIndex = 0, single
        rule.SubstCount, rule.SubstLookupRecord = 1, [record]
        rules.append(rule)
    iqlab = add(rules)
    for record in gsub.FeatureList.FeatureRecord:
        if record.FeatureTag == "ccmp":
            record.Feature.LookupListIndex += [staggered, iqlab]
            record.Feature.LookupCount = len(record.Feature.LookupListIndex)


def build(source: str) -> TTFont:
    font = TTFont(source)
    convertCFF2ToCFF(font)
    cmap = font.getBestCmap()
    lift_marks(font, {cmap[c] for c in PAUSE_MARKS})
    draw_tanween(font)
    font["hmtx"][cmap[0x20]] = (SPACE, 0)
    space = font["CFF "].cff.topDictIndex[0].CharStrings["space"]
    pen = T2CharStringPen(SPACE, None)
    font["CFF "].cff.topDictIndex[0].CharStrings["space"] = pen.getCharString(space.private, space.globalSubrs)
    for table in font["cmap"].tables:
        if table.isUnicode():
            for missing, like in SAME_AS.items():
                table.cmap.setdefault(missing, cmap[like])
    if "DSIG" in font:
        del font["DSIG"]  # no longer valid for the changed file
    version = font["name"].getDebugName(5)
    font["name"].setName(f"{version}; modified for Tilawa (tools/quran_font.py)", 5, 3, 1, 0x409)
    options = subset.Options(layout_features=["*"], name_IDs=["*"], hinting=False, desubroutinize=True, notdef_outline=True)
    small = subset.Subsetter(options)
    small.populate(unicodes=font.getBestCmap())
    small.subset(font)
    font.flavor = "woff2"
    return font


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    font = build(sys.argv[1])
    data = io.BytesIO()
    font.save(data)
    for out in OUT:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data.getvalue())
        print(out.relative_to(ROOT), out.stat().st_size)
