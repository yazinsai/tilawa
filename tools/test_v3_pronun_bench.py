# /// script
# requires-python = ">=3.12"
# dependencies = ["pytest"]
# ///
"""Deterministic tests for `pronun-bench-v3` (tools/v3_pronun_bench.py + modal/v3_pronun_bench_prep.py).

    uv run --python 3.12 --with pytest pytest tools/test_v3_pronun_bench.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import wave

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "modal"))
import v3_pronun_bench as pb  # noqa: E402
import v3_pronun_bench_prep as prep  # noqa: E402

Category = pb.Category


@pytest.fixture(scope="module")
def bl() -> dict:
    return json.loads(pb.BLOCKLIST.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def ref() -> prep.Ref:
    return prep.Ref(json.loads((ROOT / "packages/core/assets/ref-v3.json").read_text(encoding="utf-8")))


def lab_reader(bl: dict, split: str) -> str:
    return f"lab:{next(r['readId'] for r in bl['namedReciters']['labV1'] if r['split'] == split)}"


def row(**kw) -> dict:
    base = {
        "id": "dev-mk.e", "split": "dev", "category": "makharij", "subtype": "ق>ك", "kind": "error", "pairId": "dev-mk",
        "source": "lab-practice", "origin": "synthetic", "upstream": prep.UPSTREAM["lab"], "speaker": "lab:0",
        "clipId": "lab:sess-p1.phone", "audio": "audio/x.wav", "durationS": 30.0, "canonical": "قaلa", "asSaid": "كaلa",
    }
    base |= kw
    base.setdefault("sha256", hashlib.sha256(base["id"].encode()).hexdigest())
    return base


def bench(bl: dict) -> list[dict]:
    """A valid two-split bench: one paired makharij case per split."""
    dev, ev = lab_reader(bl, "practice"), lab_reader(bl, "exam")
    return [
        row(speaker=dev),
        row(id="dev-mk.c", kind="control", asSaid="قaلa", speaker=dev),
        row(id="ev-mk.e", split="eval", pairId="ev-mk", source="lab-exam", speaker=ev, clipId="lab:sess-e1.phone"),
        row(id="ev-mk.c", split="eval", pairId="ev-mk", source="lab-exam", kind="control", asSaid="قaلa", speaker=ev,
            clipId="lab:sess-e1.phone"),
    ]


def check(rows: list[dict], bl: dict, **kw) -> list[str]:
    return pb.validate([pb.parse_case(r) for r in rows], bl, **kw)


# --- registry -----------------------------------------------------------------------------------------------------

def test_registry_has_seven_categories_and_the_post_pause_slice() -> None:
    assert [str(c) for c in Category] == [
        "makharij", "harakat", "shadda", "madd", "ghunna", "tafkheem", "qalqalah", "post_pause_onset"]
    assert set(pb.SUBTYPES) == set(Category)
    assert len(pb.CONFUSION_GROUPS) == 14
    assert {"ق>ك", "ك>ق", "ث>ت", "ت>ث", "ظ>ذ", "ن>م"} <= pb.MAKHARIJ_PAIRS
    assert "س>ت" not in pb.MAKHARIJ_PAIRS  # ث↔س/ت does not make س↔ت a pair
    assert {f"shortened:{c}" for c in ("tabii", "munfasil", "muttasil", "lazim", "aarid")} <= pb.SUBTYPES[Category.MADD]


def test_parse_rejects_unknown_category() -> None:
    with pytest.raises(ValueError, match="unknown category"):
        pb.parse_case(row(category="tajweed"))


# --- firewall -----------------------------------------------------------------------------------------------------

def test_valid_bench_passes(bl: dict) -> None:
    assert check(bench(bl), bl) == []


def test_extra_unpaired_controls_are_allowed(bl: dict) -> None:
    extra = row(id="dev-x.c", kind="control", pairId=None, asSaid="قaلa", speaker=lab_reader(bl, "practice"))
    assert check([*bench(bl), extra], bl) == []


@pytest.mark.parametrize("upstream", ["IqraEval/QuranMB.v2", "Quran-Lab/tajweedformer-v4", "QCRI/QASR",
                                      "MohamedRashad/SADA22", "Muno459/x", "QUD-Technologies/quranic-universal-ayahs"])
def test_license_firewall_rejects_forbidden_upstreams(bl: dict, upstream: str) -> None:
    rows = bench(bl)
    rows[0]["upstream"] = upstream
    assert any("license firewall" in e for e in check(rows, bl))


def test_unregistered_source_and_wrong_split_source_are_rejected(bl: dict) -> None:
    rows = bench(bl)
    rows[0]["source"] = "quranmb"
    rows[2]["source"] = "lab-practice"
    errs = check(rows, bl)
    assert any("unregistered source" in e for e in errs)
    assert any("belongs to dev, not eval" in e for e in errs)


def test_dev_using_a_frozen_exam_reciter_is_rejected(bl: dict) -> None:
    rows = bench(bl)
    rows[0]["speaker"] = rows[1]["speaker"] = lab_reader(bl, "exam")
    assert any("frozen bench-v2 holdout" in e for e in check(rows, bl))


def test_dev_using_a_help_eval_speaker_is_rejected(bl: dict) -> None:
    sp = f"help:{bl['helpV1Eval']['speakersAll'][0]}"
    rows = [row(source="help-dev", upstream=prep.UPSTREAM["help"], speaker=sp, clipId="help:c1", origin="real",
                category="shadda", subtype="dropped", asSaid=None),
            row(id="dev-mk.c", kind="control", source="help-dev", upstream=prep.UPSTREAM["help"], speaker=sp,
                clipId="help:c2", origin="real", category="shadda", subtype=pb.LEARNER)]
    assert any("frozen bench-v2 holdout" in e for e in check(rows, bl))


def test_eval_case_outside_the_blocklist_is_rejected(bl: dict) -> None:
    rows = bench(bl)
    rows[2]["speaker"] = rows[3]["speaker"] = "lab:999999"
    assert any("not covered by the bench-v2 blocklist" in e for e in check(rows, bl))


@pytest.mark.parametrize("field", ["speaker", "clipId", "sha256"])
def test_identity_shared_between_dev_and_eval_is_rejected(bl: dict, field: str) -> None:
    rows = bench(bl)
    if field == "speaker":  # sharing a reciter: the dev pair borrows the exam reader (also a frozen leak)
        rows[0]["speaker"] = rows[2]["speaker"]
    else:
        rows[0][field] = rows[2][field]
    assert any(f"{'clip_id' if field == 'clipId' else field} shared by dev and eval" in e for e in check(rows, bl))


def test_overlap_with_a_training_split_is_rejected(bl: dict) -> None:
    rows = bench(bl)
    errs = check(rows, bl, train_ids={"speakers": [], "clipIds": ["lab:sess-e1.phone"], "sha256": [rows[0]["sha256"]]})
    assert sum("in a training split" in e for e in errs) == 3


def test_pairing_rules(bl: dict) -> None:
    rows = bench(bl)
    assert any("without a paired control" in e for e in check([{**rows[0], "pairId": None}, *rows[1:]], bl))
    assert any("needs one error and one control" in e for e in check([rows[0], *rows[2:]], bl))
    mismatched = [*rows[:1], {**rows[1], "category": "harakat", "subtype": "drop:a"}, *rows[2:]]
    assert any("needs one error and one control" in e for e in check(mismatched, bl))


def test_subtype_identity_and_audio_rules(bl: dict) -> None:
    rows = bench(bl)
    rows[0]["subtype"] = "ق>ج"
    rows[2]["asSaid"] = rows[2]["canonical"]
    rows[3]["sha256"] = None
    errs = check(rows, bl)
    assert any("not registered for makharij" in e for e in errs)
    assert any("error but as-said equals canonical" in e for e in errs)
    assert any("missing audio/sha256/durationS" in e for e in errs)


def test_plan_mode_skips_audio_and_identity(bl: dict) -> None:
    rows = [{**r, "speaker": None, "clipId": None, "audio": None, "sha256": None, "durationS": 0} for r in bench(bl)]
    assert check(rows, bl, plan=True) == []
    assert check(rows, bl) != []


# --- metrics ------------------------------------------------------------------------------------------------------

def test_edit_distance_and_auc() -> None:
    assert pb.edit_distance("قaلa", "كaلa") == 1
    assert pb.edit_distance("", "abc") == 3
    assert pb.auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert pb.auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert pb.auc([1, 0], [0.5, 0.5]) == 0.5
    assert pb.auc([1, 1, 0, 0], [0.9, 0.3, 0.5, 0.1]) == 0.75
    assert pb.auc([1, 1], [0.9, 0.3]) is None


def test_detection_math() -> None:
    cases = [pb.parse_case(row(id=f"e{i}", pairId=f"p{i}")) for i in range(4)]
    cases += [pb.parse_case(row(id=f"c{i}", kind="control", pairId=None)) for i in range(2)]  # 2 x 30 s = 1 min
    m = pb.detection(cases, {"e0", "e1", "e2", "c0"})
    assert (m["tp"], m["fn"], m["fp"]) == (3, 1, 1)
    assert m["precision"] == 0.75 and m["recall"] == 0.75 and m["f1"] == 0.75
    assert m["specificity"] == 0.5
    assert m["fw5"] == 5.0  # 1 false flag in 1 control minute
    empty = pb.detection([], set())
    assert empty["precision"] is None and empty["fw5"] is None


def all_category_cases() -> list[pb.Case]:
    sub = {c: sorted(pb.SUBTYPES[c])[0] for c in Category}
    out = []
    for c in Category:
        said = "كaلa" if c in pb.IDENTITY else "قaلa"
        out += [pb.parse_case(row(id=f"{c}.e", pairId=str(c), category=str(c), subtype=sub[c], asSaid=said)),
                pb.parse_case(row(id=f"{c}.c", pairId=str(c), category=str(c), subtype=sub[c], kind="control",
                                  asSaid="قaلa"))]
    return out


def events(flags: dict[str, list[str]]) -> dict:
    return {"schema": pb.PREDICTIONS_SCHEMA, "mode": "events", "items": {k: {"flags": v} for k, v in flags.items()}}


@pytest.mark.parametrize("cat", list(Category))
def test_events_scoring_covers_every_slice(cat: Category) -> None:
    cases = all_category_cases()
    flags = {c.id: [str(c.category)] if c.kind == "error" else [] for c in cases}
    flags[f"{cat}.c"] = [str(cat)]  # one false flag on this slice's clean control
    rep = pb.score(cases, events(flags))
    m = rep["categories"][str(cat)]
    assert (m["tp"], m["fp"], m["recall"], m["precision"], m["specificity"]) == (1, 1, 1.0, 0.5, 0.0)
    assert m["fw5"] == 10.0  # 1 flag in 0.5 control minutes
    others = [rep["categories"][str(c)] for c in Category if c != cat]
    assert all(o["precision"] == 1.0 and o["fw5"] == 0.0 for o in others)
    assert rep["overall"]["fp"] == 1


def test_release_gates_pass_clean_and_fail_closed() -> None:
    cases = all_category_cases()
    perfect = {c.id: [str(c.category)] if c.kind == "error" else [] for c in cases}
    rep = pb.score(cases, events(perfect))
    assert rep["gates"]["set"] == "release" and rep["gates"]["pass"]
    assert len(rep["gates"]["rows"]) == 16  # 2 x 3 identity + 5 x 2 tajweed; post-pause is report-only

    no_madd = [c for c in cases if c.category != Category.MADD]
    rep = pb.score(no_madd, events({c.id: perfect[c.id] for c in no_madd}))
    failed = [r["gate"] for r in rep["gates"]["rows"] if not r["pass"]]
    assert failed == ["madd.precision >= 0.88", "madd.recall >= 0.8"]  # missing metric fails closed


def test_score_rejects_missing_predictions_and_unknown_flags() -> None:
    cases = all_category_cases()
    with pytest.raises(ValueError, match="no prediction"):
        pb.score(cases, events({}))
    with pytest.raises(ValueError, match="unknown flag"):
        pb.score(cases, events({c.id: ["wrong_word"] for c in cases}))
    with pytest.raises(ValueError, match="schema"):
        pb.score(cases, {"mode": "events", "items": {}})


def test_raw_scoring_per_honesty_and_head_auc() -> None:
    cases = all_category_cases()
    items = {}
    for c in cases:
        honest = c.kind == "error" and c.category != Category.HARAKAT  # harakat's inter1 canonicalizes
        items[c.id] = {"phones": c.as_said if c.category != Category.MAKHARIJ else "قaلa",
                       "inter1": c.as_said if honest else c.canonical,
                       "heads": {h: (0.9 if c.kind == "error" else 0.1) for h in pb.HEADS.values()}}
    rep = pb.score(cases, {"schema": pb.PREDICTIONS_SCHEMA, "mode": "raw", "items": items})
    mk, hk = rep["categories"]["makharij"], rep["categories"]["harakat"]
    assert mk["per"] == 1 / 8  # one substitution over two 4-phone clips
    assert mk["inter1Honesty"] == 1.0 and hk["inter1Honesty"] == 0.0
    assert rep["overall"]["inter1Honesty"] == 0.5
    for cat, head in pb.HEADS.items():
        m = rep["categories"][str(cat)]
        assert (m["head"], m["auc"], m["headF1"]) == (head, 1.0, 1.0)
    rows = {r["gate"]: r["pass"] for r in rep["gates"]["rows"]}
    assert rep["gates"]["set"] == "checkpoint1"
    assert rows == {"overall.inter1Honesty >= 0.97": False, "shadda.auc > 0.9": True, "tafkheem.auc > 0.9": True,
                    "ghunna.auc > 0.9": True, "qalqalah.auc > 0.9": True}


# --- prep: synthetic plan and source adapters ---------------------------------------------------------------------

def test_word_sites_cover_each_synthetic_category(ref: prep.Ref) -> None:
    found = set()
    for s, a in [(1, 1), (1, 7), (2, 2), (2, 3), (112, 1), (113, 1)]:
        for w in range(1, ref.words(s, a) + 1):
            ph, aux = ref.word(s, a, w)
            for i, cat, sub, said in prep.word_sites(ph, aux, ref.consonants):
                assert sub in pb.SUBTYPES[cat]
                assert (said != ph) == (cat in (Category.MAKHARIJ, Category.HARAKAT))
                assert prep.no_runs(said)
                found.add(cat)
    assert found == set(Category) - {Category.POST_PAUSE_ONSET}


def test_plan_is_deterministic_paired_and_firewall_clean(ref: prep.Ref, bl: dict) -> None:
    pools = {"dev": {(1, a) for a in range(1, 8)} | {(2, a) for a in range(1, 30)},
             "eval": {(2, a) for a in range(30, 60)}}
    rows = prep.plan_synthetic(ref, pools)
    assert rows == prep.plan_synthetic(ref, pools)
    assert check(rows, bl, plan=True) == []
    errors = [r for r in rows if r["kind"] == "error"]
    assert len(rows) == 2 * len(errors)
    assert {r["source"] for r in rows if r["split"] == "dev"} == {"lab-practice"}
    assert {r["source"] for r in rows if r["split"] == "eval"} == {"lab-exam"}
    for cat in set(Category) - {Category.POST_PAUSE_ONSET}:
        per_sub = {}
        for r in errors:
            if r["split"] == "eval" and r["category"] == cat:
                per_sub[r["subtype"]] = per_sub.get(r["subtype"], 0) + 1
        assert per_sub and max(per_sub.values()) <= prep.math.ceil(prep.MIN_ERRORS_PER_CATEGORY / len(pb.SUBTYPES[cat]))


def short_word_session(ref: prep.Ref) -> tuple[dict, tuple[int, int, int]]:
    """A lab-style session around the first ayah-initial short word whose ayah follows another in the same surah."""
    for (s, a) in sorted(ref.by_sa):
        ph, _ = ref.word(s, a, 1)
        if a > 1 and ref.words(s, a) > 1 and sum(ch in ref.consonants for ch in ph) <= 2:
            break
    last = ref.words(s, a - 1)
    tok = lambda w, t0, t1, role="ref": {"at": {"surah": s, "ayah": w[0], "word": w[1]}, "startS": t0,  # noqa: E731
                                          "endS": t1, "role": role}
    said = [tok((a - 1, last), 0.0, 1.0), tok((a, 1), 1.4, 1.7), tok((a, 2), 1.75, 2.3)]
    return {"id": "lab-p001", "speaker": "mp3quran-12", "said": said}, (s, a, 1)


def test_post_pause_sites(ref: prep.Ref) -> None:
    sess, word = short_word_session(ref)
    (site,) = prep.post_pause_sites(sess, ref)
    assert site["subtype"] == "after_pause" and site["word"] == word and site["gapS"] == 0.4
    assert site["startS"] == 1.0 and site["cutS"] == (1.4, 1.7) and site["endS"] == 2.3
    assert site["canonical"].endswith("|" + site["omitted"]) and site["omitted"] != site["canonical"]
    sess["said"][1]["startS"] = 1.05  # no pause: kept only if the word before ends in a madd
    _, prev_aux = ref.word(word[0], word[1] - 1, ref.words(word[0], word[1] - 1))
    assert len(list(prep.post_pause_sites(sess, ref))) == (prev_aux["madd"][-1] != "0")
    sess["said"][1]["role"] = "wrong"
    assert list(prep.post_pause_sites(sess, ref)) == []
    assert prep.lab_identity(sess) == "lab:12"


def test_as_said_mistakes(ref: prep.Ref) -> None:
    c = ref.consonants
    assert prep.as_said_mistakes("بiسمi|لAهi", "بiسمi|لAهi", c) == {}
    assert prep.as_said_mistakes("بiسمi", "بaسمi", c) == {Category.HARAKAT: "swap:i>a"}
    assert prep.as_said_mistakes("بiسمi", "بسمi", c) == {Category.HARAKAT: "drop:i"}
    assert prep.as_said_mistakes("بiسمi", "بiصمi", c) == {Category.MAKHARIJ: "س>ص"}
    assert prep.as_said_mistakes("بiسمi", "بiشمu", c) == {Category.MAKHARIJ: pb.LEARNER, Category.HARAKAT: "swap:i>u"}


def test_qdat_rows_pair_errors_with_same_text_controls(bl: dict, ref: prep.Ref) -> None:
    sp, ids = bl["qdatBench"]["speakerPrefixes"], bl["qdatBench"]["clipIds"]
    rv3 = {"canonical": "بiسمi|لAهi", "waqf": ["بiسمi|لAه"]}
    items = [{"id": ids[i], "speaker": sp[i], "audio": f"audio/{ids[i]}.wav", "refV3": rv3, "asSaid": said}
             for i, said in enumerate(["بiسمi|لAه", "بaسمi|لAه", "بiصمi|لAه"])]
    rows = prep.qdat_rows(items, ref.consonants)
    errs = sorted((r["category"], r["subtype"], r["clipId"]) for r in rows if r["kind"] == "error")
    assert errs == [("harakat", "swap:i>a", f"qdat:{ids[1]}"), ("makharij", "س>ص", f"qdat:{ids[2]}")]
    assert all(r["canonical"] == "بiسمi|لAه" for r in rows)  # the waqf stop is not a mistake
    rows = [{**r, "audio": "audio/x.wav", "sha256": hashlib.sha256(r["id"].encode()).hexdigest(), "durationS": 5.0}
            for r in rows]
    assert check(rows, bl) == []


def test_gold_rows_are_unpaired_clean_controls(bl: dict) -> None:
    key = bl["goldPerV1"]["tlogKeys"][0]
    items = [{"id": "g1", "sourceId": key, "source": "tlog-bucket-review", "audio": "audio/g1.wav",
              "refV3": {"canonical": "بiسمi"}},
             {"id": "g2", "sourceId": "x", "source": "help", "audio": "audio/g2.wav", "refV3": {"canonical": "بiسمi"}}]
    rows = prep.gold_rows(items)
    assert [(r["category"], r["kind"], r["pairId"], r["clipId"]) for r in rows] == [
        ("makharij", "control", None, f"tlog:{key}"), ("harakat", "control", None, f"tlog:{key}")]
    rows = [{**r, "sha256": hashlib.sha256(r["id"].encode()).hexdigest(), "durationS": 4.0, "audio": "a.wav"}
            for r in rows]
    assert check(rows, bl) == []


def test_help_rows_pair_by_speaker_and_skip_frozen_speakers(bl: dict, ref: prep.Ref) -> None:
    frozen_sp = bl["helpV1Eval"]["speakersAll"][0]
    labels = [
        {"id": "a1", "speaker": "spk1", "split": "train", "kind": "tajweed", "ayahs": ["1:1"], "wav": "wav/a1.wav",
         "events": [{"errorClass": "missing_shadda"}, {"errorClass": "wrong_word"}]},
        {"id": "a2", "speaker": "spk1", "split": "train", "kind": "none", "ayahs": ["1:2"], "wav": "wav/a2.wav",
         "events": []},
        {"id": "b1", "speaker": "spk2", "split": "train", "kind": "vowel", "ayahs": ["1:1"], "wav": "wav/b1.wav",
         "events": [{"errorClass": "short_vowel"}]},  # no clean clip by spk2: dropped
        {"id": "f1", "speaker": frozen_sp, "split": "train", "kind": "tajweed", "ayahs": ["1:1"], "wav": "w.wav",
         "events": [{"errorClass": "madd_natural"}]},
        {"id": "f2", "speaker": frozen_sp, "split": "train", "kind": "none", "ayahs": ["1:1"], "wav": "w.wav",
         "events": []},
    ]
    rows = prep.help_rows(labels, "dev", ref, pb.frozen_holdout_ids(bl))
    assert sorted((r["id"], r["kind"], r["category"]) for r in rows) == [
        ("help-a1-shadda.e", "error", "shadda"), ("help-a2-shadda.c", "control", "shadda")]
    assert rows[0]["pairId"] == rows[1]["pairId"] and rows[0]["canonical"] == ref.ayah_text(1, 1)
    assert prep.help_rows(labels, "eval", ref, pb.frozen_holdout_ids(bl)) == []


def test_cut_concatenates_spans(tmp_path: Path) -> None:
    src = tmp_path / "s.wav"
    with wave.open(str(src), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(prep.SR)
        w.writeframes(b"".join(i.to_bytes(2, "little", signed=True) for i in range(prep.SR)))
    dst = tmp_path / "d.wav"
    prep.cut(src, dst, [(0.0, 0.25), (0.5, 1.0)])
    digest, dur = prep.wav_meta(dst)
    assert dur == 0.75 and len(digest) == 64
    with wave.open(str(dst), "rb") as w:
        pcm = w.readframes(w.getnframes())
    first_after_cut = int.from_bytes(pcm[2 * 4000: 2 * 4000 + 2], "little", signed=True)
    assert first_after_cut == 8000  # sample 0.25 s in is source sample 0.5 s in


# --- CLIs ---------------------------------------------------------------------------------------------------------

def write_manifest(path: Path, rows: list[dict]) -> Path:
    path.write_text(json.dumps({"schema": pb.MANIFEST_SCHEMA, "cases": rows}, ensure_ascii=False), encoding="utf-8")
    return path


def test_validate_cli_exit_codes(tmp_path: Path, bl: dict) -> None:
    rows = bench(bl)
    dev, ev = write_manifest(tmp_path / "dev.json", rows[:2]), write_manifest(tmp_path / "eval.json", rows[2:])
    assert pb.main(["validate", "--manifest", str(dev), "--manifest", str(ev)]) == 0
    train = tmp_path / "train.json"
    train.write_text(json.dumps({"speakers": [rows[0]["speaker"]]}), encoding="utf-8")
    assert pb.main(["validate", "--manifest", str(dev), "--train-ids", str(train)]) == 1


def test_score_cli_writes_report(tmp_path: Path) -> None:
    cases = all_category_cases()
    m = write_manifest(tmp_path / "m.json", [pb.case_json(c) for c in cases])
    p = tmp_path / "p.json"
    p.write_text(json.dumps(events({c.id: [str(c.category)] if c.kind == "error" else [] for c in cases})),
                 encoding="utf-8")
    out = tmp_path / "r.json"
    assert pb.main(["score", "--manifest", str(m), "--predictions", str(p), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["gates"]["pass"]


def test_prep_dry_run_cli(tmp_path: Path) -> None:
    out = tmp_path / "plan.json"
    res = subprocess.run([sys.executable, str(ROOT / "modal/v3_pronun_bench_prep.py"), "--dry-run", "--out", str(out)],
                         capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    report = json.loads(res.stdout)
    assert report["volumesTouched"] is False and report["violations"] == []
    assert report["syntheticPlan"]["cases"] == len(json.loads(out.read_text(encoding="utf-8"))["cases"])
    assert pb.main(["validate", "--plan", "--manifest", str(out)]) == 0
    res = subprocess.run([sys.executable, str(ROOT / "modal/v3_pronun_bench_prep.py")], capture_output=True, text=True)
    assert res.returncode != 0 and "--dry-run" in res.stderr
