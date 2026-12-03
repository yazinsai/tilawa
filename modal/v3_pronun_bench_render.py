"""Render `pronun-bench-v3` synthetic cases: teacher phone alignment of lab donors + the E3+++ renderer.

For one split, reads `synthetic-plan.json` from tilawa-private-eval:/phase5-inputs/pronun-bench-v3-{split}/ and splits
that split's lab sessions (dev: lab-practice, eval: lab-exam) into pause-bounded runs of consecutive words. It cuts
excerpts of up to MAX_EXCERPT_WORDS words around each planned site (and around same-speaker donor words), labels each
with the forms recited in context (`run_forms`: iso onset after a pause, wasl inside, waqf before a pause), and
force-aligns the whole excerpt, word boundaries included, with a teacher checkpoint (`ctc_viterbi_align`). It renders
every pair with `tools/v3_pronun_bench_render.py` into `audio/syn/`, keeping a host only when the same teacher's greedy
decode of the control clip matches its canonical. The merged manifest goes to `manifest-with-synthetic.json` and
`manifest.json`, after `tools/v3_pronun_bench.validate()` passes. The eval split is frozen: it renders only with
`--allow-write-eval`, and only while its manifest has no synthetic cases.

    python3 modal/v3_pronun_bench_render.py --dry-run       # local: every planned site has a recipe, no volumes
    python3 modal/v3_pronun_bench_render.py --local-smoke   # local: synthetic donors -> rendered + validated manifest
    modal run modal/v3_pronun_bench_render.py --split dev [--teacher-ckpt /teacher/runs/<run>/ckpt_avg3.pt]
    modal run modal/v3_pronun_bench_render.py --split eval --allow-write-eval   # once, at the Phase 5 freeze

Any teacher checkpoint loads (`v3_teacher_ensemble.load_any_teacher`: w2v-bert Teacher 1 or wav2vec2 Teacher 2).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import modal
    if not hasattr(modal, "App"):  # repo modal/ shadows SDK when invoked from root
        modal = None
except ImportError:
    modal = None

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "tools"), str(ROOT / "modal"), "/repo/tools", "/repo/modal"):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from v3_pronun_bench import MANIFEST_SCHEMA, Category, parse_case, validate
from v3_pronun_bench_prep import (
    BENCH,
    INPUTS_DIR,
    LAB_SPLIT,
    PAUSE_S,
    Ref,
    lab_identity,
    load_repo_assets,
    plan_synthetic,
    safe,
    sha,
)


def _engine():
    """tools/v3_pronun_bench_render.py, loaded by path: this file has the same module name, so a plain import (under
    `modal run`, which imports this file by its name) would return this file."""
    name = "v3_pronun_bench_render_engine"
    if name not in sys.modules:
        path = next(p for p in (ROOT / "tools", Path("/repo/tools")) if (p / "v3_pronun_bench_render.py").exists())
        spec = importlib.util.spec_from_file_location(name, path / "v3_pronun_bench_render.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


R = _engine()

SR = R.SR
DEFAULT_CKPT = "/teacher/runs/super-teacher-v2-r1/ckpt_avg3.pt"
DEVICES = ("studio", "phone")
PAD_S = R.PAD / SR  # audio kept around an excerpt, never more than half the gap to the neighbouring said token
MAX_EXCERPT_WORDS = 9  # words aligned per excerpt: the whole run, or the 9 around the word it is cut for
MAX_HOSTS = 8  # recordings tried per planned site, in stable hash order, until one passes the control check
DONOR_WORDS = 4  # same-speaker, same-channel donor words fetched per donor filter
PHONE_CATEGORIES = [str(c) for c in Category if c != Category.POST_PAUSE_ONSET]
# Local smoke pool: ayahs whose plan covers all seven categories.
SMOKE_AYAHS = [(1, a) for a in range(1, 8)] + [(112, a) for a in range(1, 5)] + [(113, a) for a in range(1, 6)] \
    + [(114, a) for a in range(1, 7)]


# ---------------------------------------------------------------------------------------------------------------------
# Excerpt selection (pure)
# ---------------------------------------------------------------------------------------------------------------------

def lab_runs(sessions: list[dict[str, Any]], ref: Ref) -> list[dict[str, Any]]:
    """Every pause-bounded run of consecutive ref words in the split's lab sessions, with its recited forms and the
    room (seconds) to the said tokens around it. A gap of PAUSE_S or more, a skip or repeat, or any other said token
    ends a run. A run whose forms the ref cannot spell is dropped."""
    runs = []
    for sess in sessions:
        toks = sorted((t for t in sess.get("said") or [] if t["endS"] > t["startS"]), key=lambda t: t["startS"])
        keys = [(int(t["at"]["surah"]), int(t["at"]["ayah"]), int(t["at"]["word"]))
                if t.get("role") == "ref" and t.get("at") and (int(t["at"]["surah"]), int(t["at"]["ayah"])) in ref.by_sa
                else None for t in toks]
        i = 0
        while i < len(toks):
            j = i + 1
            if keys[i] is None:
                i = j
                continue
            while (j < len(toks) and keys[j] is not None and ref.next_word(*keys[j - 1]) == keys[j]
                   and toks[j]["startS"] - toks[j - 1]["endS"] < PAUSE_S):
                j += 1
            try:
                forms = R.run_forms(keys[i:j])
            except ValueError:
                forms = None
            if forms:
                runs.append({"session": sess["id"], "speaker": lab_identity(sess), "keys": keys[i:j], "forms": forms,
                             "startS": [float(t["startS"]) for t in toks[i:j]],
                             "endS": [float(t["endS"]) for t in toks[i:j]],
                             "roomBeforeS": float(toks[i]["startS"] - (toks[i - 1]["endS"] if i else 0.0)),
                             "roomAfterS": float(toks[j]["startS"] - toks[j - 1]["endS"]) if j < len(toks) else PAD_S * 2})
            i = j
    return runs


def excerpt(run: dict[str, Any], idx: int, device: str) -> dict[str, Any]:
    """The words of `run` aligned for word idx (all of them, or MAX_EXCERPT_WORDS around idx) and their padded cut."""
    n = len(run["keys"])
    lo = min(max(0, idx - MAX_EXCERPT_WORDS // 2), max(0, n - MAX_EXCERPT_WORDS))
    hi = min(n, lo + MAX_EXCERPT_WORDS)
    before = run["roomBeforeS"] if lo == 0 else run["startS"][lo] - run["endS"][lo - 1]
    after = run["roomAfterS"] if hi == n else run["startS"][hi] - run["endS"][hi - 1]
    return {"session": run["session"], "speaker": run["speaker"], "device": device, "keys": run["keys"][lo:hi],
            "forms": run["forms"][lo:hi], "startS": run["startS"][lo] - min(PAD_S, max(0.0, before) / 2),
            "endS": run["endS"][hi - 1] + min(PAD_S, max(0.0, after) / 2)}


def choose_excerpts(plan: list[dict[str, Any]], runs: list[dict[str, Any]], ref: Ref) -> list[dict[str, Any]]:
    """Excerpts around each planned site's word (up to MAX_HOSTS recordings) plus, per host speaker and channel,
    excerpts around up to DONOR_WORDS words holding each donor phone its recipe needs. Stable hash order, so reruns
    agree."""
    by_key: dict[tuple, list[tuple]] = {}
    by_voice: dict[tuple[str, str], list[tuple]] = {}
    for ri, run in enumerate(runs):
        for k, key in enumerate(run["keys"]):
            for dev in DEVICES:
                t = (ri, k, dev)
                by_key.setdefault(key, []).append(t)
                by_voice.setdefault((run["speaker"], dev), []).append(t)
    h = lambda t: sha(f"{runs[t[0]]['session']}:{t[2]}:{runs[t[0]]['keys'][t[1]]}:{runs[t[0]]['startS'][t[1]]}")
    for v in by_voice.values():
        v.sort(key=h)
    picked: dict[tuple, dict] = {}
    for row in plan:
        if row["kind"] != "error":
            continue
        s = row["site"]
        key, pos = (s["surah"], s["ayah"], s["word"]), s["pos"]
        ch, aux = row["canonical"][pos], {k: v[pos] for k, v in ref.word(*key)[1].items()}
        picks = R.donor_picks(row, ch, aux)
        hosts = sorted(by_key.get(key, []), key=lambda t: sha(f"{row['pairId']}:{runs[t[0]]['session']}:{t[2]}"))
        for host in hosts[:MAX_HOSTS]:
            chosen = [host]
            run = runs[host[0]]
            for pick in picks:
                hits = (t for t in by_voice[(run["speaker"], host[2])]
                        if any(pick(c, {k: v[i] for k, v in runs[t[0]]["forms"][t[1]][1].items()})
                               for i, c in enumerate(runs[t[0]]["forms"][t[1]][0])))
                chosen += [t for _, t in zip(range(DONOR_WORDS), hits)]
            for ri, k, dev in chosen:
                e = excerpt(runs[ri], k, dev)
                picked[(e["session"], dev, e["keys"][0], e["startS"])] = e
    return list(picked.values())


# ---------------------------------------------------------------------------------------------------------------------
# Local paths: dry run and smoke test on synthetic donor audio
# ---------------------------------------------------------------------------------------------------------------------

def synthetic_donors(ref: Ref, ayahs: list[tuple[int, int]], speakers: list[str], split: str,
                     channel: str = "studio") -> list[R.Donor]:
    """One multi-word synthetic recording per (speaker, ayah) with exact phone cuts: a voiced harmonic tone per vowel,
    a tone plus noise per consonant, a held phone twice as long, all over room tone."""
    donors = []
    for si, speaker in enumerate(speakers):
        f0 = 105.0 + 30 * si
        for s, a in ayahs:
            rng = np.random.default_rng([s, a, si])
            pieces, words, t = [rng.standard_normal(int(0.12 * SR)) * 1e-3], [], 0.12
            keys = [(s, a, w) for w in range(1, ref.words(s, a) + 1)]
            for key, (chars, aux) in zip(keys, R.run_forms(keys)):
                cuts = []
                for i, c in enumerate(chars):
                    held = c in "AIU" or aux["gem"][i] == "1" or aux["madd"][i] != "0"
                    n = int((0.16 if held else 0.08) * SR)
                    k = np.arange(n) / SR
                    if c in "aiuAIU":
                        x = sum(np.sin(2 * np.pi * f0 * h * k) / h for h in (1, 2, 3, 5))
                    else:
                        x = 0.6 * np.sin(2 * np.pi * (300 + 40 * (ord(c) % 40)) * k) + 0.5 * rng.standard_normal(n)
                    pieces.append(0.15 * x * np.hanning(n) ** 0.3)
                    cuts.append((round(t * 1000, 3), round((t + n / SR) * 1000, 3)))
                    t += n / SR
                gap = int(0.06 * SR)
                pieces.append(rng.standard_normal(gap) * 1e-3)
                t += gap / SR
                words.append(R.Word(key, chars, aux, tuple(cuts)))
            pieces.append(rng.standard_normal(int(0.12 * SR)) * 1e-3)
            donors.append(R.Donor(f"lab:smoke-{s}-{a}-{si}.{channel}", speaker, R.LAB_SOURCE[split], channel,
                                  np.concatenate(pieces).astype(np.float32), tuple(words)))
    return donors


def lab_reciters(bl: dict[str, Any], split: str) -> list[str]:
    return [f"lab:{r['readId']}" for r in bl["namedReciters"]["labV1"] if r["split"] == LAB_SPLIT[split]]


def smoke_suite(suite: Path, split: str) -> None:
    suite.mkdir(parents=True, exist_ok=True)
    (suite / "manifest.json").write_text(json.dumps({"schema": MANIFEST_SCHEMA, "bench": BENCH[split], "split": split,
                                                     "cases": []}) + "\n", encoding="utf-8")


def local_smoke() -> int:
    """End to end on synthetic donors: plan the smoke ayahs, render dev, validate, and check the eval freeze guard."""
    ref, bl, _, _ = load_repo_assets(ROOT)
    plan = plan_synthetic(ref, {"dev": set(SMOKE_AYAHS)})
    donors = synthetic_donors(ref, SMOKE_AYAHS, lab_reciters(bl, "dev")[:2], "dev")
    with tempfile.TemporaryDirectory() as tmp:
        suite = Path(tmp) / BENCH["dev"]
        smoke_suite(suite, "dev")
        report = R.render_split(plan, donors, "dev", suite, bl)
        doc = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
        errs = validate([parse_case(c) for c in doc["cases"]], bl)
        eval_suite = Path(tmp) / BENCH["eval"]
        smoke_suite(eval_suite, "eval")
        try:
            R.render_split([], [], "eval", eval_suite, bl)
            frozen_guard = False
        except R.FirewallError:
            frozen_guard = True
    rendered = Counter(c["category"] for c in doc["cases"] if c["kind"] == "error")
    missing = [c for c in PHONE_CATEGORIES if not rendered[c]]
    print(json.dumps({"renderedByCategory": dict(sorted(rendered.items())), "missingCategories": missing,
                      "violations": errs[:10], "evalFrozenGuard": frozen_guard,
                      **{k: report[k] for k in ("plannedPairs", "renderedPairs", "skippedPairs", "methods")}},
                     ensure_ascii=False, indent=2))
    return 1 if errs or missing or not frozen_guard else 0


def dry_run() -> int:
    """Plan over all of ref-v3 (ayahs hash-split, as the prep dry run does) and resolve every pair's recipe."""
    ref, _, _, _ = load_repo_assets(ROOT)
    pools: dict[str, set[tuple[int, int]]] = {"dev": set(), "eval": set()}
    for sa in ref.by_sa:
        pools["dev" if int(sha(f"{sa[0]}:{sa[1]}"), 16) % 2 == 0 else "eval"].add(sa)
    plan = plan_synthetic(ref, pools)
    methods: dict[str, Counter] = {}
    for row in plan:
        if row["kind"] == "error":
            s = row["site"]
            chars, aux = ref.word(s["surah"], s["ayah"], s["word"])
            p = s["pos"]
            r = R.recipe(row["category"], row["subtype"], chars[p], {k: v[p] for k, v in aux.items()})
            methods.setdefault(f"{row['split']}/{row['category']}", Counter())[f"{r.err}/{r.ctl}"] += 1
    print(json.dumps({"targets": [f"tilawa-private-eval:/{INPUTS_DIR}/{b}/{R.SYN_DIR}/" for b in BENCH.values()],
                      "volumesTouched": False, "plannedPairs": sum(sum(c.values()) for c in methods.values()),
                      "errorMethod/controlMethod": {k: dict(v) for k, v in sorted(methods.items())}},
                     ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# Modal job
# ---------------------------------------------------------------------------------------------------------------------

if modal is not None:
    app = modal.App("tilawa-v3-pronun-bench-render")
    private_vol = modal.Volume.from_name("tilawa-private-eval")
    teacher_vol = modal.Volume.from_name("tilawa-v2-teacher")
    volumes = {
        "/private": private_vol,
        "/teacher": teacher_vol,
        "/cache": modal.Volume.from_name("tilawa-hf-cache"),
        "/lab": modal.Volume.from_name("tilawa-lab").read_only(),  # the donor recordings
    }
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "libsndfile1")
        .pip_install("torch==2.8.0", "torchaudio==2.8.0", "transformers==4.55.2", "huggingface_hub>=0.30.0",
                     "pyarrow>=18.0.0", "soundfile>=0.12.1", "soxr>=0.5.0", "numpy>=1.26.0", "scipy>=1.13")
        .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
        .add_local_file(ROOT / "packages/core/assets/ref-v3.json", "/repo/packages/core/assets/ref-v3.json")
        .add_local_file(ROOT / "tools/bench_v2_blocklist.json", "/repo/tools/bench_v2_blocklist.json")
        .add_local_file(ROOT / "modal/v3_pronun_bench_prep.py", "/repo/modal/v3_pronun_bench_prep.py")
        .add_local_file(ROOT / "modal/v2_teacher_extract.py", "/repo/modal/v2_teacher_extract.py")
    )
    for name in ("v3_pronun_bench", "v3_pronun_bench_render", "v2_e3pp", "v2_phone_aug", "splice",
                 "v2_teacher_model", "v2_training_data", "v3_teacher_ensemble"):
        image = image.add_local_file(ROOT / f"tools/{name}.py", f"/repo/tools/{name}.py")
    fn = app.function
else:
    app = image = volumes = private_vol = teacher_vol = None
    fn = lambda **_kw: lambda f: f


def _decode(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def _teacher(ckpt: str):
    """Any teacher checkpoint (w2v-bert Teacher 1 or wav2vec2 Teacher 2) with the front end it was trained on."""
    import torch
    from v3_teacher_ensemble import feature_extractor_for, load_any_teacher

    device = torch.device("cuda")
    model, _ = load_any_teacher(ckpt, device)
    return model, feature_extractor_for(model), device


def _align(excerpts: list[dict[str, Any]], teacher, split: str) -> tuple[list[R.Donor], int]:
    """Teacher CTC Viterbi phone cuts for every excerpt, aligned whole against its `|`-joined recited forms; an
    excerpt the aligner cannot place is dropped."""
    from v2_teacher_extract import teacher_batches
    from v2_teacher_model import FRAME_MS_20, ctc_viterbi_align, encode_ref_v3_compact

    model, fe, device = teacher
    by_rec: dict[tuple[str, str], list[dict]] = {}
    for e in excerpts:
        by_rec.setdefault((e["session"], e["device"]), []).append(e)
    waves, meta = [], []
    for (sid, dev), es in sorted(by_rec.items()):
        audio = _decode(Path("/lab/data/lab-v1.5/sessions") / f"{sid}.{dev}.wav")
        for e in es:
            waves.append(np.array(audio[max(0, int(e["startS"] * SR)): int(e["endS"] * SR)], np.float32))
            meta.append(e)
    donors, dropped = [], 0
    for idx, out in teacher_batches(model, fe, waves, device=device):
        lp, l40, l20 = out["log_probs"].float().cpu(), out["lengths_40ms"].tolist(), out["lengths_20ms"].tolist()
        for j, i in enumerate(idx):
            e = meta[i]
            label = "|".join(c for c, _ in e["forms"])
            aln = ctc_viterbi_align(lp[j, : l40[j]], encode_ref_v3_compact(label), T_20=int(l20[j]))
            if aln.used_fallback:
                dropped += 1
                continue
            spans = iter(aln.token_spans_20ms)
            words = []
            for k, (key, (chars, aux)) in enumerate(zip(e["keys"], e["forms"])):
                if k:
                    next(spans)  # the `|` between words
                cuts = tuple((a * FRAME_MS_20, b * FRAME_MS_20) for a, b in (next(spans) for _ in chars))
                words.append(R.Word(tuple(key), chars, aux, cuts))
            donors.append(R.Donor(f"lab:{safe(e['session'])}.{e['device']}", e["speaker"], R.LAB_SOURCE[split],
                                  e["device"], waves[i], tuple(words)))
    return donors, dropped


def _verifier(teacher) -> R.Verifier:
    """The alignment teacher's greedy ref-v3 decode of one clip."""
    from v2_teacher_extract import teacher_batches
    from v2_teacher_model import decode_ref_v3_compact
    from v3_teacher_ensemble import greedy_ids

    model, fe, device = teacher

    def verify(wav: np.ndarray) -> str:
        for _, out in teacher_batches(model, fe, [wav], device=device):
            return decode_ref_v3_compact(greedy_ids(out["log_probs"][0, : int(out["lengths_40ms"][0])].float().cpu()))
        return ""
    return verify


@fn(image=image, volumes=volumes, gpu="L40S", cpu=8, memory=32768, timeout=3 * 3600)
def render(split: str, ckpt: str = DEFAULT_CKPT, allow_write_eval: bool = False) -> dict[str, Any]:
    from v3_pronun_bench_prep import _lab_sessions

    private_vol.reload()
    teacher_vol.reload()
    suite = Path("/private") / INPUTS_DIR / BENCH[split]
    R.guard_eval(split, suite, allow_write_eval)  # before any write
    ref, bl, _, _ = load_repo_assets(Path("/repo"))
    plan = json.loads((suite / "synthetic-plan.json").read_text(encoding="utf-8"))["cases"]
    excerpts = choose_excerpts(plan, lab_runs(_lab_sessions(split), ref), ref)
    teacher = _teacher(ckpt)
    donors, dropped = _align(excerpts, teacher, split)
    report = R.render_split(plan, donors, split, suite, bl, allow_write_eval, verify=_verifier(teacher))
    private_vol.commit()
    return {**{k: v for k, v in report.items() if k != "skipped"}, "excerpts": len(excerpts),
            "alignFallbackDropped": dropped, "ckpt": ckpt, "skippedFirst": report["skipped"][:20]}


def _modal_main(split: str = "dev", teacher_ckpt: str = DEFAULT_CKPT, allow_write_eval: bool = False) -> None:
    if split not in BENCH:
        raise SystemExit(f"--split must be one of {', '.join(BENCH)}")
    print(json.dumps(render.remote(split, teacher_ckpt, allow_write_eval), ensure_ascii=False, indent=2), flush=True)


if app is not None:
    main = app.local_entrypoint()(_modal_main)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="pronun-bench-v3 synthetic renderer; use `modal run` for the real render")
    ap.add_argument("--dry-run", action="store_true", help="resolve every planned recipe from repo files only")
    ap.add_argument("--local-smoke", action="store_true", help="render + validate synthetic donors in a temp dir")
    args = ap.parse_args()
    if args.dry_run:
        sys.exit(dry_run())
    if args.local_smoke:
        sys.exit(local_smoke())
    raise SystemExit("pass --dry-run or --local-smoke, or render with `modal run modal/v3_pronun_bench_render.py`")
