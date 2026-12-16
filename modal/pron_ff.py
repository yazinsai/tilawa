"""Pronunciation Mode false flags on held-out studio reciters (`pron-ff-v1`), with madd recall alongside.

    modal run modal/pron_ff.py                       # prepare (idempotent), decode what is missing, score this worktree
    modal run modal/pron_ff.py --stage score         # re-score only (an engine change needs no new decode)
    modal run modal/pron_ff.py --stage score --config '{"maddLong": 2.5}'

On the tilawa-lab volume, under data/pron-ff-v1/:

    studio/<id>.wav            passages cut from the 32 held-out lab reciters' full-surah mp3quran recordings (3 each, about
                               a minute or more of whole ayahs; ids `<split>-<readId>-SSS-AAA-BBB`), plus named clips put
                               there by hand (`named-*`, e.g. Alafasy 2:1-5 from everyayah)
    recall/<id>.wav            the madd category of pronun-bench-v3-dev: synthetic shortened / overheld madds on practice
                               reciters, each with the same clip unedited as its control
    cases.json                 every case: passage, words, split, reciter, and for recall cases the site and pair
    evidence/<tier>/<id>.evidence.json   SDK decode with heads, per v3 tier
    models/<tier>/             the shipped v3 models (tilawa.dev/v3)

A professional reciter's recitation reads as written, so every pronunciation note on a studio case is a false flag. The
recall set counts a `madd_natural` note on the edited word of an error clip as caught, and one on its control as false.
Scoring runs `pnpm --filter @tilawa/sdk pron` from this worktree, so an engine change is measured without a new decode.
"""

import json
import random
import shlex
import sys
import time
import urllib.request
import wave
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "modal")]
import lab_run  # noqa: E402

SET = "pron-ff-v1"
DATA = Path("/lab/data")
OUT = DATA / SET
TIERS = {"lite": "tilawa-v3-lite-c16-l256-int8", "full": "tilawa-v3-full-c16-l256-int8"}
MODELS = "https://tilawa.dev/v3/models/{id}/1/"
SEED = 20261210
PER_RECITER = 3
MIN_S, MAX_S, MAX_AYAHS = 60.0, 150.0, 12

image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("lab_run")
app = modal.App("tilawa-pron-ff")
app.include(lab_run.app)
vol = modal.Volume.from_name("tilawa-lab")
private = modal.Volume.from_name("tilawa-private-eval")


def cut(src: Path, dst: Path, start: float, end: float) -> float:
    with wave.open(str(src)) as w:
        sr = w.getframerate()
        w.setpos(int(start * sr))
        frames = w.readframes(int((end - start) * sr))
        params = w.getparams()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as o:
        o.setparams(params)
        o.writeframes(frames)
    return round(end - start, 2)


def passages(catalog: dict, words_of) -> list[dict]:
    """Per reciter, PER_RECITER runs of consecutive clean ayahs from different surahs, chosen by a fixed seed."""
    rng = random.Random(SEED)
    by_reciter: dict[int, list[dict]] = {}
    for it in catalog["items"]:
        by_reciter.setdefault(it["readId"], []).append(it)
    out = []
    for rid in sorted(by_reciter):
        items = sorted(by_reciter[rid], key=lambda it: it["surah"])
        rng.shuffle(items)
        for it in items:
            if sum(c["readId"] == rid for c in out) >= PER_RECITER:
                break
            al = json.loads((DATA / it["align"]).read_text())
            ay = [a for a in al["ayahs"] if not a["excluded"]]
            if not ay:
                continue
            k = rng.randrange(len(ay))
            run = [ay[k]]
            while sum(a["endS"] - a["startS"] for a in run) < MIN_S and len(run) < MAX_AYAHS:
                nxt = next((a for a in ay if a["ayah"] == run[-1]["ayah"] + 1), None)
                if not nxt or nxt["endS"] - run[0]["startS"] > MAX_S:
                    break
                run.append(nxt)
            if run[-1]["endS"] - run[0]["startS"] < 20:
                continue
            every = {a["ayah"]: a for a in al["ayahs"]}
            prev, nxt = every.get(run[0]["ayah"] - 1), every.get(run[-1]["ayah"] + 1)
            start = max(run[0]["startS"] - 0.25, prev["endS"] if prev else 0.0, 0.0)
            end = min(run[-1]["endS"] + 0.5, nxt["startS"] - 0.05 if nxt else al["durationS"], al["durationS"])
            s, a0, a1 = it["surah"], run[0]["ayah"], run[-1]["ayah"]
            out.append({"id": f"{it['split']}-{rid}-{s:03d}-{a0:03d}-{a1:03d}", "set": "studio", "split": it["split"], "readId": rid,
                        "reciter": it["reciter"], "surah": s, "fromAyah": a0, "toAyah": a1, "src": it["audio"], "startS": start, "endS": end,
                        "words": words_of(s, a0, a1)})
    return out


@app.function(image=image, volumes={"/lab": vol, "/private": private}, timeout=60 * 60, cpu=2)
def prepare(ref_words: dict) -> dict:
    """Models, studio passages and recall clips onto the volume, then cases.json. Keeps what is already there."""
    vol.reload()
    words_of = lambda s, a0, a1: sum(ref_words[f"{s}:{a}"] for a in range(a0, a1 + 1))
    for tier, mid in TIERS.items():
        d = OUT / "models" / tier
        d.mkdir(parents=True, exist_ok=True)
        for f in ("manifest.json", "model.onnx"):
            if not (d / f).exists():
                req = urllib.request.Request(MODELS.format(id=mid) + f, headers={"User-Agent": "tilawa-lab"})  # the CDN refuses urllib's default
                (d / f"{f}.tmp").write_bytes(urllib.request.urlopen(req).read())
                (d / f"{f}.tmp").rename(d / f)
    catalog = json.loads((DATA / "sources/mp3quran/catalog-v1.json").read_text())
    cases = passages(catalog, words_of)
    for c in cases:
        dst = OUT / "studio" / f"{c['id']}.wav"
        c["durationS"] = round(c["endS"] - c["startS"], 2) if dst.exists() else cut(DATA / c["src"], dst, c["startS"], c["endS"])
    for f in sorted((OUT / "studio").glob("named-*.wav")):
        m = f.stem.rsplit("-", 3)
        s, a0, a1 = int(m[1]), int(m[2]), int(m[3])
        with wave.open(str(f)) as w:
            dur = w.getnframes() / w.getframerate()
        cases.append({"id": f.stem, "set": "studio", "split": "named", "reciter": m[0].removeprefix("named-"), "surah": s, "fromAyah": a0,
                      "toAyah": a1, "durationS": round(dur, 2), "words": words_of(s, a0, a1)})
    bench = Path("/private/phase5-inputs/pronun-bench-v3-dev")
    man = json.loads((bench / "manifest-with-synthetic.json").read_text())
    for c in man["cases"]:
        if c["category"] != "madd" or c["origin"] != "synthetic":
            continue
        dst = OUT / "recall" / f"{c['id']}.wav"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((bench / c["audio"]).read_bytes())
        ww = c["renderMeta"]["windowWords"]
        cases.append({"id": c["id"], "set": "recall", "kind": c["kind"], "subtype": c["subtype"], "pairId": c["pairId"],
                      "reciter": c["speaker"], "from": dict(zip(("surah", "ayah", "word"), ww[0])), "to": dict(zip(("surah", "ayah", "word"), ww[-1])),
                      "site": {k: c["site"][k] for k in ("surah", "ayah", "word")}, "durationS": c["durationS"], "words": len(ww)})
    (OUT / "cases.json").write_text(json.dumps({"version": 1, "set": SET, "seed": SEED, "cases": cases}, ensure_ascii=False, indent=1))
    vol.commit()
    studio = [c for c in cases if c["set"] == "studio"]
    return {"studio": len(studio), "studioS": round(sum(c["durationS"] for c in studio)), "studioWords": sum(c["words"] for c in studio),
            "recall": len(cases) - len(studio)}


def decode_cmd(tier: str, case: dict) -> str:
    wav = shlex.quote(str(OUT / case["set"] / f"{case['id']}.wav"))
    dst = shlex.quote(str(OUT / "evidence" / tier / f"{case['id']}.evidence.json"))
    return (f"set -e; if [ -f {dst} ]; then exit 0; fi; pnpm --filter @tilawa/core build; d=$(mktemp -d); ln -s {wav} $d/{shlex.quote(case['id'])}.wav; "
            f"pnpm --filter @tilawa/sdk decode --model {OUT}/models/{tier} --wavs $d --out $d/out; "
            f"mkdir -p $(dirname {dst}); mv $d/out/*.evidence.json {dst}.tmp; mv {dst}.tmp {dst}")


def ref_words() -> dict:
    ref = json.loads((ROOT / "packages/core/assets/ref-v3.json").read_text())
    return {f"{a['s']}:{a['a']}": len(a["w"]) for a in ref["ayahs"]}


@app.local_entrypoint()
def main(stage: str = "all", tiers: str = "lite,full", config: str = "", out: str = ""):
    t0 = time.time()
    tiers_ = tiers.split(",")
    if stage in ("all", "prepare"):
        print("prepare:", prepare.remote(ref_words()))
    src, sha = lab_run.source()
    if stage in ("all", "decode"):
        cases = json.loads(b"".join(vol.read_file(f"data/{SET}/cases.json")))["cases"]
        cmds = [decode_cmd(t, c) for t in tiers_ for c in cases]
        run = f"pron-ff-decode-{sha}-{int(t0)}"
        staged = lab_run.stage_source(src, run)
        sts = list(lab_run.shard.starmap([(staged, c, run, i, len(cmds)) for i, c in enumerate(cmds)], return_exceptions=True, wrap_returned_exceptions=False))
        bad = [s for s in sts if isinstance(s, Exception) or s["code"]]
        print(f"decode: {len(cmds) - len(bad)}/{len(cmds)} ok ({run})")
        for s in bad[:5]:
            print(s if isinstance(s, Exception) else s["tail"][-800:])
        if bad:
            raise SystemExit(1)
    if stage in ("all", "score"):
        run = f"pron-ff-score-{sha}-{int(time.time())}"
        cfg = f" --config {shlex.quote(config)}" if config else ""
        cmds = [f"set -e; pnpm --filter @tilawa/core build; pnpm --filter @tilawa/sdk pron --evidence {OUT}/evidence/{t} "
                f"--cases {OUT}/cases.json --out $LAB_OUT/{t}.json{cfg} > /dev/null" for t in tiers_]
        staged = lab_run.stage_source(src, run)
        sts = list(lab_run.shard.starmap([(staged, c, run, i, len(cmds)) for i, c in enumerate(cmds)]))
        for t, s in zip(tiers_, sts):
            if s["code"]:
                raise SystemExit(f"{t}: {s['tail'][-1500:]}")
        dst = Path(out or ROOT / ".scratch/pron-ff" / sha)
        dst.mkdir(parents=True, exist_ok=True)
        for i, t in enumerate(tiers_):
            (dst / f"{t}.json").write_bytes(b"".join(vol.read_file(f"runs/{run}/{i}/{t}.json")))
        (dst / "cases.json").write_bytes(b"".join(vol.read_file(f"data/{SET}/cases.json")))
        print(f"score: {run} -> {dst} ({time.time() - t0:.0f} s)")
