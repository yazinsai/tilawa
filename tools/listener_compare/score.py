# /// script
# requires-python = ">=3.10"
# ///
"""Phoneme error rate of the 1.0 full listener and v6 Lite in one shared spelling.

    pnpm --filter @tilawa/sdk listener-compare --out "$PWD/.scratch/listener-compare"
    uv run tools/listener_compare/score.py .scratch/listener-compare

Both references and both outputs are folded into one spelling, so neither model is scored on the other's alphabet: a held
sound counts once, a long vowel drops the short vowel before it, and a qalqala echo is its letter. Shadda, madd length,
ghunnah and qalqala are therefore not scored.

Reciters repeat phrases. The words recited are the reference words in order, with jumps back allowed where they explain
the decode. Each listener's decode proposes a path, and the one with the fewest errors summed over v1 and v6 is used for
every listener. On noisy audio the path of the clean audio is used.
"""

import json
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# v6 phonemes, and the 1.0 hidden mim, as 1.0 letters.
V6_TO_V1 = {
    "a": "َ",
    "i": "ِ",
    "u": "ُ",
    "ā": "ا",
    "ī": "ۦ",
    "ū": "ۥ",
    "ɫ": "ل",
    "ʀ": "ر",
    "ŋ": "ں",
    "ɱ": "م",
    "Q": "ق",
    "T": "ط",
    "B": "ب",
    "J": "ج",
    "D": "د",
    "۾": "م",
}
SHORT_OF = {"ا": "َ", "ۦ": "ِ", "ۥ": "ُ"}
VOWELS = set("َُِاۦۥ")
KEPT = set("ءهعحغخقكجشيضلرنمتدطسزصثذظفبوں") | VOWELS
JUMP_BACK = 6  # edits a jump back must save

Sound = tuple[str, int]


def fold(sounds) -> list[Sound]:
    """(phoneme, tag) pairs in the shared spelling; the tag (a frame or a word) stays with its sound."""
    out: list[Sound] = []
    for c, tag in sounds:
        c = V6_TO_V1.get(c, c)
        if c not in KEPT:
            continue
        if c in SHORT_OF and out and out[-1][0] == SHORT_OF[c]:
            tag = out.pop()[1]
        if not out or out[-1][0] != c:
            out.append((c, tag))
    return out


def spell(sounds: list[Sound]) -> str:
    return "".join(c for c, _ in sounds)


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diagonal, row[j] = row[j], min(diagonal + (x != y), row[j] + 1, row[j - 1] + 1)
    return row[-1]


def align(ref: str, hyp: str) -> tuple[int, int, int, list[tuple[int, int]]]:
    """Substitutions, deletions, insertions and the matched (ref, hyp) positions."""
    rows = [list(range(len(hyp) + 1))]
    for i, x in enumerate(ref, 1):
        above, row = rows[-1], [i]
        for j, y in enumerate(hyp, 1):
            row.append(min(above[j - 1] + (x != y), above[j] + 1, row[j - 1] + 1))
        rows.append(row)
    i, j, subs, dels, ins, pairs = len(ref), len(hyp), 0, 0, 0, []
    while i or j:
        if i and j and rows[i][j] == rows[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            if ref[i] == hyp[j]:
                pairs.append((i, j))
            else:
                subs += 1
        elif i and rows[i][j] == rows[i - 1][j] + 1:
            i, dels = i - 1, dels + 1
        else:
            j, ins = j - 1, ins + 1
    return subs, dels, ins, pairs


def reference(file: Path) -> dict[str, list[str]]:
    """Each ayah's words in phonemes, by "surah:ayah"."""
    ayahs = json.loads(file.read_text())["ayahs"]
    return {f"{a['s']}:{a['a']}": [a["p"][i:j] for i, j in zip(a["o"], [*a["o"][1:], len(a["p"])])] for a in ayahs}


def reference_sounds(words: list[str]) -> list[Sound]:
    return fold((c, n) for n, word in enumerate(words) for c in word)


def recited(words: list[str], heard: str) -> list[tuple[int, int]]:
    """The (first, last) word runs that best explain `heard`: the passage to its end, going back where that pays."""
    ref = reference_sounds(words)
    n = len(ref)
    starts = [i for i in range(n) if i == 0 or ref[i][1] != ref[i - 1][1]]
    ends = [i for i in range(n) if i == n - 1 or ref[i][1] != ref[i + 1][1]]

    def settle(cost: list[float], back: list) -> None:
        def skip() -> None:
            for k in range(1, n + 1):
                if cost[k - 1] + 1 < cost[k]:
                    cost[k], back[k] = cost[k - 1] + 1, back[k - 1]

        skip()
        best, source = float("inf"), None
        for w in reversed(range(len(starts))):
            if cost[ends[w] + 1] < best:
                best, source = cost[ends[w] + 1], (back[ends[w] + 1], ref[ends[w]][1], ref[starts[w]][1])
            if best + JUMP_BACK < cost[starts[w]]:
                # Standing before word w again: its first sound is still to come.
                cost[starts[w]], back[starts[w]] = best + JUMP_BACK, (source[0], source[1], ref[starts[w]][1])
        skip()

    cost, back = [float(k) for k in range(n + 1)], [None] * (n + 1)
    settle(cost, back)
    for c in heard:
        diagonal = [cost[k - 1] + (ref[k - 1][0] != c) for k in range(1, n + 1)]
        stay = [x + 1 for x in cost]
        cost, back = (
            [stay[0]] + [min(d, s) for d, s in zip(diagonal, stay[1:])],
            [back[0]] + [back[k - 1] if diagonal[k - 1] <= stay[k] else back[k] for k in range(1, n + 1)],
        )
        settle(cost, back)
    runs, last, node = [], ref[-1][1], back[n]
    while node:
        runs.append((node[2], last))
        node, last = node[0], node[1]
    return [(0, last), *reversed(runs)]


def said(words: list[str], runs: list[tuple[int, int]]) -> list[str]:
    return [w for first, last in runs for w in words[first : last + 1]]


def fit(job: tuple[str, list[str], list[str]]) -> tuple[str, list[str]]:
    key, words, heard = job
    paths = [said(words, recited(words, h)) for h in heard]
    return key, min(paths, key=lambda p: sum(distance(spell(reference_sounds(p)), h) for h in heard))


def main() -> None:
    out = Path(sys.argv[1])
    words = reference(out / "ref-v2.json")
    v6_words = reference(ROOT / "packages/core/assets/ref-v6-45.json")
    same = sum(spell(reference_sounds(words[k])) == spell(reference_sounds(v6_words[k])) for k in words)
    print(f"references: the same folded spelling on {same} of {len(words)} ayahs\n")

    def load(condition: str) -> dict[str, dict]:
        files = {name: out / f"{condition}.{name}.json" for name in ("v1", "v6", "v6-reset")}
        return {name: json.loads(f.read_text()) for name, f in files.items() if f.exists()}

    truth: dict[str, list[str]] = {}
    for condition in ("passages", "lookalikes"):
        runs = load(condition)
        jobs = [
            (key, [w for ayah in key.split()[1:] for w in words[ayah]], [spell(fold(runs[m][key])) for m in ("v1", "v6")])
            for key in runs.get("v1", {})
        ]
        with ProcessPoolExecutor() as pool:
            truth |= dict(pool.map(fit, jobs))

    print("| condition | listener | takes | phonemes | PER | substituted | missed | added | words exact | PER - v1 (95%) | later than v1 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for condition in ("passages", "lookalikes", "pink", "behind"):
        scored: dict[str, dict] = {}
        for name, takes in load(condition).items():
            scored[name] = {}
            for key, phonemes in takes.items():
                ref, hyp = reference_sounds(truth[key]), fold(phonemes)
                subs, dels, ins, pairs = align(spell(ref), spell(hyp))
                missing = [n for _, n in ref]
                for i, _ in pairs:
                    missing.remove(ref[i][1])
                scored[name][key] = {
                    "n": len(ref), "subs": subs, "dels": dels, "ins": ins, "errors": subs + dels + ins,
                    "words": len({n for _, n in ref}), "wrong": len(set(missing)), "at": {i: hyp[j][1] for i, j in pairs},
                }
        for name, takes in scored.items():
            total = {k: sum(t[k] for t in takes.values()) for k in ("n", "subs", "dels", "ins", "errors", "words", "wrong")}
            versus, late = "", ""
            if name != "v1":
                v1, keys, rng = scored["v1"], list(takes), random.Random(1)
                draws = []
                for _ in range(1000):
                    pick = rng.choices(keys, k=len(keys))
                    draws.append(100 * sum(takes[k]["errors"] - v1[k]["errors"] for k in pick) / sum(v1[k]["n"] for k in pick))
                draws.sort()
                versus = f"{draws[25]:+.2f} to {draws[974]:+.2f}"
                lags = [40 * (t - v1[k]["at"][i]) for k in keys for i, t in takes[k]["at"].items() if i in v1[k]["at"]]
                late = f"{statistics.median(lags):.0f} ms"
            print(
                f"| {condition} | {name} | {len(takes)} | {total['n']} | {100 * total['errors'] / total['n']:.2f}% | {total['subs']} "
                f"| {total['dels']} | {total['ins']} | {100 * (1 - total['wrong'] / total['words']):.1f}% | {versus} | {late} |"
            )


if __name__ == "__main__":
    main()
