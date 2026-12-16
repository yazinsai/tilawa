"""Long-context madd recall benchmark (`madd-recall-v1`) on Modal.

Builds paired realistic madd mistakes (error + matched unedited control) on 35-75 s clean passages
from the 32 held-out studio reciters (16 practice, 16 exam), plus real learner madd slices from
`/help/v1`, `obadx/qdat_bench` (Apache-2.0) and Mendeley Al-Ikhlas (CC BY 4.0).

    modal run modal/madd_recall.py --stage build --pilot
    modal run modal/madd_recall.py --stage all
    modal run modal/madd_recall.py --stage decode
    modal run modal/madd_recall.py --stage score --ref HEAD
    modal run modal/madd_recall.py --stage score --ref 9519fd27

All audio and decoded evidence live on the `tilawa-lab` volume under `data/madd-recall-v1/` (or
`data/madd-recall-v1-pilot/` for `--pilot`). Nothing private or audio-bearing is committed to git.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "modal")]
import lab_run  # noqa: E402

SR = 16_000
SEED = 20261210
TIERS = ("lite", "full")
MODELS_DIR = Path("/lab/data/pron-ff-v1/models")
# XLS-R-1B (Apache-2.0) has a local CNN frontend whose CTC onsets lock to physical acoustic onsets
# within 0-40 ms even on 3 s madds and ayah-final aarids (w2v-bert CTC drifts +0.4 to +1.5 s mid-vowel).
DEFAULT_CKPT = "/teacher/runs/super-teacher-v3-xlsr1b-p2/ckpt_avg3.pt"
PAUSE_S = 0.25
MIN_PASSAGE_S = 35.0
MAX_PASSAGE_S = 75.0
MAX_AYAHS = 12
MIN_TABII_BEFORE = 10  # >=10 medial tabii strictly before target word so minVowels=5 always warms up
MIN_TAIL_S = 0.45  # >=450 ms after target word so rightContext=10 (200 ms) always lands
CTC_LAG_MS = 20.0  # approximate CTC emission lag relative to physical acoustic onset

# Subtypes: (name, per_split_quota, max_per_reciter_per_subtype)
# Total full synthetic pairs = sum(per_split_quota) * 2 splits = 150 * 2 = 300 pairs.
SUBTYPE_SPECS: list[tuple[str, int, int]] = [
    ("shortened:muttasil", 20, 3),
    ("shortened:lazim", 15, 3),
    ("shortened:munfasil_qasr", 15, 3),
    ("shortened:munfasil_dropped", 15, 3),
    ("shortened:tabii_medial", 20, 3),
    ("shortened:tabii_final", 15, 3),
    ("overheld:tabii_medial", 15, 3),
    ("shortened:aarid", 15, 3),
    ("lengthened:short_vowel", 20, 3),
]

SUBTYPE_MADD_CLASS = {
    "shortened:muttasil": "muttasil",
    "shortened:lazim": "lazim",
    "shortened:munfasil_qasr": "munfasil",
    "shortened:munfasil_dropped": "munfasil",
    "shortened:tabii_medial": "tabii",
    "shortened:tabii_final": "tabii",
    "overheld:tabii_medial": "tabii",
    "shortened:aarid": "aarid",
    "lengthened:short_vowel": "short",
}

SUBTYPE_MADD_CODE = {
    "shortened:muttasil": "3",
    "shortened:lazim": "4",
    "shortened:munfasil_qasr": "2",
    "shortened:munfasil_dropped": "2",
    "shortened:tabii_medial": "1",
    "shortened:tabii_final": "1",
    "overheld:tabii_medial": "1",
    "shortened:aarid": "5",
    "lengthened:short_vowel": "0",
}

build_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.8.0",
        "torchaudio==2.8.0",
        "transformers==4.55.2",
        "huggingface_hub>=0.30.0",
        "soundfile>=0.12.1",
        "soxr>=0.5.0",
        "numpy>=1.26.0",
        "scipy>=1.13",
    )
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("lab_run")
    .add_local_file(ROOT / "packages/core/assets/ref-v3.json", "/repo/packages/core/assets/ref-v3.json")
    .add_local_file(ROOT / "modal/v2_teacher_extract.py", "/repo/modal/v2_teacher_extract.py")
)
for _name in (
    "v2_e3pp",
    "v2_phone_aug",
    "splice",
    "v2_teacher_model",
    "v2_training_data",
    "v3_teacher_ensemble",
    "v3_pronun_bench",
    "v3_pronun_bench_render",
):
    build_image = build_image.add_local_file(ROOT / f"tools/{_name}.py", f"/repo/tools/{_name}.py")

app = modal.App("tilawa-madd-recall")
app.include(lab_run.app)
lab_vol = modal.Volume.from_name("tilawa-lab")
teacher_vol = modal.Volume.from_name("tilawa-v2-teacher")
hf_vol = modal.Volume.from_name("tilawa-hf-cache")
private_vol = modal.Volume.from_name("tilawa-private-eval")
help_vol = modal.Volume.from_name("tilawa-help")


def sha_hex(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_wav_pcm16(path: Path, x) -> float:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(np.nan_to_num(x), -1.0, 1.0) * 32767.0).astype("<i2")
    tmp = path.with_suffix(".wav.tmp")
    with wave.open(str(tmp), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())
    tmp.replace(path)
    return round(len(pcm) / SR, 3)


def read_wav_f32(path: Path, start_s: float | None = None, end_s: float | None = None):
    import numpy as np

    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        if sr != SR or ch != 1 or sw != 2:
            raw = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                check=True,
                capture_output=True,
            ).stdout
            arr = np.frombuffer(raw, np.float32).copy()
            if start_s is not None or end_s is not None:
                a = max(0, int(round((start_s or 0.0) * SR)))
                b = min(len(arr), int(round((end_s if end_s is not None else len(arr) / SR) * SR)))
                return arr[a:b].copy()
            return arr
        a = max(0, int(round((start_s or 0.0) * sr)))
        b = min(n, int(round((end_s if end_s is not None else n / sr) * sr)))
        w.setpos(a)
        pcm = np.frombuffer(w.readframes(max(0, b - a)), dtype="<i2")
        return (pcm.astype(np.float32) / 32768.0).copy()


def _lowband_env(x):
    """5 ms frame energy below 1500 Hz (captures vowel voicing cleanly)."""
    import numpy as np
    from scipy.signal import butter, sosfiltfilt

    if len(x) < 160:
        return np.abs(x)
    sos = butter(4, 1500.0, btype="low", fs=SR, output="sos")
    lo = sosfiltfilt(sos, x.astype(np.float64))
    hop = int(0.005 * SR)  # 80 samples = 5 ms
    n = max(1, len(lo) // hop)
    frames = lo[: n * hop].reshape(n, hop)
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)


def _find_pitch_locked_cut(x, c_left: int, c_right: int, search: int = 160, win: int = 240) -> int:
    """Shift `c_right` by up to +-search samples (10 ms) to maximize normalized correlation with `c_left`."""
    import numpy as np

    n = len(x)
    h = win // 2
    if c_left - h < 0 or c_left + h > n:
        return c_right
    tmpl = x[c_left - h : c_left + h].astype(np.float64)
    tmpl = tmpl - tmpl.mean()
    tn = float(np.linalg.norm(tmpl))
    if tn < 1e-6:
        return c_right
    lo = max(h, c_right - search)
    hi = min(n - h, c_right + search)
    if hi <= lo:
        return c_right
    best_pos, best_corr = c_right, -2.0
    for pos in range(lo, hi + 1, 2):
        seg = x[pos - h : pos + h].astype(np.float64)
        seg = seg - seg.mean()
        sn = float(np.linalg.norm(seg))
        if sn < 1e-6:
            continue
        c = float(np.dot(tmpl, seg) / (tn * sn))
        if c > best_corr:
            best_corr, best_pos = c, pos
    return best_pos


def edit_vowel_span(x, t0_ms: float, t1_ms: float, target_ms: float) -> tuple[Any, dict[str, Any]]:
    """Shorten or lengthen the steady vowel span inside `[t0_ms, t1_ms]` to hit `target_ms`.

    - Shortening removes the steady middle with a pitch-locked raised-cosine crossfade, keeping
      both consonant-vowel transitions untouched and avoiding WSOLA artifacts at 4-6x compression.
    - Lengthening extracts the steadiest voiced interior core and extends it via WSOLA `tempo`,
      preserving both edge transitions and crossfading back cleanly.
    """
    import numpy as np
    from splice import join
    from v2_phone_aug import tempo

    orig_ms = t1_ms - t0_ms
    n = len(x)
    # Shift by CTC emission lag so [a_phys, b_phys] centers on the acoustic vowel body.
    a_phys = max(0, int(round((t0_ms - CTC_LAG_MS) * SR / 1000.0)))
    b_phys = min(n, int(round((t1_ms - CTC_LAG_MS) * SR / 1000.0)))
    span = b_phys - a_phys
    if span < int(0.035 * SR):
        raise ValueError(f"vowel span too short ({span / SR * 1000:.1f} ms)")

    if target_ms < orig_ms:
        remove_n = int(round((orig_ms - target_ms) * SR / 1000.0))
        min_keep_each = int(round(min(0.025, max(0.015, target_ms / 1000.0 * 0.35)) * SR))
        max_remove = span - 2 * min_keep_each
        if max_remove <= int(0.020 * SR):
            raise ValueError(f"cannot shorten {orig_ms:.0f} ms to {target_ms:.0f} ms safely")
        remove_n = min(remove_n, max_remove)
        mid = (a_phys + b_phys) // 2
        c_left = max(a_phys + min_keep_each, mid - remove_n // 2)
        c_right = min(b_phys - min_keep_each, c_left + remove_n)
        c_right_locked = _find_pitch_locked_cut(x, c_left, c_right, search=160, win=240)
        # Keep c_right_locked strictly inside vowel and preserving sign of shortening
        c_right_locked = max(c_left + int(0.015 * SR), min(b_phys - min_keep_each, c_right_locked))
        fade = int(round(min(0.020, max(0.008, target_ms / 1000.0 * 0.25)) * SR))
        fade = min(fade, c_left - a_phys, b_phys - c_right_locked, 320)
        fade = max(fade, 64)
        half = fade // 2
        left_part = x[: c_left + half]
        right_part = x[c_right_locked - half :]
        y = join(left_part, right_part, 2 * half).astype(np.float32)
        actual_delta_ms = round((len(y) - len(x)) * 1000.0 / SR, 1)
        return y, {
            "op": "excise_mid",
            "origMs": round(orig_ms, 1),
            "targetMs": round(target_ms, 1),
            "expectedAfterMs": round(orig_ms + actual_delta_ms, 1),
            "deltaMs": actual_delta_ms,
            "cutSpanMs": [round(c_left * 1000.0 / SR, 1), round(c_right_locked * 1000.0 / SR, 1)],
        }

    # Lengthening: extract pure steady voiced interior core and WSOLA-stretch it.
    add_n = int(round((target_ms - orig_ms) * SR / 1000.0))
    # Locate peak low-band voiced region inside the vowel so short vowels stretch pure vowel formants.
    sub = x[a_phys:b_phys]
    env = _lowband_env(sub)
    hop = int(0.005 * SR)
    margin_f = max(1, int(0.15 * len(env)))
    inner = env[margin_f : max(margin_f + 1, len(env) - margin_f)]
    peak_idx = margin_f + int(np.argmax(inner))
    peak_sample = a_phys + peak_idx * hop + hop // 2

    core_len = max(int(0.036 * SR), min(int(0.60 * span), int(0.160 * SR)))
    core_len = min(core_len, max(int(0.030 * SR), span - int(0.016 * SR)))
    core_a = max(a_phys + int(0.008 * SR), min(b_phys - int(0.008 * SR) - core_len, peak_sample - core_len // 2))
    core_b = core_a + core_len
    if core_b - core_a < int(0.028 * SR):
        raise ValueError(f"vowel core too short ({(core_b - core_a) / SR * 1000:.1f} ms)")

    desired_core = core_len + add_n
    factor = core_len / desired_core  # tempo factor < 1 stretches
    win = 256 if core_len >= 640 else 192
    tol = 128 if core_len >= 640 else 96
    stretched = tempo(x[core_a:core_b], factor, win=win, tol=tol)[0]
    fade = min(int(0.010 * SR), core_a - a_phys, b_phys - core_b, len(stretched) // 4)
    fade = max(32, fade)
    # Crossfade stretched core smoothly into surrounding untouched vowel transitions.
    left_seam = x[core_a - fade : core_a]
    right_seam = x[core_b : core_b + fade]
    piece = np.concatenate([left_seam, stretched, right_seam]).astype(np.float32)
    y = join(join(x[: core_a + fade], piece, 2 * fade), x[core_b - fade :], 2 * fade).astype(np.float32)
    actual_delta_ms = round((len(y) - len(x)) * 1000.0 / SR, 1)
    return y, {
        "op": "wsola_core",
        "origMs": round(orig_ms, 1),
        "targetMs": round(target_ms, 1),
        "expectedAfterMs": round(orig_ms + actual_delta_ms, 1),
        "deltaMs": actual_delta_ms,
        "coreSpanMs": [round(core_a * 1000.0 / SR, 1), round(core_b * 1000.0 / SR, 1)],
        "stretchRatio": round(desired_core / core_len, 2),
    }


def _extract_onsets(path_40ms: list[int], n_tokens: int) -> tuple[list[int], list[int]]:
    starts = [-1] * n_tokens
    ends = [-1] * n_tokens
    for t, st in enumerate(path_40ms):
        if st % 2 == 1:
            k = st // 2
            if starts[k] == -1:
                starts[k] = t
            ends[k] = t + 1
    return starts, ends


def _no_vowel_gap(x, t0_ms: float, t1_ms: float) -> bool:
    """True when there is no deep pause (>18 dB drop below vowel peak for >=60 ms) inside `[t0_ms, t1_ms]`."""
    import numpy as np

    a = max(0, int(round((t0_ms - CTC_LAG_MS) * SR / 1000.0)))
    b = min(len(x), int(round((t1_ms - CTC_LAG_MS) * SR / 1000.0)))
    if b - a < int(0.08 * SR):
        return True
    env = _lowband_env(x[a:b])
    pk = float(np.percentile(env, 90))
    if pk < 1e-4:
        return False
    # Ignore 20 ms at edges where consonant transitions happen.
    mid = env[4:-4] if len(env) > 10 else env
    low = mid < pk * 0.12  # ~ -18.4 dB
    run, max_run = 0, 0
    for v in low:
        run = run + 1 if v else 0
        max_run = max(max_run, run)
    return max_run < 12  # < 60 ms silence


def _ref_info(ref_doc: dict[str, Any]):
    by_sa = {(int(a["s"]), int(a["a"])): a for a in ref_doc["ayahs"]}
    consonants = frozenset(v["char"] for v in ref_doc["inventory"]["vocab"] if v["category"] == "consonant")
    return by_sa, consonants


def _ayah_sites(ay: dict[str, Any], s: int, a: int, ayah_words_align: dict[int, dict[str, Any]], n_words: int):
    """Yield candidate target sites inside one ayah: (word_1based, char_idx, subtype, is_final)."""
    p, m, o = ay["p"], ay["aux"]["madd"], ay["o"]
    for wi in range(len(o)):
        w1 = wi + 1
        wa = ayah_words_align.get(w1)
        if not wa or wa.get("score", 0.0) < 0.85:
            continue
        lo = o[wi]
        hi = o[wi + 1] - 1 if wi + 1 < len(o) else len(p)
        wchars = p[lo:hi]
        wmadd = m[lo:hi]
        # Gap to next word inside the same ayah (None if ayah-final).
        nxt_wa = ayah_words_align.get(w1 + 1) if w1 < n_words else None
        connected_next = nxt_wa is not None and (nxt_wa["startS"] - wa["endS"]) < 0.15 and nxt_wa.get("score", 0.0) >= 0.85
        for ci, (ch, mc) in enumerate(zip(wchars, wmadd)):
            is_final = ci == len(wchars) - 1
            if ch in "AIU" and mc != "0":
                if mc == "3" and not is_final:
                    yield (w1, ci, "shortened:muttasil", False)
                elif mc == "4" and not is_final:
                    yield (w1, ci, "shortened:lazim", False)
                elif mc == "2":
                    if not is_final or connected_next:
                        yield (w1, ci, "shortened:munfasil_qasr", is_final)
                        yield (w1, ci, "shortened:munfasil_dropped", is_final)
                elif mc == "1":
                    if not is_final:
                        yield (w1, ci, "shortened:tabii_medial", False)
                        yield (w1, ci, "overheld:tabii_medial", False)
                    elif connected_next:
                        yield (w1, ci, "shortened:tabii_final", True)
                elif mc == "5" and not is_final and w1 == n_words:
                    yield (w1, ci, "shortened:aarid", False)
            elif ch in "aiu" and mc == "0" and 0 < ci < len(wchars) - 1:
                # Word-medial short vowel flanked by consonants (cleanest acoustic lengthening target)
                if wchars[ci - 1] not in "aiuAIU" and wchars[ci + 1] not in "aiuAIU":
                    yield (w1, ci, "lengthened:short_vowel", False)


def _count_medial_tabii(ay: dict[str, Any]) -> int:
    p, m, o = ay["p"], ay["aux"]["madd"], ay["o"]
    n = 0
    for wi in range(len(o)):
        lo, hi = o[wi], (o[wi + 1] - 1 if wi + 1 < len(o) else len(p))
        for i in range(lo, hi - 1):
            if p[i] in "AIU" and m[i] == "1":
                n += 1
    return n


def _select_candidates(catalog: dict[str, Any], by_sa: dict[tuple[int, int], dict], data_dir: Path, pilot: bool):
    """Scan all 640 aligned studio surahs and propose candidate (passage, target_site) entries per (split, subtype)."""
    rng = random.Random(SEED)
    # Build per-(split, subtype, readId) pools of candidate sites inside 35-75 s clean passages.
    pools: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)

    items = list(catalog["items"])
    rng.shuffle(items)

    for it in items:
        al = json.loads((data_dir / it["align"]).read_text())
        s = int(it["surah"])
        rid = int(it["readId"])
        split = it["split"]
        ayahs = [a for a in al["ayahs"] if not a["excluded"]]
        if len(ayahs) < 2:
            continue
        every = {int(a["ayah"]): a for a in al["ayahs"]}
        words_by_ayah: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
        for w in al.get("words") or []:
            words_by_ayah[int(w["ayah"])][int(w["word"])] = w

        # Split clean ayahs into maximal consecutive runs.
        runs: list[list[dict[str, Any]]] = []
        for a in ayahs:
            if runs and int(a["ayah"]) == int(runs[-1][-1]["ayah"]) + 1:
                runs[-1].append(a)
            else:
                runs.append([a])

        for run in runs:
            if run[-1]["endS"] - run[0]["startS"] < MIN_PASSAGE_S:
                continue
            tabii_counts = [_count_medial_tabii(by_sa[(s, int(a["ayah"]))]) for a in run]
            # For each ayah idx in run that has >= MIN_TABII_BEFORE medial tabii earlier in the run
            for ti in range(1, len(run)):
                # Find earliest start idx `si` keeping duration in [MIN_PASSAGE_S, MAX_PASSAGE_S] and <= MAX_AYAHS
                # Prefer a window ending at `ti` or `ti + 1` (leaving tail audio after target word).
                ei = ti + 1 if ti + 1 < len(run) and (run[ti + 1]["endS"] - run[ti]["endS"]) < 25.0 else ti
                # Walk si backward from ti-1 until >= MIN_TABII_BEFORE tabii AND >= MIN_PASSAGE_S
                si = ti - 1
                tb = tabii_counts[si]
                while si > 0 and (tb < MIN_TABII_BEFORE or run[ei]["endS"] - run[si]["startS"] < MIN_PASSAGE_S):
                    if ei - (si - 1) + 1 > MAX_AYAHS:
                        break
                    if run[ei]["endS"] - run[si - 1]["startS"] > MAX_PASSAGE_S:
                        break
                    si -= 1
                    tb += tabii_counts[si]
                dur = run[ei]["endS"] - run[si]["startS"]
                if tb < MIN_TABII_BEFORE or dur < MIN_PASSAGE_S or dur > MAX_PASSAGE_S:
                    continue
                t_ayah = int(run[ti]["ayah"])
                ay = by_sa[(s, t_ayah)]
                n_w = len(ay["w"])
                wa_map = words_by_ayah.get(t_ayah, {})
                if len(wa_map) != n_w:
                    continue
                prev_a = every.get(int(run[si]["ayah"]) - 1)
                nxt_a = every.get(int(run[ei]["ayah"]) + 1)
                p_start = max(run[si]["startS"] - 0.25, prev_a["endS"] if prev_a else 0.0, 0.0)
                p_end = min(run[ei]["endS"] + 0.50, nxt_a["startS"] - 0.05 if nxt_a else al["durationS"], al["durationS"])
                a0, a1 = int(run[si]["ayah"]), int(run[ei]["ayah"])
                base_id = f"{split}-{rid}-{s:03d}-{a0:03d}-{a1:03d}"

                for w1, ci, subtype, is_final in _ayah_sites(ay, s, t_ayah, wa_map, n_w):
                    wa = wa_map[w1]
                    if p_end - wa["endS"] < MIN_TAIL_S:
                        continue
                    pools[(split, subtype, rid)].append(
                        {
                            "baseId": base_id,
                            "split": split,
                            "readId": rid,
                            "reciter": it["reciter"],
                            "src": it["audio"],
                            "align": it["align"],
                            "surah": s,
                            "fromAyah": a0,
                            "toAyah": a1,
                            "startS": round(p_start, 3),
                            "endS": round(p_end, 3),
                            "subtype": subtype,
                            "site": {"surah": s, "ayah": t_ayah, "word": w1, "pos": ci},
                            "isFinal": is_final,
                            "tabiiBefore": tb,
                        }
                    )

    # Round-robin across reciters to pick a rich oversampled candidate shortlist for teacher alignment.
    shortlist: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    hard_subtypes = {"shortened:lazim", "shortened:aarid", "shortened:tabii_final"}
    for split in ("practice", "exam"):
        for subtype, quota, _max_r in SUBTYPE_SPECS:
            mult = 7 if subtype in hard_subtypes else 4
            need = (10 if pilot else quota * mult)
            rids = sorted({rid for (sp, sub, rid) in pools if sp == split and sub == subtype})
            rng.shuffle(rids)
            for rid in rids:
                rng.shuffle(pools[(split, subtype, rid)])
            idx_map = {rid: 0 for rid in rids}
            picked = []
            used_base_word = set()
            while len(picked) < need and rids:
                progressed = False
                for rid in list(rids):
                    cands = pools[(split, subtype, rid)]
                    while idx_map[rid] < len(cands):
                        cand = cands[idx_map[rid]]
                        idx_map[rid] += 1
                        key = (cand["baseId"], cand["site"]["ayah"], cand["site"]["word"], cand["site"]["pos"])
                        if key in used_base_word:
                            continue
                        used_base_word.add(key)
                        picked.append(cand)
                        progressed = True
                        break
                    if len(picked) >= need:
                        break
                if not progressed:
                    break
            shortlist[(split, subtype)] = picked
    return shortlist


def _target_duration_ms(subtype: str, orig_ms: float, t_ms: float, s_ms: float, rng: random.Random) -> float | None:
    """Return realistic target vowel duration (ms) for `subtype`, or None if source doesn't meet natural precondition."""
    if subtype == "shortened:muttasil":
        if orig_ms < max(2.2 * t_ms, 450.0):
            return None
        return rng.uniform(0.88, 1.05) * t_ms
    if subtype == "shortened:lazim":
        if orig_ms < max(2.5 * t_ms, 550.0):
            return None
        return rng.uniform(0.88, 1.05) * t_ms
    if subtype == "shortened:munfasil_qasr":
        if orig_ms < max(2.2 * t_ms, 450.0):
            return None
        return rng.uniform(0.88, 1.05) * t_ms
    if subtype == "shortened:munfasil_dropped":
        if orig_ms < max(1.8 * t_ms, 380.0):
            return None
        return max(65.0, min(0.45 * t_ms, rng.uniform(0.85, 1.15) * s_ms))
    if subtype == "shortened:tabii_medial":
        if not (0.70 * t_ms <= orig_ms <= 1.65 * t_ms) or orig_ms < 160.0:
            return None
        tgt = max(60.0, min(0.45 * t_ms, rng.uniform(0.80, 1.10) * s_ms))
        return tgt if orig_ms - tgt >= 80.0 else None
    if subtype == "shortened:tabii_final":
        if not (0.70 * t_ms <= orig_ms <= 2.40 * t_ms) or orig_ms < 160.0:
            return None
        tgt = max(60.0, min(0.45 * t_ms, rng.uniform(0.80, 1.10) * s_ms))
        return tgt if orig_ms - tgt >= 80.0 else None
    if subtype == "overheld:tabii_medial":
        if not (0.70 * t_ms <= orig_ms <= 1.45 * t_ms) or orig_ms < 150.0:
            return None
        return rng.uniform(3.2, 4.2) * t_ms
    if subtype == "shortened:aarid":
        if orig_ms < max(1.6 * t_ms, 340.0):
            return None
        tgt = max(65.0, min(0.45 * t_ms, rng.uniform(0.85, 1.15) * s_ms))
        return tgt if orig_ms - tgt >= 150.0 else None
    if subtype == "lengthened:short_vowel":
        if not (0.50 * s_ms <= orig_ms <= 1.65 * s_ms) or not (40.0 <= orig_ms <= 165.0):
            return None
        return max(orig_ms + 180.0, rng.uniform(1.10, 1.55) * t_ms)
    raise ValueError(f"unknown subtype {subtype}")


def _build_real_slices(out_dir: Path, by_sa: dict[tuple[int, int], dict]) -> list[dict[str, Any]]:
    """Prepare real learner madd slices from /help/v1, obadx/qdat_bench (Apache-2.0), and Al-Ikhlas (CC BY 4.0)."""
    import numpy as np

    cases: list[dict[str, Any]] = []
    real_dir = out_dir / "real"
    warm_dir = out_dir / "real_warmed"
    real_dir.mkdir(parents=True, exist_ok=True)
    warm_dir.mkdir(parents=True, exist_ok=True)

    # 1. /help/v1 audited madd clips (7 error clips: 4 muttasil, 3 lazim) + matched clean controls
    help_root = Path("/help")
    help_rows = [json.loads(l) for l in (help_root / "labels.jsonl").read_text().splitlines() if l.strip()]
    by_spk = defaultdict(list)
    for r in help_rows:
        if not r.get("excluded"):
            by_spk[r["speaker"]].append(r)

    clean_all = [r for r in help_rows if not r.get("excluded") and r.get("kind") == "none" and not r.get("events")]
    madd_help = [
        r for r in help_rows if not r.get("excluded") and any(e.get("errorClass") == "madd_natural" for e in (r.get("events") or []))
    ]
    used_ctl = set()
    for r in sorted(madd_help, key=lambda x: x["id"]):
        ev = next(e for e in r["events"] if e.get("errorClass") == "madd_natural")
        loc = ev["location"]
        s, a, w1 = int(loc["surah"]), int(loc["ayah"]), int(loc["word"])
        ay = by_sa[(s, a)]
        lo = ay["o"][w1 - 1]
        hi = ay["o"][w1] - 1 if w1 < len(ay["o"]) else len(ay["p"])
        m_codes = set(ay["aux"]["madd"][lo:hi]) - {"0"}
        sub = "real:help_lazim" if "4" in m_codes else "real:help_muttasil" if "3" in m_codes else "real:help_other"
        pid = f"real-help-{r['id']}"
        eid = f"{pid}.e"
        x_err = read_wav_f32(help_root / r["wav"])
        dur_e = write_wav_pcm16(real_dir / f"{eid}.wav", x_err)
        a_nums = [int(x.split(":")[1]) for x in r["ayahs"]]
        cases.append(
            {
                "id": eid,
                "set": "real",
                "slice": "real_help_standalone",
                "split": r["split"],
                "kind": "error",
                "subtype": sub,
                "pairId": pid,
                "reciter": f"help:{r['speaker'][:10]}",
                "surah": s,
                "fromAyah": min(a_nums),
                "toAyah": max(a_nums),
                "site": {"surah": s, "ayah": a, "word": w1},
                "durationS": dur_e,
                "words": sum(len(by_sa[(s, an)]["w"]) for an in a_nums),
            }
        )
        # Matched clean control: prefer same speaker, else same split with matching word count
        spk_clean = [c for c in by_spk[r["speaker"]] if c.get("kind") == "none" and not c.get("events") and c["id"] != r["id"]]
        ctl = next((c for c in spk_clean if c["id"] not in used_ctl), None)
        if ctl is None:
            ctl = next((c for c in clean_all if c["split"] == r["split"] and c["id"] not in used_ctl), None)
        if ctl is not None:
            used_ctl.add(ctl["id"])
            cid = f"{pid}.c"
            x_ctl = read_wav_f32(help_root / ctl["wav"])
            dur_c = write_wav_pcm16(real_dir / f"{cid}.wav", x_ctl)
            cs = int(ctl["ayahs"][0].split(":")[0])
            ca_nums = [int(x.split(":")[1]) for x in ctl["ayahs"]]
            cases.append(
                {
                    "id": cid,
                    "set": "real",
                    "slice": "real_help_standalone",
                    "split": ctl["split"],
                    "kind": "control",
                    "subtype": sub,
                    "pairId": pid,
                    "reciter": f"help:{ctl['speaker'][:10]}",
                    "surah": cs,
                    "fromAyah": min(ca_nums),
                    "toAyah": max(ca_nums),
                    "site": {"surah": s, "ayah": a, "word": w1},
                    "durationS": dur_c,
                    "words": sum(len(by_sa[(cs, an)]["w"]) for an in ca_nums),
                }
            )
        # Warmed version for speakers who have >= 5 medial tabii in their own clean /help/v1 clips!
        warm_clips = sorted(spk_clean, key=lambda c: c["id"])
        warm_tabii = sum(_count_medial_tabii(by_sa[tuple(map(int, sa.split(":")))]) for c in warm_clips for sa in c["ayahs"])
        if warm_tabii >= 5:
            # Repeat the speaker's clean warmup once when 5-9 tabii so free-mode acquisition still leaves >=5 measured tabii.
            reps = 2 if warm_tabii < 10 else 1
            gap = np.zeros(int(0.5 * SR), dtype=np.float32)
            parts = []
            for _ in range(reps):
                for wc in warm_clips:
                    parts.append(read_wav_f32(help_root / wc["wav"]))
                    parts.append(gap)
            parts.append(x_err)
            stitched = np.concatenate(parts)
            wid = f"real-help-warm-{r['id']}.e"
            dur_w = write_wav_pcm16(warm_dir / f"{wid}.wav", stitched)
            cases.append(
                {
                    "id": wid,
                    "set": "real_warmed",
                    "slice": "real_help_warmed",
                    "split": r["split"],
                    "kind": "error",
                    "subtype": sub,
                    "pairId": f"real-help-warm-{r['id']}",
                    "reciter": f"help:{r['speaker'][:10]}",
                    "surah": s,
                    "fromAyah": min(a_nums),
                    "toAyah": max(a_nums),
                    "site": {"surah": s, "ayah": a, "word": w1},
                    "durationS": dur_w,
                    "words": sum(len(by_sa[(s, an)]["w"]) for an in a_nums),
                    "warmupTabii": warm_tabii,
                    "warmupAyahs": [sa for wc in warm_clips for sa in wc["ayahs"]],
                }
            )

    # 2. obadx/qdat_bench (Apache-2.0, 159 real learner clips of 5:109:8-15, already on tilawa-private-eval)
    qdat_root = Path("/private/phase5-inputs/qdat-bench")
    qdat_man = json.loads((qdat_root / "manifest.json").read_text())
    for it in qdat_man["items"]:
        qid = f"qdat-{it['id']}"
        x = read_wav_f32(qdat_root / it["audio"])
        dur = write_wav_pcm16(real_dir / f"{qid}.wav", x)
        span = it["refWordSpan"]
        s_ref, e_ref = span["start"], span["end"]
        cases.append(
            {
                "id": qid,
                "set": "real",
                "slice": "real_qdat",
                "split": "eval",
                "kind": "real_annotated",
                "subtype": "real:qdat_5_109",
                "pairId": None,
                "reciter": f"qdat:{it['speaker']}",
                "from": {"surah": int(s_ref["surah"]), "ayah": int(s_ref["ayah"]), "word": int(s_ref["word"])},
                "to": {"surah": int(e_ref["surah"]), "ayah": int(e_ref["ayah"]), "word": int(e_ref["word"])},
                "site": {"surah": int(s_ref["surah"]), "ayah": int(s_ref["ayah"]), "word": 11},  # لنا (munfasil)
                "durationS": dur,
                "words": int(e_ref["word"]) - int(s_ref["word"]) + 1,
                "qdatMeta": dict(it.get("tajweedLabels") or {}),
            }
        )

    # 3. Mendeley Al-Ikhlas (CC BY 4.0, 9 madd-related learner clips + 9 matched clean controls)
    ikhlas_root = Path("/lab/data/public/ikhlas")
    if (ikhlas_root / "manifest.json").exists():
        im = json.loads((ikhlas_root / "manifest.json").read_text())
        madd_ik = [
            it
            for it in im["items"]
            if any(any(w in e for w in ("مد", "طول", "إشباع", "قصر", "إطالة")) for e in (it.get("explanations") or []))
        ]
        clean_by_ref = defaultdict(list)
        for it in im["items"]:
            if it.get("label") == "correct":
                clean_by_ref[it["ref"]].append(it)
        used_ik = set()
        for it in madd_ik:
            s, a = map(int, it["ref"].split(":"))
            exps = " | ".join(it.get("explanations") or [])
            sub = "real:ikhlas_added_madd" if "إضافة مد" in exps else "real:ikhlas_madd_other"
            pid = f"ikhlas-{it['id']}"
            eid = f"{pid}.e"
            x = read_wav_f32(ikhlas_root / it["wav"])
            dur = write_wav_pcm16(real_dir / f"{eid}.wav", x)
            cases.append(
                {
                    "id": eid,
                    "set": "real",
                    "slice": "real_ikhlas",
                    "split": "dev",
                    "kind": "error",
                    "subtype": sub,
                    "pairId": pid,
                    "reciter": f"ikhlas:{it['speaker']}",
                    "surah": s,
                    "fromAyah": a,
                    "toAyah": a,
                    "site": {"surah": s, "ayah": a, "word": 0},  # whole ayah checked
                    "errorWords": it.get("error_words") or [],
                    "explanations": it.get("explanations") or [],
                    "durationS": dur,
                    "words": len(by_sa[(s, a)]["w"]),
                }
            )
            ctl = next((c for c in clean_by_ref[it["ref"]] if c["id"] not in used_ik), None)
            if ctl is not None:
                used_ik.add(ctl["id"])
                cid = f"{pid}.c"
                xc = read_wav_f32(ikhlas_root / ctl["wav"])
                durc = write_wav_pcm16(real_dir / f"{cid}.wav", xc)
                cases.append(
                    {
                        "id": cid,
                        "set": "real",
                        "slice": "real_ikhlas",
                        "split": "dev",
                        "kind": "control",
                        "subtype": sub,
                        "pairId": pid,
                        "reciter": f"ikhlas:{ctl['speaker']}",
                        "surah": s,
                        "fromAyah": a,
                        "toAyah": a,
                        "site": {"surah": s, "ayah": a, "word": 0},
                        "durationS": durc,
                        "words": len(by_sa[(s, a)]["w"]),
                    }
                )
    return cases


@app.function(
    image=build_image,
    volumes={
        "/lab": lab_vol,
        "/teacher": teacher_vol.read_only(),
        "/cache": hf_vol,
        "/private": private_vol.read_only(),
        "/help": help_vol.read_only(),
    },
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=2 * 3600,
)
def build_dataset(pilot: bool = False, ckpt: str = DEFAULT_CKPT) -> dict[str, Any]:
    """Align candidates with Teacher 1, synthesize realistic vowel edits, verify with Teacher 1, add real slices."""
    sys.path[:0] = ["/repo/tools", "/repo/modal"]
    import numpy as np
    import torch
    from v2_teacher_extract import teacher_batches
    from v2_teacher_model import WORD_BOUNDARY_ID, ctc_viterbi_align, decode_ref_v3_compact, encode_ref_v3_compact
    from v3_pronun_bench_render import control_check, run_forms
    from v3_teacher_ensemble import feature_extractor_for, greedy_ids, load_any_teacher

    lab_vol.reload()
    data_dir = Path("/lab/data")
    set_name = "madd-recall-v1-pilot" if pilot else "madd-recall-v1"
    out_dir = data_dir / set_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any prior build artifacts so decode/score never mix stale evidence with freshly synthesized WAVs.
    for stale in ("syn", "control", "real", "real_warmed", "evidence"):
        shutil.rmtree(out_dir / stale, ignore_errors=True)

    ref_doc = json.loads(Path("/repo/packages/core/assets/ref-v3.json").read_text())
    by_sa, consonants = _ref_info(ref_doc)
    catalog = json.loads((data_dir / "sources/mp3quran/catalog-v1.json").read_text())

    t0 = time.time()
    shortlist = _select_candidates(catalog, by_sa, data_dir, pilot)
    print(f"[{time.time() - t0:.1f}s] shortlist sizes:", {f"{k[0]}/{k[1]}": len(v) for k, v in sorted(shortlist.items())}, flush=True)

    # Load independent Teacher 1 on L40S
    device = torch.device("cuda")
    model, _ = load_any_teacher(ckpt, device)
    fe = feature_extractor_for(model)
    print(f"[{time.time() - t0:.1f}s] loaded teacher {ckpt}", flush=True)

    # Deduplicate ayahs to force-align across all shortlisted candidates:
    # We need (a) the target ayah of every shortlisted candidate, and (b) all ayahs of each candidate's base passage
    # to compute the reciter's true teacher-measured T_ms (median medial tabii) and S_ms (median medial short vowel).
    # Group by (src_audio, align_json) so we read each WAV once!
    align_cache: dict[str, dict[str, Any]] = {}
    ayah_jobs: dict[tuple[str, int, int], dict[str, Any]] = {}  # (src, surah, ayah) -> info
    for cands in shortlist.values():
        for c in cands:
            al = align_cache.get(c["align"])
            if al is None:
                al = json.loads((data_dir / c["align"]).read_text())
                align_cache[c["align"]] = al
            every = {int(a["ayah"]): a for a in al["ayahs"]}
            w_by_a = defaultdict(list)
            for w in al.get("words") or []:
                w_by_a[int(w["ayah"])].append(w)
            for a_num in range(c["fromAyah"], c["toAyah"] + 1):
                key = (c["src"], c["surah"], a_num)
                if key not in ayah_jobs and a_num in every:
                    ay_al = every[a_num]
                    ws = sorted(w_by_a[a_num], key=lambda w: int(w["word"]))
                    ayah_jobs[key] = {
                        "src": c["src"],
                        "surah": c["surah"],
                        "ayah": a_num,
                        "startS": max(0.0, ay_al["startS"] - 0.15),
                        "endS": min(al["durationS"], ay_al["endS"] + 0.15),
                        "words": ws,
                    }

    # Split each ayah into pause-bounded runs (so run_forms matches reciter pauses!) and collect waves for GPU batching.
    run_items: list[dict[str, Any]] = []
    run_waves: list[Any] = []
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for job in ayah_jobs.values():
        by_src[job["src"]].append(job)

    for src, jobs in sorted(by_src.items()):
        wav_full = read_wav_f32(data_dir / src)
        for job in jobs:
            s, a = job["surah"], job["ayah"]
            ws = job["words"]
            if len(ws) != len(by_sa[(s, a)]["w"]):
                continue
            # Split into pause-bounded runs inside the ayah
            i = 0
            while i < len(ws):
                j = i + 1
                while j < len(ws) and (ws[j]["startS"] - ws[j - 1]["endS"]) < PAUSE_S:
                    j += 1
                keys = [(s, a, int(ws[k]["word"])) for k in range(i, j)]
                try:
                    forms = run_forms(keys)
                except ValueError:
                    i = j
                    continue
                r0 = max(0.0, ws[i]["startS"] - 0.15)
                r1 = min(len(wav_full) / SR, ws[j - 1]["endS"] + 0.15)
                if r1 - r0 > 24.0:  # guard w2v-bert max window
                    i = j
                    continue
                seg = wav_full[int(r0 * SR) : int(r1 * SR)].copy()
                run_items.append({"src": src, "surah": s, "ayah": a, "keys": keys, "forms": forms, "startS": r0, "endS": r1})
                run_waves.append(seg)
                i = j

    print(f"[{time.time() - t0:.1f}s] aligning {len(run_items)} pause-bounded runs ({sum(len(w) for w in run_waves) / SR / 60:.1f} min) on GPU...", flush=True)

    # Batch teacher inference + exact onset extraction
    # Map (src, surah, ayah, word) -> {chars, aux, onsets_abs_s, next_onset_abs_s, greedy_ok}
    word_align: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    ayah_tabii_ms: dict[tuple[str, int, int], list[float]] = defaultdict(list)
    ayah_short_ms: dict[tuple[str, int, int], list[float]] = defaultdict(list)

    for idxs, out in teacher_batches(model, fe, run_waves, device=device, max_batch_s=90.0):
        lp = out["log_probs"].float().cpu()
        l40 = out["lengths_40ms"].tolist()
        l20 = out["lengths_20ms"].tolist()
        for bi, ri in enumerate(idxs):
            item = run_items[ri]
            label = "|".join(c for c, _ in item["forms"])
            tids = encode_ref_v3_compact(label)
            T40 = int(l40[bi])
            aln = ctc_viterbi_align(lp[bi, :T40], tids, T_20=int(l20[bi]))
            if aln.used_fallback:
                continue
            starts, _ends = _extract_onsets(aln.path_40ms, len(tids))
            if any(st < 0 for st in starts):
                continue
            heard = decode_ref_v3_compact(greedy_ids(lp[bi, :T40]))
            # Walk words and record exact onset-to-next-non-boundary-onset duration for every phone!
            tok_i = 0
            ph_off = 0
            for wi, (key, (chars, aux)) in enumerate(zip(item["keys"], item["forms"])):
                if wi:
                    tok_i += 1  # skip '|'
                n_ch = len(chars)
                w_starts_s = [item["startS"] + starts[tok_i + ci] * 0.040 for ci in range(n_ch)]
                w_next_s: list[float | None] = []
                for ci in range(n_ch):
                    nxt_ti = tok_i + ci + 1
                    while nxt_ti < len(tids) and tids[nxt_ti] == WORD_BOUNDARY_ID:
                        nxt_ti += 1
                    w_next_s.append(item["startS"] + starts[nxt_ti] * 0.040 if nxt_ti < len(tids) else None)
                per, w_edits = control_check(label, heard, (ph_off, ph_off + n_ch))
                word_align[(item["src"], key[0], key[1], key[2])] = {
                    "chars": chars,
                    "aux": aux,
                    "startsS": w_starts_s,
                    "nextS": w_next_s,
                    "wordEdits": w_edits,
                    "runPer": round(per, 4),
                    "runStartS": item["startS"],
                    "runEndS": item["endS"],
                    "runLabel": label,
                    "runWordIdx": wi,
                    "runKeys": item["keys"],
                }
                # Collect medial tabii & medial short durations for reciter baseline
                for ci in range(n_ch - 1):
                    if w_next_s[ci] is None:
                        continue
                    dur_ms = (w_next_s[ci] - w_starts_s[ci]) * 1000.0
                    if dur_ms <= 0 or dur_ms > 2000.0:
                        continue
                    if chars[ci] in "AIU" and aux["madd"][ci] == "1":
                        ayah_tabii_ms[(item["src"], item["surah"], item["ayah"])].append(dur_ms)
                    elif chars[ci] in "aiu" and aux["madd"][ci] == "0":
                        ayah_short_ms[(item["src"], item["surah"], item["ayah"])].append(dur_ms)
                tok_i += n_ch
                ph_off += n_ch

    print(f"[{time.time() - t0:.1f}s] aligned {len(word_align)} words", flush=True)

    # Now synthesize edits, verify each edit with Teacher 1, and keep until quota per (split, subtype) is met.
    rng = random.Random(SEED + 1)
    syn_dir = out_dir / "syn"
    ctl_dir = out_dir / "control"
    syn_dir.mkdir(parents=True, exist_ok=True)
    ctl_dir.mkdir(parents=True, exist_ok=True)

    wav_cache: dict[str, Any] = {}
    def get_wav(src: str):
        if src not in wav_cache:
            if len(wav_cache) > 8:
                wav_cache.clear()
            wav_cache[src] = read_wav_f32(data_dir / src)
        return wav_cache[src]

    # Pre-filter candidates using teacher alignments & natural duration rules, then batch teacher post-edit verification!
    proposed: list[dict[str, Any]] = []
    pre_drops: Counter[tuple[str, str]] = Counter()
    subtype_quota = {sub: (2 if pilot else q) for sub, q, _ in SUBTYPE_SPECS}
    subtype_max_rec = {sub: max_r for sub, _, max_r in SUBTYPE_SPECS}

    # We collect up to 3x quota valid edited clips first, verify them in GPU batches, then keep exact quota.
    for split in ("practice", "exam"):
        for subtype, _q, _mr in SUBTYPE_SPECS:
            target_n = subtype_quota[subtype] * 3
            got = 0
            rec_cand_cnt: Counter[int] = Counter()
            for c in shortlist[(split, subtype)]:
                if got >= target_n:
                    break
                if rec_cand_cnt[c["readId"]] >= subtype_max_rec[subtype] * 2:
                    continue
                s, a, w1, pos = c["site"]["surah"], c["site"]["ayah"], c["site"]["word"], c["site"]["pos"]
                wa = word_align.get((c["src"], s, a, w1))
                if not wa:
                    pre_drops[(subtype, "no_align")] += 1
                    continue
                if wa["wordEdits"] > 0 or wa["runPer"] > 0.10:
                    pre_drops[(subtype, "word_edits")] += 1
                    continue
                # Ensure recited form matches ref-v3 canonical at target pos
                ay = by_sa[(s, a)]
                lo = ay["o"][w1 - 1]
                hi = ay["o"][w1] - 1 if w1 < len(ay["o"]) else len(ay["p"])
                ref_chars = ay["p"][lo:hi]
                if wa["chars"] != ref_chars or pos >= len(wa["chars"]):
                    pre_drops[(subtype, "form_mismatch")] += 1
                    continue
                if wa["aux"]["madd"][pos] != SUBTYPE_MADD_CODE[subtype]:
                    pre_drops[(subtype, "madd_code_mismatch")] += 1
                    continue
                t0_abs = wa["startsS"][pos]
                t1_abs = wa["nextS"][pos]
                if t1_abs is None or t1_abs <= t0_abs:
                    pre_drops[(subtype, "no_next_onset")] += 1
                    continue

                # Compute reciter's own T_ms & S_ms across this passage's aligned ayahs
                p_tabii = [v for an in range(c["fromAyah"], c["toAyah"] + 1) for v in ayah_tabii_ms.get((c["src"], s, an), ())]
                p_short = [v for an in range(c["fromAyah"], c["toAyah"] + 1) for v in ayah_short_ms.get((c["src"], s, an), ())]
                if len(p_tabii) < 8 or len(p_short) < 15:
                    pre_drops[(subtype, "low_baseline")] += 1
                    continue
                t_ms = statistics.median(p_tabii)
                s_ms = statistics.median(p_short)
                orig_ms = (t1_abs - t0_abs) * 1000.0
                tgt_ms = _target_duration_ms(subtype, orig_ms, t_ms, s_ms, rng)
                if tgt_ms is None:
                    pre_drops[(subtype, "dur_precond")] += 1
                    continue

                wav_full = get_wav(c["src"])
                # Slice passage [startS, endS]
                p0 = max(0, int(round(c["startS"] * SR)))
                p1 = min(len(wav_full), int(round(c["endS"] * SR)))
                passage_wav = wav_full[p0:p1]
                t0_rel_ms = (t0_abs - c["startS"]) * 1000.0
                t1_rel_ms = (t1_abs - c["startS"]) * 1000.0
                if t0_rel_ms < 200.0 or t1_rel_ms > len(passage_wav) / SR * 1000.0 - 200.0:
                    pre_drops[(subtype, "edge_margin")] += 1
                    continue
                # For connected word-final sites, ensure no silent gap inside the span
                if c["isFinal"] and not _no_vowel_gap(passage_wav, t0_rel_ms, t1_rel_ms):
                    pre_drops[(subtype, "final_gap")] += 1
                    continue
                try:
                    edited_passage, emeta = edit_vowel_span(passage_wav, t0_rel_ms, t1_rel_ms, tgt_ms)
                except ValueError:
                    pre_drops[(subtype, "edit_err")] += 1
                    continue

                # Prepare a local 3-8 s verification excerpt around the edited run for Teacher 1 re-check
                r0_rel = max(0.0, wa["runStartS"] - c["startS"])
                r1_rel = min(len(passage_wav) / SR, wa["runEndS"] - c["startS"])
                delta_s = (len(edited_passage) - len(passage_wav)) / SR
                ex0 = max(0, int(round(r0_rel * SR)))
                ex1 = min(len(edited_passage), int(round((r1_rel + delta_s) * SR)))
                if ex1 - ex0 > int(24.0 * SR) or ex1 - ex0 < int(0.3 * SR):
                    pre_drops[(subtype, "excerpt_len")] += 1
                    continue
                proposed.append(
                    {
                        "cand": c,
                        "wa": wa,
                        "tMs": round(t_ms, 1),
                        "sMs": round(s_ms, 1),
                        "origMs": round(orig_ms, 1),
                        "targetMs": round(tgt_ms, 1),
                        "editMeta": emeta,
                        "verifyWav": edited_passage[ex0:ex1].copy(),
                        "passageStartS": c["startS"],
                        "passageEndS": c["endS"],
                    }
                )
                rec_cand_cnt[c["readId"]] += 1
                got += 1

    print(f"[{time.time() - t0:.1f}s] pre-filter drops:", {f"{k[0]}:{k[1]}": v for k, v in sorted(pre_drops.items())}, flush=True)
    print(f"[{time.time() - t0:.1f}s] verifying {len(proposed)} candidate edits with teacher...", flush=True)

    # Batch-verify every proposed edit with Teacher 1:
    # 1. All consonants of the target word remain intact (0 consonant edits!).
    # 2. Teacher's measured onset-to-next-onset vowel duration after the edit actually hits near target_ms!
    verify_waves = [p["verifyWav"] for p in proposed]
    verified_results: list[dict[str, Any] | None] = [None] * len(proposed)
    verify_drops: Counter[tuple[str, str]] = Counter()

    for idxs, out in teacher_batches(model, fe, verify_waves, device=device, max_batch_s=90.0):
        lp = out["log_probs"].float().cpu()
        l40 = out["lengths_40ms"].tolist()
        l20 = out["lengths_20ms"].tolist()
        for bi, pi in enumerate(idxs):
            prop = proposed[pi]
            wa = prop["wa"]
            c = prop["cand"]
            sub = c["subtype"]
            T40 = int(l40[bi])
            label = wa["runLabel"]
            tids = encode_ref_v3_compact(label)
            aln = ctc_viterbi_align(lp[bi, :T40], tids, T_20=int(l20[bi]))
            if aln.used_fallback:
                verify_drops[(sub, "fallback")] += 1
                continue
            starts, _ = _extract_onsets(aln.path_40ms, len(tids))
            if any(st < 0 for st in starts):
                verify_drops[(sub, "missing_onset")] += 1
                continue
            # Locate target word token offset inside runLabel
            words_in_run = label.split("|")
            w_idx = wa["runWordIdx"]
            tok_off = sum(len(w) + 1 for w in words_in_run[:w_idx])
            pos = c["site"]["pos"]
            ti_v = tok_off + pos
            nxt_ti = ti_v + 1
            while nxt_ti < len(tids) and tids[nxt_ti] == WORD_BOUNDARY_ID:
                nxt_ti += 1
            if nxt_ti >= len(tids):
                verify_drops[(sub, "no_next")] += 1
                continue
            after_ms = (starts[nxt_ti] - starts[ti_v]) * 40.0

            # Check consonant integrity on the target word via teacher greedy decode (ignore A<->a / I<->i / U<->u!)
            heard = decode_ref_v3_compact(greedy_ids(lp[bi, :T40]))
            norm_v = str.maketrans("AIU", "aiu")
            ph_off = sum(len(w) for w in words_in_run[:w_idx])
            w_len = len(words_in_run[w_idx])
            _per_norm, cons_edits = control_check(label.translate(norm_v), heard.translate(norm_v), (ph_off, ph_off + w_len))
            _per_raw, raw_edits = control_check(label, heard, (ph_off, ph_off + w_len))
            if cons_edits > 0:
                verify_drops[(sub, "cons_edits")] += 1
                continue
            # Check realized duration against target (accounting for 40 ms frame grid and post-lazim geminate closure)
            tgt = prop["targetMs"]
            orig = prop["origMs"]
            t_ms = prop["tMs"]
            tol_ms = max(120.0, 0.40 * tgt)
            if abs(after_ms - tgt) > tol_ms:
                verify_drops[(sub, "dur_tol")] += 1
                continue
            if tgt < orig:
                if after_ms > 0.65 * orig:
                    verify_drops[(sub, "not_shortened")] += 1
                    continue
                if sub in ("shortened:muttasil", "shortened:lazim", "shortened:munfasil_qasr") and after_ms > max(tgt + 120.0, 1.45 * t_ms):
                    verify_drops[(sub, "still_long")] += 1
                    continue
                if sub in ("shortened:munfasil_dropped", "shortened:tabii_medial", "shortened:tabii_final", "shortened:aarid") and after_ms > max(tgt + 120.0, 0.85 * t_ms):
                    verify_drops[(sub, "still_tabii")] += 1
                    continue
            if tgt > orig and after_ms < 1.80 * orig:
                verify_drops[(sub, "not_lengthened")] += 1
                continue
            verified_results[pi] = {
                "teacherAfterMs": round(after_ms, 1),
                "teacherOrigMs": orig,
                "teacherRatioOrig": round(orig / prop["tMs"], 2),
                "teacherRatioAfter": round(after_ms / prop["tMs"], 2),
                "teacherVowelFlipped": raw_edits > 0 and cons_edits == 0,
            }

    print(f"[{time.time() - t0:.1f}s] verify drops:", {f"{k[0]}:{k[1]}": v for k, v in sorted(verify_drops.items())}, flush=True)

    # Materialize final WAVs up to exact quota per (split, subtype), sharing unedited base control WAVs!
    kept_counts: Counter[tuple[str, str]] = Counter()
    kept_rec_counts: Counter[tuple[str, str, int]] = Counter()
    written_controls: dict[str, dict[str, Any]] = {}
    cases: list[dict[str, Any]] = []
    skipped_verify = Counter()

    for prop, vres in zip(proposed, verified_results):
        c = prop["cand"]
        key = (c["split"], c["subtype"])
        if vres is None:
            skipped_verify[key] += 1
            continue
        if kept_counts[key] >= subtype_quota[c["subtype"]]:
            continue
        if kept_rec_counts[(c["split"], c["subtype"], c["readId"])] >= subtype_max_rec[c["subtype"]]:
            continue

        # Re-read passage and re-apply deterministic edit (cheap CPU, avoids storing 600 full passages in RAM)
        wav_full = get_wav(c["src"])
        p0 = max(0, int(round(c["startS"] * SR)))
        p1 = min(len(wav_full), int(round(c["endS"] * SR)))
        passage_wav = wav_full[p0:p1]

        base_id = c["baseId"]
        ctl_id = f"ctl-{base_id}"
        if ctl_id not in written_controls:
            ctl_dur = write_wav_pcm16(ctl_dir / f"{ctl_id}.wav", passage_wav)
            ctl_words = sum(len(by_sa[(c["surah"], an)]["w"]) for an in range(c["fromAyah"], c["toAyah"] + 1))
            ctl_case = {
                "id": ctl_id,
                "set": "control",
                "slice": "synthetic_control",
                "split": c["split"],
                "kind": "control",
                "subtype": "control",
                "pairId": None,
                "readId": c["readId"],
                "reciter": c["reciter"],
                "surah": c["surah"],
                "fromAyah": c["fromAyah"],
                "toAyah": c["toAyah"],
                "durationS": ctl_dur,
                "words": ctl_words,
            }
            written_controls[ctl_id] = ctl_case
            cases.append(ctl_case)

        wa = prop["wa"]
        pos = c["site"]["pos"]
        t0_rel_ms = (wa["startsS"][pos] - c["startS"]) * 1000.0
        t1_rel_ms = (wa["nextS"][pos] - c["startS"]) * 1000.0
        edited_wav, emeta = edit_vowel_span(passage_wav, t0_rel_ms, t1_rel_ms, prop["targetMs"])

        h = sha_hex(f"{base_id}:{c['subtype']}:{c['site']['ayah']}:{c['site']['word']}:{pos}")[:10]
        err_id = f"err-{c['split']}-{c['subtype'].replace(':', '_')}-{h}"
        err_dur = write_wav_pcm16(syn_dir / f"{err_id}.wav", edited_wav)
        cases.append(
            {
                "id": err_id,
                "set": "syn",
                "slice": "synthetic",
                "split": c["split"],
                "kind": "error",
                "subtype": c["subtype"],
                "pairId": h,
                "controlId": ctl_id,
                "readId": c["readId"],
                "reciter": c["reciter"],
                "surah": c["surah"],
                "fromAyah": c["fromAyah"],
                "toAyah": c["toAyah"],
                "site": {**c["site"], "maddClass": SUBTYPE_MADD_CLASS[c["subtype"]]},
                "isFinal": c["isFinal"],
                "tabiiBefore": c["tabiiBefore"],
                "durationS": err_dur,
                "words": written_controls[ctl_id]["words"],
                "baselineMs": {"tabii": prop["tMs"], "short": prop["sMs"]},
                "edit": {**emeta, **vres},
            }
        )
        kept_counts[key] += 1
        kept_rec_counts[(c["split"], c["subtype"], c["readId"])] += 1

    # Add real learner slices (full build only; or also in pilot for fast verification of real slices)
    real_cases = _build_real_slices(out_dir, by_sa) if not pilot else []
    all_cases = cases + real_cases

    manifest = {
        "version": 1,
        "set": set_name,
        "pilot": pilot,
        "seed": SEED,
        "ckpt": ckpt,
        "counts": {
            "syntheticErrors": sum(c["set"] == "syn" for c in all_cases),
            "syntheticControls": sum(c["set"] == "control" for c in all_cases),
            "realStandalone": sum(c["set"] == "real" for c in all_cases),
            "realWarmed": sum(c["set"] == "real_warmed" for c in all_cases),
            "bySplitSubtype": {f"{k[0]}/{k[1]}": v for k, v in sorted(kept_counts.items())},
            "skippedVerify": {f"{k[0]}/{k[1]}": v for k, v in sorted(skipped_verify.items())},
        },
        "cases": all_cases,
    }
    (out_dir / "cases.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    lab_vol.commit()
    print(f"[{time.time() - t0:.1f}s] build complete -> {out_dir}", flush=True)
    return manifest["counts"]


def source_at_ref(git_ref: str) -> tuple[bytes, str]:
    """Build a source tarball of `@tilawa/core` at `git_ref` + HEAD's `pron-cli.ts` so historical checkers score cleanly."""
    if git_ref in ("HEAD", ""):
        return lab_run.source(ROOT)
    sha = subprocess.run(["git", "rev-parse", "--short", git_ref], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    raw_tar = subprocess.run(
        ["git", "archive", "--format=tar", git_ref],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    # Overlay HEAD's pron-cli.ts and packages/sdk/package.json (which adds the `pron` script) onto git_ref's untouched core!
    buf = io.BytesIO()
    keep_prefixes = lab_run.SOURCE_PREFIXES
    keep_roots = {"package.json", "pnpm-lock.yaml", "pnpm-workspace.yaml"}
    overlay = {
        "packages/sdk/src/bench/pron-cli.ts": ROOT / "packages/sdk/src/bench/pron-cli.ts",
        "packages/sdk/package.json": ROOT / "packages/sdk/package.json",
    }
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as src_t, tarfile.open(fileobj=buf, mode="w:gz") as dst_t:
        for m in src_t.getmembers():
            if not m.isfile():
                continue
            if m.name in overlay:
                continue
            if m.name in keep_roots or m.name.startswith(keep_prefixes):
                dst_t.addfile(m, src_t.extractfile(m))
        for arcname, path in overlay.items():
            dst_t.add(path, arcname=arcname)
    return buf.getvalue(), sha


def _decode_batch_cmd(out_dir: Path, tier: str, batch: list[dict[str, Any]]) -> str:
    """Decode a batch of WAVs in one container (loads the ONNX model once per shard!)."""
    ev_dir = out_dir / "evidence" / tier
    lines = [
        "set -e",
        "pnpm --filter @tilawa/core build > /dev/null",
        "d=$(mktemp -d)",
        f"mkdir -p {shlex.quote(str(ev_dir))}",
        "need=0",
    ]
    for c in batch:
        wav = out_dir / c["set"] / f"{c['id']}.wav"
        dst = ev_dir / f"{c['id']}.evidence.json"
        lines.append(f"if [ ! -f {shlex.quote(str(dst))} ]; then ln -s {shlex.quote(str(wav))} $d/{shlex.quote(c['id'])}.wav; need=1; fi")
    lines += [
        "if [ $need -eq 0 ]; then exit 0; fi",
        f"pnpm --filter @tilawa/sdk decode --model {MODELS_DIR}/{tier} --wavs $d --out $d/out",
        f"for f in $d/out/*.evidence.json; do b=$(basename \"$f\"); mv \"$f\" {shlex.quote(str(ev_dir))}/\"$b.tmp\"; mv {shlex.quote(str(ev_dir))}/\"$b.tmp\" {shlex.quote(str(ev_dir))}/\"$b\"; done",
    ]
    return "\n".join(lines)


@app.local_entrypoint()
def main(
    stage: str = "all",
    pilot: bool = False,
    tiers: str = "lite,full",
    ref: str = "HEAD",
    config: str = "",
    batch_size: int = 4,
    score_batch_size: int = 35,
    out: str = "",
):
    t0 = time.time()
    set_name = "madd-recall-v1-pilot" if pilot else "madd-recall-v1"
    out_dir = Path("/lab/data") / set_name
    tiers_ = [t.strip() for t in tiers.split(",") if t.strip()]

    if stage in ("all", "build"):
        counts = build_dataset.remote(pilot=pilot)
        print("build:", json.dumps(counts, indent=2), flush=True)

    if stage in ("all", "decode"):
        src, sha = lab_run.source(ROOT)
        manifest = json.loads(b"".join(lab_vol.read_file(f"data/{set_name}/cases.json")))
        cases = manifest["cases"]
        # Split into batches per tier so each shard loads the ONNX model once for ~12 clips.
        cmds = []
        for t in tiers_:
            for i in range(0, len(cases), batch_size):
                cmds.append(_decode_batch_cmd(out_dir, t, cases[i : i + batch_size]))
        run = f"madd-recall-decode-{sha}-{int(t0)}"
        print(f"decode: {len(cases)} cases x {len(tiers_)} tiers -> {len(cmds)} shards ({run})", flush=True)
        staged = lab_run.stage_source(src, run)
        sts = list(
            lab_run.shard.starmap(
                [(staged, c, run, i, len(cmds)) for i, c in enumerate(cmds)],
                return_exceptions=True,
                wrap_returned_exceptions=False,
            )
        )
        bad = [s for s in sts if isinstance(s, Exception) or s["code"]]
        print(f"decode: {len(cmds) - len(bad)}/{len(cmds)} shards ok ({time.time() - t0:.0f} s)", flush=True)
        for s in bad[:5]:
            print(s if isinstance(s, Exception) else s["tail"][-1000:])
        if bad:
            raise SystemExit(1)

    if stage in ("all", "score"):
        src, sha = source_at_ref(ref)
        run = f"madd-recall-score-{sha}-{int(time.time())}"
        cfg = f" --config {shlex.quote(config)}" if config else ""
        # Run declared mode for consecutive passages (syn, control, real), and --free for real_warmed.
        # Shard scoring into batches of `score_batch_size` cases so full scoring finishes in ~2 minutes.
        manifest = json.loads(b"".join(lab_vol.read_file(f"data/{set_name}/cases.json")))
        decl_ids = sorted(c["id"] for c in manifest["cases"] if c["set"] != "real_warmed")
        warm_ids = sorted(c["id"] for c in manifest["cases"] if c["set"] == "real_warmed")
        cmds = []
        cmd_meta: list[tuple[str, str, int]] = []
        for t in tiers_:
            ev_root = out_dir / "evidence" / t
            for bi, i in enumerate(range(0, len(decl_ids), score_batch_size)):
                chunk = decl_ids[i : i + score_batch_size]
                links = "\n".join(
                    f"ln -s {shlex.quote(str(ev_root / f'{cid}.evidence.json'))} \"$d/{cid}.evidence.json\""
                    for cid in chunk
                )
                cmd_decl = "\n".join(
                    [
                        "set -e",
                        "pnpm --filter @tilawa/core build > /dev/null",
                        "d=$(mktemp -d)",
                        links,
                        f"pnpm --filter @tilawa/sdk pron --evidence \"$d\" --cases {shlex.quote(str(out_dir / 'cases.json'))} --out \"$LAB_OUT/part.json\"{cfg}",
                    ]
                )
                cmds.append(cmd_decl)
                cmd_meta.append((t, "declared", bi))
            if warm_ids:
                links = "\n".join(
                    f"ln -s {shlex.quote(str(ev_root / f'{cid}.evidence.json'))} \"$d/{cid}.evidence.json\""
                    for cid in warm_ids
                )
                cmd_warm = "\n".join(
                    [
                        "set -e",
                        "pnpm --filter @tilawa/core build > /dev/null",
                        "d=$(mktemp -d)",
                        links,
                        f"pnpm --filter @tilawa/sdk pron --evidence \"$d\" --cases {shlex.quote(str(out_dir / 'cases.json'))} --free --out \"$LAB_OUT/part.json\"{cfg}",
                    ]
                )
                cmds.append(cmd_warm)
                cmd_meta.append((t, "warmed", 0))

        print(f"score ({ref} -> {sha}): {len(decl_ids)} declared + {len(warm_ids)} warmed x {len(tiers_)} tiers -> {len(cmds)} shards ({run})", flush=True)
        staged = lab_run.stage_source(src, run)
        sts = list(lab_run.shard.starmap([(staged, c, run, i, len(cmds)) for i, c in enumerate(cmds)]))
        for (t, mode, bi), s in zip(cmd_meta, sts):
            if s["code"]:
                raise SystemExit(f"{t}/{mode}#{bi}: {s['tail'][-1500:]}")
        dst = Path(out or ROOT / ".scratch/madd-recall" / f"{set_name}-{sha}")
        dst.mkdir(parents=True, exist_ok=True)
        merged: dict[tuple[str, str], dict[str, Any]] = {}
        for i, (t, mode, _bi) in enumerate(cmd_meta):
            part = json.loads(b"".join(lab_vol.read_file(f"runs/{run}/{i}/part.json")))
            key = (t, mode)
            if key not in merged:
                merged[key] = {"mode": part["mode"], "config": part["config"], "cases": []}
            merged[key]["cases"].extend(part["cases"])
        for (t, mode), doc in merged.items():
            doc["cases"].sort(key=lambda c: c["id"])
            fname = f"{t}.json" if mode == "declared" else f"{t}-warmed.json"
            (dst / fname).write_text(json.dumps(doc, ensure_ascii=False))
        (dst / "cases.json").write_bytes(b"".join(lab_vol.read_file(f"data/{set_name}/cases.json")))
        print(f"score ({ref} -> {sha}): {run} -> {dst} ({time.time() - t0:.0f} s)", flush=True)
