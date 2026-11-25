"""Shared Phase 1.1 readers and online synthesis for teacher and student jobs.

The index is deliberately light: token aux and word alignment stay in tar JSON.
No open handles cross a worker boundary; range reads close immediately, so fork,
spawn and long runs all have bounded file descriptor usage.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
import hashlib
import io
import json
from pathlib import Path
import tarfile


def volume_path(manifest: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute():
        return path
    # Both the public /data/manifests alias and immutable generation manifest
    # contain volume-relative paths. Find the existing ancestor, never cwd.
    for root in manifest.parents:
        candidate = root / path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot resolve {relative!r} from {manifest}")


def manifest_entries(manifest: str | Path) -> list[dict]:
    path = Path(manifest)
    text = path.read_text().strip()
    if text.startswith("["):
        return json.loads(text)
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    rows = doc.get("entries") or doc.get("clips") or doc.get("items") or []
    if not rows and doc.get("entries_path"):
        index = volume_path(path, doc["entries_path"])
        tar_cache: dict[str, str] = {}
        with index.open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        for row in rows:
            rel = row["tar"]
            resolved = tar_cache.get(rel)
            if resolved is None:
                resolved = str(volume_path(path, rel))
                tar_cache[rel] = resolved
            row["tar_path"] = resolved
    return rows


def tar_member(entry: dict, kind: str) -> bytes:
    offset, size = int(entry[f"{kind}_offset"]), int(entry[f"{kind}_size"])
    if offset < 0 or size <= 0:
        raise ValueError("Invalid tar member byte range")
    with open(entry["tar_path"], "rb") as stream:
        stream.seek(offset)
        value = stream.read(size)
    if len(value) != size:
        raise ValueError("Truncated tar member")
    return value


def full_record(entry: dict) -> dict:
    if entry.get("_online_generated"):
        return entry
    if entry.get("tar_path") and "json_offset" in entry:
        row = json.loads(tar_member(entry, "json"))
        if row.get("uid") != entry.get("uid"):
            raise ValueError("Tar JSON/index UID mismatch")
        return {**row, **entry}
    return entry


def shard_rows(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    # Final tar layout is UID.flac followed by UID.json (not staging layout).
    rows, audio = [], {}
    with tarfile.open(path) as archive:
        for member in archive:
            uid, suffix = member.name.rsplit(".", 1)
            if suffix == "flac":
                audio[uid] = (member.offset_data, member.size)
            elif suffix == "json":
                row = json.load(archive.extractfile(member))
                if row["uid"] != uid or uid not in audio:
                    raise ValueError("Invalid final tar pair")
                offset, size = audio.pop(uid)
                rows.append({**row, "tar_path": str(path), "flac_offset": offset, "flac_size": size,
                             "json_offset": member.offset_data, "json_size": member.size})
    if audio:
        raise ValueError("Unpaired tar audio")
    return rows


def parquet_row(path: str | Path, index: int) -> dict:
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as pf:
        for rg in range(pf.num_row_groups):
            n = pf.metadata.row_group(rg).num_rows
            if index < n:
                return pf.read_row_group(rg).slice(index, 1).to_pylist()[0]
            index -= n
    raise IndexError(index)


def read_wave(entry: dict):
    import numpy as np
    import soundfile as sf
    if "wave" in entry:
        return np.asarray(entry["wave"], dtype=np.float32)
    if entry.get("shard_path"):
        return read_wave(parquet_row(entry["shard_path"], int(entry["row_idx"])))
    if entry.get("tar_path"):
        source = io.BytesIO(tar_member(entry, "flac"))
    else:
        raw = next((entry[k] for k in ("flac", "audio", "wav_bytes", "audio_bytes")
                    if entry.get(k) is not None), None)
        if isinstance(raw, dict):
            raw = raw.get("bytes") or raw.get("path")
        source = io.BytesIO(raw) if isinstance(raw, bytes) else entry.get("audio_path") or raw
        if not source:
            raise ValueError(f"No audio for {entry.get('uid')}")
        if isinstance(source, str) and not Path(source).is_absolute():
            source = str(Path("/data") / source)
    wave, sr = sf.read(source, dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        divisor = gcd(sr, 16000)
        wave = resample_poly(wave, 16000 // divisor, sr // divisor)
    return np.ascontiguousarray(wave, dtype=np.float32)


E3_MODES = ("random", "consonant", "vowel", "concat", "word", "restart")
_E3_DUR_MULT = {"random": 1.25, "consonant": 1.0, "vowel": 1.0, "concat": 2.0, "word": 1.4, "restart": 1.5}


def online_entries(entries: list[dict], cfg: dict) -> list[dict]:
    """Light proxies only; audio and full metadata are decoded inside workers."""
    if any(e.get("bucket_canonical") == "e3pp" for e in entries):
        return entries
    max_s = float(cfg.get("max_clip_s", 30))
    eligible = [e for e in entries if e.get("bucket_canonical", e.get("bucket")) == "clean_mushaf"
                and e.get("reciter_id") and e.get("surah") and e.get("ayah")
                and e.get("ayah_end", e["ayah"]) == e["ayah"]
                and e.get("complete_ayah", not e.get("is_resegmented", False))
                and e["duration_s"] <= max_s / 2 - 1]
    if not eligible:
        raise ValueError("Online E3++ requires complete, word-aligned clean_mushaf ayahs")
    proxies = []
    for host in eligible:
        base_dur = float(host["duration_s"])
        h_uid = host["uid"]
        h_rec = host["reciter_id"]
        h_src = host.get("source", "e3pp")
        h_s, h_a = host["surah"], host["ayah"]
        for mode in E3_MODES:
            est_dur = min(max_s, max(3.0, base_dur * _E3_DUR_MULT[mode]))
            for role in range(2 if mode in ("consonant", "vowel") else 1):
                proxies.append({
                    "uid": f"e3pp:{h_uid}:{mode}:{role}",
                    "bucket_canonical": "e3pp",
                    "bucket": "e3pp",
                    "source": h_src,
                    "reciter_id": h_rec,
                    "surah": h_s,
                    "ayah": h_a,
                    "_e3pp": (h_uid, mode, role),
                    "duration_s": est_dur,
                })
    return entries + proxies


def paired_bucket_sample(entries, indices, count, rng):
    """Sample online error/control pairs as units, retaining their 1:1 count."""
    units = []
    for idx in indices:
        proxy = entries[idx].get("_e3pp")
        if proxy and proxy[1] in ("consonant", "vowel"):
            if proxy[2] == 0:
                units.append([idx, idx + 1])
        else:
            units.append([idx])
    sampled = []
    while len(sampled) < count:
        rng.shuffle(units)
        for unit in units:
            sampled.extend(unit)
            if len(sampled) >= count:
                break
    return sampled


class OnlineE3PP:
    """Bounded same-reciter pools with lazy FLAC decode, recreated per DataLoader epoch/worker."""
    def __init__(self, entries: list[dict], cfg: dict):
        self.cfg = cfg
        self.groups = defaultdict(list)
        self.uid_pos: dict[str, dict[str, int]] = defaultdict(dict)
        self.ayah_pos: dict[str, dict[tuple[int, int], int]] = defaultdict(dict)
        for e in entries:
            if not e.get("_e3pp") and e.get("bucket_canonical", e.get("bucket")) == "clean_mushaf":
                rec = e.get("reciter_id")
                idx = len(self.groups[rec])
                self.groups[rec].append(e)
                self.uid_pos[rec][e["uid"]] = idx
                if e.get("surah") and e.get("ayah") and e.get("ayah_end", e["ayah"]) == e["ayah"]:
                    self.ayah_pos[rec].setdefault((e["surah"], e["ayah"]), idx)
        self.pools: OrderedDict = OrderedDict()
        self.support: dict[str, list[int]] = {}
        self.pair_donors: dict[tuple[str, str], tuple[str, str]] = {}
        self.epoch = 0

    def _make_clip(self, entry: dict, reciter: str, ayahs: dict):
        from v2_e3pp import CFG, Clip, word_form
        row = full_record(entry)
        cuts = row.get("word_cuts_ms") or []
        if isinstance(cuts, str):
            cuts = json.loads(cuts)
        ay = ayahs.get((row["surah"], row["ayah"]))
        if (not ay or len(cuts) != len(ay["w"]) or not row.get("complete_ayah", True) or
            row["duration_s"] > float(self.cfg.get("max_clip_s", 30)) / 2 - 1):
            return None
        # Phase 1.1 uses [word_index,start,end], E3++ uses [start,end].
        wcuts = [tuple(c[-2:]) for c in cuts]
        # Mid-ayah pauses (>=250 ms) rewrite words to waqf/iso forms, changing phone count
        # relative to canonical phone_cuts_ms. Only attach phone_cuts_ms when length matches.
        phone_cuts = row.get("phone_cuts_ms")
        pausal_end = row.get("waqf_final", True)
        if phone_cuts is not None:
            t = CFG.pause_threshold_ms
            n = len(wcuts)
            ref = self.cfg["ref_v3_path"]
            expected = sum(
                len(word_form(
                    row["surah"], row["ayah"], i,
                    True if i == 0 else wcuts[i][0] - wcuts[i - 1][1] >= t,
                    pausal_end if i == n - 1 else wcuts[i + 1][0] - wcuts[i][1] >= t,
                    ref,
                )[0])
                for i in range(n)
            )
            if len(phone_cuts) != expected:
                phone_cuts = None
        # Decode audio lazily so pool construction touches zero FLAC bytes for unselected clips.
        wav = row.get("wave")
        wav_fn = None if wav is not None else (lambda r=row: read_wave(r))
        return Clip(wav, row["surah"], row["ayah"],
                    wcuts, reciter,
                    phone_cuts_ms=phone_cuts,
                    pausal_end=pausal_end,
                    wav_fn=wav_fn)

    def _mini_pool(self, reciter: str, selected_entries: list[dict]):
        from v2_e3pp import CFG, ReciterPool, load_ref
        ref = self.cfg["ref_v3_path"]
        ayahs = load_ref(ref)
        clips = []
        for entry in selected_entries:
            c = self._make_clip(entry, reciter, ayahs)
            if c is not None:
                clips.append(c)
        if not clips:
            raise ValueError(f"No complete E3++ source ayahs for {reciter}")
        return ReciterPool(clips, CFG, ref)

    def pool(self, reciter: str, host_uid: str, *, window: int = 32, include_support: bool = True):
        from v2_e3pp import CFG, ReciterPool, load_ref, SWAPS
        # Reuse bounded donor windows across hosts; lazy wav_fn avoids decoding untouched FLACs.
        candidates = self.groups[reciter]
        host = self.uid_pos[reciter][host_uid]
        start = host // window * window
        key = (reciter, start, window, include_support)
        if key in self.pools:
            self.pools.move_to_end(key)
            return self.pools[key]
        ref = self.cfg["ref_v3_path"]
        ayahs = load_ref(ref)
        selected_set = set(range(start, min(start + window, len(candidates))))
        if include_support:
            if reciter not in self.support:
                # Include lexical minimal-pair donors from anywhere in this reciter's inventory,
                # rather than relying on a local window to contain a word pair.
                words = defaultdict(list)
                max_half = float(self.cfg.get("max_clip_s", 30)) / 2 - 1
                for i, row in enumerate(candidates):
                    ay = ayahs.get((row.get("surah"), row.get("ayah")))
                    if (ay and row.get("complete_ayah", not row.get("is_resegmented", False)) and
                        row["duration_s"] <= max_half):
                        for word in ay["p"].split("|"):
                            if i not in words[word]:
                                words[word].append(i)
                support = set()
                for swaps in SWAPS.values():
                    found = False
                    for word, hosts in words.items():
                        if len(hosts) < 2:
                            continue
                        for j, char in enumerate(word):
                            for to in swaps.get(char, ()):
                                donors = words.get(word[:j] + to + word[j + 1:], [])
                                if donors:
                                    support.update(hosts[:2] + donors[:1])
                                    found = True
                                    break
                            if found:
                                break
                        if found:
                            break
                self.support[reciter] = sorted(support)
            selected_set |= set(self.support[reciter])
        selected = sorted(selected_set)
        pool = self._mini_pool(reciter, [candidates[i] for i in selected])
        self.pools[key] = pool
        while len(self.pools) > 32:
            self.pools.popitem(last=False)
        return pool

    def generate(self, entry: dict) -> dict:
        import numpy as np
        uid, mode, role = entry["_e3pp"]
        reciter = entry["reciter_id"]
        # Shared seed for error/control. Epoch changes the pair and donor draws.
        seed = int.from_bytes(hashlib.sha256(f"{self.cfg.get('seed', 42)}:{self.epoch}:{uid}:{mode}".encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        canonical = None
        max_s = float(self.cfg.get("max_clip_s", 30))
        if mode in ("word", "restart"):
            candidates = self.groups[reciter]
            host_idx = self.uid_pos[reciter][uid]
            try:
                pool = self._mini_pool(reciter, [candidates[host_idx]])
                ci = 0
            except ValueError:
                pool = self.pool(reciter, uid, window=16, include_support=False)
                ci = pool.by_key.get((entry["surah"], entry["ayah"]), 0)
            ex = pool.repeat(ci, mode, rng) or pool.repeat(ci, "word", rng)
            if ex is not None and len(ex.wav) / 16000 > max_s:
                ex = pool.repeat(ci, "word", rng)
        elif mode == "concat":
            candidates = self.groups[reciter]
            host_idx = self.uid_pos[reciter][uid]
            sel = [candidates[host_idx]]
            nxt_idx = self.ayah_pos[reciter].get((entry["surah"], entry["ayah"] + 1))
            if nxt_idx is not None and nxt_idx != host_idx:
                sel.append(candidates[nxt_idx])
            try:
                pool = self._mini_pool(reciter, sel)
                ci = 0
            except ValueError:
                pool = self.pool(reciter, uid, window=16, include_support=False)
                ci = pool.by_key.get((entry["surah"], entry["ayah"]), 0)
            ex = pool.concat(ci, 2, rng) or pool.repeat(ci, "restart", rng) or pool.repeat(ci, "word", rng)
            if ex is not None and len(ex.wav) / 16000 > max_s:
                ex = pool.repeat(ci, "word", rng)
        elif mode == "random":
            pool = self.pool(reciter, uid, window=16, include_support=False)
            ex = pool.random_stream(rng)
            if len(ex.wav) / 16000 > max_s:
                ex = pool.random_stream(rng, n_words=2)
        elif mode in ("consonant", "vowel"):
            pair = None
            preferred = self.pair_donors.get((uid, mode))
            choices = [preferred] if preferred else [(reciter, uid)] + [
                (r_id, next((r["uid"] for r in rows if r.get("complete_ayah", not r.get("is_resegmented", False))
                             and r["duration_s"] <= float(self.cfg.get("max_clip_s", 30)) / 2 - 1), ""))
                for r_id, rows in sorted(self.groups.items()) if r_id != reciter]
            for r_id, candidate_uid in choices:
                if not candidate_uid:
                    continue
                candidate_pool = self.pool(r_id, candidate_uid, window=32, include_support=True)
                # Error and control can be fetched by different workers with
                # different caches. Each candidate has its own stable RNG.
                candidate_seed = int.from_bytes(hashlib.sha256(f"{seed}:{r_id}:{candidate_uid}".encode()).digest()[:8], "little")
                pair_rng = np.random.default_rng(candidate_seed)
                for ci in pair_rng.permutation(len(candidate_pool.clips)):
                    pair = candidate_pool.minimal_pair(int(ci), mode, pair_rng)
                    if pair is not None:
                        break
                if pair is not None:
                    pool = candidate_pool
                    self.pair_donors[(uid, mode)] = (r_id, candidate_uid)
                    break
            if pair is None:
                # Fail explicitly: silently substituting a clean/random example
                # would make the advertised minimal-pair ablation meaningless.
                raise ValueError(f"No {mode} minimal-pair donors for reciter {reciter}")
            ex = pair[role]
            canonical = pair[1].tokens.tolist() if role == 0 else None
        else:
            raise ValueError(f"Unknown E3++ mode: {mode}")
        if ex is None or len(ex.wav) / 16000 > float(self.cfg.get("max_clip_s", 30)):
            raise ValueError("E3++ example exceeds configured duration; use shorter source ayahs")
        return {**entry, "wave": ex.wav, "duration_s": len(ex.wav) / 16000,
                "reciter_id": pool.clips[0].reciter,
                "ref_v3_ids": ex.tokens.tolist(), "target_ids": ex.tokens.tolist(),
                "aux": {k: v.tolist() for k, v in ex.aux.items()},
                "word_cuts_ms": [[i, float(start), float(end)] for i, (start, end) in enumerate(ex.word_ms)],
                "word_src": ex.word_src,
                "kd_mask_40ms": ex.kd_mask, "e3pp_kind": ex.kind,
                "e3pp_role": ex.meta.get("role"),
                "canonical_ref_v3_ids": canonical,
                # Never attach the original ayah's cached teacher targets to a splice.
                "_online_generated": True}


DEV_SUITES = frozenset({"gold-dev", "lab-practice", "field-dev-v2", "e1b-dev"})
FORBIDDEN_DEV = frozenset({"test", "eval", "holdout", "field-eval-v2", "lab-exam", "exam",
                           "help-eval", "juz-1-13", "qdat-bench", "zaibihassan-eval",
                           "gold-per-v1", "zaibihassan", "qud-alignment", "leadin-audio"})


def reject_holdout(value):
    import re
    parts = set(re.split(r"[/\\\s]+", str(value).lower().replace("_", "-")))
    if parts & FORBIDDEN_DEV:
        raise ValueError(f"Forbidden holdout in development input: {value}")


def _private_path(manifest: Path, relative: str) -> str:
    reject_holdout(relative)
    path = (manifest.parent / relative).resolve()
    if not path.is_relative_to(manifest.parent.resolve()):
        raise ValueError("Development audio escapes manifest directory")
    reject_holdout(path)
    return str(path)


def load_dev_manifests(spec, cfg: dict) -> dict[str, list[dict]]:
    """Read only explicit dev suites. Raw field sessions without as-said truth
    remain unscored; canonical passage text is never presented as learner truth.
    'auto' loads mounted prepared dev suites and the frozen field partition.
    """
    root = Path(cfg.get("private_eval_root", "/private"))
    if spec == "auto":
        paths = [p for p in (root / "phase5-inputs/gold-dev/manifest.json",
                             root / "phase5-inputs/lab-practice/manifest.json",
                             root / "help-v2/manifest.json") if p.exists()]
    else:
        paths = [Path(p) for p in (spec.split(",") if isinstance(spec, str) else spec or []) if p]
    result = defaultdict(list)
    from v2_teacher_model import encode_ref_v3_compact
    blocklist_path = Path(cfg.get("blocklist_path", ""))
    blocklist = json.loads(blocklist_path.read_text()) if blocklist_path.is_file() else {}
    # Use actual frozen schema (the keys here are stable across ingestion).
    from bench_v2_blocklist import is_blocked_help_clip, is_blocked_help_speaker
    for path in paths:
        reject_holdout(path)
        path = path.resolve()
        reject_holdout(path)
        doc = json.loads(path.read_text())
        suite = doc.get("suite")
        field = suite == "help-v2"
        if field:
            split_path = Path(cfg.get("field_split_path") or root / "splits/help-v2-split.json")
            split = json.loads(split_path.read_text())
            dev, held = set(split["field-dev-v2"]), set(split["field-eval-v2"])
            session_ids = split.get("sessionIds", {})
            if (not split.get("frozen") or not split.get("sourceFingerprint") or dev & held or
                set(session_ids.get("field-dev-v2", [])) & set(session_ids.get("field-eval-v2", [])) or
                split.get("sourceFingerprint") != doc.get("sourceFingerprint")):
                raise ValueError("Field dev/holdout split is not frozen and disjoint")
            suite = "field-dev-v2"
            rows = []
            for row in doc["sessions"]:
                rid = row["id"]
                if (row.get("split") == "field-dev-v2") != (rid in dev) or (row.get("split") == "field-eval-v2") != (rid in held):
                    raise ValueError("Field split membership mismatch")
                if rid in dev:
                    if row.get("sessionId") in set(session_ids.get("field-eval-v2", [])):
                        raise ValueError("Field dev session overlaps holdout")
                    rows.append(row)
            if {r["id"] for r in rows} != dev:
                raise ValueError("Field dev manifest missing frozen members")
        else:
            if suite not in DEV_SUITES:
                raise ValueError(f"Not an allowed development suite: {suite}")
            reject_holdout(doc.get("role", ""))
            if doc.get("role") not in (None, "dev", "phase2-dev", "phase3-dev", "phase4-dev"):
                raise ValueError("Not a development manifest role")
            rows = doc.get("items") or doc.get("entries") or []
        for row in rows:
            reject_holdout(row.get("split", suite))
            if suite == "gold-dev" and blocklist:
                if is_blocked_help_clip(blocklist, row.get("id", "")) or is_blocked_help_speaker(blocklist, row.get("speaker", "")):
                    raise ValueError("gold-dev overlaps frozen help evaluation")
            if suite == "lab-practice" and ("-e" in str(row.get("sessionId", "")) or row.get("split") == "exam"):
                raise ValueError("lab-practice contains exam session")
            if suite == "lab-practice":
                exam = {str(r["readId"]) for r in blocklist.get("namedReciters", {}).get("labV1", []) if r.get("split") == "exam"}
                speaker = row.get("speaker")
                read_id = speaker.get("readId") if isinstance(speaker, dict) else row.get("readId")
                if str(read_id) in exam:
                    raise ValueError("lab-practice contains exam reciter")
        # Metadata is cheap; retain the complete dev membership for exclusion.
        # Evaluators apply eval_max_per_split before opening any audio.
        for row in rows:
            rv = row.get("refV3") or {}
            ids = row.get("ref_v3_ids") or rv.get("asSaidIds")
            if not ids and not field:
                # Planted lab mistakes have no as-said targets in the prepared
                # suite. Skip PER on those rather than count canonicalization as correct.
                if not row.get("plantedMistakes"):
                    ids = rv.get("canonicalIds")
            if not ids and row.get("asSaid"):
                ids = encode_ref_v3_compact(row["asSaid"])
            result[suite].append({**row, "uid": str(row.get("id", row.get("uid"))),
                                  "audio_path": _private_path(path, row.get("audio") or row.get("audio_path")),
                                  "duration_s": float(row.get("audioDurationS", row.get("durationS", row.get("duration_s", 0)))),
                                  "ref_v3_ids": ids or [], "target_ids": ids or [], "split": suite,
                                  "bucket_canonical": "phone_crowd"})
    return dict(result)


def prepare_training_data(entries: list[dict], dev: dict, cfg: dict, *, e3pp: bool = True):
    dev = {**dev, **load_dev_manifests(cfg.get("dev_manifests", "auto"), cfg)}
    # gold-dev comes from /help/v1 train. Remove its complete source recordings
    # (including cropped training segments) before constructing synthetic pools.
    dev_hashes = {r[k] for rows in dev.values() for r in rows
                  for k in ("pcmSha256", "audio_sha256", "original_audio_sha256") if r.get(k)}
    dev_uids = {r.get("uid") for rows in dev.values() for r in rows if r.get("uid")}
    entries = [e for e in entries if e.get("uid") not in dev_uids and not
               ({e.get("audio_sha256"), e.get("original_audio_sha256")} & dev_hashes)]
    if e3pp or (int(cfg.get("e1b_dev_pairs", 4)) > 0 and any(e.get("bucket_canonical") == "clean_mushaf" for e in entries)):
        synthesis_entries = online_entries(entries, cfg)
        if e3pp:
            entries = synthesis_entries
        proxies = [e for e in synthesis_entries if e.get("_e3pp") and e["_e3pp"][1] in ("consonant", "vowel")]
        if proxies and int(cfg.get("e1b_dev_pairs", 4)) > 0 and "e1b-dev" not in dev:
            generator = OnlineE3PP(synthesis_entries, {**cfg, "seed": int(cfg.get("seed", 42)) + 1000003})
            pairs = []
            for proxy in proxies[:int(cfg.get("e1b_dev_pairs", 4)) * 2]:
                row = generator.generate(proxy)
                # Materialized dev audio is small, deterministic and never augmented.
                pairs.append({**row, "uid": "dev:" + row["uid"]})
            dev["e1b-dev"] = pairs
    return entries, dev
