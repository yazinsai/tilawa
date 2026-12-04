"""Shared Phase 1.1 readers and online synthesis for teacher and student jobs.

The index is deliberately light: token aux and word alignment stay in tar JSON.
Tar range reads close immediately. Parquet handles and caches are bounded and
reset after fork/spawn, so long training runs have bounded descriptor usage.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from bisect import bisect_right
from collections.abc import Mapping
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tarfile
import tempfile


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


def iter_manifest_entries(manifest: str | Path):
    path = Path(manifest)
    text = path.read_text().strip()
    if text.startswith("["):
        yield from json.loads(text)
        return
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        yield from (json.loads(line) for line in text.splitlines() if line.strip())
        return
    rows = doc.get("entries") or doc.get("clips") or doc.get("items") or []
    if not rows and doc.get("entries_path"):
        index = volume_path(path, doc["entries_path"])
        tar_cache: dict[str, str] = {}
        with index.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                rel = row["tar"]
                if rel not in tar_cache:
                    tar_cache[rel] = str(volume_path(path, rel))
                row["tar_path"] = tar_cache[rel]
                yield row
        return
    yield from rows


def manifest_entries(manifest: str | Path) -> list[dict]:
    return list(iter_manifest_entries(manifest))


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


def iter_shard_rows(path: str | Path):
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        with pq.ParquetFile(path) as pf:
            for batch in pf.iter_batches(batch_size=64):
                yield from batch.to_pylist()
        return
    # Final tar layout is UID.flac followed by UID.json (not staging layout).
    audio = {}
    # Seek over FLAC while reading metadata; streaming mode would read/discard
    # every audio byte. Clear TarInfo history to keep the iterator bounded.
    with tarfile.open(path, mode="r:") as archive:
        for member in archive:
            uid, suffix = member.name.rsplit(".", 1)
            if suffix == "flac":
                audio[uid] = (member.offset_data, member.size)
            elif suffix == "json":
                row = json.load(archive.extractfile(member))
                if row["uid"] != uid or uid not in audio:
                    raise ValueError("Invalid final tar pair")
                offset, size = audio.pop(uid)
                yield {**row, "tar_path": str(path), "flac_offset": offset, "flac_size": size,
                       "json_offset": member.offset_data, "json_size": member.size}
            archive.members.clear()
    if audio:
        raise ValueError("Unpaired tar audio")


def shard_rows(path: str | Path) -> list[dict]:
    return list(iter_shard_rows(path))


class ParquetRowReader:
    """Process-local, bounded readers for immutable shards; safe across fork/spawn."""

    def __init__(self, max_files=8, cache_bytes=64 * 1024**2):
        self.max_files = max_files
        self.cache_bytes = cache_bytes
        self.pid = os.getpid()
        self.files = OrderedDict()
        self.groups = OrderedDict()
        self.bytes = 0

    def close(self):
        for pf, _ in self.files.values():
            pf.close()
        self.files.clear()
        self.groups.clear()
        self.bytes = 0

    def __getstate__(self):
        return {"max_files": self.max_files, "cache_bytes": self.cache_bytes}

    def __setstate__(self, state):
        self.__init__(**state)

    def get(self, path, index):
        import pyarrow.parquet as pq
        if self.pid != os.getpid():
            self.close()
            self.pid = os.getpid()
        path = str(path)
        if path not in self.files:
            pf = pq.ParquetFile(path, memory_map=True, pre_buffer=False)
            ends, count = [], 0
            for rg in range(pf.num_row_groups):
                count += pf.metadata.row_group(rg).num_rows
                ends.append(count)
            self.files[path] = (pf, ends)
            while len(self.files) > self.max_files:
                _, (old, _) = self.files.popitem(last=False)
                old.close()
        self.files.move_to_end(path)
        pf, ends = self.files[path]
        if index < 0 or not ends or index >= ends[-1]:
            raise IndexError(index)
        rg = bisect_right(ends, index)
        key = (path, rg)
        table = self.groups.get(key)
        if table is None:
            table = pf.read_row_group(rg, use_threads=False)
            if table.nbytes <= self.cache_bytes:
                while self.groups and self.bytes + table.nbytes > self.cache_bytes:
                    _, old = self.groups.popitem(last=False)
                    self.bytes -= old.nbytes
                self.groups[key] = table
                self.bytes += table.nbytes
        else:
            self.groups.move_to_end(key)
        offset = index - (ends[rg - 1] if rg else 0)
        return table.slice(offset, 1).to_pylist()[0]


_PARQUET_ROWS = ParquetRowReader()


def parquet_row(path: str | Path, index: int) -> dict:
    return _PARQUET_ROWS.get(path, index)


TEACHER_INDEX = "uid_index.sqlite3"


def write_teacher_index(root, paths):
    """Build once on local disk, then publish one immutable file to the volume."""
    import pyarrow.parquet as pq
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / TEACHER_INDEX
        with closing(sqlite3.connect(local)) as db:
            db.execute("CREATE TABLE shards (id INTEGER PRIMARY KEY, path TEXT UNIQUE, size_bytes INTEGER)")
            db.execute("CREATE TABLE targets (uid TEXT PRIMARY KEY, shard INTEGER, row_idx INTEGER) WITHOUT ROWID")
            for shard, path in enumerate(paths):
                path = Path(path)
                relative = str(path.relative_to(root))
                db.execute("INSERT INTO shards VALUES (?,?,?)", (shard, relative, path.stat().st_size))
                with pq.ParquetFile(path) as pf:
                    offset = 0
                    metadata = pf.metadata.metadata or {}
                    # Single-row groups otherwise require one small UID page
                    # read per row over FUSE. New exports include the ordered
                    # UID list in one footer read; older files keep the fallback.
                    if b"tilawa_uids" in metadata:
                        ordered = json.loads(metadata[b"tilawa_uids"])
                        if len(ordered) != pf.metadata.num_rows:
                            raise ValueError(f"Teacher UID/footer count mismatch in {path}")
                        batches = (ordered,)
                    else:
                        batches = (batch.column(0).to_pylist() for batch in pf.iter_batches(columns=["uid"], batch_size=8192))
                    for uids in batches:
                        try:
                            db.executemany("INSERT INTO targets VALUES (?,?,?)",
                                           ((str(uid), shard, offset + i) for i, uid in enumerate(uids)))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(f"Duplicate teacher-target UID in {path}") from exc
                        offset += len(uids)
            db.execute("CREATE TABLE counts (rows INTEGER)")
            db.execute("INSERT INTO counts SELECT COUNT(*) FROM targets")
            db.commit()
        published = root / (TEACHER_INDEX + ".tmp")
        shutil.copyfile(local, published)
        os.replace(published, root / TEACHER_INDEX)


class TeacherTargetIndex(Mapping):
    """Small on-disk UID lookup shared by ranks; no million-row Python dict."""

    def __init__(self, root):
        self.root = Path(root)
        self.db = None
        self.pid = None

    def _connect(self):
        if self.pid != os.getpid():
            if self.db is not None:
                self.db.close()
            self.db = sqlite3.connect((self.root / TEACHER_INDEX).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
            self.pid = os.getpid()
        return self.db

    def __getstate__(self):
        return {"root": self.root, "db": None, "pid": None}

    def __len__(self):
        return self._connect().execute("SELECT rows FROM counts").fetchone()[0]

    def __getitem__(self, uid):
        row = self._connect().execute(
            "SELECT shards.path, targets.row_idx FROM targets JOIN shards ON targets.shard=shards.id WHERE uid=?", (str(uid),)
        ).fetchone()
        if row is None:
            raise KeyError(uid)
        return str(self.root / row[0]), row[1]

    def __contains__(self, uid):
        return self._connect().execute("SELECT 1 FROM targets WHERE uid=?", (str(uid),)).fetchone() is not None

    def __iter__(self):
        return (row[0] for row in self._connect().execute("SELECT uid FROM targets"))


def stage_teacher_targets(root, destination):
    """One sequential volume read per shard per machine, before torchrun forks.

    All ranks and workers then use the same SSD files/page cache. Large shards
    become 128-row SSD parts: random access parses a small footer, even after
    LRU eviction. The volume retains hundreds of files, with no per-UID files.
    """
    from concurrent.futures import ThreadPoolExecutor
    root, destination = Path(root), Path(destination)
    manifest = root / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("shards_failed", 0):
        raise ValueError("Teacher target manifest contains failed shards")
    if (root / TEACHER_INDEX).exists():
        index = TeacherTargetIndex(root)
        files = [(root / path, size) for path, size in index._connect().execute("SELECT path,size_bytes FROM shards")]
        index.db.close()
    else:  # Compatibility with older extractions; build the index once locally.
        files = [(path, path.stat().st_size) for path in sorted(root.rglob("*.parquet"))]
    if not files:
        raise ValueError(f"No teacher target shards in {root}")
    destination.mkdir(parents=True, exist_ok=True)
    needed = sum(size for _, size in files)
    if shutil.disk_usage(destination).free < needed * 1.1 + 1024**3:
        raise RuntimeError(f"Insufficient local SSD for {needed / 1024**3:.1f} GiB teacher targets")
    def copy(item):
        import pyarrow.parquet as pq
        source, size = item
        target = destination / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.stat().st_size != size:
            raise ValueError(f"Teacher target size changed during staging: {source}")
        with pq.ParquetFile(source) as pf:
            if pf.metadata.num_rows > 128:
                target.mkdir()
                parts = []
                for i, batch in enumerate(pf.iter_batches(batch_size=128)):
                    part = target / f"part-{i:05d}.parquet"
                    # Each part has a bounded footer and single-row access.
                    import pyarrow as pa
                    table = pa.Table.from_batches([batch]).replace_schema_metadata({
                        b"tilawa_uids": json.dumps(batch.column(batch.schema.get_field_index("uid")).to_pylist()).encode()})
                    pq.write_table(table, part, row_group_size=1,
                                   compression="zstd", write_statistics=False, use_dictionary=False)
                    parts.append(part)
                return parts, True
            if any(pf.metadata.row_group(i).num_rows > 1 for i in range(pf.num_row_groups)):
                # Older exports used huge groups. Repack once on this machine
                # instead of expanding those groups on every random lookup.
                with pq.ParquetWriter(target, pf.schema_arrow, compression="zstd",
                                      write_statistics=False, use_dictionary=False) as writer:
                    for batch in pf.iter_batches(batch_size=16):
                        writer.write_batch(batch, row_group_size=1)
                    writer.add_key_value_metadata(pf.metadata.metadata or {})
                return [target], True
            else:
                shutil.copyfile(source, target)
                if target.stat().st_size != size:
                    raise ValueError(f"Truncated teacher target during staging: {source}")
                return [target], False
    with ThreadPoolExecutor(max_workers=4) as pool:
        copied = list(pool.map(copy, files))
    repacked = any(changed for _, changed in copied)
    if (root / TEACHER_INDEX).exists() and not repacked:
        shutil.copyfile(root / TEACHER_INDEX, destination / TEACHER_INDEX)
    else:
        write_teacher_index(destination, [path for paths, _ in copied for path in paths])
    if manifest.exists():
        shutil.copyfile(manifest, destination / manifest.name)
    return {"dir": str(destination), "shards": len(files), "bytes": needed}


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
# E3+++ (PLAN-v3 §3.B): opt in with cfg["e3pp_modes"] = E3_MODES_V3.
E3_MODES_V3 = E3_MODES + ("shadda_drop", "shadda_add", "madd_short", "foreign",
                          "tafkheem_swap", "ghunna_drop", "qalqalah_drop")
PAIRED_MODES = frozenset({"consonant", "vowel", "shadda_drop", "shadda_add", "madd_short",
                          "tafkheem_swap", "ghunna_drop", "qalqalah_drop"})  # error + control
_E3_DUR_MULT = {"random": 1.25, "consonant": 1.0, "vowel": 1.0, "concat": 2.0, "word": 1.4, "restart": 1.5,
                "shadda_drop": 1.0, "shadda_add": 1.05, "madd_short": 0.95, "foreign": 1.4,
                "tafkheem_swap": 1.0, "ghunna_drop": 1.0, "qalqalah_drop": 1.0}


def e3pp_modes(cfg: dict) -> tuple[str, ...]:
    """`cfg["e3pp_modes"]` (`"v3"`, list, or comma string) validated against `E3_MODES_V3`; default `E3_MODES`."""
    modes = cfg.get("e3pp_modes") or E3_MODES
    if isinstance(modes, str) and modes.strip().lower() == "v3":
        return E3_MODES_V3
    modes = tuple(m.strip() for m in modes.split(",")) if isinstance(modes, str) else tuple(modes)
    unknown = set(modes) - set(E3_MODES_V3)
    if unknown:
        raise ValueError(f"Unknown E3++ modes {sorted(unknown)}; expected a subset of {E3_MODES_V3}")
    return modes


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
    modes = e3pp_modes(cfg)
    proxies = []
    for host in eligible:
        base_dur = float(host["duration_s"])
        h_uid = host["uid"]
        h_rec = host["reciter_id"]
        h_src = host.get("source", "e3pp")
        h_s, h_a = host["surah"], host["ayah"]
        for mode in modes:
            est_dur = min(max_s, max(3.0, base_dur * _E3_DUR_MULT[mode]))
            for role in range(2 if mode in PAIRED_MODES else 1):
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


# Anti-LM mode weights for E3+++ (keeps random + consonant/vowel strong instead of diluted by shadda/madd).
# Relative weights: `paired_bucket_sample` normalizes over the modes present. The tajweed modes came later and
# ride on top, so the older modes keep their ratios.
E3_V3_MODE_WEIGHTS: dict[str, float] = {
    "random": 0.25,
    "consonant": 0.25,
    "vowel": 0.15,
    "shadda_drop": 0.07,
    "shadda_add": 0.06,
    "madd_short": 0.07,
    "foreign": 0.06,
    "concat": 0.03,
    "word": 0.03,
    "restart": 0.03,
    "tafkheem_swap": 0.03,
    "ghunna_drop": 0.03,
    "qalqalah_drop": 0.03,
}
# Tajweed polish (a short warm-started run): contrastive pairs for every aux head, sums to 1.
E3_V3_POLISH_MODE_WEIGHTS: dict[str, float] = {
    "random": 0.16,
    "consonant": 0.16,
    "vowel": 0.12,
    "shadda_drop": 0.10,
    "shadda_add": 0.10,
    "madd_short": 0.06,
    "tafkheem_swap": 0.10,
    "ghunna_drop": 0.08,
    "qalqalah_drop": 0.08,
    "foreign": 0.02,
    "concat": 0.01,
    "restart": 0.01,
}


def paired_bucket_sample(entries, indices, count, rng, mode_weights: dict[str, float] | None = None):
    """Sample online error/control pairs as units, retaining their 1:1 count.

    When `mode_weights` is given (e.g. `E3_V3_MODE_WEIGHTS`), E3++ modes are sampled
    according to their relative weights while keeping paired (error, control) units intact.
    """
    if mode_weights:
        by_mode: dict[str, list[list[int]]] = defaultdict(list)
        other: list[list[int]] = []
        for idx in indices:
            proxy = entries[idx].get("_e3pp")
            if proxy:
                mode, role = proxy[1], proxy[2]
                if mode in PAIRED_MODES:
                    if role == 0:
                        by_mode[mode].append([idx, idx + 1])
                else:
                    by_mode[mode].append([idx])
            else:
                other.append([idx])
        if by_mode:
            present = sorted(by_mode)
            raw_w = {m: float(mode_weights.get(m, 0.05)) for m in present}
            total_w = sum(raw_w.values())
            sampled: list[int] = []
            for mode in present:
                units = by_mode[mode]
                target = max(2 if mode in PAIRED_MODES else 1, int(round(count * (raw_w[mode] / total_w))))
                if mode in PAIRED_MODES and target % 2 == 1:
                    target += 1
                got: list[int] = []
                while len(got) < target:
                    rng.shuffle(units)
                    for unit in units:
                        got.extend(unit)
                        if len(got) >= target:
                            break
                sampled.extend(got)
            return sampled

    units = []
    for idx in indices:
        proxy = entries[idx].get("_e3pp")
        if proxy and proxy[1] in PAIRED_MODES:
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
        self._events = None

    def events(self) -> list:
        """Recorded breath / cough / filler bank for `foreign` (`cfg["nonspeech_bank"]`, a `load_bank` npz); empty
        means synthetic noise bursts."""
        if self._events is None:
            path = self.cfg.get("nonspeech_bank")
            if path:
                from v2_phone_aug import load_bank
                self._events = load_bank(path)
            else:
                self._events = []
        return self._events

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
                # Up to `per` word pairs for every (class, from, to) contrast in this reciter's repertoire,
                # then round-robin across contrasts under a total clip cap, so no contrast starves another.
                per = int(self.cfg.get("e3pp_pairs_per_contrast", 2))
                cap = int(self.cfg.get("e3pp_support_max", 128))
                found = defaultdict(list)
                for word, hosts in words.items():
                    if len(hosts) < 2:
                        continue
                    for j, char in enumerate(word):
                        for cls, swaps in SWAPS.items():
                            for to in swaps.get(char, ()):
                                donors = words.get(word[:j] + to + word[j + 1:])
                                if donors and len(found[(cls, char, to)]) < per:
                                    found[(cls, char, to)].append(hosts[:2] + donors[:1])
                support = set()
                for k in range(per):
                    for contrast in sorted(found):
                        if k < len(found[contrast]) and len(support | set(found[contrast][k])) <= cap:
                            support.update(found[contrast][k])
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
        elif mode == "foreign":
            pool = self.pool(reciter, uid, window=16, include_support=False)
            ci = pool.by_key.get((entry["surah"], entry["ayah"]), 0)
            ex = pool.non_speech(ci, rng, self.events())
            if len(ex.wav) / 16000 > max_s:
                ex = pool.non_speech(ci, rng, self.events(), n_events=(1, 1), p_silence=0.0)
        elif mode in PAIRED_MODES:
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
                "speech_state_20ms": ex.speech_state,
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


def load_blocklist_sets(blocklist_path: str | Path) -> dict[str, set[str]]:
    """Load frozen `bench_v2_blocklist.json` into O(1) lookup sets."""
    p = Path(blocklist_path)
    if not p.exists():
        return {"forbidden_patterns": set(), "reciters": set(), "uids": set()}
    doc = json.loads(p.read_text(encoding="utf-8"))

    fw = doc.get("licenseFirewall") or {}
    forbidden_sources = fw.get("forbiddenSources") or []
    forbidden_patterns = {item["pattern"].lower() for item in forbidden_sources if item.get("pattern")}

    reciters: set[str] = set()
    named = doc.get("namedReciters") or {}
    for r in named.get("labV1", []):
        for key in ("nameEn", "nameAr", "readId"):
            if r.get(key) is not None:
                reciters.add(str(r[key]).strip().lower())
    for r in (named.get("zaibihassanV1") or {}).get("reciters", []):
        for key in ("nameEn", "folder"):
            if r.get(key):
                reciters.add(str(r[key]).strip().lower())
    for r in (named.get("quranLabV1") or {}).get("reciters", []):
        for key in ("nameEn", "nameAr", "readId"):
            if r.get(key) is not None:
                reciters.add(str(r[key]).strip().lower())
        if r.get("readId") is not None:
            reciters.add(f"lab:{r['readId']}".lower())
        for list_key in ("reciterIds", "aliases"):
            for val in r.get(list_key) or []:
                if val:
                    reciters.add(str(val).strip().lower())
    for spk in (doc.get("helpV1Eval") or {}).get("speakersAll", []):
        reciters.add(str(spk).strip().lower())
    for spk in (doc.get("qdatBench") or {}).get("speakerPrefixes", []):
        reciters.add(str(spk).strip().lower())
    for spk in (doc.get("juz1To13Private") or {}).get("speakers", []):
        reciters.add(str(spk).strip().lower())
    for spk in (doc.get("fieldEvalV2") or {}).get("contributorHashes", []):
        reciters.add(str(spk).strip().lower())

    uids: set[str] = set()
    for v in (doc.get("goldPerV1") or {}).get("tlogKeys", []):
        uids.add(str(v).strip().lower())
    for v in (doc.get("goldPerV1") or {}).get("helpClipIds", []):
        uids.add(str(v).strip().lower())
    for v in (doc.get("qdatBench") or {}).get("clipIds", []):
        uids.add(str(v).strip().lower())
    for v in (doc.get("qdatBench") or {}).get("originalIds", []):
        uids.add(str(v).strip().lower())
    for v in (doc.get("helpV1Eval") or {}).get("clipIdsAll", []):
        uids.add(str(v).strip().lower())
    for v in (doc.get("fieldEvalV2") or {}).get("sessionIds", []):
        uids.add(str(v).strip().lower())

    return {"forbidden_patterns": forbidden_patterns, "reciters": reciters, "uids": uids}


def is_blocked_entry(entry: dict, blocklist: dict[str, set[str]]) -> bool:
    source = str(entry.get("source", "")).lower()
    for pat in blocklist["forbidden_patterns"]:
        if pat in source:
            return True
    uid = str(entry.get("uid", "")).strip().lower()
    if uid and uid in blocklist["uids"]:
        return True
    reciter = str(entry.get("reciter_id", "")).strip().lower()
    if reciter and reciter in blocklist["reciters"]:
        return True
    return False


# Six ayahs whose `ref-v3.json` labels were fixed after `corpus-v2` was frozen:
# 4:171, 6:65, 6:99, 22:11, 62:11 (missing connecting kasra `i` on tanween before `ٱن`),
# and 41:44 (missing fatha `a` on tasheel hamza `ءَا۬عْجَمِىٌّۭ`).
REF_V3_PATCHED_AYAHS: frozenset[tuple[int, int]] = frozenset({
    (4, 171),
    (6, 65),
    (6, 99),
    (22, 11),
    (62, 11),
    (41, 44),
})


def load_ref_v3_patch(ref_v3_path: str | Path | None) -> dict[tuple[int, int], tuple[list[int], dict[str, str]]]:
    """Load fixed `(ref_v3_ids, aux)` for the 6 patched ayahs from `ref-v3.json`."""
    if not ref_v3_path:
        return {}
    p = Path(ref_v3_path)
    if not p.is_file():
        return {}
    from v2_teacher_model import encode_ref_v3_compact
    doc = json.loads(p.read_text(encoding="utf-8"))
    out: dict[tuple[int, int], tuple[list[int], dict[str, str]]] = {}
    for ay in doc.get("ayahs") or ():
        key = (int(ay["s"]), int(ay["a"]))
        if key in REF_V3_PATCHED_AYAHS:
            out[key] = (encode_ref_v3_compact(ay["p"]), dict(ay["aux"]))
    return out


def apply_ref_v3_patch(
    entry: dict,
    ref_patch: dict[tuple[int, int], tuple[list[int], dict[str, str]]],
) -> dict:
    """Refresh stale `corpus-v2` `ref_v3_ids` / `aux` on canonical single-ayah clips in `REF_V3_PATCHED_AYAHS`."""
    if not ref_patch or entry.get("_online_generated"):
        return entry
    if entry.get("target_kind") in ("ensemble_as_said_reclaimed", "super_teacher_as_said", "acoustic_pseudo_label"):
        return entry
    bucket = entry.get("bucket_canonical") or entry.get("bucket")
    if bucket not in (None, "clean_mushaf"):
        return entry
    surah, ayah = entry.get("surah"), entry.get("ayah")
    if surah is None or ayah is None:
        return entry
    key = (int(surah), int(ayah))
    patched = ref_patch.get(key)
    if patched is None:
        return entry
    if entry.get("ayah_end", ayah) != ayah:
        return entry
    if not entry.get("complete_ayah", not entry.get("is_resegmented", False)):
        return entry
    if not entry.get("waqf_final", True):
        return entry
    ids, aux = patched
    updated = dict(entry)
    updated["ref_v3_ids"] = list(ids)
    if "target_ids" in updated:
        updated["target_ids"] = list(ids)
    if updated.get("aux") is not None or "aux" in updated:
        updated["aux"] = dict(aux)
    return updated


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
        n_pairs = int(cfg.get("e1b_dev_pairs", 4))
        if proxies and n_pairs > 0 and "e1b-dev" not in dev:
            generator = OnlineE3PP(synthesis_entries, {**cfg, "seed": int(cfg.get("seed", 42)) + 1000003})
            total_pairs = len(proxies) // 2
            if n_pairs > 4 and total_pairs > n_pairs:
                # Spread wider Phase 3 honesty checks evenly across reciters and surahs while
                # keeping each (edited, clean-control) pair adjacent.
                selected = []
                for k in range(n_pairs):
                    p_idx = (k * total_pairs) // n_pairs
                    selected.extend(proxies[2 * p_idx : 2 * p_idx + 2])
            else:
                selected = proxies[: n_pairs * 2]
            pairs = []
            for proxy in selected:
                row = generator.generate(proxy)
                # Materialized dev audio is small, deterministic and never augmented.
                pairs.append({**row, "uid": "dev:" + row["uid"]})
            dev["e1b-dev"] = pairs
    return entries, dev
