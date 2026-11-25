"""Shared, fail-closed v2 corpus policy, labels, alignment and manifest utilities.

No source audio, identifiers from private sessions, or private metadata belongs
in the public inventory. The on-volume manifest is aggregate-only as well.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import tarfile
import unicodedata

from bench_v2_blocklist import (is_blocked_help_clip, is_blocked_help_speaker,
    is_blocked_qdat, is_blocked_reciter, is_blocked_tlog, is_forbidden_source)

SCHEMA = 'tilawa-corpus-v2/1'
SR = 16000
AUX = ('gem', 'madd', 'tafkheem', 'ghunna', 'qalqalah')
ALLOWED_LICENSES = {'mit', 'apache-2.0', 'cc0-1.0', 'cc0', 'cc-by-4.0'}
BUCKETS = ('phone_crowd', 'clean_mushaf', 'broad_arabic')
SOURCES = {
    'tarteel-ai/tlog': 'phone_crowd',
    'help/v1': 'phone_crowd', 'field-dev-v2': 'phone_crowd',
    'sobolev210/quran-recitation-errors': 'phone_crowd',
    'azizbekphd/ikhlas_recitations': 'phone_crowd', 'obadx/qdat': 'phone_crowd',
    'obadx/muaalem-annotated-v3': 'clean_mushaf',
    'zaibihassan/Quranic-Recitation-Data': 'clean_mushaf',
    'rabah2026/Quran-Ayah-Corpus': 'clean_mushaf',
    'fawazahmed0/quran-audio': 'clean_mushaf',
    'Salama1429/tarteel-ai-everyayah-Quran': 'clean_mushaf',
    'mozilla-foundation/common_voice_18_0': 'broad_arabic',
    'MohamedRashad/common-voice-18-arabic': 'broad_arabic',
    'google/fleurs': 'broad_arabic', 'MohamedRashad/fleurs-ar-eg': 'broad_arabic',
    'MBZUAI/ClArTTS': 'broad_arabic', 'MBZUAI/ArVoice': 'broad_arabic',
}


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def source_slug(source: str) -> str:
    if source not in SOURCES:
        raise ValueError('unregistered source')
    return source.replace('/', '--')


def qdat_original_ids_sha256(blocklist: dict) -> str:
    return sha256(json.dumps(sorted(blocklist['qdatBench']['originalIds'])).encode())


def normalized_qdat_valid(normalized: dict, blocklist: dict, blocklist_sha: str) -> bool:
    """A metadata edit cannot invalidate QDAT exclusion provenance; ID edits do."""
    hashes=normalized.get('pcm_sha256',[])
    provenance=(normalized.get('qdat_original_ids_sha256')==qdat_original_ids_sha256(blocklist)
                if 'qdat_original_ids_sha256' in normalized
                else normalized.get('blocklist_sha256')==blocklist_sha)
    return (provenance and normalized.get('rows')==len(blocklist['qdatBench']['originalIds']) and
            len(set(hashes))==len(hashes)==len(set(blocklist['qdatBench']['pcmSha256'])) and
            all(re.fullmatch('[0-9a-f]{64}',h) for h in hashes))


def license_decision(source: str, info: dict, blocklist: dict) -> str | None:
    forbidden = is_forbidden_source(blocklist, source)
    if forbidden:
        return 'firewall: ' + forbidden['license']
    if source in {x['dataset'] for x in blocklist['licenseFirewall']['evalOnlySources']}:
        return 'evaluation-only source'
    if source not in SOURCES:
        return 'unregistered source'
    if info.get('error'):
        return info['error']
    approved_tlog=(source=='tarteel-ai/tlog' and info.get('gated')=='auto' and
                   info.get('revision')=='9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51' and
                   info.get('license')=='cc-by-4.0' and info.get('gate_access_verified') is True)
    if info.get('gated') not in (False, None) and not approved_tlog:
        return 'gated dataset: ' + str(info['gated'])
    if not info.get('revision'):
        return 'missing immutable revision'
    licenses = info.get('license')
    licenses = licenses if isinstance(licenses, list) else [licenses]
    if not licenses or any(str(x).lower() not in ALLOWED_LICENSES for x in licenses):
        return 'missing or non-permissive license metadata: ' + str(licenses)
    return None


# A conservative cross-corpus canonicalization. Exact/fuzzy aliases are also
# compared to the frozen lab identities; all uncertain surname hits are rejected.
ALIASES = {
    'abdulsamad': 'Abdul Basit Abdul Samad', 'abdulbasit': 'Abdul Basit Abdul Samad',
    'abdulbasitabdussamad': 'Abdul Basit Abdul Samad',
    'husary': 'Mahmoud Khalil Al Husary', 'alhusary': 'Mahmoud Khalil Al Husary',
    'minshawi': 'Muhammad Siddiq Al Minshawi', 'menshawi': 'Muhammad Siddiq Al Minshawi',
    'alafasy': 'Mishary Rashid Alafasy',
}


def _name_tokens(name: str) -> list[str]:
    from lab_reciters import en_tokens, ar_tokens
    clean=re.sub(r'\([^)]*\)|\d+kbps|\d+kbs|\d+', ' ',name,flags=re.I)
    clean=re.sub(r'\b(murattal|mujawwad|hafs|warsh|qaloon|tajweed|tajwid|muallim|teacher|hadr|mp3)\b',
                 ' ',clean.replace('_',' '),flags=re.I)
    return en_tokens(clean) or ar_tokens(clean)


_RECITER_ROSTER=[]
_RECITER_ROSTER_SIGNATURE=None


def configure_reciters(names):
    """Freeze aliases against the source's public full-name roster, once/run."""
    global _RECITER_ROSTER,_RECITER_ROSTER_SIGNATURE
    signature=tuple(sorted(set(names)))
    if signature==_RECITER_ROSTER_SIGNATURE:return
    _RECITER_ROSTER_SIGNATURE=signature
    _RECITER_ROSTER=[_name_tokens(n) for n in signature if _name_tokens(n)]
    canonical_reciter.cache_clear()


@lru_cache(maxsize=2048)
def canonical_reciter(name: str) -> str:
    from lab_reciters import same_person
    words=_name_tokens(name)
    if not words:return ''
    aliases={''.join(_name_tokens(alias)):_name_tokens(person) for alias,person in ALIASES.items()}
    words=aliases.get(''.join(words),words)
    def key(tokens):return tokens[0]+'.'+tokens[-1] if len(tokens)>1 else tokens[0]
    # A unique surname or first+last match connects short EveryAyah slugs to
    # full archive names. Ambiguous surnames retain their original identity.
    exact_surnames=[p for p in _RECITER_ROSTER if p[-1]==words[-1]]
    matches=[p for p in _RECITER_ROSTER if same_person(words,p)]
    surname_keys={key(p) for p in exact_surnames}
    if len(surname_keys)==1:return next(iter(surname_keys))
    matched_keys={key(p) for p in matches}
    return next(iter(matched_keys)) if len(matched_keys)==1 else key(words)


class ExclusionPolicy:
    def __init__(self, blocklist: dict, field_split: dict | None = None):
        self.blocklist = blocklist
        self.field_split = field_split or {}
        self.training_sessions = set(self.field_split.get('trainingEligibleSessionIds', []))
        self.private_speakers = set(blocklist['juz1To13Private']['speakers'])
        self.blocked_hashes = set(blocklist['qdatBench']['pcmSha256'])
        self.blocked_canonical = {canonical_reciter(x.get('nameEn', '')) for x in
            [*blocklist['namedReciters']['labV1'], *blocklist['namedReciters']['zaibihassanV1']['reciters']]}

    def reject(self, source: str, row: dict) -> str | None:
        if is_forbidden_source(self.blocklist, source):
            return 'forbidden_source'
        if source not in SOURCES:
            return 'unregistered_source'
        speaker = str(row.get('speaker_id') or row.get('speaker') or '')
        clip = str(row.get('clip_id') or row.get('id') or '')
        if speaker in self.private_speakers:
            return 'private_eval_speaker'
        # Apply the union to every source, even if an adapter accidentally points
        # a benchmark row at a different registered source.
        if is_blocked_help_speaker(self.blocklist, speaker):
            return 'help_eval_speaker'
        if clip and is_blocked_help_clip(self.blocklist, clip):
            return 'help_eval_clip'
        if row.get('audio_sha256') in self.blocked_hashes:
            return 'qdat_eval_hash'
        if is_blocked_qdat(self.blocklist, clip_id=clip,
            original_id=row.get('original_id'), pcm_sha256=row.get('audio_sha256'), speaker_disjoint=True):
            return 'qdat_eval_speaker_or_clip'
        if row.get('shard') is not None and row.get('row') is not None:
            if is_blocked_tlog(self.blocklist, row['shard'], row['row']):
                return 'gold_tlog_row'
        names = [str(row.get(k) or '') for k in ('reciter', 'reciter_id',
                 'reciter_english_name', 'reciter_arabic_name', 'folder')]
        for name in filter(None, names):
            if (canonical_reciter(name) in self.blocked_canonical or
                is_blocked_reciter(self.blocklist, name_en=name, name_ar=name)):
                return 'blocked_reciter'
        if source == 'obadx/qdat' and not row.get('original_id'):
            return 'missing_qdat_speaker'
        if source == 'help/v1' and row.get('split') != 'train':
            return 'not_help_train'
        if source == 'field-dev-v2':
            if row.get('session_id') not in self.training_sessions:
                return 'not_training_eligible_session'
            if row.get('consent', {}).get('training') is not True:
                return 'no_training_consent'
            if row.get('field_split') != 'field-dev-v2':
                return 'not_field_dev'
        return None


def normalize_arabic(text: str) -> str:
    if not isinstance(text, str):
        text = '' if text is None else str(text)
    text = unicodedata.normalize('NFKC', text)
    text = ''.join(c for c in text if not unicodedata.combining(c) and c != 'ـ')
    text = text.translate(str.maketrans('ٱأإآى', 'ااااي'))
    return re.sub(r'[^\u0621-\u064a]+', '', text)


class Reference:
    def __init__(self, doc: dict):
        assert doc['version'] == 'ref-v3' and doc['inventory']['size'] == 38
        self.doc = doc
        self.char_ids = {v['char']: v['id'] for v in doc['inventory']['vocab'] if v['char']}
        self.by_ayah = {(r['s'], r['a']): r for r in doc['ayahs']}
        self.by_text = defaultdict(list)
        for r in doc['ayahs']:
            self.by_text[normalize_arabic(' '.join(r['w']))].append(r)

    def resolve(self, row: dict) -> dict | None:
        if row.get('surah') and row.get('ayah'):
            r = self.by_ayah.get((int(row['surah']), int(row['ayah'])))
            if r and int(row.get('ayah_end') or row['ayah']) == r['a']:
                return r
        matches = self.by_text.get(normalize_arabic(row.get('text') or row.get('uthmani') or ''), [])
        return matches[0] if len(matches) == 1 else None

    def targets(self, entry: dict) -> tuple[list[int], dict]:
        ids = [self.char_ids[c] for c in entry['p']]
        aux = {k: [int(c) for c in entry['aux'][k]] for k in AUX}
        return ids, aux


def load_tlog_clean(path: Path) -> dict:
    """Only human-calibrated clean-match labels may re-enter the short-clip pool."""
    clean={}
    with open(path) as f:
        for line in f:
            row=json.loads(line)
            if row['bucket']=='clean-match':
                key=(row['shard'],int(row['row']))
                if key in clean:raise ValueError('duplicate tlog clean label')
                clean[key]={k:row[k] for k in ('per','meanConf','ref','cluster')}
    return clean


class LegacyReferenceSpans:
    """Reverse student.reference_phonemes exactly, including cross-ayah spans.

    v2 concatenates slices with no separator, so both edges must coincide with
    canonical word boundaries. Ambiguous repeated text has no invented location.
    """
    def __init__(self, legacy: dict, reference: Reference):
        self.reference=reference
        self.keys=[];self.offsets=[];pieces=[];offset=0
        for entry in legacy['ayahs']:
            canonical=reference.by_ayah[(entry['s'],entry['a'])]
            if entry['w']!=canonical['w']:raise ValueError('v2/v3 word inventory mismatch')
            for wi,start in enumerate(entry['o']):
                self.keys.append((entry['s'],entry['a'],wi));self.offsets.append(offset+start)
            pieces.append(entry['p']);offset+=len(entry['p'])
        self.text=''.join(pieces)
        self.ends={end:i+1 for i,end in enumerate(self.offsets[1:]+[offset])}
        self.prefix=defaultdict(list)
        for i,start in enumerate(self.offsets):self.prefix[self.text[start:start+8]].append(i)

    @lru_cache(maxsize=8192)
    def word_keys(self, text: str) -> tuple | None:
        if not text:return None
        candidates=self.prefix.get(text[:8],[]) if len(text)>=8 else range(len(self.keys))
        matches=[]
        for i in candidates:
            start=self.offsets[i];end=self.ends.get(start+len(text))
            if end is not None and self.text.startswith(text,start):
                matches.append((i,end))
                if len(matches)>1:return None
        if not matches:return None
        i,end=matches[0]
        return tuple(self.keys[i:end])

    def resolve(self, text: str, build_entry) -> dict | None:
        keys=self.word_keys(text)
        if not keys:return None
        s,a,_=keys[0];se,ae,_=keys[-1]
        # Cross-surah labels cannot be represented by the corpus's ayah range.
        if s!=se:return None
        first=self.reference.by_ayah[(s,a)]
        if a==ae and len(keys)==len(first['w']):return first
        words=[self.reference.by_ayah[(ss,aa)]['w'][wi] for ss,aa,wi in keys]
        entry=build_entry(s,a,words)
        if entry is None:return None
        entry['_word_keys']=list(keys);entry['ayah_end']=ae
        entry['partial']=keys[0][2]!=0 or keys[-1][2]!=len(self.reference.by_ayah[(s,ae)]['w'])-1
        return entry


def greedy_ctc(logp, vocab) -> tuple[str,float]:
    """Emitted-token confidence, identical to tlog_pass.greedy (not frame mean)."""
    import numpy as np
    tokens=logp.argmax(-1);raw=[];confs=[];prev=-1
    for frame,token in enumerate(tokens):
        if token and token!=prev:
            raw.append(vocab[int(token)]);confs.append(float(np.exp(logp[frame,token])))
        prev=token
    return ''.join(raw),sum(confs)/len(confs) if confs else 0.


def tlog_rejection(per, ratio, mean_conf, clean_match: bool) -> str | None:
    reason=None
    if not math.isfinite(mean_conf) or mean_conf<.80:reason='tlog_low_conf'
    elif not math.isfinite(per) or not 0<=per<=(.12 if clean_match else .05):reason='tlog_per_above_thresh'
    elif not math.isfinite(ratio) or not .90<=ratio<=1.10:reason='tlog_length_ratio'
    return 'tlog_long_unclean' if reason and not clean_match else reason


def purge_source_staging(root: Path, run_id: str, source: str) -> dict:
    """Remove exactly one registered source, without following escaped symlinks."""
    import shutil
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',run_id):raise ValueError('invalid run ID')
    slug=source_slug(source)
    root=root.resolve();run=root/run_id;dest=run/slug
    if run.is_symlink() or dest.is_symlink() or not dest.resolve().is_relative_to(root):
        raise ValueError('staging source escaped root')
    existed=dest.exists()
    if existed:shutil.rmtree(dest)
    return {'run_id':run_id,'source':source,'removed':existed}


def validate_record(row: dict) -> None:
    required = {'uid','bucket','source','license','reciter_id','speaker_id','surah',
                'ayah','ayah_end','duration_s','audio_sha256','ref_v3_ids','aux',
                'waqf_final','word_cuts_ms','per_est','len_ratio','is_resegmented'}
    if missing := required - row.keys():
        raise ValueError(f'missing fields: {sorted(missing)}')
    if row['bucket'] not in BUCKETS or SOURCES.get(row['source']) != row['bucket']:
        raise ValueError('source/bucket mismatch')
    ids = row['ref_v3_ids']
    if not ids or any(type(i) is not int or not 1 <= i <= 37 for i in ids):
        raise ValueError('invalid atomic labels (blank is never a target)')
    if any(x == y for x, y in zip(ids, ids[1:])):
        raise ValueError('consecutive repeated atomic labels')
    limits = dict(gem=1, madd=7, tafkheem=2, ghunna=2, qalqalah=2)
    for k in AUX:
        a = row['aux'].get(k)
        if not isinstance(a, list) or len(a) != len(ids):
            raise ValueError('aux target length mismatch')
        if any(v is not None and (type(v) is not int or not 0 <= v <= limits[k]) for v in a):
            raise ValueError('invalid aux class')
    if not math.isfinite(row['duration_s']) or not 0 < row['duration_s'] <= 30.001:
        raise ValueError('invalid duration')
    if not re.fullmatch('[0-9a-f]{64}', row['audio_sha256']):
        raise ValueError('invalid audio hash')
    if type(row['waqf_final']) is not bool or type(row['is_resegmented']) is not bool:
        raise ValueError('invalid boolean')
    if row['source']=='tarteel-ai/tlog':
        if row.get('target_kind')!='aligned_clean_tlog' or row.get('tlog_filter') not in ('clean-match','long-unseen'):
            raise ValueError('tlog requires verified canonical clean targets')
        if tlog_rejection(row.get('per_est',float('nan')),row.get('len_ratio',float('nan')),
                          row.get('mean_conf',float('nan')),row['tlog_filter']=='clean-match'):
            raise ValueError('tlog clean quality filter')
        if not row.get('surah') or not row.get('ayah') or not row['word_cuts_ms'] or not row.get('phone_cuts_ms'):
            raise ValueError('tlog requires canonical alignment')
    prev = -1
    for wi, start, end in row['word_cuts_ms']:
        if type(wi) is not int or wi <= prev or not 0 <= start < end <= row['duration_s'] * 1000 + 1:
            raise ValueError('invalid word cuts')
        prev = wi
    if row.get('phone_cuts_ms') is not None:
        if len(row['phone_cuts_ms']) != sum(t!=1 for t in ids):
            raise ValueError('phone cut / atomic target length mismatch')
        if any(not 0 <= start < end <= row['duration_s']*1000+1 for start,end in row['phone_cuts_ms']):
            raise ValueError('invalid phone cuts')
    if row['bucket'] == 'clean_mushaf':
        if row['per_est'] is None or not math.isfinite(row['per_est']) or not 0 <= row['per_est'] <= .05:
            raise ValueError('studio PER filter')
        if row['len_ratio'] is None or not .90 <= row['len_ratio'] <= 1.10:
            raise ValueError('studio length filter')
        if not row['reciter_id'] or not row['surah'] or not row['ayah'] or not row['word_cuts_ms']:
            raise ValueError('unidentified/unaligned studio row')


def ctc_align(logp, target: list[int], blank: int = 0):
    """Exact CTC Viterbi alignment; return half-open frame spans, or None.

    Memory is O(T*S) bytes for traceback and O(S) floats for scores.
    Word boundaries are omitted by the caller for the legacy MIT aligner.
    """
    import numpy as np
    if not target or len(logp) < len(target):
        return None
    labels = np.array([blank] + [v for x in target for v in (x, blank)])
    T, S = len(logp), len(labels)
    score = np.full(S, -np.inf, dtype=np.float32)
    back = np.zeros((T, S), dtype=np.int8)
    score[:2] = logp[0, labels[:2]]
    skip = np.zeros(S, dtype=bool)
    skip[2:] = (labels[2:] != blank) & (labels[2:] != labels[:-2])
    for t in range(1, T):
        cand = np.stack([score, np.r_[-np.inf, score[:-1]],
                        np.where(skip, np.r_[-np.inf, -np.inf, score[:-2]], -np.inf)])
        back[t] = cand.argmax(axis=0)
        score = cand.max(axis=0) + logp[t, labels]
    s = S - 1 if score[-1] >= score[-2] else S - 2
    if not np.isfinite(score[s]):
        return None
    spans = [[-1, -1] for _ in target]
    for t in range(T - 1, -1, -1):
        if labels[s] != blank:
            k = (s - 1) // 2
            spans[k][0] = t
            if spans[k][1] == -1:
                spans[k][1] = t + 1
        if t:
            s -= int(back[t, s])
    return spans if all(a >= 0 and b > a for a,b in spans) else None


def pause_segments(wave, *, max_s: float = 30, min_s: float = 1, sr: int = SR) -> list[tuple[int,int]]:
    """Non-overlapping, sample-exact VAD pause cuts; retain the complete input.

    Prefer pauses >=160 ms near 24 s, fall back to the quietest 20 ms frame
    before 30 s. No duration-based arbitrary label slicing is permitted.
    """
    import numpy as np
    n = len(wave)
    if n <= max_s * sr:
        return [(0, n)] if n else []
    frame = sr // 50
    energy = np.array([np.sqrt(np.mean(wave[i:i+frame]**2)) for i in range(0,n,frame)])
    threshold = max(1e-4, float(np.quantile(energy, .80)) * .04)
    silent = energy < threshold
    pauses = []
    start = None
    for i, is_silent in enumerate([*silent, False]):
        if is_silent and start is None:
            start = i
        elif not is_silent and start is not None:
            if i - start >= 8:
                pauses.append((start + i) * frame // 2)
            start = None
    cuts, pos = [], 0
    while n - pos > max_s * sr:
        lo, hi = pos + int(max(min_s, max_s * .5) * sr), pos + int(max_s * sr)
        choices = [p for p in pauses if lo <= p <= hi]
        if choices:
            end = min(choices, key=lambda p: abs(p - pos - 24 * sr))
        else:
            a,b = int(math.ceil(lo/frame)), hi//frame
            end = (a + int(np.argmin(energy[a:b]))) * frame
        cuts.append((pos,end)); pos=end
    cuts.append((pos,n))
    return cuts


def pcm16(wave):
    import numpy as np
    return np.clip(np.rint(np.asarray(wave)*32768),-32768,32767).astype('<i2')


def pcm_sha256(wave) -> str:
    return sha256(pcm16(wave).tobytes())


class Deduplicator:
    """Single-writer, durable global deduplication during final packing.

    Only accepted records claim keys. A low-quality or blocked row can never
    prevent a later valid record from being retained.
    """
    def __init__(self, path: str | Path, *, bulk: bool = False):
        self.bulk = bulk
        self._pending_writes = 0
        self.db = sqlite3.connect(path)
        if bulk:
            self.db.execute('PRAGMA synchronous = OFF')
            self.db.execute('PRAGMA journal_mode = MEMORY')
            self.db.execute('PRAGMA temp_store = MEMORY')
            self.db.execute('PRAGMA cache_size = -262144')
        self.db.executescript('CREATE TABLE IF NOT EXISTS audio (hash TEXT PRIMARY KEY);'
            'CREATE TABLE IF NOT EXISTS ayah (reciter TEXT, surah INT, ayah INT, PRIMARY KEY(reciter,surah,ayah));'
            'CREATE TABLE IF NOT EXISTS word (reciter TEXT, surah INT, ayah INT, word INT, PRIMARY KEY(reciter,surah,ayah,word));')

    def audio_seen(self, digest: str) -> bool:
        return self.db.execute('SELECT 1 FROM audio WHERE hash=?',(digest,)).fetchone() is not None

    def novel_word_runs(self, row: dict) -> list[tuple[int,int]]:
        keys=row.get('canonical_words')
        if row['bucket']!='clean_mushaf' or not keys:return [(0,len(row['word_cuts_ms']))]
        fresh=[not self.db.execute('SELECT 1 FROM word WHERE reciter=? AND surah=? AND ayah=? AND word=?',
                (row['reciter_id'],*key)).fetchone() for key in keys]
        runs=[];start=None
        for i,value in enumerate([*fresh,False]):
            if value and start is None:start=i
            elif not value and start is not None:runs.append((start,i));start=None
        return runs

    def accept(self, row: dict) -> str | None:
        if self.db.execute('SELECT 1 FROM audio WHERE hash=?', (row['audio_sha256'],)).fetchone():
            return 'audio_sha256'
        keys = []
        word_keys=[(row['reciter_id'],*key) for key in row.get('canonical_words',[])] if row['bucket']=='clean_mushaf' else []
        if word_keys:
            existing=[bool(self.db.execute('SELECT 1 FROM word WHERE reciter=? AND surah=? AND ayah=? AND word=?',k).fetchone()) for k in word_keys]
            if all(existing):return 'canonical_reciter_surah_ayah'
            if any(existing):raise ValueError('partly duplicated utterance must be cropped to novel word runs')
            if self.bulk:
                self.db.execute('INSERT INTO audio VALUES (?)',(row['audio_sha256'],))
                self.db.executemany('INSERT INTO word VALUES (?,?,?,?)',word_keys)
                self._pending_writes += 1
                if self._pending_writes >= 10000:
                    self.db.commit()
                    self._pending_writes = 0
            else:
                with self.db:
                    self.db.execute('INSERT INTO audio VALUES (?)',(row['audio_sha256'],))
                    self.db.executemany('INSERT INTO word VALUES (?,?,?,?)',word_keys)
            return None
        # Older fixtures without word coverage retain the complete-ayah guard.
        # Only complete ayahs claim canonical keys; partial segments are deduped
        # by audio, so a short span cannot erase the remainder of an ayah.
        if row['bucket'] == 'clean_mushaf' and row.get('complete_ayah', False):
            keys = [(row['reciter_id'], row['surah'], a) for a in range(row['ayah'], row['ayah_end']+1)]
            if any(self.db.execute('SELECT 1 FROM ayah WHERE reciter=? AND surah=? AND ayah=?', k).fetchone() for k in keys):
                return 'canonical_reciter_surah_ayah'
        if self.bulk:
            self.db.execute('INSERT INTO audio VALUES (?)', (row['audio_sha256'],))
            self.db.executemany('INSERT INTO ayah VALUES (?,?,?)', keys)
            self._pending_writes += 1
            if self._pending_writes >= 10000:
                self.db.commit()
                self._pending_writes = 0
        else:
            with self.db:
                self.db.execute('INSERT INTO audio VALUES (?)', (row['audio_sha256'],))
                self.db.executemany('INSERT INTO ayah VALUES (?,?,?)', keys)
        return None

    def close(self):
        if self.bulk:
            self.db.commit()
        self.db.close()


def crop_word_run(row: dict, samples, first: int, end: int):
    """Keep a novel half-open word run and at most200ms of real edge context."""
    cuts=row['word_cuts_ms'];n=len(cuts)
    if first==0 and end==n:return row,samples
    if not 0<=first<end<=n:raise ValueError('invalid novel word run')
    a=max(0,round(cuts[first][1]*SR/1000)-SR//5)
    b=min(len(samples),round(cuts[end-1][2]*SR/1000)+SR//5)
    if first:a=max(a,round((cuts[first-1][2]+cuts[first][1])*SR/2000))
    if end<n:b=min(b,round((cuts[end-1][2]+cuts[end][1])*SR/2000))
    # Never let midpoint rounding step past the kept word/phone span edges.
    starts=[0]+[i+1 for i,t in enumerate(row['ref_v3_ids']) if t==1]
    if len(starts)!=n:raise ValueError('word cut / atomic boundary count mismatch')
    lo=starts[first];hi=starts[end]-1 if end<n else len(row['ref_v3_ids'])
    phone_lo=phone_hi=None
    if row.get('phone_cuts_ms') is not None:
        phone_lo=sum(t!=1 for t in row['ref_v3_ids'][:lo])
        phone_hi=sum(t!=1 for t in row['ref_v3_ids'][:hi])
        min_s=min(cuts[first][1], *(s for s,_ in row['phone_cuts_ms'][phone_lo:phone_hi]))
        max_e=max(cuts[end-1][2], *(e for _,e in row['phone_cuts_ms'][phone_lo:phone_hi]))
    else:
        min_s=cuts[first][1];max_e=cuts[end-1][2]
    a=max(0,min(a,math.floor(min_s*SR/1000)))
    b=min(len(samples),max(b,math.ceil(max_e*SR/1000)))
    if b<=a:b=min(len(samples),a+1)
    offset_ms=a*1000/SR;dur_ms=(b-a)*1000/SR
    def clamp_span(s,e):
        ns=max(0.0,min(dur_ms,s-offset_ms))
        ne=max(ns+1e-3,min(dur_ms+0.5,e-offset_ms))
        return [ns,ne]
    out={**row,'uid':sha256(f"{row['uid']}:{first}:{end}".encode()),
         'ref_v3_ids':row['ref_v3_ids'][lo:hi],
         'aux':{k:v[lo:hi] for k,v in row['aux'].items()},
         'word_cuts_ms':[[i-first,*clamp_span(s,e)] for i,s,e in cuts[first:end]],
         'duration_s':(b-a)/SR,'audio_sha256':sha256(samples[a:b].astype('<i2').tobytes()),
         'waqf_final':row['waqf_final'] and end==n,'is_resegmented':True,'complete_ayah':False}
    if row.get('phone_cuts_ms') is not None:
        out['phone_cuts_ms']=[clamp_span(s,e)
                              for s,e in row['phone_cuts_ms'][phone_lo:phone_hi]]
    if row.get('canonical_words'):
        out['canonical_words']=row['canonical_words'][first:end]
        out['surah'],out['ayah']=out['canonical_words'][0][:2]
        out['ayah_end']=out['canonical_words'][-1][1]
    if end<n:out.pop('legal_waqf',None)
    validate_record(out)
    return out,samples[a:b]


class ShardWriter:
    def __init__(self, root: Path, bucket: str, source: str, max_rows: int = 1000):
        self.root = root / 'shards' / bucket / source_slug(source)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_rows, self.count, self.index, self.tar = max_rows, 0, 0, None
        self.paths = []

    def write(self, row: dict, flac: bytes) -> dict:
        """Append one pair; return its tar path and member data byte ranges."""
        validate_record(row)
        if self.tar is None or self.count >= self.max_rows:
            self.close()
            self.path = self.root / f'shard-{self.index:04d}.tar'
            self.tar = tarfile.open(str(self.path)+'.tmp', 'w')
            self.paths.append(str(self.path)); self.index += 1; self.count = 0
        loc = {'tar': str(self.path)}
        for suffix, payload in [('flac', flac), ('json', json.dumps(row, ensure_ascii=False, sort_keys=True).encode())]:
            info = tarfile.TarInfo(row['uid'] + '.' + suffix)
            info.size = len(payload); info.mtime = 0
            self.tar.addfile(info, io.BytesIO(payload))
            # addfile leaves tar.offset after the data padded to 512-byte blocks.
            loc[suffix+'_offset'] = self.tar.offset - -(-len(payload)//512)*512
            loc[suffix+'_size'] = len(payload)
        self.count += 1
        return loc

    def close(self):
        if self.tar:
            self.tar.close(); Path(str(self.path)+'.tmp').replace(self.path); self.tar=None


INDEX_OMIT = {'aux', 'word_cuts_ms', 'phone_cuts_ms', 'canonical_words', 'legal_waqf', 'aligner'}


def index_line(row: dict, loc: dict, root: str = '/data') -> str:
    """One entries.jsonl line: the record minus per-token payloads (read lazily
    from the tar json member) plus tar byte ranges, path relative to the volume."""
    out = {k: v for k, v in row.items() if k not in INDEX_OMIT}
    out.update(loc, tar=str(Path(loc['tar']).relative_to(root)))
    return json.dumps(out, ensure_ascii=False) + '\n'


def summarize(source_reports: list[dict], blocklist: dict, *, complete: bool,
              target_hours: float = 5000) -> dict:
    buckets = {b: {'utterances':0, 'duration_s':0, 'hours':0, 'audio_samples':0} for b in BUCKETS}
    excluded, duplicates = Counter(), Counter()
    for r in source_reports:
        b = buckets[r['bucket']]
        b['utterances'] += r.get('utterances',0)
        b['audio_samples'] += r.get('audio_samples',round(r.get('duration_s',0)*SR))
        excluded.update(r.get('excluded',{})); duplicates.update(r.get('duplicates',{}))
    for b in buckets.values():
        b['duration_s']=b['audio_samples']/SR
        b['hours'] = b['duration_s'] / 3600
    hours = sum(b['hours'] for b in buckets.values())
    reasons=[]
    if not complete:reasons.append('source processing incomplete')
    if hours < target_hours:reasons.append(f'corpus below {target_hours:g} hour target')
    if not buckets['phone_crowd']['utterances']:reasons.append('phone/crowd bucket empty')
    if not buckets['clean_mushaf']['utterances']:reasons.append('clean mushaf bucket empty')
    if not buckets['broad_arabic']['utterances']:reasons.append('broad Arabic bucket empty')
    return {'schema':SCHEMA, 'volume':'tilawa-v2-data', 'target_hours':target_hours,
        'ready_for_phase_1_2':not reasons, 'readiness_reasons':reasons,
        'complete':complete, 'hours':hours,
        'utterances':sum(b['utterances'] for b in buckets.values()),
        'buckets':buckets, 'sources':source_reports,
        'excluded':dict(excluded), 'duplicates':dict(duplicates),
        'blocklist_counts':blocklist['counts'],
        'policy':{'speaker_disjoint':True, 'gated_sources':'skip except explicitly approved CC-BY-4.0 TLOG revision after authenticated access verification',
                  'private_sessions':'explicit trainingEligibleSessionIds AND training consent',
                  'legacy_kids_qasr_sada':'never read', 'sample_rate':SR, 'audio':'mono PCM16 FLAC',
                  'audio_sha256':'sha256 of stored FLAC decoded as 16k mono little-endian PCM16',
                  'aux_missing':'null values are masked, never treated as negative labels'}}


def inventory_markdown(doc: dict) -> str:
    lines = ['# V2 corpus inventory', '',
        f"Volume: `tilawa-v2-data`; schema: `{doc['schema']}`.", '',
        f"Actual stored corpus: **{doc['hours']:.6f} hours / {doc['utterances']:,} utterances**.",
        f"Phase 1.2 ready: **{str(doc['ready_for_phase_1_2']).lower()}**.", '',
        '| Source | Bucket | Hours | Utterances | Status |', '|---|---|---:|---:|---|']
    for r in doc['sources']:
        reason=r.get('reason') or r.get('status','')
        lines.append(f"| {r['source']} | {r['bucket']} | {r.get('duration_s',0)/3600:.6f} | {r.get('utterances',0):,} | {reason.replace('|','/')} |")
    lines += ['', 'Readiness: ' + '; '.join(doc['readiness_reasons']), '',
              'Counts above reflect actual accepted audio, after exclusions and global deduplication. '
              'The public inventory contains no session identifiers, contributor identifiers, audio, or private transcripts.', '',
              'Full aggregate provenance, exclusions and duplicate counts are in '
              '`tilawa-v2-data:/manifests/corpus-v2.json`.', '']
    return '\n'.join(lines)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest',type=Path);ap.add_argument('--markdown',type=Path)
    args=ap.parse_args();doc=json.loads(args.manifest.read_text())
    if args.markdown:args.markdown.write_text(inventory_markdown(doc))
    else:print(json.dumps(doc,indent=2))


# MIT quran-transcript / Muaalem phones -> frozen atomic inventory. This is
# applied to acoustic predictions, never Quran-Lab labels or checkpoints.
LEGACY_MAP = {'َ':'a','ِ':'i','ُ':'u','ا':'A','ۦ':'I','ۥ':'U',
              'ٲ':'ء','۾':'م','۪':'A','ـ':'A','\u06ea':'A'}
LEGACY_DROP = {'ڇ', '\u06dc', '\u0619'}


def atomic_hypothesis(raw: str, char_ids: dict) -> list[int]:
    chars=[]
    for c in raw:
        if c in LEGACY_DROP:continue
        c=LEGACY_MAP.get(c,c)
        if c not in char_ids or c=='|':continue
        if c in 'AIU' and chars and chars[-1]=={'A':'a','I':'i','U':'u'}[c]:chars.pop()
        if not chars or chars[-1]!=c:chars.append(c)
    return [char_ids[c] for c in chars]

if __name__=='__main__':main()
