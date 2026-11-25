"""Clean-room corpus preparation. All audio and processing stay on Modal.

    modal run modal/v2_corpus_ingest.py --stage audit
    modal run modal/v2_corpus_ingest.py --stage ingest --limit 1
    modal run --detach modal/v2_corpus_ingest.py --stage ingest --limit 0
    modal run --detach modal/v2_corpus_ingest.py --stage resume --run-id <run_id>
    modal run modal/v2_corpus_ingest.py --stage prefetch-zaibihassan --limit-reciters 1

Bulk runs must use --detach: a plain `modal run` dies with its local process.
`resume` re-admits an existing run's unfinished jobs (no complete receipt) under
the run's original fingerprint. A source-specific policy change requires purging
that source's old staging first; all other source receipts stay reusable.
"""
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent.parent
app = modal.App('tilawa-v2-corpus')
data = modal.Volume.from_name('tilawa-v2-data', create_if_missing=True)
cache = modal.Volume.from_name('tilawa-hf-cache')
private = modal.Volume.from_name('tilawa-private-eval')
help_v1 = modal.Volume.from_name('tilawa-help')
tlog = modal.Volume.from_name('tilawa-tlog')
student = modal.Volume.from_name('tilawa-student')
image = (modal.Image.debian_slim(python_version='3.12').apt_install('ffmpeg', 'libsndfile1')
         .pip_install('huggingface_hub==0.34.4', 'pyarrow==21.0.0', 'soundfile==0.13.1',
                      'soxr==0.5.0.post1', 'numpy==2.2.6', 'rapidfuzz==3.14.1')
         .env({'HF_HOME': '/cache/hf', 'HF_XET_HIGH_PERFORMANCE': '1'})
         .add_local_dir(ROOT / 'tools', '/repo/tools', ignore=['__pycache__', '*.pyc'])
         .add_local_file(ROOT / 'modal/v2_corpus_ingest.py', '/repo/ingest.py')
         .add_local_file(ROOT / 'packages/core/assets/ref-v3.json', '/repo/ref-v3.json'))
volumes = {'/data': data, '/cache': cache, '/private': private, '/help': help_v1, '/tlog': tlog, '/student': student}

@app.function(image=image, volumes=volumes, timeout=3600, cpu=2, memory=8192)
def audit():
    import json, glob, sys
    import pyarrow.parquet as pq
    sys.path.insert(0, '/repo/tools')
    out = {}
    for repo in ['obadx/qdat', 'MBZUAI/ClArTTS', 'MBZUAI/ArVoice', 'MohamedRashad/common-voice-18-arabic', 'MohamedRashad/fleurs-ar-eg']:
        paths = sorted(glob.glob('/cache/hf/hub/datasets--' + repo.replace('/', '--') + '/snapshots/*/**/*.parquet', recursive=True))
        if paths:
            p=pq.ParquetFile(paths[0]); rows=next(p.iter_batches(batch_size=1)).to_pylist()
            r=rows[0]; out[repo]={'files':len(paths),'schema':str(p.schema_arrow),'row':{k:('<audio>' if isinstance(v,dict) and ('bytes' in v or 'array' in v) else ('<array length '+str(len(v))+'>' if isinstance(v,list) else v)) for k,v in r.items()}}
    for name, path in [('split','/private/splits/help-v2-split.json'),('help_manifest','/private/help-v2/manifest.json')]:
        d=json.load(open(path)); out[name]={'keys':list(d),'shape':{k:(len(v) if isinstance(v,(list,dict)) else v) for k,v in d.items()}}
        if name=='help_manifest':
            for k,v in d.items():
                if isinstance(v,list) and v and isinstance(v[0],dict):out[name]['row_keys']=list(v[0]);out[name]['row_shape']={a:(list(b) if isinstance(b,dict) else type(b).__name__) for a,b in v[0].items()}
    labels=[json.loads(x) for x in open('/help/labels.jsonl') if x.strip()]; out['help_v1']={'rows':len(labels),'keys':list(labels[0]),'shape':{k:(list(v) if isinstance(v,dict) else type(v).__name__) for k,v in labels[0].items()}}
    Path('/data/manifests').mkdir(exist_ok=True,parents=True)
    Path('/data/manifests/input-audit.json').write_text(json.dumps(out,ensure_ascii=False,default=str))
    data.commit()
    print(json.dumps(out,ensure_ascii=False,default=str))
    return out

@app.local_entrypoint()
def main(stage: str='audit', limit: int=1, run_id: str='', source: str='', limit_reciters: int=0):
    if stage=='audit':audit.remote()
    elif stage=='discover':print(discover.remote())
    elif stage=='inspect':inspect_sources.remote()
    elif stage=='hashes':print(exclusion_hashes.remote())
    elif stage=='finalize':print(finalize.remote(run_id))
    elif stage=='ingest':print(run_ingest.remote(limit))
    elif stage=='resume':print(resume_ingest.remote(run_id))
    elif stage=='status':print(stage_status.remote(run_id))
    elif stage=='prefetch-zaibihassan':
        print(prefetch_zaibihassan.remote(run_id or 'affcf1ab3c9c-limit0',limit_reciters))
    elif stage=='purge-source':print(purge_source.remote(run_id,source))
    elif stage=='smoke-tlog':
        shards=['data/clean-00000-of-00411.parquet','data/unclean-00000-of-00332.parquet']
        import json
        print(json.dumps(list(Aligner().smoke_tlog.map(shards)),indent=2))

    else:raise ValueError(stage)

# This pinned repository mixes LFS pointers with ordinary Git Opus blobs.
# Resolve LFS objects in bulk; neither storage path uses per-file Hub HEADs.
prefetch_image = (modal.Image.debian_slim(python_version='3.12').apt_install('git', 'git-lfs')
    .pip_install('rapidfuzz==3.14.1','requests==2.32.4')
    .add_local_dir(ROOT/'tools','/repo/tools',ignore=['__pycache__','*.pyc'])
    .add_local_file(ROOT/'modal/v2_corpus_ingest.py','/repo/ingest.py'))


def zaibihassan_prefetch_groups(plan, run, staging, policy):
    """Select allowed verse paths before any audio fetch; receipts are read-only."""
    import json,re
    source='zaibihassan/Quranic-Recitation-Data'
    pending=set()
    for job in run['jobs']:
        if job['source']!=source:continue
        folders={p.split('/')[0] for p in job['files']}
        # Once a reciter has an unfinished shard, further receipt reads cannot
        # change its eligibility. This saves thousands of remote volume lookups.
        if folders<=pending:continue
        try:complete=json.loads((staging/job['job_id']/'receipt.json').read_text()).get('status')=='complete'
        except (OSError,ValueError):complete=False
        if not complete:pending.update(folders)
    allowed_reciters={r for r in pending if not policy.reject(source,{'reciter':r,'folder':r})}
    groups={}
    for path in sorted(set(plan['files'])):
        if not re.fullmatch(r'[^/]+/Verses/\d{3}/\d{6}\.opus',path):continue
        reciter=path.split('/')[0]
        if reciter in ('.','..') or reciter not in allowed_reciters:continue
        groups.setdefault(reciter,[]).append(path)
    return groups


# /private supplies the frozen split policy; prefetch writes exclusively to /cache.
@app.function(image=prefetch_image, volumes={'/data':data,'/cache':cache,'/private':private},
              cpu=8, memory=16384, timeout=43200, max_containers=4,
              secrets=[modal.Secret.from_name('huggingface-v2-bulk')])
def prefetch_zaibihassan(run_id: str='affcf1ab3c9c-limit0', limit_reciters: int=0,
                         worker_index: int=0, num_workers: int=1):
    """CPU bulk cache. Never changes staging, run fingerprints or deployed workers."""
    import json,os,re,sys,time
    sys.path.insert(0,'/repo/tools')
    from bench_v2_blocklist import load_blocklist
    from v2_corpus_manifest import ExclusionPolicy,configure_reciters,license_decision
    if limit_reciters<0:raise ValueError('limit_reciters must be nonnegative')
    if num_workers<1 or not 0<=worker_index<num_workers:raise ValueError('invalid worker slice')
    started=time.monotonic();source='zaibihassan/Quranic-Recitation-Data'
    run_root=Path('/data/runs')/run_id
    print(json.dumps({'stage':'prefetch-plan','run_id':run_id,'worker':f'{worker_index}/{num_workers}'}),flush=True)
    plan=next(p for p in json.loads((run_root/'source-plan.json').read_text()) if p['source']==source)
    revision=plan['revision']
    if not re.fullmatch('[0-9a-f]{40}',revision):raise ValueError('prefetch requires an immutable Git SHA')
    blocklist=load_blocklist(Path('/repo/tools/bench_v2_blocklist.json'))
    if plan['status']!='eligible' or license_decision(source,plan,blocklist):raise ValueError('ineligible source')
    split=json.loads(Path('/private/splits/help-v2-split.json').read_text())
    configure_reciters({p.split('/')[0] for p in plan['files']})
    groups=zaibihassan_prefetch_groups(plan,json.loads((run_root/'run.json').read_text()),
                                      Path('/data/staging'),ExclusionPolicy(blocklist,split))
    root=Path('/cache')/f'zaibihassan-{revision[:8]}'
    root.mkdir(parents=True,exist_ok=True)
    marker=root/'.revision'
    if marker.exists():
        if marker.read_text()!=revision:raise ValueError('prefetch cache revision mismatch')
    elif worker_index==0:
        marker.write_text(revision)
    all_pending=[r for r in groups if not (root/r).is_dir() and not ((root/f'{r}.tar').is_file() and (root/f'{r}.idx.json').is_file())]
    selected=[r for i,r in enumerate(all_pending) if i%num_workers==worker_index][:limit_reciters or None]
    print(json.dumps({'stage':'prefetch','revision':revision,'worker':f'{worker_index}/{num_workers}',
                      'pending_reciters':len(all_pending),'selected_reciters':len(selected)}),flush=True)
    import hashlib,io,shutil,tarfile,threading
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import quote,urlparse
    import requests
    token=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    auth={'Authorization':'Bearer '+token} if token else {}
    local=threading.local();lock=threading.Lock();counts={'http_429':0,'requests':0,'lfs_batches':0}
    def request(method,url,**kwargs):
        if not hasattr(local,'session'):local.session=requests.Session()
        for attempt in range(6):
            with lock:counts['requests']+=1
            try:response=local.session.request(method,url,timeout=(30,180),**kwargs)
            except requests.RequestException as error:
                if attempt<5:time.sleep(min(60,2**attempt));continue
                raise RuntimeError(f'prefetch {type(error).__name__} from {urlparse(url).netloc}') from None
            if response.status_code==429:
                with lock:counts['http_429']+=1
            if response.status_code in (429,500,502,503,504) and attempt<5:
                wait=response.headers.get('Retry-After','')
                response.close();time.sleep(float(wait) if wait.isdigit() else min(60,2**attempt));continue
            if not response.ok:
                status=response.status_code;response.close()
                # Signed CDN URLs and authorization headers never enter logs.
                raise RuntimeError(f'prefetch HTTP {status} from {urlparse(url).netloc}')
            return response
    def digest(entry):
        lfs=entry.get('lfs')
        return ('sha256',lfs['oid']) if lfs else ('sha1',entry['oid'])
    def hasher(entry):
        kind,_=digest(entry);h=hashlib.new(kind)
        if kind=='sha1':h.update(f'blob {entry["size"]}\0'.encode())
        return h
    def valid(target,entry):
        if not target.is_file() or target.stat().st_size!=entry['size']:return False
        h=hasher(entry)
        with target.open('rb') as stream:
            head=stream.read(64)
            if not head.startswith(b'OggS') or b'OpusHead' not in head:return False
            h.update(head)
            while chunk:=stream.read(1024*1024):h.update(chunk)
        return h.hexdigest()==digest(entry)[1]
    total_files=total_bytes=0;reports=[]
    tmp_base=Path(f'/tmp/zaibi-prefetch-{worker_index}')
    for index,reciter in enumerate(selected):
        begin=time.monotonic();allowed=set(groups[reciter]);entries=[]
        # This API supplies the pinned tree plus LFS OIDs/sizes in pages of 1000.
        # It also exposes the ordinary Git blobs among this repo's mixed storage.
        url=f'https://huggingface.co/api/datasets/{source}/tree/{revision}/'+quote(reciter+'/Verses',safe='/')
        params={'recursive':'true','limit':1000}
        while url:
            with request('GET',url,headers=auth,params=params) as response:
                entries.extend(e for e in response.json() if e['type']=='file' and e['path'] in allowed)
                url=response.links.get('next',{}).get('url');params=None
        # Stage loose files on local container /tmp (0 Volume inodes), then pack 1 .tar + .idx.json per reciter.
        dest=tmp_base/reciter
        if dest.exists():shutil.rmtree(dest)
        dest.mkdir(parents=True,exist_ok=True)
        def target_for(entry):return dest/Path(entry['path']).relative_to(reciter)
        skipped_non_opus=set()
        def download(item):
            entry,action=item;target=target_for(entry);target.parent.mkdir(parents=True,exist_ok=True)
            part=target.with_suffix('.tmp')
            for attempt in range(4):
                h=hasher(entry);size=0;head=b''
                try:
                    with request('GET',action['href'],headers=action.get('header',{}),stream=True) as response, part.open('wb') as out:
                        for chunk in response.iter_content(1024*1024):
                            if not chunk:continue
                            head=(head+chunk)[:64] if len(head)<64 else head
                            size+=len(chunk);h.update(chunk);out.write(chunk)
                except requests.RequestException:
                    part.unlink(missing_ok=True)
                    if attempt<3:time.sleep(min(15,2**attempt));continue
                    raise
                if size!=entry['size'] or h.hexdigest()!=digest(entry)[1]:
                    part.unlink(missing_ok=True)
                    if attempt<3:time.sleep(min(15,2**attempt));continue
                    raise RuntimeError('prefetch audio size/hash verification failed')
                if not head.startswith(b'OggS') or b'OpusHead' not in head:
                    # Exact upstream hash matched, so the pinned upstream file itself is non-Opus; skip only this verse.
                    part.unlink(missing_ok=True)
                    with lock:skipped_non_opus.add(entry['path'])
                    return
                part.replace(target)
                return
        pending=[e for e in entries if not valid(target_for(e),e)]
        with ThreadPoolExecutor(max_workers=16) as pool:
            for offset in range(0,len(pending),500):
                batch=pending[offset:offset+500];lfs=[e for e in batch if e.get('lfs')];actions={}
                if lfs:
                    objects={e['lfs']['oid']:{'oid':e['lfs']['oid'],'size':e['size']} for e in lfs}
                    with request('POST',f'https://huggingface.co/datasets/{source}.git/info/lfs/objects/batch',
                                 headers={**auth,'Accept':'application/vnd.git-lfs+json'},
                                 json={'operation':'download','transfers':['basic'],'ref':{'name':revision},
                                       'objects':list(objects.values())}) as response:
                        resolved=response.json()['objects'];counts['lfs_batches']+=1
                    for obj in resolved:
                        if obj.get('error') or not obj.get('actions',{}).get('download'):
                            raise RuntimeError('prefetch LFS batch object unavailable')
                        actions[obj['oid']]=obj['actions']['download']
                work=[]
                for entry in batch:
                    action=(actions[entry['lfs']['oid']] if entry.get('lfs') else
                            {'href':f'https://huggingface.co/datasets/{source}/raw/{revision}/'+quote(entry['path'],safe='/'),
                             'header':auth})
                    work.append((entry,action))
                list(pool.map(download,work))
        valid_entries=[e for e in entries if e['path'] not in skipped_non_opus]
        byte_count=sum(e['size'] for e in valid_entries)
        summary={'revision':revision,'files':len(valid_entries),'bytes':byte_count,
                 'lfs_files':sum(bool(e.get('lfs')) for e in valid_entries),
                 'missing_verses':len(allowed)-len(valid_entries),'skipped_non_opus':len(skipped_non_opus)}
        tar_tmp=root/f'.{reciter}.tar.tmp';tar_final=root/f'{reciter}.tar'
        idx_tmp=root/f'.{reciter}.idx.json.tmp';idx_final=root/f'{reciter}.idx.json'
        idx_map={}
        with tarfile.open(tar_tmp,'w') as archive:
            for entry in sorted(valid_entries,key=lambda e:e['path']):
                rel=str(Path(entry['path']).relative_to(reciter))
                fpath=target_for(entry);data_bytes=fpath.read_bytes()
                info=tarfile.TarInfo(rel);info.size=len(data_bytes);info.mtime=0
                archive.addfile(info,io.BytesIO(data_bytes))
                offset=archive.offset - -(-len(data_bytes)//512)*512
                idx_map[rel]=[offset,len(data_bytes)]
        idx_tmp.write_text(json.dumps({'summary':summary,'files':idx_map}))
        # Publish tar first, then index atomically (2 inodes per reciter total).
        tar_tmp.replace(tar_final);idx_tmp.replace(idx_final)
        shutil.rmtree(dest,ignore_errors=True)
        elapsed=time.monotonic()-begin;total_files+=len(entries);total_bytes+=byte_count
        report={**summary,'reciter':reciter,'worker':worker_index,'elapsed_s':round(elapsed,1),'MB_s':round(byte_count/1e6/max(elapsed,.001),2)}
        reports.append(report);print(json.dumps(report),flush=True)
        if (index+1)%3==0:cache.commit()
    cache.commit()
    elapsed=time.monotonic()-started
    result={'revision':revision,'worker':worker_index,'elapsed_s':elapsed,'files':total_files,'bytes':total_bytes,
            'MB_s':total_bytes/1e6/max(elapsed,.001),**counts,'reciters_done':len(reports),
            'remaining_reciters':len([r for r in groups if not (root/r).is_dir() and not ((root/f'{r}.tar').is_file() and (root/f'{r}.idx.json').is_file())])}
    print(json.dumps(result),flush=True);return result


# CPU orchestration is deliberately separate from bounded GPU alignment workers.
@app.function(image=image, volumes=volumes, timeout=3600, cpu=2, memory=8192,
              secrets=[modal.Secret.from_name('huggingface')])
def discover():
    import json, sys, hashlib,re
    from huggingface_hub import HfApi,hf_hub_download
    sys.path.insert(0, '/repo/tools')
    from v2_corpus_manifest import SOURCES, license_decision, source_slug
    from bench_v2_blocklist import load_blocklist
    api = HfApi(); blocklist = load_blocklist(Path('/repo/tools/bench_v2_blocklist.json'))
    result=[]
    for source,bucket in SOURCES.items():
        item={'source':source,'bucket':bucket,'files':[],'status':'eligible'}
        if source in ('help/v1','field-dev-v2'):
            item.update(license='consented', revision='private-frozen-split', gated=False)
            if source=='field-dev-v2':
                split=json.load(open('/private/splits/help-v2-split.json'))
                manifest=json.load(open('/private/help-v2/manifest.json'))
                if not split.get('frozen') or split['sourceFingerprint'] != manifest['sourceFingerprint']:
                    raise ValueError('private split/manifest fingerprint mismatch')
                eligible=set(split['trainingEligibleSessionIds'])
                if len(eligible)!=76:raise ValueError('expected 76 explicit training eligible reports')
                item['training_eligible_sessions']=len(eligible)
            item['files']=['private']
            result.append(item);continue
        try:
            info=api.dataset_info(source, files_metadata=False)
            card=info.card_data.to_dict() if info.card_data else {}
            item.update(revision=info.sha,license=card.get('license'),gated=info.gated,
                        metadata_url=f'https://huggingface.co/api/datasets/{source}',
                        license_url=f'https://huggingface.co/datasets/{source}/blob/{info.sha}/README.md')
            if (source=='MohamedRashad/common-voice-18-arabic' and
                info.sha=='1a52eefd8259398b1ddda495876f71c202943df2' and card.get('license')=='cc'):
                readme=Path(hf_hub_download(source,'README.md',repo_type='dataset',revision=info.sha)).read_bytes()
                text=readme.decode()
                if ('**License:** CC-0 (Public Domain)' in text and
                    'No additional annotation or modification of audio or text was performed.' in text and
                    'Creative Commons Zero (CC-0)' in text):
                    item.update(metadata_license='cc',license='cc0-1.0',
                        readme_sha256=hashlib.sha256(readme).hexdigest(),
                        license_basis='Pinned README explicitly says verbatim Mozilla Common Voice18 Arabic, Creative Commons Zero')
            if (source=='tarteel-ai/tlog' and info.sha=='9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51' and
                info.gated=='auto' and card.get('license')=='cc-by-4.0'):
                api.auth_check(source,repo_type='dataset')
                item.update(gate_access_verified=True,gate_authorization='explicit owner instruction: accepted CC-BY-4.0 click-through; cached 743 shards')
            if why:=license_decision(source,item,blocklist):
                item.update(status='skipped',reason=why)
            else:
                readme=Path(hf_hub_download(source,'README.md',repo_type='dataset',revision=info.sha)).read_bytes()
                item['readme_sha256']=hashlib.sha256(readme).hexdigest()
                # Recursive HF listing avoids dataset_info's 100,000-entry cap.
                if source=='zaibihassan/Quranic-Recitation-Data':
                    folders=[p.path for p in api.list_repo_tree(source,revision=info.sha,repo_type='dataset') if type(p).__name__=='RepoFolder']
                    ref=json.load(open('/repo/ref-v3.json'))
                    item['files']=[f'{folder}/Verses/{a["s"]:03d}/{a["s"]:03d}{a["a"]:03d}.opus' for folder in folders for a in ref['ayahs']]
                    item['inventory_method']='top-level HF folders x frozen 6236 ayahs; missing individual files excluded explicitly'
                else:
                    paths=api.list_repo_files(source,revision=info.sha,repo_type='dataset')
                if source=='zaibihassan/Quranic-Recitation-Data':
                    pass
                elif source in ('sobolev210/quran-recitation-errors','azizbekphd/ikhlas_recitations'):
                    item['files']=['metadata.jsonl' if source.startswith('sobolev') else 'data/ikhlas_recitations.zip']
                elif source=='google/fleurs':
                    item['files']=['data/ar_eg/audio/train.tar.gz']
                elif source=='tarteel-ai/tlog':
                    item['files']=[p for p in paths if p.startswith('data/') and p.endswith('.parquet')]
                    if len(item['files'])!=743:raise ValueError('expected exactly743 pinned TLOG audio shards')
                else:
                    item['files']=[p for p in paths if p.endswith('.parquet') and
                                  (bucket=='clean_mushaf' or '/train-' in p or '/train_' in p) and
                                  (source!='MBZUAI/ArVoice' or p.startswith('data/')) and
                                  (source!='obadx/muaalem-annotated-v3' or re.match(r'moshaf_\d+\.\d+/',p))]
                if not item['files'] and item['status']=='eligible':
                    item.update(status='skipped',reason='no supported train audio files in immutable source inventory')
        except Exception as e:
            item.update(status='skipped',reason=f'license/availability check failed: {type(e).__name__}: {str(e)[:180]}')
        print(json.dumps({k:v for k,v in item.items() if k!='files'}),flush=True)
        result.append(item)
    out=Path('/data/manifests/source-plan.json');out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2));data.commit()
    return [{**{k:v for k,v in r.items() if k!='files'},'file_count':len(r['files'])} for r in result]


@app.function(image=image, volumes=volumes, timeout=3600, cpu=2, memory=8192,
              secrets=[modal.Secret.from_name('huggingface')])
def inspect_sources():
    import json, sys
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    out={}
    plan=json.load(open('/data/manifests/source-plan.json'))
    for r in plan:
        if r['status']!='eligible' or not r['files'][0].endswith('.parquet'):continue
        p=hf_hub_download(r['source'],r['files'][0],repo_type='dataset',revision=r['revision'])
        pf=pq.ParquetFile(p)
        cols=[c for c in pf.schema_arrow.names if c not in ('audio','original_wav','normalized_wav')]
        row=next(pf.iter_batches(batch_size=1,columns=cols)).to_pylist()[0]
        out[r['source']]={'columns':pf.schema_arrow.names,'row':{k:v for k,v in row.items() if k not in ('phonemes','sifat')}}
        if r['source'] in ('Salama1429/tarteel-ai-everyayah-Quran','rabah2026/Quran-Ayah-Corpus'):
            out[r['source']]['text_examples']=next(pf.iter_batches(batch_size=12,columns=['text','duration'])).to_pylist()
    split=json.load(open('/private/splits/help-v2-split.json'))
    out['field_split_shape']={k:(list(v) if isinstance(v,dict) else (type(v[0]).__name__ if isinstance(v,list) and v else type(v).__name__)) for k,v in split.items()}
    cache.commit()
    print(json.dumps(out,ensure_ascii=False,default=str))
    return out

gpu_image = (modal.Image.debian_slim(python_version='3.12').apt_install('ffmpeg', 'libsndfile1')
    .pip_install('quran-muaalem==0.2.2', 'quran-transcript==0.6.4',
                 'transformers==4.55.2', 'torch==2.8.0', 'huggingface_hub==0.34.4',
                 'pyarrow==21.0.0', 'soundfile==0.13.1', 'soxr==0.5.0.post1',
                 'numpy==2.2.6', 'rapidfuzz==3.14.1')
    .env({'HF_HOME':'/cache/hf','HF_XET_HIGH_PERFORMANCE':'1','OMP_NUM_THREADS':'2'})
    .add_local_dir(ROOT/'tools','/repo/tools',ignore=['__pycache__','*.pyc'])
    .add_local_file(ROOT/'modal/v2_corpus_ingest.py','/repo/ingest.py')
    .add_local_file(ROOT/'packages/core/assets/ref-v2.json','/repo/ref-v2.json')
    .add_local_file(ROOT/'packages/core/assets/ref-v3.json','/repo/ref-v3.json'))
MODEL='obadx/muaalem-model-v3_2'
MODEL_REVISION='01a1ef9fbe40d144ef845101e89ff924aed3fef5'

@app.cls(image=gpu_image, volumes=volumes, secrets=[modal.Secret.from_name('huggingface')],
         gpu=['L4','A10G','A100-40GB'], cpu=4, memory=16384, timeout=7200, max_containers=32,
         scaledown_window=60)
class Aligner:
    @modal.enter()
    def load(self):
        import sys, json, torch
        from huggingface_hub import HfApi, snapshot_download
        from quran_muaalem import Muaalem
        sys.path.insert(0,'/repo/tools')
        from v2_corpus_manifest import Reference, ExclusionPolicy, license_decision
        from bench_v2_blocklist import load_blocklist
        self.blocklist=load_blocklist(Path('/repo/tools/bench_v2_blocklist.json'))
        info=HfApi().model_info(MODEL,revision=MODEL_REVISION)
        card=info.card_data.to_dict() if info.card_data else {}
        if info.gated or card.get('license')!='mit':raise ValueError('MIT alignment model license verification failed')
        path=snapshot_download(MODEL,revision=MODEL_REVISION)
        torch.set_num_threads(2)
        self.torch=torch
        model=Muaalem(path,device='cuda',dtype=torch.bfloat16)
        self.model=model.model.eval();self.processor=model.processor
        self.vocab=model.multi_level_tokenizer.id_to_vocab['phonemes']
        self.ref=Reference(json.load(open('/repo/ref-v3.json')))
        from v2_corpus_manifest import LegacyReferenceSpans,load_tlog_clean
        self.tlog_clean=load_tlog_clean(Path('/student/manifest-s1.jsonl'))
        self.tlog_spans=LegacyReferenceSpans(json.load(open('/repo/ref-v2.json')),self.ref)
        from quran_transcript import Aya
        from v2_corpus_manifest import normalize_arabic
        for entry in self.ref.by_ayah.values():
            text=Aya(entry['s'],entry['a']).get().imlaey
            key=normalize_arabic(text)
            if entry not in self.ref.by_text[key]:self.ref.by_text[key].append(entry)
        self.split=json.load(open('/private/splits/help-v2-split.json'))
        field_manifest=json.load(open('/private/help-v2/manifest.json'))
        if (not self.split.get('frozen') or len(self.split.get('trainingEligibleSessionIds',[]))!=76 or
            self.split['sourceFingerprint']!=field_manifest['sourceFingerprint']):
            raise ValueError('private split is stale or unfrozen')
        self.policy=ExclusionPolicy(self.blocklist,self.split)
        from v2_corpus_manifest import normalized_qdat_valid,sha256
        normalized=json.load(open('/data/manifests/holdout-normalized-hashes.json'))
        if not normalized_qdat_valid(normalized,self.blocklist,sha256(Path('/repo/tools/bench_v2_blocklist.json').read_bytes())):
            raise ValueError('normalized holdout hash index is stale')
        self.normalized_hashes=normalized['pcm_sha256']
        self.policy.blocked_hashes.update(self.normalized_hashes)
        self.plan={}  # Loaded once from the run's immutable plan before reading audio.
        self.loaded_run_id=None
        # Only metadata and this exact MIT model are reused from the shared cache.
        cache.commit()

    def infer(self, waves):
        torch=self.torch
        feats=self.processor(waves,sampling_rate=16000,return_tensors='pt',padding=True)
        valid=feats['attention_mask'].sum(dim=1).tolist();total=feats['attention_mask'].shape[1]
        feats={k:v.to('cuda',dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) for k,v in feats.items()}
        with torch.inference_mode():lg=self.model(**feats,return_dict=False)[0]['phonemes']
        lp=torch.log_softmax(lg.float(),-1).cpu().numpy()
        return [lp[i,:max(1,round(n*lp.shape[1]/total))] for i,n in enumerate(valid)]

    def wave(self, audio, rate=None):
        import io, subprocess
        import numpy as np, soundfile as sf, soxr
        if isinstance(audio,list):
            x=np.asarray(audio,dtype=np.float32);sr=int(rate)
        else:
            value=audio['bytes'] if isinstance(audio,dict) and audio.get('bytes') is not None else None
            path=audio.get('path') if isinstance(audio,dict) else audio
            try:x,sr=sf.read(io.BytesIO(value) if value else path,dtype='float32')
            except Exception:
                # Opus/mp3 decoding stays on the worker, never on the laptop.
                cmd=['ffmpeg','-v','error','-i','pipe:0' if value else str(path),'-f','f32le','-ac','1','-ar','16000','pipe:1']
                r=subprocess.run(cmd,input=value,capture_output=True,check=True)
                return np.frombuffer(r.stdout,dtype='<f4').copy()
        if x.ndim>1:x=x.mean(axis=1)
        if sr!=16000:x=soxr.resample(x,sr,16000)
        if not np.isfinite(x).all():raise ValueError('nonfinite audio')
        return np.ascontiguousarray(x,dtype=np.float32)

    def canonical_entry(self,row):
        """Use only the frozen clean-room reference, never supplied phonemes."""
        from v2_corpus_manifest import normalize_arabic
        entry=self.ref.resolve(row)
        if entry:return entry
        # Muaalem segmented text may be a strict subspan or cross-ayah span.
        # Confirm its words verbatim against Tanzil before generating labels.
        start=row.get('start_span') or {};end=row.get('end_span') or {}
        s=start.get('sura_idx');a=start.get('aya_idx');ae=end.get('aya_idx')
        if not s or not a or end.get('sura_idx')!=s or not ae or ae<a:return None
        entries=[self.ref.by_ayah.get((s,i)) for i in range(a,ae+1)]
        if not all(entries):return None
        words=[w for e in entries for w in e['w']]
        wanted=(row.get('uthmani') or '').split()
        wanted_n=[normalize_arabic(w) for w in wanted if normalize_arabic(w)]
        all_n=[normalize_arabic(w) for w in words]
        starts=[i for i in range(len(words)-len(wanted_n)+1) if all_n[i:i+len(wanted_n)]==wanted_n]
        if not wanted_n or len(starts)!=1:return None
        selected=words[starts[0]:starts[0]+len(wanted_n)]
        from build_ref_v3 import build_ayah_entry,PROFILE
        from quran_transcript import MoshafAttributes
        try:entry=build_ayah_entry(s,a,' '.join(selected),selected,MoshafAttributes(**PROFILE))
        except ValueError:return None
        keys=[(e['s'],e['a'],wi) for e in entries for wi in range(len(e['w']))]
        entry['_word_keys']=keys[starts[0]:starts[0]+len(wanted_n)]
        entry['ayah_end']=ae;entry['partial']=len(selected)!=len(words)
        return entry

    def tlog_entry(self,label,row):
        from build_ref_v3 import build_ayah_entry,PROFILE
        from quran_transcript import MoshafAttributes
        def build(s,a,words):
            try:return build_ayah_entry(s,a,' '.join(words),words,MoshafAttributes(**PROFILE))
            except ValueError:return None
        entry=self.tlog_spans.resolve(label['ref'],build) if label else None
        if entry:return entry,'manifest_ref'
        return self.canonical_entry(row),'filename'

    def process(self,source,row,wave,identity,diagnostics=None):
        import io
        import numpy as np,soundfile as sf
        from rapidfuzz.distance import Levenshtein
        from v2_corpus_manifest import (SR,AUX,SOURCES,LEGACY_MAP,LEGACY_DROP,
             atomic_hypothesis,ctc_align,pause_segments,pcm_sha256,pcm16,sha256,
             canonical_reciter,validate_record,greedy_ctc,tlog_rejection)
        bucket=SOURCES[source]
        if len(wave)<SR*.25: return [],'too_short'
        if len(wave)>SR*1800:return [],'over_30min_safety_limit'
        original_hash=pcm_sha256(wave)
        if why:=self.policy.reject(source,{**row,'audio_sha256':original_hash}):return [],why
        is_tlog=source=='tarteel-ai/tlog'
        clean_label=self.tlog_clean.get((row.get('shard'),row.get('row'))) if is_tlog else None
        if is_tlog:
            if not clean_label and len(wave)<=60*SR:return [],'tlog_not_clean_match'
            entry,resolved_by=self.tlog_entry(clean_label,row)
            if diagnostics is not None:diagnostics['resolved_by']=resolved_by if entry else 'unresolved'
            if not entry:return [],'tlog_clean_unresolved' if clean_label else 'tlog_long_unclean'
        else:entry=self.canonical_entry(row) if bucket=='clean_mushaf' else None
        if bucket=='clean_mushaf' and not entry:return [],'unresolved_canonical_reference'
        if entry and any(row.get(k) for k in ('has_istiaatha','has_bismillah','has_sadaka')):
            # A first-ayah basmala can be resolved by exact text; other lead-ins
            # must not acquire Quran-only targets.
            if row.get('has_istiaatha') or row.get('has_sadaka'):return [],'non_quran_leadin'
        parts=pause_segments(wave)
        # Keep long audio end-to-end: infer every pause segment, then align the
        # entire canonical text, or preserve local acoustic labels for learners.
        lps=[]
        for start in range(0,len(parts),2):
            group=parts[start:start+2]
            lps.extend(self.infer([wave[a:b] for a,b in group]))
        def acoustic_records():
            if is_tlog:raise AssertionError('tlog must never use acoustic pseudo labels')
            records=[]
            for i,((a,b),lp) in enumerate(zip(parts,lps)):
                raw='';prev=-1
                for token in lp.argmax(-1):
                    if token and token!=prev:raw+=self.vocab[int(token)]
                    prev=token
                ids=atomic_hypothesis(raw,self.ref.char_ids)
                if not ids:continue
                x=wave[a:b];h=pcm_sha256(x)
                if h in self.policy.blocked_hashes:continue
                uid=sha256(f'{source}:{identity}:{a}:{b}'.encode())
                aux={k:[None]*len(ids) for k in AUX}
                r=dict(uid=uid,bucket=bucket,source=source,license=(self.plan[source]['license'][0] if isinstance(self.plan[source]['license'],list) else self.plan[source]['license']),
                    reciter_id=canonical_reciter(str(row.get('reciter') or row.get('reciter_english_name') or '')) or None,
                    speaker_id=sha256(f'{source}:{row.get("speaker_id") or row.get("speaker") or row.get("original_id", "").split("_")[0] or identity}'.encode()),
                    surah=None,ayah=None,ayah_end=None,duration_s=len(x)/SR,audio_sha256=h,
                    ref_v3_ids=ids,aux=aux,waqf_final=False,word_cuts_ms=[],per_est=None,len_ratio=None,
                    is_resegmented=len(parts)>1,target_kind='acoustic_pseudo_label',
                    aligner=dict(model=MODEL,revision=MODEL_REVISION),original_audio_sha256=original_hash)
                validate_record(r);buf=io.BytesIO();sf.write(buf,pcm16(x),SR,format='FLAC',subtype='PCM_16')
                records.append((r,buf.getvalue()))
            return records,None if records else 'empty_acoustic_labels'
        if not entry:return acoustic_records()
        ids,aux=self.ref.targets(entry)
        target=[i for i in ids if i!=1]
        if not target:return [],'empty_reference'
        lp=np.concatenate(lps)
        raw,mean_conf=greedy_ctc(lp,self.vocab)
        predicted=atomic_hypothesis(raw,self.ref.char_ids)
        per=Levenshtein.distance(target,predicted)/len(target);ratio=len(predicted)/len(target)
        if diagnostics is not None:diagnostics.update(per=per,len_ratio=ratio,mean_conf=mean_conf)
        if is_tlog:
            if why:=tlog_rejection(per,ratio,mean_conf,bool(clean_label)):return [],why
        else:
            if per>.05:return [],'studio_per_above_5pct'
            if not .90<=ratio<=1.10:return [],'studio_length_ratio'
        # Sum legacy phones with the same atomic identity. Boundaries have no
        # legacy acoustic output, so they are recovered between aligned words.
        prob=np.zeros((len(lp),38),dtype=np.float32)
        for k in range(lp.shape[1]):
            c=self.vocab[k] if k else ''
            c=LEGACY_MAP.get(c,c)
            dst=0 if k==0 or c in LEGACY_DROP else self.ref.char_ids.get(c,0)
            prob[:,dst]+=np.exp(lp[:,k])
        spans=ctc_align(np.log(np.maximum(prob,1e-10)),target)
        if spans is None:return [],('tlog_ctc_alignment_failed' if clean_label else 'tlog_long_unclean') if is_tlog else 'ctc_alignment_failed'
        # Each chunk may have a slightly different frame period. Recover sample
        # clocks piecewise rather than assuming the concatenated frame rate.
        clocks=[]
        for (a,b),e in zip(parts,lps):clocks.extend(np.linspace(a,b,len(e)+1)[:-1])
        clocks=np.r_[clocks,len(wave)]
        token_word=[];wi=0
        for token in ids:
            if token==1:wi+=1
            else:token_word.append(wi)
        words=[]
        for w in range(wi+1):
            inds=[k for k,owner in enumerate(token_word) if owner==w]
            if not inds:return [],'empty_reference_word'
            a=round(clocks[spans[inds[0]][0]]);b=round(clocks[spans[inds[-1]][1]])
            words.append((w,a,b))
        # Pack at complete word boundaries; silence-only margins never become
        # labels. Up to 200ms real context is retained at utterance edges.
        groups=[];start=0
        while start<len(words):
            last=start
            while last+1<len(words) and words[last+1][2]-words[start][1] <= int(29.5*SR):last+=1
            if words[last][2]-words[start][1]>int(29.5*SR):return [],'word_over_30s'
            groups.append((start,last));start=last+1
        records=[]
        for i,(first,last) in enumerate(groups):
            a=max(0,words[first][1]-3200);b=min(len(wave),words[last][2]+3200)
            if first>0:a=max(a,(words[first-1][2]+words[first][1])//2)
            if last+1<len(words):b=min(b,(words[last][2]+words[last+1][1])//2)
            x=wave[a:b]
            begin=entry['o'][first];finish=entry['o'][last+1]-1 if last+1<len(entry['o']) else len(ids)
            subids=ids[begin:finish];subaux={k:v[begin:finish] for k,v in aux.items()}
            # A split within continuous speech remains wasl. Legal stopping
            # variants are attached for downstream pause-aware supervision.
            waqf=last==len(words)-1
            cuts=[[w-first,(s-a)*1000/SR,(e-a)*1000/SR] for w,s,e in words[first:last+1]]
            uid=sha256(f'{source}:{identity}:{a}:{b}'.encode())
            r=dict(uid=uid,bucket=bucket,source=source,license=(self.plan[source]['license'][0] if isinstance(self.plan[source]['license'],list) else self.plan[source]['license']),
                reciter_id=canonical_reciter(str(row.get('reciter') or row.get('reciter_english_name') or row.get('reciter_arabic_name') or '')),
                speaker_id=canonical_reciter(str(row.get('reciter') or row.get('reciter_english_name') or row.get('reciter_arabic_name') or '')),
                surah=entry['s'],ayah=entry['a'],ayah_end=entry.get('ayah_end',entry['a']),
                duration_s=len(x)/SR,audio_sha256=pcm_sha256(x),ref_v3_ids=subids,aux=subaux,
                waqf_final=waqf,word_cuts_ms=cuts,per_est=per,len_ratio=ratio,
                phone_cuts_ms=[[max(0,(clocks[s]-a)*1000/SR),min(len(x)*1000/SR,(clocks[e]-a)*1000/SR)]
                               for (s,e),w in zip(spans,token_word) if first<=w<=last],
                is_resegmented=len(groups)>1 or len(parts)>1,
                complete_ayah=not entry.get('partial',False) and len(groups)==1,
                target_kind='cleanroom_canonical' if bucket=='clean_mushaf' else 'aligned_clean_tlog',legal_waqf=entry['waqf'][last],
                canonical_words=(entry.get('_word_keys') or [(entry['s'],entry['a'],wi) for wi in range(len(entry['w']))])[first:last+1],
                aligner=dict(model=MODEL,revision=MODEL_REVISION),original_audio_sha256=original_hash)
            if bucket=='phone_crowd':r['speaker_id']=sha256(f'{source}:{row.get("speaker_id") or identity}'.encode())
            if is_tlog:
                if r['audio_sha256'] in self.policy.blocked_hashes:return [],'qdat_eval_hash'
                r.update(mean_conf=mean_conf,tlog_filter='clean-match' if clean_label else 'long-unseen')
            validate_record(r);buf=io.BytesIO();sf.write(buf,pcm16(x),SR,format='FLAC',subtype='PCM_16')
            records.append((r,buf.getvalue()))
        return records,None

    def iter_rows(self, source, files, revision):
        """Yield source-native identity and decoded input without executing HF code."""
        import json,re,io,zipfile,glob,tarfile
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        def fetch(name):
            try:return hf_hub_download(source,name,revision=revision,repo_type='dataset',local_files_only=True)
            except Exception:return hf_hub_download(source,name,revision=revision,repo_type='dataset')
        def fetch_optional(name):
            """None only for a file absent at the pinned revision. Rate limits and
            outages retry, then fail the job so resume re-admits it."""
            import time
            from huggingface_hub.errors import EntryNotFoundError
            for attempt in range(6):
                try:return fetch(name)
                except EntryNotFoundError:return None
                except Exception:
                    if attempt==5:raise
                    time.sleep(5*2**attempt)
        if source=='help/v1':
            for row in map(json.loads,open('/help/labels.jsonl')):
                row['clip_id']=row['id'];row['speaker_id']=row['speaker']
                # Evaluate exclusions before locating or opening any private audio.
                if why:=self.policy.reject(source,row):yield row,None,row['id'],why;continue
                name=Path(row['wav']).name
                choices=[Path('/help')/name,Path('/help/wav')/name]
                path=next((p for p in choices if p.is_file()),None)
                if path is None:yield row,None,row['id'],'missing_audio';continue
                yield row,str(path),row['id'],None
        elif source=='field-dev-v2':
            doc=json.load(open('/private/help-v2/manifest.json'))
            for native in doc['sessions']:
                row={'id':native['id'],'session_id':native['id'],'speaker_id':native.get('contributor'),
                     'consent':native['consent'],'field_split':native['split']}
                if why:=self.policy.reject(source,row):yield row,None,native['id'],why;continue
                path=(Path('/private/help-v2')/native['audio']).resolve()
                if not path.is_relative_to(Path('/private/help-v2/reports').resolve()):raise ValueError('private audio escaped reports root')
                if not path.is_file():yield row,None,native['id'],'missing_audio';continue
                from v2_corpus_manifest import sha256
                if sha256(path.read_bytes())!=native['sha256']:raise ValueError('private source audio hash changed')
                yield row,str(path),native['id'],None
        elif source=='google/fleurs':
            import csv
            metadata=fetch('data/ar_eg/train.tsv')
            table={}
            for fields in csv.reader(open(metadata),delimiter='\t'):
                if len(fields)>=5:table[fields[1]]={'id':fields[0],'text':fields[3],'speaker_id':None}
            with tarfile.open(fetch('data/ar_eg/audio/train.tar.gz'),'r:gz') as archive:
                for member in archive:
                    name=Path(member.name).name
                    if not member.isfile() or name not in table:continue
                    yield table[name],{'bytes':archive.extractfile(member).read()},name,None
        elif source.startswith('sobolev210/'):
            path=fetch('metadata.jsonl')
            for i,line in enumerate(open(path)):
                row=json.loads(line);row['speaker_id']=row['recording_id']
                if row.get('riwayah')!='Hafs':yield row,None,str(i),'non_hafs_reference';continue
                if why:=self.policy.reject(source,row):yield row,None,str(i),why;continue
                audio=fetch_optional(row['file_name'])
                if audio is None:yield row,None,str(i),'missing_audio';continue
                yield row,audio,str(i),None
        elif source.startswith('azizbekphd/'):
            # The archive's labels use a different alphabet; ignore them and
            # retain acoustically decoded as-said targets.
            archive=zipfile.ZipFile(fetch('data/ikhlas_recitations.zip'))
            for name in sorted(archive.namelist()):
                if not name.lower().endswith(('.wav','.flac','.mp3')):continue
                if '__MACOSX/' in name or Path(name).name.startswith('._'):
                    yield {},None,name,'archive_resource_fork';continue
                row={'speaker_id':name.split('/')[0]}
                yield row,{'bytes':archive.read(name)},name,None
        elif source=='zaibihassan/Quranic-Recitation-Data':
            from concurrent.futures import ThreadPoolExecutor
            items=[]
            for path in files:
                reciter=path.split('/')[0];m=re.search(r'/Verses/(\d{3})/(\d{3})(\d{3})\.opus$',path)
                if not m:continue
                row={'reciter':reciter,'folder':reciter,'surah':int(m[1]),'ayah':int(m[3])}
                why=self.policy.reject(source,row)
                items.append((row,path,why))
            idx_cache={}
            def download(item):
                row,path,why=item
                if why:return row,None,path,why
                root=Path(f'/cache/zaibihassan-{revision[:8]}')
                reciter=row['reciter']
                tar_path=root/f'{reciter}.tar';idx_path=root/f'{reciter}.idx.json'
                if tar_path.is_file() and idx_path.is_file():
                    if reciter not in idx_cache:
                        idx_cache[reciter]=json.loads(idx_path.read_text())['files']
                    rel=str(Path(path).relative_to(reciter))
                    loc=idx_cache[reciter].get(rel)
                    if loc is None:return row,None,path,'missing_audio'
                    offset,size=int(loc[0]),int(loc[1])
                    with tar_path.open('rb') as stream:
                        stream.seek(offset);payload=stream.read(size)
                    if (len(payload)!=size or size<=0 or not payload[:64].startswith(b'OggS') or b'OpusHead' not in payload[:64]):
                        raise RuntimeError('invalid tar prefetch audio: truncated, pointer, or non-Opus')
                    return row,{'bytes':payload},path,None
                local=root/path
                if local.is_file():
                    with local.open('rb') as stream:head=stream.read(64)
                    if (local.stat().st_size<=0 or not head.startswith(b'OggS') or b'OpusHead' not in head):
                        raise RuntimeError('invalid prefetch audio: pointer, empty or non-Opus file')
                    return row,str(local),path,None
                if (root/reciter).is_dir():return row,None,path,'missing_audio'
                audio=fetch_optional(path)
                return row,audio,path,(None if audio else 'missing_audio')
            with ThreadPoolExecutor(max_workers=2) as pool:
                yield from pool.map(download,items)
        else:
            for path in files:
                parquet=pq.ParquetFile(fetch(path))
                # Avoid loading unneeded audio variants or pre-existing labels.
                skip={'original_wav'} if source=='MBZUAI/ArVoice' else set()
                columns=[c for c in parquet.schema_arrow.names if c not in skip and c not in ('phonemes','sifat')]
                idx=0
                for batch in parquet.iter_batches(batch_size=8,columns=columns):
                    for row in batch.to_pylist():
                        row['shard']=Path(path).stem;row['row']=idx
                        identity=f'{path}:{idx}';idx+=1
                        row['text']=next((v for k in ('text','transcription','sentence','label') if isinstance((v:=row.get(k)),str) and v),'')
                        row['reciter']=row.get('reciter') or row.get('reciter_english_name') or row.get('reciter_arabic_name') or ''
                        if source=='fawazahmed0/quran-audio':row.update(surah=row['chapter'],ayah=row['verse'])
                        if source=='obadx/qdat':row['speaker_id']=row.get('original_id','').split('_')[0]
                        if source.endswith('common-voice-18-arabic'):
                            row['speaker_id']=row.get('client_id')
                            if row.get('down_votes',0)>row.get('up_votes',0):yield row,None,identity,'community_rejected';continue
                        if why:=self.policy.reject(source,row):yield row,None,identity,why;continue
                        audio=row.pop('audio',None) or row.pop('normalized_wav',None)
                        if source=='tarteel-ai/tlog' and isinstance(audio,dict):
                            m=re.search(r'(?:.*/)?(\d+)_(\d+)_([^/.]+)\.\w+$',audio.get('path') or '')
                            if m:row.update(surah=int(m[1]),ayah=int(m[2]),speaker_id=m[3])
                        yield row,audio,identity,None

    @modal.method()
    def smoke_tlog(self, shard: str):
        """Read two real shards through process; never write corpus staging."""
        import json,time
        from collections import Counter
        import pyarrow.parquet as pq
        allowed={'data/clean-00000-of-00411.parquet','data/unclean-00000-of-00332.parquet'}
        if shard not in allowed:raise ValueError('not a smoke shard')
        source='tarteel-ai/tlog';name=Path(shard).stem
        self.plan={r['source']:r for r in json.load(open('/data/manifests/source-plan.json'))}
        from v2_corpus_manifest import license_decision
        if why:=license_decision(source,self.plan[source],self.blocklist):raise ValueError(why)
        pass1=pq.read_table(f'/tlog/pass1/{name}.parquet',columns=['row','status','duration_s']).to_pylist()
        long_rows={r['row'] for r in pass1 if r['status']=='too_long' or (r['duration_s'] or 0)>60}
        counts=Counter();excluded=Counter();resolved=Counter()
        sweeps={f'per<={per},ratio=0.9..1.1':{'rows':0,'records':0,'hours':0.} for per in (.08,.12)}
        v1_pers=[];v2_pers=[];started=time.time()
        for row,audio,identity,why in self.iter_rows(source,[shard],self.plan[source]['revision']):
            counts['total_rows']+=1
            label=self.tlog_clean.get((name,row['row']))
            if label:counts['clean_match_hits']+=1
            if row['row'] in long_rows:counts['over_60s_hits']+=1
            if not label and row['row'] in long_rows:counts['long_unseen_hits']+=1
            if why:excluded[why]+=1;continue
            # pass1 already classified every short non-clean row; avoid even
            # decoding those bytes in this read-only diagnostic.
            if not label and row['row'] not in long_rows:
                excluded['tlog_not_clean_match']+=1;continue
            diagnostics={}
            wave=self.wave(audio)
            records,why=self.process(source,row,wave,identity,diagnostics)
            if label:
                resolved[diagnostics.get('resolved_by','excluded_before_resolution')]+=1
                if 'per' in diagnostics:v1_pers.append(label['per']);v2_pers.append(diagnostics['per'])
            if why:excluded[why]+=1;continue
            counts['accepted_rows']+=1
            for record,_ in records:
                counts[record['target_kind']]+=1;counts['accepted_duration_s']+=record['duration_s']
            if label:
                for per in (.08,.12):
                    if diagnostics['per']<=per:
                        item=sweeps[f'per<={per},ratio=0.9..1.1']
                        item['rows']+=1;item['records']+=len(records)
                        item['hours']+=sum(r['duration_s'] for r,_ in records)/3600
            if counts['total_rows']%100==0:print(json.dumps({'shard':name,**counts}),flush=True)
        if counts['acoustic_pseudo_label']:raise AssertionError('dirty tlog fallback')
        report={'shard':name,**{k:counts[k] for k in ('total_rows','clean_match_hits','over_60s_hits',
                    'long_unseen_hits','accepted_rows','aligned_clean_tlog','acoustic_pseudo_label')},
                'accepted_hours':counts['accepted_duration_s']/3600,'excluded':dict(excluded),
                'clean_match_resolution':dict(resolved),'accepted_clean_match_sweeps':sweeps,
                'paired_per':{'rows':len(v1_pers),'v1_mean':sum(v1_pers)/len(v1_pers) if v1_pers else None,
                              'v2_atomic_mean':sum(v2_pers)/len(v2_pers) if v2_pers else None,
                              'v1_le_008':sum(p<=.08 for p in v1_pers),'v1_le_012':sum(p<=.12 for p in v1_pers),
                              'v2_le_008':sum(p<=.08 for p in v2_pers),'v2_le_012':sum(p<=.12 for p in v2_pers)},
                'elapsed_s':time.time()-started}
        print(json.dumps(report),flush=True)
        return report

    @modal.method()
    def prepare(self, job: dict):
        import json,sys,io,tarfile,time
        from collections import Counter
        from v2_corpus_manifest import license_decision,source_slug,sha256
        source=job['source']
        run_id=job['job_id'].split('/')[0]
        if self.loaded_run_id!=run_id:
            from v2_corpus_manifest import configure_reciters,ExclusionPolicy
            self.plan={r['source']:r for r in json.load(open(f'/data/runs/{run_id}/source-plan.json'))}
            names={p.split('/')[0] for p in self.plan['zaibihassan/Quranic-Recitation-Data']['files']}
            configure_reciters(names)
            self.policy=ExclusionPolicy(self.blocklist,self.split)
            self.policy.blocked_hashes.update(self.normalized_hashes)
            self.loaded_run_id=run_id
        plan=self.plan[source]
        if plan['status']!='eligible':raise ValueError('ineligible source sent to worker')
        if source not in ('help/v1','field-dev-v2'):
            if why:=license_decision(source,plan,self.blocklist):raise ValueError(why)
        job_id=job['job_id'];dest=Path('/data/staging')/job_id
        dest.mkdir(parents=True,exist_ok=True)
        receipt=dest/'receipt.json'
        if receipt.exists():
            try:old=json.load(open(receipt))
            except ValueError:old=None  # torn write from a killed container
            if old and old['fingerprint']!=job['fingerprint']:raise ValueError('stale staged job; use new run fingerprint')
            # Deadline/failed receipts are retried; only complete work is final.
            if old and old['status']=='complete':return {k:v for k,v in old.items() if not k.endswith('_hashes')}
        counts=Counter();seen=Counter();duration=0;accepted=0;resegmented=0
        excluded_reciters=set();excluded_speakers=set()
        part=dest/'records.tar.tmp';output=dest/'records.tar'
        input_duration_s=0;long_duration_s=0;long_rows=0
        started=time.time();deadline=job['deadline']
        status='complete';error=None
        try:
            with tarfile.open(part,'w') as tar:
                for row,audio,identity,why in self.iter_rows(source,job['files'],plan['revision']):
                    if time.time()>deadline:status='budget_deadline';break
                    seen['rows']+=1
                    if why:
                        counts[why]+=1
                        if why=='blocked_reciter':
                            from v2_corpus_manifest import canonical_reciter
                            name=row.get('reciter') or row.get('reciter_english_name') or row.get('reciter_arabic_name') or row.get('folder') or ''
                            excluded_reciters.add(sha256(canonical_reciter(str(name)).encode()))
                        if why in ('help_eval_speaker','qdat_eval_speaker_or_clip'):
                            sid=row.get('speaker_id') or row.get('speaker') or row.get('original_id','').split('_')[0]
                            excluded_speakers.add(sha256(str(sid).encode()))
                        continue
                    try:
                        x=self.wave(audio,row.get('sampling_rate') or row.get('sample_rate'))
                        input_duration_s+=len(x)/16000
                        if len(x)>30*16000:long_rows+=1;long_duration_s+=len(x)/16000
                        records,why=self.process(source,row,x,identity)
                    except Exception as e:
                        # Data-level decode/quality errors are counted, whereas
                        # programming/model/volume failures must fail the job.
                        if isinstance(e,(ValueError,RuntimeError)) and 'out of memory' in str(e).lower():raise
                        if isinstance(e,(ValueError,KeyError,TypeError)):raise
                        counts['audio_decode_failure']+=1;continue
                    if why:counts[why]+=1;continue
                    for record,flac in records:
                        for ext,payload in [('json',json.dumps(record,ensure_ascii=False).encode()),('flac',flac)]:
                            member=tarfile.TarInfo(record['uid']+'.'+ext);member.size=len(payload);member.mtime=0
                            tar.addfile(member,io.BytesIO(payload))
                        duration+=record['duration_s'];accepted+=1;resegmented+=record['is_resegmented']
                    if seen['rows']%250==0:print(json.dumps({'job':job_id,'seen':seen['rows'],'accepted':accepted,'hours':duration/3600}),flush=True)
            part.replace(output)
        except Exception as e:
            # Failed staging is never packed. Return a typed failure so the
            # controller can publish an explicitly incomplete aggregate.
            status='failed';error=(type(e).__name__+' in private adapter' if source in ('help/v1','field-dev-v2') else f'{type(e).__name__}: {str(e)[:250]}')
            if part.exists():part.unlink()
            accepted=0;duration=0
        result={'source':source,'job_id':job_id,'fingerprint':job['fingerprint'],
                'status':status,'rows_seen':seen['rows'],'utterances':accepted,
                'duration_s':duration,'excluded':dict(counts),'resegmented':resegmented,
                'elapsed_s':time.time()-started,'error':error,
                'input_duration_s':input_duration_s,'long_input_duration_s':long_duration_s,'long_input_rows':long_rows,
                'excluded_reciter_hashes':sorted(excluded_reciters),'excluded_speaker_hashes':sorted(excluded_speakers)}
        receipt.with_suffix('.tmp').write_text(json.dumps(result,indent=2));receipt.with_suffix('.tmp').replace(receipt)
        data.commit();cache.commit()
        print(json.dumps({k:v for k,v in result.items() if not k.endswith('_hashes')}),flush=True);return {k:v for k,v in result.items() if not k.endswith('_hashes')}


@app.function(image=image,volumes=volumes,cpu=2,memory=8192,timeout=86400)
def run_ingest(limit: int=1, wall_hours: float=12):
    import json,time,sys,hashlib
    sys.path.insert(0,'/repo/tools')
    from v2_corpus_manifest import source_slug,sha256,ExclusionPolicy
    from bench_v2_blocklist import load_blocklist
    exclusion_hashes.remote()
    data.reload()
    plan_path=Path('/data/manifests/source-plan.json')
    if not plan_path.exists():discover.remote();data.reload()
    plan=json.load(open(plan_path));blocklist=load_blocklist(Path('/repo/tools/bench_v2_blocklist.json'))
    split=json.load(open('/private/splits/help-v2-split.json'));policy=ExclusionPolicy(blocklist,split)
    # The implementation and frozen dependencies are part of every resume key.
    code=Path('/repo/tools/v2_corpus_manifest.py').read_bytes()+Path('/repo/ingest.py').read_bytes()
    fingerprint=sha256(code+json.dumps(plan,sort_keys=True).encode()+json.dumps(split,sort_keys=True).encode()+
                       Path('/repo/tools/bench_v2_blocklist.json').read_bytes()+Path('/repo/ref-v3.json').read_bytes())
    run_id=f'{fingerprint[:12]}-limit{limit}';jobs=[];deadline=time.time()+wall_hours*3600
    for r in plan:
        if r['status']!='eligible':continue
        files=r['files'];groups=[]
        if r['source']=='zaibihassan/Quranic-Recitation-Data':
            # Exclude blocked reciters before a single audio download.
            folders={p.split('/')[0] for p in files}
            rejected={f for f in folders if policy.reject(r['source'],{'reciter':f})}
            r['excluded_reciter_folders']=len(rejected)
            files=[p for p in files if p.split('/')[0] not in rejected]
            groups=[files[i:i+100] for i in range(0,len(files),100)]
        else:groups=[[p] for p in files]
        selected=groups[:limit or None]
        for i,group in enumerate(selected):
            jobs.append({'source':r['source'],'files':group,'job_id':f'{run_id}/{source_slug(r["source"])}/{i:05d}',
                         'fingerprint':fingerprint,'deadline':deadline})
    # First exercise every source, then distribute the remaining shard jobs.
    jobs.sort(key=lambda j:int(j['job_id'].rsplit('/',1)[1]))
    run={'run_id':run_id,'fingerprint':fingerprint,'limit':limit,'jobs':jobs,'started_at':time.time(),
         'deadline':deadline,'max_gpu_containers':32,'wall_hours':wall_hours,
         'cost_bound_note':'32 L4/A10G/A100-40GB workers, 12h admission deadline plus <=2h drain'  }
    path=Path('/data/runs')/run_id;path.mkdir(exist_ok=True,parents=True)
    (path/'source-plan.json').write_text(json.dumps(plan))
    (path/'run.json').write_text(json.dumps(run));data.commit()
    return drain(run_id,jobs)


def drain(run_id,jobs,*,auto_finalize: bool=True):
    import json
    receipts=[]
    for res in Aligner().prepare.map(jobs,return_exceptions=True,wrap_returned_exceptions=False):
        if isinstance(res,Exception):receipts.append({'status':'failed','error':type(res).__name__})
        else:receipts.append(res)
    data.reload()
    (Path('/data/runs')/run_id/'results.json').write_text(json.dumps(receipts));data.commit()
    failed=[r for r in receipts if r.get('status')!='complete']
    if failed:
        # Never pack a partial corpus; rerun `--stage resume` for the rest.
        print(json.dumps({'run_id':run_id,'unfinished_jobs':len(failed)}),flush=True)
        return {'run_id':run_id,'unfinished_jobs':len(failed),'jobs':len(receipts)}
    if not auto_finalize:
        return {'run_id':run_id,'unfinished_jobs':0,'jobs':len(receipts),'finalized':False}
    return finalize.remote(run_id)


@app.function(image=image,volumes=volumes,cpu=2,memory=8192,timeout=86400)
def resume_ingest(run_id: str, wall_hours: float=12, sources: str='', auto_finalize: bool=True):
    import json,time
    data.reload()
    run=json.load(open(Path('/data/runs')/run_id/'run.json'))
    allow={s.strip() for s in sources.split(',') if s.strip()} if sources else None
    def complete(job):
        try:return json.load(open(Path('/data/staging')/job['job_id']/'receipt.json'))['status']=='complete'
        except (OSError,ValueError):return False
    deadline=time.time()+wall_hours*3600
    jobs=[{**j,'deadline':deadline} for j in run['jobs']
          if (allow is None or j['source'] in allow) and not complete(j)]
    print(json.dumps({'run_id':run_id,'jobs':len(run['jobs']),'pending':len(jobs),'sources':sorted(allow) if allow else 'all'}),flush=True)
    return drain(run_id,jobs,auto_finalize=(auto_finalize and allow is None))


@app.function(image=image,volumes={'/data':data},cpu=2,memory=8192,timeout=600)
def stage_status(run_id: str):
    import json
    from collections import defaultdict
    data.reload()
    run=json.load(open(Path('/data/runs')/run_id/'run.json'))
    stats=defaultdict(lambda:{'total':0,'complete':0,'failed':0,'missing':0,'utterances':0,'hours':0.0})
    for j in run['jobs']:
        s=stats[j['source']];s['total']+=1
        rp=Path('/data/staging')/j['job_id']/'receipt.json'
        if not rp.exists():s['missing']+=1;continue
        try:r=json.load(open(rp))
        except (OSError,ValueError):s['failed']+=1;continue
        if r.get('status')=='complete':
            s['complete']+=1;s['utterances']+=int(r.get('utterances',0));s['hours']+=float(r.get('duration_s',0))/3600
        else:
            s['failed']+=1
    out={k:{**v,'hours':round(v['hours'],2)} for k,v in sorted(stats.items())}
    out['_summary']={'total_hours':round(sum(v['hours'] for v in stats.values()),2),
                     'total_utterances':sum(v['utterances'] for v in stats.values()),
                     'complete_jobs':sum(v['complete'] for v in stats.values()),
                     'pending_jobs':sum(v['missing']+v['failed'] for v in stats.values())}
    print(json.dumps(out,indent=2),flush=True)
    return out


@app.function(image=image,volumes={'/data':data},timeout=300)
def purge_source(run_id: str, source: str):
    """Explicit source-scoped purge; stop this source's workers before using."""
    import sys
    sys.path.insert(0,'/repo/tools')
    from v2_corpus_manifest import purge_source_staging
    data.reload()
    result=purge_source_staging(Path('/data/staging'),run_id,source)
    data.commit()
    return result


@app.function(image=image,volumes={'/data':data},cpu=8,memory=65536,timeout=86400)
def finalize(run_id: str):
    import hashlib,io,json,shutil,sys,tarfile
    from collections import Counter
    import soundfile as sf
    sys.path.insert(0,'/repo/tools')
    from v2_corpus_manifest import (Deduplicator,ShardWriter,validate_record,source_slug,
        summarize,sha256,inventory_markdown,crop_word_run,index_line)
    from bench_v2_blocklist import load_blocklist
    data.reload()
    blocklist=load_blocklist(Path('/repo/tools/bench_v2_blocklist.json'))
    plan=json.load(open(f'/data/runs/{run_id}/source-plan.json'))
    run=json.load(open(f'/data/runs/{run_id}/run.json'))
    # A new immutable generation is packed and verified in isolation. Per-source
    # checkpoints make finalization resilient to cloud preemption; the public
    # manifest switches only after every source and tar is durably committed.
    generation=Path('/data/generations')/run_id
    manifest_in_gen=generation/'corpus-v2.json'
    if manifest_in_gen.exists():return json.load(open(manifest_in_gen))
    ckpt_dir=generation/'.checkpoints'
    ckpt_dir.mkdir(parents=True,exist_ok=True)
    local_dedup=Path('/tmp')/f'dedup-{run_id}.sqlite'
    for p in (local_dedup, Path(str(local_dedup)+'-wal'), Path(str(local_dedup)+'-shm')):
        if p.exists():p.unlink()
    saved_dedup=ckpt_dir/'dedup.sqlite'
    if saved_dedup.exists():shutil.copy2(saved_dedup,local_dedup)
    dedup=Deduplicator(local_dedup,bulk=True)
    def file_sha256(path):
        h=hashlib.sha256()
        with open(path,'rb') as f:
            for blk in iter(lambda:f.read(1<<24),b''):h.update(blk)
        return h.hexdigest()
    reports=[];complete=run['limit']==0
    for source in plan:
        slug=source_slug(source['source'])
        rep_ckpt=ckpt_dir/f'{slug}.report.json'
        ent_ckpt=ckpt_dir/f'{slug}.entries.jsonl'
        if rep_ckpt.exists() and ent_ckpt.exists():
            report=json.load(open(rep_ckpt))
            if report.get('status')=='incomplete' or (source['status']=='eligible' and not report.get('processed_jobs')):
                complete=False
            reports.append(report)
            print(json.dumps({'finalize_source_resumed':source['source'],'utterances':report['utterances'],'hours':round(report['duration_s']/3600,2)}),flush=True)
            continue
        # Clean any partial shards from a preempted attempt for this source before re-packing it.
        partial_dir=generation/'shards'/source['bucket']/slug
        if partial_dir.exists():shutil.rmtree(partial_dir)
        ent_tmp=ckpt_dir/f'{slug}.entries.jsonl.tmp'
        report={k:v for k,v in source.items() if k!='files'}
        report.update(utterances=0,duration_s=0,audio_samples=0,reciter_count=0,excluded={},duplicates={},shards=[],
                      source_file_count=len(source['files']),processed_jobs=0,resegmented=0,
                      input_duration_s=0,long_input_duration_s=0,long_input_rows=0,rows_seen=0)
        reciters=set();excluded=Counter();duplicates=Counter();writer=None
        excluded_reciters=set();excluded_speakers=set()
        source_jobs=[j for j in run['jobs'] if j['source']==source['source']]
        with open(ent_tmp,'w') as entries:
            for job_idx,job in enumerate(source_jobs,1):
                dest=Path('/data/staging')/job['job_id'];receipt_path=dest/'receipt.json'
                if not receipt_path.exists():complete=False;report['status']='incomplete';continue
                receipt=json.load(open(receipt_path));report['processed_jobs']+=1
                excluded.update(receipt['excluded'])
                excluded_reciters.update(receipt.get('excluded_reciter_hashes',[]))
                excluded_speakers.update(receipt.get('excluded_speaker_hashes',[]))
                for metric in ('input_duration_s','long_input_duration_s','long_input_rows','rows_seen'):
                    report[metric]+=receipt.get(metric,0)
                if receipt['status']!='complete':
                    complete=False;report['status']='incomplete';report['reason']=receipt.get('error') or receipt['status'];continue
                # JSON and FLAC are paired by UID and validated during the single
                # global writer. Aligner already verified PCM16 SHA-256 on write;
                # verify FLAC framing here and decode PCM only when cropping overlaps.
                with tarfile.open(dest/'records.tar','r') as archive:
                    it=iter(archive)
                    for member in it:
                        if not member.name.endswith('.json'):raise ValueError('staging member ordering')
                        row=json.load(archive.extractfile(member));audio_member=next(it)
                        if audio_member.name!=row['uid']+'.flac':raise ValueError('staging pair mismatch')
                        validate_record(row)
                        flac=archive.extractfile(audio_member).read()
                        if len(flac)<42 or not flac.startswith(b'fLaC'):
                            raise ValueError('stored audio invalid FLAC framing')
                        if dedup.audio_seen(row['audio_sha256']):duplicates['audio_sha256']+=1;continue
                        runs=dedup.novel_word_runs(row)
                        if not runs:duplicates['canonical_reciter_surah_ayah']+=1;continue
                        needs_crop=row['bucket']=='clean_mushaf' and runs!=[(0,len(row['word_cuts_ms']))]
                        samples=None
                        if needs_crop:
                            duplicates['partial_overlap_utterances']+=1
                            duplicates['overlapping_words_removed']+=len(row['word_cuts_ms'])-sum(b-a for a,b in runs)
                            samples,rate=sf.read(io.BytesIO(flac),dtype='int16')
                            if rate!=16000 or samples.ndim!=1 or abs(len(samples)/16000-row['duration_s'])>1/16000:
                                raise ValueError('stored audio format/duration mismatch')
                            if sha256(samples.astype('<i2').tobytes())!=row['audio_sha256']:
                                raise ValueError('stored audio PCM hash mismatch')
                        for first,end in runs:
                            if needs_crop:
                                r,x=crop_word_run(row,samples,first,end)
                                n_samples=len(x)
                            else:
                                r,x=row,None
                                n_samples=round(row['duration_s']*16000)
                            if why:=dedup.accept(r):duplicates[why]+=1;continue
                            payload=flac
                            if r is not row:
                                buf=io.BytesIO();sf.write(buf,x,16000,format='FLAC',subtype='PCM_16');payload=buf.getvalue()
                            if writer is None:writer=ShardWriter(generation,r['bucket'],r['source'])
                            entries.write(index_line(r,writer.write(r,payload)))
                            report['utterances']+=1;report['audio_samples']+=n_samples;report['resegmented']+=r['is_resegmented']
                            if r['reciter_id']:reciters.add(r['reciter_id'])
                if report['status']=='eligible':report['status']='ingested'
                if job_idx%1000==0:
                    entries.flush();data.commit()
                    print(json.dumps({'finalize_progress':source['source'],'jobs_done':job_idx,'jobs_total':len(source_jobs),'hours':round(report['audio_samples']/16000/3600,2)}),flush=True)
        if writer:
            writer.close()
            report['shards']=[{'path':str(Path(p).relative_to('/data')),'sha256':file_sha256(p)} for p in writer.paths]
        report['duration_s']=report['audio_samples']/16000
        report['reciter_count']=len(reciters);report['excluded']=dict(excluded);report['duplicates']=dict(duplicates)
        report['excluded_reciter_count']=len(excluded_reciters)
        report['excluded_speaker_count']=len(excluded_speakers)
        if source['status']=='eligible' and not report['processed_jobs']:complete=False
        reports.append(report)
        # Durable per-source checkpoint so cloud preemption never loses completed sources.
        dedup.db.commit()
        dedup.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        shutil.copy2(local_dedup,ckpt_dir/'dedup.sqlite.tmp')
        (ckpt_dir/'dedup.sqlite.tmp').replace(saved_dedup)
        ent_tmp.replace(ent_ckpt)
        rep_tmp=ckpt_dir/f'{slug}.report.json.tmp'
        rep_tmp.write_text(json.dumps(report));rep_tmp.replace(rep_ckpt)
        data.commit()
        print(json.dumps({'finalize_source':source['source'],'jobs':report['processed_jobs'],'utterances':report['utterances'],'hours':round(report['duration_s']/3600,2)}),flush=True)
    dedup.close()
    entries_path=generation/'entries.jsonl'
    digest=hashlib.sha256()
    with open(entries_path,'wb') as out_f:
        for source in plan:
            p=ckpt_dir/f'{source_slug(source["source"])}.entries.jsonl'
            if not p.exists():continue
            with open(p,'rb') as in_f:
                for blk in iter(lambda:in_f.read(1<<24),b''):
                    out_f.write(blk);digest.update(blk)
    shutil.copy2(local_dedup,generation/'dedup.sqlite')
    shutil.rmtree(ckpt_dir,ignore_errors=True)
    doc=summarize(reports,blocklist,complete=complete)
    doc.update(entries_path=str(entries_path.relative_to('/data')),entries_sha256=digest.hexdigest())
    doc.update(forbidden_sources=blocklist['licenseFirewall']['forbiddenSources'],run_id=run_id,source_plan_sha256=sha256(Path(f'/data/runs/{run_id}/source-plan.json').read_bytes()),
               ref_v3_sha256=sha256(Path('/repo/ref-v3.json').read_bytes()),
               blocklist_sha256=sha256(Path('/repo/tools/bench_v2_blocklist.json').read_bytes()))
    (generation/'corpus-v2.json').write_text(json.dumps(doc,indent=2));data.commit()
    alias=Path('/data/shards.next')
    alias.symlink_to(generation.relative_to('/data')/'shards',target_is_directory=True)
    alias.replace('/data/shards')
    manifest=Path('/data/manifests/corpus-v2.json')
    manifest.with_suffix('.json.tmp').write_text(json.dumps(doc,indent=2));manifest.with_suffix('.json.tmp').replace(manifest)
    (manifest.parent/'inventory.md').write_text(inventory_markdown(doc));data.commit()
    print(json.dumps({k:v for k,v in doc.items() if k!='sources'}),flush=True)
    return doc


@app.function(image=image,volumes={'/data':data,'/cache':cache},cpu=4,memory=8192,
              secrets=[modal.Secret.from_name('huggingface')],timeout=3600)
def exclusion_hashes():
    """Normalize held-out qdat hashes solely for exclusion, never supervision.

    The frozen v1 hashes used ffmpeg-WAV bytes[44:], which can include an INFO
    chunk. Recompute actual PCM16 digests from the same 159 original qdat rows
    so re-encoding/headers cannot hide those exact clips in another source.
    No held-out audio is saved or passed to the aligner.
    """
    import sys,json,io,subprocess
    import numpy as np,pyarrow.parquet as pq,soundfile as sf,soxr
    from huggingface_hub import hf_hub_download
    sys.path.insert(0,'/repo/tools')
    from bench_v2_blocklist import load_blocklist
    from v2_corpus_manifest import sha256,pcm_sha256,license_decision,normalized_qdat_valid,qdat_original_ids_sha256
    blockfile=Path('/repo/tools/bench_v2_blocklist.json');block=load_blocklist(blockfile)
    digest=sha256(blockfile.read_bytes())
    dest=Path('/data/manifests/holdout-normalized-hashes.json')
    if dest.exists():
        previous=json.load(open(dest))
        if normalized_qdat_valid(previous,block,digest):
            previous.update(blocklist_sha256=digest,qdat_original_ids_sha256=qdat_original_ids_sha256(block))
            dest.write_text(json.dumps(previous,indent=2));data.commit()
            return {'rows':previous['rows'],'unique_hashes':len(previous['pcm_sha256'])}
        # Legacy caches with stale whole-blocklist provenance are recomputed
        # from the pinned source, never trusted merely by matching row counts.
    plan={r['source']:r for r in json.load(open('/data/manifests/source-plan.json'))}
    source=plan['obadx/qdat']
    if why:=license_decision('obadx/qdat',source,block):raise ValueError(why)
    expected=set(block['qdatBench']['originalIds']);found=set();hashes=set()
    for file in source['files']:
        path=hf_hub_download('obadx/qdat',file,revision=source['revision'],repo_type='dataset')
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8,columns=['audio','original_id']):
            for row in batch.to_pylist():
                if row['original_id'] not in expected:continue
                raw=row['audio']['bytes']
                try:x,rate=sf.read(io.BytesIO(raw),dtype='float32')
                except Exception:
                    result=subprocess.run(['ffmpeg','-v','error','-i','pipe:0','-f','f32le','-ac','1','-ar','16000','pipe:1'],input=raw,capture_output=True,check=True)
                    x=np.frombuffer(result.stdout,dtype='<f4');rate=16000
                if x.ndim>1:x=x.mean(axis=1)
                if rate!=16000:x=soxr.resample(x,rate,16000)
                hashes.add(pcm_sha256(x));found.add(row['original_id'])
    if found!=expected:raise ValueError('could not account for all159 frozen qdat holdout originals')
    if len(hashes)!=158:raise ValueError('expected158 unique normalized qdat holdout waveforms')
    dest.parent.mkdir(parents=True,exist_ok=True)
    payload={'blocklist_sha256':digest,'source_revision':source['revision'],
             'qdat_original_ids_sha256':qdat_original_ids_sha256(block),
             'rows':len(found),'pcm_sha256':sorted(hashes)}
    dest.with_suffix('.json.tmp').write_text(json.dumps(payload,indent=2))
    dest.with_suffix('.json.tmp').replace(dest);data.commit()
    return {'rows':len(found),'unique_hashes':len(hashes)}
