"""Deterministic clean-room ingestion regression tests; no network or audio inputs."""
import copy
import ast
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from bench_v2_blocklist import load_blocklist
from v2_corpus_manifest import (AUX,SOURCES,Reference,ExclusionPolicy,license_decision,
    validate_record,ctc_align,pause_segments,Deduplicator,ShardWriter,summarize,
    inventory_markdown,canonical_reciter,atomic_hypothesis,pcm_sha256,pcm16,crop_word_run,configure_reciters)
from v2_corpus_manifest import LegacyReferenceSpans,load_tlog_clean,greedy_ctc,tlog_rejection,purge_source_staging
from v2_corpus_manifest import normalized_qdat_valid,qdat_original_ids_sha256,sha256

ROOT=Path(__file__).resolve().parent.parent
BLOCK=load_blocklist()
REF=Reference(json.loads((ROOT/'packages/core/assets/ref-v3.json').read_text()))


def local_aligner():
    """Exercise the actual worker methods without provisioning Modal resources."""
    tree=ast.parse((ROOT/'modal/v2_corpus_ingest.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Aligner')
    cls.decorator_list=[]
    for node in cls.body:
        if isinstance(node,ast.FunctionDef):node.decorator_list=[]
    namespace={'Path':Path,'MODEL':'fixture','MODEL_REVISION':'fixture'}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'<worker>','exec'),namespace)
    worker=namespace['Aligner']()
    worker.ref=REF;worker.policy=ExclusionPolicy(BLOCK)
    worker.plan={'tarteel-ai/tlog':{'license':'cc-by-4.0'}}
    worker.tlog_clean={};worker.infer=Mock(side_effect=AssertionError('GPU inference must be skipped'))
    return worker


class ZaibihassanCacheTests(unittest.TestCase):
    source='zaibihassan/Quranic-Recitation-Data'
    revision='38cd909ac07661b122d8ebee99c93b6a3f9b208a'
    verse='New Reciter/Verses/001/001001.opus'

    def cached_rows(self, root, payload=None):
        worker=local_aligner()
        if payload is not None:
            target=root/self.verse;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(payload)
        real_path=Path
        def path(value):
            if str(value).startswith('/cache/zaibihassan-'):
                return root
            return real_path(value)
        with patch.dict(worker.iter_rows.__globals__,Path=path), patch(
                'huggingface_hub.hf_hub_download',side_effect=AssertionError('cache must avoid network')), patch('time.sleep'):
            return list(worker.iter_rows(self.source,[self.verse],self.revision))

    def test_local_prefetch_hit_never_calls_hub(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            rows=self.cached_rows(root,b'OggS'+b'\0'*24+b'OpusHead'+b'audio')
            self.assertEqual(rows[0][1],str(root/self.verse));self.assertIsNone(rows[0][3])

    def test_lfs_pointer_is_rejected_without_network(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError,'prefetch'):
                self.cached_rows(Path(d),b'version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 20\n')

    def test_empty_prefetched_audio_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError,'prefetch'):
                self.cached_rows(Path(d),b'')

    def test_blocked_reciter_never_reads_cache_or_hub(self):
        worker=local_aligner();blocked=BLOCK['namedReciters']['labV1'][0]['nameEn']
        verse=f'{blocked}/Verses/001/001001.opus'
        with patch.dict(worker.iter_rows.__globals__,Path=Mock(side_effect=AssertionError('blocked cache read'))), patch(
                'huggingface_hub.hf_hub_download',side_effect=AssertionError('blocked download')):
            rows=list(worker.iter_rows(self.source,[verse],self.revision))
        self.assertEqual(rows[0][1],None);self.assertEqual(rows[0][3],'blocked_reciter')

    def test_absent_verse_in_prefetched_reciter_is_missing_without_network(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'New Reciter').mkdir()
            rows=self.cached_rows(root)
            self.assertEqual(rows[0][1],None);self.assertEqual(rows[0][3],'missing_audio')

    def prefetch_groups(self, plan, jobs, staging):
        tree=ast.parse((ROOT/'modal/v2_corpus_ingest.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='zaibihassan_prefetch_groups')
        namespace={}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<prefetch>','exec'),namespace)
        return namespace['zaibihassan_prefetch_groups'](plan,{'jobs':jobs},staging,ExclusionPolicy(BLOCK))

    def test_blocked_reciters_and_non_verse_paths_excluded_before_prefetch(self):
        blocked=BLOCK['namedReciters']['labV1'][0]['nameEn']
        blocked_path=f'{blocked}/Verses/001/001001.opus'
        files=[self.verse,blocked_path,'New Reciter/Full Surah/001.opus',
               'New Reciter/Verses/001/001.pb','../Verses/001/001001.opus']
        jobs=[{'source':self.source,'job_id':'run/source/00000','files':files}]
        with tempfile.TemporaryDirectory() as d:
            groups=self.prefetch_groups({'files':files},jobs,Path(d))
        self.assertEqual(groups,{'New Reciter':[self.verse]})

    def test_only_reciters_with_all_shards_complete_are_skipped(self):
        second='Second Reciter/Verses/001/001001.opus'
        files=[self.verse,second]
        jobs=[{'source':self.source,'job_id':f'run/source/{i:05d}','files':[p]} for i,p in enumerate(files)]
        with tempfile.TemporaryDirectory() as d:
            staging=Path(d);receipt=staging/jobs[0]['job_id']/'receipt.json'
            receipt.parent.mkdir(parents=True);receipt.write_text(json.dumps({'status':'complete'}))
            self.assertEqual(self.prefetch_groups({'files':files},jobs,staging),{'Second Reciter':[second]})
            # A shard crossing folders keeps both reciters pending, even if another
            # shard of the first reciter already completed.
            jobs.append({'source':self.source,'job_id':'run/source/00002','files':files})
            self.assertEqual(set(self.prefetch_groups({'files':files},jobs,staging)),{'New Reciter','Second Reciter'})

    def test_unprefetched_reciter_falls_back_to_hub(self):
        worker=local_aligner()
        with tempfile.TemporaryDirectory() as d, patch.dict(worker.iter_rows.__globals__,Path=lambda _:Path(d)), patch(
                'huggingface_hub.hf_hub_download',return_value='/fixture.opus') as fetch:
            rows=list(worker.iter_rows(self.source,[self.verse],self.revision))
        self.assertEqual(rows[0][1],'/fixture.opus');self.assertIsNone(rows[0][3])
        fetch.assert_called_once_with(self.source,self.verse,revision=self.revision,repo_type='dataset',local_files_only=True)


    def test_bulk_prefetch_handles_mixed_storage_and_resumes_without_network(self):
        import hashlib
        audio=b'OggS'+b'\0'*24+b'OpusHead'+b'audio'
        second='New Reciter/Verses/001/001002.opus'
        git_oid=hashlib.sha1(f'blob {len(audio)}\0'.encode()+audio).hexdigest()
        lfs_oid=hashlib.sha256(audio).hexdigest()
        tree=[{'type':'file','path':self.verse,'size':len(audio),'oid':git_oid},
              {'type':'file','path':second,'size':len(audio),'oid':'pointer',
               'lfs':{'oid':lfs_oid,'size':len(audio)}}]
        parsed=ast.parse((ROOT/'modal/v2_corpus_ingest.py').read_text())
        functions=[n for n in parsed.body if isinstance(n,ast.FunctionDef) and
                   n.name in ('prefetch_zaibihassan','zaibihassan_prefetch_groups')]
        for fn in functions:fn.decorator_list=[]
        session=Mock()
        def request(method,url,**kwargs):
            response=Mock(status_code=200,ok=True,links={},headers={})
            response.__enter__=Mock(return_value=response);response.__exit__=Mock(return_value=False)
            if '/tree/' in url:
                self.assertEqual(method,'GET');response.json.return_value=tree
            elif url.endswith('/objects/batch'):
                self.assertEqual(method,'POST')
                self.assertEqual(kwargs['json']['objects'],[{'oid':lfs_oid,'size':len(audio)}])
                response.json.return_value={'objects':[{'oid':lfs_oid,
                    'actions':{'download':{'href':'https://cdn.example/verse'}}}]}
            else:
                self.assertEqual(method,'GET');response.iter_content.return_value=[audio]
            return response
        session.request.side_effect=request
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def path(value):
                value=str(value)
                if value=='/repo/tools/bench_v2_blocklist.json':return ROOT/'tools/bench_v2_blocklist.json'
                return root/value.lstrip('/') if value.startswith(('/data','/cache','/private')) else Path(value)
            run=path('/data/runs/fixture');run.mkdir(parents=True)
            (run/'source-plan.json').write_text(json.dumps([{'source':self.source,'revision':self.revision,
                'status':'eligible','license':'apache-2.0','files':[self.verse,second]}]))
            (run/'run.json').write_text(json.dumps({'jobs':[{'source':self.source,
                'job_id':'fixture/source/00000','files':[self.verse,second]}]}))
            split=path('/private/splits/help-v2-split.json');split.parent.mkdir(parents=True);split.write_text('{}')
            volume=Mock();namespace={'Path':path,'cache':volume}
            exec(compile(ast.Module(body=functions,type_ignores=[]),'<prefetch>','exec'),namespace)
            with patch('requests.Session',return_value=session), patch('v2_corpus_manifest.configure_reciters'):
                result=namespace['prefetch_zaibihassan']('fixture',1)
                cached=path('/cache')/f'zaibihassan-{self.revision[:8]}'
                idx=json.loads((cached/'New Reciter.idx.json').read_text())['files']
                tar_bytes=(cached/'New Reciter.tar').read_bytes()
                for rel in ('Verses/001/001001.opus','Verses/001/001002.opus'):
                    off,sz=idx[rel]
                    self.assertEqual(tar_bytes[off:off+sz],audio)
                self.assertEqual(result['files'],2);self.assertEqual(result['lfs_batches'],1)
                self.assertEqual(result['http_429'],0);self.assertEqual(result['requests'],4)
                session.request.reset_mock()
                resumed=namespace['prefetch_zaibihassan']('fixture',1)
                self.assertEqual(resumed['files'],0);session.request.assert_not_called()
            self.assertEqual(volume.commit.call_count,2)


class TlogTests(unittest.TestCase):
    def synthetic(self, clean=True, seconds=2, confidence=.95, errors=0):
        worker=local_aligner();entry=REF.by_ayah[(1,1)]
        ids,_=REF.targets(entry);target=[i for i in ids if i!=1]
        worker.vocab={v['id']:v['char'] for v in REF.doc['inventory']['vocab']}
        tokens=[0]
        for t in target[errors:]:tokens.extend([t,t,0])
        lp=np.full((len(tokens),38),np.log((1-confidence)/37),dtype=np.float32)
        for i,t in enumerate(tokens):lp[i,t]=np.log(confidence)
        worker.infer=Mock(side_effect=lambda waves:[lp.copy() for _ in waves])
        worker.tlog_entry=Mock(return_value=(entry,'manifest_ref' if clean else 'filename'))
        row=dict(shard='fixture',row=0,surah=100,ayah=2,is_clean=False)
        if clean:worker.tlog_clean[('fixture',0)]={'per':.1,'meanConf':.9,'ref':'relabeled','cluster':'230'}
        return worker,row,np.zeros(seconds*16000,dtype=np.float32)

    def test_previously_inferred_non_clean_rows_drop_before_gpu(self):
        worker=local_aligner()
        for is_clean in (True,False,None):
            rows,why=worker.process('tarteel-ai/tlog',dict(shard='fixture',row=0,is_clean=is_clean),
                                    np.zeros(16000,dtype=np.float32),'fixture:0')
            self.assertEqual(rows,[]);self.assertEqual(why,'tlog_not_clean_match')
        worker.infer.assert_not_called()

    def test_clean_match_accepts_canonical_with_confidence_even_if_filename_unclean(self):
        worker,row,wave=self.synthetic()
        records,why=worker.process('tarteel-ai/tlog',row,wave,'fixture:0')
        self.assertIsNone(why);self.assertTrue(records)
        for r,_ in records:
            self.assertEqual(r['target_kind'],'aligned_clean_tlog')
            self.assertEqual((r['surah'],r['ayah']),(1,1))
            self.assertAlmostEqual(r['mean_conf'],.95,places=5)
            self.assertEqual(r['tlog_filter'],'clean-match');validate_record(r)

    def test_clean_match_quality_failures_drop_without_acoustic_fallback(self):
        for confidence,errors,reason in ((.79,0,'tlog_low_conf'),(.95,6,'tlog_per_above_thresh')):
            worker,row,wave=self.synthetic(confidence=confidence,errors=errors)
            rows,why=worker.process('tarteel-ai/tlog',row,wave,'fixture:0')
            self.assertEqual(rows,[]);self.assertEqual(why,reason)
        worker,row,wave=self.synthetic()
        worker.tlog_entry.return_value=(None,'unresolved')
        self.assertEqual(worker.process('tarteel-ai/tlog',row,wave,'fixture:0'),([],'tlog_clean_unresolved'))
        worker.infer.assert_not_called()
        worker,row,wave=self.synthetic()
        with patch('v2_corpus_manifest.ctc_align',return_value=None):
            self.assertEqual(worker.process('tarteel-ai/tlog',row,wave,'fixture:0'),([],'tlog_ctc_alignment_failed'))

    def test_long_unseen_requires_stricter_quality_and_alignment(self):
        worker,row,wave=self.synthetic(clean=False,seconds=61)
        # One inference per pause segment, with the whole target spread over
        # the chunks so concatenating them recovers one recitation.
        target=worker.infer([wave])[0];parts=pause_segments(wave)
        chunks=np.array_split(target,len(parts));pending=iter(chunks)
        worker.infer=Mock(side_effect=lambda waves:[next(pending) for _ in waves])
        records,why=worker.process('tarteel-ai/tlog',row,wave,'fixture:0')
        self.assertIsNone(why);self.assertTrue(records)
        self.assertTrue(all(r['tlog_filter']=='long-unseen' and r['target_kind']=='aligned_clean_tlog' for r,_ in records))
        worker,row,wave=self.synthetic(clean=False,seconds=61,confidence=.7)
        self.assertEqual(worker.process('tarteel-ai/tlog',row,wave,'fixture:0'),([],'tlog_long_unclean'))
        worker,row,wave=self.synthetic(clean=False,seconds=61)
        worker.tlog_entry.return_value=(None,'unresolved')
        self.assertEqual(worker.process('tarteel-ai/tlog',row,wave,'fixture:0'),([],'tlog_long_unclean'))

    def test_allowlisted_rows_still_enforce_every_exclusion(self):
        worker,row,wave=self.synthetic()
        key=BLOCK['goldPerV1']['tlogKeys'][0];shard,number=key.rsplit(':',1)
        for updates,reason in ((dict(shard=shard,row=int(number)),'gold_tlog_row'),
                               (dict(speaker_id=BLOCK['juz1To13Private']['speakers'][0]),'private_eval_speaker')):
            blocked={**row,**updates};worker.tlog_clean[(blocked['shard'],blocked['row'])]={'ref':'clean'}
            self.assertEqual(worker.process('tarteel-ai/tlog',blocked,wave,'fixture:0'),([],reason))
        worker.policy.blocked_hashes.add(pcm_sha256(wave))
        self.assertEqual(worker.process('tarteel-ai/tlog',row,wave,'fixture:0'),([],'qdat_eval_hash'))
        worker.infer.assert_not_called()

    def test_cropped_tlog_outputs_cannot_bypass_holdout_hashes(self):
        worker,row,wave=self.synthetic()
        lp=worker.infer([wave])[0]
        blank=np.full((100,38),-20.,dtype=np.float32);blank[:,0]=0
        worker.infer=Mock(return_value=[np.concatenate([blank,lp,blank])])
        records,why=worker.process('tarteel-ai/tlog',row,wave,'fixture:0')
        self.assertIsNone(why)
        cropped_hash=records[0][0]['audio_sha256']
        self.assertNotEqual(cropped_hash,pcm_sha256(wave))
        worker.policy.blocked_hashes.add(cropped_hash)
        self.assertEqual(worker.process('tarteel-ai/tlog',row,wave,'fixture:0'),([],'qdat_eval_hash'))

    def test_curated_non_tlog_still_emits_acoustic_labels(self):
        worker,row,wave=self.synthetic(clean=False)
        worker.plan['help/v1']={'license':'consented'}
        records,why=worker.process('help/v1',{'split':'train','speaker':'new'},wave,'fixture')
        self.assertIsNone(why);self.assertTrue(records)
        self.assertTrue(all(r['target_kind']=='acoustic_pseudo_label' for r,_ in records))

    def test_thresholds_are_inclusive_and_nonfinite_rejected(self):
        self.assertIsNone(tlog_rejection(.12,.90,.80,True))
        self.assertIsNone(tlog_rejection(.12,1.10,.80,True))
        self.assertEqual(tlog_rejection(.121,1.,.9,True),'tlog_per_above_thresh')
        self.assertEqual(tlog_rejection(.1,1.151,.9,True),'tlog_length_ratio')
        self.assertIsNone(tlog_rejection(.05,.90,.80,False))
        self.assertIsNone(tlog_rejection(.05,1.10,.80,False))
        for per,ratio,conf in ((.051,1.,.9),(.01,.89,.9),(.01,1.,.79),(float('nan'),1.,.9)):
            self.assertEqual(tlog_rejection(per,ratio,conf,False),'tlog_long_unclean')

    def test_schema_refuses_any_tlog_pseudo_label(self):
        with self.assertRaisesRegex(ValueError,'tlog requires verified'):
            validate_record(record(source='tarteel-ai/tlog',bucket='phone_crowd',target_kind='acoustic_pseudo_label'))

    def test_confidence_uses_only_emitted_nonblank_tokens(self):
        probs=np.array([[.1,.9],[.01,.99],[.99,.01],[.2,.8]])
        raw,confidence=greedy_ctc(np.log(probs),{1:'ب'})
        self.assertEqual(raw,'بب');self.assertAlmostEqual(confidence,.85)

    def test_manifest_index_excludes_deviants_and_other_buckets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'manifest.jsonl'
            labels=[dict(shard='fixture',row=i,bucket=b,per=.1,meanConf=.9,ref='canonical',cluster='230')
                    for i,b in enumerate(('clean-match','deviant','ambiguous','reject'))]
            path.write_text('\n'.join(json.dumps(r) for r in labels))
            self.assertEqual(set(load_tlog_clean(path)),{('fixture',0)})


class LegacySpanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.legacy=json.loads((ROOT/'packages/core/assets/ref-v2.json').read_text())
        cls.spans=LegacyReferenceSpans(cls.legacy,REF)

    def test_single_partial_and_multi_ayah_reverse_student_encoding(self):
        from student import reference_phonemes
        for start,end in (((100,10,1),(100,10,4)),((100,9,2),(100,9,4)),((100,9,2),(100,10,2))):
            label={'kind':'span','span':{'start':dict(zip(('surah','ayah','word'),start)),
                                        'end':dict(zip(('surah','ayah','word'),end))}}
            text=reference_phonemes(self.legacy,label)
            keys=self.spans.word_keys(text)
            self.assertIsNotNone(keys)
            self.assertEqual(keys[0],(start[0],start[1],start[2]-1))
            self.assertEqual(keys[-1],(end[0],end[1],end[2]-1))
            builder=Mock(side_effect=lambda s,a,w:dict(s=s,a=a,w=w))
            entry=self.spans.resolve(text,builder)
            if start==(100,10,1):
                self.assertIs(entry,REF.by_ayah[(100,10)]);builder.assert_not_called()
            else:
                self.assertEqual(entry['_word_keys'],list(keys));builder.assert_called_once()
                self.assertEqual(entry['ayah_end'],end[1])

    def test_ambiguous_refrain_and_noncanonical_text_do_not_invent_location(self):
        ayah=next(a for a in self.legacy['ayahs'] if (a['s'],a['a'])==(55,13))
        self.assertIsNone(self.spans.word_keys(ayah['p']))
        self.assertIsNone(self.spans.word_keys('not Quran'))

    def test_tlog_entry_uses_manifest_before_filename_and_falls_back(self):
        worker=local_aligner()
        worker.tlog_spans=Mock();worker.tlog_spans.resolve.return_value=REF.by_ayah[(100,10)]
        worker.canonical_entry=Mock(return_value=REF.by_ayah[(100,2)])
        # This test only needs the builder's import surface, not phonetization.
        import types
        with patch.dict(sys.modules,{'build_ref_v3':types.SimpleNamespace(build_ayah_entry=Mock(),PROFILE={}),
                                     'quran_transcript':types.SimpleNamespace(MoshafAttributes=Mock())}):
            entry,origin=worker.tlog_entry({'ref':'relabel'},{'surah':100,'ayah':2})
            self.assertEqual(entry['a'],10);self.assertEqual(origin,'manifest_ref')
            worker.canonical_entry.assert_not_called()
            worker.tlog_spans.resolve.return_value=None
            entry,origin=worker.tlog_entry({'ref':'unknown'},{'surah':100,'ayah':2})
            self.assertEqual(entry['a'],2);self.assertEqual(origin,'filename')


class PurgeTests(unittest.TestCase):
    def test_purge_removes_only_selected_source_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'staging';run=root/'fake-run'
            target=run/'tarteel-ai--tlog';target.mkdir(parents=True)
            (target/'receipt.json').write_text('fake')
            other=run/'obadx--qdat';other.mkdir();(other/'receipt.json').write_text('preserve')
            self.assertTrue(purge_source_staging(root,'fake-run','tarteel-ai/tlog')['removed'])
            self.assertFalse(target.exists());self.assertTrue((other/'receipt.json').exists())
            for run_id,source in (('../fake-run','tarteel-ai/tlog'),('fake-run','../qdat')):
                with self.assertRaises(ValueError):purge_source_staging(root,run_id,source)
            target.symlink_to(other,target_is_directory=True)
            with self.assertRaises(ValueError):purge_source_staging(root,'fake-run','tarteel-ai/tlog')
            self.assertTrue((other/'receipt.json').exists())

    def test_resume_keeps_original_job_fingerprints_and_completed_receipts(self):
        tree=ast.parse((ROOT/'modal/v2_corpus_ingest.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='resume_ingest')
        fn.decorator_list=[]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run_id='affcf1ab3c9c-limit0';jobs=[]
            for source,status in (('obadx--qdat','complete'),('tarteel-ai--tlog','failed')):
                job_id=f'{run_id}/{source}/00000'
                jobs.append(dict(job_id=job_id,fingerprint='original-frozen-fingerprint',deadline=1,source=source))
                dest=root/'staging'/job_id;dest.mkdir(parents=True)
                (dest/'receipt.json').write_text(json.dumps({'status':status}))
            run=root/'runs'/run_id;run.mkdir(parents=True)
            (run/'run.json').write_text(json.dumps({'jobs':jobs}))
            drain=Mock(return_value='done')
            namespace={'Path':lambda path:root if path=='/data' else root/str(path).removeprefix('/data/'),
                       'data':Mock(),'drain':drain}
            exec(compile(ast.Module(body=[fn],type_ignores=[]),'<resume>','exec'),namespace)
            self.assertEqual(namespace['resume_ingest'](run_id),'done')
            pending=drain.call_args.args[1]
            self.assertEqual(len(pending),1)
            self.assertEqual(pending[0]['fingerprint'],'original-frozen-fingerprint')
            self.assertEqual(pending[0]['job_id'],jobs[1]['job_id'])
            self.assertGreater(pending[0]['deadline'],1)
            self.assertEqual(json.loads((root/'staging'/jobs[0]['job_id']/'receipt.json').read_text()),{'status':'complete'})


class NormalizedHoldoutTests(unittest.TestCase):
    def test_cache_metadata_changes_are_safe_but_id_changes_require_recompute(self):
        digest=sha256((ROOT/'tools/bench_v2_blocklist.json').read_bytes())
        doc={'blocklist_sha256':'old-metadata-hash','rows':len(BLOCK['qdatBench']['originalIds']),
             'pcm_sha256':BLOCK['qdatBench']['pcmSha256'],
             'qdat_original_ids_sha256':qdat_original_ids_sha256(BLOCK)}
        self.assertTrue(normalized_qdat_valid(doc,BLOCK,digest))
        edited=copy.deepcopy(BLOCK)
        edited['qdatBench']['originalIds'][0]='new-heldout-id'
        self.assertFalse(normalized_qdat_valid(doc,edited,digest))
        old=copy.deepcopy(doc);old.pop('qdat_original_ids_sha256')
        self.assertFalse(normalized_qdat_valid(old,BLOCK,digest))
        old['blocklist_sha256']=digest
        self.assertTrue(normalized_qdat_valid(old,BLOCK,digest))
        old['pcm_sha256']=old['pcm_sha256'][:-1]
        self.assertFalse(normalized_qdat_valid(old,BLOCK,digest))


def record(**kwargs):
    entry=REF.by_ayah[(1,1)];ids,aux=REF.targets(entry)
    r=dict(uid='a'*64,bucket='clean_mushaf',source='fawazahmed0/quran-audio',license='cc0-1.0',
        reciter_id='husary',speaker_id='husary',surah=1,ayah=1,ayah_end=1,
        duration_s=4.,audio_sha256='b'*64,ref_v3_ids=ids,aux=aux,
        waqf_final=True,word_cuts_ms=[[0,200,800],[1,900,1400],[2,1500,2400],[3,2600,3800]],
        per_est=.01,len_ratio=1.,is_resegmented=False,complete_ayah=True)
    r.update(kwargs);return r


class FirewallTests(unittest.TestCase):
    def setUp(self):self.policy=ExclusionPolicy(BLOCK,{'trainingEligibleSessionIds':['allowed']})

    def test_all_six_forbidden_patterns(self):
        self.assertEqual(len(BLOCK['licenseFirewall']['forbiddenSources']),6)
        for r in BLOCK['licenseFirewall']['forbiddenSources']:
            source=r['pattern']+'anything'
            self.assertTrue(license_decision(source,{'license':'mit','revision':'abc'},BLOCK).startswith('firewall'))
            self.assertEqual(self.policy.reject(source,{}),'forbidden_source')

    def test_every_named_reciter_in_every_bucket(self):
        people=[*BLOCK['namedReciters']['labV1'],*BLOCK['namedReciters']['zaibihassanV1']['reciters']]
        self.assertEqual(len(people),47)
        for p in people:
            for source in SOURCES:
                self.assertEqual(self.policy.reject(source,{'reciter':p['nameEn']}),'blocked_reciter',(source,p))

    def test_all_gold_tlog_rows(self):
        for key in BLOCK['goldPerV1']['tlogKeys']:
            shard,row=key.rsplit(':',1)
            self.assertEqual(self.policy.reject('tarteel-ai/tlog',{'shard':shard,'row':int(row)}),'gold_tlog_row')

    def test_all_help_eval_speakers(self):
        self.assertEqual(len(BLOCK['helpV1Eval']['speakersAll']),30)
        for speaker in BLOCK['helpV1Eval']['speakersAll']:
            self.assertEqual(self.policy.reject('help/v1',{'speaker':speaker,'split':'train'}),'help_eval_speaker')

    def test_all_help_eval_and_gold_clips(self):
        self.assertEqual(len(BLOCK['helpV1Eval']['clipIdsAll']),413)
        for clip in [*BLOCK['helpV1Eval']['clipIdsAll'],*BLOCK['goldPerV1']['helpClipIds']]:
            self.assertEqual(self.policy.reject('help/v1',{'id':clip,'split':'train'}),'help_eval_clip')

    def test_all_qdat_speakers_disjoint(self):
        for prefix in BLOCK['qdatBench']['speakerPrefixes']:
            self.assertEqual(self.policy.reject('obadx/qdat',{'original_id':prefix+'_novel_take'}),'qdat_eval_speaker_or_clip')
        self.assertIsNone(self.policy.reject('obadx/qdat',{'original_id':'s999_new'}))
        self.assertEqual(self.policy.reject('obadx/qdat',{}),'missing_qdat_speaker')

    def test_qdat_hashes_rejected_cross_source(self):
        for h in BLOCK['qdatBench']['pcmSha256']:
            self.assertEqual(self.policy.reject('MBZUAI/ClArTTS',{'audio_sha256':h}),'qdat_eval_hash')

    def test_field_requires_allowlist_consent_and_dev(self):
        good=dict(session_id='allowed',consent={'training':True},field_split='field-dev-v2')
        self.assertIsNone(self.policy.reject('field-dev-v2',good))
        for updates in [dict(session_id='holdout'),dict(consent={'training':False}),dict(field_split='field-eval-v2')]:
            self.assertIsNotNone(self.policy.reject('field-dev-v2',{**good,**updates}))

    def test_private_juz_never_enters_any_source(self):
        for source in SOURCES:
            self.assertEqual(self.policy.reject(source,{'speaker_id':BLOCK['juz1To13Private']['speakers'][0]}),'private_eval_speaker')

    def test_unknown_and_eval_only_sources(self):
        self.assertEqual(self.policy.reject('kids_v2',{}),'unregistered_source')
        self.assertEqual(license_decision('QUD-Technologies/quran-alignment-benchmark',{},BLOCK),'evaluation-only source')

    def test_license_gate_rejects_cached_gated(self):
        self.assertEqual(license_decision('tarteel-ai/tlog',{'license':'cc-by-4.0','gated':'auto','revision':'abc'},BLOCK),'gated dataset: auto')

    def test_explicit_approved_tlog_gate_requires_pinned_access(self):
        approved={'license':'cc-by-4.0','gated':'auto','revision':'9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51','gate_access_verified':True}
        self.assertIsNone(license_decision('tarteel-ai/tlog',approved,BLOCK))
        for change in ({'revision':'different'},{'gate_access_verified':False},{'license':'cc-by-nc-4.0'}):
            self.assertIsNotNone(license_decision('tarteel-ai/tlog',{**approved,**change},BLOCK))

    def test_missing_unknown_nc_or_mixed_licenses(self):
        for license in (None,'cc-by-nc-4.0',['mit','cc-by-nc-4.0'],'other'):
            self.assertIn('license',license_decision('obadx/qdat',{'license':license,'revision':'abc'},BLOCK))
        self.assertIn('revision',license_decision('obadx/qdat',{'license':'mit'},BLOCK))
        for license in ('mit','apache-2.0','cc0-1.0','cc-by-4.0',['mit']):
            self.assertIsNone(license_decision('obadx/qdat',{'license':license,'revision':'abc','gated':False},BLOCK))


class RecordTests(unittest.TestCase):
    def test_frozen_reference_all_6236_ayahs_valid_atomic_aux(self):
        self.assertEqual(len(REF.by_ayah),6236)
        for entry in REF.by_ayah.values():
            ids,aux=REF.targets(entry)
            self.assertTrue(all(1<=i<=37 for i in ids))
            self.assertFalse(any(a==b for a,b in zip(ids,ids[1:])))
            self.assertTrue(all(len(v)==len(ids) for v in aux.values()))

    def test_valid_record(self):validate_record(record())

    def test_reject_invalid_schema(self):
        for kwargs in (dict(duration_s=31),dict(duration_s=float('nan')),dict(ref_v3_ids=[2,2]),
            dict(ref_v3_ids=[0]),dict(ref_v3_ids=[38]),dict(audio_sha256='oops'),dict(per_est=.051),
            dict(per_est=None),dict(len_ratio=.89),dict(word_cuts_ms=[]),dict(waqf_final=1),
            dict(word_cuts_ms=[[0,500,100]]),dict(word_cuts_ms=[[0,0,5000]])):
            with self.assertRaises(ValueError,msg=str(kwargs)):validate_record(record(**kwargs))
        r=record();r['aux']['gem']=[7]*len(r['ref_v3_ids'])
        with self.assertRaises(ValueError):validate_record(r)

    def test_phone_aux_unknown_masked(self):
        r=record(bucket='phone_crowd',source='help/v1',per_est=None,len_ratio=None,word_cuts_ms=[])
        r['aux']={k:[None]*len(r['ref_v3_ids']) for k in AUX}
        validate_record(r)

    def test_ambiguous_text_does_not_invent_ayah(self):
        self.assertIsNone(REF.resolve({'text':'فبأي آلاء ربكما تكذبان'}))
        self.assertEqual(REF.resolve({'surah':1,'ayah':1})['a'],1)

    def test_pcm_hash_matches_exact_pcm16_and_clips_edges(self):
        x=np.array([-1.,-.5,0.,.5,1.],dtype=np.float32)
        expected=np.array([-32768,-16384,0,16384,32767],dtype='<i2')
        np.testing.assert_array_equal(pcm16(x),expected)
        import hashlib
        self.assertEqual(pcm_sha256(x),hashlib.sha256(expected.tobytes()).hexdigest())

    def test_legacy_long_vowels_and_gem_factorization(self):
        ids=atomic_hypothesis('ببََاااررِِۦۦمڇ',REF.char_ids)
        chars=''.join(REF.doc['inventory']['vocab'][i]['char'] for i in ids)
        self.assertEqual(chars,'بAرIم')


class AlignmentTests(unittest.TestCase):
    def test_ctc_known_path_and_repeated_label_blank(self):
        tokens=[0,2,2,0,2,0,3,3,0]
        lp=np.full((len(tokens),4),-20.,dtype=np.float32)
        for i,t in enumerate(tokens):lp[i,t]=0
        self.assertEqual(ctc_align(lp,[2,2,3]),[[1,3],[4,5],[6,8]])
        self.assertIsNone(ctc_align(lp[:1],[2,3]))

    def test_impossible_alignment_returns_none(self):
        lp=np.full((2,4),-np.inf);lp[:,0]=0
        self.assertIsNone(ctc_align(lp,[2]))

    def test_vad_long_audio_complete_coverage_no_overlap(self):
        x=np.full(95*16000,.1,dtype=np.float32)
        for s in (22,46,70):x[s*16000:(s+1)*16000]=0
        cuts=pause_segments(x)
        self.assertEqual(cuts[0][0],0);self.assertEqual(cuts[-1][1],len(x))
        self.assertTrue(all(b-a<=30*16000 for a,b in cuts))
        self.assertTrue(all(a[1]==b[0] for a,b in zip(cuts,cuts[1:])))
        self.assertTrue(all(np.max(np.abs(x[b-100:b+100]))==0 for a,b in cuts[:-1]))
        self.assertEqual(sum(b-a for a,b in cuts),len(x))

    def test_speech_without_pauses_still_bounded(self):
        x=np.ones(70*16000,dtype=np.float32)
        cuts=pause_segments(x)
        self.assertTrue(all(0<b-a<=30*16000 for a,b in cuts))
        self.assertEqual(sum(b-a for a,b in cuts),len(x))


class PackingTests(unittest.TestCase):
    def test_word_crop_preserves_phone_alignment(self):
        r=record()
        words=[];current=[]
        for token in r['ref_v3_ids']:
            if token==1:words.append(current);current=[]
            else:current.append(token)
        words.append(current)
        r['phone_cuts_ms']=[]
        for tokens,(_,start,end) in zip(words,r['word_cuts_ms']):
            edges=np.linspace(start,end,len(tokens)+1)
            r['phone_cuts_ms'].extend([list(x) for x in zip(edges[:-1],edges[1:])])
        cropped,_=crop_word_run(r,np.zeros(64000,dtype=np.int16),1,3)
        self.assertEqual(len(cropped['phone_cuts_ms']),sum(t!=1 for t in cropped['ref_v3_ids']))
        self.assertGreaterEqual(cropped['phone_cuts_ms'][0][0],0)
        validate_record(cropped)

    def test_global_audio_and_reciter_ayah_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Deduplicator(Path(tmp)/'dedup.sqlite')
            self.assertIsNone(d.accept(record()))
            self.assertEqual(d.accept(record(uid='c'*64)), 'audio_sha256')
            self.assertEqual(d.accept(record(audio_sha256='d'*64,source='rabah2026/Quran-Ayah-Corpus')), 'canonical_reciter_surah_ayah')
            self.assertIsNone(d.accept(record(reciter_id='different',audio_sha256='e'*64)))
            d.close()

    def test_partial_overlap_preserves_novel_words_with_sample_exact_cuts(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Deduplicator(Path(tmp)/'dedup.sqlite')
            r=record(canonical_words=[[1,1,i] for i in range(4)])
            samples=np.arange(64000,dtype=np.int16)
            first,part=crop_word_run(r,samples,0,2)
            self.assertEqual(first['canonical_words'],[[1,1,0],[1,1,1]])
            self.assertIsNone(d.accept(first))
            self.assertEqual(d.novel_word_runs(r),[(2,4)])
            tail,audio=crop_word_run(r,samples,2,4)
            self.assertEqual(tail['canonical_words'],[[1,1,2],[1,1,3]])
            self.assertEqual(len(tail['word_cuts_ms']),2)
            self.assertEqual(tail['ref_v3_ids'].count(1),1)
            self.assertGreaterEqual(tail['word_cuts_ms'][0][1],0)
            self.assertLessEqual(tail['word_cuts_ms'][-1][2],len(audio)/16)
            self.assertIsNone(d.accept(tail))
            self.assertEqual(d.novel_word_runs(r),[])
            d.close()

    def test_partial_span_does_not_claim_whole_ayah(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Deduplicator(Path(tmp)/'dedup.sqlite')
            self.assertIsNone(d.accept(record(complete_ayah=False)))
            self.assertIsNone(d.accept(record(audio_sha256='c'*64)))
            d.close()

    def test_aliases_dedup_same_canonical_name(self):
        self.assertEqual(canonical_reciter('Husary (Mujawwad)'),canonical_reciter('Al Husary'))
        self.assertEqual(canonical_reciter('Husary_64kbps_Mujawwad'),canonical_reciter('Husary'))
        self.assertEqual(canonical_reciter('Alafasy'),canonical_reciter('Mishary Rashid Alafasy'))
        self.assertEqual(canonical_reciter('Husary'),canonical_reciter('Mahmoud Khalil Al-Husari'))
        self.assertEqual(canonical_reciter('AbdulSamad'),canonical_reciter('abdul_basit'))

    def test_roster_links_short_slugs_and_does_not_merge_ambiguous_surnames(self):
        try:
            configure_reciters(['Saad Al Ghamadi','Ahmad Saleh','Hasan Saleh'])
            self.assertEqual(canonical_reciter('ghamadi'),canonical_reciter('Saad Al Ghamadi'))
            self.assertNotEqual(canonical_reciter('Ahmad Saleh'),canonical_reciter('Hasan Saleh'))
            self.assertNotEqual(canonical_reciter('Saleh'),canonical_reciter('Hasan Saleh'))
            policy=ExclusionPolicy(BLOCK)
            for person in [*BLOCK['namedReciters']['labV1'],*BLOCK['namedReciters']['zaibihassanV1']['reciters']]:
                self.assertEqual(policy.reject('fawazahmed0/quran-audio',{'reciter':person['nameEn']}),'blocked_reciter')
        finally:configure_reciters([])

    def test_shard_rotation_deterministic_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            w=ShardWriter(Path(tmp),'clean_mushaf','fawazahmed0/quran-audio',max_rows=1)
            w.write(record(),b'fLaC-one');w.write(record(uid='c'*64),b'fLaC-two');w.close()
            self.assertEqual(len(w.paths),2)
            loc=ShardWriter(Path(tmp),'phone_crowd','help/v1').write(record(bucket='phone_crowd',source='help/v1',license='consented'),b'x'*700)
            with open(loc['tar'].replace('.tar','.tar.tmp'),'rb') as f:
                f.seek(loc['flac_offset']);self.assertEqual(f.read(loc['flac_size']),b'x'*700)
                f.seek(loc['json_offset']);self.assertEqual(json.loads(f.read(loc['json_size']))['source'],'help/v1')
            for p in w.paths:
                with tarfile.open(p) as t:
                    members=t.getmembers();self.assertEqual(len(members),2)
                    self.assertEqual(members[0].name.rsplit('.',1)[0],members[1].name.rsplit('.',1)[0])

    def test_manifest_never_claims_readiness_for_empty_or_partial(self):
        for complete in (True,False):
            d=summarize([],BLOCK,complete=complete)
            self.assertFalse(d['ready_for_phase_1_2']);self.assertEqual(d['hours'],0)
            self.assertIn('Phase 1.2 ready: **false**',inventory_markdown(d))

    def test_manifest_exact_accepted_totals(self):
        reports=[dict(source='help/v1',bucket='phone_crowd',utterances=2,duration_s=3.5,excluded={'x':3},duplicates={'audio_sha256':2})]
        d=summarize(reports,BLOCK,complete=True)
        self.assertEqual(d['utterances'],2);self.assertEqual(d['hours'],3.5/3600)
        self.assertEqual(d['excluded'],{'x':3});self.assertEqual(d['duplicates'],{'audio_sha256':2})


if __name__=='__main__':unittest.main()
