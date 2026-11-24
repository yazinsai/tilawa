"""Deterministic clean-room ingestion regression tests; no network or audio inputs."""
import copy
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from bench_v2_blocklist import load_blocklist
from v2_corpus_manifest import (AUX,SOURCES,Reference,ExclusionPolicy,license_decision,
    validate_record,ctc_align,pause_segments,Deduplicator,ShardWriter,summarize,
    inventory_markdown,canonical_reciter,atomic_hypothesis,pcm_sha256,pcm16,crop_word_run,configure_reciters)

ROOT=Path(__file__).resolve().parent.parent
BLOCK=load_blocklist()
REF=Reference(json.loads((ROOT/'packages/core/assets/ref-v3.json').read_text()))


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
