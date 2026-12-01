# V2 corpus inventory

**Bulk ingestion is running.** The counts below are the verified, incomplete pilot generation; they are not the final corpus. The authorized bulk run includes all 743 TLOG shards and the CC0 Common Voice18 Arabic mirror.

Bulk run: https://modal.com/apps/amal-invest/main/ap-2BgZJE2N6TAwCq6lfbqyal

The pilot predates the explicit TLOG gate approval and the final private-volume path fix. Its skipped-source and failed-job statuses are historical. The bulk run will replace this inventory after final packing.

Volume: `tilawa-v2-data`; schema: `tilawa-corpus-v2/1`.

Actual stored corpus: **24.342337 hours / 8,244 utterances**.
Phase 1.2 ready: **false**.

| Source | Bucket | Hours | Utterances | Status |
|---|---|---:|---:|---|
| tarteel-ai/tlog | phone_crowd | 0.000000 | 0 | gated dataset: auto |
| help/v1 | phone_crowd | 1.404527 | 477 | ingested |
| field-dev-v2 | phone_crowd | 0.000000 | 0 | ValueError in private adapter |
| sobolev210/quran-recitation-errors | phone_crowd | 0.779373 | 459 | ingested |
| azizbekphd/ikhlas_recitations | phone_crowd | 1.290379 | 1,498 | ingested |
| obadx/qdat | phone_crowd | 0.000000 | 0 | ingested |
| obadx/muaalem-annotated-v3 | clean_mushaf | 3.890900 | 1,295 | ingested |
| zaibihassan/Quranic-Recitation-Data | clean_mushaf | 0.635610 | 110 | ingested |
| rabah2026/Quran-Ayah-Corpus | clean_mushaf | 0.000000 | 0 | incomplete |
| fawazahmed0/quran-audio | clean_mushaf | 0.000000 | 0 | incomplete |
| Salama1429/tarteel-ai-everyayah-Quran | clean_mushaf | 8.195594 | 1,379 | ingested |
| mozilla-foundation/common_voice_18_0 | broad_arabic | 0.000000 | 0 | license/availability check failed: RepositoryNotFoundError: 404 Client Error. (Request ID: Root=1-6b059e53-787cdfce149016eb7726945c;acec91fa-eb0e-48ee-9741-2c40c847c092)

Repository Not Found for url: https://huggingface.co/api/datasets/moz |
| MohamedRashad/common-voice-18-arabic | broad_arabic | 0.000000 | 0 | missing or non-permissive license metadata: ['cc'] |
| google/fleurs | broad_arabic | 6.049357 | 2,105 | ingested |
| MohamedRashad/fleurs-ar-eg | broad_arabic | 0.000000 | 0 | missing or non-permissive license metadata: ['cc'] |
| MBZUAI/ClArTTS | broad_arabic | 0.436356 | 366 | ingested |
| MBZUAI/ArVoice | broad_arabic | 1.660241 | 555 | ingested |

Readiness: source processing incomplete; corpus below 5000 hour target

Counts above reflect actual accepted audio, after exclusions and global deduplication. The public inventory contains no session identifiers, contributor identifiers, audio, or private transcripts.

Full aggregate provenance, exclusions and duplicate counts are in `tilawa-v2-data:/manifests/corpus-v2.json`.

## Schema and processing

Audio is 16 kHz mono PCM16 FLAC. WebDataset shards pair `<uid>.flac` and `<uid>.json` under `/shards/<bucket>/<source>/shard-NNNN.tar`; `/shards` points to an immutable generation. Consumers must use the shard paths and hashes in `/manifests/corpus-v2.json`.

Each record carries source/license and speaker/reciter identity, ayah bounds, duration and decoded PCM hash,38-token atomic targets, per-token auxiliary targets, pausal status, aligned word cuts, PER/length quality measures, and a resegmentation flag. Unknown acoustic auxiliary targets are null and must be masked. Canonical word coordinates support deduplication of complete and partial ayahs across sources; overlapping utterances retain only novel aligned word runs.

Named sources are checked against the frozen blocklist before downloading or decoding audio. All191 TLOG gold rows, 30 legacy help eval speakers, 413 eval clips,23 additional train gold clips and 159 qdat speaker prefixes are excluded. A separate exclusion-only normalization pass accounts for all 159 original qdat holdout rows and 158 unique PCM digests, avoiding dependence on legacy WAV headers. No held-out audio from that pass enters a shard or alignment model.

TLOG's approved CC-BY-4.0 revision is checked with the owner's accepted HF token. Every other gated source is skipped. Common Voice's pinned README explicitly declares CC0 and unchanged original Mozilla audio/text; its generic frontmatter `cc` is retained separately in provenance. The six firewall source patterns and all 47 named reciters remain blocked. Legacy `kids_v2`, QASR and SADA caches are never read.

Private field data requires membership in the frozen 76-report training allowlist, explicit training consent, a dev assignment, a matching manifest fingerprint and matching audio bytes. Other private reports and the continuous Juz evaluation recordings are excluded.

Studio targets come from the clean-room `ref-v3` reference and MIT `quran-transcript`, with a pinned MIT Muaalem acoustic aligner. Studio acceptance requires atomic PER ≤5% and length ratio 0.90–1.10. CTC word cuts preserve 100–300ms of real edge context. Clean TLOG clips may receive verified canonical word alignment; other crowd/learner/broad Arabic clips retain acoustic pseudo-labels. Long inputs use non-overlapping pause cuts and retain the complete source before optional aligned speech trimming.

Run discovery with `modal run modal/v2_corpus_ingest.py --stage discover`, then ingestion with `--stage ingest --limit 0`. Eight L4/A10G/A100-40GB workers share a 12-hour admission deadline and at most two hours of in-flight drain. All heavy processing and audio downloads remain on Modal.

Validation: 32 new deterministic ingestion tests plus 20 existing Phase 0 tests pass locally. The pilot pack verified each emitted FLAC's sample rate, channel count, exact duration and PCM hash. Phase 1.2 readiness remains false until the full corpus passes final packing and reaches the configured 5,000-hour target.
