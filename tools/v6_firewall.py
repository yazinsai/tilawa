"""Fail-closed clean-room provenance & holdout exclusion firewall for Tilawa v6.

Every v6 ingestion, alignment, teacher, student, verifier, calibration, and export job
MUST validate inputs through `V6Firewall`. Any missing blocklist, missing private split,
unapproved source/license, missing immutable revision, missing audio hash, blocked speaker,
or legacy carryover field (`ref_v3_ids`, `teacher_targets_v2`, `synthetic_edit`, etc.)
raises `FirewallError` immediately — NEVER fails open.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_v2_blocklist import (  # noqa: E402
    is_blocked_help_clip,
    is_blocked_help_speaker,
    is_blocked_qdat,
    is_blocked_reciter,
    is_blocked_tlog,
    is_forbidden_source,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BLOCKLIST_PATH = REPO_ROOT / "tools/bench_v2_blocklist.json"

APPROVED_LICENSES: frozenset[str] = frozenset({
    "mit",
    "apache-2.0",
    "cc-by-4.0",
    "cc0-1.0",
    "consented",
})

# Explicit allowlist of clean-room v6 training sources with verified licenses.
APPROVED_SOURCES: dict[str, dict[str, str]] = {
    "tarteel-ai/tlog": {"license": "cc-by-4.0", "role": "phone_crowd"},
    "obadx/muaalem-annotated-v3": {"license": "mit", "role": "clean_mushaf"},
    "zaibihassan/Quranic-Recitation-Data": {"license": "apache-2.0", "role": "clean_mushaf"},
    "rabah2026/Quran-Ayah-Corpus": {"license": "apache-2.0", "role": "clean_mushaf"},
    "fawazahmed0/quran-audio": {"license": "cc0-1.0", "role": "clean_mushaf"},
    "Salama1429/tarteel-ai-everyayah-Quran": {"license": "cc-by-4.0", "role": "clean_mushaf"},
    # Note: azizbekphd/ikhlas_recitations is intentionally HELD OUT of v6 training so it serves
    # as a conservative real-learner qalqalah/vowel diagnostic (v5 saw it, v6 never does).
    "sobolev210/quran-recitation-errors": {"license": "mit", "role": "phone_crowd"},
    "MBZUAI/ClArTTS": {"license": "cc-by-4.0", "role": "broad_arabic"},
    "MBZUAI/ArVoice": {"license": "cc-by-4.0", "role": "broad_arabic"},
    "help/v1": {"license": "consented", "role": "learner_real"},
    "help/v2": {"license": "consented", "role": "learner_real"},
    "field-dev-v2": {"license": "consented", "role": "learner_real"},
    "openslr-28-rirs": {"license": "apache-2.0", "role": "noise_rir"},
    "mit-ir-survey": {"license": "cc-by-4.0", "role": "noise_rir"},
    "musan-noise": {"license": "cc-by-4.0", "role": "noise_rir"},
    "obadx/freesound-commercial-50k-noise-only": {"license": "cc0-1.0", "role": "noise_rir"},
}

# Legacy fields that MUST NEVER enter v6 training inputs.
PROHIBITED_LEGACY_FIELDS: frozenset[str] = frozenset({
    "ref_v3_ids",
    "ref_v3_compact",
    "legacy_v2_targets",
    "legacy_v3_targets",
    "teacher_targets_v2",
    "teacher_targets_v3",
    "v3_reclaimed_member",
    "historical_student_clean",
    "synthetic_edit_mask",
    "e3pp_splice",
    "wsola_edit",
})

PROHIBITED_INVENTORIES: frozenset[str] = frozenset({
    "tilawa-atomic-v3",
    "tj3",
    "quran-lab",
})


class FirewallError(RuntimeError):
    """Raised whenever any clean-room provenance or holdout exclusion check fails."""


@dataclass
class PrivateHoldouts:
    eval_session_ids: frozenset[str] = field(default_factory=frozenset)
    eval_contributor_hashes: frozenset[str] = field(default_factory=frozenset)
    training_eligible_session_ids: frozenset[str] = field(default_factory=frozenset)
    blocked_audio_sha256: frozenset[str] = field(default_factory=frozenset)
    juz_speakers: frozenset[str] = field(default_factory=lambda: frozenset({"private-juz-1-13-speaker-01"}))


class V6Firewall:
    """Fail-closed gatekeeper for all Tilawa v6 data, training, and export pipelines."""

    def __init__(
        self,
        blocklist_path: Path = DEFAULT_BLOCKLIST_PATH,
        private_split_path: Path | None = None,
        holdout_hashes_path: Path | None = None,
        require_private_split: bool = True,
    ) -> None:
        if not blocklist_path.is_file():
            raise FirewallError(f"Fail-closed: missing public blocklist at {blocklist_path}")
        try:
            self.blocklist: dict[str, Any] = json.loads(blocklist_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise FirewallError(f"Fail-closed: unreadable blocklist {blocklist_path}: {exc}") from exc

        for req_key in ("namedReciters", "qdatBench", "goldPerV1", "helpV1Eval", "licenseFirewall"):
            if req_key not in self.blocklist:
                raise FirewallError(f"Fail-closed: blocklist missing required section {req_key!r}")

        qlab_reciters = (self.blocklist["namedReciters"].get("quranLabV1") or {}).get("reciters", [])
        if len(qlab_reciters) < 3:
            raise FirewallError("Fail-closed: blocklist missing required 3 external benchmark reciters")

        self.private = self._load_private(private_split_path, holdout_hashes_path, require_private_split)
        self._seen_audio_hashes: set[str] = set()

    @staticmethod
    def _load_private(
        private_split_path: Path | None,
        holdout_hashes_path: Path | None,
        require_private_split: bool,
    ) -> PrivateHoldouts:
        eval_sessions: set[str] = set()
        eval_contribs: set[str] = set()
        training_eligible: set[str] = set()
        blocked_hashes: set[str] = set()

        if require_private_split:
            if private_split_path is None or not private_split_path.is_file():
                raise FirewallError(
                    f"Fail-closed: private eval split manifest required for training (got {private_split_path})"
                )
            doc = json.loads(private_split_path.read_text(encoding="utf-8"))
            # Support both explicit eval lists and session-dict split files on tilawa-private-eval.
            if "frozen" in doc and doc.get("frozen") is not True:
                raise FirewallError(f"Fail-closed: private eval split {private_split_path} is not frozen")
            eval_sessions.update(str(s) for s in doc.get("evalSessionIds", []))
            eval_sessions.update(str(s) for s in doc.get("field-eval-v2", []))
            training_eligible.update(str(s) for s in doc.get("trainingEligibleSessionIds", []))
            if isinstance(doc.get("sessionIds"), dict):
                eval_sessions.update(str(s) for s in doc["sessionIds"].get("field-eval-v2", []))
            eval_contribs.update(str(c) for c in doc.get("evalContributorHashes", []))
            for ckey in ("contributors", "contributorHashes", "contributorIds"):
                cval = doc.get(ckey)
                if isinstance(cval, dict):
                    eval_contribs.update(str(c) for c in cval.get("field-eval-v2", []))
                elif isinstance(cval, list):
                    eval_contribs.update(str(c) for c in cval)
            for s in doc.get("eval", []):
                if isinstance(s, str):
                    eval_sessions.add(s)
                elif isinstance(s, dict):
                    if s.get("sessionId"):
                        eval_sessions.add(str(s["sessionId"]))
                    if s.get("id"):
                        eval_sessions.add(str(s["id"]))
                    for ck in ("contributorHash", "contributorId", "contributor"):
                        if s.get(ck):
                            eval_contribs.add(str(s[ck]))
            for sid, meta in (doc.get("sessions") or {}).items():
                if isinstance(meta, dict) and meta.get("split") in ("eval", "holdout", "field-eval-v2"):
                    eval_sessions.add(str(sid))
                    for ck in ("contributorHash", "contributorId", "contributor"):
                        if meta.get(ck):
                            eval_contribs.add(str(meta[ck]))
            if not eval_sessions and not eval_contribs:
                raise FirewallError(
                    f"Fail-closed: private eval split {private_split_path} contains zero eval exclusions"
                )

        if holdout_hashes_path is not None:
            if not holdout_hashes_path.is_file():
                raise FirewallError(f"Fail-closed: missing holdout hash manifest {holdout_hashes_path}")
            hdoc = json.loads(holdout_hashes_path.read_text(encoding="utf-8"))
            if isinstance(hdoc, list):
                blocked_hashes.update(str(x).lower() for x in hdoc)
            elif isinstance(hdoc, dict):
                for key in ("hashes", "sha256", "pcmSha256", "normalizedSha256"):
                    vals = hdoc.get(key)
                    if isinstance(vals, list):
                        blocked_hashes.update(str(x).lower() for x in vals)
                    elif isinstance(vals, dict):
                        blocked_hashes.update(str(k).lower() for k in vals.keys())

        return PrivateHoldouts(
            eval_session_ids=frozenset(eval_sessions),
            eval_contributor_hashes=frozenset(eval_contribs),
            training_eligible_session_ids=frozenset(training_eligible),
            blocked_audio_sha256=frozenset(blocked_hashes),
        )

    def check_source(self, source_id: str, license_id: str, revision: str) -> None:
        """Verify that a dataset source is explicitly approved, permissively licensed, and pinned."""
        if not source_id or not isinstance(source_id, str):
            raise FirewallError("Fail-closed: empty or invalid source_id")
        if is_forbidden_source(self.blocklist, source_id):
            raise FirewallError(f"Fail-closed: forbidden source {source_id!r}")
        if source_id not in APPROVED_SOURCES:
            raise FirewallError(f"Fail-closed: unapproved source {source_id!r} (not in v6 allowlist)")
        lic = (license_id or "").strip().lower()
        if lic not in APPROVED_LICENSES:
            raise FirewallError(f"Fail-closed: unapproved license {license_id!r} for source {source_id!r}")
        expected_lic = APPROVED_SOURCES[source_id]["license"]
        if lic != expected_lic:
            raise FirewallError(
                f"Fail-closed: license mismatch for {source_id!r}: got {lic!r}, expected {expected_lic!r}"
            )
        if not revision or not str(revision).strip():
            raise FirewallError(f"Fail-closed: missing immutable revision/manifest hash for {source_id!r}")

    def check_manifest_entry(self, entry: dict[str, Any], *, deduplicate_audio: bool = True) -> None:
        """Validate a single training utterance record fail-closed."""
        if not isinstance(entry, dict):
            raise FirewallError("Fail-closed: manifest entry must be a dict")

        # 1. Reject prohibited legacy carryovers.
        bad_fields = sorted(PROHIBITED_LEGACY_FIELDS.intersection(entry.keys()))
        if bad_fields:
            raise FirewallError(f"Fail-closed: entry contains prohibited legacy carryover field(s): {bad_fields}")
        inv = str(entry.get("inventory", "")).strip().lower()
        if inv in PROHIBITED_INVENTORIES:
            raise FirewallError(f"Fail-closed: entry references prohibited inventory {inv!r}")

        # 2. Required provenance fields.
        source_id = str(entry.get("source", "")).strip()
        license_id = str(entry.get("license", "")).strip()
        revision = str(entry.get("revision", "")).strip()
        self.check_source(source_id, license_id, revision)

        audio_sha = str(entry.get("audio_sha256", "")).strip().lower()
        if len(audio_sha) != 64 or any(c not in "0123456789abcdef" for c in audio_sha):
            raise FirewallError(f"Fail-closed: invalid or missing 64-hex audio_sha256 ({audio_sha!r})")

        raw_spk = entry.get("speaker_id")
        speaker_id = "" if raw_spk is None else str(raw_spk).strip()
        if not speaker_id or speaker_id.lower() in ("none", "null", "nan"):
            raise FirewallError("Fail-closed: missing or invalid speaker_id")

        # 3. Audio hash holdout & duplicate check (both normalized and original audio hashes).
        orig_sha = str(entry.get("original_audio_sha256") or "").strip().lower()
        for sha_val in (audio_sha, orig_sha):
            if not sha_val:
                continue
            if sha_val in self.private.blocked_audio_sha256:
                raise FirewallError(f"Fail-closed: audio_sha256 {sha_val[:12]} matches private holdout hash")
            if is_blocked_qdat(self.blocklist, pcm_sha256=sha_val):
                raise FirewallError(f"Fail-closed: audio_sha256 {sha_val[:12]} matches qdat_bench holdout")
        if deduplicate_audio and audio_sha in self._seen_audio_hashes:
            raise FirewallError(f"Fail-closed: duplicate audio_sha256 {audio_sha[:12]} in training manifest")

        # 4. Speaker / reciter / clip exclusions.
        if speaker_id in self.private.juz_speakers:
            raise FirewallError(f"Fail-closed: private Juz 1-13 holdout speaker {speaker_id!r}")
        contrib_hash = str(entry.get("contributor_hash") or "").strip()
        if speaker_id in self.private.eval_contributor_hashes or (
            contrib_hash and contrib_hash in self.private.eval_contributor_hashes
        ):
            raise FirewallError(f"Fail-closed: field-eval-v2 holdout contributor {speaker_id or contrib_hash!r}")
        session_id = str(entry.get("session_id") or "").strip()
        report_id = str(entry.get("report_id") or "").strip()
        for sid in (session_id, report_id):
            if sid and sid in self.private.eval_session_ids:
                raise FirewallError(f"Fail-closed: field-eval-v2 holdout session {sid!r}")

        # 4b. Fail-closed consent verification for all contributor-consented sources.
        if license_id.strip().lower() == "consented":
            consent = entry.get("consent")
            if not isinstance(consent, dict):
                raise FirewallError(f"Fail-closed: consented source {source_id!r} missing required consent record")
            if consent.get("send") is not True or consent.get("training") is not True:
                raise FirewallError(
                    f"Fail-closed: consented source {source_id!r} requires explicit send=True and training=True"
                )
            if not str(consent.get("policy") or "").strip() or not str(consent.get("version") or "").strip():
                raise FirewallError(
                    f"Fail-closed: consented source {source_id!r} missing consent policy or version"
                )
            if source_id in ("field-dev-v2", "help/v2"):
                ident = report_id or session_id
                if not ident:
                    raise FirewallError(f"Fail-closed: {source_id!r} entry missing required report_id/session_id")
                if not contrib_hash:
                    raise FirewallError(f"Fail-closed: {source_id!r} entry missing required contributor_hash")
                if source_id == "field-dev-v2":
                    if not self.private.training_eligible_session_ids:
                        raise FirewallError(
                            "Fail-closed: private split missing trainingEligibleSessionIds for field-dev-v2 admission"
                        )
                    if (
                        ident not in self.private.training_eligible_session_ids
                        and session_id not in self.private.training_eligible_session_ids
                    ):
                        raise FirewallError(
                            f"Fail-closed: field-dev-v2 entry {ident!r} is not in trainingEligibleSessionIds"
                        )

        raw_rec = entry.get("reciter_id")
        rec_id_str = speaker_id if (raw_rec is None or str(raw_rec).strip().lower() in ("", "none", "null")) else str(raw_rec).strip()
        reciter_hit = is_blocked_reciter(
            self.blocklist,
            name_en=str(entry.get("reciter_name_en") or ""),
            name_ar=str(entry.get("reciter_name_ar") or ""),
            reciter_id=rec_id_str,
        )
        if reciter_hit is not None:
            raise FirewallError(f"Fail-closed: blocked holdout reciter ({reciter_hit['match']})")

        if source_id == "tarteel-ai/tlog":
            shard = "" if entry.get("tlog_shard") is None else str(entry.get("tlog_shard")).strip()
            row = entry.get("tlog_row")
            has_tlog_pos = bool(shard) and row is not None
            has_valid_orig_sha = len(orig_sha) == 64 and all(c in "0123456789abcdef" for c in orig_sha)
            if not has_tlog_pos and not has_valid_orig_sha:
                raise FirewallError("Fail-closed: tarteel-ai/tlog entry missing both (tlog_shard, tlog_row) and 64-hex original_audio_sha256")
            if has_tlog_pos and is_blocked_tlog(self.blocklist, shard, int(row)):
                raise FirewallError(f"Fail-closed: gold-per-v1 holdout tlog clip {shard}:{row}")

        if source_id == "help/v1":
            clip_id = "" if entry.get("clip_id") is None else str(entry.get("clip_id")).strip()
            if not clip_id:
                raise FirewallError("Fail-closed: help/v1 entry missing required clip_id identity")
            gold_help_spks = set(self.blocklist.get("goldPerV1", {}).get("helpSpeakersInGold") or [])
            if (
                is_blocked_help_speaker(self.blocklist, speaker_id)
                or speaker_id in gold_help_spks
                or is_blocked_help_clip(self.blocklist, clip_id)
            ):
                raise FirewallError(f"Fail-closed: help/v1 eval or gold holdout clip/speaker {speaker_id}/{clip_id}")

        if source_id == "obadx/qdat" or "qdat" in source_id.lower():
            raise FirewallError("Fail-closed: obadx/qdat shares 159/161 speakers with qdat_bench and is blocked")

        if deduplicate_audio:
            self._seen_audio_hashes.add(audio_sha)

    def check_export_metadata(self, metadata: dict[str, Any]) -> None:
        """Verify exported model manifest provenance fail-closed."""
        inv = str(metadata.get("inventory", "")).strip()
        if not inv or inv.lower() in PROHIBITED_INVENTORIES:
            raise FirewallError(f"Fail-closed: invalid or prohibited export inventory {inv!r}")
        sources = metadata.get("trainingSources")
        if not isinstance(sources, list) or not sources:
            raise FirewallError("Fail-closed: export manifest missing non-empty trainingSources")
        for s in sources:
            if not isinstance(s, dict):
                raise FirewallError("Fail-closed: malformed trainingSources item")
            sid = str(s.get("id", ""))
            lic = str(s.get("license", ""))
            # Historical Salama1429 exports recorded HF YAML "mit" before README "cc-by-4.0" reconciliation.
            if sid == "Salama1429/tarteel-ai-everyayah-Quran" and lic.strip().lower() == "mit":
                lic = "cc-by-4.0"
            self.check_source(
                sid,
                lic,
                str(s.get("manifestSha256", "")),
            )
