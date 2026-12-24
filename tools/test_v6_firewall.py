"""Unit tests (including negative fail-closed tests) for `tools/v6_firewall.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v6_firewall import FirewallError, V6Firewall  # noqa: E402


def _make_private_split(tmp_path: Path) -> Path:
    p = tmp_path / "help-v2-split.json"
    p.write_text(
        json.dumps({
            "evalSessionIds": ["sess-eval-001"],
            "evalContributorHashes": ["contrib-eval-aaa"],
            "trainingEligibleSessionIds": ["report-dev-ok-001"],
        }),
        encoding="utf-8",
    )
    return p


def _valid_entry(**overrides):
    base = {
        "source": "zaibihassan/Quranic-Recitation-Data",
        "license": "apache-2.0",
        "revision": "38cd909a",
        "audio_sha256": "a" * 64,
        "speaker_id": "reciter-clean-001",
        "reciter_name_en": "Mahmoud Khalil Al-Husary",
        "inventory": "tilawa-hafs-v6-45",
    }
    base.update(overrides)
    return base


def test_fail_closed_on_missing_blocklist(tmp_path: Path):
    with pytest.raises(FirewallError, match="missing public blocklist"):
        V6Firewall(blocklist_path=tmp_path / "does-not-exist.json", private_split_path=_make_private_split(tmp_path))


def test_fail_closed_on_missing_private_split(tmp_path: Path):
    with pytest.raises(FirewallError, match="private eval split manifest required"):
        V6Firewall(private_split_path=tmp_path / "missing-private.json", require_private_split=True)


def test_fail_closed_on_empty_private_split(tmp_path: Path):
    p = tmp_path / "empty-split.json"
    p.write_text(json.dumps({"evalSessionIds": [], "evalContributorHashes": []}), encoding="utf-8")
    with pytest.raises(FirewallError, match="zero eval exclusions"):
        V6Firewall(private_split_path=p, require_private_split=True)


def test_valid_entry_passes_and_duplicate_audio_fails(tmp_path: Path):
    fw = V6Firewall(private_split_path=_make_private_split(tmp_path))
    fw.check_manifest_entry(_valid_entry())
    with pytest.raises(FirewallError, match="duplicate audio_sha256"):
        fw.check_manifest_entry(_valid_entry())


@pytest.mark.parametrize(
    "bad_source,bad_lic",
    [
        ("Quran-Lab/tajweedformer-v4", "npl-1.3"),
        ("Muno459/quran-phonetics", "mit"),
        ("QUD-Technologies/quranic-universal-ayahs", "cc-by-4.0"),
        ("IqraEval/QuranMB.v2", "cc-by-nc-4.0"),
        ("Salama1429/tarteel-ai-everyayah-Quran", "mit"),  # README specifies cc-by-4.0
        ("unknown/random-dataset", "mit"),
        ("zaibihassan/Quranic-Recitation-Data", "unknown-license"),
        ("zaibihassan/Quranic-Recitation-Data", "mit"),  # license mismatch (actually apache-2.0)
    ],
)
def test_unapproved_or_forbidden_sources_rejected(tmp_path: Path, bad_source: str, bad_lic: str):
    fw = V6Firewall(private_split_path=_make_private_split(tmp_path))
    with pytest.raises(FirewallError):
        fw.check_manifest_entry(_valid_entry(source=bad_source, license=bad_lic))


def test_missing_revision_or_audio_hash_rejected(tmp_path: Path):
    fw = V6Firewall(private_split_path=_make_private_split(tmp_path))
    with pytest.raises(FirewallError, match="missing immutable revision"):
        fw.check_manifest_entry(_valid_entry(revision=""))
    with pytest.raises(FirewallError, match="audio_sha256"):
        fw.check_manifest_entry(_valid_entry(audio_sha256="short"))


@pytest.mark.parametrize(
    "name_en",
    [
        "Sahl Yassin",
        "Sahl Yaseen",  # renamed / spelling variant
        "Akram Al-Alaqimy",
        "Abdulmohsen Al-Qasim",
        "Ibrahim Al-Asiri",  # lab exam reciter
        "Fatih Seferagic",   # zaibihassan holdout reciter
    ],
)
def test_blocked_and_renamed_reciters_rejected(tmp_path: Path, name_en: str):
    fw = V6Firewall(private_split_path=_make_private_split(tmp_path))
    with pytest.raises(FirewallError, match="blocked holdout reciter"):
        fw.check_manifest_entry(_valid_entry(reciter_name_en=name_en))


def test_private_eval_session_contributor_and_juz_rejected(tmp_path: Path):
    fw = V6Firewall(private_split_path=_make_private_split(tmp_path))
    with pytest.raises(FirewallError, match="field-eval-v2 holdout session"):
        fw.check_manifest_entry(_valid_entry(source="field-dev-v2", license="consented", session_id="sess-eval-001"))
    with pytest.raises(FirewallError, match="field-eval-v2 holdout contributor"):
        fw.check_manifest_entry(_valid_entry(source="field-dev-v2", license="consented", speaker_id="contrib-eval-aaa"))
    with pytest.raises(FirewallError, match="Juz 1-13"):
        fw.check_manifest_entry(_valid_entry(speaker_id="private-juz-1-13-speaker-01"))


@pytest.mark.parametrize(
    "legacy_key",
    ["ref_v3_ids", "teacher_targets_v2", "v3_reclaimed_member", "historical_student_clean", "synthetic_edit_mask", "wsola_edit"],
)
def test_prohibited_legacy_carryover_fields_rejected(tmp_path: Path, legacy_key: str):
    fw = V6Firewall(private_split_path=_make_private_split(tmp_path))
    with pytest.raises(FirewallError, match="prohibited legacy carryover"):
        fw.check_manifest_entry(_valid_entry(**{legacy_key: [1, 2, 3]}))


def test_consented_sources_fail_closed_without_affirmative_consent(tmp_path: Path):
    fw = V6Firewall(private_split_path=_make_private_split(tmp_path))
    valid_consent = {"send": True, "training": True, "policy": "tilawa-help-report", "version": "2026-11-report-1"}

    # Missing consent record -> rejected
    with pytest.raises(FirewallError, match="missing required consent record"):
        fw.check_manifest_entry(
            _valid_entry(source="field-dev-v2", license="consented", report_id="report-dev-ok-001", contributor_hash="c-ok")
        )
    # training=False -> rejected
    with pytest.raises(FirewallError, match="training=True"):
        fw.check_manifest_entry(
            _valid_entry(
                source="field-dev-v2",
                license="consented",
                report_id="report-dev-ok-001",
                contributor_hash="c-ok",
                consent={**valid_consent, "training": False},
            )
        )
    # Missing session/report id -> rejected
    with pytest.raises(FirewallError, match="missing required report_id/session_id"):
        fw.check_manifest_entry(
            _valid_entry(source="field-dev-v2", license="consented", contributor_hash="c-ok", consent=valid_consent)
        )
    # Not in trainingEligibleSessionIds -> rejected (blocks the 8 non-opted-in field-dev-v2 sessions)
    with pytest.raises(FirewallError, match="not in trainingEligibleSessionIds"):
        fw.check_manifest_entry(
            _valid_entry(
                source="field-dev-v2",
                license="consented",
                report_id="report-dev-not-eligible",
                contributor_hash="c-ok",
                consent=valid_consent,
            )
        )
    # Eval contributor submitting a new help/v2 report -> rejected
    with pytest.raises(FirewallError, match="field-eval-v2 holdout contributor"):
        fw.check_manifest_entry(
            _valid_entry(
                source="help/v2",
                license="consented",
                report_id="report-new-002",
                contributor_hash="contrib-eval-aaa",
                consent=valid_consent,
            )
        )
    # Valid consented field-dev-v2 and help/v2 entries -> accepted
    fw.check_manifest_entry(
        _valid_entry(
            source="field-dev-v2",
            license="consented",
            report_id="report-dev-ok-001",
            contributor_hash="c-ok-1",
            consent=valid_consent,
            audio_sha256="c" * 64,
        )
    )
    fw.check_manifest_entry(
        _valid_entry(
            source="help/v2",
            license="consented",
            report_id="report-new-003",
            contributor_hash="c-ok-2",
            consent=valid_consent,
            audio_sha256="d" * 64,
        )
    )


def test_help_v1_gold_speakers_blocked(tmp_path: Path):
    fw = V6Firewall(private_split_path=_make_private_split(tmp_path))
    eval_spks = set(fw.blocklist["helpV1Eval"]["speakersAll"])
    gold_only_spks = [s for s in fw.blocklist["goldPerV1"]["helpSpeakersInGold"] if s not in eval_spks]
    assert gold_only_spks, "Expected at least one gold-only speaker not in helpV1Eval.speakersAll"
    gold_spk = gold_only_spks[0]
    valid_consent = {"send": True, "training": True, "policy": "help-v1-cc-by-4.0", "version": "2026-09-30"}
    with pytest.raises(FirewallError, match="eval or gold holdout"):
        fw.check_manifest_entry(
            _valid_entry(
                source="help/v1",
                license="consented",
                clip_id="some-non-gold-clip",
                speaker_id=gold_spk,
                consent=valid_consent,
            )
        )


def test_prohibited_inventory_and_export_metadata_checks(tmp_path: Path):
    fw = V6Firewall(private_split_path=_make_private_split(tmp_path))
    with pytest.raises(FirewallError, match="prohibited inventory"):
        fw.check_manifest_entry(_valid_entry(inventory="tilawa-atomic-v3"))
    with pytest.raises(FirewallError, match="prohibited export inventory"):
        fw.check_export_metadata({"inventory": "tilawa-atomic-v3", "trainingSources": []})
    with pytest.raises(FirewallError, match="missing non-empty trainingSources"):
        fw.check_export_metadata({"inventory": "tilawa-hafs-v6-45", "trainingSources": []})
    fw.check_export_metadata({
        "inventory": "tilawa-hafs-v6-45",
        "trainingSources": [
            {"id": "zaibihassan/Quranic-Recitation-Data", "license": "apache-2.0", "manifestSha256": "b" * 64}
        ],
    })
