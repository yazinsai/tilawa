"""Development replay must reject split contamination before opening any holdout audio/report."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "modal"), str(ROOT / "tools")]
import v2_phase4_calibrate as cal


def fixture(root):
    base = root / "help-v2"
    base.mkdir()
    (root / "splits").mkdir()
    audio = b"synthetic dev audio"
    (base / "dev.wav").write_bytes(audio)
    sha = hashlib.sha256(audio).hexdigest()
    report = {"schema": "tilawa.report/1", "consent": {"send": True},
              "audio": {"sha256": sha, "startMs": 12}, "session": {"mode": "free"}}
    (base / "dev.json").write_text(json.dumps(report))
    dev = {"id": "dev", "split": "field-dev-v2", "audio": "dev.wav", "report": "dev.json",
           "sha256": sha, "durationS": 1, "mode": "free"}
    held = {"id": "held", "split": "field-eval-v2", "audio": "MUST-NOT-OPEN.wav", "report": "MUST-NOT-OPEN.json"}
    doc = {"sourceFingerprint": "frozen", "sessions": [dev, held]}
    split = {"frozen": True, "sourceFingerprint": "frozen", "field-dev-v2": ["dev"], "field-eval-v2": ["held"]}
    (base / "manifest.json").write_text(json.dumps(doc))
    (root / "splits/help-v2-split.json").write_text(json.dumps(split))
    return doc, split


def test_dev_only_never_opens_holdout_files(tmp_path):
    fixture(tmp_path)
    jobs = cal.field_dev_jobs(tmp_path)
    assert [j["id"] for j in jobs] == ["dev"]
    assert jobs[0]["clockOffsetMs"] == 12
    assert cal.DEV_SUITES == ("lab-practice", "field-dev-v2", "help-train")


@pytest.mark.parametrize("contamination", ["overlap", "relabel", "unfrozen"])
def test_contamination_fails_before_reading_data(tmp_path, contamination):
    doc, split = fixture(tmp_path)
    (tmp_path / "help-v2/dev.wav").unlink()
    if contamination == "overlap":
        split["field-eval-v2"].append("dev")
    elif contamination == "relabel":
        doc["sessions"][1]["split"] = "field-dev-v2"
    else:
        split["frozen"] = False
    (tmp_path / "help-v2/manifest.json").write_text(json.dumps(doc))
    (tmp_path / "splits/help-v2-split.json").write_text(json.dumps(split))
    with pytest.raises(ValueError):
        cal.field_dev_jobs(tmp_path)
