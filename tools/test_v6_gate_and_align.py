"""Unit tests for clean-room CTC alignment, sequence NLL, hold projection, and Neyman-Pearson gate calibration."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v6_calibrate_gate import fit_class_gate
from v6_ctc_align import ctc_forced_align, ctc_greedy_decode, ctc_sequence_nll, project_holds_to_20ms


def test_ctc_align_and_sequence_nll():
    # Construct a crisp 10-frame sequence emitting tokens [3, 7, 12]
    V = 20
    lp = np.full((10, V), -10.0, dtype=np.float32)
    lp[:, 0] = -0.05  # blank default
    for t, tok in ((1, 3), (2, 3), (5, 7), (8, 12)):
        lp[t, :] = -10.0
        lp[t, tok] = -0.02
    assert ctc_greedy_decode(lp) == [3, 7, 12]
    spans = ctc_forced_align(lp, [3, 7, 12])
    assert spans is not None and len(spans) == 3
    assert spans[0][0] <= 1 <= spans[0][1]
    assert spans[1] == (5, 5)
    assert spans[2] == (8, 8)
    nll_true = ctc_sequence_nll(lp, [3, 7, 12])
    nll_wrong = ctc_sequence_nll(lp, [3, 9, 12])
    assert nll_true < nll_wrong - 5.0

    # Project overlapping gem+nasal holds on token 1 (index 1)
    holds = project_holds_to_20ms([3, 7, 12], [0, 1, 0], [0, 1, 0], [0, 0, 1], t_20=10, spans_20=spans)
    assert holds[5, 0] == 1.0 and holds[5, 1] == 1.0  # simultaneous gem + nasal!
    assert holds[8, 2] == 1.0


def test_neyman_pearson_gate_calibrator_respects_fw_budget():
    rng = np.random.default_rng(7)
    rows = []
    # 400 clean negative examples over 10 clean minutes (budget 0.5 FW / 5 min => <= 1 FW!)
    for _ in range(400):
        rows.append({
            "label": 0,
            "verifierLlr": float(rng.normal(-3.0, 1.5)),
            "streamLlr": float(rng.normal(-2.0, 1.0)),
            "holdDurationRatio": 1.0,
            "holdPeakProb": 0.9,
            "vadRecitationProb": 0.95,
            "vadNonSpeechProb": 0.02,
            "signalQuality": 0.85,
            "verifierEditRatio": 0.05,
            "declaredMode": True,
        })
    # 50 true error examples
    for _ in range(50):
        rows.append({
            "label": 1,
            "verifierLlr": float(rng.normal(6.5, 1.5)),
            "streamLlr": float(rng.normal(3.0, 1.0)),
            "holdDurationRatio": 1.0,
            "holdPeakProb": 0.9,
            "vadRecitationProb": 0.95,
            "vadNonSpeechProb": 0.02,
            "signalQuality": 0.85,
            "verifierEditRatio": 0.65,
            "declaredMode": True,
        })
    fit = fit_class_gate(rows, clean_minutes=10.0, max_fw_per_5min=0.5)
    assert fit["_fit_summary"]["fw"] <= 1
    assert fit["_fit_summary"]["fw_per_5min"] <= 0.5 + 1e-6
    assert fit["_fit_summary"]["recall"] >= 0.90
