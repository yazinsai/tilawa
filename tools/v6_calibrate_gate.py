"""Clean-room Neyman-Pearson L2-regularized logistic calibrator for `packages/core/src/v6-gate.ts`.

Provenance (`V6-012` in `.scratch/v6/provenance.md`):
- Fits L2-regularized logistic weights per error class on contributor-disjoint calibration splits.
- Selects `confirmThreshold` via exact Neyman-Pearson sweep to maximize mistake recall subject to
  `FW / clean_5min <= target_fw_per_5min` (v5's clean false-warning budget).
- Outputs a `V6GateConfig` JSON directly loadable by `packages/core/src/v6-gate.ts`.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize


FEATURE_NAMES = (
    "verifierLlr",
    "streamLlr",
    "holdDurationDeficit",
    "holdAbsence",
    "vadRecitationProb",
    "vadNonSpeechProb",
    "signalQuality",
    "verifierEditRatio",
    "declaredMode",
    "errorHypEditRatio",
    "flankFitRatio",
    "llrPerPhoneme",
)


def _featurize(rows: list[dict[str, Any]], max_verifier_llr: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    X = np.zeros((len(rows), len(FEATURE_NAMES)), dtype=np.float64)
    y = np.zeros(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        f = r.get("features") if isinstance(r.get("features"), dict) else r
        X[i, 0] = float(np.clip(float(f.get("verifierLlr", 0.0)), -20.0, float(max_verifier_llr)))
        X[i, 1] = float(f.get("streamLlr", 0.0))
        X[i, 2] = max(0.0, 1.0 - float(f.get("holdDurationRatio", 1.0)))
        X[i, 3] = float(np.clip(1.0 - float(f.get("holdPeakProb", 1.0)), 0.0, 1.0))
        X[i, 4] = float(f.get("vadRecitationProb", 1.0))
        X[i, 5] = float(f.get("vadNonSpeechProb", 0.0))
        X[i, 6] = float(f.get("signalQuality", 1.0))
        X[i, 7] = float(np.clip(float(f.get("verifierEditRatio", 0.0)), 0.0, 2.0))
        X[i, 8] = 1.0 if f.get("declaredMode") else 0.0
        X[i, 9] = float(np.clip(float(f.get("errorHypEditRatio", 0.0)), 0.0, 2.0))
        X[i, 10] = float(np.clip(float(f.get("flankFitRatio", 1.0)), 0.0, 1.0))
        X[i, 11] = float(np.clip(float(f.get("llrPerPhoneme", 0.0)), -10.0, 15.0))
        y[i] = 1.0 if r.get("label") else 0.0
    return X, y


def _physical_bounds(error_class: str = "") -> list[tuple[float | None, float | None]]:
    """Sign-constrained L-BFGS-B bounds: bias unconstrained, acoustic/hold/quality weights physically monotonic."""
    vad_rec_bounds: tuple[float | None, float | None] = (
        (-4.0, 0.0) if error_class == "omitted_word" else (0.0, 4.0)
    )
    if error_class in ("short_vowel", "makharij", "long_vowel", "tafkheem", "qalqalah"):
        er_bounds: tuple[float | None, float | None] = (-10.0, 0.0)
    elif error_class == "madd_natural":
        er_bounds = (-4.0, 4.0)
    else:
        er_bounds = (0.0, 8.0)
    return [
        (None, None),   # bias
        (0.0, 4.0),     # wVerifierLlr >= 0
        (0.0, 4.0),     # wStreamLlr >= 0
        (0.0, 8.0),     # wHoldDurationDeficit >= 0
        (0.0, 8.0),     # wHoldAbsence >= 0
        vad_rec_bounds, # wVadRecitation (negative for omitted_word, non-negative otherwise)
        (-8.0, 0.0),    # wVadNonSpeech <= 0
        (0.0, 6.0),     # wSignalQuality >= 0
        er_bounds,      # wVerifierEditRatio (negative for isolated phoneme pron, positive for wrong_word)
        (0.0, 3.0),     # wDeclaredBonus >= 0
        (-12.0, 0.0),   # wErrorHypEditRatio <= 0
        (0.0, 8.0),     # wFlankFitRatio >= 0
        (0.0, 6.0),     # wLlrPerPhoneme >= 0
    ]


def score_params(params: dict[str, Any], X: np.ndarray) -> np.ndarray:
    w = np.array([
        params["wVerifierLlr"],
        params["wStreamLlr"],
        params["wHoldDurationDeficit"],
        params["wHoldAbsence"],
        params["wVadRecitation"],
        params["wVadNonSpeech"],
        params["wSignalQuality"],
        params["wVerifierEditRatio"],
        params["wDeclaredBonus"],
        params.get("wErrorHypEditRatio", 0.0),
        params.get("wFlankFitRatio", 0.0),
        params.get("wLlrPerPhoneme", 0.0),
    ], dtype=np.float64)
    z = np.clip(X @ w + float(params["bias"]), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_class_gate(
    rows: list[dict[str, Any]],
    *,
    clean_minutes: float,
    max_fw_per_5min: float,
    l2_reg: float = 1.0,
    min_signal_quality: float = 0.25,
    sign_constrained: bool = False,
    error_class: str = "",
    max_fw_count_override: int | None = None,
    budget_neg_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit L2 logistic weights + Neyman-Pearson confirm threshold for one error class."""
    X, y = _featurize(rows)
    n, d = X.shape
    if n == 0 or y.sum() == 0 or y.sum() == n:
        raise ValueError("Calibration split must contain both positive (mistake) and negative (clean) examples")

    # Class-balanced weighting so rare mistakes aren't drowned out by abundant clean words.
    pos_w = (n - y.sum()) / max(1.0, y.sum())
    w_sample = np.where(y > 0.5, min(pos_w, 20.0), 1.0)

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b = params[0]
        w = params[1:]
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Weighted BCE + L2 on weights only
        bce = -(w_sample * (y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))).mean()
        reg = 0.5 * l2_reg * float(np.sum(w * w)) / n
        diff = w_sample * (p - y) / n
        gb = float(np.sum(diff))
        gw = X.T @ diff + (l2_reg / n) * w
        return float(bce + reg), np.concatenate([[gb], gw])

    init = np.zeros(d + 1, dtype=np.float64)
    bounds = _physical_bounds(error_class) if sign_constrained else None
    res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", bounds=bounds)
    b = float(res.x[0])
    w = res.x[1:]
    probs = 1.0 / (1.0 + np.exp(-np.clip(X @ w + b, -30.0, 30.0)))
    sig_q = X[:, 6]

    # Exact Neyman-Pearson threshold sweep: pick lowest confirmThreshold whose FW <= budget
    max_fw_count = (
        int(max_fw_count_override)
        if max_fw_count_override is not None
        else math.floor(max_fw_per_5min * (clean_minutes / 5.0) + 1e-9)
    )
    neg_sel = (y < 0.5) & (sig_q >= min_signal_quality)
    if budget_neg_mask is not None:
        neg_sel = neg_sel & budget_neg_mask
    neg_probs = sorted(probs[neg_sel], reverse=True)
    if max_fw_count >= len(neg_probs):
        pos_probs = probs[y > 0.5]
        confirm_thr = min(0.5, max(0.05, float(pos_probs.min()) - 1e-4)) if len(pos_probs) else 0.5
    elif max_fw_count <= 0:
        confirm_thr = min(0.9999, float(neg_probs[0]) + 1e-4)
    else:
        confirm_thr = min(0.9999, float(neg_probs[max_fw_count]) + 1e-4)

    pos_mask = y > 0.5
    caught = int(np.sum((probs >= confirm_thr) & (sig_q >= min_signal_quality) & pos_mask))
    fw = int(np.sum((probs >= confirm_thr) & (sig_q >= min_signal_quality) & neg_sel))

    return {
        "bias": round(b, 5),
        "wVerifierLlr": round(float(w[0]), 5),
        "wStreamLlr": round(float(w[1]), 5),
        "wHoldDurationDeficit": round(float(w[2]), 5),
        "wHoldAbsence": round(float(w[3]), 5),
        "wVadRecitation": round(float(w[4]), 5),
        "wVadNonSpeech": round(float(w[5]), 5),
        "wSignalQuality": round(float(w[6]), 5),
        "wVerifierEditRatio": round(float(w[7]), 5),
        "wDeclaredBonus": round(float(w[8]), 5),
        "wErrorHypEditRatio": round(float(w[9]), 5),
        "wFlankFitRatio": round(float(w[10]), 5),
        "wLlrPerPhoneme": round(float(w[11]), 5),
        "confirmThreshold": round(confirm_thr, 5),
        "uncertainThreshold": round(max(0.25, confirm_thr * 0.55) if confirm_thr > 0.25 else confirm_thr * 0.55, 5),
        "minSignalQuality": min_signal_quality,
        "_fit_summary": {
            "n_pos": int(pos_mask.sum()),
            "n_neg": int(neg_sel.sum()),
            "caught": caught,
            "recall": round(caught / max(1, int(pos_mask.sum())), 4),
            "fw": fw,
            "fw_per_5min": round(fw * 5.0 / max(1e-6, clean_minutes), 4),
        },
    }


def _speaker_folds(rows: list[dict[str, Any]], k: int = 5, speaker_to_fold: dict[str, int] | None = None) -> list[int]:
    """Deterministic round-robin assignment of unique speakers into K disjoint folds."""
    if speaker_to_fold is not None:
        return [speaker_to_fold.get(str(r.get("speaker") or "unknown"), 0) for r in rows]
    speakers = sorted({str(r.get("speaker") or "unknown") for r in rows})
    spk_to_fold = {s: i % k for i, s in enumerate(speakers)}
    return [spk_to_fold[str(r.get("speaker") or "unknown")] for r in rows]


def compute_rescue_reachability(params: dict[str, Any], error_class: str) -> dict[str, Any]:
    """Compute max reachable probability on rescue rows (`streamLlr == 0`) under feature clipping bounds."""
    w_vad_rec = float(params["wVadRecitation"])
    best_vad_rec = 0.0 if w_vad_rec < 0 else 1.0
    w_er = float(params["wVerifierEditRatio"])
    best_er = 0.0 if w_er < 0 else (1.0 if error_class == "omitted_word" else 2.0)
    x_best = np.array([[
        30.0,                               # max clipped verifierLlr
        0.0,                                # streamLlr == 0 by design on rescue!
        1.0 if params["wHoldDurationDeficit"] > 0 else 0.0,
        1.0 if params["wHoldAbsence"] > 0 else 0.0,
        best_vad_rec,
        0.0,                                # best vadNonSpeechProb (weight <= 0)
        1.0,                                # max signalQuality
        best_er,
        1.0 if params["wDeclaredBonus"] > 0 else 0.0,
        0.0,                                # best errorHypEditRatio (exact error fit)
        1.0,                                # best flankFitRatio (clean flanks)
        15.0 if params.get("wLlrPerPhoneme", 0.0) > 0 else 0.0,
    ]], dtype=np.float64)
    max_p_rescue = float(score_params(params, x_best)[0])
    x_full = x_best.copy()
    x_full[0, 1] = 30.0  # max clipped streamLlr under runtime bounds
    max_p_full = float(score_params(params, x_full)[0])
    thr = float(params["confirmThreshold"])
    return {
        "max_rescue_prob": round(max_p_rescue, 5),
        "max_reachable_prob": round(max_p_full, 5),
        "confirm_threshold": round(thr, 5),
        "rescue_reachable": bool(max_p_rescue >= thr),
        "reachable": bool(max_p_full >= thr),
    }


def fit_class_gate_cv(
    rows: list[dict[str, Any]],
    *,
    error_class: str,
    clean_minutes: float,
    max_fw_count: int,
    n_folds: int = 5,
    l2_reg: float = 10.0,
    min_signal_quality: float = 0.25,
    budget_predicate=None,
    speaker_to_fold: dict[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run K-fold speaker-disjoint CV and return (final_params, cv_report)."""
    folds = _speaker_folds(rows, n_folds, speaker_to_fold)
    oof_caught = 0
    oof_pos = 0
    oof_fw_budget = 0
    oof_neg_budget = 0
    oof_fw_all = 0
    oof_neg_all = 0
    fold_params: dict[int, dict[str, Any]] = {}

    for fold in range(n_folds):
        tr_rows = [r for r, f in zip(rows, folds) if f != fold]
        va_rows = [r for r, f in zip(rows, folds) if f == fold]
        if not tr_rows or not va_rows:
            continue
        if sum(1 for r in tr_rows if r.get("label")) == 0 or sum(1 for r in tr_rows if not r.get("label")) == 0:
            continue
        tr_bmask = np.array([bool(budget_predicate(r)) for r in tr_rows], dtype=bool) if budget_predicate else None
        va_bmask = np.array([bool(budget_predicate(r)) for r in va_rows], dtype=bool) if budget_predicate else None
        fold_budget = max(0, int(round(max_fw_count * ((n_folds - 1) / n_folds))))
        fit = fit_class_gate(
            tr_rows,
            clean_minutes=clean_minutes * ((n_folds - 1) / n_folds),
            max_fw_per_5min=999.0,
            l2_reg=l2_reg,
            min_signal_quality=min_signal_quality,
            sign_constrained=True,
            error_class=error_class,
            max_fw_count_override=fold_budget,
            budget_neg_mask=tr_bmask,
        )
        fold_fit = {k: v for k, v in fit.items() if not k.startswith("_")}
        fold_params[fold] = fold_fit
        X_va, y_va = _featurize(va_rows)
        probs = score_params(fit, X_va)
        fired = (probs >= fit["confirmThreshold"]) & (X_va[:, 6] >= min_signal_quality)
        pos_m = y_va > 0.5
        neg_m = y_va < 0.5
        oof_pos += int(pos_m.sum())
        oof_caught += int(np.sum(fired & pos_m))
        oof_neg_all += int(neg_m.sum())
        oof_fw_all += int(np.sum(fired & neg_m))
        if va_bmask is not None:
            oof_neg_budget += int(np.sum(neg_m & va_bmask))
            oof_fw_budget += int(np.sum(fired & neg_m & va_bmask))
        else:
            oof_neg_budget += int(neg_m.sum())
            oof_fw_budget += int(np.sum(fired & neg_m))

    full_bmask = np.array([bool(budget_predicate(r)) for r in rows], dtype=bool) if budget_predicate else None
    final_fit = fit_class_gate(
        rows,
        clean_minutes=clean_minutes,
        max_fw_per_5min=999.0,
        l2_reg=l2_reg,
        min_signal_quality=min_signal_quality,
        sign_constrained=True,
        error_class=error_class,
        max_fw_count_override=max_fw_count,
        budget_neg_mask=full_bmask,
    )
    fit_summary = final_fit.pop("_fit_summary", {})
    X_all, y_all = _featurize(rows)
    p_all = score_params(final_fit, X_all)
    fired_all = (p_all >= final_fit["confirmThreshold"]) & (X_all[:, 6] >= min_signal_quality)
    by_source: dict[str, dict[str, int]] = {}
    for src_name in sorted({str(r.get("source") or "unknown") for r in rows}):
        sm = np.array([str(r.get("source") or "unknown") == src_name for r in rows], dtype=bool)
        by_source[src_name] = {
            "n_pos": int(np.sum(sm & (y_all > 0.5))),
            "n_neg": int(np.sum(sm & (y_all < 0.5))),
            "in_sample_caught": int(np.sum(sm & fired_all & (y_all > 0.5))),
            "in_sample_fw": int(np.sum(sm & fired_all & (y_all < 0.5))),
        }
    cv_report = {
        "mode": "l2_logistic_speaker_cv",
        "n_folds": n_folds,
        "target_max_fw": max_fw_count,
        "oof_pos": oof_pos,
        "oof_caught": oof_caught,
        "oof_recall": round(oof_caught / max(1, oof_pos), 4),
        "oof_fw_budget_set": oof_fw_budget,
        "oof_neg_budget_set": oof_neg_budget,
        "oof_fw_all_negs": oof_fw_all,
        "oof_neg_all": oof_neg_all,
        "in_sample": fit_summary,
        "reachability": compute_rescue_reachability(final_fit, error_class),
        "by_source": by_source,
        "_fold_params": fold_params,
    }
    return final_fit, cv_report


def calibrate_negative_only_class(
    neg_rows: list[dict[str, Any]],
    base_params: dict[str, Any],
    *,
    max_fw_count: int,
    n_folds: int = 5,
    min_neg_samples: int = 20,
    budget_predicate=None,
    speaker_to_fold: dict[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Keep clean-room physical weights and set confirmThreshold by Neyman-Pearson quantile on clean negatives."""
    min_sq = float(base_params.get("minSignalQuality", 0.30))
    base_thr = float(base_params["confirmThreshold"])
    folds = _speaker_folds(neg_rows, n_folds, speaker_to_fold)
    oof_fw = 0
    oof_neg = 0
    fold_params: dict[int, dict[str, Any]] = {}

    def _pick_neg_thr(valid_desc: list[float], budget: int) -> float:
        if not valid_desc or budget >= len(valid_desc):
            return base_thr
        q_thr = min(0.9999, float(valid_desc[0 if budget <= 0 else budget]) + 1e-4)
        # Never collapse a negative-only threshold below its conservative default when clean negative count is tiny
        # (e.g. tafkheem n_budget_neg=2 collapsing 0.78 -> 0.043). Still allow RAISING above base_thr to stop FWs.
        if len(valid_desc) < min_neg_samples:
            return max(base_thr, q_thr)
        return q_thr

    for fold in range(n_folds):
        tr = [r for r, f in zip(neg_rows, folds) if f != fold and (budget_predicate is None or budget_predicate(r))]
        va = [r for r, f in zip(neg_rows, folds) if f == fold and (budget_predicate is None or budget_predicate(r))]
        if not tr or not va:
            continue
        X_tr, _ = _featurize(tr)
        p_tr = score_params(base_params, X_tr)
        valid_tr = sorted(p_tr[X_tr[:, 6] >= min_sq], reverse=True)
        fb = max(0, int(round(max_fw_count * ((n_folds - 1) / n_folds))))
        thr = _pick_neg_thr(valid_tr, fb)
        fold_out = dict(base_params)
        fold_out["confirmThreshold"] = round(thr, 5)
        fold_out["uncertainThreshold"] = round(max(0.25, thr * 0.55) if thr > 0.25 else thr * 0.55, 5)
        fold_params[fold] = fold_out
        X_va, _ = _featurize(va)
        p_va = score_params(base_params, X_va)
        oof_neg += len(va)
        oof_fw += int(np.sum((p_va >= thr) & (X_va[:, 6] >= min_sq)))

    budget_rows = [r for r in neg_rows if budget_predicate is None or budget_predicate(r)]
    X_all, _ = _featurize(budget_rows) if budget_rows else (np.zeros((0, len(FEATURE_NAMES))), np.zeros(0))
    valid_all = sorted(score_params(base_params, X_all)[X_all[:, 6] >= min_sq], reverse=True) if len(budget_rows) else []
    final_thr = _pick_neg_thr(valid_all, max_fw_count)

    out = dict(base_params)
    out["confirmThreshold"] = round(final_thr, 5)
    out["uncertainThreshold"] = round(max(0.25, final_thr * 0.55) if final_thr > 0.25 else final_thr * 0.55, 5)
    in_fw = int(np.sum((score_params(out, X_all) >= final_thr) & (X_all[:, 6] >= min_sq))) if len(budget_rows) else 0
    return out, {
        "mode": "clean_negative_quantile_cv",
        "n_folds": n_folds,
        "target_max_fw": max_fw_count,
        "oof_fw_budget_set": oof_fw,
        "oof_neg_budget_set": oof_neg,
        "in_sample_fw_budget_set": in_fw,
        "n_budget_neg": len(budget_rows),
        "confirmThreshold": out["confirmThreshold"],
        "_fold_params": fold_params,
    }


def _dual_domain_bounds(error_class: str, max_w_stream: float = 4.0) -> list[tuple[float | None, float | None]]:
    """Channel-invariant bounds for dual-domain memorization calibration (phone positives + studio/phone negatives).
    Restricts weights to acoustic/alignment features (`verifierLlr`, `streamLlr`, `verifierEditRatio`, and `1-occ` for skips)
    so the logistic model cannot learn channel/VAD/SNR shortcuts between phone lab sessions and studio full surahs.
    """
    return [
        (None, None),                                               # bias
        (0.0, 4.0),                                                 # wVerifierLlr >= 0
        (0.0, float(max_w_stream)),                                 # wStreamLlr >= 0 (capped to preserve verifier authority on rough phone audio)
        (0.0, 8.0) if error_class == "skipped_passage" else (0.0, 0.0),  # wHoldDurationDeficit (1 - occ)
        (0.0, 0.0),                                                 # wHoldAbsence = 0
        (0.0, 0.0),                                                 # wVadRecitation = 0 (channel-invariant)
        (0.0, 0.0),                                                 # wVadNonSpeech = 0 (channel-invariant)
        (0.0, 0.0),                                                 # wSignalQuality = 0 (channel-invariant)
        (0.0, 8.0),                                                 # wVerifierEditRatio >= 0
        (0.0, 0.0),                                                 # wDeclaredBonus = 0 (free-mode calibration)
        (-12.0, 0.0),                                               # wErrorHypEditRatio <= 0 (absolute error-hypothesis fit)
        (0.0, 8.0),                                                 # wFlankFitRatio >= 0 (inner flank acoustic match)
        (0.0, 6.0),                                                 # wLlrPerPhoneme >= 0 (length-normalized LLR)
    ]


def _pick_threshold_for_budget(probs: np.ndarray, neg_mask: np.ndarray, max_fw: int) -> float:
    """Exact Neyman-Pearson threshold on serialized probabilities, breaking ties conservatively."""
    vals = sorted((float(p) for p in probs[neg_mask]), reverse=True)
    if not vals or max_fw >= len(vals):
        return 0.05
    raw = vals[0] if max_fw <= 0 else vals[max_fw]
    thr = min(0.9999, round(raw + 1e-4, 5))
    # Verify exact post-rounding count including ties
    while thr < 0.9999 and int(np.sum((probs >= thr) & neg_mask)) > max_fw:
        thr = round(min(0.9999, thr + 1e-5), 5)
    return thr


def fit_memorization_dual_domain(
    rows: list[dict[str, Any]],
    *,
    error_class: str,
    max_fw_lab: int,
    max_fw_cont: int,
    l2_reg: float = 5.0,
    min_signal_quality: float = 0.25,
    max_verifier_llr: float = 30.0,
    max_w_stream: float = 4.0,
) -> dict[str, Any]:
    """Fit channel-invariant L2 logistic gate with balanced domain weights and dual Neyman-Pearson threshold."""
    X, y = _featurize(rows, max_verifier_llr=max_verifier_llr)
    n, d = X.shape
    if n == 0 or y.sum() == 0 or y.sum() == n:
        raise ValueError("Dual-domain split must contain both positives and negatives")

    is_pos = y > 0.5
    is_cont_neg = np.array([(not bool(r.get("label"))) and r.get("domain") == "cont_practice" for r in rows], dtype=bool)
    is_lab_neg = (~is_pos) & (~is_cont_neg)

    # Normalized balanced domain weights: positives sum to 1.0, lab negs to 0.5, cont negs to 0.5 -> rescaled to n.
    w_raw = np.zeros(n, dtype=np.float64)
    n_pos = int(is_pos.sum())
    n_lab_n = int(is_lab_neg.sum())
    n_cont_n = int(is_cont_neg.sum())
    w_raw[is_pos] = 1.0 / max(1, n_pos)
    if n_lab_n > 0 and n_cont_n > 0:
        w_raw[is_lab_neg] = 0.5 / n_lab_n
        w_raw[is_cont_neg] = 0.5 / n_cont_n
    elif n_lab_n > 0:
        w_raw[is_lab_neg] = 1.0 / n_lab_n
    else:
        w_raw[is_cont_neg] = 1.0 / max(1, n_cont_n)
    w_sample = w_raw * (n / max(1e-12, float(w_raw.sum())))

    # Scale-normalized L2 so [0, 1] features (`1-occ`, `verifierEditRatio`) are NOT penalized harder than [-20, 30] `verifierLlr`!
    feat_scale = np.maximum(0.25, np.std(X, axis=0))

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b = params[0]
        w = params[1:]
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        bce = -(w_sample * (y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))).mean()
        scaled_w = w * feat_scale
        reg = 0.5 * l2_reg * float(np.sum(scaled_w * scaled_w)) / n
        diff = w_sample * (p - y) / n
        gb = float(np.sum(diff))
        gw = X.T @ diff + (l2_reg / n) * (w * feat_scale * feat_scale)
        return float(bce + reg), np.concatenate([[gb], gw])

    init = np.zeros(d + 1, dtype=np.float64)
    res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", bounds=_dual_domain_bounds(error_class, max_w_stream=max_w_stream))
    b = round(float(res.x[0]), 5)
    w = [round(float(v), 5) for v in res.x[1:]]

    params: dict[str, Any] = {
        "bias": b,
        "wVerifierLlr": w[0],
        "wStreamLlr": w[1],
        "wHoldDurationDeficit": w[2],
        "wHoldAbsence": w[3],
        "wVadRecitation": w[4],
        "wVadNonSpeech": w[5],
        "wSignalQuality": w[6],
        "wVerifierEditRatio": w[7],
        "wDeclaredBonus": w[8],
        "wErrorHypEditRatio": w[9],
        "wFlankFitRatio": w[10],
        "wLlrPerPhoneme": w[11],
        "confirmThreshold": 0.5,
        "uncertainThreshold": 0.25,
        "minSignalQuality": min_signal_quality,
    }
    if max_verifier_llr > 30.0:
        params["maxVerifierLlr"] = float(max_verifier_llr)
    # Score with EXACT serialized rounded parameters before picking dual thresholds!
    probs = score_params(params, X)
    sig_ok = X[:, 6] >= min_signal_quality
    thr_lab = _pick_threshold_for_budget(probs, is_lab_neg & sig_ok, max_fw_lab)
    thr_cont = _pick_threshold_for_budget(probs, is_cont_neg & sig_ok, max_fw_cont)
    confirm_thr = max(thr_lab, thr_cont)
    params["confirmThreshold"] = round(confirm_thr, 5)
    params["uncertainThreshold"] = round(max(0.25, confirm_thr * 0.55) if confirm_thr > 0.25 else confirm_thr * 0.55, 5)

    fired = (probs >= params["confirmThreshold"]) & sig_ok
    params["_fit_summary"] = {
        "n_pos": n_pos,
        "n_lab_neg": n_lab_n,
        "n_cont_neg": n_cont_n,
        "caught": int(np.sum(fired & is_pos)),
        "recall": round(int(np.sum(fired & is_pos)) / max(1, n_pos), 4),
        "fw_lab": int(np.sum(fired & is_lab_neg)),
        "fw_cont": int(np.sum(fired & is_cont_neg)),
        "thr_lab": thr_lab,
        "thr_cont": thr_cont,
    }
    return params


def fit_memorization_dual_domain_cv(
    rows: list[dict[str, Any]],
    *,
    error_class: str,
    cont_clean_minutes: float,
    max_fw_lab: int,
    max_fw_cont: int,
    n_folds: int = 5,
    l2_reg: float = 5.0,
    min_signal_quality: float = 0.25,
    speaker_to_fold: dict[str, int] | None = None,
    max_verifier_llr: float = 30.0,
    max_w_stream: float = 4.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Speaker-disjoint K-fold CV for dual-domain memorization calibration."""
    folds = _speaker_folds(rows, n_folds, speaker_to_fold)
    oof_pos = 0
    oof_caught = 0
    oof_lab_neg = 0
    oof_lab_fw = 0
    oof_cont_neg = 0
    oof_cont_fw = 0
    fold_params: dict[int, dict[str, Any]] = {}

    for fold in range(n_folds):
        tr_rows = [r for r, f in zip(rows, folds) if f != fold]
        va_rows = [r for r, f in zip(rows, folds) if f == fold]
        if not tr_rows or not va_rows:
            continue
        if sum(1 for r in tr_rows if r.get("label")) == 0 or sum(1 for r in tr_rows if not r.get("label")) == 0:
            continue
        fb_lab = max(0, int(round(max_fw_lab * ((n_folds - 1) / n_folds))))
        fb_cont = max(0, int(round(max_fw_cont * ((n_folds - 1) / n_folds))))
        fit = fit_memorization_dual_domain(
            tr_rows,
            error_class=error_class,
            max_fw_lab=fb_lab,
            max_fw_cont=fb_cont,
            l2_reg=l2_reg,
            min_signal_quality=min_signal_quality,
            max_verifier_llr=max_verifier_llr,
            max_w_stream=max_w_stream,
        )
        fold_fit = {k: v for k, v in fit.items() if not k.startswith("_")}
        fold_params[fold] = fold_fit

        X_va, y_va = _featurize(va_rows, max_verifier_llr=max_verifier_llr)
        probs = score_params(fold_fit, X_va)
        fired = (probs >= fold_fit["confirmThreshold"]) & (X_va[:, 6] >= min_signal_quality)
        va_pos = y_va > 0.5
        va_cont_neg = np.array([(not bool(r.get("label"))) and r.get("domain") == "cont_practice" for r in va_rows], dtype=bool)
        va_lab_neg = (~va_pos) & (~va_cont_neg)
        oof_pos += int(va_pos.sum())
        oof_caught += int(np.sum(fired & va_pos))
        oof_lab_neg += int(va_lab_neg.sum())
        oof_lab_fw += int(np.sum(fired & va_lab_neg))
        oof_cont_neg += int(va_cont_neg.sum())
        oof_cont_fw += int(np.sum(fired & va_cont_neg))

    final_fit = fit_memorization_dual_domain(
        rows,
        error_class=error_class,
        max_fw_lab=max_fw_lab,
        max_fw_cont=max_fw_cont,
        l2_reg=l2_reg,
        min_signal_quality=min_signal_quality,
        max_verifier_llr=max_verifier_llr,
        max_w_stream=max_w_stream,
    )
    fit_summary = final_fit.pop("_fit_summary", {})
    cv_report = {
        "mode": "dual_domain_channel_invariant_speaker_cv",
        "n_folds": n_folds,
        "target_max_fw_lab": max_fw_lab,
        "target_max_fw_cont": max_fw_cont,
        "oof_pos": oof_pos,
        "oof_caught": oof_caught,
        "oof_recall": round(oof_caught / max(1, oof_pos), 4),
        "oof_lab_fw": oof_lab_fw,
        "oof_lab_neg": oof_lab_neg,
        "oof_cont_fw": oof_cont_fw,
        "oof_cont_neg": oof_cont_neg,
        "oof_cont_fw_per_5min": round(oof_cont_fw * 5.0 / max(1e-6, cont_clean_minutes), 4),
        "in_sample": fit_summary,
        "reachability": compute_rescue_reachability(final_fit, error_class),
        "_fold_params": fold_params,
    }
    return final_fit, cv_report
