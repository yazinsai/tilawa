"""Clean-room CTC forced alignment, sequence NLL scoring, and 20 ms hold target projection.

Pure standard dynamic programming (Graves et al. 2006) — zero legacy v2/v3 imports.
"""

from __future__ import annotations

import math
import numpy as np
import torch


def ctc_greedy_decode(log_probs_tv: np.ndarray, blank: int = 0) -> list[int]:
    """Greedy CTC collapse over `[T, V]` log-probs."""
    ids = np.argmax(log_probs_tv, axis=-1)
    out: list[int] = []
    prev = -1
    for i in ids:
        ii = int(i)
        if ii != prev and ii != blank:
            out.append(ii)
        prev = ii
    return out


def ctc_forced_align(log_probs_tv: np.ndarray, target_ids: list[int], blank: int = 0) -> list[tuple[int, int]] | None:
    """Viterbi forced CTC alignment returning inclusive `[start_frame, end_frame]` per target token.

    Returns None when `T < len(target_ids)` or no valid path exists.
    """
    T, V = log_probs_tv.shape
    L = len(target_ids)
    if L == 0 or T < L:
        return None
    # Extended sequence: blank, y_0, blank, y_1, ..., y_{L-1}, blank  (length S = 2*L + 1)
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int32)
    ext[1::2] = np.asarray(target_ids, dtype=np.int32)

    neg_inf = -1e30
    dp = np.full((T, S), neg_inf, dtype=np.float32)
    bp = np.zeros((T, S), dtype=np.int8)  # 0: stay, 1: prev, 2: skip-blank

    dp[0, 0] = log_probs_tv[0, ext[0]]
    if S > 1:
        dp[0, 1] = log_probs_tv[0, ext[1]]

    same_prev = np.zeros(S, dtype=np.bool_)
    for s in range(2, S):
        same_prev[s] = ext[s] == ext[s - 2]

    for t in range(1, T):
        emit = log_probs_tv[t, ext]
        stay = dp[t - 1]
        prev1 = np.empty(S, dtype=np.float32)
        prev1[0] = neg_inf
        prev1[1:] = dp[t - 1, :-1]

        prev2 = np.full(S, neg_inf, dtype=np.float32)
        prev2[2:] = dp[t - 1, :-2]
        # Cannot skip blank if ext[s] == blank or ext[s] == ext[s-2]
        prev2[0::2] = neg_inf
        prev2[same_prev] = neg_inf

        best = stay.copy()
        choice = np.zeros(S, dtype=np.int8)
        m1 = prev1 > best
        best[m1] = prev1[m1]
        choice[m1] = 1
        m2 = prev2 > best
        best[m2] = prev2[m2]
        choice[m2] = 2

        dp[t] = best + emit
        bp[t] = choice

    end_s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end_s] <= neg_inf * 0.5:
        return None

    path = np.empty(T, dtype=np.int32)
    s = end_s
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(bp[t, s])

    spans: list[tuple[int, int]] = []
    for k in range(L):
        state = 2 * k + 1
        frames = np.where(path == state)[0]
        if len(frames) == 0:
            return None
        spans.append((int(frames[0]), int(frames[-1])))
    return spans


def ctc_sequence_nll(log_probs_tv: np.ndarray, target_ids: list[int], blank: int = 0) -> float:
    """Exact forward CTC negative log-likelihood for one `[T, V]` sequence."""
    T, _ = log_probs_tv.shape
    L = len(target_ids)
    if L == 0:
        return float(-np.sum(log_probs_tv[:, blank]))
    if T < L:
        return 1e6
    S = 2 * L + 1
    ext = np.full(S, blank, dtype=np.int32)
    ext[1::2] = np.asarray(target_ids, dtype=np.int32)
    same_prev = np.zeros(S, dtype=np.bool_)
    for s in range(2, S):
        same_prev[s] = ext[s] == ext[s - 2]

    neg_inf = -1e30
    alpha = np.full(S, neg_inf, dtype=np.float64)
    alpha[0] = float(log_probs_tv[0, ext[0]])
    alpha[1] = float(log_probs_tv[0, ext[1]])

    for t in range(1, T):
        a0 = alpha
        a1 = np.empty(S, dtype=np.float64)
        a1[0] = neg_inf
        a1[1:] = alpha[:-1]
        a2 = np.full(S, neg_inf, dtype=np.float64)
        a2[2:] = alpha[:-2]
        a2[0::2] = neg_inf
        a2[same_prev] = neg_inf

        m = np.maximum(np.maximum(a0, a1), a2)
        nxt = m + np.log(
            np.exp(a0 - m) + np.exp(a1 - m) + np.exp(a2 - m)
        )
        alpha = nxt + log_probs_tv[t, ext]

    m = max(alpha[S - 1], alpha[S - 2])
    ll = m + math.log(math.exp(alpha[S - 1] - m) + math.exp(alpha[S - 2] - m))
    return float(-ll)


def project_holds_to_20ms(
    target_ids: list[int],
    gem: list[int],
    nasal: list[int],
    madd: list[int],
    t_20: int,
    *,
    spans_20: list[tuple[int, int]] | None = None,
    word_cuts_ms: list[list[float]] | None = None,
    word_token_spans: list[list[int]] | None = None,
) -> np.ndarray:
    """Build `[T_20, 3]` binary overlapping hold targets `[geminated, nasal_hold, vowel_elongated]`.

    Uses exact forced-aligned 20 ms spans when available, else projects word-cut boundaries
    proportionally across each word's tokens (fallback during epoch-0 warmup).
    """
    out = np.zeros((t_20, 3), dtype=np.float32)
    L = len(target_ids)
    if L == 0 or t_20 <= 0:
        return out

    if spans_20 is not None and len(spans_20) == L:
        for i, (f0, f1) in enumerate(spans_20):
            # Extend token hold through next token's onset (clamped to <= 20 frames = 400 ms for gem/nasal, <= 60 frames = 1.2s for madd)
            next_f = spans_20[i + 1][0] if i + 1 < L else min(t_20, f1 + 3)
            a = max(0, min(f0, t_20 - 1))
            if gem[i]:
                b = min(t_20, max(f1 + 1, min(next_f, f0 + 18)))
                out[a:b, 0] = 1.0
            if nasal[i]:
                b = min(t_20, max(f1 + 1, min(next_f, f0 + 25)))
                out[a:b, 1] = 1.0
            if madd[i]:
                b = min(t_20, max(f1 + 1, min(next_f, f0 + 60)))
                out[a:b, 2] = 1.0
        return out

    # Fallback: proportional word-cut projection when alignment isn't provided yet.
    if word_cuts_ms and word_token_spans and len(word_cuts_ms) == len(word_token_spans):
        for cut, (ts, te) in zip(word_cuts_ms, word_token_spans):
            if te <= ts:
                continue
            w0 = max(0, min(t_20 - 1, int(round(cut[1] / 20.0))))
            w1 = max(w0 + 1, min(t_20, int(round(cut[2] / 20.0))))
            nw = te - ts
            for k in range(ts, te):
                a = w0 + int((k - ts) * (w1 - w0) / nw)
                b = max(a + 1, w0 + int((k - ts + 1) * (w1 - w0) / nw))
                if gem[k]:
                    out[a:b, 0] = 1.0
                if nasal[k]:
                    out[a:b, 1] = 1.0
                if madd[k]:
                    out[a:b, 2] = 1.0
        return out

    # Uniform utterance projection fallback (e.g. diacritized MSA without word cuts).
    for k in range(L):
        a = int(k * t_20 / L)
        b = max(a + 1, int((k + 1) * t_20 / L))
        if gem[k]:
            out[a:b, 0] = 1.0
        if nasal[k]:
            out[a:b, 1] = 1.0
        if madd[k]:
            out[a:b, 2] = 1.0
    return out
