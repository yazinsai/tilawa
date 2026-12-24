"""Unit tests for clean-room TilawaV6Stream (4 heads), TilawaV6Verifier (3 heads), and 82-dim running CMVN."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from v6_features import compute_running_cmvn_82, slice_verifier_crop_82
from v6_firewall import V6Firewall
from v6_stream_model import STREAMING_PAD, StreamConfig, TilawaV6Stream, fastemit_ctc_loss
from v6_verifier_model import TilawaV6Verifier, TilawaV6VerifierExport, VerifierConfig


def test_running_cmvn_82_is_causal_and_preserves_burst_energy():
    torch.manual_seed(0)
    fbank = torch.randn(200, 80) * 2.0 - 8.0
    # Inject a loud qalqalah burst at frame 120
    fbank[120] += 6.0
    feats = compute_running_cmvn_82(fbank)
    assert feats.shape == (200, 82)
    assert torch.isfinite(feats).all()
    # Channel 80 (log_energy) and Channel 81 (delta_energy) must spike cleanly at frame 120!
    assert feats[120, 80] > feats[119, 80] + 1.0
    assert feats[120, 81] > 1.0
    # Causality: mutating frame 150 must NOT change frames 0..149!
    fbank2 = fbank.clone()
    fbank2[150:] += 20.0
    feats2 = compute_running_cmvn_82(fbank2)
    # With an identical speech mask, frames 0..149 are bit-for-bit identical!
    mask = torch.ones(200, dtype=torch.bool)
    c1 = compute_running_cmvn_82(fbank, speech_mask=mask)
    c2 = compute_running_cmvn_82(fbank2, speech_mask=mask)
    assert torch.allclose(c1[:150], c2[:150], atol=1e-6)
    crop = slice_verifier_crop_82(feats, 100, 140)
    assert crop.shape == (40, 82)


def test_v6_verifier_3_heads_and_firewall_metadata():
    cfg = VerifierConfig(vocab_size=45, inventory_id="tilawa-hafs-v6-45", d_model=64, n_heads=4, n_layers=2)
    model = TilawaV6Verifier(cfg).eval()
    x = torch.randn(2, 60, 82)
    lens = torch.tensor([60, 44], dtype=torch.int64)
    out = model(x, lens)
    assert set(out.keys()) == {"verifier_phonemes", "verifier_holds", "verifier_quality", "lengths_20ms"}
    assert out["verifier_phonemes"].shape == (2, 30, 45)
    assert out["verifier_holds"].shape == (2, 30, 3)
    assert out["verifier_quality"].shape == (2, 30, 1)
    assert out["lengths_20ms"].tolist() == [30, 22]

    exp = TilawaV6VerifierExport(model).eval()
    vp, vh, vq, l20 = exp(x, lens)
    assert (vh >= 0).all() and (vh <= 1).all()
    assert (vq >= 0).all() and (vq <= 1).all()
    assert l20.tolist() == [30, 22]

    fw = V6Firewall(require_private_split=False)
    sample_sources = [{"id": "obadx/muaalem-annotated-v3", "license": "mit", "manifestSha256": "8e3fe50ec5ef"}]
    fw.check_export_metadata(model.export_metadata(training_sources=sample_sources))


def test_v6_stream_4_heads_streaming_step_and_firewall_metadata():
    cfg = StreamConfig(tier="tiny", vocab_size=45, inventory_id="tilawa-hafs-v6-45", chunk_size=16, left_context_frames=32, right_context_frames=8)
    model = TilawaV6Stream(cfg).eval()
    # Offline forward
    x = torch.randn(2, 160, 80)
    lens = torch.tensor([160, 128], dtype=torch.int64)
    out = model(x, lens, chunk_size=16, left_context_frames=32)
    assert set(out.keys()) == {"stream_phonemes", "vad_probs", "prosody_holds", "signal_quality", "lengths_20ms", "lengths_40ms"}
    assert out["stream_phonemes"].shape[-1] == 45
    assert out["vad_probs"].shape[-1] == 3
    assert out["prosody_holds"].shape[-1] == 3
    assert out["signal_quality"].shape[-1] == 2

    # FastEmit CTC loss smoke
    targets = torch.tensor([1, 5, 10, 34, 2, 8, 35], dtype=torch.int64)
    t_lens = torch.tensor([4, 3], dtype=torch.int64)
    loss = fastemit_ctc_loss(out["stream_phonemes"], targets, out["lengths_40ms"], t_lens)
    assert torch.isfinite(loss) and loss.item() > 0

    # Streaming step with r=8 overlapped lookahead
    states = model.get_init_states(batch_size=1, left=32)
    win_10 = (16 + 8) * 2 + STREAMING_PAD
    chunk_x = torch.randn(1, win_10, 80)
    heads, new_states = model.streaming_step(chunk_x, states, chunk=16, left=32, right=8)
    assert heads["stream_phonemes"].shape == (1, 8, 45)
    assert heads["vad_probs"].shape == (1, 16, 3)
    assert heads["prosody_holds"].shape == (1, 16, 3)
    assert heads["signal_quality"].shape == (1, 8, 2)
    assert len(new_states) == len(states)

    fw = V6Firewall(require_private_split=False)
    sample_sources = [{"id": "obadx/muaalem-annotated-v3", "license": "mit", "manifestSha256": "8e3fe50ec5ef"}]
    fw.check_export_metadata(model.export_metadata(training_sources=sample_sources))


def test_v6_stream_exact_train_streaming_parity():
    torch.manual_seed(7)
    cfg = StreamConfig(tier="tiny", vocab_size=45, inventory_id="tilawa-hafs-v6-45", chunk_size=16, left_context_frames=64, right_context_frames=0)
    model = TilawaV6Stream(cfg).eval()
    model.set_streaming_eval(16, 64)
    t10 = 320
    x = torch.randn(1, t10, 80) * 4.0 - 8.0
    with torch.no_grad():
        out_full = model(x, torch.tensor([t10]), chunk_size=16, left_context_frames=64)
        states = model.get_init_states(1, left=64)
        win10 = 16 * 2 + STREAMING_PAD
        chunks = []
        for pos in range(0, t10 - win10 + 1, 32):
            h, states = model.streaming_step(x[:, pos : pos + win10], states, chunk=16, left=64, right=0)
            chunks.append(h["stream_phonemes"])
        st_lp = torch.cat(chunks, dim=1)
        k = min(st_lp.size(1), out_full["stream_phonemes"].size(1))
        max_diff = (st_lp[:, :k] - out_full["stream_phonemes"][:, :k]).abs().max().item()
        assert max_diff < 1e-3, f"Streaming vs forward parity violated: max_diff={max_diff}"
