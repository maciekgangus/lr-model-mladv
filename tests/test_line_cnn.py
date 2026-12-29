"""Tests for the line reader and its input (torch on CPU)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lr_model.data.preprocess import line_canvas  # noqa: E402
from lr_model.models.line_cnn import LineCNN, LineCNNv2, LineCRNN, LineResCRNN  # noqa: E402


def test_line_cnn_gives_one_vector_per_line_of_any_width():
    net = LineCNN(width=32).eval()
    for w in (64, 768):
        assert net(torch.rand(2, 3, 48, w)).shape == (2, 32)


def test_line_cnn_v2_shape_invariance_and_budget():
    net = LineCNNv2().eval()
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params < 1_500_000, f"LineCNNv2 too large: {n_params}"
    x = torch.rand(2, 3, 48, 256)
    y1 = net(x)
    assert y1.shape == (2, net.num_features)
    # Affine brightness/contrast shift must produce near-identical features
    y2 = net(x * 1.8 + 0.5)
    assert torch.allclose(y1, y2, atol=1e-3, rtol=1e-3)


def test_line_canvas_crops_long_lines_and_pads_short_ones():
    long_line = np.zeros((96, 3000, 3), np.uint8)
    short_word = np.full((96, 100, 3), 200, np.uint8)
    assert line_canvas(long_line, 48, 768).shape == (48, 768, 3)
    out = line_canvas(short_word, 48, 768, np.random.default_rng(0))
    assert out.shape == (48, 768, 3)
    assert (out == 200).all()  # padded with the line's own colour, no hard edge


def test_chain_words_concatenates_with_gaps():
    from lr_model.data.dataset import chain_words

    words = [np.full((96, 120, 3), 220, np.uint8) for _ in range(4)]
    out = chain_words(words, np.random.default_rng(0))
    assert out.shape[0] == 96
    assert out.shape[1] > 4 * 120


def test_ctc_aux_loss_and_ema_step():
    import copy

    from lr_model.train.train_metric import build_ctc_vocab, ctc_aux_loss, update_ema

    net = LineCNNv2()
    x = torch.rand(2, 3, 48, 256)
    pooled, seq = net.forward_seq(x)
    assert pooled.shape == (2, net.num_features)
    assert seq.shape == (2, 256, 128)
    vocab = build_ctc_vocab([{"text": "hello world"}, {"text": "bonjour"}], max_chars=50)
    head = torch.nn.Linear(256, len(vocab) + 1)
    loss = ctc_aux_loss(seq, ["hello", ""], head, vocab)
    assert loss.isfinite() and loss.item() > 0
    loss.backward()
    ema = copy.deepcopy(net).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
    update_ema(ema, net, decay=0.9)
    assert not torch.allclose(next(ema.parameters()), next(net.parameters()))


def test_line_crnn_shape_invariance_budget_and_ctc():
    from lr_model.train.train_metric import build_ctc_vocab, ctc_aux_loss

    net = LineCRNN().eval()
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params < 1_500_000, f"LineCRNN too large: {n_params}"
    x = torch.rand(2, 3, 48, 256)
    y1, seq = net.forward_seq(x)
    assert y1.shape == (2, net.num_features)
    assert seq.shape == (2, 256, 64)  # W / 4
    y2 = net(x * 1.8 + 0.5)
    assert torch.allclose(y1, y2, atol=1e-3, rtol=1e-3)
    net.train()
    _, seq_t = net.forward_seq(x)
    vocab = build_ctc_vocab([{"text": "der die das"}], max_chars=50)
    head = torch.nn.Linear(256, len(vocab) + 1)
    loss = ctc_aux_loss(seq_t, ["der die", ""], head, vocab)
    assert loss.isfinite() and loss.item() > 0
    loss.backward()


def test_distort_resolution_aware_and_ink_fade():
    from lr_model.augment.distort import distort_line, ink_fade, stroke_width

    rng = np.random.default_rng(7)
    img = np.full((144, 600, 3), 235, np.uint8)
    img[40:100, 50:550] = 30
    out_sw = stroke_width(img, rng)
    assert out_sw.shape == img.shape and out_sw.dtype == np.uint8
    out_fade = ink_fade(img, rng)
    assert out_fade.shape == img.shape and out_fade.dtype == np.uint8
    out_all = distort_line(img, rng, allow_upside_down=False)
    assert out_all.shape[0] == img.shape[0] and out_all.dtype == np.uint8


def test_line_rescrnn_shape_invariance_budget_and_ctc():
    from lr_model.train.train_metric import build_ctc_vocab, ctc_aux_loss

    net = LineResCRNN().eval()
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params < 4_000_000, f"LineResCRNN too large: {n_params}"
    x = torch.rand(2, 3, 48, 256)
    y1, seq = net.forward_seq(x)
    assert y1.shape == (2, net.num_features)
    assert seq.shape == (2, 256, 64)
    y2 = net(x * 1.8 + 0.5)
    assert torch.allclose(y1, y2, atol=1e-3, rtol=1e-3)
    net.train()
    _, seq_t = net.forward_seq(x)
    vocab = build_ctc_vocab([{"text": "of the revolution"}], max_chars=50)
    head = torch.nn.Sequential(
        torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, len(vocab) + 1)
    )
    loss = ctc_aux_loss(seq_t, ["of the revolution", ""], head, vocab)
    assert loss.isfinite() and loss.item() > 0
    loss.backward()


def test_line_rescrnn_v2_multihead_shape_invariance_and_budget():
    net = LineResCRNN(width=320, rnn_hidden=160, num_heads=4).eval()
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params < 5_500_000, f"LineResCRNNv2 too large: {n_params}"
    x = torch.rand(2, 3, 48, 256)
    y1, seq = net.forward_seq(x)
    assert y1.shape == (2, 640)
    assert seq.shape == (2, 320, 64)
    y2 = net(x * 1.8 + 0.5)
    assert torch.allclose(y1, y2, atol=1e-3, rtol=1e-3)


def test_line_rescrnn_small_compact_budget_and_invariance():
    from lr_model.models.line_cnn import LineResCRNNSmall

    net = LineResCRNNSmall().eval()
    n_params = sum(p.numel() for p in net.parameters())
    assert n_params < 1_000_000, f"LineResCRNNSmall backbone too large: {n_params}"
    x = torch.rand(2, 3, 48, 256)
    y1, seq = net.forward_seq(x)
    assert y1.shape == (2, 384)
    assert seq.shape == (2, 192, 64)
    y2 = net(x * 1.8 + 0.5)
    assert torch.allclose(y1, y2, atol=1e-3, rtol=1e-3)
