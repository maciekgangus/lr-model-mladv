import numpy as np
import pytest

from lr_model.augment import mix


def _line(words: int) -> np.ndarray:
    """White 40 px line with ``words`` black blocks 30 px wide and 20 px apart."""
    img = np.full((40, 60 + words * 50, 3), 255, np.uint8)
    for i in range(words):
        img[10:30, 30 + i * 50 : 60 + i * 50] = 0
    return img


def test_word_cuts_fall_in_the_gaps():
    cuts = mix.word_cuts(_line(4))
    assert cuts == [70, 120, 170]


def test_shuffle_keeps_height_and_ink():
    rng = np.random.default_rng(0)
    for _ in range(20):
        out = mix.shuffle_words(_line(5), rng)
        assert out.shape[0] == 40
        assert 2 <= len(mix.word_cuts(out)) + 1 <= 5


def test_light_on_dark_line_keeps_its_background():
    inv = 255 - _line(4)  # white text on black, as some sources scan it
    assert mix.word_cuts(inv) == [70, 120, 170]
    assert (mix.paper_colour(inv) == 0).all()
    out = mix.cutout(inv, np.random.default_rng(0))
    assert out[:5].max() == 0  # bands painted with the black background, not the text


def test_splice_and_mix_keep_height():
    rng = np.random.default_rng(1)
    other = np.full((80, 300, 3), 255, np.uint8)
    other[20:60, 40:100] = other[20:60, 160:220] = 0
    assert mix.splice(_line(4), other, rng).shape[0] == 40
    for _ in range(20):
        out = mix.mix_line(_line(4), other, rng)
        assert out.shape[0] == 40 and out.dtype == np.uint8


def test_geometry_keeps_the_line_and_turns_columns_upright():
    from lr_model.augment import distort
    from lr_model.data.preprocess import line_canvas

    rng = np.random.default_rng(2)
    line = _line(4)
    for op in (distort.skew, distort.wavy, distort.low_res):
        out = op(line, rng)
        assert out.dtype == np.uint8 and out.shape[0] == 40 and out.shape[1] >= line.shape[1] - 1
    assert (distort.upside_down(distort.upside_down(line)) == line).all()
    column = np.ascontiguousarray(np.rot90(line, -1))  # top of the text at the top
    assert (line_canvas(column, 40, 400) == line_canvas(line, 40, 400)).all()


def test_lines_are_mixed_only_with_real_lines_of_their_source(tmp_path, monkeypatch):
    import cv2

    pytest.importorskip("torch")

    from lr_model.data import dataset

    rows = []
    for i, src in enumerate(["synth", "iam_line", "synth", "catmus_modern_hw"]):
        cv2.imwrite(str(tmp_path / f"{i}.png"), _line(4))
        rows.append({"language": "en", "source": src, "image": f"{i}.png"})
    ds = dataset.ManifestDataset(
        rows, root=tmp_path, langs=["en"], train=True, line_size=(48, 768), mix_p=1.0
    )
    assert ds._mates == {("en", "iam_line"): [1], ("en", "catmus_modern_hw"): [3]}
    seen = []
    monkeypatch.setattr(mix, "mix_line", lambda img, other, *a: seen.append(other) or img)
    rng = np.random.default_rng(0)
    ds._load(rows[0], rng)  # a synthetic line is never mixed
    assert seen == []
    ds._load(rows[1], rng)  # a real line only with a real partner
    assert len(seen) == 1 and seen[0] is not None


def test_strike_word_adds_ink_only_on_one_word():
    img = _line(4)
    out = mix.strike_word(img, np.random.default_rng(2))
    assert out.shape == img.shape and (out <= img).all() and (out < img).any()


def test_ink_blots_add_ink():
    img = _line(3)
    out = mix.ink_blots(img, np.random.default_rng(3))
    assert out.shape == img.shape and (out <= img).all() and (out < img).any()


def test_pen_pressure_thickens_somewhere_and_keeps_height():
    from lr_model.augment import distort

    img = _line(6)
    out = distort.pen_pressure(img, np.random.default_rng(4))
    assert out.shape == img.shape and out.dtype == np.uint8
    assert (out <= img).all() and (out < img).any()


def test_pages_left_uncut_are_not_lines():
    from lr_model.data.dataset import not_a_line

    assert not_a_line({"source": "pt_hist_pages", "width": 400, "height": 380})
    assert not not_a_line({"source": "pt_hist_pages", "width": 1500, "height": 96})
    assert not not_a_line({"source": "sv_riksarkivet_svea_lines", "width": 200, "height": 96})
    assert not not_a_line({"source": "pt_hist_pages"})  # no size recorded
