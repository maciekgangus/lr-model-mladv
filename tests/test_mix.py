import numpy as np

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
        assert out.dtype == np.uint8 and out.shape[0] >= 40 and out.shape[1] >= line.shape[1] - 1
    assert (distort.upside_down(distort.upside_down(line)) == line).all()
    column = np.ascontiguousarray(np.rot90(line, -1))  # top of the text at the top
    assert (line_canvas(column, 40, 400) == line_canvas(line, 40, 400)).all()
