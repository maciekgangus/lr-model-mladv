"""Content augmentation of a handwriting line (BGR uint8 in, BGR uint8 out).

:mod:`lr_model.augment.distort` changes how a line is written; these change what
the line shows while its language stays the same: words reordered or dropped,
the line spliced with another real line of the same language and source
(often another writer), the facing page showing through, broken ink and blanked
patches. Words are found as runs of inked columns split by gaps wider than a
quarter of the line height.
"""

from __future__ import annotations

import cv2
import numpy as np


def ink_mask(img: np.ndarray) -> np.ndarray:
    """Dark ink on lighter paper, by Otsu on the greyscale line."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return m > 0


def paper_colour(img: np.ndarray) -> np.ndarray:
    return np.median(img[~ink_mask(img)].reshape(-1, img.shape[2]), axis=0).astype(np.uint8)


def word_cuts(img: np.ndarray, min_gap: float = 0.25) -> list[int]:
    """x positions in the middle of the gaps between words."""
    h = img.shape[0]
    inked = ink_mask(img).sum(0) > max(1, h // 24)
    cuts, start = [], None
    for x, on in enumerate(inked):
        if not on and start is None:
            start = x
        elif on and start is not None:
            if start > 0 and x - start >= min_gap * h:
                cuts.append((start + x) // 2)
            start = None
    return cuts


def shuffle_words(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Reorder the words and drop some (each with p = 0.15, at least two stay)."""
    cuts = word_cuts(img)
    if len(cuts) < 2:
        return img
    edges = [0, *cuts, img.shape[1]]
    words = [img[:, a:b] for a, b in zip(edges, edges[1:])]
    keep = [w for w in words if rng.random() > 0.15]
    words = keep if len(keep) >= 2 else words
    return np.concatenate([words[i] for i in rng.permutation(len(words))], axis=1)


def _fit_height(other: np.ndarray, h: int) -> np.ndarray:
    oh, ow = other.shape[:2]
    return cv2.resize(other, (max(1, round(ow * h / oh)), h), interpolation=cv2.INTER_AREA)


def splice(img: np.ndarray, other: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The start of this line, then the rest of ``other``, cut between words.

    ``other`` is a real line of the same language and source.
    """
    other = _fit_height(other, img.shape[0])
    a = word_cuts(img) or [img.shape[1] // 2]
    b = word_cuts(other) or [other.shape[1] // 2]
    return np.concatenate(
        [img[:, : a[rng.integers(len(a))]], other[:, b[rng.integers(len(b))] :]], 1
    )


def bleed_through(img: np.ndarray, other: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``other`` mirrored, blurred and faint behind the ink, as the facing page shows through."""
    h, w = img.shape[:2]
    ghost = cv2.resize(other, (w, h))[:, ::-1]
    ink = cv2.GaussianBlur(ink_mask(ghost).astype(np.float32), (0, 0), rng.uniform(0.8, 2.0))
    dark = 1.0 - rng.uniform(0.1, 0.3) * ink[..., None]
    return np.clip(img.astype(np.float32) * dark, 0, 255).astype(np.uint8)


def ink_breaks(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Gaps in the strokes, as from a dry pen or a faded scan."""
    h, w = img.shape[:2]
    noise = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), h * 0.04)
    holes = (noise > np.quantile(noise, 1 - rng.uniform(0.05, 0.15))) & ink_mask(img)
    out = img.copy()
    out[holes] = paper_colour(img)
    return out


def cutout(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One or two vertical bands of the line painted over with paper, each at most
    15 % of the line's width (a short line would lose most of its text)."""
    h, w = img.shape[:2]
    out, paper = img.copy(), paper_colour(img)
    for _ in range(int(rng.integers(1, 3))):
        bw = int(min(h * rng.uniform(0.3, 1.0), 0.15 * w))
        x = int(rng.integers(0, max(1, w - bw)))
        out[:, x : x + bw] = paper
    return out


def mix_line(
    img: np.ndarray, other: np.ndarray | None, rng: np.random.Generator, bleed: bool = True
) -> np.ndarray:
    """A random subset of the above; ``other`` is another real line of the same language and source.

    Pass ``bleed=False`` when the background is swapped afterwards: the swap
    takes the faint mirrored text for ink and redraws it at full strength.
    A partner less than 3x as wide as high is a paragraph or a page crop, not a
    line, and is not used.
    """
    if other is not None and other.shape[1] < 3 * other.shape[0]:
        other = None
    if other is not None and rng.random() < 0.4:
        img = splice(img, other, rng)
    if rng.random() < 0.4:
        img = shuffle_words(img, rng)
    if bleed and other is not None and rng.random() < 0.2:
        img = bleed_through(img, other, rng)
    if rng.random() < 0.3:
        img = ink_breaks(img, rng)
    if rng.random() < 0.3:
        img = cutout(img, rng)
    return img
