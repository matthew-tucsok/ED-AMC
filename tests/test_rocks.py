"""Outlines: pieces of one rock on both sides of a cockpit strut."""
import conftest  # noqa: F401
import numpy as np
from edmapper import rocks

Y, X = np.mgrid[:505, :1024]
disc = lambda x, y, r: (X - x) ** 2 + (Y - y) ** 2 < r * r
STRUT = (Y > 200) & (Y < 214)


def picture(*parts):
    """Label image with a strut across it, and where space shows."""
    lab = np.zeros((505, 1024), np.int32)
    for k, m in enumerate(parts, 1):
        lab[m & ~STRUT] = k
    return lab, ((lab == 0) & ~STRUT).astype(np.uint8)


def test_a_rock_cut_by_a_strut_is_one():
    d = disc(500, 190, 90)
    lab, space = picture(d & (Y <= 200), d & (Y >= 214))
    assert rocks.bridge(lab, space) == 1 and len(np.unique(lab)) == 2
    assert (lab > 0).sum() > .98 * d.sum()               # the gap is filled in


def test_a_piece_cut_again_by_a_line_joins_too():
    d = disc(500, 207, 150)
    lab, space = picture(d & (Y <= 200), d & (Y >= 214) & (X < 420), d & (Y >= 214) & (X > 424))
    assert rocks.bridge(lab, space) == 2 and len(np.unique(lab)) == 2


def test_two_rocks_stay_two():
    lab, space = picture(disc(500, 130, 80), disc(560, 300, 100))        # both reach the strut, but side by side
    assert rocks.bridge(lab, space) == 0
    big, small = disc(500, 120, 130), disc(470, 235, 36)                 # a small one below a big one
    lab, space = picture(big & (Y <= 200), small & (Y >= 214))
    assert rocks.bridge(lab, space) == 0


def test_space_between_two_rocks_keeps_them_apart():
    lab, _ = picture(disc(500, 120, 70), disc(500, 295, 70))             # one above the other, neither touches the strut
    assert rocks.bridge(lab, ((lab == 0) & ~STRUT).astype(np.uint8)) == 0
