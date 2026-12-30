"""Runs every compiled part once with made-up data. numba compiles on first use, half a minute in all, and keeps the result on disk."""
import cv2
import numpy as np
from . import reloc, rocks, stars
from .camera import F, project
from .sfm import Sfm


def up():
    g = np.random.default_rng(0)
    X = np.c_[g.uniform(-600, 600, 60), g.uniform(-300, 300, 60), g.uniform(700, 1500, 60)]
    s, R, ids = Sfm(), np.eye(3), np.arange(60)
    for k in range(11):                                  # ship path and points
        C = np.array([12.0 * k, 0, 5.0 * k])
        s.add(.4 * k, R, ids, project(X - C)[0], None, [(-C / max(np.linalg.norm(C), 1), np.eye(3) * 1e5)], (float(np.linalg.norm(C)), 5.0),
              [(1, X[0], np.eye(3) / 400, (X[0] - C) / np.linalg.norm(X[0] - C), .01)], (C, 20.0), (X[1], float(np.linalg.norm(X[1] - C)), 10.0))
    many = np.c_[g.uniform(-600, 600, 400), g.uniform(-300, 300, 400), g.uniform(700, 1500, 400)]
    s = Sfm()
    for k in range(9):                                   # more points than are solved at once
        C = np.array([12.0 * k, 0, 5.0 * k])
        s.add(.4 * k, R, np.arange(400), project(many - C)[0], None, [], None, [], (C, 20.0))
    r = np.full(60, 80.0)
    d = X / np.linalg.norm(X, axis=1)[:, None]           # the ship's place from mapped rocks
    reloc.relocate(d, F * r / np.linalg.norm(X, axis=1), X, r, np.full(60, 20.0), np.zeros(3), np.eye(3) * 1e4)
    sky = np.c_[g.uniform(-.5, .5, (150, 2)), np.ones(150)]
    sky /= np.linalg.norm(sky, axis=1)[:, None]
    stars.overlap(sky[:40], np.ones(40), sky, np.ones(150))
    t = stars.StarTracker()
    t.cat, t.hits = sky, np.full(150, 6.0)
    t._search(np.eye(3), sky[:40], .1)
    half = np.zeros((576, 1024, 3), np.uint8)            # outlines
    yy, xx = np.mgrid[:576, :1024]
    mask = ((yy - 280) ** 2 + (xx - 500) ** 2 < 80 ** 2).astype(np.uint8)
    half[mask > 0] = 0, 160, 0
    rocks.split(half, mask)
    one = np.zeros((40, 40), np.int32)
    one[10:20, 10:20] = 1
    rocks._spread(one, np.ones((40, 40), np.uint8), np.ones((40, 40), np.int32))
    ball = ((yy - 200) ** 2 + (xx - 500) ** 2 < 80 ** 2) & (abs(yy - 200) > 5)      # a rock behind a strut, lying and upright
    for m in (ball, ball[:, 300:876].T):
        parts = cv2.connectedComponents(m.astype(np.uint8))[1]
        rocks.bridge(parts, 1 - cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)))
