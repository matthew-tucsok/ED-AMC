"""Corners in the surface texture of the rocks, followed from frame to frame. They feed the photogrammetry in sfm.py."""
import cv2
import numpy as np
from .camera import project, rays

LK = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
LOW = 392                    # half-size rows below this are cockpit
TURN, STUCK, CELL, BAN = 12, 0.25, 16, 4.0      # cockpit parts: see _cockpit()
SHARE, BIG = 20, 28          # corners a big rock should have, and how big (radius, px) it has to be


def even(g):
    """The same contrast on dark and bright rocks, in shadow and in fog."""
    h, w = g.shape
    wide = lambda a: cv2.resize(cv2.GaussianBlur(cv2.resize(a, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (0, 0), 2.2), (w, h))      # as good as a blur over 9 pixels
    x = g.astype(np.float32)
    d = x - wide(x)
    s = cv2.sqrt(wide(cv2.multiply(d, d)))
    return cv2.convertScaleAbs(cv2.max(cv2.divide(d, s + 2.2, scale=42) + 128, 0))


class Points:
    def __init__(self, n=900):
        self.n, self.next = n, 0
        self.clear()

    def clear(self):
        self.p, self.ids, self.off, self.prev = np.zeros((0, 2), np.float32), np.zeros(0, int), np.zeros(0, int), None
        self.p0, self.d0 = np.zeros((0, 2), np.float32), np.zeros((0, 3))        # where each point was first seen: pixel and star direction
        self.ban = np.full((40, 64), -1e9)               # until when no new points are taken from a cell of the picture

    def _keep(self, m):
        self.p, self.ids, self.off, self.p0, self.d0 = self.p[m], self.ids[m], self.off[m], self.p0[m], self.d0[m]

    def _cockpit(self, t, R):
        """Struts and glare taken for rocks stay where they are on the screen while the ship turns; everything outside moves."""
        if not len(self.p):
            return
        q, front = project(self.d0 @ R)
        turned, moved = np.linalg.norm((q - .5) / 2 - self.p0, axis=1), np.linalg.norm(self.p - self.p0, axis=1)
        m = (moved < STUCK * turned) & (turned > TURN) | ~front
        if m.any():
            c = (self.p[m] / CELL).astype(int)
            self.ban[c[:, 1], c[:, 0]] = t + BAN
            self._keep(~m)

    def _add(self, c, R, x0=0, y0=0):
        if c is None:
            return
        n = (c[:, 0] + [x0, y0]).astype(np.float32)
        self.p0, self.d0 = np.vstack([self.p0, n]), np.vstack([self.d0, rays(n * 2 + .5) @ R.T])
        self.p = np.vstack([self.p, c[:, 0] + [x0, y0]]).astype(np.float32)
        self.off = np.r_[self.off, np.zeros(len(c), int)]
        self.ids = np.r_[self.ids, np.arange(self.next, self.next + len(c))]
        self.next += len(c)

    def update(self, t, gray, lab, det, R):
        """gray: half-size green channel, lab: rock labels, det: rocks, R: camera -> stars.
        Returns (ids, canonical pixels, rock label under each point)."""
        gray = even(gray)
        if self.prev is not None and t - self.prev[2] > 1.2:
            self.clear()
        if self.prev is not None and len(self.p):
            g0, R0, _ = self.prev
            g = project(rays(self.p * 2 + .5) @ (R.T @ R0).T)[0]
            g = ((g - .5) / 2).astype(np.float32)[:, None]
            q, ok, _ = cv2.calcOpticalFlowPyrLK(g0, gray, self.p[:, None], g.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
            b, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, g0, q, self.p[:, None].copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **LK)
            q = q[:, 0]
            m = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(b[:, 0] - self.p, axis=1) < .5)
            m &= (q[:, 0] > 4) & (q[:, 1] > 4) & (q[:, 0] < gray.shape[1] - 5) & (q[:, 1] < LOW)
            p, ids, off, keep = q[m], self.ids[m], self.off[m], m
            xy = p.astype(int)
            off = np.where(lab[xy[:, 1], xy[:, 0]] > 0, 0, off + 1)      # an outline that flickers does not end a point
            m = off < 5
            k = np.flatnonzero(keep)[m]
            self.p, self.ids, self.off, self.p0, self.d0 = p[m], ids[m], off[m], self.p0[k], self.d0[k]
            self._cockpit(t, R)
        xy = self.p.astype(int)
        free = cv2.resize((self.ban < t).astype(np.uint8), None, fx=CELL, fy=CELL, interpolation=cv2.INTER_NEAREST)[:gray.shape[0], :gray.shape[1]]
        have = np.bincount(lab[xy[:, 1], xy[:, 0]], minlength=int(lab.max()) + 1)
        for q in sorted((q for q in det if q["r"] > BIG), key=lambda q: -q["r"])[:25]:          # big rocks get their share first
            if have[q["k"]] >= 0.7 * SHARE:
                continue
            r = int(q["r"] / 2 * 1.5) + 4
            x0, y0 = max(int(q["u"] / 2) - r, 2), max(int(q["v"] / 2) - r, 2)
            x1, y1 = min(x0 + 2 * r, gray.shape[1] - 2), min(y0 + 2 * r, LOW)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            m = cv2.erode(((lab[y0:y1, x0:x1] == q["k"]) & (free[y0:y1, x0:x1] > 0)).astype(np.uint8), np.ones((5, 5), np.uint8))
            p = self.p
            for x, y in p[(p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)].astype(int):
                m[max(y - y0 - 4, 0):max(y - y0 + 5, 0), max(x - x0 - 4, 0):max(x - x0 + 5, 0)] = 0
            self._add(cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], int(SHARE - have[q["k"]]), .01, 5, mask=m, blockSize=5), R, x0, y0)
        if len(self.p) < self.n * .85:
            m = ((lab > 0) & (free > 0)).astype(np.uint8)
            m[LOW:] = 0; m[:, :60] = 0; m[:, -60:] = 0
            m = cv2.erode(m, np.ones((3, 3), np.uint8))
            for x, y in self.p.astype(int):
                m[max(y - 5, 0):y + 6, max(x - 5, 0):x + 6] = 0
            self._add(cv2.goodFeaturesToTrack(gray, self.n - len(self.p), .01, 6, mask=m, blockSize=5), R)
        self.prev = gray, R.copy(), t
        xy = self.p.astype(int)
        return self.ids.copy(), self.p * 2 + .5, lab[xy[:, 1], xy[:, 0]].astype(int)
