"""The small navigation compass left of the scanner: an orange ring with a dot that always points to the target, wherever the
ship points. Filled dot: target ahead. Hollow dot: target behind. Coarser than the marker (a degree or two), but never out of view."""
import cv2
import numpy as np
from .camera import rays
from .solve import rot

AREA = (600, 980, 770, 1010)                 # u0, u1, v0, v1: where it can be, whatever the head sway
RADII = np.arange(26.0, 33.1, 0.5)           # px, of the bright ring


def _ring(r, half=38):
    y, x = np.mgrid[-half:half + 1, -half:half + 1].astype(np.float32)
    d = np.hypot(x, y)
    k = np.exp(-((d - r) / 1.3) ** 2) - 0.55 * np.exp(-((d - r + 5) / 2.0) ** 2)
    k[d > r + 4] = 0
    k -= k.mean()
    return k / np.linalg.norm(k)


_K = _ring(29.0)
_A = np.linspace(0, 2 * np.pi, 72, endpoint=False)
_CS = np.c_[np.cos(_A), np.sin(_A)]


def _dots(n=6):
    """Finds a dot, filled or not (mean inside minus mean around it), and what its outline and its middle look like."""
    y, x = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
    d = np.hypot(x, y)
    soft = lambda a, b: np.clip(d - a + .5, 0, 1) * np.clip(b - d + .5, 0, 1)
    out = soft(5.0, 6.5)
    unit = lambda a: a / a.sum()
    return unit(soft(-1, 4.3)) - unit(out), unit(soft(2.2, 3.8)), unit(soft(-1, 1.0)), unit(out)


_DOT = _dots()


def find_ring(img, near=None):
    """(u, v, radius, share of the ring seen) or None. near: (u, v) where it was last, looked at first."""
    u0, u1, v0, v1 = AREA
    if near is not None:
        u0, v0 = max(int(near[0]) - 60, u0), max(int(near[1]) - 60, v0)
        u1, v1 = min(u0 + 120, u1), min(v0 + 120, v1)
    c = img[v0:v1, u0:u1]
    b, g, r = cv2.split(c)
    o = cv2.min(cv2.subtract(r, b), 160).astype(np.float32)          # orange whatever lies behind it
    p = cv2.copyMakeBorder(o, 12, 12, 0, 0, cv2.BORDER_CONSTANT)
    m = cv2.filter2D(p, -1, _K)[12:-12]
    q = cv2.dilate(m, np.ones((15, 15)))
    best = None
    ys, xs = np.nonzero((m == q) & (m > 0.35 * m.max()) & (m > 150))
    for i in np.argsort(-m[ys, xs])[:6]:
        C, R = np.array([xs[i], ys[i]], float), 29.0
        ok = None
        for _ in range(4):                                             # brightest point along each spoke, then a circle through them
            s = np.arange(R - 5, R + 5.01, 0.5)
            P = C + _CS[:, None] * s[None, :, None]
            z = cv2.remap(o, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR)
            j = z.argmax(1)
            h = z[np.arange(72), j]
            ok = (h > 45) & (j > 0) & (j < len(s) - 1)
            if ok.sum() < 30:
                break
            E = P[np.arange(72), j]
            for _ in range(3):
                a = np.c_[E[ok], np.ones(ok.sum())]
                w = np.linalg.lstsq(a, -(E[ok] ** 2).sum(1), rcond=None)[0]
                C = -w[:2] / 2
                R = np.sqrt(max(C @ C - w[2], 0))
                e = np.abs(np.linalg.norm(E - C, axis=1) - R)
                ok = (h > 45) & (e < 1.5)
                if ok.sum() < 30:
                    break
            if ok.sum() < 30 or not 25 < R < 34:
                break
        if ok is not None and ok.sum() >= 40 and 25 < R < 34 and (best is None or ok.sum() > best[3] * 72):
            best = (C[0] + u0, C[1] + v0, R, ok.mean())
    return best


def read_compass(img, near=None):
    """(ring u, v, radius, dot dx, dy as a share of the radius, +1 ahead / -1 behind) or None. The last three are None, None, 0 when only the ring was found."""
    q = find_ring(img, near) if near is not None else None
    q = q or find_ring(img)
    if q is None:
        return None
    u, v, R, _ = q
    x0, y0 = max(int(u) - 42, 0), max(int(v) - 42, 0)
    c = img[y0:y0 + 85, x0:x0 + 85].astype(np.float32)
    if min(c.shape[:2]) < 60:
        return None
    cy = np.clip(cv2.min(c[..., 0], c[..., 1]) - c[..., 2], 0, 160)       # cyan: more blue and green than red
    blue = c[..., 0]                                                       # the orange ring has none, so it cannot pull the dot aside
    m, tint = cv2.filter2D(blue, -1, _DOT[0]), cv2.dilate(cv2.blur(cy, (9, 9)), np.ones((5, 5), np.uint8))
    m[tint < 0.15 * tint.max()] = -1e3
    yy, xx = np.mgrid[:c.shape[0], :c.shape[1]]
    m[np.hypot(xx + x0 - u, yy + y0 - v) > R + 3] = -1e3
    i, j = np.unravel_index(m.argmax(), m.shape)
    if m[i, j] < 12 or tint[i, j] < 1 or not (6 < i < m.shape[0] - 7 and 6 < j < m.shape[1] - 7) or m[np.hypot(xx - j, yy - i) > 8].max() > 0.6 * m[i, j]:
        return u, v, R, None, None, 0
    q = blue[i - 6:i + 7, j - 6:j + 7]
    around = (q * _DOT[3]).sum()
    side = 1 if (q * _DOT[2]).sum() - around > 0.8 * ((q * _DOT[1]).sum() - around) else -1
    px = lambda a, b, c: 0.5 * (a - c) / min(a - 2 * b + c, -1e-6)          # top of a parabola through three pixels
    x, y = j + np.clip(px(m[i, j - 1], m[i, j], m[i, j + 1]), -.5, .5), i + np.clip(px(m[i - 1, j], m[i, j], m[i + 1, j]), -.5, .5)
    return u, v, R, (x + x0 - u) / R, (y + y0 - v) / R, side


class Compass:
    """Direction to the target in the camera frame. The dot stands at the sine of the angle from the ship's nose (checked out to 55
    degrees on 995 frames). The camera sways a little against the ship; where the compass stands in the picture tells by how much."""
    REST = rays([[790, 882]])[0]
    NOSE = np.array([0.006, 0.011, 0.007])
    NOISE = 0.024                                                      # of the dot's place, as a share of the radius

    def __init__(self):
        self.near, self.fix, self.n = None, np.zeros(3), 0

    def read(self, img):
        q = read_compass(img, self.near)
        self.near = q and q[:2]
        return q

    def direction(self, q):
        """(unit direction in the camera frame, 3x3 information across it, for a target at distance 1)."""
        u, v, _, x, y, side = q
        r = min(np.hypot(x, y), 0.9995)
        c = np.sqrt(1 - r * r)
        f = min(1.0, r / max(np.hypot(x, y), 1e-9))
        d = np.array([x * f, y * f, c * side])
        a = np.clip(rays([[u, v]])[0] - self.REST, -0.12, 0.12)
        Q = rot(self.fix) @ rot(np.array([-0.78 * a[1], 0.51 * a[0], -0.15 * a[0] - 0.02 * a[1]])) @ rot(self.NOSE)
        ph = np.array([-y, x, 0]) / max(np.hypot(x, y), 1e-9) if r > 1e-3 else np.array([1.0, 0, 0])
        ra = np.cross(ph, d)                                           # the way the angle from the nose grows
        s0, s1 = self.NOISE, min(self.NOISE / max(c, 0.12), 0.2)       # near the rim the dot hardly moves with the angle
        return Q @ d, Q @ (np.outer(ph, ph) / s0 ** 2 + np.outer(ra, ra) / s1 ** 2) @ Q.T

    def learn(self, d, true):
        """The marker shows the exact direction: other ships may have their compass elsewhere."""
        if d @ true > np.cos(0.25) and true[2] > 0.8:
            self.n += 1
            self.fix = np.clip(self.fix + max(0.01, 0.2 / self.n) * np.cross(d, true), -0.12, 0.12)
