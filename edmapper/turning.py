"""How the ring turns, measured in one flight.

All rocks circle the planet together. Seen from a ship that stands still among them, the whole field turns slowly against the stars, near
rocks and far ones alike. The game's journal gives the speed of that turning (Engine.rate), so only its axis is unknown: ten seconds of
standing still show it to about ten degrees, and every stop adds to it. Without it, rocks mapped at a new place drift away from
their marks, a degree in a minute."""
import numpy as np
from .camera import F, rays

LONG = 40.0                              # s: longest piece worked out at once
CREEP = 0.3                              # m/s: how fast a ship can drift with a gauge that shows 0
SURE = 0.25                              # rad: how well the axis must be known to be used
_I, _E = np.triu_indices(3), np.eye(3)


class Turning:
    def __init__(self, rate=None):
        self.rate, self.N, self.b = rate, np.zeros((3, 3)), np.zeros(3)      # information about the turning from the stops before
        self.tracks, self.begun, self.last, self.asked = [], None, -1e9, 0.0

    def see(self, t, R, det, still):
        """R: camera -> stars. still: does the gauge show 0? None: it was not read."""
        if still is False or t - self.last > 3 or self.begun is not None and t - self.begun > LONG:
            self._close()
        if not still:
            return
        self.begun, self.last = t if self.begun is None else self.begun, t
        D = det[det["clean"] & (det["r"] > 6) & (det["r"] < 120)]
        if not len(D):
            return
        d, r = rays(np.stack([D["u"], D["v"]], 1).astype(float)) @ R.T, np.array(D["r"], float)
        self.tracks = [k for k in self.tracks if t - k[-1][0] < 3 or k[-1][0] - k[0][0] > 4]
        used = np.zeros(len(D), bool)
        live = [k for k in self.tracks if t - k[-1][0] < 3]
        if live:
            e = np.arccos(np.clip(np.array([k[-1][1] for k in live]) @ d.T, -1, 1)) * F
            q = np.array([k[-1][2] for k in live])
            e[(e > 4 + .05 * r) | (np.abs(np.log(r[None] / q[:, None])) > .25)] = np.inf
            for i in np.argsort(e.min(1)):
                j = int(e[i].argmin())
                if np.isfinite(e[i, j]) and not used[j]:
                    live[i].append((t, d[j], r[j])); used[j] = True
        self.tracks += [[(t, d[j], r[j])] for j in np.flatnonzero(~used)]

    def _piece(self):
        """(information, information times turning) from the present stop."""
        H, B, y, w = [], [], [], []
        for k in self.tracks:
            if len(k) < 8 or k[-1][0] - k[0][0] < 4:
                continue
            k = k[::len(k) // 30 + 1]
            t, D, r = np.array([q[0] for q in k]), np.array([q[1] for q in k]), float(np.median([q[2] for q in k]))
            t = t - t.mean(); c = np.ones(len(t))
            for _ in range(4):
                m = (c[:, None] * D).sum(0) / c.sum(); s = t - (c * t).sum() / c.sum()
                v = (c * s) @ D / (c * s * s).sum()
                c = 1 / (1 + (np.linalg.norm(D - m - s[:, None] * v, axis=1) * F / (.5 + .03 * r)) ** 2)
            m = m / np.linalg.norm(m); P = _E - np.outer(m, m)
            H.append(P @ np.array([[0, m[2], -m[1]], [-m[2], 0, m[0]], [m[1], -m[0], 0]]))
            B.append(-P * r / (80 * F)); y.append(P @ v); w.append(((t[-1] - t[0]) * F / (1 + .08 * r)) ** 2)      # a rock of typical size is that far away
        if len(H) < 6:
            return None
        X, y, w = np.concatenate([np.array(H), np.array(B)], 2), np.array(y), np.array(w); u = w
        far = np.diag([(1e-3) ** -2.0] * 3 + [CREEP ** -2.0] * 3)
        for _ in range(15):
            N = np.einsum("nki,nkj,n->ij", X, X, u) + far; b = np.einsum("nki,nk,n->i", X, y, u)
            u = w / (1 + (np.linalg.norm(y - X @ np.linalg.solve(N, b), axis=1) ** 2 * w / 2.25)) ** 2
        G = N[:3, 3:] @ np.linalg.inv(N[3:, 3:])           # the drift of the ship is of no interest
        return N[:3, :3] - G @ N[3:, :3] - _E * 1e6, b[:3] - G @ b[3:]

    def _close(self):
        p = self._piece() if self.tracks else None
        if p is not None:
            self.N, self.b = self.N + p[0], self.b + p[1]
        self.tracks, self.begun = [], None

    def result(self, t):
        """(rotation vector as Engine.w has it, its information) once it is known well enough; asked again every few seconds."""
        if not self.rate or t - self.asked < 4:
            return None
        self.asked = t
        p = self._piece() if self.tracks else None
        N, b = (self.N, self.b) if p is None else (self.N + p[0], self.b + p[1])
        if not b.any():
            return None
        best = None
        for a in (*_E, *-_E):
            w = a * self.rate
            for _ in range(30):                            # best on the sphere of that speed
                w = w + np.linalg.solve(N + _E * np.trace(N) * .1, b - N @ w); w *= self.rate / np.linalg.norm(w)
            c = w @ N @ w - 2 * b @ w
            if best is None or c < best[0]:
                best = c, w
        c, w = best; n = w / self.rate
        side = np.linalg.svd(n[None])[2][1:]               # the two directions in which the axis can be wrong
        sd = 1 / np.sqrt(max(np.linalg.eigvalsh(side @ N @ side.T)[0], 1e-9)) / self.rate
        return (-w, N) if sd < SURE and c < -25 else None
