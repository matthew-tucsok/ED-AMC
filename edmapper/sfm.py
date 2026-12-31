"""Ship path, surface points and rocks in one calculation (photogrammetry with a known camera direction).

The stars give the camera's rotation, so only positions are unknown: where the ship was at the last few key frames and where the tracked
texture points lie. Everything that is measured pulls on them together: the pixels of the points, known rocks seen again, the beacon's
marker, compass and distance, and the speed gauge. Texture needs no whole outlines, so struts and text in front of a rock do no harm.
Frame: the ring's, beacon at the origin."""
import numba as nb
import numpy as np
from .camera import F, rays


@nb.njit(cache=True, fastmath=True, nogil=True)
def _cost(C, X, fi, pi, D, sg, X0, I0, L, sL, nv, sn, dt, sS, bi, bd, bI, ri, rr, rs, rp, c0, i0, soft):
    """Total robust error; the parts are described in _solve."""
    s = 0.0
    for q in range(len(fi)):
        v0, v1, v2 = X[pi[q], 0] - C[fi[q], 0], X[pi[q], 1] - C[fi[q], 1], X[pi[q], 2] - C[fi[q], 2]
        r = max(np.sqrt(v0 * v0 + v1 * v1 + v2 * v2), 5.0)
        a, b, c = v0 / r - D[q, 0], v1 / r - D[q, 1], v2 / r - D[q, 2]
        s += soft * np.log1p((a * a + b * b + c * c) / (soft * sg[q] * sg[q]))
    for k in range(len(X)):
        for a in range(3):
            for b in range(3):
                s += (X[k, a] - X0[k, a]) * I0[k, a, b] * (X[k, b] - X0[k, b])
    for a in range(len(L)):
        l = np.sqrt(((C[a + 1] - C[a]) ** 2).sum())
        s += ((l - L[a]) / sL[a]) ** 2
        if sn[a] > 0:
            e2 = 0.0
            for k in range(3):
                e2 += (C[a + 1, k] - C[a, k] - nv[a, k]) ** 2
            s += 2 * np.log1p(e2 / (2 * sn[a] ** 2))
    for a in range(len(L) - 1):
        for k in range(3):
            e = ((C[a + 2, k] - C[a + 1, k]) - (C[a + 1, k] - C[a, k]) * dt[a + 1] / dt[a]) / sS[a]
            s += e * e
    for q in range(len(bi)):
        c = C[bi[q]]; r = max(np.sqrt((c ** 2).sum()), 20.0)
        e = bd[q] + c / r
        s += 25 * np.log1p((e @ bI[q] @ e) / 25)
    for q in range(len(ri)):
        r = np.sqrt(((C[ri[q]] - rp[q]) ** 2).sum())
        s += 100 * np.log1p(((r - rr[q]) / rs[q]) ** 2 / 100)
    e = C[0] - c0
    return s + e @ i0 @ e


@nb.njit(cache=True, fastmath=True, nogil=True)
def _inv3(A):
    a, b, c, d, e, f = A[0, 0], A[0, 1], A[0, 2], A[1, 1], A[1, 2], A[2, 2]
    x, y, z = d * f - e * e, c * e - b * f, b * e - c * d
    t = a * x + b * y + c * z
    O = np.empty((3, 3))
    O[0, 0], O[0, 1], O[0, 2] = x / t, y / t, z / t
    O[1, 0], O[1, 1], O[1, 2] = O[0, 1], (a * f - c * c) / t, (b * c - a * e) / t
    O[2, 0], O[2, 1], O[2, 2] = O[0, 2], O[1, 2], (a * d - b * b) / t
    return O


@nb.njit(cache=True, fastmath=True, nogil=True)
def _solve(C, X, fi, pi, D, sg, X0, I0, L, sL, nv, sn, dt, sS, bi, bd, bI, ri, rr, rs, rp, c0, i0, steps, soft):
    """Levenberg-Marquardt. C (m,3) ship, X (n,3) points; fi, pi, D, sg: frame, point (sorted), direction, noise (radians) of every sight;
    X0, I0: what was known of the points; L, sL: way between frames by the gauge; nv, sn: the same
    way along the nose, where ships mostly go (a weak hint that a real sideways flight overrules); dt, sS: smoothness; b*: directions to the beacon
    with information; r*: distances to the points rp (the beacon or a landed limpet); c0, i0: what is known of the first position. soft: sights off by more than sqrt(soft) sigma lose weight. Returns (C, X, point covariances, H, cost)."""
    m, n = len(C), len(X)
    first = np.searchsorted(pi, np.arange(n + 1))
    lam, cost = 1e-3, _cost(C, X, fi, pi, D, sg, X0, I0, L, sL, nv, sn, dt, sS, bi, bd, bI, ri, rr, rs, rp, c0, i0, soft)
    H = np.zeros((3 * m, 3 * m)); W = np.empty((len(fi), 3, 3)); g3 = np.empty((len(fi), 3))
    Ai = np.empty((n, 3, 3)); gx = np.empty((n, 3))
    for step in range(steps):
        H[:] = 0
        g = np.zeros(3 * m)
        for q in range(len(fi)):
            v = X[pi[q]] - C[fi[q]]
            r = max(np.sqrt((v ** 2).sum()), 5.0)
            u = v / r
            e = u - D[q]
            w = 1 / (1 + (e ** 2).sum() / (soft * sg[q] ** 2)) / sg[q] ** 2 / r
            eu = e[0] * u[0] + e[1] * u[1] + e[2] * u[2]
            for a in range(3):
                g3[q, a] = w * (e[a] - eu * u[a])
                for b in range(3):
                    W[q, a, b] = w / r * ((1.0 if a == b else 0.0) - u[a] * u[b])
        for k in range(n):
            A, y = I0[k].copy(), I0[k] @ (X[k] - X0[k])
            for q in range(first[k], first[k + 1]):
                A += W[q]; y += g3[q]
            t = (A[0, 0] + A[1, 1] + A[2, 2]) * 1e-7 + 1e-13
            for a in range(3):
                A[a, a] += t + lam * A[a, a]
            Ai[k] = _inv3(A); gx[k] = y
            for q in range(first[k], first[k + 1]):
                f = 3 * fi[q]
                WA = W[q] @ Ai[k]
                for a in range(3):
                    g[f + a] += -g3[q, a] + WA[a, 0] * y[0] + WA[a, 1] * y[1] + WA[a, 2] * y[2]
                    for b in range(3):
                        H[f + a, f + b] += W[q, a, b]
                for p in range(first[k], first[k + 1]):
                    h, V = 3 * fi[p], W[p]
                    for a in range(3):
                        for b in range(3):
                            H[f + a, h + b] -= WA[a, 0] * V[0, b] + WA[a, 1] * V[1, b] + WA[a, 2] * V[2, b]
        for a in range(m - 1):
            s = C[a + 1] - C[a]
            l = np.sqrt((s ** 2).sum()); h = s / max(l, 1e-6)
            if sn[a] > 0:
                e2 = 0.0
                for i in range(3):
                    e2 += (s[i] - nv[a, i]) ** 2
                w = 1 / (1 + e2 / (2 * sn[a] ** 2)) / sn[a] ** 2
                for i in range(3):
                    g[3 * a + 3 + i] += w * (s[i] - nv[a, i]); g[3 * a + i] -= w * (s[i] - nv[a, i])
                    H[3 * a + 3 + i, 3 * a + 3 + i] += w; H[3 * a + i, 3 * a + i] += w; H[3 * a + 3 + i, 3 * a + i] -= w; H[3 * a + i, 3 * a + 3 + i] -= w
            e = (l - L[a]) / sL[a]; w = 1.0
            for i in range(3):
                g[3 * a + 3 + i] += w * e * h[i] / sL[a]; g[3 * a + i] -= w * e * h[i] / sL[a]
                for j in range(3):
                    z = w * h[i] * h[j] / sL[a] ** 2
                    H[3 * a + 3 + i, 3 * a + 3 + j] += z; H[3 * a + i, 3 * a + j] += z; H[3 * a + 3 + i, 3 * a + j] -= z; H[3 * a + i, 3 * a + 3 + j] -= z
        for a in range(m - 2):
            k = dt[a + 1] / dt[a]; J = (k, -1 - k, 1.0)
            for i in range(3):
                e = (J[0] * C[a, i] + J[1] * C[a + 1, i] + C[a + 2, i]) / sS[a] ** 2
                for b in range(3):
                    g[3 * (a + b) + i] += J[b] * e
                    for c in range(3):
                        H[3 * (a + b) + i, 3 * (a + c) + i] += J[b] * J[c] / sS[a] ** 2
        for q in range(len(bi)):
            c, f = C[bi[q]], 3 * bi[q]
            r = max(np.sqrt((c ** 2).sum()), 20.0); u = c / r
            e = bd[q] + u; Ie = bI[q] @ e; w = 1 / (1 + (e @ Ie) / 25)
            P = (np.eye(3) - np.outer(u, u)) / r
            g[f:f + 3] += w * (P @ Ie); H[f:f + 3, f:f + 3] += w * (P @ bI[q] @ P)
        for q in range(len(ri)):
            c, f = C[ri[q]] - rp[q], 3 * ri[q]
            r = max(np.sqrt((c ** 2).sum()), 1.0); u = c / r
            e = (r - rr[q]) / rs[q]; w = 1 / (1 + e * e / 100)
            g[f:f + 3] += w * e * u / rs[q]; H[f:f + 3, f:f + 3] += w * np.outer(u, u) / rs[q] ** 2
        g[:3] += i0 @ (C[0] - c0); H[:3, :3] += i0
        B = H.copy()
        for a in range(3 * m):
            B[a, a] += lam * H[a, a] + 1e-9
        d = np.linalg.solve(B, -g).reshape(m, 3)
        C2, X2 = C + d, X.copy()
        for k in range(n):
            y = -gx[k]
            for q in range(first[k], first[k + 1]):
                y = y + W[q] @ d[fi[q]]
            z = Ai[k] @ y
            l = np.sqrt((z ** 2).sum()); far = 0.6 * np.sqrt(((X[k] - C[m - 1]) ** 2).sum()) + 5
            X2[k] += z * min(1.0, far / max(l, 1e-9))
        c2 = _cost(C2, X2, fi, pi, D, sg, X0, I0, L, sL, nv, sn, dt, sS, bi, bd, bI, ri, rr, rs, rp, c0, i0, soft)
        if c2 < cost:
            small = cost - c2 < 3e-4 * cost
            C, X, cost, lam = C2, X2, c2, max(lam / 6, 1e-6)
            if small:
                break
        else:
            lam *= 8
            if lam > 1e4:
                break
    return C, X, Ai, H, cost


@nb.njit(cache=True, fastmath=True, nogil=True)
def _where(C, X, D, sg, C1, way, sw, b, bI, r, rs, soft):
    """One position from points with known places: C start, C1 the last position, way and sw the flown distance, b, bI direction to the
    beacon with information (zero if unknown), r, rs its distance (rs 0 if unknown). Returns (position, error)."""
    C = C.copy(); cost = 1e300
    for step in range(12):
        A, g, c = np.eye(3) * 1e-6, np.zeros(3), 0.0
        for q in range(len(X)):
            v = X[q] - C; l = max(np.sqrt((v ** 2).sum()), 5.0); u = v / l; e = u - D[q]
            z = (e ** 2).sum() / (soft * sg ** 2); c += soft * np.log1p(z); w = 1 / (1 + z) / (sg * l) ** 2
            eu = (e * u).sum()
            for i in range(3):
                g[i] += w * l * (e[i] - eu * u[i])
                for j in range(3):
                    A[i, j] += w * ((1.0 if i == j else 0.0) - u[i] * u[j])
        s = C - C1; l = np.sqrt((s ** 2).sum()); h = s / max(l, 1e-6); e1 = (l - way) / sw
        c += e1 * e1; A += np.outer(h, h) / sw ** 2; g -= h * e1 / sw
        l = max(np.sqrt((C ** 2).sum()), 20.0); u = C / l
        eb = b + u; Ie = bI @ eb; z = (eb @ Ie) / 25; c += 25 * np.log1p(z); w = 1 / (1 + z); P = (np.eye(3) - np.outer(u, u)) / l
        A += w * (P @ bI @ P); g -= w * (P @ Ie)
        if rs > 0:
            e2 = (l - r) / rs; c += 25 * np.log1p(e2 * e2 / 25); w = 1 / (1 + e2 * e2 / 25); A += w * np.outer(u, u) / rs ** 2; g -= w * u * e2 / rs
        if step > 3 and c > 0.999 * cost:
            break
        cost = c
        C = C + np.linalg.solve(A, g)
    return C, cost


@nb.njit(cache=True, fastmath=True, nogil=True)
def _place(X, C, fi, pi, D, sg, steps):
    """Points only, for a known path. X is changed in place; returns their covariances."""
    n = len(X); first = np.searchsorted(pi, np.arange(n + 1)); O = np.empty((n, 3, 3))
    for k in range(n):
        lam, cost = 1e-3, 1e300
        x = X[k].copy(); A = np.zeros((3, 3)); y = np.zeros(3); A2 = A; y2 = y; keep = x
        for step in range(steps + 1):
            A2, y2, c = np.zeros((3, 3)), np.zeros(3), 0.0
            for q in range(first[k], first[k + 1]):
                v = x - C[fi[q]]; l = max(np.sqrt((v ** 2).sum()), 5.0); u = v / l; e = u - D[q]
                z = (e ** 2).sum() / (4 * sg[q] ** 2); c += np.log1p(z); w = 1 / (1 + z) / (sg[q] * l) ** 2; eu = (e * u).sum()
                for i in range(3):
                    y2[i] += w * l * (e[i] - eu * u[i])
                    for j in range(3):
                        A2[i, j] += w * ((1.0 if i == j else 0.0) - u[i] * u[j])
            if c < cost:
                done = cost - c < 1e-4 * c
                cost, keep, A, y, lam = c, x, A2, y2, lam / 5
                if done:
                    break
            else:
                lam *= 10
            t = (A[0, 0] + A[1, 1] + A[2, 2]) * 1e-7 + 1e-13
            B = A.copy()
            for i in range(3):
                B[i, i] += t + lam * A[i, i]
            d = _inv3(B) @ y; l = np.sqrt((d ** 2).sum()); v = keep - C[-1]; far = 0.6 * np.sqrt((v ** 2).sum()) + 5
            x = keep - d * min(1.0, far / max(l, 1e-9))
        t = (A[0, 0] + A[1, 1] + A[2, 2]) * 1e-7 + 1e-13
        for i in range(3):
            A[i, i] += t
        X[k] = keep; O[k] = _inv3(A)
    return O


SPIN = 0.012              # rad/s: how fast the face of a rock turns, typically


class Sfm:
    """Feed key frames about every 0.4 s; `C` is the ship, `rocks` the rocks found at the last key frame."""
    SPAN, GAP = 9, 0.25                      # key frames in the window, s between them
    PX = 1.3 / F                             # noise of a tracked corner
    LEAST = 2                                # sights that make a point
    MOTION = 250                             # points that settle the path
    DRIFT = 0.08                             # error of a dead-reckoned way
    NOSE = 0.35                              # how far from the nose the course usually is, as a part of the speed
    WEIGHT = 15.0                            # corners share errors (sway of the camera, slow spin of rocks): count them that much less

    def __init__(self, way=0.015):
        self.K, self.way = [], way
        self.X, self.X0, self.I0 = {}, {}, {}            # points in the window by id: place; place and information from before the window
        self.C, self.cov, self.prior, self.restarts = None, None, None, 0
        self.tries, self.turns, self.level, self.fit = 0, 0, 0.5, 0.0
        self.jump, self.agreed, self.drift = None, -1e9, 0.0      # last correction; last time a distance fitted; how far off we may be by now
        self.marked, self.back = -1e9, []                # when the marker was last in view; its first sights after a break
        self.adrift = None                               # since when the ship may be anywhere: unseen for a while, nothing has told the place yet
        self.sd, self.now, self.off = {}, np.eye(3) * 100.0 ** 2, []
        self.log, self.shared = [], None                 # (t, error^2 of the ship's place); how the last correction is shared out

    def ready(self, t):
        return not self.K or t - self.K[-1]["t"] >= self.GAP

    def turn(self, S):
        """The frame of reference turned by S."""
        f = lambda I: S @ I @ S.T
        for k in self.K:
            k["R"], k["C"], k["d"] = S @ k["R"], S @ k["C"], k["d"] @ S.T
            k["b"] = [(S @ d, f(I)) for d, I in k["b"]]
            k["m"] = [(i, S @ X, f(I), S @ d, s) for i, X, I, d, s in k["m"]]
            k["l"] = k["l"] and (S @ k["l"][0], *k["l"][1:])
        self.X, self.X0, self.I0 = {i: S @ x for i, x in self.X.items()}, {i: S @ x for i, x in self.X0.items()}, {i: f(I) for i, I in self.I0.items()}
        self.C = None if self.C is None else S @ self.C
        self.prior = None if self.prior is None else (S @ self.prior[0], f(self.prior[1]))
        self.cov, self.now = None if self.cov is None else f(self.cov), f(self.now)

    def expect(self, t, way=None):
        """Where the ship should be at time t if it holds its course."""
        K = self.K
        if len(K) < 2:
            return self.C.copy()
        s, dt = K[-1]["C"] - K[-2]["C"], K[-1]["t"] - K[-2]["t"]
        l = np.linalg.norm(s) / dt * (t - K[-1]["t"])
        return K[-1]["C"] + s * ((l if way is None else way) / max(l, 1e-6) if l > 1 else 1) * (t - K[-1]["t"]) / dt

    def share(self, since):
        """The place turned out to be wrong at the last key frame; it was right at `since`. How much of that was there at the times in between?
        The error came when the place was unsure: it is shared out as the uncertainty grew. Returns a function of time, 0..1."""
        L = [a for a in self.log if a[0] >= since]
        if len(L) < 3:
            z = self.K[-1]["t"] if self.K else since + 1
            return lambda t: float(np.clip((t - since) / max(z - since, 1e-3), 0, 1))
        t, v = np.array(L).T
        v = np.minimum.accumulate(v[::-1])[::-1]         # what was measured since has put it right
        v = v - v[0] + 9 * (t - t[0]) / max(t[-1] - t[0], 1e-3)
        return lambda q: float(np.interp(q, t, v / max(v[-1], 1e-9)))

    def shift(self, D):
        """Everything known lies elsewhere by D: ship, points and all. How they lie to each other is right and stays."""
        for k in self.K:
            k["C"] = k["C"] + D
            k["m"], k["l"] = [(i, X + D, *r) for i, X, *r in k["m"]], None
        self.X, self.X0 = {i: x + D for i, x in self.X.items()}, {i: x + D for i, x in self.X0.items()}
        self.C = self.C + D
        self.prior = self.prior and (self.prior[0] + D, self.prior[1])

    def _sight(self, t, C, bearing):
        """The beacon's marker comes back into view after a while: if it is not where it should be, the ship has drifted sideways, and with it
        all that was mapped on the way. The first two sights are only compared, the third one decides. Returns the bearings to use."""
        if not len(bearing) or np.trace(bearing[0][1]) < 1e5:                  # only the compass
            return bearing
        a = -bearing[0][0]
        if t - self.marked < 4 or self.marked == -1e9:
            self.marked, self.back = t, []
            return bearing
        self.back = [q for q in self.back if t - q[0] < 3] + [(t, a * max(C @ a, 20.0) - C)]
        if len(self.back) < 3:
            return []
        D = np.median([q[1] for q in self.back], 0)
        if max(np.linalg.norm(q[1] - D) for q in self.back) < 15 + 0.5 * np.linalg.norm(D) and np.linalg.norm(D) > 10 and self.adrift is None:
            self.shift(D)
            self.jump = D, self.marked
        self.marked, self.back = t, []
        return bearing

    def _check(self, t, C, distance):
        """A distance to the beacon that does not fit is a misreading, unless it keeps coming: then the ship has drifted, and with it
        all that was mapped on the way (`jump`: by how much, since when). Returns the distance if it can be used."""
        r, rs, *sure = distance
        distance = r, rs
        n = max(np.linalg.norm(C), 1)
        h, e = C / n, n - r
        fine = 10 + 3 * rs + 0.01 * r
        self.off = [a for a in self.off if t - a[0] < 4] + [(t, e)]
        if abs(e) < fine:
            self.off, self.agreed, self.drift = [], t, 0.3 * self.drift
            return distance
        near = [e] if any(sure) else [a[1] for a in self.off if abs(a[1] - e) < 8 + 2 * rs + 0.3 * abs(e)]
        if any(sure) or len(near) >= 3 and len(near) > 0.6 * len(self.off):
            D = -h * float(np.median(near))
            self.shift(D)
            self.prior = self.prior and (self.prior[0], np.linalg.inv(np.linalg.inv(self.prior[1]) + np.eye(3) * (0.3 * abs(e)) ** 2))
            self.jump, self.off, self.agreed, self.drift, self.restarts = (D, self.agreed), [], t, 0.0, self.restarts + 1
            return distance
        return distance if abs(e) < 3 * np.sqrt(h @ self.now @ h + self.drift ** 2 + rs ** 2) else None

    def restart(self, C, sd):
        """The ship is somewhere else than thought."""
        self._clear()
        self.adrift, self.drift = None, 0.0
        self.C, self.prior, self.now, self.off = C.copy(), (C.copy(), np.eye(3) / sd ** 2), np.eye(3) * sd ** 2, []

    def add(self, t, R, ids, uv, way, bearing=(), distance=None, marks=(), start=None, limpet=None):
        """R: camera -> ring. way: metres flown since the last key frame by the gauge, or None. bearing: [(direction to beacon, 3x3 information)],
        distance: (metres, sd) or None. marks: known rocks [(name, X, information, direction, noise in radians)]. start: (position, error in
        metres) by other means, a first guess and what to go on from after a break. limpet: (place of a landed one, distance, sd)."""
        K = self.K
        if K and t - K[-1]["t"] > 3:                     # too long: a new start from the last position
            K = self._clear()
            if start is not None:
                sd = start[2] if len(start) > 2 and start[2] is not None else 30.0 + start[1]      # a ship that stood still all the while is where it was
                self.C, self.prior = start[0].copy(), (start[0].copy(), np.eye(3) / sd ** 2)
                self.adrift = t if sd > 80 else None
                self.now, self.off = np.eye(3) * sd ** 2, []
            else:
                self.prior = None if self.C is None else (self.C.copy(), np.eye(3) / (50 + 150.0) ** 2)
        if self.C is None and start is not None:
            C = start[0].copy()
            self.prior = (C.copy(), np.eye(3) / (30.0 + start[1]) ** 2)
        elif self.C is None:
            if distance is None or not len(bearing):
                return False
            C = -bearing[0][0] * distance[0]
            self.prior = (C.copy(), np.eye(3) / 100.0 ** 2)
        else:
            C = self.expect(t, way)
        self.jump, distance = None, distance if self.C is not None or distance is None else distance[:2]
        self.drift += self.DRIFT * float(np.linalg.norm(C - self.C)) if self.C is not None else 0.0
        if self.C is not None:
            bearing = self._sight(t, C, bearing)
            if self.jump is not None:
                C = C + self.jump[0]
            if distance is not None:
                first, self.jump = self.jump, None
                distance = self._check(t, C, distance)
                if self.jump is not None:
                    C = C + self.jump[0]
                    self.jump = self.jump if first is None else (self.jump[0] + first[0], min(first[1], self.jump[1]))
                else:
                    self.jump = first
        self.shared = self.jump and self.share(self.jump[1])
        d = rays(uv) @ R.T
        if K:
            C = self._start(C, K, R, ids, d, way, bearing, distance, start)
        K.append(dict(t=t, R=R, ids=ids, d=d, way=way, b=list(bearing), r=distance, m=list(marks), l=limpet, C=C))
        if len(K) > self.SPAN:
            self._drop()
        self.C = C
        if len(K) >= 3:
            self._fit()
        self.log = [a for a in self.log if t - a[0] < 180] + [(t, np.trace(self.now) / 3 + self.drift ** 2)]
        if len(K) >= 3:
            if self.adrift is not None and (np.linalg.eigvalsh(self.now)[-1] < 50.0 ** 2 or t - self.adrift > 12):
                self.adrift = None
        return True

    def _start(self, C, K, R, ids, d, way, bearing, distance, start):
        """Best first guess of the new position among a few: the last course, along the nose, backwards, where marker and distance say."""
        g = [j for j, i in enumerate(ids) if self.sd.get(i, np.inf) < np.inf]
        self.fit = 0.0
        if len(g) < 12:
            return C
        g = g[::max(1, len(g) // 150)]
        X, D, L = np.array([self.X[ids[j]] for j in g]), d[g], K[-1]["C"]
        w = float(np.linalg.norm(C - L)) if way is None else way
        b, bI = bearing[0] if len(bearing) else (np.array([0, 0, 1.0]), np.zeros((3, 3)))
        r, rs = distance if distance is not None else (0.0, 0.0)
        T = [C, L + R[:, 2] * w, L - R[:, 2] * w] + ([-b * r] if distance is not None and len(bearing) else []) + ([start[0]] if start is not None else [])
        sw = self.way * w + 0.5 if way is not None else 10 + 0.5 * w
        best = min((_where(np.asarray(c, float), X, D, self.PX * 2, L, w, sw, b, bI, r, rs, 100.0) for c in T), key=lambda q: q[1])
        e = np.linalg.norm((X - best[0]) / np.linalg.norm(X - best[0], axis=1)[:, None] - D, axis=1) / self.PX
        self.fit = float(np.median(e))
        return best[0] if np.isfinite(best[0]).all() else C

    def _clear(self):
        self.K = []
        self.X.clear(); self.X0.clear(); self.I0.clear(); self.sd = {}
        return self.K

    def _drop(self):
        """The oldest key frame leaves; what it knew stays as prior knowledge."""
        k = self.K.pop(0)
        q = self.cov
        self.prior = (self.K[0]["C"].copy(), np.linalg.inv((q if q is not None else np.eye(3) * 100) * 3 + np.eye(3) * 2.0 ** 2))

    def _fit(self, steps=12):
        K, m = self.K, len(self.K)
        ids = np.concatenate([k["ids"] for k in K])
        u, n = np.unique(ids, return_counts=True)
        now = set(K[-1]["ids"].tolist())
        u = u[(n >= self.LEAST) | np.array([i in self.X0 for i in u], bool)] if len(u) else u
        marks = sorted({a[0] for k in K for a in k["m"]})
        N, M = len(u), len(marks)
        fi, pi, D, sg = [], [], [], []
        for a, k in enumerate(K):
            j = np.minimum(np.searchsorted(u, k["ids"]), max(N - 1, 0))
            g = (u[j] == k["ids"]) if N else np.zeros(len(j), bool)
            fi.append(np.full(g.sum(), a)); pi.append(j[g]); D.append(k["d"][g]); sg.append(np.full(g.sum(), self.PX))
            for name, X, I, d, s in k["m"]:
                fi.append([a]); pi.append([N + marks.index(name)]); D.append(d[None]); sg.append([s])
        fi, pi, D, sg = np.concatenate(fi).astype(np.int64), np.concatenate(pi).astype(np.int64), np.concatenate(D), np.concatenate(sg)
        o = np.argsort(pi, kind="stable"); fi, pi, D, sg = fi[o], pi[o], D[o], sg[o] * np.sqrt(self.WEIGHT)
        C = np.array([k["C"] for k in K])
        a, z = np.searchsorted(pi, np.arange(N)), np.searchsorted(pi, np.arange(N), side="right") - 1
        X, X0, I0 = np.zeros((N + M, 3)), np.zeros((N + M, 3)), np.zeros((N + M, 3, 3))
        deep = [np.linalg.norm(self.X[i] - C[-1]) for i in u if i in self.X and self.sd.get(i, np.inf) < np.inf]
        deep = float(np.median(deep)) if len(deep) > 5 else 800.0
        for q, i in enumerate(u):
            if i in self.X0:
                X0[q], I0[q] = self.X0[i], self.I0[i]
        def place(C, fi=fi, D=D):
            """First guess of the points for a given path: from the two sights farthest apart."""
            Y = C[fi[z]] + deep * D[z]
            s, d1, d2 = C[fi[z]] - C[fi[a]], D[a], D[z]
            c = (d1 * d2).sum(1); q = 1 - c * c
            r = (c * (d1 * s).sum(1) - (d2 * s).sum(1)) / np.maximum(q, 1e-12)
            g = (q > (4 / F) ** 2) & (r > 20) & (r < 8000)
            Y[g] = C[fi[z[g]]] + r[g, None] * d2[g]
            return Y
        # a few hundred points settle the path, the others are only placed afterwards
        some = np.ones(N + M, bool)
        if N > self.MOTION:
            seen = np.bincount(pi, minlength=N + M)[:N]
            v = D[z]; cell = np.floor(v * 9).astype(np.int64) @ np.array([10007, 101, 1])
            o = np.lexsort((-seen, cell)); rank = np.empty(N, np.int64)
            new = np.r_[True, cell[o][1:] != cell[o][:-1]]; start = np.maximum.accumulate(np.where(new, np.arange(N), 0)); rank[o] = np.arange(N) - start
            some[:N] = False; some[np.lexsort((-seen, rank))[:self.MOTION]] = True
        X[:N] = place(C)
        for q, i in enumerate(u):
            if i in self.X:
                X[q] = self.X[i]
        for q, name in enumerate(marks):
            w = next(w for k in reversed(K) for w in k["m"] if w[0] == name)
            X[N + q] = X0[N + q] = w[1]; I0[N + q] = w[2]
        t = np.array([k["t"] for k in K]); dt = np.diff(t)
        l = np.linalg.norm(np.diff(C, axis=0), axis=1)
        L = np.array([k["way"] if k["way"] is not None else x for k, x in zip(K[1:], l)], float)
        sL = np.array([self.way * x + 0.5 * h + 0.2 if k["way"] is not None else 1e3 for k, x, h in zip(K[1:], L, dt)])
        nose = np.array([k["R"][:, 2] for k in K]); nose = (nose[1:] + nose[:-1]) / 2
        nv, sn = nose * L[:, None], np.array([self.NOSE * x + 1 if k["way"] is not None and x > 2 else 0.0 for k, x in zip(K[1:], L)])
        sS = 30 * (dt[1:] + dt[:-1]) / 2 * dt[1:]
        B = [(a, d, I) for a, k in enumerate(K) for d, I in k["b"]]
        Z = [(a, *k["r"], np.zeros(3)) for a, k in enumerate(K) if k["r"] is not None] + [(a, k["l"][1], k["l"][2], k["l"][0]) for a, k in enumerate(K) if k["l"] is not None]
        bi, bd, bI = np.array([x[0] for x in B], np.int64), np.array([x[1] for x in B], float).reshape(-1, 3), np.array([x[2] for x in B], float).reshape(-1, 3, 3)
        ri, rr, rs = np.array([x[0] for x in Z], np.int64), np.array([x[1] for x in Z], float), np.array([x[2] for x in Z], float)
        rp = np.array([x[3] for x in Z], float).reshape(-1, 3)
        c0, i0 = self.prior if self.prior is not None else (C[0].copy(), np.eye(3) / 1e6)
        full = (X, fi, pi, D, sg)
        to = np.cumsum(some) - 1; k = some[pi]
        X, X0, I0, fi, pi, D, sg = X[some], X0[some], I0[some], fi[k], to[pi[k]], D[k], sg[k]
        NS = int(some[:N].sum()); a_, z_ = a[some[:N]], z[some[:N]]
        run = lambda C, X, n, soft: _solve(C, X, fi, pi, D, sg, X0, I0, L, sL, nv, sn, dt, sS, bi, bd, bI, ri, rr, rs, rp, np.asarray(c0, float), np.asarray(i0, float), n, soft)
        if len(K) < 5 or self.fit > 6:
            C1, X1 = run(C, X, 6, 3000.0)[:2]            # tolerant first: after a sudden move all sights look like mistakes
        else:
            C1, X1 = C, X
        q = run(C1, X1, 3, 100.0)
        best = run(q[0], q[1], steps, 4.0)
        # The calculation only slides downhill, so it can settle on a wrong course, above all when the ship sets off or turns round.
        step = np.linalg.norm(np.diff(best[0], axis=0), axis=1)
        self.tries += 1
        if L.sum() > 12 and (np.abs(step - L).sum() > 0.08 * L.sum() + 2 or best[4] > 1.3 * self.level * len(fi) or self.tries % 8 == 0):
            way = np.r_[0, np.cumsum(L)]
            new = [np.vstack([C[0], C[0] + np.cumsum(f * L[:, None] * nose, 0)]) for f in (1, -1)]
            if NS > 12:
                nn = np.cross(full[3][a_], full[3][z_]); w = np.ones(NS)
                for _ in range(8):
                    d = np.linalg.eigh((nn * w[:, None]).T @ nn)[1][:, 0]; w = 1 / (1 + (nn @ d * F / 3) ** 2)
                new += [C[0] + way[:, None] * d, C[0] - way[:, None] * d]
            for c in new:
                Y = X.copy(); Y[:NS] = place(c)[some[:N]]
                q = run(c, Y, 5, 100.0)
                q = run(q[0], q[1], 3, 4.0)
                if q[4] < 1.2 * best[4]:
                    q = run(q[0], q[1], steps, 4.0)
                    if q[4] < 0.97 * best[4]:
                        best, self.turns = q, self.turns + 1
        C, X, Ai, H, cost = best
        level = cost / max(len(fi), 1)
        Y, fi, pi, D, sg = full
        Y[some] = X
        cov = np.empty((N + M, 3, 3)); cov[some] = Ai
        if not some.all():
            to = np.cumsum(~some) - 1; k = ~some[pi]
            y = Y[~some]; bad = (np.linalg.norm(y - C[-1], axis=1) > 9000)
            y[bad] = place(C)[~some[:N]][bad]
            cov[~some] = _place(y, C, fi[k], to[pi[k]], D[k], sg[k], 6); Y[~some] = y
        X, Ai = Y, cov
        self.level = 0.9 * self.level + 0.1 * level
        if not np.isfinite(C).all():
            return
        for k, c in zip(K, C):
            k["C"] = c.copy()
        S = np.linalg.inv(H + np.eye(3 * m) * 1e-9)
        self.C, self.cov, self.now = C[-1].copy(), S[3:6, 3:6], S[-3:, -3:]
        v = X[pi] - C[fi]; r = np.linalg.norm(v, axis=1)
        err = np.linalg.norm(v / np.maximum(r, 5)[:, None] - D, axis=1) / (sg / np.sqrt(self.WEIGHT))
        bad = np.bincount(pi, err > 3.5, N + M) / np.maximum(np.bincount(pi, minlength=N + M), 1) > 0.34
        w = X - C[-1]; far = np.maximum(np.linalg.norm(w, axis=1), 5); w /= far[:, None]
        sd = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", w, Ai, w), 0))
        self.err = float(np.median(err)) if len(err) else 0.0
        keep = {}
        self.sd = {}
        for q, i in enumerate(u):
            keep[i] = X[q]; self.sd[i] = np.inf if bad[q] else sd[q]
            if bad[q]:
                self.X0.pop(i, None); self.I0.pop(i, None)
        self.X = keep
        for i in [i for i in self.X0 if i not in keep]:
            del self.X0[i], self.I0[i]

    def surfaces(self, R, ids, lab, det, minp=4, vague=0.45):
        """Rocks at the last key frame, from the points inside each outline: [(centre, radius, information matrix of the centre, points,
        index in det, relative error of the distance)]. The direction is always good; the distance may be vague, later looks settle it."""
        out = []
        g = [j for j, i in enumerate(ids) if self.sd.get(i, np.inf) < np.inf]
        if not g or not len(det) or self.C is None:
            return out
        X, sd, l = np.array([self.X[ids[j]] for j in g]), np.array([self.sd[ids[j]] for j in g]) / np.sqrt(self.WEIGHT / 2), lab[g]
        rho = np.linalg.norm(X - self.C, axis=1)
        ok = (rho > 20) & (rho < 9000)
        path, span = self.K[-1]["C"] - self.K[0]["C"], self.K[-1]["t"] - self.K[0]["t"]
        inv, si = 1 / np.maximum(rho, 1), np.maximum(sd / np.maximum(rho, 1) ** 2, 1e-7)         # errors are even in 1 / distance
        for q in np.flatnonzero(det["r"] > 12):
            s = np.flatnonzero(ok & (l == det["k"][q]))
            if len(s) < minp:
                continue
            x, w = inv[s], 1 / (si[s] ** 2 + (0.05 * inv[s]) ** 2)
            o = np.argsort(x); cw = np.cumsum(w[o]); m = x[o][np.searchsorted(cw, cw[-1] / 2)]
            k = np.abs(x - m) < 2.5 * np.hypot(si[s], 0.12 * m)
            if k.sum() < max(minp, 0.5 * len(s)):        # points of several rocks
                continue
            m = float((x[k] * w[k]).sum() / w[k].sum())
            rel = float(np.sqrt(1 / w[k].sum() * min(4, k.sum())) / m)                      # neighbouring points share errors
            rel = float(np.hypot(rel, 1.48 * np.median(np.abs(x[k] - m)) / m / np.sqrt(k.sum()) * 1.5))
            if rel > vague or m < 1 / 8000:
                continue
            a = min(float(det["r"][q]) / F, 0.9)
            dist = 1 / m / (1 - 0.67 * a); rad = dist * a        # what shows of a ball lies two thirds of its radius in front of its centre
            d = rays([[det["u"][q], det["v"][q]]])[0] @ R.T
            B = path - d * (path @ d)                    # how far the ship moved across the line of sight; meanwhile the rock spun a little
            rel = float(min(np.hypot(rel, SPIN * rad * span / max(np.linalg.norm(B), 1e-3)), 0.7))      # straight ahead there is no telling yet, but the direction is good
            along, across = np.hypot(rel * dist, 0.2 * rad + 3), 0.12 * rad + dist * 3 / F + 1
            I = np.outer(d, d) / along ** 2 + (np.eye(3) - np.outer(d, d)) / across ** 2
            out.append((self.C + d * dist, rad, I, int(k.sum()), int(q), rel))
        return out
