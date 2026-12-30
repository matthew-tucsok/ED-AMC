"""Star tracker: absolute camera attitude from the fixed star background."""
import cv2
import numba as nb
import numpy as np
from .camera import F, H, W, project, rays

_K9 = np.ones((9, 9), np.uint8)


def detect_stars(img, rock_mask_half, thr=22, top=120):
    """(n,3) array of u, v, brightness for isolated white points that are not on or next to a rock."""
    U0, V1 = 240, min(800, img.shape[0])             # canopy part only
    img = img[:V1, U0:W - U0]
    rock_mask_half = rock_mask_half[:V1 // 2, U0 // 2:(W - U0) // 2]
    b, g, r = cv2.split(img)
    mn = cv2.min(cv2.min(b, g), r)
    d = cv2.morphologyEx(mn, cv2.MORPH_TOPHAT, _K9)
    dx = cv2.morphologyEx(cv2.max(cv2.max(b, g), r), cv2.MORPH_TOPHAT, _K9)
    act = cv2.boxFilter((dx > 14).astype(np.float32), -1, (21, 21), normalize=False)
    rock = cv2.dilate(rock_mask_half, _K9)
    n, _, st, _ = cv2.connectedComponentsWithStats((d > thr).astype(np.uint8), connectivity=8)
    st = st[1:]
    st = st[(st[:, 4] <= 30) & (st[:, 2] <= 7) & (st[:, 3] <= 7) & (st[:, 0] > 3) & (st[:, 1] > 3)
            & (st[:, 0] + st[:, 2] < img.shape[1] - 4) & (st[:, 1] + st[:, 3] < img.shape[0] - 4)]
    cx, cy = st[:, 0] + st[:, 2] // 2, st[:, 1] + st[:, 3] // 2
    st = st[(act[cy, cx] <= st[:, 4] + 28) & (rock[cy // 2, cx // 2] == 0)]
    out = np.empty((len(st), 3))
    for i, (x, y, w, h, _) in enumerate(st):
        p = d[y - 1:y + h + 1, x - 1:x + w + 1].astype(float)
        s = p.sum()
        out[i] = p.sum(0) @ np.arange(x - 1, x + w + 1) / s, p.sum(1) @ np.arange(y - 1, y + h + 1) / s, s
    out[:, 0] += U0
    out = out[np.argsort(-out[:, 2])]
    if len(out) > 40:                                # sparks of an explosion must not crowd out the stars elsewhere
        c, k = (out[:, 1] // 128 * 32 + out[:, 0] // 128).astype(int), np.zeros(len(out), int)
        for j in np.unique(c):
            k[c == j] = np.arange((c == j).sum())
        out = out[k < 7]
    return out[:top]


def kabsch(a, b, w=None):
    """Rotation R minimising |b - R a| over unit vectors (rows)."""
    m = (b if w is None else b * w[:, None]).T @ a
    u, _, vt = np.linalg.svd(m)
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt


class StarTracker:
    """Keeps a catalogue of star directions; every frame is matched against it, so attitude does not drift."""
    TOL = 1.6 / F                                    # match tolerance, radians
    LIMIT = 1500

    def __init__(self):
        self.cat = np.zeros((0, 3))
        self.hits = np.zeros(0)
        self.seen = np.zeros(0)                      # times the star should have been visible
        self.R = None                                # camera -> star frame
        self.dR = np.eye(3)                          # last inter-frame rotation, for prediction
        self.inliers = 0
        self.prior = None                            # (attitude, how far off it may be, radians) held by other means while the stars were gone
        self.witness = None                          # tells whether an attitude agrees with the beacon: True, False or None (cannot tell)
        self.rms_px = np.nan
        self.speck = np.zeros((H // 32 + 1, W // 32 + 1), np.float32)     # where cockpit glints pose as stars
        self.prev_uv = np.zeros((0, 2))

    def _usable(self, stars):
        """Keep points in the canopy view, outside cells known to hold cockpit specks."""
        u, v = stars[:, 0], stars[:, 1]
        return stars[(v < 780) & (u > 250) & (u < W - 250) & (self.speck[(v // 32).astype(int), (u // 32).astype(int)] < 2.0)]

    def _learn_specks(self, uv, R_prev, R):
        """While turning, a point that keeps its pixel position belongs to the cockpit."""
        if len(self.prev_uv) and len(uv):
            old = rays(self.prev_uv)
            moved, _ = project(old @ (R.T @ R_prev).T)
            shift = np.linalg.norm(moved - self.prev_uv, axis=1)
            near = np.linalg.norm(uv[None] - self.prev_uv[:, None], axis=2).min(1)
            c = (self.prev_uv // 32).astype(int)
            np.add.at(self.speck, (c[:, 1], c[:, 0]), np.where((near < 1.2) & (shift > 4), 1.0, 0.0))
            if np.median(shift) > 4:
                self.speck *= 0.985

    def _score(self, R, a, tol):
        g = (a @ R.T) @ self.cat.T
        j = g.argmax(1)
        return g[np.arange(len(a)), j] > 1 - tol ** 2 / 2, j

    def _refine(self, R, a):
        for tol in (8 / F, 4 / F, self.TOL, self.TOL, self.TOL):
            m, j = self._score(R, a, tol)
            if m.sum() < 4:
                return None
            R = kabsch(a[m], self.cat[j[m]])
        m, j = self._score(R, a, self.TOL)
        return (R, m, j) if m.sum() >= 5 else None

    def _search(self, R0, a, rad):
        """Hypothesise rotations from star pairs near the predicted attitude and keep the best supported one."""
        w = np.minimum(self.hits, 5)
        g = (a @ R0.T) @ self.cat.T
        i, j = np.nonzero(g > np.cos(rad))
        if len(i) < 2:
            return None
        rng = np.random.default_rng(0)
        k = rng.integers(0, len(i), (6000, 2))
        ia, ib, ja, jb = i[k[:, 0]], i[k[:, 1]], j[k[:, 0]], j[k[:, 1]]
        ca, cb = (a[ia] * a[ib]).sum(1), (self.cat[ja] * self.cat[jb]).sum(1)
        ok = np.flatnonzero((np.abs(np.arccos(np.clip(ca, -1, 1)) - np.arccos(np.clip(cb, -1, 1))) < 1.2 / F) & (ca < 0.995))[:250]
        if not len(ok):
            return None
        # every hypothesis is a small turn away from the prediction, so each star has only a few possible partners
        near = g > np.cos(min(2 * rad, 0.6))
        start = np.r_[0, np.cumsum(near.sum(1))]
        q, R = _best_pair(a, self.cat, w, ia[ok], ib[ok], ja[ok], jb[ok], start, np.nonzero(near)[1], np.cos(2.5 / F))
        return R if q > 0 else None

    def update(self, stars):
        """Feed detections of a new frame. Returns camera->star rotation, or None if attitude is unknown."""
        all_uv = stars[:, :2]
        stars = self._usable(stars)
        if len(stars) < 5:
            self.inliers = 0
            self.prev_uv = all_uv
            return None
        a = rays(stars[:, :2])
        if self.R is None:
            self.R = np.eye(3)
            self.cat, self.hits, self.seen = a.copy(), np.ones(len(a)), np.ones(len(a))
            self.inliers, self.rms_px = len(a), 0.0
            self.prev_uv = all_uv
            return self.R
        guess = self.R @ self.dR
        res = self._refine(guess, a)
        need = max(6, 0.35 * min(len(a), 40))
        if res is None or res[1].sum() < need:
            for rad in (25 / F, 80 / F, 200 / F):
                R = self._search(guess, a, rad)
                alt = None if R is None else self._refine(R, a)
                if alt is not None and (res is None or alt[1].sum() > res[1].sum()):
                    res = alt
                if res is not None and res[1].sum() >= need:
                    break
        n = 0 if res is None else int(res[1].sum())
        # A handful of matches among many points happens by chance. Taken for the truth, it would fill the catalogue with stars in wrong
        # places, which then confirm the error for ever. So few matches count only right after a good frame and close to the prediction.
        # Matches with stars seen many times before are worth more: sparks and dust do not get that far.
        old = 0 if res is None else int((self.hits[res[2][res[1]]] >= 5).sum())
        sure = n >= (need if self.inliers else max(8, need)) or old >= (6 if self.inliers else 8)
        if sure and n < 13 and n < 0.6 * min(len(a), 40) and not self.inliers:
            # few stars, and many others that do not fit: a chance pattern would feed on itself. The beacon decides, if it can be seen; else what
            # is known from the time before. When most stars fit they are right, even against the beacon: then the ship is not where it was thought to be
            fits = None if self.witness is None else self.witness(res[0])
            if fits is False or fits is None and self.prior is not None and np.trace(res[0].T @ self.prior[0]) < 1 + 2 * np.cos(self.prior[1]):
                sure, n = False, 0
        if not sure and (n < 6 or not self.inliers or np.trace(res[0].T @ guess) < 1 + 2 * np.cos(np.radians(1.5))):
            self.inliers = 0
            self.dR = np.eye(3)
            self.prev_uv = all_uv
            return None
        R, m, j = res
        self._learn_specks(all_uv, self.R, R)
        self.prev_uv = all_uv
        e = a[m] @ R.T - self.cat[j[m]]
        self.inliers, self.rms_px = int(m.sum()), float(np.sqrt((e ** 2).sum(1).mean()) * F)
        self.dR, self.R = self.R.T @ R, R
        if not sure:
            return R                                     # good enough to go on, not to learn new stars from
        # catalogue upkeep: average matched stars, add new ones, forget points that keep failing to reappear
        k = j[m]
        g = 1 / np.minimum(self.hits[k] + 1, 60)[:, None]
        self.cat[k] += g * (a[m] @ R.T - self.cat[k])
        self.cat[k] /= np.linalg.norm(self.cat[k], axis=1, keepdims=True)
        self.hits[k] += 1
        uv, front = project(self.cat @ R)
        vis = front & (uv[:, 0] > 300) & (uv[:, 0] < W - 300) & (uv[:, 1] > 10) & (uv[:, 1] < 760)
        self.seen[vis] += 1
        self.seen[k] += ~vis[k]
        far = ((a @ R.T) @ self.cat.T).max(1) < np.cos(5 / F)
        keep = (self.hits / self.seen > 0.12) | (self.seen < 25)
        if len(keep) > self.LIMIT:                       # fast flight leaves thousands of specks that never come back: drop the oldest (new ones are appended)
            keep[np.flatnonzero(self.hits < 3)[:-400]] = False
        self.cat = np.vstack([self.cat[keep], a[far] @ R.T])
        self.hits = np.r_[self.hits[keep], np.ones(far.sum())]
        self.seen = np.r_[self.seen[keep], np.ones(far.sum())]
        return R

    def known(self):
        """Stars seen often and reliably."""
        return np.flatnonzero((self.hits >= 5) & (self.hits / np.maximum(self.seen, 1) > 0.4))

    def adopt(self, other, S):
        """Take over the stars another tracker found, S: its star frame -> this one, and go on from its attitude."""
        k = (other.hits >= 3) & (other.hits / other.seen > 0.3)
        c = other.cat[k] @ S.T
        new = (c @ self.cat.T).max(1, initial=-1) < np.cos(5 / F)
        self.cat = np.vstack([self.cat, c[new]])
        self.hits, self.seen = np.r_[self.hits, other.hits[k][new]], np.r_[self.seen, other.seen[k][new]]
        self.R, self.dR, self.inliers = S @ other.R, other.dR.copy(), other.inliers

    def quick(self, img, guess=None, half=9, limit=70):
        """Cheap attitude update: look only in small patches where catalogue stars should be. Keeps self.R untouched on failure."""
        if self.R is None:
            return None
        guess = self.R @ self.dR if guess is None else guess
        good = np.flatnonzero((self.hits >= 4) & (self.hits / self.seen > 0.3))
        uv, front = project(self.cat[good] @ guess)
        k = front & (uv[:, 0] > 260) & (uv[:, 0] < W - 260) & (uv[:, 1] > 14) & (uv[:, 1] < 770)
        good, uv = good[k], uv[k]
        if len(good) > limit:
            o = np.argsort(-self.hits[good] / self.seen[good])[:limit]
            good, uv = good[o], uv[o]
        a, b = [], []
        for g, (u, v) in zip(good, uv):
            x0, y0 = int(u) - half, int(v) - half
            p = img[max(y0, 0):y0 + 2 * half + 1, x0:x0 + 2 * half + 1].min(2).astype(np.float32)
            pk = int(p.argmax())
            y, x = divmod(pk, p.shape[1])
            if not (2 <= x < p.shape[1] - 2 and 2 <= y < p.shape[0] - 2):
                continue
            med = float(np.median(p))
            if p[y, x] - med < 18:
                continue
            q = np.clip(p[y - 2:y + 3, x - 2:x + 3] - med - 4, 0, None)
            t = q.sum()
            a.append((max(x0, 0) + x - 2 + (q.sum(0) @ np.arange(5)) / t, max(y0, 0) + y - 2 + (q.sum(1) @ np.arange(5)) / t))
            b.append(g)
        if len(a) < 6:
            return None
        ra, cb = rays(np.array(a)), self.cat[b]
        # patches can hold a neighbour or a glint: start from the consensus shift, then trim
        off = np.array(a) - project(cb @ guess)[0]
        m = np.linalg.norm(off - np.median(off, 0), axis=1) < 4
        R = None
        for tol in (4 / F, 2 / F, self.TOL):
            if m.sum() < 6:
                return None
            R = kabsch(ra[m], cb[m])
            m = np.linalg.norm(ra @ R.T - cb, axis=1) < tol
        return R if m.sum() >= max(6, 0.4 * len(a)) else None


@nb.njit(cache=True, fastmath=True, nogil=True)
def _best_pair(a, cat, w, ia, ib, ja, jb, start, part, cos_tol):
    """Rotation from two star pairs that puts the most (trusted) catalogue stars on detected ones.
    part[start[i]:start[i + 1]]: catalogue stars that detection i may be."""
    best, bR = 0.0, np.eye(3)
    A, B = np.empty((3, 3)), np.empty((3, 3))
    for q in range(len(ia)):
        for M, p1, p2 in ((A, a[ia[q]], a[ib[q]]), (B, cat[ja[q]], cat[jb[q]])):       # triad: bisector, normal, third axis
            m, n = p1 + p2, np.cross(p1, p2)
            M[0] = m / np.sqrt((m * m).sum()); M[1] = n / np.sqrt((n * n).sum()); M[2] = np.cross(M[0], M[1])
        R = B.T @ A
        s = 0.0
        for i in range(len(a)):
            x0 = R[0, 0] * a[i, 0] + R[0, 1] * a[i, 1] + R[0, 2] * a[i, 2]
            x1 = R[1, 0] * a[i, 0] + R[1, 1] * a[i, 1] + R[1, 2] * a[i, 2]
            x2 = R[2, 0] * a[i, 0] + R[2, 1] * a[i, 1] + R[2, 2] * a[i, 2]
            c, k = cos_tol, -1
            for p in range(start[i], start[i + 1]):
                d = x0 * cat[part[p], 0] + x1 * cat[part[p], 1] + x2 * cat[part[p], 2]
                if d > c:
                    c, k = d, part[p]
            if k >= 0:
                s += w[k]
        if s > best:
            best, bR = s, R.copy()
    return best, bR


CELLS = 360                                          # per edge of a cube around the sky: one cell is about 5 px


@nb.njit(cache=True, fastmath=True, nogil=True)
def _cell(x, y, z):
    """Cell of a direction on the six faces of a cube."""
    ax, ay, az = abs(x), abs(y), abs(z)
    if ax >= ay and ax >= az:
        f, u, v = (0 if x > 0 else 1), y / ax, z / ax
    elif ay >= az:
        f, u, v = (2 if y > 0 else 3), x / ay, z / ay
    else:
        f, u, v = (4 if z > 0 else 5), x / az, y / az
    i, j = int((u + 1) * 0.5 * CELLS), int((v + 1) * 0.5 * CELLS)
    return (f * CELLS + min(i, CELLS - 1)) * CELLS + min(j, CELLS - 1)


@nb.njit(cache=True, fastmath=True, nogil=True)
def _table(cat, tol):
    """1 where a star of the catalogue is near."""
    T = np.zeros(6 * CELLS * CELLS, np.uint8)
    for k in range(len(cat)):
        x, y, z = cat[k]
        for a in range(-2, 3):
            for b in range(-2, 3):
                for c in range(-2, 3):
                    T[_cell(x + a * tol / 2, y + b * tol / 2, z + c * tol / 2)] = 1
    return T


@nb.njit(cache=True, fastmath=True, nogil=True)
def _pairs(cat, lo, hi):
    n = 0
    for i in range(len(cat)):
        for j in range(i + 1, len(cat)):
            c = cat[i, 0] * cat[j, 0] + cat[i, 1] * cat[j, 1] + cat[i, 2] * cat[j, 2]
            n += hi < c < lo
    I, J, A, n = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n), 0
    for i in range(len(cat)):
        for j in range(i + 1, len(cat)):
            c = cat[i, 0] * cat[j, 0] + cat[i, 1] * cat[j, 1] + cat[i, 2] * cat[j, 2]
            if hi < c < lo:
                I[n], J[n], A[n] = i, j, np.arccos(c)
                n += 1
    o = np.argsort(A)
    return I[o], J[o], A[o]


@nb.njit(cache=True, fastmath=True, nogil=True)
def _sweep(a, qi, qj, qa, cat, I, J, A, T, tol, first, rate):
    """Try every rotation that lays a pair of stars on a pair of the catalogue. Stars are looked up one after the other, and a rotation that
    misses too many is dropped at once. Returns the best rotations, one per pair of stars, and their hits."""
    n = len(a)
    Rs, H = np.zeros((len(qi), 3, 3)), np.zeros(len(qi), np.int64)
    m, B, R = np.empty((3, 3)), np.empty((3, 3)), np.empty((3, 3))
    for q in range(len(qi)):
        x1, x2 = a[qi[q]], a[qj[q]]
        nx, ny, nz = x1[1] * x2[2] - x1[2] * x2[1], x1[2] * x2[0] - x1[0] * x2[2], x1[0] * x2[1] - x1[1] * x2[0]
        l = np.sqrt(nx * nx + ny * ny + nz * nz)
        m[0, 0], m[0, 1], m[0, 2], m[1, 0], m[1, 1], m[1, 2] = x1[0], x1[1], x1[2], nx / l, ny / l, nz / l
        m[2, 0], m[2, 1], m[2, 2] = m[0, 1] * m[1, 2] - m[0, 2] * m[1, 1], m[0, 2] * m[1, 0] - m[0, 0] * m[1, 2], m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
        lo, hi = np.searchsorted(A, qa[q] - tol), np.searchsorted(A, qa[q] + tol)
        for p in range(lo, hi):
            for side in range(2):
                y1, y2 = (cat[I[p]], cat[J[p]]) if side == 0 else (cat[J[p]], cat[I[p]])
                nx, ny, nz = y1[1] * y2[2] - y1[2] * y2[1], y1[2] * y2[0] - y1[0] * y2[2], y1[0] * y2[1] - y1[1] * y2[0]
                l = np.sqrt(nx * nx + ny * ny + nz * nz)
                B[0, 0], B[0, 1], B[0, 2], B[1, 0], B[1, 1], B[1, 2] = y1[0], y1[1], y1[2], nx / l, ny / l, nz / l
                B[2, 0], B[2, 1], B[2, 2] = B[0, 1] * B[1, 2] - B[0, 2] * B[1, 1], B[0, 2] * B[1, 0] - B[0, 0] * B[1, 2], B[0, 0] * B[1, 1] - B[0, 1] * B[1, 0]
                for r in range(3):
                    for c in range(3):
                        R[r, c] = B[0, r] * m[0, c] + B[1, r] * m[1, c] + B[2, r] * m[2, c]
                hits = 0
                for k in range(n):
                    u = a[k]
                    hits += T[_cell(R[0, 0] * u[0] + R[0, 1] * u[1] + R[0, 2] * u[2], R[1, 0] * u[0] + R[1, 1] * u[1] + R[1, 2] * u[2], R[2, 0] * u[0] + R[2, 1] * u[1] + R[2, 2] * u[2])]
                    if k + 1 >= first and hits < rate * (k + 1) or hits + n - k - 1 <= H[q]:
                        hits = -1
                        break
                if hits > H[q]:
                    H[q] = hits
                    Rs[q] = R
    return Rs, H


def overlap(a, h, cat, H, turn=0, most=1300):
    """Lay one star map (a, seen h times) over another (cat, H) whose frame is turned by an unknown rotation. Works for a single picture too,
    but two maps share more stars than a picture does with either. Returns (rotation, shared stars, shared by chance) or None."""
    rng = np.random.default_rng(turn)
    a, cat = np.ascontiguousarray(a, float), np.ascontiguousarray(cat, float)
    q = rng.permutation(np.argsort(-h)[:90])
    k = np.argsort(-H)[:most]
    best, near = a[q], cat[k]
    if len(best) < 8 or len(near) < 12:
        return None
    lo, hi = np.cos(np.radians(8)), np.cos(np.radians(45))
    i, j = np.triu_indices(min(len(best), 36), 1)
    c = (best[i] * best[j]).sum(1)
    ok = (c > hi) & (c < lo)
    i, j, c = i[ok], j[ok], np.arccos(c[ok])
    if not len(i):
        return None
    I, J, A = _pairs(near, lo, hi)
    Rs, n = _sweep(best, i.astype(np.int64), j.astype(np.int64), c, near, I, J, A, _table(near, 5 / F), 2.5 / F, 16, 0.1)
    out = None
    for w in np.argsort(-n)[:12]:
        R = Rs[w]
        for tol in (9, 5, 3, 2.5, 2.5):
            g = (a @ R.T) @ cat.T
            b = g.argmax(1)
            m = g[np.arange(len(a)), b] > np.cos(tol / F)
            if m.sum() < 6:
                break
            R = kabsch(a[m], cat[b[m]])
        else:
            g = (a @ R.T) @ cat.T
            n_ = int((g.max(1) > np.cos(2.5 / F)).sum())
            if out is None or n_ > out[1]:               # how crowded the known map is around each star tells what chance can do
                out = R, n_, float(((g > np.cos(np.radians(12))).sum(1) * (2.5 / F) ** 2 / np.radians(12) ** 2).sum())
    return out if out is not None and out[1] >= max(12, 4 * out[2] + 8) else None
