"""Find the ship again from the pattern of mapped rocks on screen, with the attitude already known from the stars.

One detection paired with one mapped rock fixes the ship: the direction is measured and the distance follows from the
rock's known radius. Every such pair is a guess; the guess that explains the most other detections wins.
"""
import numba as nb
import numpy as np
from .camera import F, project


@nb.njit(cache=True, fastmath=True)
def _score(C, d, r, X, rad, sd, used):
    """Detections explained if the ship were at C. Every rock may explain only one detection."""
    n = 0.0
    used[:] = 0
    for i in range(len(d)):
        best, bj = 1.0, -1
        for j in range(len(X)):
            vx, vy, vz = X[j, 0] - C[0], X[j, 1] - C[1], X[j, 2] - C[2]
            D = np.sqrt(vx * vx + vy * vy + vz * vz)
            if D < 1.0 or used[j]:
                continue
            c = (vx * d[i, 0] + vy * d[i, 1] + vz * d[i, 2]) / D
            if c < 0.99:
                continue
            pr = rad[j] / D * F
            if pr > 1.4 * r[i] or pr < 0.71 * r[i]:
                continue
            e = np.sqrt(max(2 - 2 * c, 0.0)) * F / (5 + 0.3 * pr + 1.5 * sd[j] / D * F)
            if e < best:
                best, bj = e, j
        if bj >= 0:
            used[bj] = 1
            n += 1 - 0.5 * best * best
    return n


@nb.njit(cache=True, fastmath=True)
def _all(H, d, r, X, rad, sd):
    out = np.zeros(len(H))
    used = np.zeros(len(X), np.uint8)
    for k in range(len(H)):
        out[k] = _score(H[k], d, r, X, rad, sd, used)
    return out


def relocate(d, r, X, rad, sd, C0, P, rng=None, rng_tol=60.0, R=None):
    """d: unit directions (ring frame) of clean detections, r: their radii in px. X, rad, sd: mapped rocks.
    C0, P: where the ship is thought to be and how uncertain that is. rng: distance to the beacon if known.
    Returns (C, matches) or None when nothing stands out."""
    if len(d) < 4 or len(X) < 4:
        return None
    o = np.argsort(-r)[:45]
    d, r = d[o], r[o]
    top = d[:28]
    D = rad[None] * F / r[:28, None]
    H = (X[None] - D[..., None] * top[:, None]).reshape(-1, 3)
    L = np.linalg.inv(P * 2.0 + np.eye(3) * 80.0 ** 2)
    e = H - C0
    # the distance part of a guess is only good to ~15 %, so be generous
    far = np.repeat(0.18 * D.reshape(-1, 1), 1, 1)[:, 0]
    m = np.sqrt(np.einsum("ni,ij,nj->n", e, L, e))
    ok = (m < 4) | (np.linalg.norm(e, axis=1) < 3 * far)
    if rng is not None:
        ok &= np.abs(np.linalg.norm(H, axis=1) - rng) < rng_tol + 2.5 * far
    H = H[ok]
    if not len(H):
        return None
    if len(H) > 6000:
        H = H[np.argsort(m[ok])[:6000]]
    s = _all(H, d, r, X, rad, sd)
    cand = np.argsort(-s)[:25]
    best = []
    for k in cand:                                    # sharpen the best guesses on everything they explain
        C = H[k].copy()
        for it in range(6):
            v = X - C
            n = np.linalg.norm(v, axis=1)
            u = v / n[:, None]
            pr = rad / n * F
            px = np.sqrt(np.maximum(2 - 2 * (d @ u.T), 0)) * F
            tol = 5 + 0.3 * pr + 1.5 * sd / n * F
            q = np.where(np.abs(np.log(pr[None] / r[:, None])) < 0.34, px / tol, 9.0)
            j = q.argmin(1)
            g = q[np.arange(len(d)), j] < (1.6 if it < 2 else 1.0)
            if g.sum() < 4:
                break
            jj, U = j[g], u[j[g]]
            w = (F / n[jj] / tol[jj]) ** 2
            Pu = np.eye(3) - U[:, :, None] * U[:, None, :]
            A = (Pu * w[:, None, None]).sum(0) + np.eye(3) * 1e-7
            y = np.einsum("nij,nj,n,n->i", Pu, d[g] - U, n[jj], w)
            C = C - np.linalg.solve(A, y)
        best.append((float(_all(C[None], d, r, X, rad, sd)[0]), C))
    best.sort(key=lambda b: -b[0])
    s1, C1 = best[0]
    # the strongest guess at a clearly different place tells what chance can do
    other = [s_ for s_, C_ in best if np.linalg.norm(C_ - C1) > 250]
    loose = s[np.linalg.norm(H - C1, axis=1) > 500]
    s2 = max(other + ([float(loose.max())] if len(loose) else []) + [0.0])
    vague = np.sqrt(np.trace(P) / 3) > 150
    if s1 < max(5.0 if vague else 4.2, (1.6 if vague else 1.45) * s2):
        return None
    if R is not None:                                 # rocks that ought to be in plain view from there had better be there
        uv, front = project((X - C1) @ R)
        pr = rad / np.maximum(np.linalg.norm(X - C1, axis=1), 1) * F
        n = (front & (uv[:, 0] > 450) & (uv[:, 0] < 1600) & (uv[:, 1] > 80) & (uv[:, 1] < 730) & (pr > 10)).sum()
        if s1 < 0.35 * min(n, len(d)):
            return None
    return C1, s1
