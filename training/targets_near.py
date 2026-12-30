"""SAM2 masks -> label image of rocks, for flights among close rocks: big and unlit ones count, struts and text do not cut them."""
import cv2
import numpy as np

STRUT = 17                     # px at half resolution: widest thing that may cut a rock in two


def _hull(m):
    ys, xs = np.nonzero(m)
    return cv2.convexHull(np.c_[xs, ys].astype(np.int32))


def rocks_from_masks(half, packed):
    """half: 416x1024x3 image. Returns (int32 label image, 0 = not rock; mask of pixels nobody is sure about)."""
    H, W = half.shape[:2]
    M = np.unpackbits(packed, axis=1)[:, :H * W].reshape(-1, H, W)
    f = cv2.GaussianBlur(half.astype(np.float32), (0, 0), 1.0)
    tint, br = f[..., 1] - f[..., 2], f[..., 0] - f[..., 2]
    g = half[..., 1].astype(np.float32)
    rough = cv2.GaussianBlur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 3)), (0, 0), 3)                  # rock is textured, fog is smooth
    k3, k7 = np.ones((3, 3), np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    C, doubt = [], np.zeros((H, W), bool)
    for m in M:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k3)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        m = cv2.drawContours(np.zeros((H, W), np.uint8), [c], -1, 1, -1)         # holes are text or texture
        a = int(m.sum())
        if a < 25 or a > 0.6 * H * W:
            continue
        hull = cv2.contourArea(cv2.convexHull(c))
        x, y, w, h = cv2.boundingRect(c)
        (cx, cy), (d1, d2), _ = cv2.minAreaRect(c)
        if hull < 1 or a / hull < 0.74 or min(d1, d2) < 0.3 * max(d1, d2) or not 118 < cx < 890:
            continue
        if a > 300 and a / (w * h) > 0.88:
            continue
        b = m > 0
        rim = b & (cv2.erode(m, k7, borderValue=1) == 0)
        green, edge = tint[b].mean(), (tint[rim] > 1.5).mean()
        if br[b].mean() < -8 or half[b].mean() > 190:
            continue
        if green < 1.2 and not (edge > 0.55 and a / hull > 0.85 and a > 400):    # unlit rock still has the outline night vision draws
            if a > 300 and edge > 0.35:
                doubt |= b
            continue
        if a > 2000 and ((tint[b] > 0.8).mean() < 0.5 or w > 760 or np.median(rough[b]) < 1.0 + 0.012 * np.median(g[b])):                # fog or sky with a few rocks in it
            doubt |= b & (tint > 0.8)
            continue
        C.append((a, b))
    if not C:
        return np.zeros((H, W), np.int32), doubt
    C.sort(key=lambda q: -q[0])
    A = np.array([a for a, _ in C], float)
    F = np.array([m.ravel() for _, m in C], np.float32)
    I = F @ F.T
    drop = np.zeros(len(A), bool)
    for i in range(len(A)):
        if not drop[i]:
            drop |= (I[i] / (A[i] + A - I[i]) > 0.7) & (np.arange(len(A)) > i)
    for i in range(len(A)):                                                      # one mask over several rocks: keep the rocks
        if drop[i]:
            continue
        inn = np.flatnonzero(~drop & (I[i] > 0.85 * A) & (A < 0.75 * A[i]))
        if len(inn) >= 2 and (F[inn].max(0) * F[i]).sum() > 0.78 * A[i]:
            hull = _hull(C[i][1])
            if A[i] / cv2.contourArea(hull) < 0.93:
                drop[i] = True
            else:                                                                # one round rock, and its halves on both sides of a strut
                drop[inn] = True
    for i in range(len(A)):                                                      # a patch of texture inside a rock
        if not drop[i] and ((I[i] > 0.9 * A[i]) & (A > 1.3 * A[i]) & ~drop).any():
            j = np.flatnonzero((I[i] > 0.9 * A[i]) & (A > 1.3 * A[i]) & ~drop)[0]
            ys, xs = np.nonzero(C[i][1])
            on_edge = (F[j].reshape(H, W)[np.clip(ys + 4, 0, H - 1), xs] == 0).any() and (F[j].reshape(H, W)[np.clip(ys - 4, 0, H - 1), xs] == 0).any()
            whole = A[i] > 0.2 * A[j] and A[j] / cv2.contourArea(_hull(C[j][1])) > 0.93      # one side of a strut
            if not on_edge or A[i] < 0.02 * A[j] or whole:
                drop[i] = True
    R = [C[i][1] for i in np.flatnonzero(~drop)]
    # rock the teacher left out
    free = ((tint > 0.8) & (rough > 1.0 + 0.012 * g) & ~np.any(R, 0) if R else (tint > 0.8) & (rough > 1.0)).astype(np.uint8)
    free = cv2.morphologyEx(cv2.morphologyEx(free, cv2.MORPH_CLOSE, k7), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    n, L, st, ce = cv2.connectedComponentsWithStats(free)
    for i in range(1, n):
        if st[i, 4] < 1200 or not 180 < ce[i][0] < 850:
            continue
        cs, _ = cv2.findContours((L == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        m = cv2.drawContours(np.zeros((H, W), np.uint8), [c], -1, 1, -1) > 0
        (_, (d1, d2), _) = cv2.minAreaRect(c)
        if m.sum() / cv2.contourArea(cv2.convexHull(c)) > 0.84 and min(d1, d2) > 0.35 * max(d1, d2) and not (np.any(R, 0) & m).sum() > 0.25 * m.sum():
            R.append(m)
        else:
            doubt |= m
    e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))                   # a piece of strut on a rock's edge is thin
    for i, m in enumerate(R):
        if m.sum() > 1500:
            z = cv2.copyMakeBorder(m.astype(np.uint8), 16, 16, 16, 16, cv2.BORDER_REPLICATE)
            z = cv2.morphologyEx(z, cv2.MORPH_OPEN, e)[16:-16, 16:-16] > 0
            if z.sum() > 0.6 * m.sum():
                R[i] = z
    # halves on both sides of a strut
    again = True
    while again:
        again = False
        for i in range(len(R)):
            for j in range(i + 1, len(R)):
                a, b = R[i], R[j]
                if min(a.sum(), b.sum()) < 150 or a.sum() < 600 and b.sum() < 600 or (a & b).sum() > 0.1 * min(a.sum(), b.sum()):
                    continue
                z = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2 * (STRUT // 2) + 3))
                da, db = cv2.dilate(a.astype(np.uint8), z) > 0, cv2.dilate(b.astype(np.uint8), z) > 0
                gap = da & db & ~a & ~b
                cols = np.flatnonzero((da & db).any(0))                          # one half may include the strut, then they touch
                if not len(cols):
                    continue
                cut, wide = len(cols), min(np.ptp(np.flatnonzero(a.any(0))), np.ptp(np.flatnonzero(b.any(0)))) + 1
                thick = gap.sum() / cut
                if cut < 0.72 * wide:
                    continue
                u = a | b | gap
                hull = _hull(u)
                (_, (d1, d2), _) = cv2.minAreaRect(hull)
                if u.sum() / max(cv2.contourArea(hull), 1) < (0.90 if thick > 3 else 0.925) or min(d1, d2) < 0.5 * max(d1, d2):
                    continue
                R[i] = u; R.pop(j); again = True
                break
            if again:
                break
    R.sort(key=lambda m: -m.sum())
    out = np.zeros((H, W), np.int32)
    for n, m in enumerate(R, 1):
        out[m] = n
    return out, doubt & (out == 0)
