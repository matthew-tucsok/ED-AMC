"""Turn raw SAM2 masks into one label image of rocks (416x1024, half resolution, canopy part of the frame)."""
import cv2
import numpy as np


def rocks_from_masks(half, packed):
    """half: 416x1024x3 image. Returns an int32 label image, 0 = not rock."""
    H, W = half.shape[:2]
    M = np.unpackbits(packed, axis=1)[:, :H * W].reshape(-1, H, W).astype(bool)
    f = cv2.GaussianBlur(half.astype(np.float32), (0, 0), 1.2)
    tint, br = f[..., 1] - f[..., 2], f[..., 0] - f[..., 2]
    C = []
    for m in M:
        a = int(m.sum())
        if a < 25 or a > 0.2 * H * W:
            continue
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        ca = cv2.contourArea(c)
        if ca < 0.75 * a - 10:                                  # scattered pieces
            pass
        hull = cv2.contourArea(cv2.convexHull(c))
        x, y, w, h = cv2.boundingRect(c)
        (cx, cy), (d1, d2), _ = cv2.minAreaRect(c)
        if hull < 1 or ca / hull < 0.72 or min(d1, d2) < 0.3 * max(d1, d2):
            continue                                            # struts, trim strips
        if a > 300 and ca / (w * h) > 0.88:
            continue                                            # interface panels are rectangles
        if tint[m].mean() < 1.2 or br[m].mean() < -8:
            continue                                            # not lit by night vision, or orange interface
        if not (118 < cx < 880):
            continue
        C.append((a, m))
    C.sort(key=lambda q: -q[0])
    A = np.array([a for a, _ in C], float)
    if not len(A):
        return np.zeros((H, W), np.int32)
    F = np.array([m.ravel() for _, m in C], np.float32)
    I = F @ F.T                                                 # pairwise overlap in pixels
    drop = np.zeros(len(A), bool)
    for i in range(len(A)):                                     # near duplicates: keep the larger
        if drop[i]:
            continue
        iou = I[i] / (A[i] + A - I[i])
        drop |= (iou > 0.7) & (np.arange(len(A)) > i)
    for i in range(len(A)):                                     # one mask over several rocks: keep the rocks
        if drop[i]:
            continue
        inn = np.flatnonzero(~drop & (I[i] > 0.85 * A) & (A < 0.75 * A[i]))
        if len(inn) >= 2 and (F[inn].max(0) * F[i]).sum() > 0.78 * A[i]:
            drop[i] = True
    for i in range(len(A)):                                     # a patch of texture inside a rock
        if not drop[i] and ((I[i] > 0.9 * A[i]) & (A > 1.3 * A[i]) & ~drop).any():
            drop[i] = True
    out = np.zeros((H, W), np.int32)
    for n, i in enumerate(np.flatnonzero(~drop), 1):            # smaller ones drawn last
        out[C[i][1]] = n
    return out


def distance(lab):
    """Per pixel: distance to the edge of its own rock, 0..1 relative to that rock's deepest point."""
    d = np.zeros(lab.shape, np.float32)
    n = lab.max()
    for k in range(1, n + 1):
        m = (lab == k).astype(np.uint8)
        if m.sum() < 9:
            continue
        x, y, w, h = cv2.boundingRect(m)
        s = cv2.copyMakeBorder(m[y:y + h, x:x + w], 1, 1, 1, 1, cv2.BORDER_CONSTANT)
        # frame borders are not rock edges
        if y == 0: s[0] = s[1]
        if x + w == lab.shape[1]: s[:, -1] = s[:, -2]
        if y + h == lab.shape[0]: s[-1] = s[-2]
        t = cv2.distanceTransform(s, cv2.DIST_L2, 5)[1:-1, 1:-1]
        q = m[y:y + h, x:x + w] > 0
        d[y:y + h, x:x + w][q] = (t / max(t.max(), 1e-6))[q]
    return d
