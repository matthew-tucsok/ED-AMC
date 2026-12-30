"""Find asteroid silhouettes in a night-vision frame.

Night vision tints rock surfaces green while space, fog and cockpit stay neutral, so rocks are solid blobs in
(green - red). Cockpit struts and HUD art are also cyan but only as thin lines, which a small opening removes.
Works at half the canonical resolution; output is in canonical 2048x1152 pixels.
"""
import cv2
import numba as nb
import numpy as np
from scipy.ndimage import find_objects
from . import segnet

# clean: usable as a measurement. s: expected error of the centre in pixels (larger for partly hidden rocks)
DTYPE = np.dtype([("u", "f4"), ("v", "f4"), ("r", "f4"), ("clean", "?"), ("s", "f4"), ("full", "?"), ("k", "i4")])
SAME = .72                            # pieces on both sides of a strut are one rock if so much of their edges face each other
_K = {n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)) for n in (3, 5, 7)}


def green_mask(half):
    """(solid rock mask, raw tint mask). Rocks are greener than red. Very dark sky can be slightly green too, but it is
    redder than blue, which rock never is, so blue-minus-red corrects the score there."""
    f = cv2.GaussianBlur(half.astype(np.float32), (0, 0), 1.1)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    d, br = g - r, b - r
    m = (d + 0.35 * np.clip(br + 1.5, -4, 0) > 0.8).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _K[3])
    # holes: unlit faces (not redder than blue) and sunlit white facets are rock; gaps showing sky or fog stay open
    n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    size = np.maximum(st[:, 4], 1)
    mean = lambda x: np.bincount(lab.ravel(), x.ravel(), n) / size
    md, mbr, mg = mean(d), mean(br), mean(g)
    fill = (st[:, 4] < 40) | ((st[:, 4] < 6000) & (st[:, 0] > 0) & (st[:, 1] > 0)
                              & (((mbr > -1.0) & (md > -1.3)) | ((st[:, 4] < 500) & (mg > 70) & (md > -4))))
    fill[0] = False
    m[fill[lab]] = 1
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, _K[7]), m


@nb.njit(cache=True)
def _flood(order, ds, W, H, depth, floor):
    """Watershed by immersion: visit pixels from deepest inside outwards, joining basins unless a real neck separates them."""
    lab = np.zeros(W * H, np.int32)
    n = 0
    parent = np.zeros(len(order) + 2, np.int32)
    peak = np.zeros(len(order) + 2, np.float32)
    for p in order:
        y, x = p // W, p % W
        h = ds[p]
        best = 0
        for q, ok in ((p - 1, x > 0), (p + 1, x < W - 1), (p - W, y > 0), (p + W, y < H - 1)):
            if not ok or lab[q] == 0:
                continue
            r = lab[q]
            while parent[r] != r:
                parent[r] = parent[parent[r]]
                r = parent[r]
            if best == 0:
                best = r
            elif r != best:
                hi, lo = (best, r) if peak[best] >= peak[r] else (r, best)
                if peak[lo] - h < max(depth * peak[lo], floor):       # shallow neck: same rock
                    parent[lo] = hi
                best = hi
        if best == 0:
            n += 1
            parent[n] = n
            peak[n] = h
            best = n
        lab[p] = best
    remap = np.zeros(n + 1, np.int32)
    k = 0
    for i in range(1, n + 1):
        r = i
        while parent[r] != r:
            r = parent[r]
        if remap[r] == 0:
            k += 1
            remap[r] = k
        remap[i] = remap[r]
    for p in order:
        lab[p] = remap[lab[p]]
    return lab, k


def outline_cuts(half, mask, lab, n):
    """Pixels on rock-in-front-of-rock outlines: thin bright lines about as strong as the blob's own outer outline."""
    bl = cv2.GaussianBlur(half, (3, 3), 0)
    e = cv2.morphologyEx(cv2.max(bl[..., 1], bl[..., 0]), cv2.MORPH_TOPHAT, _K[5])
    hud = bl[..., 0].astype(np.int16) > bl[..., 1].astype(np.int16) * 5 // 4 + 12      # blue interface lines, rock outlines are green
    e[cv2.dilate(hud.astype(np.uint8), _K[3]) > 0] = 0
    rim = (mask > 0) & (cv2.erode(mask, _K[5]) == 0)
    l, v = lab[rim], cv2.dilate(e, _K[3])[rim].astype(float)
    strength = np.bincount(l, v, n) / np.maximum(np.bincount(l, minlength=n), 1)
    area = np.bincount(lab.ravel(), minlength=n)
    # texture level inside the blob: strongly textured (near) rocks need a clearly stronger line
    # stay clear of the outer outline itself, or it would be peeled off as a thin shell
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    deep = np.zeros(n)
    np.maximum.at(deep, lab[mask > 0], dt[mask > 0])
    core = (mask > 0) & ~rim & (dt > np.minimum(5.0, 0.35 * deep)[lab])
    tex = np.bincount(lab[core], e[core].astype(float), n) / np.maximum(np.bincount(lab[core], minlength=n), 1)
    thr = np.maximum(np.maximum(0.5 * strength, 2.2 * tex), 4)
    cut = ((e > thr[lab]) & core).astype(np.uint8)
    cut = cv2.morphologyEx(cut, cv2.MORPH_CLOSE, _K[3])
    m, cl, st, _ = cv2.connectedComponentsWithStats(cut, connectivity=8)
    if m > 1:                                          # short scratches are texture, not outlines
        ext = np.hypot(st[:, 2], st[:, 3])
        owner = np.zeros(m, int)
        yy, xx = np.nonzero(cl)
        owner[cl[yy, xx]] = lab[yy, xx]
        ok = ext > np.maximum(9, 0.45 * np.sqrt(area[owner] / np.pi))
        ok &= ~((st[:, 2] <= 6) & (st[:, 3] > 30)) & ~((st[:, 3] <= 6) & (st[:, 2] > 30))      # ruler-straight: interface line
        ok[0] = False
        cut = ok[cl].astype(np.uint8)
    return cut


def _basins(m, depth, floor):
    d = cv2.GaussianBlur(cv2.distanceTransform(m, cv2.DIST_L2, 5), (0, 0), 1.0)
    d[m == 0] = 0
    idx = np.flatnonzero(m)
    v = d.ravel()
    order = idx[np.argsort(-v[idx], kind="stable")]
    lab, n = _flood(order, v, m.shape[1], m.shape[0], depth, floor)
    return lab.reshape(m.shape), n, d


@nb.njit(cache=True)
def _spread(lab, mask, seg):
    """Grow labels into unlabelled mask pixels (nearest first), never crossing from one shape segment into another."""
    H, W = lab.shape
    q = np.empty(H * W, np.int32)
    a = b = 0
    for y in range(H):
        for x in range(W):
            if lab[y, x] > 0:
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    j, i = y + dy, x + dx
                    if 0 <= j < H and 0 <= i < W and mask[j, i] and lab[j, i] == 0:
                        q[b] = y * W + x
                        b += 1
                        break
    while a < b:
        y, x = q[a] // W, q[a] % W
        a += 1
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            j, i = y + dy, x + dx
            if 0 <= j < H and 0 <= i < W and mask[j, i] and lab[j, i] == 0 and seg[j, i] == seg[y, x]:
                lab[j, i] = lab[y, x]
                q[b] = j * W + i
                b += 1
    return lab


def split(half, mask, depth=0.22, floor=1.0):
    """Label image of individual rocks. First cut where a neck is narrower than the rocks beside it; then, inside each
    of those shapes, along outlines of rocks standing in front of others."""
    seg, n, _ = _basins(mask, depth, floor)
    cut = outline_cuts(half, mask, seg, n + 1)
    if not cut.any():
        return seg, n + 1
    s16 = seg.astype(np.uint16)
    seam = (cv2.dilate(s16, _K[3]) != s16) & (mask > 0)
    m = mask & (1 - cut) & (1 - seam.astype(np.uint8))
    lab, k, d = _basins(m, depth, floor)
    # pieces much smaller than the shape they are in are texture or outline shells, not rocks
    peak, whole = np.zeros(k + 1), np.zeros(n + 1)
    owner = np.zeros(k + 1, int)
    on = m > 0
    np.maximum.at(peak, lab[on], d[on])
    owner[lab[on]] = seg[on]
    np.maximum.at(whole, owner, peak)
    keep = peak >= np.maximum(2.5, 0.25 * whole[owner])
    keep[0] = False
    has = np.zeros(n + 1, bool)
    has[owner[keep]] = True
    out = np.where(keep[lab], lab, 0)
    out = np.where((mask > 0) & ~has[seg], k + seg, out)             # nothing usable inside: keep the shape whole
    return _spread(out.astype(np.int32), mask, seg), k + n + 1


def _circle(p):
    a = np.c_[p, np.ones(len(p))]
    s = np.linalg.lstsq(a, -(p ** 2).sum(1), rcond=None)[0]
    c = -s[:2] / 2
    return c, np.sqrt(max(c @ c - s[2], 0.0))


def _peaks_first(d, m):
    idx = np.flatnonzero(m)
    v = d.ravel()
    return idx[np.argsort(65535 - (v[idx] * 65535).astype(np.uint16), kind="stable")], v      # whole numbers sort five times faster


def instances(prob, depth, cut=0.30, floor=0.10):
    """Rocks from the network's two maps: flood from the deepest point of each rock, meeting at the valleys between them."""
    m = (prob > 127).astype(np.uint8)
    d = cv2.GaussianBlur(depth.astype(np.float32) / 255, (0, 0), 0.8)
    order, v = _peaks_first(d, m)
    lab, n = _flood(order, v, m.shape[1], m.shape[0], cut, floor)
    return lab.reshape(m.shape), n + 1, m


@nb.njit(cache=True)
def _facing(lab, space, reach, n):
    """How the rocks of a label image face each other across dark gaps, going down every column.
    Returns (columns in which a's lowest edge has b behind a dark gap [a, b], columns in which a ends at a dark gap and space shows behind it [a],
    the same for what comes before the upper edge of b [b])."""
    H, W = lab.shape
    both, below, above = np.zeros((n, n), np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
    for x in range(W):
        y = 0
        while y < H - 1:
            a = lab[y, x]
            if a == 0 or lab[y + 1, x] != 0:
                y += 1
                continue
            z, dark, light = y + 1, 0, 0                 # the gap below a: the strut, and space behind it if any
            while z < H and lab[z, x] == 0 and z - y <= reach:
                if space[z, x]:
                    light += 1
                    if light > 2:
                        break
                else:
                    dark += 1
                z += 1
            b = lab[z, x] if z < H else 0
            if dark >= 2 and b != a:
                if light > 2:
                    below[a] += dark > 2
                elif b > 0:
                    both[a, b] += 1
            y = z if z > y else y + 1
        y = H - 1
        while y > 0:                                     # upwards, for space above a strut and the rock below it
            b = lab[y, x]
            if b == 0 or lab[y - 1, x] != 0:
                y -= 1
                continue
            z, dark, light = y - 1, 0, 0
            while z >= 0 and lab[z, x] == 0 and y - z <= reach:
                if space[z, x]:
                    light += 1
                    if light > 2:
                        break
                else:
                    dark += 1
                z -= 1
            if light > 2 and dark > 2:
                above[b] += 1
            y = z if z < y else y - 1
    return both, below, above


@nb.njit(cache=True)
def _fill(lab, a, b, reach):
    """Close the gap between a (above) and b."""
    H, W = lab.shape
    for x in range(W):
        last = -1
        for y in range(H):
            if lab[y, x] == a:
                last = y
            elif lab[y, x] == b and last >= 0 and y - last <= reach:
                for z in range(last + 1, y):
                    if lab[z, x] == 0:
                        lab[z, x] = a
                last = -1
            elif lab[y, x] > 0:
                last = -1


class Strut:
    """Where the cockpit's struts are on the screen, learnt from the pictures: narrow bands that are dark and no rock most of the time, whatever
    is behind them. They sway a little when the ship turns hard."""

    def __init__(self):
        self.P, self.n = None, 0

    def learn(self, lab, half):
        m = ((lab[::4, ::4] == 0) & (half[::4, ::4].max(2) < 22)).astype(np.float32)
        if self.P is None or self.P.shape != m.shape:
            self.P, self.n = np.zeros_like(m), 0
        self.n += 1
        self.P += (m - self.P) * max(1 / self.n, .007)

    def bands(self, shape):
        """(masks at half the size of the label image for struts that lie across, and for upright ones), or None while too little was seen."""
        if self.n < 25:
            return None
        big = lambda m: cv2.resize(m.astype(np.uint8), (-(-shape[1] // 2), -(-shape[0] // 2)), interpolation=cv2.INTER_NEAREST) > 0
        return tuple(big(self.P - cv2.blur(self.P, k) > .12) for k in ((1, 25), (25, 1)))


STRUT = Strut()


def bridge(lab, space, bands=None, reach=36, least=26):
    """A strut of the cockpit cuts a big rock into pieces. Pieces are one rock if only the strut lies between them and the outline goes on behind it:
    then hardly any of their edge along the strut has space, or another rock, on the other side. The gap is filled in. Works on the label image
    (half size, changed in place); returns how many pieces were joined.
    bands: where struts are known to be (Strut): the network often paints a rock right across a thin one, in two halves that touch."""
    q, joined = 2, 0
    for turned in (False, True):
        L, Z = (lab.T, space.T) if turned else (lab, space)
        no = []                                          # pairs that would make a crooked thing
        for _ in range(4):
            l = np.ascontiguousarray(L[::q, ::q]).astype(np.int32)
            l0 = l
            if bands is not None:
                l = np.where(bands[1].T if turned else bands[0], 0, l).astype(np.int32)
                l = np.ascontiguousarray(l)
            both, below, above = _facing(l, np.ascontiguousarray(Z[::q, ::q]), reach // q, int(l0.max()) + 1)
            for z in no:
                both[z] = 0
            down, up = both.sum(1) + below, both.sum(0) + above           # length of each rock's edge along a strut below, above it
            share = both / np.maximum(np.maximum(down[:, None], up[None]), 1)
            share[both * q < least] = 0
            a, b = np.unravel_index(share.argmax(), share.shape)
            if share[a, b] < SAME:
                # one side may be cut once more, by a line of the instruments: together its parts fill the edge of the other
                few = (both * q >= least) & (both >= .75 * up[None]), (both * q >= least) & (both >= .75 * down[:, None])
                s1, s2 = (both * few[0]).sum(1) / np.maximum(down, 1) * (few[0].sum(1) == 2), (both * few[1]).sum(0) / np.maximum(up, 1) * (few[1].sum(0) == 2)
                if max(s1.max(), s2.max()) < .85:
                    break
                a, b = (s1.argmax(), both[s1.argmax()].argmax()) if s1.max() >= s2.max() else (both[:, s2.argmax()].argmax(), s2.argmax())
            m = np.isin(l0, (a, b))
            p = cv2.convexHull(np.argwhere(m)[:, ::-1].astype(np.int32))
            if m.sum() + both[a, b] * reach / q / 3 < .84 * cv2.contourArea(p):      # rocks are round: these are two, side by side
                no.append((a, b))
                continue
            _fill(L, a, b, reach)
            lab[lab == b] = a
            joined += 1
    return joined


def detect(img, min_r=5.0, net="auto"):
    """(rocks, rock mask, half-size green channel, label image). Every rock has a centre, radius, expected centre error, and
    whether it can be measured at all. net: a SegNet, None for the classical splitter, "auto" for the network if installed."""
    half = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    if net == "auto":
        net = segnet.net()
    if net is None:
        solid, raw = green_mask(half)
        lab, n = split(half, solid)
    else:
        lab = np.zeros(half.shape[:2], np.int32)
        L, n, m = instances(*net(half))
        lab[:L.shape[0]] = L
        g, r = cv2.GaussianBlur(half[..., 1], (0, 0), 1.1), cv2.GaussianBlur(half[..., 2], (0, 0), 1.1)
        raw = (cv2.subtract(g, r) > 1).astype(np.uint8)
        raw[:L.shape[0]] |= m
    STRUT.learn(lab, half)
    seen = lab > 0
    n = bridge(lab, _space(half, raw), STRUT.bands(lab.shape))
    det, raw, gray, lab = measure(half, lab, raw, min_r)
    if n:
        lab[~seen] = 0                                   # the outline is whole, but the strut itself is no surface of the rock: no points on it
    return det, raw, gray, lab


def _space(half, raw):
    """Where space or fog shows."""
    return ((raw == 0) & (cv2.max(cv2.max(*cv2.split(half)[:2]), half[..., 2]) > 7)).astype(np.uint8)


def measure(half, lab, raw, min_r=5.0):
    """Centre, size and quality of every labelled rock."""
    H, W = lab.shape
    # space or fog right behind the edge: that edge is the rock's true outline
    sky = cv2.dilate(cv2.erode(_space(half, raw), _K[3]), np.ones((7, 7), np.uint8))
    out = []
    lu = lab.astype(np.uint16)
    for k, sl in enumerate(find_objects(lab), 1):
        if sl is None:
            continue
        ys, xs = sl
        h, w = ys.stop - ys.start, xs.stop - xs.start
        if h < min_r or w < min_r:
            continue
        one = (lu[sl] == k).astype(np.uint8)
        cs, _ = cv2.findContours(one, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=len)
        M = cv2.moments(c)
        if M["m00"] < 0.8 * np.pi * (min_r / 2) ** 2:
            continue
        area = M["m00"] + len(c) / 2
        r = np.sqrt(area / np.pi)
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        hull = cv2.convexHull(c)
        solidity = M["m00"] / max(cv2.contourArea(hull), 1)
        (_, (d1, d2), _) = cv2.minAreaRect(hull)
        q = c[:, 0]
        X_, Y_ = q[:, 0] + xs.start, q[:, 1] + ys.start
        inside = (X_ > 2) & (Y_ > 2) & (X_ < W - 3) & (Y_ < H - 3)
        true = (sky[Y_, X_] > 0) & inside
        # an edge shared with another rock still belongs to us if we bulge into the neighbour (we are in front)
        if true.mean() < 0.9:
            nb = np.zeros(len(q), bool)
            for dx, dy in ((3, 0), (-3, 0), (0, 3), (0, -3)):
                z = lab[np.clip(Y_ + dy, 0, H - 1), np.clip(X_ + dx, 0, W - 1)]
                nb |= (z != k) & (z > 0)
            nb &= ~true & inside
            if nb.any():
                a = hull[:, 0].astype(float)                       # depth inside the convex hull: distance to its nearest side
                e = np.roll(a, -1, 0) - a
                z = q[nb][::2, None] - a[None]
                hm = (np.abs(e[:, 0] * z[..., 1] - e[:, 1] * z[..., 0]) / np.maximum(np.hypot(e[:, 0], e[:, 1]), 1e-9)).min(1)
                if np.mean(hm) < 0.07 * r + 0.6 and solidity > 0.88:
                    true = true | nb
        share = true.mean()
        ang = np.arctan2(q[:, 1] - cy, q[:, 0] - cx)
        ok = full = False
        sg = 99.0
        if solidity > 0.80 and min(d1, d2) > 0.36 * max(d1, d2):
            if share > 0.88:
                ok = full = True
                sg = np.hypot(0.5, 0.05 * 2 * r)
            elif share > 0.5 and r > 5:                # partly hidden: circle through the visible outline
                p = q[true].astype(float)
                cc, cr = _circle(p)
                arc = np.unique((np.arctan2(p[:, 1] - cc[1], p[:, 0] - cc[0]) * 12 / np.pi).astype(int)).size / 24
                e = np.abs(np.hypot(p[:, 0] - cc[0], p[:, 1] - cc[1]) - cr).mean()
                if arc > 0.45 and e < 0.13 * cr and r < cr * 1.15 and cr < 1.6 * r:
                    ok, cx, cy, r = True, cc[0], cc[1], cr
                    sg = np.hypot(1.0, (0.10 + 0.25 * (1 - arc)) * 2 * r)
        out.append(((cx + xs.start) * 2 + .5, (cy + ys.start) * 2 + .5, 2 * r, ok, sg, full, k))
    return np.array(out, DTYPE), raw, half[..., 1].copy(), lab.astype(np.uint16)
