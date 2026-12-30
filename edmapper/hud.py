"""Read the navigation-target marker: where the beacon is on screen and how far away it is.

All coordinates are in the canonical 2048x1152 processing resolution.
"""
import re
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from .camera import W

BAND_H, CELL_W = 20, 15
MIN_GLYPH = 0.70
RANGE_NET = Path(__file__).with_name("range.onnx")
PANEL_FILE = Path(__file__).with_name("panel_glyphs.npz")
TEMPLATE_FILE = Path(__file__).with_name("glyphs.npz")


@dataclass
class BeaconObs:
    u: float
    v: float
    radius: float
    range_m: float | None      # None when the label could not be read
    range_step: float          # display quantisation, metres
    score: float               # worst glyph correlation in the label


def orange_mask(img):
    b, g, r = cv2.split(img)
    m = cv2.compare(r, 150, cv2.CMP_GT)
    for q, t in ((cv2.subtract(r, b), 90), (g, 70), (cv2.subtract(r, g), 25)):
        m = cv2.bitwise_and(m, cv2.compare(q, t, cv2.CMP_GT))
    return m & 1


def _fit_circle(p):
    a = np.c_[p, np.ones(len(p))]
    s = np.linalg.lstsq(a, -(p ** 2).sum(1), rcond=None)[0]
    c = -s[:2] / 2
    return c, np.sqrt(max(c @ c - s[2], 0.0))


def find_marker(img, rng=None, max_v=820, near=None):
    """Return (u, v, radius) of the target ring, or None. near: (u, v) where it was last, looked at first."""
    rng = rng or np.random.default_rng(0)
    if near is not None:
        x, y = max(int(near[0]) - 170, 0), max(int(near[1]) - 130, 0)
        q = find_marker(img[y:min(y + 260, max_v), x:x + 400], rng)
        if q is not None:
            return q[0] + x, q[1] + y, q[2]
    m = orange_mask(img[:max_v])
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    best = None
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if not (30 < h < 240 and 30 < w < 420 and 60 < a < 3500):
            continue
        yy, xx = np.nonzero(lab[y:y + h, x:x + w] == k)
        p = np.c_[xx + x, yy + y].astype(float)
        for _ in range(60):
            c, r = _fit_circle(p[rng.choice(len(p), 3, replace=False)])
            if not 35 < r < 110:
                continue
            i = np.abs(np.linalg.norm(p - c, axis=1) - r) < 2.0
            d = p[i] - c
            arc = np.unique(np.degrees(np.arctan2(d[:, 1], d[:, 0])) // 6).size * 6
            if best is None or arc > best[0]:
                best = (arc, p[i])
    if best is None or best[0] < 150:
        return None
    c, r = _fit_circle(best[1])
    return float(c[0]), float(c[1]), float(r)


def ink_map(c):
    """Text core only: the HUD glow is red, the glyph strokes are yellow, rock outlines are cyan."""
    c = c.astype(np.float32)
    return np.clip(np.minimum(c[..., 2], 1.5 * c[..., 1]) - c[..., 0], 0, 255)


def label_roi(img, marker):
    """Raw pixels right of the ring, where the target's name, a thin rule and the range are printed."""
    u, v, r = marker
    x0, x1, y0, y1 = int(u + r + 1), int(u + r + 135), int(v - 0.55 * r), int(v + 1.0 * r)
    if x0 < 0 or y0 < 0 or x1 > img.shape[1] or y1 > img.shape[0]:
        return None
    return img[y0:y1, x0:x1]


def range_region(roi, r):
    """Ink of the text row directly under the thin horizontal rule."""
    s = ink_map(roi)
    m = s > 0.45 * np.percentile(s, 98.5)
    k = r / 46.0
    rows = m[:, int(6 * k):].sum(1) >= 2             # skip the ring edge and reticle dot at the far left
    edge = np.flatnonzero(np.diff(np.r_[0, rows.astype(np.int8), 0]))
    bands = list(zip(edge[::2], edge[1::2]))
    best = None
    for (a0, b0), (a1, b1) in zip(bands, bands[1:]):
        if b0 - a0 <= 5 * k and 8 <= b1 - a1 <= 22 and a1 - b0 <= 13 * k:
            cover = m[a0:b0, int(6 * k):int(50 * k)].any(0).mean()       # a rule is continuous, letter feet are not
            if cover > 0.3:                                              # keep the lowest one: names come first
                best = s[max(a1 - 3, 0):b1 + 3]
    return best


def score_maps(region, scale, templates):
    """Correlation of every glyph template with the region magnified so that text matches the template size."""
    q = cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    q = cv2.copyMakeBorder(q, 3, 3, 4, 8, cv2.BORDER_CONSTANT)
    if q.shape[0] < BAND_H + 1:
        return None
    return np.stack([cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED).max(0) for t in templates])   # best row per column


class RangeReader:
    SCALES = np.round(np.arange(1.0, 1.81, 0.05), 2)

    def __init__(self, path=TEMPLATE_FILE):
        d = np.load(path)
        self.chars, self.t, self.pitch = [str(c) for c in d["chars"]], d["templates"].astype(np.float32), float(d["pitch"])
        self.scale = None                             # label size is constant per target: remember it

    def _decode(self, sm):
        """Best monospaced reading that ends in 'm' over all start columns."""
        best = (0.0, "", 0.0)
        w = np.maximum(sm, np.maximum(np.roll(sm, 1, 1), np.roll(sm, -1, 1)))      # +-1 px jitter
        for x0 in range(0, 24):
            txt, sc = "", []
            for n in range(8):
                x = int(round(x0 + n * self.pitch))
                if x >= w.shape[1]:
                    break
                i = int(w[:, x].argmax())
                txt += self.chars[i]
                sc.append(float(w[i, x]))
                if self.chars[i] == "m":
                    break
            if txt.endswith("m") and np.mean(sc) > best[0] and parse_range(txt)[0] is not None:
                best = (float(np.mean(sc)), txt, min(sc))
        return best

    def read(self, img, marker):
        """Return (range_m, display_step_m, worst_glyph_score)."""
        roi = label_roi(img, marker)
        return (None, 0.0, 0.0) if roi is None else self.read_roi(roi, marker[2])

    def read_roi(self, roi, r):
        reg = range_region(roi, r)
        return (None, 0.0, 0.0) if reg is None else self.read_region(reg)

    def read_region(self, reg):
        """Read one upright row of text ink."""
        best = (0.0, "", 0.0, None)
        for scales in ([self.scale - 0.05, self.scale, self.scale + 0.05] if self.scale else [], self.SCALES):
            best = (0.0, "", 0.0, None)
            for sc in scales:
                sm = score_maps(reg, sc, self.t)
                if sm is not None:
                    best = max(best, (*self._decode(sm), sc), key=lambda t: t[0])
            if best[2] > MIN_GLYPH:
                self.scale = best[3]
                return (*parse_range(best[1]), best[2])
        return None, 0.0, best[2]


def parse_range(txt):
    """'5.92km' -> (5920, 10); '612m' -> (612, 1); anything malformed -> (None, 0)."""
    km = txt.endswith("km")
    body = txt[:-2] if km else txt[:-1] if txt.endswith("m") else ""
    if not body or body.count(".") > 1 or not body.replace(".", "").isdigit() or body[0] == "." or body[-1] == ".":
        return None, 0.0
    if "." in body and not km:
        return None, 0.0                                 # metres are printed without decimals: a letter was lost
    dec = len(body.split(".")[1]) if "." in body else 0
    unit = 1000.0 if km else 1.0
    return float(body) * unit, unit * 10.0 ** -dec


def read_beacon(img, reader, rng=None):
    m = find_marker(img, rng, near=getattr(reader, "seen", None))
    reader.seen = None if m is None else m[:2]
    if m is None:
        return None
    d, step, score = reader.read(img, m)
    return BeaconObs(*m, d, step, score)


PANEL = (110, 700, 745, 1010)                          # u0, u1, v0, v1: where the target panel can be, whatever the head sway


def find_panel(img):
    """Straighten the target panel (lower left). Returns (upright ink image, y of its rules, x of their right end) or None."""
    u0, u1, v0, v1 = PANEL
    s = ink_map(img[v0:v1, u0:u1])
    m = (s > 60).astype(np.float32)
    H, W = m.shape
    best = None
    small = cv2.resize(m, (W // 2, H), interpolation=cv2.INTER_AREA)
    for k in np.arange(-0.26, 0.181, 0.02):            # slope of the rules
        M = np.float32([[1, 0, 0], [-k * 2, 1, k * W / 2]])
        q = cv2.warpAffine(small, M, (W // 2, H)).sum(1)
        p = np.sort(q)[-4:].sum()
        if best is None or p > best[0]:
            best = (p, k)
    k0 = best[1]
    for k in np.arange(k0 - 0.016, k0 + 0.017, 0.004):
        M = np.float32([[1, 0, 0], [-k, 1, k * W / 2]])
        p = np.sort(cv2.warpAffine(m, M, (W, H)).sum(1))[-4:].sum()
        if p > best[0] * 2 or best[1] == k0:
            best = (p / 2, k)
    k = best[1]
    M = np.float32([[1, 0, 0], [-k, 1, k * W / 2]])
    up = cv2.warpAffine(s, M, (W, H), flags=cv2.INTER_LINEAR)
    line = cv2.morphologyEx((up > 55).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 61), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(line, connectivity=8)
    R = [(int(y + h / 2), int(x + w)) for x, y, w, h, a in st[1:] if w > 110 and h <= 8]
    if len(R) < 2:
        return None
    end = np.median([x for _, x in R])
    ys = sorted(y for y, x in R if abs(x - end) < 25)
    rules = [y for i, y in enumerate(ys) if i == 0 or y - ys[i - 1] > 6]
    return up, rules, int(end), k


def panel_strips(up, rules, end):
    """Text rows sitting right-aligned on a rule: one of the first is the range."""
    out = []
    for y in rules[:4]:
        a = up[max(y - 21, 0):max(y - 2, 0), max(end - 88, 0):end + 3]
        if a.shape[0] >= 15 and a.shape[1] > 60 and a.max() >= 60:
            out.append(a)
    return out


def panel_rows(up, rules, end):
    """The same rows with some room around them, as the trained reader wants them: (n, 32, 116) uint8."""
    a = np.pad(np.clip(up, 0, 255).astype(np.uint8), ((32, 8), (0, 24)))
    x = min(max(end - 104, 0), a.shape[1] - 116)
    R = [(a[y + 2:y + 34, x:x + 116], y) for y in rules[:4]]
    R = [r for r in R if r[0].shape == (32, 116) and r[0].max() >= 40]
    return (np.stack([r for r, _ in R]), [y for _, y in R]) if R else (None, None)


def panel_name(up, y, end):
    """The line above the distance, which names the target: (32, 260) uint8. y: the rule under the distance."""
    a = np.pad(np.clip(up, 0, 255).astype(np.uint8), ((50, 0), (0, 0)))
    x = max(end - 262, 0)
    a = a[y + 50 - 50:y + 50 - 18, x:x + 260]
    return np.pad(a, ((0, 0), (0, 260 - a.shape[1])))


def same_name(a, b):
    """How alike two such lines are, -1..1. The text grows and shrinks a little as the pilot's head moves."""
    a, best = a.astype(np.float32), 0.0
    if a.std() < 4 or b.std() < 4:
        return best
    for k in (1.0, 0.95, 1.05, 0.9, 1.1, 0.975, 1.025, 0.925, 1.075):
        t = cv2.resize(b, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
        h, e = t.shape[0] / 32, t.shape[1] - int(12 * k)
        t = t[int(9 * h):int(25 * h), e - int(140 * k):e].astype(np.float32)
        best = max(best, float(cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED).max()))
        if best > 0.8:
            break
    return best


BEACON_NAME = np.load(Path(__file__).with_name("names.npz"))["beacon"]


class Name:
    """Learns by majority what a target's name looks like in the panel, so it works for any site and language."""

    def __init__(self, known=None):
        self.look, self.votes, self.known = None, 0, known      # known: how it looks in the English game, enough for a yes but not for a no

    def learn(self, a):
        if self.look is not None and same_name(a, self.look) > 0.65:
            self.votes = min(self.votes + 1, 60)
        elif self.votes > 0:
            self.votes -= 2
        else:
            self.look, self.votes = a, 1

    def fits(self, a):
        """True / False, or None while not learnt well enough."""
        if a is None:
            return None
        if self.votes < 5:
            return True if self.known is not None and same_name(a, self.known) > 0.78 else None
        return same_name(a, self.look) > 0.65


class RangeNet:
    """The trained reader of those rows (training/rangenet.py)."""
    CHARS = "0123456789.kmLsM"
    VALID = re.compile(r"^([1-9]\d{0,2}m|0m|\d\.\d\dkm|\d\d\.\dkm)$")

    def __init__(self, path=RANGE_NET):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.log_severity_level, o.intra_op_num_threads = 3, 1
        self.s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])

    def read(self, rows):
        """[(text, lowest certainty of any step), ...]"""
        p = self.s.run(None, {"rows": rows})[0]                        # n x characters + 1 x steps, probabilities
        k, c, out = p.argmax(1), p.max(1).min(1), []
        for q, sure in zip(k, c):
            q = q[np.r_[True, q[1:] != q[:-1]]]
            out.append(("".join(self.CHARS[j] for j in q if j < len(self.CHARS)), float(sure)))
        return out


def cell(q, x, y):
    a = q[y:y + BAND_H, x:x + CELL_W]
    a = a - a.mean()
    return (a / max(np.linalg.norm(a), 1e-6)).ravel()


class PanelReader:
    """Reads the range in the target panel, which is visible wherever the ship points. The text is small: templates only
    find where the characters stand, a linear classifier then tells the digits apart."""
    SCALE = 1.7

    def __init__(self, path=PANEL_FILE):
        d = np.load(path)
        self.chars, self.t, self.pitch = [str(c) for c in d["chars"]], d["templates"].astype(np.float32), float(d["pitch"])
        self.W, self.b = (d["W"], d["b"]) if "W" in d else (None, None)
        self.k, self.m, self.dot = (self.chars.index(c) for c in "km.")
        try:
            self.net = RangeNet()
        except Exception:                                               # no runtime or no model: templates have to do
            self.net = None
        self.digits = [i for i, c in enumerate(self.chars) if c.isdigit()]

    def layout(self, strip):
        """Where the characters stand: (score, magnified strip, row, column of each character, text by templates) or None."""
        q = cv2.copyMakeBorder(cv2.resize(strip, None, fx=self.SCALE, fy=self.SCALE), 4, 4, 6, 10, cv2.BORDER_CONSTANT)
        if q.shape[0] < BAND_H + 2:
            return None
        m = np.stack([cv2.matchTemplate(q, t, cv2.TM_CCOEFF_NORMED) for t in self.t])
        dig = m[self.digits].max(0)
        best, nx = None, m.shape[2]
        for n in range(1, 6):                                          # characters before the unit; at most one is the point
            for km in (True, False):
                L = n + (2 if km else 1)
                off = np.round(np.arange(L) * self.pitch).astype(int)
                w = nx - off[-1]
                if w < 1:
                    continue
                unit = m[self.m][:, off[-1]:off[-1] + w] + (m[self.k][:, off[-2]:off[-2] + w] if km else 0)
                D = np.stack([dig[:, o:o + w] for o in off[:n]])
                P = np.stack([m[self.dot][:, o:o + w] for o in off[:n]])
                for dot in ([None] + list(range(1, n - 1))) if km else [None]:
                    s = D.sum(0) if dot is None else D.sum(0) - D[dot] + P[dot]
                    s = (s + unit) / L
                    y, x = np.unravel_index(s.argmax(), s.shape)
                    if best is None or s[y, x] > best[0]:
                        cols = x + off
                        txt = "".join("." if j == dot else self.chars[self.digits[int(m[self.digits, y, c].argmax())]] for j, c in enumerate(cols[:n]))
                        # anything printed before the first character means the number is cut short
                        lead = q[y:y + BAND_H, max(cols[0] - 14, 0):max(cols[0] - 1, 0)]
                        if lead.size and (lead > 0.45 * q.max()).sum() > 8:
                            continue
                        best = (float(s[y, x]), q, y, cols, txt + ("km" if km else "m"))
        return best

    def _is_km(self, q, y, cols):
        """The alphabet knows no 'L' or 'M', so 0.10Ls would pass for 0.10km. A real k fits about as well as the digits before it."""
        a = lambda x: q[max(y - 1, 0):y + BAND_H + 1, max(x - 1, 0):x + CELL_W + 1]
        fit = lambda i, x: float(cv2.matchTemplate(a(x), self.t[i], cv2.TM_CCOEFF_NORMED).max())
        num = np.mean([max(fit(i, x) for i in [*self.digits, self.dot]) for x in cols[:-2]])
        return fit(self.k, cols[-2]) > num - 0.22

    def read_strips(self, strips):
        L = [b for b in (self.layout(a) for a in strips) if b is not None]
        if not L:
            return None
        s, q, y, cols, txt = max(L, key=lambda b: b[0])
        if s < 0.62:
            return None
        if txt.endswith("km") and not self._is_km(q, y, cols):
            return None                                                 # 'Ls' or 'Mm': the target is not in this place
        sure = 1.0
        if self.W is not None:
            out = list(txt)
            for j, c in enumerate(txt):
                if c.isdigit():
                    z = np.sort(p := self.W @ cell(q, cols[j], y) + self.b)
                    out[j], sure = str(int(p.argmax())), min(sure, float(z[-1] - z[-2]))
            txt = "".join(out)
        v, step = parse_range(txt)
        return None if v is None or sure < 0.12 else (v, step, min(s, 0.5 + sure))

    def read(self, img):
        """(range_m, step, score, picture of the target's name) or None; without the name if only the templates could read it."""
        p = find_panel(img)
        if p is None:
            return None
        if self.net is None:
            return self.read_strips(panel_strips(*p[:3]))
        rows, ys = panel_rows(*p[:3])
        L = [] if rows is None else [(*q, y) for q, y in zip(self.net.read(rows), ys) if self.net.VALID.match(q[0]) and q[1] > 0.55]
        if len(L) != 1:
            return None
        v, step = parse_range(L[0][0])
        return None if v is None else (v, step, L[0][1], panel_name(p[0], L[0][2], p[2]))


SPEED = (1080, 1420, 820, 990)                         # u0, u1, v0, v1: where the speed number can be, whatever the head sway
SPEED_FILE = Path(__file__).with_name("speed_glyphs.npz")


def speed_glyphs(img):
    """Groups of digit-like blobs standing in a sloping row right of the scanner: list of [(x, y, normalised 20x14 glyph), ...]."""
    u0, u1, v0, v1 = SPEED
    s = ink_map(img[v0:v1, u0:u1])
    n, lab, st, _ = cv2.connectedComponentsWithStats((s > 70).astype(np.uint8), connectivity=8)
    B = [(x, y, w, h, k) for k, (x, y, w, h, a) in enumerate(st) if k and 11 <= h <= 25 and 3 <= w <= 18 and a > 25 and x > 1 and y > 1 and x + w < u1 - u0 - 1 and y + h < v1 - v0 - 1]
    B.sort()
    out = []
    while B:
        g = [B.pop(0)]
        while True:
            x, y, w, h, _ = g[-1]
            c = [b for b in B if 6 < b[0] + b[2] / 2 - x - w / 2 < 21 and abs((b[1] + b[3] / 2 - y - h / 2) - 0.36 * (b[0] + b[2] / 2 - x - w / 2)) < 4.5]
            if not c:
                break
            g.append(min(c)); B.remove(g[-1])
        q = []
        for x, y, w, h, k in g:
            a = np.where(lab[y:y + h, x:x + w] == k, s[y:y + h, x:x + w], 0)
            c, H = np.zeros((20, 14), np.float32), h                              # keep proportions: a 1 is narrow
            f = 20 / H
            a = cv2.resize(a, (max(min(int(round(w * f)), 14), 1), 20), interpolation=cv2.INTER_LINEAR)
            o = (14 - a.shape[1]) // 2
            c[:, o:o + a.shape[1]] = a
            c -= c.mean()
            q.append((x + u0, y + v0, c / max(np.linalg.norm(c), 1e-6)))
        out.append(q)
    return out


class SpeedReader:
    """The ship's speed in m/s, printed beside the scanner whatever is targeted. It carries no sign and no direction."""

    def __init__(self, path=SPEED_FILE):
        self.t = np.load(path)["t"]                    # 10 digits x variants x 280

    def read(self, img):
        """(speed, worst glyph score) or None."""
        best = None
        for g in speed_glyphs(img):
            if len(g) > 3:
                continue
            m = np.einsum("dvp,gp->gdv", self.t, np.array([q[2].ravel() for q in g])).max(2)
            d, s = m.argmax(1), np.sort(m, 1)
            sc = min(float(s[:, -1].min()), 0.72 + float((s[:, -1] - s[:, -2]).min()) * 2)
            if len(g) > 1 and d[0] == 0:
                continue
            if sc > 0.78 and (best is None or (len(g), sc) > best[2:]):
                best = (int("".join(map(str, d))), sc, len(g), sc)
        return best and best[:2]


def find_chevrons(white):
    """Centre between the white '<' and '>' that the game draws around a targeted limpet, or None."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((white > 135).astype(np.uint8), connectivity=8)
    left, right = [], []
    for k in np.flatnonzero((st[:, 2] >= 15) & (st[:, 2] <= 32) & (st[:, 3] >= 12) & (st[:, 3] <= 26) & (st[:, 4] < 260)):
        x, y, w, h, a = st[k]
        if k == 0 or a > 0.62 * w * h:
            continue
        m = lab[y:y + h, x:x + w] == k
        yy = np.arange(h) / (h - 1) - 0.5
        q = w // 4
        spread = lambda c: (m[:, c].sum(1) * yy ** 2).sum() / max(m[:, c].sum(), 1)       # the open side reaches top and bottom, the tip is in the middle
        s0, s1 = spread(slice(0, q)), spread(slice(w - q, w))
        if s1 > 0.09 and s0 < 0.045:
            left.append((x, y + h / 2))
        elif s0 > 0.09 and s1 < 0.045:
            right.append((x + w, y + h / 2))
    P = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a in left for b in right if 85 < b[0] - a[0] < 160 and abs(a[1] - b[1]) < 6]
    return P[0] if len(P) == 1 else None


class LimpetReader:
    """A prospector limpet becomes the target when it is fired: its place on screen and its distance give a point on the rock it sits on."""
    X0, PITCH = 380, 11.2                              # left edge of the searched part; width of a character in the label

    def __init__(self):
        self.r = RangeReader()

    def read(self, img):
        """(u, v, range_m) or None."""
        c = cv2.split(img[60:880, self.X0:W - 380])
        lo, hi = cv2.min(cv2.min(c[0], c[1]), c[2]), cv2.max(cv2.max(c[0], c[1]), c[2])
        white = cv2.subtract(lo, cv2.subtract(hi, lo))
        p = find_chevrons(white)
        if p is None:
            return None
        u, v = p
        x, y = int(u + 84), int(v + 74)
        roi = white[max(y, 0):y + 34, max(x, 0):x + 86].astype(np.float32)
        if roi.shape[0] < 30 or roi.shape[1] < 70:
            return None
        ink = roi > 0.5 * max(roi.max(), 60)
        e = np.flatnonzero(np.diff(np.r_[0, (ink.sum(1) >= 2).astype(np.int8), 0]))
        for a, b in zip(e[::2], e[1::2]):
            if 9 <= b - a <= 20:
                k = np.flatnonzero(ink[a:b].any(0))
                n = int(round((k[-1] - k[0] + 1) / self.PITCH))
                reg = roi[max(a - 3, 0):b + 3, max(k[0] - 2, 0):]
                best = max((self.r._decode(m) for z in (1.2, 1.25, 1.3, 1.35) if (m := score_maps(reg, z, self.r.t)) is not None), default=(0, "", 0))
                if best[2] > 0.74 and len(best[1]) == n:
                    return u + self.X0, v + 60, parse_range(best[1])[0]
                return None
        return None
