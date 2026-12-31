"""Everything the overlay paints. Pure functions of state, so they can be rendered off-screen in tests."""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from edmapper.camera import CENTER, F
from .minerals import info
from .tracker import rows

BRIGHT = dict(Platinum=QColor("#ffffff"), Osmium=QColor("#35d6ff"))       # others: as in minerals.py
ROUTE = QColor("#ffb547")                                                  # as on the website
FRESH, MINED, KNOWN, WARN, TEXT = QColor("#58f0a0"), QColor("#8d97a5"), QColor(120, 200, 255, 110), QColor("#ffb347"), QColor("#f2f6fa")
BACK = QColor(6, 10, 16, 165)
CHECKED = 5000                        # m: up to here rocks that need no visit have their small grey mark
CONTENT = dict(low=("LOW", QColor("#ff8a70")), medium=("MED", QColor("#ffd23c")), high=("HIGH", FRESH))      # how much a rock yields, as the prospector calls it


def font(px, bold=False):
    return _font(max(int(px), 7), bold)


@lru_cache(256)
def _font(px, bold):
    f = QFont("Segoe UI")
    f.setPixelSize(px)
    f.setBold(bold)
    return f


@lru_cache(8192)
def wide(px, bold, text):
    """Width of a text."""
    return QFontMetricsF(_font(px, bold)).horizontalAdvance(text)


def ago(s):
    return "now" if s < 90 else f"{s/60:.0f} min ago" if s < 5400 else f"{s/3600:.1f} h ago" if s < 172800 else f"{s/86400:.0f} d ago"


def badge(p, x, y, s, name, dim=False):
    """Mineral icon of size s centred at x, y."""
    m = _badge(name, round(s * 2) / 2, dim)
    p.drawPixmap(QRectF(x - s, y - s, 2 * s, 2 * s), m, QRectF(m.rect()))


@lru_cache(512)
def _badge(name, size, dim):
    m = QPixmap(int(np.ceil(size * 4)), int(np.ceil(size * 4)))          # drawn once at double size
    m.fill(Qt.transparent)
    p = QPainter(m)
    p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
    _draw_badge(p, m.width() / 2, m.height() / 2, m.width() / 2, name, dim)
    p.end()
    return m


def _draw_badge(p, x, y, s, name, dim):
    _, sym, shape, col, worth = info(name)
    c = QColor(col)
    if dim:
        c.setAlpha(110)
    path, h = QPainterPath(), s / 2
    if shape == "ingot":
        path.addPolygon(QPolygonF([QPointF(x - h, y + h * .72), QPointF(x - h * .68, y - h * .72), QPointF(x + h * .68, y - h * .72), QPointF(x + h, y + h * .72)]))
    elif shape == "gem":
        path.addPolygon(QPolygonF([QPointF(x - h, y - h * .25), QPointF(x - h * .55, y - h * .9), QPointF(x + h * .55, y - h * .9), QPointF(x + h, y - h * .25), QPointF(x, y + h)]))
    elif shape == "drop":
        path.moveTo(x, y - h); path.cubicTo(x + h * .4, y - h * .3, x + h * .85, y, x + h * .8, y + h * .35)
        path.cubicTo(x + h * .7, y + h * 1.1, x - h * .7, y + h * 1.1, x - h * .8, y + h * .35); path.cubicTo(x - h * .85, y, x - h * .4, y - h * .3, x, y - h)
    else:
        path.addPolygon(QPolygonF([QPointF(x + h * np.cos(a) * k, y + h * np.sin(a) * k) for a, k in zip(np.linspace(.3, 2 * np.pi + .3, 8)[:-1], (1, .85, 1, .9, 1, .82, .95))]))
    path.closeSubpath()
    p.setPen(QPen(QColor(0, 0, 0, 200), max(s * .06, 1)))
    p.setBrush(c)
    p.drawPath(path)
    p.setPen(QColor(12, 16, 22, 255 if not dim else 170))
    p.setFont(font(s * (.50 if len(sym) > 1 else .6), True))
    p.drawText(QRectF(x - s, y - s * (.47 if shape != "gem" else .62), s * 2, s), Qt.AlignCenter, sym)


def lit(rock, cfg):
    """Names of the wanted minerals this rock has enough of. What else is in it does not matter: limpets can be told to ignore that."""
    pr = rock[5]
    if not pr:
        return set()
    least = {info(n)[0]: v for n, v in cfg["wanted"].items()}
    core = {info(pr["core"])[0]} & least.keys() if pr["core"] else set()
    return core | {n for n, v in ((info(k)[0], v) for k, v in pr["materials"].items()) if v >= least.get(n, 999)}


def worth(rock, cfg):
    return bool(lit(rock, cfg))


def contents(rock, cfg):
    """[(material, percent, dimmed)] to show for a prospected rock, best first."""
    pr = rock[5]
    if not pr:
        return []
    hi, top = {info(h)[0] for h in cfg["wanted"]}, lit(rock, cfg)
    m = sorted(pr["materials"].items(), key=lambda q: (info(q[0])[0] not in top, info(q[0])[0] not in hi, -q[1]))
    return [(k, v, info(k)[0] not in top) for k, v in m[:cfg["max_materials"]]]


def glow(name, names):
    """Colour of a mineral if it is one of the glowing `names` of its rock, else None."""
    n = info(name)[0]
    return BRIGHT.get(n) or QColor(info(n)[3]) if n in names else None


def star(rock, cfg):
    """Glow colour of a rock worth a visit, else None."""
    names = lit(rock, cfg) if rock[3] != "mined" else None
    return next(c for c in (glow(n, names) for n in [q[0] for q in contents(rock, cfg)] + [rock[5]["core"] or ""]) if c) if names else None


def judged(s, cfg):
    """What the rocks of a result s are to the player: worked out once per result, painted many times. Arrays known (prospected or mined), fresh, spent
    (see spent()); shine: colour of each or None; at: number of a rock by its id on the server's map."""
    R, key, t = s["rocks"], (tuple(cfg["wanted"].items()), cfg["max_materials"]), s.get("_judged")
    if t is None or t.R is not R or t.key != key:
        known = np.array([q[5] is not None or q[3] == "mined" for q in R], bool)
        shine, out = [None] * len(R), np.zeros(len(R), bool)
        for i in np.flatnonzero(known):
            shine[i], out[i] = star(R[i], cfg), spent(R[i], cfg)
        t = s["_judged"] = SimpleNamespace(R=R, key=key, known=known, shine=shine, bright=np.array([c is not None for c in shine], bool), spent=out, at={q[11]: i for i, q in enumerate(R) if len(q) > 11 and q[11]})
    return t


def hidden(V, I):
    """For each of the rocks I: does another mapped rock stand in front of its middle?"""
    d, r = np.maximum(V["dist"], 1), V["r"]
    size = r / d * F
    # nothing real is around the ship itself, whatever the map says; and a pebble hides nobody
    B = np.flatnonzero(V["front"] & (d > 1.1 * r) & (size > 15))
    out = np.zeros(len(I), bool)
    for n, i in enumerate(I):
        b = B[(d[B] < d[i] - r[i]) & (size[B] > .6 * size[i])]       # one in front ends before this one begins: a rock mapped twice does not hide itself
        out[n] = np.any(np.hypot(*(V["uv"][b] - V["uv"][i]).T) < size[b])
    return out


def ahead(R, V, cfg, before=None):
    """Index of the rock the ship looks at, or None: the nearest prospected or mined one that covers the middle of the view or lies within look_margin of it.
    The one picked `before` (its id) is let go a little later, so that the card does not flicker at the edge.
    A rock that is not worth a visit needs less: a third more than its size counts, for its place is not exact, but no other mapped rock may hide it."""
    if not len(R):
        return None
    J, only = judged(V["state"], cfg), cfg["grey"] == "aimed"
    dist = np.maximum(V["dist"], 1)
    size, off = V["r"] / dist * F, np.where(V["front"], np.hypot(*(V["uv"] - CENTER).T), np.inf)
    best, out = np.inf, None
    size = np.where(J.spent, 1.35, 1) * size
    for i in np.flatnonzero(J.known & (off < 1.25 * np.maximum(cfg["look_margin"], size))).tolist():
        d, k = dist[i], 1.25 if R[i][0] == before else 1
        if off[i] >= max(cfg["look_margin"], size[i]) * k or d * (.95 if k > 1 else 1) >= best:
            continue
        if only and J.spent[i] and hidden(V, [i])[0]:
            continue
        best, out = d * (.95 if k > 1 else 1), i
    return out


def spent(rock, cfg):
    """No reason to go there (again): mined, or prospected and not enough of anything wanted in it."""
    return rock[3] == "mined" or bool(rock[5]) and not worth(rock, cfg)


@lru_cache(400)
def _card(w, h, k, shine, icons, head_h, core, mats, grey, dead, dpr):
    """A card without its first line. mats: (name, percent, dimmed, glow colour or None)."""
    s, m = 15 * k, 8 * k                                 # m: room for the halo
    c = QPixmap(int(np.ceil((w + 2 * m) * dpr)), int(np.ceil((h + 2 * m) * dpr))); c.setDevicePixelRatio(dpr); c.fill(Qt.transparent)
    p = QPainter(c); p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing); p.translate(m, m)
    r = QRectF(0, 0, w, h)
    if shine:
        halo = QColor.fromRgba(shine); halo.setAlpha(90)
        p.setBrush(Qt.NoBrush); p.setPen(QPen(halo, 8 * k)); p.drawRoundedRect(r, 5, 5)
        p.setPen(QPen(QColor.fromRgba(shine), 2.4 * k)); p.setBrush(QColor(4, 14, 30, 215)); p.drawRoundedRect(r, 4, 4)
    else:
        p.setPen(Qt.NoPen); p.setBrush(BACK); p.drawRoundedRect(r, 4, 4)
    cx, cy = 6 * k, 3 * k + head_h
    if icons:
        if core:
            badge(p, cx + s * .8, cy + s * .85, s * 1.6, core, dead)
            p.setPen(QPen(QColor("#ffd23c"), 2)); p.setBrush(Qt.NoBrush); p.drawEllipse(QPointF(cx + s * .8, cy + s * .85), s * 1.02, s * 1.02)
            cx += s * 2.2
        for n, v, dim, g in mats:
            g = QColor.fromRgba(g) if g else None
            if g:
                halo = QColor(g); halo.setAlpha(110)
                p.setPen(Qt.NoPen); p.setBrush(halo); p.drawEllipse(QPointF(cx + s * .75, cy + s * .85), s * .98, s * .98)
            badge(p, cx + s * .75, cy + s * .85, s * 1.5, n, dim or dead)
            p.setPen(MINED if grey else QColor(188, 197, 207) if dim else g or TEXT); p.setFont(font(s, not dim))
            t = f"{v:.0f}%"
            p.drawText(QRectF(cx + s * 1.65, cy, 80 * k, s * 1.7), Qt.AlignVCenter | Qt.AlignLeft, t)
            cx += s * 1.7 + wide(int(s), True, t) + 8 * k
    else:
        if core:
            p.setPen(QColor("#ffd23c") if not dead else MINED); p.setFont(font(s, True)); p.drawText(QRectF(cx, cy, w, s * 1.35), Qt.AlignVCenter, "CORE " + info(core)[0]); cy += s * 1.35
        for n, v, dim, g in mats:
            p.setPen(MINED if grey else QColor(188, 197, 207) if dim else QColor.fromRgba(g) if g else QColor(info(n)[3])); p.setFont(font(s, not dim))
            p.drawText(QRectF(cx, cy, w, s * 1.35), Qt.AlignVCenter, f"{info(n)[0]} {v:.0f}%"); cy += s * 1.35
    p.end()
    return c


def label(p, x, y, rock, dist, cfg, side=1, clear_of=()):
    """Text block next to a rock, moved down until it covers none of `clear_of`. Returns its rectangle, or None if there is no room nearby."""
    k = cfg["label_scale"]
    _, _, _, st, age, pr, tons, stand_in, *_ = rock
    s, y_wanted = 15 * k, y
    icons, dead = cfg["icons"], st == "mined"
    M = contents(rock, cfg) if icons or not dead else []                  # names take room: a mined rock gets one line
    names, core, px = lit(rock, cfg), pr["core"] if pr else None, max(int(s), 7)
    head = f"{dist/1000:.2f} km" if dist >= 1000 else f"{dist:.0f} m"
    if stand_in:
        head = "~" + head
    if len(rock) > 10 and not rock[10]:
        head += " ?"                                                         # one player only has said so far what is in it
    if dead:
        head += f"   MINED{f' {tons} t' if tons else ''} {ago(age)}"
    grey = spent(rock, cfg)
    poor = grey and not dead
    if poor:
        head += "   POOR"
    much = CONTENT.get((pr["content"] or "").strip().lower()) if pr and not poor else None      # much of nothing is no news
    w = head_w = wide(px, True, head)
    if much:
        w += 8 * k + wide(px, True, much[0])
    if icons:
        w = max(w, sum(s * 1.7 + wide(px, True, f"{v:.0f}%") + 8 * k for _, v, _ in M) + (s * 2.2 if core else 0))
        h = s * 1.35 + (s * 1.75 if M or core else 0)
    else:
        w = max([w] + [wide(px, True, f"{info(n)[0]} {v:.0f}%") for n, v, _ in M] + ([wide(px, True, "CORE " + info(core)[0])] if core else []))
        h = s * 1.35 * (1 + len(M) + bool(core))
    w = np.ceil((w + 12 * k) / 4) * 4                                     # the distance changes all the time: not a new card for every pixel
    x0, y = float(round(x if side > 0 else x - w)), float(round(y))
    r = QRectF(x0, y, w, h + 6 * k)
    for _ in range(12):
        hit = next((b for b in clear_of if b.intersects(r)), None)
        if hit is None:
            break
        y = float(np.ceil(hit.bottom() + 3))
        r.moveTop(y)
    moved = y - y_wanted
    if moved > 130 * k:
        return None
    if moved > 25 * k:
        p.setPen(QPen(QColor(200, 215, 230, 120), 1)); p.drawLine(QPointF(x, y_wanted + 8 * k), QPointF(x, y))
    shine = star(rock, cfg)
    c = _card(float(w), h + 6 * k, k, shine and shine.rgba(), icons, s * 1.35, core, tuple((n, v, dim, g.rgba() if g else None) for n, v, dim in M for g in [glow(n, names) if not dead else None]), grey, dead, p.device().devicePixelRatioF())
    p.drawPixmap(QPointF(x0 - 8 * k, y - 8 * k), c)
    p.setPen(MINED if grey else TEXT if pr else QColor(200, 215, 230, 190)); p.setFont(font(s, True))
    p.drawText(QRectF(x0 + 6 * k, y + 3 * k, w + 4, s * 1.35), Qt.AlignVCenter | Qt.AlignLeft, head)
    if much:
        p.setPen(MINED if grey else much[1]); p.drawText(QRectF(x0 + 6 * k + head_w + 8 * k, y + 3 * k, w + 4, s * 1.35), Qt.AlignVCenter | Qt.AlignLeft, much[0])
    return r


def bracket(p, x, y, r, col, width, dashed=False, cross=False):
    pen = QPen(col, width)
    pen.setCapStyle(Qt.RoundCap)
    if dashed:
        pen.setStyle(Qt.DotLine)
    p.setPen(pen); p.setBrush(Qt.NoBrush)
    q = QRectF(x - r, y - r, 2 * r, 2 * r)
    for a in (20, 110, 200, 290):
        p.drawArc(q, a * 16, 50 * 16)
    if cross:
        d = min(r * .35, 14)
        p.drawLine(QPointF(x - d, y - d), QPointF(x + d, y + d)); p.drawLine(QPointF(x - d, y + d), QPointF(x + d, y - d))


def tick(p, x, y, s, col):
    """Prospected, and nothing in it to come back for."""
    p.setPen(Qt.NoPen); p.setBrush(QColor(0, 0, 0, min(150, col.alpha()))); p.drawEllipse(QPointF(x, y), s * 1.35, s * 1.35)
    pen = QPen(col, s * .36); pen.setCapStyle(Qt.RoundCap); pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen); p.setBrush(Qt.NoBrush); p.drawPolyline(QPolygonF([QPointF(x - s * .7, y), QPointF(x - s * .15, y + s * .55), QPointF(x + s * .75, y - s * .55)]))


def centre(p, x, y, s, col, shine=None, hollow=False, cross=False):
    """Mark of fixed size s on the middle of a rock: calmer than an outline, whose size is an estimate of its own.
    Hollow: place only roughly known. Cross: mined."""
    p.setBrush(Qt.NoBrush)
    if shine:
        halo = QColor(shine); halo.setAlpha(90)
        p.setPen(QPen(halo, s * .9)); p.drawEllipse(QPointF(x, y), s * 1.25, s * 1.25)
    d = QPolygonF([QPointF(x, y - s), QPointF(x + s, y), QPointF(x, y + s), QPointF(x - s, y)])
    dark = QColor(0, 0, 0, min(190, col.alpha()))
    if cross:
        for c, w in ((dark, .75), (col, .35)):
            p.setPen(QPen(c, s * w)); h = s * .7
            p.drawLine(QPointF(x - h, y - h), QPointF(x + h, y + h)); p.drawLine(QPointF(x - h, y + h), QPointF(x + h, y - h))
    elif hollow:
        for c, w in ((dark, .7), (col, .32)):
            p.setPen(QPen(c, s * w)); p.drawPolygon(d)
    else:
        p.setPen(QPen(dark, s * .3)); p.setBrush(col); p.drawPolygon(d)


def rocks(p, live, cfg, now, size, V=None):
    """Markers on the rocks. size: (width, height) of the 16:9 view in overlay pixels; V: live.view(now), if it is known already. Returns painted rectangles."""
    W_, H_ = size
    k = W_ / 2048
    V = live.view(now) if V is None else V
    if V is None:
        return []
    s, out, used, small = V["state"], [], [], cfg["marker"] != "bracket"
    # when the position is vague, say so by fading instead of pointing at the wrong rocks
    fade = float(np.clip(1.4 - s["sd"] / 150, 0, 1))
    if fade <= 0:
        return []
    p.setOpacity(fade)
    R = s["rocks"]
    look = ahead(R, V, cfg, getattr(live, "looked", None)) if cfg["show"] != "none" else None
    live.looked = None if look is None else R[look][0]
    if cfg["show"] == "none" or not len(R):
        p.setOpacity(1)
        return out
    J, every = judged(s, cfg), cfg["show"] == "all"
    size_ = V["r"] / np.maximum(V["dist"], 1) * F
    u, v = V["uv"].T
    with np.errstate(invalid="ignore"):
        vis = V["front"] & (-size_ < u) & (u < 2048 + size_) & (-size_ < v) & (v < 790 + size_)
    show = vis & (J.known if not every else True)
    if cfg["grey"] == "aimed" and not every:
        I = np.flatnonzero(show & J.spent)
        show[I] = V["dist"][I] < CHECKED
        I = I[show[I]]; show[I] = ~hidden(V, I)
    if look is not None:
        show[look] = vis[look]
    order = np.flatnonzero(show); order = order[np.argsort(V["dist"][order])].tolist()      # near rocks matter most: they get the first pick of label space
    if look in order:
        order.remove(look); order.insert(0, look)              # after the one looked at
    off = np.flatnonzero(~vis & J.bright); off = off[np.argsort(V["dist"][off])][:6].tolist()       # the nearest
    for i in order:
        q, d = R[i], V["dist"][i]
        pr, st = q[5], q[3]
        u, v = (V["uv"][i] * k).tolist()
        r = size_[i] * k
        r = float(np.clip(r * 1.06, 9 * k, 0.6 * H_))
        if pr or st == "mined":
            shine = J.shine[i]
            col = QColor(shine or MINED)
            if not shine and i != look:
                col.setAlpha(210)
            t = float(np.clip(.09 * size_[i], 9, 20)) * k * cfg["label_scale"]          # a tick grows with its rock
            if small:
                r = (12 if shine else 8 if i != look else 9.5) * k * cfg["label_scale"]
                if shine or st == "mined":
                    centre(p, u, v, r, col, shine, hollow=q[7], cross=st == "mined")
                else:
                    r = t; tick(p, u, v, r, col)
                r *= 2                                   # the label keeps the same distance to the mark
            else:
                if shine:
                    halo = QColor(shine); halo.setAlpha(100)
                    bracket(p, u, v, r, halo, 12 * k)
                bracket(p, u, v, r, col, (4.2 if shine else 1.8) * k + .4, dashed=q[7], cross=st == "mined")
                if not shine and st != "mined":
                    tick(p, u, v, t, col)
            out.append(QRectF(u - r - 4, v - r - 4, 2 * r + 8, 2 * r + 8))
            if not shine and i != look:                  # only the mark, until the ship looks at it
                continue
            side = 1 if u < W_ * .78 else -1
            x, y = u + side * (r * .74 + 6 * k), v - r * .74 - 8 * k
            x, y = float(np.clip(x, 4, W_ - 4)), float(np.clip(y, 4, 780 * k))
            b = label(p, x, y, q, d, cfg, side, used)
            if b is not None:
                used.append(b); out.append(b)
        elif d < 7000:
            near = r > 16 * k                            # big and close: these matter, the rest is only a hint
            c = QColor(KNOWN); c.setAlpha(int(np.clip(260 - d / 25, 90, 235)) if near else int(np.clip(150 - d / 60, 35, 150)))
            if small:
                r = (6 if near else 3.5) * k * cfg["label_scale"]
                centre(p, u, v, r, c); r *= 2 if near else 1
            else:
                bracket(p, u, v, r, c, 1.4 * k, dashed=False)
            if near:
                p.setFont(font(11 * k * cfg["label_scale"])); p.setPen(c); p.drawText(QPointF(u + r * .75, v - r * .75), f"{d/1000:.1f}")
            out.append(QRectF(u - r - 4, v - r - 18 * k, 2 * r + 44 * k, 2 * r + 24 * k))
    if cfg["arrows"]:
        for i in off:
            d = V["dist"][i]
            x, y, z = V["v"][i]
            a = np.arctan2(y, x)
            cx, cy = CENTER[0] * k, 400 * k
            u, v = cx + np.cos(a) * 640 * k, cy + np.sin(a) * 330 * k
            p.setPen(QPen(QColor(0, 0, 0, 160), 1)); p.setBrush(J.shine[i])
            c, n, t = 14 * k, np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            o = np.array([u, v])
            p.drawPolygon(QPolygonF([QPointF(*(o + n * c)), QPointF(*(o - n * c * .7 + t * c * .8)), QPointF(*(o - n * c * .7 - t * c * .8))]))
            w = -n * 30 * k + o
            pr = R[i][5]
            m = pr["core"] or (contents(R[i], cfg)[0][0] if contents(R[i], cfg) else None)
            if m:
                badge(p, w[0], w[1], 20 * k, m)
            p.setPen(TEXT); p.setFont(font(12 * k, True)); p.drawText(QRectF(w[0] - 40 * k, w[1] + 11 * k, 80 * k, 16 * k), Qt.AlignCenter, f"{d/1000:.1f} km")
            out.append(QRectF(u - 60 * k, v - 50 * k, 120 * k, 100 * k))
    p.setOpacity(1)
    return out


def ahead_of_us(route, V, cfg):
    """The stops of a route (desk.Desk.now) that are still to come: rows (x, y, z, radius) seen from the ship, in metres. A rock on the map is where its mark is."""
    s = V["state"]; at = judged(s, cfg).at
    out = []
    for q in route["stops"][route["k"]:]:
        i = at.get(q["uid"])
        out.append((*V["v"][i], V["r"][i]) if i is not None else (*((s["Q"].T @ np.array(q["X"], float) - V["C"]) @ V["T"]), q["r"]))
    return np.array(out, float).reshape(-1, 4)


def path(p, route, live, cfg, now, size, V=None):
    """The way from the ship to the next stop and on to the ones after it, with beads every 250 m that show how fast one gets on.
    Returns where the next stop is, as a row of ahead_of_us(), or None when that is not known well enough."""
    V = live.view(now) if V is None else V
    if V is None or V["state"].get("Q") is None or V["state"]["sd"] > 150:
        return
    k, (W_, H_) = size[0] / 2048, size
    S = ahead_of_us(route, V, cfg)[:4]
    if not len(S):
        return
    d = np.linalg.norm(S[0, :3])
    # from a point a little in front of and below the ship: a line that begins in the eye is a dot
    P = np.vstack([[0, min(45, .15 * d), min(140, .3 * d)], S[:, :3]])
    p.setBrush(Qt.NoBrush)
    for j in range(len(P) - 1):
        a, b = P[j].copy(), P[j + 1].copy()
        if max(a[2], b[2]) < 30:
            continue
        if a[2] < 30:
            a = a + (b - a) * (30 - a[2]) / (b[2] - a[2])
        elif b[2] < 30:
            b = b + (a - b) * (30 - b[2]) / (a[2] - b[2])
        ua, ub = ((q[:2] / q[2] * F + CENTER) * k for q in (a, b))
        c = QColor(ROUTE); c.setAlpha((210, 110, 70, 45)[j])
        for col, w in ((QColor(0, 0, 0, c.alpha() // 2), 5), (c, 2.4)):
            p.setPen(QPen(col, w * k, Qt.SolidLine, Qt.FlatCap)); p.drawLine(QPointF(*ua), QPointF(*ub))       # round ends take four times as long
        L = np.linalg.norm(P[j + 1] - P[j])
        if j < 2 and L > 250:
            p.setPen(Qt.NoPen); p.setBrush(c)
            B = P[j] + (P[j + 1] - P[j]) * (np.arange(L % 250, L, 250) / L)[-40:, None]          # counted from the stop, so they stand still in space
            B = B[B[:, 2] > 30]
            for (u, v), r in zip(((B[:, :2] / B[:, 2:] * F + CENTER) * k).tolist(), (np.clip(9 * F / np.linalg.norm(B, axis=1), 1.6, 7) * k).tolist()):
                if 0 < u < W_ and 0 < v < H_:
                    p.drawEllipse(QPointF(u, v), r, r)
            p.setBrush(Qt.NoBrush)
    for j, (x, y, z, r) in enumerate(S):
        n, d = route["k"] + 1 + j, float(np.linalg.norm((x, y, z)))
        c = QColor(ROUTE); c.setAlpha((255, 170, 120, 90)[j])
        if z > 1:
            u, v = (np.array([x, y]) / z * F + CENTER) * k
            if -20 < u < W_ + 20 and -20 < v < H_ + 20:
                e = float(np.clip(1.25 * r / d * F, 24, 420)) * k * (1 if j == 0 else .8)
                if j == 0:
                    p.setPen(QPen(QColor(0, 0, 0, 130), 6 * k)); p.drawEllipse(QPointF(u, v), e, e)
                    p.setPen(QPen(c, 3 * k)); p.drawEllipse(QPointF(u, v), e, e)
                s = (17 if j == 0 else 13) * k * cfg["label_scale"]; f = font(s, True); p.setFont(f)
                t = str(n) if j else f"{n} / {len(route['stops'])}   {d / 1000:.1f} km" if d >= 950 else f"{n} / {len(route['stops'])}   {max(d - r, 0):.0f} m"
                w = QFontMetricsF(f).horizontalAdvance(t) + 12 * k; b = QRectF(u - w / 2, v - e - s * 1.7, w, s * 1.4)
                if b.top() < 4:
                    b.moveTop(v + e + 4 * k)
                p.setPen(Qt.NoPen); p.setBrush(c); p.drawRoundedRect(b, 4 * k, 4 * k); p.setPen(QColor(27, 18, 2)); p.drawText(b, Qt.AlignCenter, t); p.setBrush(Qt.NoBrush)
                continue
        if j == 0:                                       # out of view: which way to turn
            a = np.arctan2(y, x); o = np.array([W_ / 2 + np.cos(a) * 330 * k, 440 * k + np.sin(a) * 230 * k]); n_, t_ = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            p.setPen(QPen(QColor(0, 0, 0, 180), 2 * k)); p.setBrush(c)
            p.drawPolygon(QPolygonF([QPointF(*(o + n_ * 24 * k)), QPointF(*(o - n_ * 14 * k + t_ * 18 * k)), QPointF(*(o - n_ * 5 * k)), QPointF(*(o - n_ * 14 * k - t_ * 18 * k))]))
            f = font(16 * k * cfg["label_scale"], True); t = f"{n}   {d / 1000:.1f} km"; w = QFontMetricsF(f).horizontalAdvance(t) + 8 * k
            q = o - n_ * (24 * k + np.hypot(n_[0] * w / 2, n_[1] * 14 * k)); p.setPen(c); p.setFont(f)
            p.drawText(QRectF(q[0] - w / 2, q[1] - 12 * k, w, 24 * k), Qt.AlignCenter, t); p.setBrush(Qt.NoBrush)
    return S[0]


def status(p, live, cfg, now, x, y, k, more=()):
    """Small panel: what the mapper knows and what it needs. more: further lines (text, colour)."""
    s = live.state
    R = s.get("rocks", [])
    n = len(R)
    pr = [r for r in R if r[5]]
    mined = sum(r[3] == "mined" for r in R)
    ok = s.get("in_ring") and s.get("C") is not None and s.get("sd", 1e9) < 150
    st = s.get("status", "")
    dark = s.get("in_ring") and not s.get("night", True)
    ok = ok and not dark
    L = [("NIGHT VISION IS OFF - turn it on to map asteroids", WARN)] if dark else []
    L.append((st, FRESH if ok else WARN))
    if s.get("in_ring"):
        L.append((f"{s.get('site', '?')}{'  · on the map' if s.get('recognised') else '  · a new place, not on the map before' if s.get('new') else '  · looking for it on the map' if s.get('server') == 'online' else ''}", TEXT))
        L.append((f"{n} rocks   {len(pr)} prospected   {mined} mined", TEXT))
        if s.get("C") is not None:
            d = np.linalg.norm(s["C"] + s["V"] * min(max(now - s["t"], 0), 1.0))
            L.append((f"beacon {d/1000:.2f} km   ±{min(s['sd'], 9999):.0f} m", QColor(170, 185, 200)))
    if s.get("server") != "online" and s.get("in_ring"):
        L.append(("replay: no map server" if s.get("server") is None else f"map server: {s['server']}", QColor(170, 185, 200) if s.get("server") is None else WARN))
    return panel(p, L + list(more), ok, x, y, k)


def locked(p, why, x, y, k):
    """All there is to see until the map server has let the player in."""
    return panel(p, [("ED-AMC is not connected", WARN), (why[:1].upper() + why[1:], TEXT)], False, x, y, k)


def panel(p, L, ok, x, y, k):
    f = font(13 * k); fm = QFontMetricsF(f)
    w, h = max(fm.horizontalAdvance(t) for t, _ in L) + 34 * k, len(L) * 18 * k + 10 * k
    r = QRectF(x, y, w, h)
    p.setPen(Qt.NoPen); p.setBrush(BACK); p.drawRoundedRect(r, 6, 6)
    p.setBrush(FRESH if ok else WARN); p.drawEllipse(QPointF(x + 12 * k, y + 14 * k), 4 * k, 4 * k)
    p.setFont(f)
    for i, (t, c) in enumerate(L):
        p.setPen(c); p.drawText(QRectF(x + 24 * k, y + 5 * k + i * 18 * k, w, 18 * k), Qt.AlignVCenter, t)
    return r


def minimap(p, live, cfg, now, x, y, size, route=None, V=None):
    """Seen from above the ring; the ship is in the middle and its nose points up."""
    r = QRectF(x, y, size, size)
    V = live.view(now) if V is None else V
    if V is None:
        return None
    s = V["state"]
    p.setPen(QPen(QColor(120, 160, 200, 90), 1)); p.setBrush(BACK); p.drawEllipse(r)
    w = s["w"]
    n = w / np.linalg.norm(w) if np.linalg.norm(w) > 1e-6 else V["T"][:, 1]
    f = V["T"][:, 2] - n * (V["T"][:, 2] @ n)
    f = f / np.linalg.norm(f) if np.linalg.norm(f) > .05 else V["T"][:, 0]
    g = np.cross(n, f)
    if g @ V["T"][:, 0] < 0:
        g = -g
    R = s["rocks"]
    X = rows(s)[0] - V["C"]; J = judged(s, cfg)
    P = np.c_[X @ g, -(X @ f)]
    span = 4000.0
    if len(R):
        if J.known.any():
            span = float(np.clip(np.linalg.norm(P[J.known], axis=1).min() * 1.6, 2500, 9000))
    c, z = np.array([x + size / 2, y + size / 2]), size / 2 / span
    p.setPen(QPen(QColor(120, 160, 200, 60), 1)); p.setBrush(Qt.NoBrush)
    for m in range(1, int(span / 1000) + 1, max(1, int(span / 3000))):
        p.drawEllipse(QPointF(*c), m * 1000 * z, m * 1000 * z)
    k = size / 230
    near = np.linalg.norm(P, axis=1) <= span * .97
    at = c + P * z
    bare = near & ~J.known
    p.setPen(Qt.NoPen); p.setBrush(KNOWN)
    for (u, v), r in zip(at[bare].tolist(), np.maximum(rows(s)[1][bare] * z, 1.3).tolist()):
        p.drawEllipse(QPointF(u, v), r, r)
    for i in np.flatnonzero(near & J.known).tolist():
        u, v = at[i].tolist()
        q = R[i]
        if q[3] == "mined":
            p.setPen(QPen(MINED, 1.6)); d = 3.5 * k; p.drawLine(QPointF(u - d, v - d), QPointF(u + d, v + d)); p.drawLine(QPointF(u - d, v + d), QPointF(u + d, v - d))
        else:
            m = q[5]["core"] or (contents(q, cfg)[0][0] if contents(q, cfg) else "?")
            badge(p, u, v, 14 * k, m, bool(J.spent[i]))
    if route and s.get("Q") is not None:
        Y = ahead_of_us(route, V, cfg)[:, :3] @ V["T"].T; Y = np.vstack([c, *(c + a * min(1, span * .95 / max(np.linalg.norm(a), 1)) * z for a in np.c_[Y @ g, -(Y @ f)])])
        p.setPen(QPen(ROUTE, 1.6 * k)); p.setBrush(Qt.NoBrush)
        for a, b in zip(Y[:-1], Y[1:]):
            p.drawLine(QPointF(*a), QPointF(*b))
        if len(Y) > 1:
            p.drawEllipse(QPointF(*Y[1]), 9 * k, 9 * k)
    b = np.array([-V["C"] @ g, V["C"] @ f])
    d = np.linalg.norm(b)
    b = b / max(d, 1) * min(d, span * .95)
    u, v = c + b * z
    p.setPen(QPen(QColor("#ffa53c"), 2)); p.setBrush(Qt.NoBrush); a = 5 * k
    p.drawPolygon(QPolygonF([QPointF(u, v - a), QPointF(u + a, v), QPointF(u, v + a), QPointF(u - a, v)]))
    p.setPen(Qt.NoPen); p.setBrush(TEXT)
    p.drawPolygon(QPolygonF([QPointF(c[0], c[1] - 7 * k), QPointF(c[0] + 5 * k, c[1] + 5 * k), QPointF(c[0], c[1] + 2 * k), QPointF(c[0] - 5 * k, c[1] + 5 * k)]))
    p.setPen(QColor(160, 180, 200)); p.setFont(font(10 * k)); p.drawText(QRectF(x, y + size - 16 * k, size, 14 * k), Qt.AlignCenter, f"{span/1000:.1f} km")
    return r
