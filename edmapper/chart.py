"""The rock map: which known rocks should be in view, are they there, and what do the newest surfaces say about them.

`rocks` is always the engine's dict id -> Rock. Places are kept with a full 3x3 error matrix, because the direction to a rock is known at
once and its distance only little by little. `trust` counts whether a rock keeps showing up where the map says it is."""
import numpy as np
from .camera import CENTER, F, project

VIEW = 330, 1720, 40, 780             # part of the picture where rocks are looked for
CLEAR = 420, 1640, 70, 740            # part where one that does not show up is really missing
LOSS = .12, .45, .8, 20               # trust lost when it is not seen: behind a bigger rock, beside or behind others, in the open; after this many sights half as much
NEW, SIDE = (1.2, .02), .94           # a look counts in full when it comes that long (s) or that far round (rad) after the last one; cosine between two looks that see different sides of a rock (20 degrees)
KNOWN = 4                             # distances that make a rock established
TOP, GONE = 5.0, -1.5                 # trust: most, and where a rock is given up


def in_view(rocks, C, R):
    """[(id, u, v, radius px, distance)], nearest first."""
    N = [i for i, q in rocks.items() if not q.stand_in]
    if not N:
        return []
    X, r = np.array([rocks[i].X for i in N]), np.array([rocks[i].radius for i in N])
    v = (X - C) @ R
    n = np.linalg.norm(v, axis=1)
    uv, front = project(v)
    px = F * r / np.maximum(n, 1)
    g = np.flatnonzero(front & (n > 1.05 * r) & (n < 6000) & (px > 8) & (uv[:, 0] > VIEW[0]) & (uv[:, 0] < VIEW[1]) & (uv[:, 1] > VIEW[2]) & (uv[:, 1] < VIEW[3]))
    return [(N[q], uv[q, 0], uv[q, 1], px[q], n[q]) for q in g[np.argsort(n[g])]]


def match(view, det):
    """id -> index in det, for the rocks that are where they should be."""
    m, free = {}, np.ones(len(det), bool)
    for i, u, v, px, _ in view:
        if not free.any():
            break
        e = np.hypot(det["u"] - u, det["v"] - v) / (8 + .45 * px) + np.abs(np.log(det["r"] / px)) / .5
        j = int(np.where(free, e, np.inf).argmin())
        if e[j] < 1.2:
            m[i], free[j] = j, False
    return m


def judge(rocks, view, found, det, t):
    """A rock that is seen gains trust; one that is missing where nothing hides it loses it."""
    for i, u, v, px, _ in view:
        q = rocks[i]
        if i in found:
            q.trust, q.hit, q.seen = min(q.trust + .5, TOP), q.hit + 1, t
        elif px >= 14 and CLEAR[0] < u < CLEAR[1] and CLEAR[2] < v < CLEAR[3]:
            e = np.hypot(det["u"] - u, det["v"] - v)
            hidden, partly = ((e < .8 * det["r"]) & (det["r"] > 1.4 * px)).any(), (e < .9 * det["r"] + .4 * px).any()      # behind a bigger rock; something is there
            q.trust, q.miss = max(q.trust - (LOSS[0] if hidden else LOSS[1] if partly else LOSS[2]) / (1 + q.hit / LOSS[3]), GONE - .5), q.miss + (not partly)


def _settle(mem):
    """Place and error from the lines of sight and the best distances."""
    A, b, T = mem
    for x, d, s in T:
        I = np.outer(d, d) / s ** 2
        A, b = A + I, b + I @ x
    e, v = np.linalg.eigh(A)
    A = v @ np.diag(np.maximum(e, 1e-7)) @ v.T
    return np.linalg.solve(A, b), v @ np.diag(1 / np.maximum(e, 1e-7) + 5.0 ** 2) @ v.T      # never sure for ever: rocks are lumpy, and errors are shared


def _line(mem, C, d, across, weight=1.0):
    """One more look: the centre lies on the line from C along d."""
    A, b, T = mem
    W = (np.eye(3) - np.outer(d, d)) * (weight / across ** 2)
    return A + W, b + W @ C, T


def _news(q, t, d):
    """How much a look at time t along d says that the looks before did not. A silhouette is lumpy: its middle is off by the same amount
    until the rock has turned a little or is seen from elsewhere."""
    return 1.0 if q.look is None else float(min(abs(t - q.look[0]) / NEW[0] + np.linalg.norm(d - q.look[1]) / NEW[1], 1.0))


def _depth(mem, x, d, s):
    """A distance from the texture. The rock's own spin fakes some of it, the same way in every reading, so readings along one line are not
    averaged: the best one stands. Looks from clearly different sides do count together."""
    A, b, T = mem
    for k, (y, e, r) in enumerate(T):
        if d @ e > SIDE:
            return (A, b, T[:k] + [(x, d, s)] + T[k + 1:]) if s < r else mem
    return A, b, T[-3:] + [(x, d, s)]


def fuse(rocks, surfaces, found, C, t, det, R):
    """What the newest key frame says about the rocks. Outlines give lines of sight, which cross at the centre of the rock whatever its spin;
    texture gives the distance at once, but roughly. Returns the surfaces that belong to no known rock:
    [(centre, radius, covariance, relative error of the distance, mem)]."""
    by_det = {j: i for i, j in found.items()}
    N = [i for i, q in rocks.items() if not q.stand_in]
    X = np.array([rocks[i].X for i in N]).reshape(-1, 3)
    new, taken = [], set()
    look = lambda j: ((lambda d: d / np.linalg.norm(d))(R @ np.array([*(np.array([det["u"][j], det["v"][j]]) - CENTER) / F, 1.0])),
                      ((.12 if det["clean"][j] else .3) * det["r"][j] + 3) / F)

    def update(q, mem, j, n):
        d, a = look(j)
        far = np.linalg.norm(q.X - C)
        px = F * q.radius / max(far, 1)
        if px > 60 and det["r"][j] < .75 * px and not det["clean"][j]:           # a strut or the edge of the picture cuts it: this is not its middle
            q.n_obs, q.seen = q.n_obs + 1, t
            return
        mem = _line(mem, C, d, max(a * far, 2.0), _news(q, t, d))
        y, cov = _settle(mem)
        if q.spot is not None and np.linalg.norm(y - q.spot) > max(1.5 * q.radius, np.linalg.norm(q.X - q.spot)) + 30:
            return                                       # away from where the limpet sits: this is another rock's outline
        if q.strays(y):
            return
        q.look, q.when = (t, d), t if q.when is None else q.when + (t - q.when) / min(q.solves + 2, 40)
        q.radius = float(np.exp((1 - n) * np.log(q.radius) + n * np.log(det["r"][j] / F * np.linalg.norm(y - C))))
        q.place(y, cov, mem)
        if q.spot is not None:                           # the limpet sits on its surface
            q.radius = max(q.radius, .75 * float(min(np.linalg.norm(y - q.spot), 400)))
        q.n_obs, q.seen = q.n_obs + 1, t

    begin = lambda q: q.mem if q.mem is not None else (np.linalg.inv(q.spread()), np.linalg.solve(q.spread(), q.X), [])
    for x, r, I, _, j, rel in surfaces:
        P, mine, best = np.linalg.inv(I), by_det.get(j), None
        n = np.linalg.norm(x - C)
        for z in np.flatnonzero(np.linalg.norm(X - x, axis=1) < .6 * n + 100):
            i, q = N[z], rocks[N[z]]
            if i in taken:       # that one is seen elsewhere in this very picture
                continue
            e = q.X - x
            m2 = e @ np.linalg.solve(P + q.spread() + np.eye(3) * (.25 * max(r, q.radius)) ** 2, e)
            size = abs(np.log(np.linalg.norm(q.X - C) * r / n / q.radius))
            if m2 < (16 if i == mine else 9) and size < .55:
                c = m2 + 4 * size - (3 if i == mine else 0)
                if best is None or c < best[0]:
                    best = c, i
        d = (x - C) / n
        s = float(np.sqrt(d @ P @ d))
        if best is not None and best[1] != mine:         # would it then be where the outline is?
            q, (u, a) = rocks[best[1]], look(j)
            y = _settle(_line(_depth(begin(q), x, d, s), C, u, max(a * np.linalg.norm(q.X - C), 2.0), _news(q, t, u)))[0] - C
            if np.linalg.norm(y / np.linalg.norm(y) - u) > .7 * det["r"][j] / F:
                best = None
        if best is None and mine is not None and rocks[mine].solves >= KNOWN and rocks[mine].trust >= 1:
            continue                                     # this outline has its rock; its spin fakes other distances, above all while the ship stands still
        if best is None:
            part = next((q for q in (rocks[i] for i in N) if q.trust > 0 and q.solves > 1 and r < .9 * q.radius and q.sd < q.radius
                         and np.linalg.norm(q.X - x) < q.radius + .2 * r + min(s, .5 * q.radius)), None)
            if part is not None:                         # a piece of a rock that is known already
                part.seen, part.trust = t, min(part.trust + .25, TOP)
            elif rel < .8:
                u, a = look(j)
                mem = _depth(_line((np.eye(3) * 1e-7, x * 1e-7, []), C, u, a * n), x, d, s)
                new.append((x, r, _settle(mem)[1], rel, mem))
            continue
        q = rocks[best[1]]
        taken.add(best[1])
        # an error in the angle makes a distance error that grows with its square: judge it at the distance believed in, else short readings win
        far = np.clip(np.linalg.norm(q.X - C) / n, .6, 1.7)
        update(q, _depth(begin(q), x, d, s * far ** 2), j, .25)
        q.solves += 1
    for i, j in found.items():                           # outlined, but without a distance this time
        q = rocks[i]
        if i not in taken and det["clean"][j] and det["r"][j] > 12 and q.solves > 0:
            update(q, begin(q), j, .1)
    return new


def overlaps(rocks, C):
    """Two rocks cannot be in the same place: entries that overlap are pieces of one. [(id that stays, id that goes, centre, radius)]"""
    N = [i for i, q in rocks.items() if not q.stand_in and q.trust > 0 and q.solves > 1 and q.sd < .7 * q.radius + 25]
    if len(N) < 2:
        return []
    X, r, sd = np.array([rocks[i].X for i in N]), np.array([rocks[i].radius for i in N]), np.array([rocks[i].sd for i in N])
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    out, used = [], set()
    ok = lambda i, k: rocks[i].fits(rocks[k].spot) and rocks[k].fits(rocks[i].spot)
    for a, b in zip(*np.nonzero(D < .8 * (r[:, None] + r[None]))):
        if r[a] < r[b] or a == b or r[a] == r[b] and a > b or {a, b} & used or np.hypot(sd[a], sd[b]) > .6 * r[a] or not ok(N[a], N[b]):
            continue
        inside = D[a, b] < r[a]
        if not inside and np.linalg.norm(X[a] - C) > 25 * r[a]:      # halves are only told apart from neighbours when they are near
            continue
        used |= {a, b}
        if (sd[b] < .6 * sd[a] or rocks[N[b]].spot is not None and rocks[N[a]].spot is None) and r[b] > .4 * r[a]:                           # the small one is the better known: the big one was a blurred view of it
            out.append((N[b], N[a], X[b], float(r[b])))
            continue
        R = float(np.clip((D[a, b] + r[a] + r[b]) / 2, r[a], 1.4 * r[a])) if r[b] > .5 * r[a] else r[a]
        way = (X[b] - X[a]) / max(D[a, b], 1e-6)
        out.append((N[a], N[b], X[a] + way * (R - r[a]), float(R)))
    return out


def carry(rocks, D, share, t):
    """The ship turned out to be off by D, and share(time) of that already earlier: rocks mapped on the way were put off with it."""
    for q in rocks.values():
        if not q.stored:
            f = share(q.seen if q.when is None else q.when)
            if f > .01:
                q.shift(D * f)


def plane(X):
    """The ring is flat: unit normal of the layer the rocks X lie in and its error in radians, or None if it does not show yet."""
    if len(X) < 30:
        return None
    Y = X - np.median(X, 0)
    g = np.ones(len(X), bool)
    for _ in range(5):
        e, v = np.linalg.eigh(np.cov(Y[g].T))
        h = np.abs(Y @ v[:, 0])
        g = h < 4.5 * np.median(h) + 50
    a, b = np.sqrt(e[:2])
    return (v[:, 0], 0.03 + 1.5 * a / b / np.sqrt(g.sum() / 4)) if b > 2.5 * a and g.sum() > 25 else None
