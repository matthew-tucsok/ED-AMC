"""Follow asteroids from frame to frame in rotation-compensated direction space."""
from dataclasses import dataclass, field
import numpy as np
from .camera import F, rays


MEMORY = 50.0                      # s; as long as the window of the joint solve


@dataclass
class Track:
    id: int
    d: np.ndarray                       # last direction in the rock frame
    r: float                            # last angular radius (px)
    t: float
    w: np.ndarray = field(default_factory=lambda: np.zeros(3))      # direction change per second (parallax)
    n: int = 1
    missed: int = 0
    obs: list = field(default_factory=list)                         # (time, direction, radius px, clean, sigma px)
    landmark: int | None = None
    X: np.ndarray | None = None                                     # where the last joint solve put it (ring frame), if it had a say
    cov: np.ndarray | None = None                                   # how sure that is
    size: float = 0.0                                               # its radius in metres at that place


class Tracker:
    """Nearest-neighbour association with prediction. `update` returns [(track, detection index)]."""

    def __init__(self, max_missed=6):
        self.tracks, self.next_id, self.max_missed, self.dead = [], 1, max_missed, []

    def update(self, t, R, det, visible=None):
        """R: camera -> rock frame. det: structured array from rocks.detect."""
        d = rays(np.c_[det["u"], det["v"]]) @ R.T
        r = det["r"].astype(float)
        out, used = [], np.zeros(len(d), bool)
        T = self.tracks
        if T and len(d):
            P = np.array([k.d + k.w * (t - k.t) for k in T])
            P /= np.linalg.norm(P, axis=1, keepdims=True)
            tr = np.array([k.r for k in T])
            age = np.array([k.missed for k in T])
            new = np.array([k.n < 3 for k in T])
            px = 2 * np.sin(np.arccos(np.clip(P @ d.T, -1, 1)) / 2) * F
            gate = (3 + 0.22 * tr + 2.0 * age + 6 * new)[:, None]
            size = np.abs(np.log(r[None] / tr[:, None]))
            # shapes that merge for a moment start a track of their own: the older track must get its rock back
            old = np.minimum([k.n for k in T], 20)[:, None] / 20
            cost = np.where((px < gate) & (size < 0.30 + 0.03 * age[:, None]), px / gate + size / 0.3 - 0.8 * old, np.inf)
            order = np.argsort(cost, axis=None)
            tu = np.zeros(len(T), bool)
            for q in order:
                i, j = divmod(int(q), len(d))
                if not np.isfinite(cost[i, j]):
                    break
                if tu[i] or used[j]:
                    continue
                tu[i] = used[j] = True
                k, dt = T[i], max(t - T[i].t, 1e-3)
                v = (d[j] - k.d) / dt
                g = 1.0 if k.n == 1 else 0.35
                k.w += g * (v - k.w) if bool(det["clean"][j]) or k.n < 3 else 0.1 * (v - k.w)
                k.d, k.r, k.t, k.missed = d[j], 0.6 * k.r + 0.4 * r[j], t, 0
                k.n += 1
                k.obs.append((t, d[j], r[j], bool(det["clean"][j]), float(det["s"][j])))
                out.append((k, j))
            for i in np.flatnonzero(~tu):
                T[i].missed += 1
        for j in np.flatnonzero(~used):
            k = Track(self.next_id, d[j], r[j], t)
            k.obs.append((t, d[j], r[j], bool(det["clean"][j]), float(det["s"][j])))
            self.next_id += 1
            T.append(k)
            out.append((k, j))
        self.dead += [k for k in T if k.missed > self.max_missed and k.n >= 5]
        self.tracks = [k for k in T if k.missed <= self.max_missed]
        self.dead = [k for k in self.dead if t - k.t < MEMORY]
        return out

    def revive(self, old, new):
        """`new` turned out to be `old` seen again: go on with the old one and everything known about it."""
        old.obs += new.obs
        old.d, old.w, old.r, old.t, old.missed, old.n = new.d, new.w, new.r, new.t, new.missed, old.n + new.n
        self.tracks = [old if k is new else k for k in self.tracks]
        self.dead = [k for k in self.dead if k is not old]
