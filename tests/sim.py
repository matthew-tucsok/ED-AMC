"""A simulated ring: true rock positions, a star field, a beacon and a ship. Produces the per-frame features the vision stage would."""
from datetime import datetime, timezone
import numpy as np
from edmapper.camera import F, H, W, project
from edmapper.compass import Compass
from edmapper.hud import BeaconObs
from edmapper.rocks import DTYPE
from edmapper.solve import rot

SPIN = 2 * np.pi / 7.35 / 3600


def look(fwd, up=np.array([0, -1.0, 0])):
    """camera->ring rotation with z along fwd (x right, y down)."""
    z = fwd / np.linalg.norm(fwd)
    x = np.cross(-up, z); x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


class Ring:
    def __init__(self, seed=0, n=420):
        g = np.random.default_rng(seed)
        self.X = np.c_[g.uniform(-9000, 9000, n), g.uniform(-900, 900, n), g.uniform(-9000, 9000, n)]
        self.r = np.clip(np.exp(g.normal(4.3, 0.55, n)), 20, 330)
        s = g.normal(size=(2500, 3)); self.stars = s / np.linalg.norm(s, axis=1, keepdims=True)
        self.mag = g.uniform(200, 2700, len(s))
        self.w = np.array([0, SPIN, 0.0])          # ring axis = y
        q = g.normal(size=(n, 60, 3))
        self.skin = q / np.linalg.norm(q, axis=2, keepdims=True) * self.r[:, None, None] * g.uniform(.85, 1.1, (n, 60, 1))      # texture corners
        self.tumble = g.normal(0, np.radians(0.7), (n, 3))          # rad/s: rocks spin slowly

    def frame(self, t, C, Rr, g):
        """Features at UTC t for a ship at C with camera->ring rotation Rr."""
        v = (self.X - C) @ Rr
        uv, front = project(v)
        d = np.linalg.norm(v, axis=1)
        pr = self.r / d * F
        see = front & (d < 9000) & (uv[:, 0] > 180) & (uv[:, 0] < W - 180) & (uv[:, 1] > 0) & (uv[:, 1] < 800) & (pr > 5)
        out, pts = [], []
        for i in np.flatnonzero(see):
            o = see & (d < d[i]) & (np.hypot(*(uv - uv[i]).T) < 0.9 * (pr + pr[i]))       # something in front
            hidden = (o & (np.hypot(*(uv - uv[i]).T) < pr - 0.3 * pr[i])).any()
            if hidden or g.random() < 0.05:
                continue
            clean = not o.any()
            s = np.hypot(0.5, 0.05 * pr[i])
            out.append((*(uv[i] + g.normal(0, 0.7 * s, 2)), pr[i] * np.exp(g.normal(0, 0.05)), clean, s, clean, len(out) + 1))
            skin = self.skin[i] @ rot(self.tumble[i] * (t % 86400)).T
            P = self.X[i] + skin
            q, f = project((P - C) @ Rr)
            face = np.flatnonzero(f & (((C - P) * skin).sum(1) > 0.2 * self.r[i] * np.linalg.norm(C - P, axis=1)))[:4 + int(pr[i] / 3)]
            pts += [(100 * i + j, *(q[j] + g.normal(0, .6, 2)), len(out)) for j in face if g.random() > .05]
        for _ in range(g.poisson(6)):                                                     # false detections
            out.append((g.uniform(200, 1800), g.uniform(20, 780), g.uniform(5, 60), g.random() < .5, 3, False, len(out) + 1))
        R = rot(-self.w * t) @ Rr                                                         # camera->star
        sv = self.stars @ R
        su, f = project(sv)
        k = f & (su[:, 0] > 0) & (su[:, 0] < W) & (su[:, 1] > 0) & (su[:, 1] < 800) & (g.random(len(sv)) > .12)
        st = np.c_[su[k] + g.normal(0, .25, (k.sum(), 2)), self.mag[k]]
        st = np.vstack([st, np.c_[g.uniform(0, W, 15), g.uniform(0, 800, 15), g.uniform(200, 900, 15)]])
        st = st[np.argsort(-st[:, 2])][:120]
        b, bf = project((-C @ Rr)[None])
        rng = np.linalg.norm(C)
        step = 10.0 if rng >= 1000 else 1.0
        bc = BeaconObs(*b[0], 45.0, round(rng / step) * step, step, .95) if bf[0] and 250 < b[0, 0] < 1700 and 60 < b[0, 1] < 720 else None
        gray = np.zeros((H // 2, W // 2), np.uint8); lab = np.zeros((H // 2, W // 2), np.uint16)
        pr = None if g.random() < .25 else (round(rng / step) * step, step, .9)
        if pr and g.random() < .03:
            pr = (pr[0] + g.choice([-1000, 1000, 100, -100, 3000]), step, .8)                # misread digit
        pts = np.array(pts).reshape(-1, 4)
        return np.array(out, DTYPE), st, bc, gray, lab, pr, None, None, None, (pts[:, 0].astype(int), pts[:, 1:3], pts[:, 3].astype(int))


def ev(name, t, **k):
    return dict(timestamp=datetime.fromtimestamp(round(t), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), event=name, **k)


def prospect_event(t, core=None, remaining=100.0, **mats):
    e = ev("ProspectedAsteroid", t, Materials=[dict(Name=k, Proportion=v) for k, v in mats.items()], Content_Localised="Material Content: High", Remaining=remaining)
    if core:
        e["MotherlodeMaterial"] = core
    return e


class Flight:
    """Flies through waypoints at constant speed while looking at a given point; yields (t, features)."""
    def __init__(self, ring, engine, t0, seed):
        self.ring, self.e, self.t, self.g, self.truth = ring, engine, t0, np.random.default_rng(seed), []
        self.Rr = self.C = None
        self.V, self.off = np.zeros(3), ()                     # off: instruments this ship does without

    def leg(self, a, b, look_at, speed=170.0, dt=0.1, seconds=None):
        # the ship accelerates at up to 35 m/s2 toward a point running ahead along the leg
        b = np.asarray(b, float)
        C = np.asarray(a, float) if self.C is None else self.C
        n = 10 ** 6 if seconds is None else int(seconds / dt)
        for i in range(n):
            gap = b - C
            d = np.linalg.norm(gap)
            if seconds is None and (d < 25 or i > 6000):
                break
            v = gap / max(d, 1e-6) * min(speed, np.sqrt(2 * 25 * d), d / dt)
            dv = v - self.V
            self.V = self.V + dv * min(1, 35 * dt / max(np.linalg.norm(dv), 1e-9))
            C = C + self.V * dt
            want = look(np.asarray(look_at, float) - C)
            if self.Rr is not None:                                       # turn at most 25 deg/s
                q = want @ self.Rr.T
                ang = np.arccos(np.clip((np.trace(q) - 1) / 2, -1, 1))
                ax = np.array([q[2, 1] - q[1, 2], q[0, 2] - q[2, 0], q[1, 0] - q[0, 1]])
                if ang > 1e-6:
                    want = rot(ax / np.linalg.norm(ax) * min(ang, np.radians(25) * dt)) @ self.Rr
            self.Rr = want
            self.now = C
            f = list(self.ring.frame(self.t, C, self.Rr, self.g))
            if "gauge" not in self.off and self.g.random() > .1:
                f[6] = float(round(np.linalg.norm(self.V))), .9
            if "compass" not in self.off:
                to = rot(Compass.NOSE).T @ (-C @ self.Rr / np.linalg.norm(C))
                x, y = to[:2] + self.g.normal(0, .02, 2)
                k = min(1, .99 / np.hypot(x, y))
                f[8] = 790.0, 882.0, 40.0, x * k, y * k, 1 if to[2] > 0 else -1
            self.e.step(self.t, None, tuple(f))
            if self.e.want_solve():
                self.e.map_now()
            self.truth.append((self.t, C, self.Rr))
            self.C = C
            self.t += dt
