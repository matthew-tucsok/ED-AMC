"""How the ship turns when the controls move, learnt in flight from the star tracker. It bridges moments without stars
(side panel open, a rock filling the view, a stalled computer): on a test flight the attitude after a 1 s gap in a turn was
found again in 97 % of cases with it and 32 % without. It tells the star tracker where to look, and holds the attitude while no
stars are in view (about 1 degree off after 2 s and 5 after 20 s, tested where the stars told the truth)."""
import os
import threading
import time
from collections import deque
import numpy as np
from . import stick
from .solve import rot

LAG = 0.15                        # s from stick to picture
AXES = 18                         # 3 controllers with 6 axes


class Motion:
    def __init__(self, zones=None, drives=None):
        self.drives = drives                     # places of throttle and thrusters in the axes fed; None: unknown, any axis may be one
        self.zones = zones                       # [(place in the axes fed, dead zone)] of roll, pitch, yaw; None: unknown, all axes are tried
        self.ship = None
        self._reset()

    def _reset(self):
        self.log = deque(maxlen=3000)            # (t, axes); a minute at 50 per second
        self.ref, self.moved_t = None, -1e9      # where throttle and thrusters rest, and when one last left its place
        n = 2 * (len(self.zones) if self.zones else AXES)
        self.A, self.Y = np.eye(n) * 2.0, np.zeros((n, 3))
        self.B = np.zeros((n, 3))
        self.err, self.var, self.n = 0.0, 0.0, 0
        self.lock = threading.Lock()

    def feed(self, t, axes):
        a = np.nan_to_num(np.asarray(axes, float))
        u = a if self.drives is None else a[self.drives]      # an axis the game does not use may flutter as it likes
        if self.ref is None or len(self.ref) != len(u) or np.abs(u - self.ref).max(initial=0) > 0.04:
            self.ref, self.moved_t = u.copy(), t
        if self.zones:                           # what the game makes of the stick
            z = np.array([q[1] for q in self.zones])
            a = a[[q[0] for q in self.zones]]
            a = np.sign(a) * np.clip((np.abs(a) - z) / (1 - z), 0, 1)
        else:
            a = np.where(np.abs(a) < 0.03, 0, a)
        with self.lock:
            self.log.append((t, a))

    def start(self):
        """Read the controllers 50 times per second in the background."""
        turn, have = stick.turning(), sorted(stick.read())[:3]
        if turn and all(i in have for i, *_ in turn):
            self.zones = [(6 * have.index(i) + a, z) for i, a, z in turn]
            move = stick.turning(names=stick.MOVE)
            if move and all(i in have for i, *_ in move):
                self.drives = [6 * have.index(i) + a for i, a, _ in move]
            self._reset()

        def run():
            while True:
                r = stick.read()
                if not r:
                    time.sleep(2); continue
                self.feed(time.time(), [x for i in sorted(r)[:3] for x in r[i][:6]] + [0.0] * (AXES - 6 * min(len(r), 3)))
                time.sleep(0.02)
        threading.Thread(target=run, daemon=True).start()

    def _inputs(self, t0, t1):
        """Controls between two picture times: (duration, features) pieces, or None when they were not recorded."""
        a, b = t0 - LAG, t1 - LAG
        with self.lock:
            L = [q for q in self.log if a - 0.5 < q[0] < b + 0.1]
        if len(L) < 2 or L[0][0] > a + 0.1 or L[-1][0] < b - 0.15:
            return None
        T = np.array([q[0] for q in L])
        if np.diff(T).max() > 0.6:
            return None
        s = np.arange(a, b, 0.02) + 0.01
        X = np.array([q[1] for q in L])[np.clip(np.searchsorted(T, s), 0, len(L) - 1)]
        return (b - a) / max(len(s), 1), np.c_[X, X * np.abs(X)]

    def mean(self, t0, t1):
        """Mean features of the controls that act between two times, exact for a few milliseconds too, or None when they are not known."""
        a, b, L = t0 - LAG, t1 - LAG, []
        with self.lock:
            for q in reversed(self.log):
                L.append(q)
                if q[0] <= a:
                    break
        if not L or L[-1][0] > a or b - L[0][0] > 0.15 or b <= a:
            return None
        v, end = 0.0, b
        for t, x in L:                                   # newest first; each reading holds until the next one
            if t < end:
                t = max(t, a)
                v, end = v + (end - t) * np.r_[x, x * np.abs(x)], t
        return v / (b - a)

    def quiet(self, since, now):
        """Has nobody touched throttle or thrusters since then? (The stick only turns the ship, see `turn`.)"""
        with self.lock:
            last = self.log[-1] if self.log else None
        return last is not None and abs(now - last[0]) < 1.0 and self.moved_t < since

    def steers(self, now):
        """Do the controls tell how the ship turns? Yes when its way of turning is known, or while the stick rests in its dead zones."""
        if not self.zones:
            return False
        with self.lock:
            last = self.log[-1] if self.log else None
        return last is not None and abs(now - last[0]) < 1.0 and (self.good or not last[1].any())

    def learn(self, t0, R0, t1, R1):
        """Two attitudes from the stars, a short time apart."""
        dt = t1 - t0
        if not 0.03 < dt < 0.35:
            return
        q = self._inputs(t0, t1)
        if q is None or not len(q[1]):
            return
        D = R0.T @ R1
        a = np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1))
        v = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
        w = v / max(np.linalg.norm(v), 1e-12) * a / dt
        if np.linalg.norm(w) > 2.5:
            return
        x = q[1].mean(0)
        if self.n > 100:                                 # judged on what it has not seen yet
            self.err = 0.995 * self.err + 0.005 * float(((w - x @ self.B) ** 2).sum())
            self.var = 0.995 * self.var + 0.005 * float((w ** 2).sum())
        self.A = (self.A - 2 * np.eye(len(x))) * 0.9995 + 2 * np.eye(len(x)) + np.outer(x, x)
        self.Y = self.Y * 0.9995 + np.outer(x, w)
        self.n += 1
        if self.n % 25 == 0:
            self.B = np.linalg.solve(self.A, self.Y)

    def use(self, ship, folder):
        """Every ship turns in its own way: keep what was learnt of each."""
        if ship == self.ship or not ship:
            return
        self.save(folder)
        self.ship, n = ship, len(self.A)
        self.A, self.Y, self.B, self.err, self.var, self.n = np.eye(n) * 2.0, np.zeros((n, 3)), np.zeros((n, 3)), 0.0, 0.0, 0
        try:
            with np.load(self._file(folder, ship)) as q:
                if len(q["A"]) == n and np.array_equal(q["zones"], np.array(self.zones or [])):
                    self.A, self.Y, self.B, (self.err, self.var), self.n = q["A"], q["Y"], q["B"], q["fit"].tolist(), int(q["n"])
        except (OSError, KeyError, ValueError):
            pass

    @staticmethod
    def _file(folder, ship):
        return os.path.join(folder, "turn_" + "".join(c for c in str(ship).lower() if c.isalnum()) + ".npz")

    def save(self, folder):
        if self.ship and self.good:
            np.savez(self._file(folder, self.ship), A=self.A, Y=self.Y, B=self.B, fit=np.array([self.err, self.var]), n=self.n, zones=np.array(self.zones or []))

    @property
    def good(self):
        return self.n > 300 and self.var > 1e-4 and self.err < 0.55 * self.var

    def turn(self, t0, t1):
        """Rotation of the camera between two times (to be multiplied from the right), or None if it cannot be told."""
        if not self.good or not 0 < t1 - t0 < 50:
            return None
        q = self._inputs(t0, t1)
        if q is None:
            return None
        R = np.eye(3)
        for x in q[1]:
            R = R @ rot(x @ self.B * q[0])
        return R
