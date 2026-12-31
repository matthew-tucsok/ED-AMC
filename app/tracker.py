"""Between two results of the mapping process (about 10 per second) the overlay needs the ship's attitude for every frame.
This thread grabs frames, hands one to the mapper whenever it is free, and measures the attitude of every frame from a few
stars (2-4 ms). Where the ship points when the next picture appears is worked out ahead, from the turning so far and the stick,
so markers stay glued to their rocks while turning."""
import threading
import time
import traceback
from collections import deque
import numpy as np
from edmapper.camera import F, project
from edmapper.solve import rot
from edmapper.stars import StarTracker

GLIDE = 0.6                                    # s in which a marker glides to where the mapper now says the rock is


def rows(s):
    """(places, radii) of the rocks of a result as arrays, made once for each result."""
    a = s.get("_rows")
    if a is None or a[0] is not s["rocks"]:
        R = s["rocks"]
        a = s["_rows"] = R, np.array([r[1] for r in R], float).reshape(-1, 3), np.array([r[2] for r in R], float)
    return a[1], a[2]


def relative(s, now):
    """Vectors ship -> rock in the star frame (metres) and rock radii at time `now`, by the mapper's result s alone."""
    M = rot(s["w"] * (now - s["t0"]))
    X, r = rows(s)
    return np.c_[(X - s["C"] - s["V"] * min(now - s["t"], 1.0)) @ M, r]


def shown(s, now):
    """The same as it is drawn: what is left of earlier jumps fades away."""
    q = relative(s, now)
    return q + s["off"] * np.exp(-max(now - s["off_t"], 0) / GLIDE) if s.get("off") is not None else q


def blend(old, new, now):
    """Every result of the mapper differs a little from the one before, so markers would jump some times per second. Start each one where
    it is drawn now and let the difference fade. Prediction goes on with the ship's speed, so nothing lags behind in steady flight."""
    if new.get("C") is None or not new["rocks"] or old.get("C") is None or not old.get("rocks") or old.get("att") == "lost" or not 0 <= new["t"] - old["t"] < 1.5:
        return
    a, b = shown(old, now), relative(new, now)
    at = {r[0]: i for i, r in enumerate(old["rocks"])}
    j = np.array([at.get(r[0], -1) for r in new["rocks"]])
    off = np.where(j[:, None] >= 0, a[j] - b, 0.0)
    off[np.linalg.norm(off[:, :3], axis=1) > 0.35 * np.linalg.norm(b[:, :3], axis=1) + 20] = 0      # a real correction: show it at once
    new["off"], new["off_t"] = off, now


def vector(D):
    """Rotation matrix -> axis times angle"""
    v = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
    n = np.linalg.norm(v)
    return v / n * np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1)) if n > 1e-12 else 0 * v


class Heading:
    """Attitude at any moment around now. The stick tells how the ship is about to turn (it answers 0.15 s after the hand moves, longer
    than we have to look ahead); what the stick does not explain is measured from picture to picture and assumed to last a little."""
    SMOOTH, DRIFT = 0.015, 0.06                # s: how fast attitude and unexplained turning follow the pictures

    def __init__(self, hands=None):
        self.hands, self.B = hands, None       # controls (edmapper.motion.Motion) and what they do to this ship, learnt by the mapper
        self.t, self.R, self.d, self.src = None, None, np.zeros(3), None      # time and attitude of the last picture, unexplained turning (rad/s)

    def stick(self, a, b):
        """Turning by the controls between two times (rad/s), or None if they cannot tell."""
        x = self.hands.mean(a, b) if self.hands is not None and self.B is not None else None
        return x @ self.B if x is not None and len(x) == len(self.B) else None

    def at(self, t):
        dt = t - self.t
        if dt <= 0:
            return self.R
        s = self.stick(self.t, t)
        if s is None:
            return self.R @ rot(self.d * min(dt, 0.12))              # do not extrapolate a turn for longer than this
        return self.R @ rot(s * dt + self.d * min(dt, 0.12))

    def see(self, t, R, src=""):
        """A measured attitude. Returns how far off the forecast was, in radians, or None after a break."""
        dt = 9.0 if self.t is None else t - self.t
        s = self.stick(self.t, t) if 0 < dt < 0.4 else None
        s = np.zeros(3) if s is None else s
        P = self.R @ rot((s + self.d) * dt) if 1e-4 < dt < 0.4 else None
        e = None if P is None else vector(P.T @ R)
        if e is None or np.linalg.norm(e) > 0.1:                     # nothing to build on
            self.t, self.R, self.d, self.src = t, R, np.zeros(3), src
            return None
        e_ = (1 - np.exp(-dt / self.SMOOTH)) * e
        d = self.d + (1 - np.exp(-dt / self.DRIFT)) * e_ / dt
        if self.B is None and np.linalg.norm(d) > 2.0:
            d = np.zeros(3)
        self.t, self.R, self.d, self.src = t, P @ rot(e_), d, src
        return e


class Live(threading.Thread):
    def __init__(self, source, buf, ready, conn, fps=60, hands=None):
        super().__init__(daemon=True)
        self.src, self.buf, self.ready, self.conn, self.dt = source, buf, ready, conn, 1 / fps
        self.stop = threading.Event()
        self.state = dict(status="starting", rocks=[], in_ring=False)
        self.star = StarTracker()
        self.head = Heading(hands)             # attitude R camera->star
        self.lock = threading.Lock()           # the overlay asks while a picture comes in
        self.drawn, self.off = deque(maxlen=40), deque(maxlen=4000)      # (time, attitude) as drawn; (turning deg/s, px off) once the picture of that moment was seen
        self.frames = self.quicks = 0
        self.last_grab = 0.0
        self.error = None

    def run(self):
        while not self.stop.is_set():
            a = time.perf_counter()
            try:
                self.once()
            except (EOFError, BrokenPipeError):
                return
            except Exception:
                self.error = traceback.format_exc()
                time.sleep(0.2)
            dt = self.dt if self.state.get("in_ring") or self.frames < 3 else 0.25      # nothing to follow outside rings
            time.sleep(max(0.001, dt - (time.perf_counter() - a)))

    def once(self):
        while self.conn.poll():
            s = self.conn.recv()
            blend(self.state, s, time.time())
            self.state = s
            self.head.B = s.get("turn")
            if s.get("R") is not None:
                self.star.cat = s["cat"]
                n = len(s["cat"])
                self.star.hits, self.star.seen = np.full(n, 10.0), np.full(n, 10.0)
                if self.head.t is None or s["t"] > self.head.t:
                    self._see(s["t"], s["R"], "map")
        g = self.src.grab()
        if g is None:
            return
        t, img = g
        self.last_grab = time.time()
        self.frames += 1
        if self.ready.value == 0 and (self.state.get("in_ring") or self.frames < 3):
            np.copyto(self.buf, img[:self.buf.shape[0]])
            self.ready.value = t
        if self.head.t is not None and len(self.star.cat) >= 6 and 0 < t - self.head.t < 1.0:
            self.star.R = self.head.R
            Q = self.star.quick(img, self.head.at(t))
            if Q is not None:
                self.quicks += 1
                self._judge(t, Q)
                self._see(t, Q, "quick")

    def _see(self, t, R, src):
        with self.lock:
            self.head.see(t, R, src)

    def _judge(self, t, Q):
        """How far off was what had been drawn for the moment of this picture? (the shift in the middle of the picture, in pixels at 2048 wide)"""
        L = [q for q in list(self.drawn) if abs(q[0] - t) < 0.04]
        a, b = max((q for q in L if q[0] <= t), key=lambda q: q[0], default=None), min((q for q in L if q[0] > t), key=lambda q: q[0], default=None)
        if a and b:
            w = vector(a[1].T @ b[1])
            e = vector((a[1] @ rot(w * (t - a[0]) / (b[0] - a[0]))).T @ Q)
            self.off.append((float(np.degrees(np.linalg.norm(w))) / (b[0] - a[0]), float(np.hypot(e[0], e[1]) * F)))

    def where(self, now):
        """(place, position, direction of the nose) of the ship in the frame of the site on the server's map, or None while any of it is unknown."""
        s = self.state
        with self.lock:
            t, R = self.head.t, None if self.head.t is None else self.head.at(now)
        if s.get("C") is None or R is None or not s.get("in_ring") or now - t > 1.5 or s.get("att") == "lost" or not s.get("place") or s.get("Q") is None or s.get("sd", 1e4) > 500:
            return None
        return s["place"], s["Q"] @ (s["C"] + s["V"] * min(now - s["t"], 1.0)), s["Q"] @ rot(s["w"] * (now - s["t0"])) @ R[:, 2]

    def view(self, now):
        """Where the mapped rocks are on screen at time `now`: dict with camera-frame vectors, or None if attitude is unknown.
        `state` is what it was worked out from: self.state may be a newer one by the time the caller looks."""
        s = self.state
        with self.lock:
            t, R = self.head.t, None if self.head.t is None else self.head.at(now)
        if s.get("C") is None or R is None or not s.get("in_ring") or now - t > 1.5 or s.get("att") == "lost":
            return None
        if not self.drawn or self.drawn[-1][0] != now:
            self.drawn.append((now, R))
        T = rot(s["w"] * (now - s["t0"])) @ R                    # camera -> ring frame
        C = s["C"] + s["V"] * min(now - s["t"], 1.0)
        if not s["rocks"]:
            return dict(state=s, T=T, C=C, r=np.zeros(0), v=np.zeros((0, 3)), uv=np.zeros((0, 2)), front=np.zeros(0, bool), dist=np.zeros(0))
        q = shown(s, now)
        v = q[:, :3] @ rot(s["w"] * (now - s["t0"])).T @ T
        with np.errstate(invalid="ignore"):
            uv, front = project(v)
        return dict(state=s, T=T, C=C, r=q[:, 3], v=v, uv=uv, front=front, dist=np.linalg.norm(v, axis=1))
