"""The mapper: turns frames into ship pose, tracked rocks and a map of the flight. No UI, no capture, no threads.

Frames of reference
  star frame  fixed stars, as this flight happened to see them first.
  ring frame  star frame rotated by the ring's orbit since `t0` (start of the flight); rocks and beacon are at rest here. Beacon = origin.
  site frame  the frame of the server's map of this place. `Q` maps ring -> site, once the server has recognised it.
"""
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from dataclasses import dataclass, field, replace
import numpy as np
from . import chart, hud, rocks, stars
from .camera import F, H, W, project, rays
from .compass import Compass
from .mining import Ledger
from .points import Points
from .reloc import relocate
from .sfm import Sfm
from .solve import rot, seen_from
from .tracks import Tracker
from .turning import Turning

KEY_DT = 0.3                  # s between looks at what the ship is working on
REFILL = dict(laser=3 * 3600.0, core=6 * 86400.0)      # s after which a mined rock is full again, by a player's experience: laser-mined, core cracked
HOLD = np.radians(9.0)         # attitude held without stars counts as lost when it may be off by more than this
PATIENCE = 40.0               # s without known stars before the map is closed: a look at a side panel shows strange sky for 5 to 20 s
_POOL, _SKY, _PTS = ThreadPoolExecutor(3), ThreadPoolExecutor(1), ThreadPoolExecutor(1)
FAR = 1e5                     # m: no beacon in a ring is further; right after the drop the marker still shows the distance from supercruise
DEBRIS = 45.0                 # m: smaller ones are mostly fragments and pieces of others; on real return visits they were not there again
BIGGEST = 600.0               # m, radius: no rock that two flights had measured was bigger than 547. What comes out bigger is taken for much farther than it is
ACC = 25.0                    # m/s of velocity change per second to allow for


@dataclass
class Rock:
    X: np.ndarray                     # ring frame, metres
    radius: float
    n_obs: int = 0
    seen: float = 0.0
    db: str | None = None             # its id on the server's map
    prospects: list = field(default_factory=list)
    stored: bool = False              # on the server's map: known from earlier visits or other players
    sure: bool = True                 # several players, or a trusted one, vouch for it
    sd: float = 1e3                   # error of X in its worst direction
    cov: np.ndarray | None = None     # error of X, 3x3; None: the same in all directions (sd)
    solves: int = 0                   # how often its surface was measured
    X0: np.ndarray | None = None      # stored position, site frame
    home: tuple | None = None         # stored rocks: (stored place in the ring frame, its error then)
    trust: float = 0.0                # goes up when it is seen where it should be, down when it is missing there
    hit: int = 0                      # times it was there when it should be visible
    miss: int = 0                     # times nothing was there instead
    gone: bool = False
    mined: list = field(default_factory=list)      # newest first: dict(t0, t1, kind, tons)
    born: float = -1e9                # when it was first mapped
    when: float | None = None         # mean time of the looks that fixed its place
    stand_in: bool = False            # prospected but never mapped: position is a rough guess
    shot: np.ndarray | None = None    # where the ship was when it was prospected
    spot: np.ndarray | None = None    # where a prospector limpet landed on it
    look: tuple | None = None         # last line of sight that counted: (time, direction)
    mem: tuple | None = None          # lines of sight so far (information matrix, vector) and the best distances: see chart.fuse

    @property
    def visible(self):
        """Good enough to draw: its direction is right, however vague its distance still is."""
        return self.trust > 0 and not self.stand_in

    @property
    def solid(self):
        """Good enough to store and to find the ship by: error small in metres, or small next to the rock itself."""
        return self.visible and self.solves >= 2 and self.sd < 150 + 0.35 * self.radius

    def spread(self):
        return np.eye(3) * self.sd ** 2 if self.cov is None else self.cov

    def place(self, X, cov, mem=None):
        """mem: what the place rests on (chart.fuse); without it the place is taken as given and later looks add to it."""
        self.X, self.cov, self.sd, self.mem = X, cov, float(np.sqrt(np.linalg.eigvalsh(cov)[-1])), mem

    def fits(self, spot):
        """Can a limpet have landed there on this rock?"""
        return spot is None or abs(np.linalg.norm(self.X - spot) - .8 * self.radius) < .6 * self.radius + 40 + 1.5 * min(self.sd, 100)

    def strays(self, X):
        """Would X be too far from where an earlier visit left it? Then it is a neighbour that is being looked at."""
        return self.home is not None and np.linalg.norm(X - self.home[0]) > 100 + 3 * min(self.home[1], 100) + .5 * self.radius

    def shift(self, D):
        self.X, self.spot = self.X + D, None if self.spot is None else self.spot + D
        if self.mem is not None:
            A, b, T = self.mem
            self.mem = A, b + A @ D, [(x + D, d, s) for x, d, s in T]

    def turn(self, S):
        self.spot = None if self.spot is None else S @ self.spot
        self.X, self.cov, self.look = S @ self.X, None if self.cov is None else S @ self.cov @ S.T, self.look and (self.look[0], S @ self.look[1])
        if self.mem is not None:
            A, b, T = self.mem
            self.mem = S @ A @ S.T, S @ b, [(S @ x, S @ d, s) for x, d, s in T]

    def state(self, now):
        """('mined' | 'fresh' | 'unknown', seconds since mined or None). Fresh = prospected and nothing taken since, or full again by now."""
        p = self.prospects[0] if self.prospects else None
        core = any(q["core"] for q in self.prospects)
        took = []                                        # (when, kind) of everything taken out that nothing has cancelled since
        for m in self.mined:                             # newest first
            if m["kind"] == "clear":                     # switched off by hand
                break
            if not (p is not None and p["t"] > m["t1"] + 60 and p["remaining"] >= 99.5):      # a later prospector found it full
                took.append((m["t1"], "core" if m["kind"] == "core" or m["kind"] == "manual" and core else "laser"))
        if p is not None and p["remaining"] <= 0 and not (self.mined and self.mined[0]["kind"] == "clear" and self.mined[0]["t1"] >= p["t"]):
            took.append((p["t"], "laser"))
        took = [t for t, kind in took if now - t < REFILL[kind]]
        if took:
            return "mined", now - max(took)
        return ("fresh" if p is not None else "unknown"), None


def telling(looks, w, t0, n):
    """The n of the looks that show the most between them, in order of time, the newest always among them. A pilot who mines one rock for half an
    hour takes hundreds of pictures of the same view; what shows which place this is are the few from the way there."""
    if len(looks) <= n:
        return list(looks)
    P = np.array([np.r_[M @ C / 400, (M @ R)[:, 2] / np.radians(25)] for t, C, R, _ in looks for M in (rot(w * (t - t0)),)])      # as the ring stands: ship, line of sight
    i, take = len(P) - 1, []
    d = np.full(len(P), np.inf)
    for _ in range(n):
        take.append(i)
        d = np.minimum(d, np.linalg.norm(P - P[i], axis=1)); d[i] = -1
        i = int(d.argmax())
    return [looks[i] for i in sorted(take)]


def fingerprints(prospects):
    """Exact contents of a rock. They stay the same from visit to visit and no two rocks shared them in 947 real results,
    except single minerals at the game's upper limit (66.67 %)."""
    return {tuple(sorted((m.lower(), round(v, 3)) for m, v in p["materials"].items())) for p in prospects
            if p["materials"] and (len(p["materials"]) > 1 or max(p["materials"].values()) < 66.6) and any(round(v, 1) != v for v in p["materials"].values())}


class Engine:
    def __init__(self, link=None, system="?", body="?", site_name="?", spin_rate=None, about=None):
        """link: the line to the map server (link.Link), None: this flight only. about: what the journal says of the place."""
        self.link, self.system, self.body, self.site_name, self.rate, self.about = link, system, body, site_name, spin_rate, about or {}
        self.visit = uuid.uuid4().hex
        self.star, self.reader, self.tr, self.pts = stars.StarTracker(), hud.RangeReader(), Tracker(), Points()
        self.panel, self.gauge, self.limpet_eye = hud.PanelReader(), hud.SpeedReader(), hud.LimpetReader()
        self.speeds, self.limpets, self.anchor = [], [], None      # recent speed readings; limpet sightings; point of a landed limpet
        self.compass = Compass()
        self.cdir = self.cinfo = self.ccam = None      # beacon direction from the compass: ring frame, its information, camera frame
        self.compass_t, self.compass_n, self.ctrail = -1e9, 0, []
        self.beacon_name, self.limpet_name = hud.Name(hud.BEACON_NAME), hud.Name()
        self.proven = False           # the run of readings agreed with the position for a while
        self.chain, self.other_run = [], []        # distances to the beacon that go on from one another [(t, r, step, from the marker)]; those that contradict them
        self.sure_r, self.reach = None, 0.0      # distance to the beacon when the marker last confirmed it, and how far the ship can have gone since
        self.last_rng, self.fresh_rng = -1e9, False
        self.gauged = -1e9, 0.0       # last believed speed reading (time, m/s)
        self.lim = []                 # recent distances to the targeted limpet
        self.gap, self.slow = None, False        # (time, position, uncertainty) before the attitude was lost while standing still
        self.posed = None             # when the position was last worked out
        self.to_limpet = None         # distance to the targeted limpet, when the panel shows that one
        self.far = None               # (place of the landed limpet, distance, error), while the panel shows it
        self.other_target = 0
        self.rocks, self.next = {}, 1
        self.t0 = self.t = None
        self.n_links, self.rng = 0, (None, None)
        self.R = None                 # camera -> star
        self.C = None                 # ship position, ring frame
        self.V = np.zeros(3)
        self.P = np.eye(3) * 1e8
        self.S = np.eye(6) * 1e8      # joint uncertainty of position and velocity
        self.vague = 1e4              # the same as one number, m
        self.last_reloc, self.recog = -1e9, None      # last try; (time, position) of a recognition waiting to be confirmed
        self.lost_since = None
        self.ranges = []
        self.sfm, self.lock = Sfm(), RLock()             # the lock is held while the photogrammetry runs beside the video
        self.job = self.key = None                       # points of the last frame being followed; newest frame ready for the photogrammetry
        self.recent, self.flow = [], []                  # (t, way, V) of the last frames; (t, speed as printed)
        self.way = np.zeros(3)                           # how far the ship went by its speed alone, without corrections of the position
        self.moved = False                               # the position was set anew by other means
        self.solved = -1e9                               # when the photogrammetry last gave the position
        self.after = None             # the piece of this flight before this one, when the map had to be begun anew
        self.fresh, self.skies, self.ahead = None, 0, 0  # tracker for unknown sky, how often it was joined, frames lost while looking ahead
        self.turning, self.told_w = Turning(spin_rate), False      # how the ring turns: our own measurement; the server has told a better one
        self.w, self.w_info = np.zeros(3), np.eye(3) / (0.7 * spin_rate if spin_rate else 2.5e-4) ** 2
        self.site = self.Q = None
        self.lone = None              # a place nobody has mapped before: dict(site, Q, names {our rock: its id on the server's map}), for the route from the website only
        self.got_sky = False          # the server's stars of this system have been added to ours
        self.have = None              # [site, revision] of the server's map we hold
        self.label = None             # what the server calls this place
        self.match = None             # (rocks matched, chance level) once a stored site was recognised
        self.last_align = self.last_key = -1e9
        self.merged = -1e9
        self.align_wait = 5.0         # seconds until the server wants to hear from us again
        self.frames = 0               # how often the star frame was changed: results worked out before that no longer fit
        self.fitted = False           # the server has laid its map over our pictures: better than what _refine_alignment does
        self.star_turn = 0            # which of the many stars go to the server next
        self.looks = []               # pictures kept to recognise the place by: (t, ship, camera -> stars, outlined rocks), star frame
        self.pose_log = []            # (t, R camera->star, C) for matching journal events to where the ship pointed
        self.ledger = Ledger(self)
        self.target_ok = None         # True: the game says the site's beacon is targeted; False: something else is; None: unknown
        self.night = True             # night vision is on; without it rocks cannot be told from the background
        self.trail = []               # recent marker readings: (t, range, direction in the ring frame)
        self.sure_t = None            # last time the ship's position rested on the beacon or on several mapped rocks
        self.over, self.over_t, self.overs = None, -1e9, 0      # search for the second tracker's stars among the known ones
        self.fresh_R = None           # last attitude in the frame of the second star tracker
        self.still = None             # while the ship stands still by its gauge: [place, metres it may have moved, last time]
        self.parked = False           # the pilot looks away while the ship stands still
        self.kept = False             # the pilot looks away and the controls tell where the ship points meanwhile
        self.odd = []                 # times at which the beacon contradicted the held attitude
        self.against = 0              # results in a row that the beacon contradicted
        self.good_t = -1e9            # last time the marker confirmed our position
        self.epoch = 0                # counts fresh starts of the position, so that late results of older solves are dropped
        self.seen_t = -1e9
        self.steady, self.vague = None, 1e4
        self.lost_t, self.seen_lost, self.find_job, self.finds = None, [], None, 0      # since when; stars of the pictures since; search in the background; how many
        self.motion = None            # motion.Motion: what the controls do to the ship, if they can be read
        self.fix = None               # (t, attitude) when the stars were last recognised
        self.held = None              # the same, or later from rocks, controls and compass: what the controls are reckoned from
        self.front_t = -1e9           # when the pilot last looked ahead
        self.held_P = np.eye(3) * 1e-6            # its uncertainty, radians^2 about the camera's axes
        self.blind = None             # since when stars are in view but none of them is known
        self.give_up = False          # attitude is gone for good: the owner should save and start a new engine
        self.status = "waiting for stars"
        self.att_source = "none"

    # ------------------------------------------------------------------ per frame
    def ringR(self, t, R=None):
        """camera -> ring frame rotation at time t."""
        return rot(self.w * (t - self.t0)) @ (self.R if R is None else R)

    def step(self, t, img, features=None):
        """Process one frame at UTC time t. `features` = (rocks, stars, beacon, gray, labels[, panel, speed, limpet, compass, points]) lets tests skip the vision part."""
        pts = None
        if features is None:
            bc, pr = _POOL.submit(hud.read_beacon, img, self.reader), _POOL.submit(self.panel.read, img)      # while the GPU looks for rocks
            sp, cp = _POOL.submit(self.gauge.read, img), _POOL.submit(self.compass.read, img)
            li = _POOL.submit(self.limpet_eye.read, img) if self.ledger.limpet_out(t) else None
            det, raw, gray, lab = rocks.detect(img)
            st, bc, pr, sp, li = stars.detect_stars(img, raw), bc.result(), pr.result(), sp.result(), li and li.result()
            cp = cp.result()
        else:
            det, st, bc, gray, lab, *more = features
            pr, sp, li, cp, pts = (*more, None, None, None, None, None)[:5]
        if not self.night:                               # what is found now is fog and shadow, and known rocks would look like empty sky
            det, lab = det[:0], np.zeros_like(lab)
        if self.t0 is None:
            self.t0 = t
        dt = 0.0 if self.t is None else t - self.t
        had = self.R is not None
        guess = None
        if self.motion is not None and self.held is not None and t - self.held[0] > 0.2:
            guess = self.motion.turn(self.held[0], t)
            if guess is not None:
                self.star.R, self.star.dR = self.held[1] @ guess, np.eye(3)
        self.star.prior = None
        if self.held is not None and t - self.held[0] < 3:
            q = self.held[1] if guess is None else self.held[1] @ guess
            self.star.prior = q, np.radians(2) + 3 * np.sqrt(np.linalg.eigvalsh(self.held_P)[-1])
        self.star.witness = self._witness(t, bc, cp)
        R = self.star.update(st)
        self.att_source = "stars"
        if R is not None and self.star.inliers:
            if self.motion is not None and self.fix is not None:
                self.motion.learn(*self.fix, t, R)
            if guess is not None:
                self.star.dR = np.eye(3)
            self.fix = (t, R)
        if R is None and had:
            R = self._find_attitude(t, st)
            if R is not None:
                self.fix = (t, R)
        if R is None and had:
            R = self._attitude_from_rocks(t, det)
            self.att_source = "rocks" if R is not None else "lost"
            if R is not None:
                self.star.dR, self.star.R = self.star.R.T @ R, R
        if had:
            R = self._new_sky(t, st, R)
        # a look at a side panel turns the camera and not the ship: the compass is then somewhere else in the picture or out of it
        # While a limpet, a fragment or a ship is targeted there is no compass, but the speed stands beside the scanner whenever one looks ahead.
        front = np.arccos(np.clip(rays([cp[:2]])[0] @ Compass.REST, -1, 1)) < 0.13 if cp is not None else sp is not None or t - self.front_t < 0.4
        if front and (cp is not None or sp is not None):
            self.front_t = t
        self.kept = False
        self.parked = self._parked(t, front)
        if R is not None and front:
            self.held, self.held_P = (t, R), np.eye(3) * np.radians(.1 if self.att_source == "stars" else 1.0) ** 2
        elif had:
            Q = self._hold(t, bc if front else None, cp if front else None, front)
            self.parked = self.parked and Q is not None and not front
            self.kept = Q is not None and not front and self.motion is not None and self.motion.steers(t)
            if R is None and front and Q is not None:
                R = Q
                self.att_source, self.star.R, self.star.dR = "held", R, np.eye(3)
        self.t, self._none = t, det[:0]
        if R is not None or self.kept or len(self.star._usable(st)) < 12:
            self.blind = None
        elif self.blind is None:
            self.blind = t
        self.ahead = 0 if R is not None else self.ahead + (cp is not None)       # the compass is in view only when the pilot looks ahead
        self.give_up = self.blind is not None and (t - self.blind > PATIENCE or t - self.blind > 8 and self.ahead > 30)
        if R is None:
            self.status = "parked - position kept while you look away" if self.parked else "looking away - heading kept" if self.kept else "attitude lost" if had else "waiting for stars"
            return None
        self.R = R
        if self.att_source == "held":                    # good enough to go on showing the map, not to add to it
            return self._coast(t, pr, sp)
        matched = self.tr.update(t, self.R, det)
        self.li, self.cp = li, cp
        self._gauge(t, sp)
        if self.att_source == "stars" and not self.told_w:
            self.turning.see(t, R, det, None if self.hud_speed is None else self.hud_speed < 1)
            z = self.turning.result(t)
            if z is not None and np.linalg.norm(z[0] - self.w) * max(t - self.t0, 120.0) > np.radians(.3):
                if self.lock.acquire(blocking=False):    # not while the path is being worked out: the picture would wait for it
                    try:
                        self._set_spin(*z)
                    finally:
                        self.lock.release()
                else:
                    self.turning.asked = 0.0
        if self.posed is not None:
            dt = t - self.posed                          # includes any time the attitude was unknown
        self.posed = t
        bc = self._pose(t, dt, matched, det, bc, pr)
        self._sight(t, li, det)
        self.pose_log.append((t, self.R, None if self.C is None else self.C.copy()))
        self.pose_log = self.pose_log[-900:]
        if self.C is not None:
            self.way = self.way + self.V * dt
            self.recent = self.recent[-60:] + [(t, self.way, self.V.copy())]
        self._follow_points(t, gray, lab, det, bc, pts)
        if t - self.last_key >= KEY_DT:
            self.last_key = t
            self.ledger.watch(t)
        return self.C

    def _follow_points(self, t, gray, lab, det, bc, pts):
        """Surface points of this frame, worked out while the next picture is being read."""
        if self.job is not None:
            f, k = self.job
            self.job, k["points"], self.key = None, f.result(), k
        if self.att_source != "stars" or self.C is None:
            return
        R, z = self.ringR(t), self.rng if self.rng[0] is not None else None
        if self.raw is not None:
            bc, z = self.raw[0] or bc, self.raw[1] or z
        sure = False
        if self.steady is not None:
            z, sure = (self.steady[0], 3 * self.steady[1]), bool(self.steady[2])
        if z is not None and not sure and abs(z[0] - np.linalg.norm(self.C)) > 400:
            z = None                                     # wait until it has said so for a while
        b = []
        if bc is not None:
            b.append((R @ rays([[bc.u, bc.v]])[0], np.eye(3) * (F / 2.5) ** 2))
        elif self.cdir is not None:
            b.append((self.cdir, self.cinfo * 0.4))
        k = dict(t=t, R=R, det=det, bearing=b, distance=None if z is None else (z[0], z[1] / 3 + 1 + 0.002 * z[0], sure), C=self.C, sd=self.vague, night=self.night, limpet=self.far)
        if pts is not None:
            k["points"], self.key = pts, k
        else:
            self.job = _PTS.submit(self.pts.update, t, gray, lab, det, self.R), k

    def _parked(self, t, front=False):
        """The ship stands still by its gauge and the controls are at hand. It then turns only by what the stick does, however long the stars are out of
        sight: behind a rock being mined, or because the pilot looks at a side panel. That look turns the camera, not the ship; no gauge is
        in view meanwhile, so throttle and thrusters must not have been touched since."""
        if self.gauged[1] > 1 or self.motion is None or not self.motion.steers(t):
            return False
        if front:
            return t - self.gauged[0] < 1.5 or self.motion.quiet(self.gauged[0] - 0.3, t)      # or no pictures came for a while
        if self.front_t - self.gauged[0] > 3 or not self.motion.quiet(self.front_t - 0.3, t):
            return False
        if self.still is not None:
            self.still[2] = self.posed = t
        return True

    def _witness(self, t, bc, cp):
        """Marker or compass against a proposed attitude: a check that owes nothing to the stars."""
        n = 0 if self.C is None else np.linalg.norm(self.C)
        if n < 300 or self.vague > 0.15 * n or self.target_ok is False:
            return None
        d, lim = None, 0.0
        if cp is not None and cp[5] and np.hypot(cp[3], cp[4]) < 0.85:
            d, lim = self.compass.direction(cp)[0], 0.21
        if bc is not None and bc.range_m is not None and abs(bc.range_m - n) < 100 + 0.05 * n:
            m = rays([[bc.u, bc.v]])[0]
            if d is None or m @ d > np.cos(0.25):
                d, lim = m, 0.05
        if d is None:
            return None
        lim, to = lim + 3 * self.vague / n, -self.C / n

        def fits(R):
            a = np.arccos(np.clip((self.ringR(t, R) @ d) @ to, -1, 1))
            return True if a < lim else False if a > 2 * lim else None
        return fits

    def _hold(self, t, bc, cp, front=True):
        """No stars and too few rocks, as when a rock fills the view while mining: go on from the last attitude by what the controls do,
        and let the direction to the beacon (marker, else compass) keep it from drifting. Only the roll about that direction is left to
        the controls alone. None when it has become too vague."""
        if self.held is None or t <= self.held[0]:
            return None
        t0, R = self.held
        dt = t - t0
        D = self.motion.turn(t0, t) if self.motion is not None else None
        a = 0.0 if D is None else np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1))
        D = np.eye(3) if D is None else D
        s2 = np.radians(1.2 if self.motion is not None and self.motion.good and (front or self.motion.steers(t)) else 3.0 if self.motion is not None and self.motion.good else 6.0) ** 2 * dt * max(dt, 1.0) + (0.2 * a) ** 2 * (dt if dt < 1 else 1)
        if self.fresh is not None and self.fresh[0].inliers >= 7:      # stars nobody can place yet still show how the ship turns
            Q, was, self.fresh_R = self.fresh[0].R, self.fresh_R, (t, self.fresh[0].R)
            if was is not None and abs(was[0] - t0) < 1e-6:
                E = was[1].T @ Q
                if np.arccos(np.clip((np.trace(E.T @ D) - 1) / 2, -1, 1)) < 0.03 + 0.5 * a + 0.1 * dt:      # specks on the canopy would say: it does not turn
                    D, s2 = E, np.radians(0.15) ** 2 * dt
        else:
            self.fresh_R = None
        if self.fresh_R is None and self.parked:         # in flight this much trust keeps wrong headings alive (tried: twice as many)
            s2 = np.radians(0.2) ** 2 * dt + (0.25 * a) ** 2
        R, P = R @ D, D.T @ self.held_P @ D + np.eye(3) * s2
        n = 0 if self.C is None else np.linalg.norm(self.C)
        d = None
        if n > 200 and self.vague < 0.3 * n and self.target_ok is not False:
            if cp is not None and cp[5]:
                d, I = self.compass.direction(cp)
                I = I * 0.3                              # its error stays much the same from picture to picture
            if bc is not None and bc.range_m is not None and abs(bc.range_m - n) < 100 + 0.05 * n:
                m = rays([[bc.u, bc.v]])[0]
                if d is None or m @ d > np.cos(0.25):
                    d, I = m, np.eye(3) * 1e5
        if d is not None:
            b = self.ringR(t, R).T @ (-self.C / n)       # where the beacon should be in the picture
            H = np.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
            N = np.linalg.inv(I + np.eye(3)) + np.eye(3) * (self.vague / n) ** 2
            Z = H @ P @ H.T + N
            e = d - b
            far = e @ np.linalg.solve(Z, e) >= 16
            self.odd = self.odd + [t] if far else []
            if len(self.odd) >= 6 and t - self.odd[0] > 0.7:      # not one misread picture: it is the held attitude that is wrong
                self.odd, far = [], False
                P = P + np.eye(3) * (e @ e)
                K = P @ H.T @ np.linalg.inv(H @ P @ H.T + N)
                R, P = R @ rot(K @ e), (np.eye(3) - K @ H) @ P
            elif not far:
                K = P @ H.T @ np.linalg.inv(Z)
                R, P = R @ rot(K @ e), (np.eye(3) - K @ H) @ P
        self.held, self.held_P = (t, R), (P + P.T) / 2
        return R if np.sqrt(np.linalg.eigvalsh(P)[-1]) < HOLD else None

    def _coast(self, t, pr, sp):
        """One picture with a held attitude: the ship goes on as the gauge and the distance to the beacon say; nothing is mapped."""
        self.li = self.cp = None
        self._gauge(t, sp)
        dt = 0.0 if self.posed is None else t - self.posed
        self.posed = t
        self._pose(t, dt, [], self._none, None, pr)
        if self.C is not None:
            self.way = self.way + self.V * dt
            self.recent = self.recent[-60:] + [(t, self.way, self.V.copy())]
        self.pose_log = self.pose_log[-900:] + [(t, self.R, None if self.C is None else self.C.copy())]
        self.status = "holding attitude"
        if t - self.last_key >= KEY_DT:
            self.last_key = t
            self.ledger.watch(t)
        return self.C

    def _find_attitude(self, t, st):
        """Lost for a while (a look at a side panel, a map screen): compare with all known stars instead of only the expected ones.
        The search takes up to half a second (whole sky, see stars.overlap), so it runs beside the video; the pictures that came meanwhile are then gone through in order."""
        if self.lost_t is None or self.star.inliers or t - self.seen_t > 1.5:
            self.lost_t, self.seen_lost, self.find_job = t, [], None
        self.seen_t = t
        self.seen_lost = self.seen_lost[-30:] + [(t, st)]
        if self.find_job is not None:
            f, t1, frames = self.find_job
            if not f.done():
                return None
            self.find_job, self.finds = None, self.finds + 1
            if f.result() is not None and frames == self.frames:
                R, n, _ = f.result()
                keep, now = (self.star.R, self.star.dR), None
                self.star.R, self.star.dR, self.star.inliers = R, np.eye(3), 0
                for at, s in self.seen_lost:
                    if at >= t1:
                        now = self.star.update(s)
                if now is not None:
                    return now
                self.star.R, self.star.dR = keep
        if t - self.lost_t < 0.4:
            return None
        a = self.star._usable(st)[:40]
        good = np.flatnonzero((self.star.hits >= 5) & (self.star.hits / self.star.seen > 0.3))
        if len(a) < 10 or len(good) < 12 or self.over is not None:
            return None
        self.find_job = _SKY.submit(stars.overlap, rays(a[:, :2]), -np.arange(len(a)), self.star.cat[good], self.star.hits[good], self.finds), t, self.frames
        return None

    def _new_sky(self, t, st, R):
        """The ship turned to a part of the sky without known stars. A second star tracker starts there in a frame of its own. While
        the rocks still tell the attitude, both together give the turn between the two frames; then the new stars join the catalogue."""
        if self.star.inliers:
            if self.fresh is not None and self.star.inliers >= 10 and R is not None and len(self.fresh[0].known()) >= 8:      # both see the same stars: an exact join
                Q = self.fresh[0].update(st)
                if Q is not None and self.fresh[0].inliers >= 8:
                    self.star.adopt(self.fresh[0], R @ Q.T)
                    self.skies += 1
            self.fresh = self.over = None
            return R
        if self.fresh is None:
            self.fresh = [stars.StarTracker(), []]
            self.fresh[0].speck = self.star.speck.copy()
        s, L = self.fresh
        Q = s.update(st)
        if Q is None or not s.inliers:
            if s.R is not None:
                self.fresh = None
            return R
        if self.over is not None and self.over[0] is not s:
            self.over = None                         # that search was about an earlier piece of sky
        if self.over is not None and self.over[1].done():
            M, self.over = self.over[1].result(), None
            if M is not None:
                self.star.adopt(s, M[0])
                self.fresh, self.att_source, self.skies, self.fix = None, "stars", self.skies + 1, None
                return self.star.R
        k = s.known()
        if self.over is None and len(k) >= 12 and t - self.over_t > 1.0 and (self.find_job is None or self.find_job[0].done()):
            g = self.star.known()
            self.over_t, self.overs = t, self.overs + 1
            if len(g) < 15 and self.Q is None:       # hardly anything was learnt before: nothing to join, the second piece is the better start
                R0 = R if R is not None else self.held[1] if self.held is not None else self.star.R
                self.star.cat, self.star.hits, self.star.seen = self.star.cat[:0], self.star.hits[:0], self.star.seen[:0]
                self.star.adopt(s, R0 @ Q.T)
                self.fresh, self.att_source, self.skies, self.fix = None, "stars", self.skies + 1, None
                return self.star.R
            if len(g) >= 15:
                self.over = s, _SKY.submit(stars.overlap, s.cat[k].copy(), s.hits[k].copy(), self.star.cat[g], self.star.hits[g], self.overs)
        if R is not None and self.att_source == "rocks" and self.fix is not None and t - self.fix[0] < 2.5:      # later the rocks' own attitude has slipped, and with it the new sky would be twisted
            L.append(R @ Q.T)
        if len(L) < 6:
            return R
        m = L[len(L) // 2]                               # the early ones drifted least, the late ones are most numerous: take the middle
        near = [a for a in L if np.trace(a.T @ m) > 1 + 2 * np.cos(np.radians(1.5))]
        if len(near) < 0.7 * len(L):
            return R
        u, _, v = np.linalg.svd(sum(near))
        self.star.adopt(s, u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v)
        self.fresh, self.att_source, self.skies = None, "stars", self.skies + 1
        return self.star.R

    def _attitude_from_rocks(self, t, det):
        """Too few stars (planet or thick fog in view): hold attitude with the tracked rocks."""
        T = sorted((k for k in self.tr.tracks if k.n >= 3 and k.missed < 3), key=lambda k: -k.r)[:30]      # big ones are the steadiest
        if len(T) < 5 or not len(det):
            return None
        p = np.array([k.d + k.w * (t - k.t) for k in T])
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        r = np.array([k.r for k in T])
        a = rays(np.c_[det["u"], det["v"]])
        ok = np.abs(np.log(det["r"][None] / r[:, None])) < 0.25
        R = self._fit_rocks(p, r, a, ok, self.star.R @ self.star.dR)
        if R is None:                                    # the ship turned otherwise than expected
            R = self._pair_up(p, r, a, ok, self.star.R @ self.star.dR)
            R = None if R is None else self._fit_rocks(p, r, a, ok, R)
        return R

    @staticmethod
    def _pair_up(p, r, a, ok, R0, reach=0.6):
        """Attitude within `reach` radians of R0 that puts most of the tracked rocks on rocks of this frame, tried out with pairs of rocks."""
        i, j = np.nonzero(ok & (p @ (a @ R0.T).T > np.cos(reach)))
        if len(i) < 5:
            return None
        x, y = np.triu_indices(len(i), 1)
        k = (i[x] != i[y]) & (j[x] != j[y])
        x, y = x[k], y[k]
        ap, aa = (p[i[x]] * p[i[y]]).sum(1), (a[j[x]] * a[j[y]]).sum(1)
        k = (ap < np.cos(0.12)) & (np.abs(np.arccos(np.clip(ap, -1, 1)) - np.arccos(np.clip(aa, -1, 1))) * F < 4 + 0.04 * (r[i[x]] + r[i[y]]))
        x, y = x[k][:20000], y[k][:20000]
        if not len(x):
            return None
        if len(x) > 1500:
            q = np.random.default_rng(0).choice(len(x), 1500, replace=False)
            x, y = x[q], y[q]
        def frame(u, v):
            m, n = u + v, np.cross(u, v)
            m, n = m / np.linalg.norm(m, axis=1, keepdims=True), n / np.linalg.norm(n, axis=1, keepdims=True)
            return np.stack([m, n, np.cross(m, n)], 1)
        A = np.einsum("nki,nkj->nij", frame(p[i[x]], p[i[y]]), frame(a[j[x]], a[j[y]]))
        A = A[np.einsum("nij,ij->n", A, R0) > 1 + 2 * np.cos(reach)]
        if not len(A):
            return None
        c = np.einsum("ti,nij,dj->ntd", p, A, a)
        n = ((c > np.cos((6 + 0.06 * r) / F)[None, :, None]) & ok[None]).any(2).sum(1)
        return A[n.argmax()] if n.max() >= max(5, 0.3 * len(p)) else None

    @staticmethod
    def _fit_rocks(p, r, a, ok, R):
        """Refine attitude R with the rocks that lie near their expected places."""
        for gate in (45, 20, 8, 5):
            px = np.arccos(np.clip(p @ (a @ R.T).T, -1, 1)) * F
            j = np.where(ok, px, 1e9).argmin(1)
            m = np.where(ok, px, 1e9).min(1) < gate + 0.05 * r
            if m.sum() < 5:
                return None
            wt = 1 / (1 + 0.08 * r[m]) ** 2
            for _ in range(3):
                Rn = stars.kabsch(a[j[m]], p[m], wt)
                e = np.linalg.norm(a[j[m]] @ Rn.T - p[m], axis=1) * F
                wt = 1 / (1 + 0.08 * r[m]) ** 2 / (1 + (e / 3) ** 2)
            R = Rn
        return R

    def _check_target(self, dt, R, bc, pr):
        """The marker and the panel show whatever the pilot has targeted. Ignore them while that is clearly not the beacon."""
        if self.target_ok is False:
            self.other_target, self.trail = 50, []
            return None, None
        if bc is not None and bc.range_m is not None:
            self._confirm(dt, R, bc.range_m, rays([[bc.u, bc.v]])[0] @ R.T, bc.range_step)
        if self.C is None:
            return bc, pr
        x = self.C + self.V * dt
        sd = np.sqrt(np.trace(self.S[:3, :3]) / 3) + 15 * dt
        n = np.linalg.norm(x)
        if sd > 250 or n < 150:
            return bc, pr
        if pr is not None and abs(pr[0] - n) > 40 + 4 * sd + pr[1]:
            z = self.steady
            if z is not None and z[2] and abs(pr[0] - z[0]) < 20 + pr[1]:      # it keeps saying so: we are wrong, not the panel
                u, e = x / n, abs(z[0] - n)
                self.S = self.S.copy(); self.S[:3, :3] += np.outer(u, u) * e * e
            else:
                pr = None                                # misread, or another target
        if bc is not None:
            b = rays([[bc.u, bc.v]])[0] @ R.T
            off = np.arccos(np.clip(b @ (-x / n), -1, 1))
            if bc.range_m is None and off > 0.03 + 3 * sd / n:
                return None, pr                          # orange circles exist elsewhere in the cockpit; without a distance it must fit
            bad_r = bc.range_m is not None and abs(bc.range_m - n) > 60 + 5 * sd
            if off > 0.03 + 5 * sd / n and (bad_r or self.n_links >= 4):
                self.other_target = min(self.other_target + 1, 50)
                return None, None
        self.other_target = max(self.other_target - 1, 0)
        return bc, pr

    def _follow_run(self, t, r, step, marker):
        """Readings of the beacon's distance, one after the other. The ship can only fly so fast, so a true one goes on from the last. A misread
        one stands alone, or a few of them agree for a moment. The others take over when they have gone on for longer than the run was silent."""
        v, h = 40 + 1.3 * max(self.hud_speed or 0, float(np.linalg.norm(self.V)) if self.C is not None else 0), self.hud_speed
        far = lambda a: 8 + 1.4 * max(h, a[4]) if h is not None and a[4] is not None else v      # by the gauge, then and now: a limpet's distance changes though the ship stands still
        on = lambda a: bool(a) and (abs(r - a[-1][1]) < 15 + step + a[-1][2] + far(a[-1]) * (t - a[-1][0]) and t - a[-1][0] < 6 or abs(r - a[-1][1]) < 20 + step)
        q = (t, r, step, marker, h)
        if not self.chain or on(self.chain):
            self.chain, self.other_run = [a for a in self.chain if t - a[0] < 8] + [q], []
            return
        self.other_run = [a for a in self.other_run if t - a[0] < 8] + [q] if on(self.other_run) else [q]
        o = self.other_run
        if len(o) >= 3 and o[-1][0] - o[0][0] > min(max(t - self.chain[-1][0], .5), 3.0) * .8:
            self.chain, self.other_run, self.proven = o, [], False

    def _run_now(self, t):
        """(distance now, its error, sure, how fast it grows) by the run of readings, or None. sure: it may move the ship. That is so when the
        run goes back to a time at which it agreed with the position. A new one needs a second for a small correction; for hundreds of metres
        three seconds of the panel's small print, or one of the marker."""
        a = [q for q in self.chain if t - q[0] < 1.6]
        if self.proven and a and a[-1][0] == t and len(a) < 3:        # readings are scarce, but this one goes on from what was right
            return a[-1][1], a[-1][2] / 3 + 8, True, None
        if len(a) < 3 or t - a[-1][0] > .5:
            return None
        s, r = np.array([q[0] for q in a]) - t, np.array([q[1] for q in a])
        i, j = np.triu_indices(len(a), 1); ok = s[j] - s[i] > .1
        if not ok.any():
            return None
        k = float(np.median((r[j] - r[i])[ok] / (s[j] - s[i])[ok]))
        k = float(np.clip(k, -800, 800)); c = float(np.median(r - k * s))
        e = float(np.median(np.abs(r - c - k * s)))
        span, step = a[-1][0] - self.chain[0][0], max(q[2] for q in a)
        off = 0.0 if self.C is None else abs(c - np.linalg.norm(self.C))
        if span > 1.5 and off < 40 + step + 2 * min(self.vague, 40):
            self.proven = True
        sure = self.proven or span > .7 and (off < 400 or span > (1.0 if all(q[3] for q in a) else 3.0) and len(self.chain) >= 6)
        return c, step / 3 + 2 + e + 5 * -s[-1], sure, k if s[-1] - s[0] > .5 else None

    def _by_run(self):
        """The calculated path comes late and goes on from there by an old speed: the beacon's own distance knows better by now."""
        z = self.steady
        if z is None or not z[2] or self.C is None:
            return
        n = np.linalg.norm(self.C); u = self.C / max(n, 1)
        H, y, Q = [np.r_[u, 0, 0, 0]], [z[0] - n], [(z[1] + 6) ** 2]
        if z[3] is not None:
            H.append(np.r_[0, 0, 0, u]); y.append(z[3] - self.V @ u); Q.append((10 + z[1]) ** 2)
        H = np.array(H); P = self.S.copy()
        P[:3, :3] += np.outer(u, u) * max(y[0] ** 2 - Q[0], 0)
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + np.diag(Q)); d = K @ np.array(y)
        self.C, self.V, P = self.C + d[:3], self.V + d[3:], P - K @ H @ P
        self.S = (P + P.T) / 2; self.P = self.S[:3, :3]

    def _misread(self, r, dt):
        """The panel's small 3 and 8 are easily mixed up. The distance that was probably meant, if only that fits what is expected."""
        if self.C is None:
            return r
        a = self.chain[-1] if self.chain and self.t - self.chain[-1][0] < 4 and len(self.chain) > 2 else None
        if a is not None:                                # it goes on from the last ones
            x, tol = a[1], 15 + a[2] + (40 + 1.3 * max(self.hud_speed or 0, float(np.linalg.norm(self.V)))) * (self.t - a[0])
            if abs(r - x) < tol:
                return r
        else:
            x = float(np.linalg.norm(self.C + self.V * dt)); tol = 60 + .02 * x + 2 * min(self.vague, 100)
        if abs(r - x) < 3 * tol:
            return r
        d, unit = (f"{r / 1000:.2f}", 1000.0) if r >= 1000 else (str(int(r)), 1.0)
        c = [float(d[:i] + {"3": "8", "8": "3"}[z] + d[i + 1:]) * unit for i, z in enumerate(d) if z in "38"]
        c = [q for q in c if abs(q - x) < tol]
        return c[0] if len(c) == 1 else r

    def _read_compass(self, t, dt, R, bc, pr):
        """The compass keeps showing the navigation target, in every direction, also while a ship or a limpet is targeted: a coarse
        direction to the beacon all the time. The panel shows the distance of whatever is targeted, so its name decides whose it is."""
        self.cdir = self.cinfo = self.ccam = self.to_limpet = self.raw = None
        proved = False
        if bc is not None and bc.range_m is not None and bc.range_m > FAR:
            bc = replace(bc, range_m=None)
        if pr is not None and pr[0] > FAR:
            pr = None
        if pr is not None:
            pr = (self._misread(pr[0], dt), *pr[1:])
        if self.cp is not None:
            self.compass_t, self.compass_n = t, self.compass_n + 1
        if self.cp is not None and self.cp[5] and self.target_ok is not False:
            d, I = self.compass.direction(self.cp)
            if bc is not None:
                m = rays([[bc.u, bc.v]])[0]
                if np.arccos(np.clip(m @ d, -1, 1)) > (0.22 if self.compass.n > 10 else 0.35):
                    bc = None                            # something else that looks like a marker
                else:
                    proved = self.compass.n > 10         # marker and compass point the same way: it is the beacon's
                    if bc.range_m is not None:
                        self.compass.learn(d, m)
            if self.C is not None and np.hypot(self.cp[3], self.cp[4]) > 0.85:       # filled or hollow is hard to tell at the rim, and ahead or behind nearly the same
                d2, I2 = self.compass.direction((*self.cp[:5], -self.cp[5]))
                to = -(self.C + self.V * dt)
                if (R @ d2) @ to > (R @ d) @ to:
                    d, I = d2, I2
            self.ccam, self.cdir, self.cinfo = d, R @ d, R @ I @ R.T
        r = bc.range_m if bc is not None else None
        if r is not None and self.sure_r is not None and abs(r - self.sure_r) > 60 + 2 * bc.range_step + self.reach and len(str(int(r))) < len(str(int(self.sure_r))):
            bc, r = replace(bc, range_m=None), None      # digits were lost (505 read as 5): the ship cannot have got there
        if pr is not None:
            name, close = pr[3] if len(pr) > 3 else None, lambda v: abs(v - pr[0]) < 12 + 1.5 * pr[1]
            limpet = self.li[2] if self.li is not None else None
            if name is not None:
                if r is not None and close(r) and not (limpet and close(limpet)):
                    self.beacon_name.learn(name)
                elif limpet and close(limpet) and not (r and close(r)):
                    self.limpet_name.learn(name)
            mine = self.beacon_name.fits(name)
            if mine is False:
                if self.limpet_name.fits(name):
                    self.to_limpet = pr[:2]
                pr = None
            elif mine is None and bc is None and self.compass_n > 20 and t - self.compass_t > 0.5:
                pr = None                                # nobody knows whose distance that is
            elif mine is None and name is not None and self.C is None and r is None:
                pr = None                                # a ship may be targeted: no first position from that
        if self.to_limpet is not None:
            self.lim = [a for a in self.lim if t - a[0] < 1.3] + [(t, self.to_limpet[0])]
        self.reach += dt * (1.4 * max(np.linalg.norm(self.V), self.hud_speed or 0) + 25)
        if r is not None and self.C is not None and abs(np.linalg.norm(self.C + self.V * dt) - r) < 15 + 0.01 * r:
            self.sure_r, self.reach = r, 0.0
        elif pr is not None and self.sure_r is not None and abs(pr[0] - self.sure_r) > 60 + 2 * pr[1] + self.reach:
            pr = None                                    # a digit was lost (505 read as 55): the ship cannot have got there
        self.sure_name = pr is not None and mine is True
        if self.sure_name and r is None and self.C is not None and abs(np.linalg.norm(self.C + self.V * dt) - pr[0]) < 15 + 0.01 * pr[0]:
            self.sure_r, self.reach = pr[0], 0.0
        if proved and bc is not None:                    # readings whose owner is certain, for the photogrammetry to judge by itself
            self.raw = bc, (r, bc.range_step) if r is not None else pr[:2] if self.sure_name else None
        elif self.sure_name:
            self.raw = None, pr[:2]
        if self.raw is not None and self.raw[1] is not None:
            self._follow_run(t, *self.raw[1], r is not None)
        self.steady = self._run_now(t)
        if self.cdir is not None and r is None and pr is not None and self.sure_name and self.C is not None:
            self._confirm(dt, R, pr[0], self.cdir, pr[1], 0.03)
        return bc, pr

    def _gauge(self, t, sp):
        """Believe the printed speed only when the previous readings agree."""
        self.hud_speed = None
        if sp is None:
            return
        t0, v0 = self.gauged
        me, was = str(int(sp[0])), str(int(v0))
        if t - t0 < 8 and v0 >= 60 and len(was) > len(me) and sp[0] < 0.5 * v0 and abs(sp[0] - v0) > 20 and (was.startswith(me) or me == "1"):
            return                                       # a 1 out of 112: the other digits were not seen. A ship that slows down shows other numbers first
        self.speeds = [a for a in self.speeds if t - a[0] < 1.2 or len(self.speeds) < 5 and t - a[0] < 2.2] + [(t, sp[0])]      # pictures may be scarce
        near = [abs(a[1] - sp[0]) < 15 + 90 * (t - a[0]) for a in self.speeds[:-1]]
        cut = any(len(str(int(a[1]))) > len(me) and str(int(a[1])).startswith(me) for a in self.speeds[:-1])
        if len(near) >= 2 and sum(near) >= (0.9 if cut else 0.6) * len(near) and sp[0] < 1000:
            if t - t0 < 1.5 and abs(sp[0] - v0) > 20 + 100 * (t - t0):
                return                                   # no ship brakes like that: digits are missing. Believed after 1.5 s without a better reading
            self.hud_speed, self.gauged = float(sp[0]), (t, float(sp[0]))
        if not cut:
            self.flow = self.flow[-200:] + [(t, float(sp[0]))]

    def _known_speed(self, R, S, x):
        """The ship prints how fast it moves among the rocks, not where to: correct the length of the velocity, direction stays."""
        s = self.hud_speed
        n = np.linalg.norm(self.V)
        if s is None:
            return S, x
        if s < 12:                                       # as good as standing still
            H, z, Rm = np.eye(3), -self.V, np.eye(3) * (s / 1.7 + 1.5) ** 2
        else:
            u = self.V / max(n, 1e-6)
            side = np.sqrt(max(np.trace(S[3:, 3:]) - u @ S[3:, 3:] @ u, 0) / 2)
            q = self._limpet_rate()
            wrong = q is not None and 15 < 0.6 * s < abs(q) < 1.3 * s and q * (self.V @ R[:, 2]) > 0.6 * s * abs(q) and not self.fresh_rng
            if n < 0.5 * s and side > 0.4 * s or n < 0.3 * s or wrong:      # no idea yet which way: along the nose, as in 9 of 10 cases, else straight back
                nose = R[:, 2]
                back = self.V @ nose < -0.6 * n and n > 0.15 * s
                q = self._limpet_rate()                  # the limpet is ahead: farther and farther means backing off
                if q is not None and 0.5 * s < abs(q) < 1.4 * s + 5:
                    back = q > 0
                H, z = np.eye(3), (-s if back else s) * nose - self.V
                Rm = np.outer(nose, nose) * (5 + 0.35 * s) ** 2 + (np.eye(3) - np.outer(nose, nose)) * (4 + 0.25 * s) ** 2
                S = S.copy()
                S[3:, 3:] += np.eye(3) * (0.5 * s) ** 2
            else:
                H, z = u[None], np.array([s - np.hypot(n, side) if s < n else s - n])
                Rm = np.eye(1) * (4 + 0.03 * s + 0.3 * side) ** 2
        PH = S[:, 3:] @ H.T
        K = PH @ np.linalg.inv(H @ S[3:, 3:] @ H.T + Rm)
        d = K @ z
        self.V = self.V + d[3:]
        S = S - K @ PH.T
        return (S + S.T) / 2, x + d[:3]

    def _limpet_rate(self):
        """How fast the distance to the targeted limpet changes, m/s, or None."""
        a = self.lim
        if not self.ledger.stuck or len(a) < 3 or a[-1][0] - a[0][0] < 0.3 or self.t - a[-1][0] > 0.6:
            return None
        i, j = np.triu_indices(len(a), 1)
        a = np.array(a)
        return float(np.median((a[j, 1] - a[i, 1]) / (a[j, 0] - a[i, 0])))

    def _sight(self, t, li, det):
        """Remember where a targeted limpet is, and which rock outline it is on."""
        if li is None or self.C is None:
            return
        u, v, r = li
        d = rays([[u, v]])[0] @ self.ringR(t).T
        on = None
        if len(det):
            q = np.hypot(det["u"] - u, det["v"] - v) / det["r"]
            j = int(q.argmin())
            if q[j] < 1.0:
                on = (rays([[det["u"][j], det["v"][j]]])[0] @ self.ringR(t).T, float(det["r"][j]))
        self.limpets = [a for a in self.limpets if t - a[0] < 40] + [(t, self.C + r * d, self.C.copy(), r, d, on, self.S[:3, :3].copy())]

    def _stand(self, t, beacon):
        """A ship whose gauge shows next to nothing is where it was. Only the beacon may say otherwise: a big rock that fills the view and turns
        looks just like a ship that flies past it."""
        v = self.hud_speed
        if v is not None and v > 4 or self.still is not None and t - self.still[2] > 2.5:
            self.still = None
        if v is None or v > 4:
            return
        if self.still is None or beacon or self.moved:
            self.still = [self.C.copy(), 0.0, t]
            return
        self.still[1] += (v + 0.5) * (t - self.still[2])
        self.still[2] = t
        e = self.C - self.still[0]
        n, lim = np.linalg.norm(e), 1.5 + self.still[1]
        if n > lim:
            self.C = self.still[0] + e * (lim / n)
            self.V = np.zeros(3)

    def _hold_limpet(self, R, dt, x):
        """A landed limpet stands still but for the rock's slow spin. While its marker is all there is, it tells how the ship moves.
        Returns (position, information) or None."""
        if self.anchor is None or self.li is None:
            return None
        t0, P, S0 = self.anchor
        u, v, r = self.li
        z = P - r * (rays([[u, v]])[0] @ R.T)
        if self.t - t0 > 90 or np.linalg.norm(z - x) > 150 + 4 * np.sqrt(np.trace(self.S[:3, :3]) / 3):
            return None                                  # another limpet, most likely
        return z, np.linalg.inv(S0 + np.eye(3) * (8 + 1.5 * (self.t - t0)) ** 2)

    def _confirm(self, dt, R, dist, b, step, coarse=0.0):
        """Compare our position with a steady run of readings of distance and direction b, from the marker or (coarse: error of the
        direction in radians) from panel and compass. When they disagree, the readings are right: start over from them."""
        t = self.t
        trail = [a for a in (self.ctrail if coarse else self.trail) if t - a[0] < 2.0] + [(t, dist, b)]
        if coarse:
            self.ctrail = trail
        else:
            self.trail = trail
        if len(trail) < (5 if coarse else 4) or t - trail[0][0] < (1.0 if coarse else 0.5):
            return
        s = np.array([a[0] - t for a in trail])
        P = -np.array([a[1] * a[2] for a in trail])
        r = np.array([a[1] for a in trail])
        i, j = np.triu_indices(len(s), 1)
        k = np.median((r[j] - r[i]) / (s[j] - s[i]))     # a line through the readings that a few misread ones cannot bend
        c = np.median(r - k * s)
        ok = np.abs(r - c - k * s) < 12 + 0.6 * step + 0.006 * c
        if ok.sum() < max(4, 0.7 * len(s)) or not ok[-1] or abs(k) > 800:
            return
        q = np.linalg.lstsq(np.c_[np.ones(ok.sum()), s[ok]], P[ok], rcond=None)[0]
        if self.C is None:
            return
        if coarse:                                       # too noisy for a velocity across the line of sight
            u = -q[0] / max(np.linalg.norm(q[0]), 1)
            q[1] = u * (u @ q[1])
        x = self.C + self.V * dt
        off = np.linalg.norm(x - q[0])
        sd = np.sqrt(np.trace(self.S[:3, :3]) / 3)
        if off < 60 + step + 0.03 * c + 2 * min(sd, 300) + 3 * coarse * c:
            self.good_t = t
            return
        if self.target_ok is None and (sd < 250 and off > 400 or self.n_links >= 4):
            return                                       # may be another target; without the game's word we cannot tell
        if coarse and off >= 400 and not (self.steady is not None and self.steady[2]):
            return                                       # so far off by the small print: wait until it has said so for a while
        if coarse and off < 400:                         # the map is worth keeping: loosen everything and let the readings pull it in
            self.S = self.S + np.diag([(0.5 * off) ** 2] * 3 + [0.0] * 3)
            self.ctrail, self.nudges = [], getattr(self, "nudges", 0) + 1
            return
        self.S = np.diag([(30 + 0.5 * step + (0.01 + coarse) * c) ** 2] * 3 + [(120.0 if coarse else 60.0) ** 2] * 3)
        self.C, self.V = q[0] - q[1] * dt, q[1] * min(1, 700 / max(np.linalg.norm(q[1]), 1))
        self.restarts = getattr(self, "restarts", 0) + 1
        self.epoch += 1
        self.ranges, self.reads, self.trail, self.ctrail, self.job, self.key, self.moved = [], [], [], [], None, None, "map"
        for k in self.tr.tracks + self.tr.dead:
            k.landmark = k.X = None
        self.good_t = t

    def _pose(self, t, dt, matched, det, bc, pr=None):
        """Ship position from the beacon and from already mapped rocks, on top of a constant-velocity prediction.
        Returns the beacon observation if it was believed."""
        R = self.ringR(t)
        bc, pr = self._read_compass(t, dt, R, bc, pr)
        bc, pr = self._check_target(dt, R, bc, pr)
        rng = step = None
        b = None if bc is None else rays([[bc.u, bc.v]])[0] @ R.T
        for r, q in ((bc.range_m, bc.range_step) if bc is not None and bc.range_m is not None else (None, 0), pr[:2] if pr else (None, 0)):
            if r is None or rng is not None:
                continue
            self.ranges = [a for a in self.ranges if t - a[0] < 1.5] + [(t, r)]
            med = np.median([a[1] for a in self.ranges])
            near = self.C is not None and abs(np.linalg.norm(self.C + self.V * dt) - r) < 250
            if near or (abs(r - med) < 120 and len(self.ranges) >= 3) or (self.C is not None and self.good_t == t and bc is not None and r == bc.range_m):
                rng, step = r, q
        if pr and bc is not None and bc.range_m is not None and abs(pr[0] - bc.range_m) > 30 + 2 * max(pr[1], bc.range_step):
            self.panel_bad = t                           # the panel's small print is being misread at the moment
        if pr and t - getattr(self, "panel_bad", -1e9) < 6:
            pr = None
        if pr:                                           # small print: believe a panel reading only when its neighbours agree
            self.reads = [a for a in getattr(self, "reads", []) if t - a[0] < 1.0] + [(t, pr[0])]
            agree = sum(abs(a[1] - pr[0]) < 25 + (175 + 1.2 * (self.hud_speed or np.linalg.norm(self.V))) * (t - a[0]) for a in self.reads[:-1])
            if rng == pr[0] and (bc is None or bc.range_m is None):
                if not (self.steady is not None and abs(self.steady[0] - pr[0]) < 20 + pr[1]) and (agree < 2 or agree < 0.6 * (len(self.reads) - 1)):
                    rng = step = None
                else:
                    step = max(step, 25.0)
        self.rng = (rng, step)
        self.last_rng = t if rng is not None else self.last_rng
        self.fresh_rng = t - self.last_rng < 0.8         # the beacon's own distance is a better judge of the motion
        if self.C is None:
            if rng is None or (bc is None and self.cdir is None):
                self.status = "target the beacon and look at it once"
                return bc
            self.C, self.V = -rng * (b if b is not None else self.cdir), np.zeros(3)
            self.S = np.diag([(30.0 if b is not None else 30 + 0.05 * rng) ** 2] * 3 + [200.0 ** 2] * 3)
            self.lost_since = None
        # predict: the pilot may change velocity by about ACC m/s every second
        G = np.eye(6)
        G[:3, 3:] = np.eye(3) * dt
        gap = min(dt, 1.0) + 0.3 * max(dt - 1.0, 0)      # nobody flies wildly while reading a side panel
        q = ACC ** 2 * gap
        N = np.zeros((6, 6))
        N[:3, :3], N[:3, 3:], N[3:, :3], N[3:, 3:] = (np.eye(3) * f for f in (q * gap * gap / 3 + 0.04, q * gap / 2, q * gap / 2, q + 1e-6))
        if dt > 1.0 and self.gap is None and (self.slow or np.linalg.norm(self.V) < 5):
            self.gap = t - dt, self.C.copy(), self.S.copy()
        S = G @ self.S @ G.T + N
        x = self.C + self.V * dt
        if self.gap is not None:                         # the ship stood still when the sky was lost
            if t - self.gap[0] > PATIENCE or rng is not None and abs(np.linalg.norm(self.gap[1]) - rng) > 15 + step:
                self.gap = None
            elif rng is not None and self.hud_speed is None:      # as far from the beacon as before: it has not moved
                x, S = self.gap[1].copy(), self.gap[2] + np.diag([10.0 ** 2] * 3 + [9.0] * 3)
                self.V = np.zeros(3)
            elif self.hud_speed is not None:
                if self.hud_speed < 5:                   # and stands still now: it has not gone anywhere
                    x, S = self.gap[1].copy(), self.gap[2] + np.diag([(5 + 1.0 * (t - self.gap[0])) ** 2] * 3 + [4.0] * 3)
                    self.V = np.zeros(3)
                self.gap = None
        if self.hud_speed is not None:
            self.slow = self.hud_speed < 5 and np.linalg.norm(self.V) < 10
        S, x = self._speed(R, S, x, matched, det, t)
        S, x = self._known_speed(R, S, x)
        S, x = self._relocate(t, R, S, x, matched, det, rng)
        P = S[:3, :3]
        L0, x0 = np.linalg.inv(P), x.copy()
        links = [(k, j, self.rocks[k.landmark]) for k, j in matched if k.landmark in self.rocks and det["clean"][j]]
        if t - self.solved < 1.0:                        # the photogrammetry has just used them, better than can be done here
            links = []
        if links:
            _, rl, side, deep = seen_from([l[2] for l in links], x)
            ok = side < 40 + 0.4 * np.array([l[2].radius for l in links])
            links, side, deep, rl = [l for l, o in zip(links, ok) if o], side[ok], deep[ok], np.maximum(rl[ok], 50)
        uv = np.array([[det["u"][j], det["v"][j]] for _, j, _ in links]).reshape(-1, 2)
        d = rays(uv) @ R.T if len(links) else np.zeros((0, 3))
        X = np.array([r.X for *_, r in links]).reshape(-1, 3)
        rr = np.array([r.radius * F / max(det["r"][j], 1) for _, j, r in links])
        sg = np.array([np.hypot(np.hypot(0.5, det["s"][j]), a / b * F) for (_, j, r), a, b in zip(links, side, rl)]) if links else np.zeros(0)
        hold = self._hold_limpet(R, dt, x) if rng is None else None
        self.far = far = None                            # distance to a landed limpet: with the compass that fixes the position
        if rng is None and self.to_limpet is not None and self.anchor is not None and t - self.anchor[0] < 600:
            P0, S0 = self.anchor[1:]
            s = np.sqrt(np.trace(S0) / 3) + 10 + 0.05 * min(t - self.anchor[0], 200)      # the rock spins slowly
            if abs(np.linalg.norm(P0 - x) - self.to_limpet[0]) < 60 + 3 * np.sqrt(np.trace(P) / 3) + 2 * s:
                self.far = far = P0, self.to_limpet[0], s
        for _ in range(4):
            A, y = L0.copy(), L0 @ (x0 - x)
            if hold is not None:
                A += hold[1]
                y += hold[1] @ (hold[0] - x)
            if far is not None:
                rho = max(np.linalg.norm(far[0] - x), 20)
                u = (far[0] - x) / rho
                A += np.outer(u, u) * (0.3 / far[2] ** 2)
                y += -u * (far[1] - rho) * (0.3 / far[2] ** 2)
            if bc is not None:
                rho = max(np.linalg.norm(x), 50)
                u = -x / rho
                Pu = np.eye(3) - np.outer(u, u)
                g = F / rho / 1.0
                A += Pu * g * g
                y += -Pu @ (b - u) * rho * g * g
            if bc is None and self.cdir is not None:     # coarser than the marker, but there whichever way the ship points
                rho = max(np.linalg.norm(x), 50)
                u = -x / rho
                Pu = np.eye(3) - np.outer(u, u)
                e = self.cdir - u
                m2 = e @ self.cinfo @ e
                g = Pu @ self.cinfo @ Pu * (0.15 / (1 + m2 / 9) ** 2 / rho ** 2)      # neighbouring frames share their error, hence 0.15
                A += g
                y += -g @ e * rho
            if rng is not None:                          # range: from the marker, or from the panel when the beacon is off screen
                rho = max(np.linalg.norm(x), 1.0)
                u = -x / rho
                q = 1 / (step / 3 + 0.5) ** 2
                A += np.outer(u, u) * q
                y += -u * (rng - rho) * q
            if len(links):
                v = X - x
                rho = np.maximum(np.linalg.norm(v, axis=1), 30)
                u = v / rho[:, None]
                e = d - u
                en = np.linalg.norm(e, axis=1) * F / sg
                g2 = (F / rho / sg) ** 2 / (1 + (en / 2) ** 2) ** 2
                Pu = np.eye(3) - u[:, :, None] * u[:, None, :]
                A += (Pu * g2[:, None, None]).sum(0)
                y += -np.einsum("nij,nj,n,n->i", Pu, e, rho, g2)
                # apparent size of a rock of known radius: a rough range, but the only one when a lone rock fills the view
                sr = np.hypot(0.22 * rho + 5, deep)      # a radius from a vague distance is just as vague
                er = (rr - rho) / sr
                g3 = 1 / sr ** 2 / (1 + (er / 1.5) ** 2) ** 2
                A += (u[:, :, None] * u[:, None, :] * g3[:, None, None]).sum(0)
                y += -(u * ((rr - rho) * g3)[:, None]).sum(0)
            x = x + np.linalg.solve(A, y)
        if rng is None and (x - x0) @ L0 @ (x - x0) > 30:
            for k, _, _ in links:                        # mistaken identity, or something that looks like the marker: trust the prediction
                k.landmark = None
            links, bc, x, A = [], None, x0.copy(), L0.copy()
        P1 = np.linalg.inv(A)
        K = S[3:, :3] @ L0                             # how a position correction carries over to velocity
        self.V = self.V + K @ (x - x0)
        S = S.copy()
        S[3:, 3:] -= K @ (P - P1) @ K.T
        S[3:, :3] = K @ P1
        S[:3, 3:] = S[3:, :3].T
        S[:3, :3] = P1
        n = np.linalg.norm(self.V)
        if n > 700:
            self.V *= 700 / n
        self.S = (S + S.T) / 2
        self.C, self.P = x, self.S[:3, :3]
        self._stand(t, rng is not None or bc is not None)
        self.n_links = len(links)
        if self.sure_t is None or rng is not None or (len(links) >= 4 and np.trace(self.P) < 3 * 40 ** 2):
            self.sure_t = t
        self._revive(t, R, matched, det)
        self._link(t, R, matched, det)
        self.vague = np.sqrt(np.linalg.eigvalsh(self.P)[-1])
        self.status = "position lost - turn toward the beacon" if self.vague > 200 else "mapping" if self.match is None else "site recognised"
        if self.other_target > 10:
            self.status += " (another target selected)"
        return bc

    def _speed(self, R, S, x, matched, det, t):
        """Unmapped rocks still tell the speed: they slide by at speed / distance, and their size bounds the distance.
        Matters when hovering in front of rocks nobody has mapped yet: no sliding means no motion."""
        K = [k for k, j in matched if k.landmark not in self.rocks and k.n >= 9 and det["clean"][j] and 7 < k.r < 260]
        if len(K) < 2:
            return S, x
        K = sorted(K, key=lambda k: -k.r)[:15]
        T = rot(self.w * (t - self.t0))
        d = np.array([k.d for k in K]) @ T.T
        a = np.array([k.w for k in K]) @ T.T + np.cross(np.broadcast_to(self.w, (len(K), 3)), np.array([k.d for k in K])) @ T.T
        r = np.array([k.r for k in K])
        D = np.clip(80.0 * F / r, 150, 7000)             # typical rock radius 80 m, known to a factor of ~1.9
        z = -a * D[:, None]                              # velocity across the line of sight
        sg = 3 * np.hypot(0.65 * np.linalg.norm(z, axis=1), (1.5 + 0.05 * r) / F * D)
        v0, Pv = self.V.copy(), S[3:, 3:]
        Li = np.linalg.inv(Pv)
        Pu = np.eye(3) - d[:, :, None] * d[:, None, :]
        v = v0
        for _ in range(3):
            e = np.linalg.norm(np.einsum("nij,nj->ni", Pu, z - v), axis=1) / sg
            g = 1 / sg ** 2 / (1 + (e / 1.5) ** 2) ** 2
            A = Li + (Pu * g[:, None, None]).sum(0)
            v = v0 + np.linalg.solve(A, np.einsum("nij,nj,n->i", Pu, z - v0, g))
        P1 = np.linalg.inv(A)
        G = S[:3, 3:] @ Li
        S = S.copy()
        S[:3, :3] -= G @ (Pv - P1) @ G.T
        S[:3, 3:] = G @ P1
        S[3:, :3] = S[:3, 3:].T
        S[3:, 3:] = P1
        self.V = v
        return S, x + G @ (v - v0)

    def _relocate(self, t, R, S, x, matched, det, rng):
        """If the position has become vague (beacon out of view, all mapped rocks left the screen), recognise the rocks in view."""
        sd = np.sqrt(np.trace(S[:3, :3]) / 3)
        n = sum(k.landmark in self.rocks for k, _ in matched)
        if sd < 25 or (n >= 4 and sd < 60) or t - self.last_reloc < 0.45:
            return S, x
        ids = [i for i, q in self.rocks.items() if q.solid and not q.gone]
        j = np.array([j for k, j in matched if k.n >= 3 and det["clean"][j] and det["r"][j] > 6], int)
        if len(ids) < 4 or len(j) < 4:
            return S, x
        self.last_reloc = t
        Q = [self.rocks[i] for i in ids]
        X = np.array([q.X for q in Q])
        o = relocate(rays(np.c_[det["u"][j], det["v"][j]]) @ R.T, det["r"][j].astype(float), X, np.array([q.radius for q in Q], float),
                     np.array([q.sd for q in Q], float), x, S[:3, :3], rng, R=R)
        if o is None:
            return S, x
        if rng is not None and self.cdir is not None and np.linalg.norm(o[0] + rng * self.cdir) > 100 + 0.12 * rng:
            return S, x                                  # a chance pattern: compass and distance say the ship is elsewhere
        e = o[0] - x
        far = e @ np.linalg.solve(S[:3, :3] + np.eye(3) * 20.0 ** 2, e)
        if far > 25:
            return S, x                                  # rocks look alike: nothing in the flight says that the ship could be there
        last, self.recog = self.recog, (t, o[0])
        if o[1] < 9 and (far > 9 or last is None or t - last[0] > 4 or np.linalg.norm(last[1] - o[0]) > 50 + 1.5 * np.linalg.norm(self.V) * (t - last[0])):
            return S, x                                  # rocks look alike: a weak pattern has to come up twice, and where the ship can be
        self.recog = None
        for k, _ in matched:
            k.landmark = None                          # links made while lost are worthless
        self.relocs, self.moved, self.job, self.key = getattr(self, "relocs", 0) + 1, "ship", None, None
        S = S.copy()
        K = S[3:, :3] @ np.linalg.inv(S[:3, :3] + np.eye(3) * 15.0 ** 2)
        self.V = self.V + K @ (o[0] - x)
        S[:3, 3:] = S[3:, :3] = 0
        S[:3, :3] = np.eye(3) * 15.0 ** 2
        return S, o[0]

    def _revive(self, t, R, matched, det):
        """A rock that was hidden or out of view for a while comes back as a new track. If it stands where an old track should be
        now, at the right size, it is that rock: its earlier looks are worth far more than starting over."""
        new = [(q, k, j) for q, (k, j) in enumerate(matched) if k.landmark is None and 3 <= k.n <= 7 and (det["clean"][j] and det["r"][j] > 7 or det["r"][j] > 24)]
        old = [k for k in self.tr.dead if k.landmark not in self.rocks]
        if not new or not old:
            return
        T, P, r, tol = [], [], [], []
        for k in old:
            if k.X is not None:
                v = k.X - self.C
                n = np.linalg.norm(v)
                if n < 50:
                    continue
                u = v / n
                Q = np.eye(3) - np.outer(u, u)
                s = np.sqrt(max(np.linalg.eigvalsh(Q @ (k.cov + self.P) @ Q)[-1], 0)) / n * F
                if s > 60:
                    continue
                T.append(k); P.append(u); r.append(k.size / n * F); tol.append(4 + 0.25 * r[-1] + 1.5 * s)
            elif t - k.t < 3:
                u = rot(self.w * (t - self.t0)) @ (k.d + k.w * (t - k.t))
                T.append(k); P.append(u / np.linalg.norm(u)); r.append(k.r); tol.append(4 + 0.3 * k.r + 6 * (t - k.t))
        if not T:
            return
        P, r, tol = np.array(P), np.array(r), np.array(tol)
        d = rays(np.array([[det["u"][j], det["v"][j]] for _, _, j in new])) @ R.T
        e = np.linalg.norm(P[None] - d[:, None], axis=2) * F / tol + np.abs(np.log(np.array([det["r"][j] for _, _, j in new])[:, None] / np.maximum(r, 1))) / 0.35
        for i in np.argsort(e.min(1)):
            c = int(e[i].argmin())
            if e[i, c] > 1.2 or (np.delete(e[i], c) < 1.8 * e[i, c] + 0.2).any():
                continue                                 # nothing fits, or two do
            q, k, j = new[i]
            self.tr.revive(T[c], k)
            matched[q] = (T[c], j)
            e[:, c] = np.inf
            self.revived = getattr(self, "revived", 0) + 1

    def _link(self, t, R, matched, det):
        """Give new tracks the identity of the mapped rock that should be at that spot on screen."""
        if not self.rocks:
            return
        ids = list(self.rocks)
        X = np.array([self.rocks[i].X for i in ids])
        rad, sd = np.array([self.rocks[i].radius for i in ids]), seen_from(list(self.rocks.values()), self.C)[2]
        v = (X - self.C) @ R
        uv, front = project(v)
        dist = np.linalg.norm(v, axis=1)
        pr = rad / np.maximum(dist, 1) * F
        vague = np.sqrt(np.linalg.eigvalsh(self.P)[-1])
        slack = np.hypot(sd, np.sqrt(np.trace(self.P) / 3)) / np.maximum(dist, 1) * F
        taken = {k.landmark for k, _ in matched if k.landmark}
        for k, j in matched:
            if k.landmark is not None:
                q = ids.index(k.landmark) if k.landmark in self.rocks else -1
                # drop a link that has clearly gone wrong
                if q < 0 or (det["clean"][j] and front[q] and np.hypot(uv[q, 0] - det["u"][j], uv[q, 1] - det["v"][j]) > 25 + 0.8 * pr[q] + 4 * slack[q]):
                    k.landmark = None
                continue
            if k.n < 3 or not (det["clean"][j] or det["r"][j] > 24):      # big ones also when partly hidden
                continue
            ok = vague / np.maximum(dist, 1) * F < 25        # do not guess identities from a vague position: that is relocate()'s job
            e = np.hypot(uv[:, 0] - det["u"][j], uv[:, 1] - det["v"][j])
            ok = ok & front & (e < 5 + 0.35 * pr + np.minimum(2.5 * slack, 60)) & (np.abs(np.log(pr / det["r"][j])) < 0.35)
            ok &= np.array([i not in taken for i in ids])
            if ok.any():
                q = np.where(ok, e, np.inf).argmin()
                k.landmark = ids[q]
                taken.add(ids[q])

    # ------------------------------------------------------------------ mapping
    def _flown(self, a, b):
        """Metres flown between two times by the printed speed, or None. A single misread number does not count."""
        q = [x for x in self.flow if a - 1.5 < x[0] < b + 1]
        if len(q) < 3 or q[-1][0] < b - 0.8 or q[0][0] > a + 0.8:
            return None
        t, v = np.array(q).T
        v = np.array([np.median(v[max(i - 1, 0):i + 2]) for i in range(len(v))])
        x = np.linspace(a, b, 12)
        return float(np.interp(x, t, v).mean() * (b - a))

    def want_solve(self):
        return self.key is not None and self.sfm.ready(self.key["t"])

    def problem(self):
        """The newest key frame with all that is known about it (cheap; run in the vision thread)."""
        k, self.key = self.key, None
        if k is None:
            return None
        K = self.sfm.K
        if self.still is not None:
            k["still"] = self.still[1] + 3.0
        k.update(epoch=self.epoch, rocks=dict(self.rocks), way=self._flown(K[-1]["t"], k["t"]) if K else None, moved=self.moved)
        self.moved = False
        return k

    def run(self, p):
        """The heavy part (0.05-0.3 s): ship path and surfaces from the points, then the rocks they belong to. Safe to run in another
        thread; known rocks are updated in place, new ones are left to absorb()."""
        with self.lock:
            if p["epoch"] != self.epoch:
                return None
            sf, t, R, det, rocks = self.sfm, p["t"], p["R"], p["det"], p["rocks"]
            for q in rocks.values():
                if q.home is not None and self.Q is not None and q.X0 is not None:
                    q.home = self.Q.T @ q.X0, q.home[1]           # the turn between the visits gets better as the flight goes on
            jump = None
            if p["moved"] == "map" and sf.C is not None:         # the marker says the ship, and all it mapped lately, is elsewhere
                jump = p["C"] - sf.expect(t, p["way"]), sf.share(sf.agreed)
                sf.shift(jump[0])
                sf.prior, sf.agreed, sf.drift = sf.prior and (sf.prior[0], np.eye(3) / 40.0 ** 2), t, 0.0
                chart.carry(rocks, *jump, t)
            elif p["moved"]:                                     # known rocks say so: they stay
                sf.restart(p["C"], max(p["sd"], 15.0))
            ids, uv, lab = p["points"]
            lost = sf.adrift is not None or bool(sf.K) and t - sf.K[-1]["t"] > 3 and p["sd"] > 50      # rocks look alike: no guesses about which is which
            found = {} if lost else chart.match(chart.in_view(rocks, p["C"], R), det)
            marks = []
            for i, j in found.items():
                q, r = rocks[i], float(det["r"][j])
                if q.solves > 1 and not q.gone and r > 14 and q.radius > DEBRIS:
                    marks.append((i, q.X, np.linalg.inv(q.spread() + 25 * np.eye(3)) * .3, R @ rays([[det["u"][j], det["v"][j]]])[0], (3 + .15 * r) / F))
            if not sf.add(t, R, ids, uv, p["way"], p["bearing"], p["distance"], marks, (p["C"], p["sd"], p.get("still")), p["limpet"]):
                return None
            if sf.jump is not None:
                D, share = sf.jump[0], sf.shared
                if not lost:
                    chart.carry(rocks, D, share, t)
                jump = (D, share) if jump is None else (jump[0] + D, jump[1])
            new = []
            if p["night"] and sf.adrift is None:
                view = chart.in_view(rocks, sf.C, R)
                found = chart.match(view, det)
                chart.judge(rocks, view, found, det, t)
                new = chart.fuse(rocks, sf.surfaces(R, ids, lab, det), found, sf.C, t, det, R)
            if p["night"] and sf.adrift is None and len(det) >= 8 and np.trace(sf.now) < 3 * 40.0 ** 2 and (not self.looks or t - self.looks[-1][0] > 1):
                S = rot(-self.w * (t - self.t0))
                self.looks.append((t, S @ sf.C, S @ R, np.stack([det[k][det["r"] > 10] for k in "uvr"], 1).astype(np.float32)))
                if len(self.looks) > 240:
                    self.looks = telling(self.looks, self.w, self.t0, 160)
            a = sf.K[-2:]
            return dict(C=sf.C.copy(), V=(a[1]["C"] - a[0]["C"]) / (a[1]["t"] - a[0]["t"]) if len(a) > 1 else None, cov=sf.now + np.eye(3) * sf.drift ** 2, new=new, jump=jump)

    def absorb(self, p, s):
        """Fold a finished calculation back into the live map."""
        if s is None or p["epoch"] != self.epoch:
            return
        if s["jump"] is not None:
            D, share = s["jump"]
            self.still = None
            f = lambda t: D * share(t)
            self.pose_log = [(t, R, None if C is None else C + f(t)) for t, R, C in self.pose_log]
            self.limpets = [(t, P + f(t), C + f(t), *a) for t, P, C, *a in self.limpets]
            self.anchor = self.anchor and (self.anchor[0], self.anchor[1] + f(self.anchor[0]), self.anchor[2])
            with self.lock:                              # the newest picture was taken at the corrected place already
                self.looks = [(t, C + rot(-self.w * (t - self.t0)) @ f(t), *a) if t < p["t"] - .1 else (t, C, *a) for t, C, *a in self.looks]
        old = min(self.recent, key=lambda a: abs(a[0] - p["t"]), default=None)
        if old is not None and self.C is not None and not self.moved and self._contradicted(p, s, old):
            pass
        elif old is not None and self.C is not None and not self.moved:        # the live position goes on from the calculated one
            age, V = self.t - p["t"], self.V if s["V"] is None else s["V"] + self.V - old[2]
            C = s["C"] + self.way - old[1] + (V - self.V) * age
            if self.proven and self.chain and self.t - self.chain[-1][0] < 2.0 and np.linalg.norm(C) > 200:
                u, v = C / np.linalg.norm(C), self.C / max(np.linalg.norm(self.C), 1)       # how far away it is, the beacon has told more lately
                C, V = u * np.linalg.norm(self.C), V + u * (self.V @ v - V @ u)
            self.C, self.V = C, V
            if self.still is not None and self.t - self.last_rng > 0.3:
                e = self.C - self.still[0]
                n, lim = np.linalg.norm(e), 1.5 + self.still[1]
                if n > lim:
                    self.C, self.V = self.still[0] + e * (lim / n), np.zeros(3)
            self.S = np.zeros((6, 6))
            self.S[:3, :3] = s["cov"] + np.eye(3) * (2 + 10 * age) ** 2
            self.S[3:, 3:] = np.eye(3) * (6 + ACC * age) ** 2
            self.P, self.solved = self.S[:3, :3], p["t"]
            self._by_run()
        for X, r, P, rel, mem in s["new"]:
            q = Rock(X, r, 1, p["t"], solves=1, trust=.3 if rel > .2 else .8, born=p["t"], when=p["t"])
            q.place(X, P, mem)
            q.look = p["t"], (X - s["C"]) / np.linalg.norm(X - s["C"])
            self.rocks[self.next] = q
            self.next += 1
        self._not_there()
        self._join_pieces()
        self.ledger.retry()
        self._replace_stand_ins()
        if self.Q is not None and self.t - self.merged > 2:
            self.merged = self.t
            self._merge_stored()
        if self.Q is not None:
            self._refine_alignment()

    def _contradicted(self, p, s, old):
        """Does the beacon, in view right now, say that the calculated path is elsewhere? Then the ship stays where the beacon says. After
        a few such results in a row, with steady readings, the path and what was mapped along it lately move over."""
        off = s["C"] + self.way - old[1] - self.C
        if self.t - self.last_rng > 0.3 or np.linalg.norm(off) < 60 + 0.03 * np.linalg.norm(self.C) + 3 * np.sqrt(np.trace(s["cov"] + self.P) / 3):
            self.against = 0
            return False
        self.against += 1
        if self.against >= 3 and self.t - self.good_t < 0.3:
            self.against, self.moved, self.job, self.key = 0, "map", None, None
            self.epoch += 1
            self.restarts = getattr(self, "restarts", 0) + 1
            for k in self.tr.tracks + self.tr.dead:
                k.landmark = k.X = None
        return True

    def map_now(self):
        """Synchronous solve + exchange with the server (tests and offline use)."""
        p = self.problem()
        if p is not None:
            self.absorb(p, self.run(p))
        self.try_align()

    # ------------------------------------------------------------------ persistence
    def _turn_map(self, S):
        """Change the ring frame by rotation S: ship, rocks and all that waits to be worked out."""
        with self.lock:
            if self.job is not None:
                self.job[0].result()
            self.job = self.key = None
            self.epoch += 1
            self.sfm.turn(S)
            for q in self.rocks.values():
                q.turn(S)
                q.shot = None if q.shot is None else S @ q.shot
        if self.Q is not None:
            self.Q = self.Q @ S.T                        # the stored map stays where it is
        if self.lone is not None:
            self.lone = dict(self.lone, Q=self.lone["Q"] @ S.T)
        self.pose_log = [(t, R, None if C is None else S @ C) for t, R, C in self.pose_log]
        self.recent, self.way = [(t, S @ C, S @ V) for t, C, V in self.recent], S @ self.way
        self.limpets = [(t, S @ P, S @ C, r, S @ d, on and (S @ on[0], on[1]), S @ E @ S.T) for t, P, C, r, d, on, E in self.limpets]
        self.anchor = self.anchor and (self.anchor[0], S @ self.anchor[1], S @ self.anchor[2] @ S.T)
        self.still = self.still and [S @ self.still[0], *self.still[1:]]
        self.trail, self.ctrail = [], []
        if self.C is not None:
            T = np.kron(np.eye(2), S)
            self.C, self.V, self.S = S @ self.C, S @ self.V, T @ self.S @ T.T
            self.P = self.S[:3, :3]

    def _set_spin(self, w, info):
        """The ring's spin is known better now. The present moment stays as it is; rocks go to where they were really seen."""
        a, old = self.t - self.t0, self.w.copy()
        self.frames += 1
        S = rot(w * a) @ rot(-old * a)
        self._turn_map(S)
        for q in self.rocks.values():
            if q.when is not None and not q.stored:
                b = q.when - self.t0
                D = rot(w * b) @ rot(-old * b) @ S.T
                q.turn(D)
        self.w, self.w_info = w.copy(), info

    def _refine_alignment(self):
        """As more stored rocks are seen again, sharpen the visit-to-site rotation and move the not-yet-seen ones accordingly.
        Only while the server has not done it from the pictures: that is better."""
        if self.fitted:
            return
        P = [q for q in self.rocks.values() if q.X0 is not None and q.seen > 0 and q.solid]
        if len(P) < 5:
            return
        A, B = np.array([q.X for q in P]), np.array([q.X0 for q in P])
        w = 1 / (30 ** 2 + np.array([q.sd ** 2 + (0.15 * q.radius) ** 2 for q in P]))
        for _ in range(4):
            Q = stars.kabsch(A, B, w)
            e = np.linalg.norm(A @ Q.T - B, axis=1)
            w = 1 / (30 ** 2 + np.array([q.sd ** 2 + (0.15 * q.radius) ** 2 for q in P])) / (1 + (e / 80) ** 2)
        self.Q = Q
        for q in self.rocks.values():
            if q.X0 is not None and q.seen == 0:
                q.X, q.mem = Q.T @ q.X0, None

    def try_align(self):
        """Ask the server about this place (all in one go; live use splits it over threads)."""
        a = self.align_problem()
        if a is not None:
            self.align_absorb(a, self.align_run(a))

    def go_on_from(self, old):
        """The owner had to begin a new piece of map at the same place."""
        self.after = old.visit

    def _junk(self, q):
        """Fragments and limpets, and rocks whose distance never became clear before they left the view. An hour of mining leaves thousands of
        them: they slow everything down, and what else is mapped gets mixed up with them."""
        if q.stand_in or q.spot is not None or q.stored:
            return False
        return self.t - q.seen > (15 if q.radius < DEBRIS else 20 if q.sd > 800 or q.radius > BIGGEST else 45 if not q.solid else np.inf)

    def _not_there(self):
        """Rocks that did not show up where they should be."""
        for i, q in list(self.rocks.items()):
            if q.db is None and not q.prospects and not q.mined and (q.trust < chart.GONE or self._junk(q)):
                del self.rocks[i]
            else:
                q.gone = q.trust < chart.GONE or q.gone and q.trust < 0
                if q.gone and not q.stored and q.shot is not None:
                    self._hand_over(i, q)
                if q.gone and i in self.rocks and (q.prospects or q.mined):          # rocks do not vanish: its place is wrong. What is in it must not get lost
                    q.gone, q.stand_in, q.trust, q.home = False, True, 0.0, None
                    q.place(q.X, np.eye(3) * float(np.clip(q.sd, 150, 200)) ** 2)

    def _join_pieces(self):
        for i, k, X, r in chart.overlaps(self.rocks, self.C if self.C is not None else np.zeros(3)):
            a, b = self.rocks[i], self.rocks[k]
            if a.db is not None and b.db is not None and a.db != b.db:
                continue                                 # both are on the stored map: leave them
            if r > 1.02 * a.radius and a.sd > .5 * b.sd and a.spot is None and not a.strays(X):      # a limpet has told the size already
                a.place(X, a.spread() + np.eye(3) * (.15 * r) ** 2)
                a.radius = r
            self._take_over(i, k)
        self._join_same_contents()

    def _take_over(self, i, k):
        """Entry k is the same rock as entry i: i stays and gets what is known of k."""
        a, b = self.rocks[i], self.rocks[k]
        a.prospects = sorted(a.prospects + b.prospects, key=lambda p: -p["t"])
        a.mined = sorted(a.mined + b.mined, key=lambda m: -m["t1"])
        if a.shot is None:
            a.shot = b.shot
        if a.db is None and b.db is not None:
            a.db, a.X0, a.stored = b.db, b.X0, b.stored
        a.trust, a.seen, a.spot = max(a.trust, b.trust), max(a.seen, b.seen), b.spot if a.spot is None else a.spot
        self.ledger.moved(k, i)
        del self.rocks[k]

    def _join_same_contents(self):
        """No two rocks have the same contents to the last digit: entries that do are one rock, prospected twice and once put in the wrong place."""
        by = {}
        for i, q in list(self.rocks.items()):
            for f in fingerprints(q.prospects) if q.prospects else ():
                k = by.setdefault(f, i)
                if k != i and k in self.rocks and i in self.rocks:
                    a, b = self.rocks[k], q
                    good = lambda q: (q.spot is not None, q.radius > DEBRIS, not q.stand_in, not q.gone, -q.sd)       # which place is the better one?
                    x, y = (k, i) if good(a) >= good(b) else (i, k)
                    self._take_over(x, y)
                    by[f] = x

    def _merge_stored(self):
        """A rock mapped anew beside its stored entry: put them together."""
        S = [(i, q) for i, q in self.rocks.items() if q.stored and not q.stand_in and q.solves < 12]
        N = [(i, q) for i, q in self.rocks.items() if q.db is None and not q.stand_in and q.solid and q.solves > 3]
        if not S or not N:
            return
        X, r, sd = np.array([q.X for _, q in N]), np.array([q.radius for _, q in N]), np.array([q.sd for _, q in N])
        for i, q in S:
            e = np.linalg.norm(X - q.X, axis=1) / (30 + 0.015 * np.linalg.norm(q.X) + 1.5 * np.hypot(np.minimum(sd, 60), min(q.sd, 60)) + 0.3 * r) + np.abs(np.log(r / q.radius)) / 0.6
            j = int(e.argmin())
            if e[j] < 1.2 and N[j][0] in self.rocks and i in self.rocks:
                k, n = N[j]
                n.db, n.stored, n.X0, n.mined, n.prospects = q.db, True, q.X0, sorted(q.mined + n.mined, key=lambda m: -m["t1"]), sorted(q.prospects + n.prospects, key=lambda p: -p["t"])
                n.n_obs += q.n_obs
                n.spot = q.spot if n.spot is None else n.spot
                self.ledger.moved(i, k)
                del self.rocks[i]

    def _mine(self, records):
        """Those of a rock's prospector or mining records that this flight made."""
        for p in records:
            p.setdefault("uid", uuid.uuid4().hex)
        return [p for p in records if not p.get("old")]

    def snapshot(self, final=False):
        """All that the server needs to know of this flight so far, or None while there is nothing worth telling. Star frame, metres, UTC."""
        out, gone, r1, r4 = [], [], lambda a: [round(float(x), 1) for x in a], lambda a: [float(f"{x:.4g}") for x in a]
        for i, q in list(self.rocks.items()):
            pr, mi = self._mine(q.prospects), self._mine(q.mined)
            if q.gone and q.stored and q.db is not None:
                gone.append(q.db)
            seen = q.solid and not q.gone and (q.radius > DEBRIS or q.db is not None) and (not q.stored or q.seen > 0)
            if not (seen or pr or mi):
                continue
            t = self.t if q.when is None else q.when
            M = rot(-self.w * (t - self.t0))
            out.append(dict(id=i, X=r1(M @ q.X), cov=r4((M @ q.spread() @ M.T)[np.triu_indices(3)]), when=round(t, 1), seen=round(max(q.seen, t), 1), r=round(float(q.radius if q.solid else min(q.radius, 600)), 1), n=int(q.n_obs),
                            rough=bool(q.stand_in or not q.solid), same=q.db,
                            prospects=[{k: p[k] for k in ("uid", "t", "materials", "content", "core", "remaining", "confidence")} for p in pr],
                            mined=[dict({k: m[k] for k in ("uid", "t0", "t1", "kind", "tons")}, what=dict(m.get("what", {}))) for m in mi]))
        if sum(not q["rough"] for q in out) < 6 and not any(q["prospects"] for q in out):
            return None
        L = telling(list(self.looks), self.w, self.t0, 60)
        k = self.star.known()
        k = k[np.argsort(-self.star.hits[k])]            # those seen most, and the others by turns: the server puts them together
        if len(k) > 400:
            rest, self.star_turn = np.roll(k[200:], -self.star_turn), (self.star_turn + 200) % (len(k) - 200)
            k = np.r_[k[:200], rest[:200]]
        a = self.about
        return dict(visit=self.visit, after=self.after, final=final, system=str(self.system), system_name=a.get("system_name"), pos=a.get("pos"), body=self.body, site=self.site_name,
                    ring=dict(kind=a.get("kind"), reserve=a.get("reserve"), rate=self.rate), t0=self.t0, t1=self.t, f=float(F), have=self.have, sky=self.got_sky, gone=gone, rocks=out,
                    stars=[[*(round(float(x), 6) for x in c), int(min(h, 9999))] for c, h in zip(self.star.cat[k], self.star.hits[k])],
                    looks=[[round(t, 2), r1(C), [round(float(x), 6) for x in np.ravel(R)], [int(round(float(x))) for x in np.ravel(d)]] for t, C, R, d in L])

    def align_problem(self):
        """What to send to the server now, or None when it is not time yet."""
        if self.link is None or self.t is None or self.t - self.last_align < self.align_wait or len(self.looks) < 6:
            return None
        s = self.snapshot()
        if s is None:
            return None
        self.last_align = self.t
        return dict(send=s, frames=self.frames)

    def align_run(self, a):
        """The slow part; touches nothing of the live map."""
        return self.link.sync(a["send"])

    def _label(self, ans):
        """The server's name of the place: a ring can have two hotspots that the game calls the same, and the second one gets a number."""
        self.label = str(ans["site"].get("name") or self.site_name)[:80] if ans.get("site") else None

    def align_absorb(self, a, ans):
        """Take over what the server knows of this place."""
        if ans is None:                                  # not reached: ask less often
            self.align_wait = min(max(self.align_wait, 5.0) * 1.5, 60.0)
            return
        self.align_wait = float(np.clip(ans.get("wait", 15.0), 3.0, 300.0))
        if a["frames"] != self.frames:                   # the star frame was changed meanwhile
            self.align_wait = 3.0
            return
        if ans.get("stars"):
            self.got_sky = True                          # known stars in parts of the sky this flight has not seen yet
            c = np.array(ans["stars"], float).reshape(-1, 4)
            c = c[(c[:, :3] @ self.star.cat.T).max(1, initial=-1) < np.cos(4 / F)]
            self.star.cat, h = np.vstack([self.star.cat, c[:, :3]]), np.minimum(c[:, 3], 30)
            self.star.hits, self.star.seen = np.r_[self.star.hits, h], np.r_[self.star.seen, h]
        self._label(ans)
        self.lone = dict(site=ans["site"]["uid"], Q=np.array(ans["Q"], float).reshape(3, 3), names={int(i): u for i, u in ans["names"]}) if ans.get("new") and "names" in ans else None
        if not ans.get("known"):
            if self.Q is not None:
                self._forget()
            return
        w = np.array(ans["w"], float)
        self.told_w = self.told_w or bool(w.any())
        if w.any() and (not self.w.any() or np.linalg.norm(w - self.w) * max(self.t - self.t0, 600.0) > np.radians(.1)):
            self._set_spin(w, np.array(ans["w_info"], float).reshape(3, 3))
        self.Q, self.site, self.fitted, new = np.array(ans["Q"], float).reshape(3, 3), ans["site"]["uid"], bool(ans.get("fitted")), "rocks" in ans
        self.match = int(ans.get("matched", 0)), 0
        if new:
            self._take_rocks(ans["rocks"])
            self.have = [self.site, ans["rev"]]
        for q in self.rocks.values():
            if q.X0 is not None and q.seen == 0:
                q.X, q.mem = self.Q.T @ q.X0, None

    def _take_rocks(self, L):
        """The rocks of the server's map: put those we have seen ourselves together with ours, add the others."""
        with self.lock:
            by = {q.db: i for i, q in self.rocks.items() if q.db is not None}
            for r in L:
                X0, cov = np.array(r["X"], float), np.zeros((3, 3))
                cov[np.triu_indices(3)] = r["cov"]
                cov = self.Q.T @ (cov + np.triu(cov, 1).T) @ self.Q
                pr, mi = [dict(p, old=True) for p in r["prospects"]], [dict(m, old=True) for m in r["mined"]]
                i, k = by.get(r["uid"]), r.get("same")
                if k in self.rocks and self.rocks[k].db in (None, r["uid"]) and i not in (None, k):
                    self._take_over(k, i)
                i = k if k in self.rocks and self.rocks[k].db in (None, r["uid"]) else i
                q = self.rocks.get(i)
                if q is None:
                    self.rocks[self.next] = q = Rock(self.Q.T @ X0, float(r["r"]), int(r["n"]), 0.0, r["uid"], pr, True, solves=5, X0=X0, trust=1.0, mined=mi, stand_in=bool(r["rough"]), when=self.t)
                    q.place(q.X, cov + np.eye(3) * 30.0 ** 2)
                    q.home = q.X.copy(), q.sd
                    self.next += 1
                else:
                    q.db, q.stored, q.X0 = r["uid"], True, X0
                    q.prospects = sorted(pr + self._mine(q.prospects), key=lambda p: -p["t"])
                    q.mined = sorted(mi + self._mine(q.mined), key=lambda m: -m["t1"])
                q.sure = bool(r.get("sure", True))
            left = {r["uid"] for r in L}
            for i, q in list(self.rocks.items()):        # no longer on the server's map
                if q.db is not None and q.db not in left:
                    self._let_go(i, q)

    def _let_go(self, i, q):
        q.db, q.X0, q.stored, q.home, q.sure = None, None, False, None, True
        q.prospects, q.mined = self._mine(q.prospects), self._mine(q.mined)
        if q.seen == 0 and not q.prospects and not q.mined:
            del self.rocks[i]

    def _forget(self):
        """The server has changed its mind: this is not the place it took it for."""
        with self.lock:
            for i, q in list(self.rocks.items()):
                self._let_go(i, q)
        self.Q = self.site = self.match = self.have = None
        self.fitted = False

    def save(self, final=False):
        """Write the flight down for the server; it is sent from there if the direct way fails."""
        if self.link is None or self.t is None:
            return
        if final:
            self.ledger.retry(force=True)
        s = self.snapshot(final)
        if s is not None:
            self.link.keep(s)

    # ------------------------------------------------------------------ prospector limpets and mining: see mining.py
    def add_stand_in(self, X, radius, prospect, sd=300.0, shot=None, spot=None):
        """A prospected rock that could not be mapped: a rough position, replaced as soon as a real rock turns up there."""
        self.rocks[self.next] = Rock(X, radius, sd=sd, seen=self.t, born=self.t, prospects=[prospect], stand_in=True, shot=self.C if shot is None else shot, spot=spot)
        self.next += 1

    def _hand_over(self, i, q):
        """A prospected rock is not where it was mapped. Its distance was wrong then, not its direction: the rock in that line gets the result."""
        d = q.X - q.shot
        n = np.linalg.norm(d)
        best = None
        for j, o in self.rocks.items():
            if j == i or o.prospects or o.stand_in or o.gone or not o.solid:
                continue
            v = o.X - q.shot
            m = np.linalg.norm(v)
            off = np.linalg.norm(v / m - d / n) / max(o.radius / m, 0.01) + abs(np.log(o.radius / m * n / q.radius))
            if off < 0.8 and o.fits(q.spot) and (best is None or off < best[0]):
                best = off, j
        if best is None:
            return
        o = self.rocks[best[1]]
        o.prospects, o.mined, o.shot, o.db, o.spot = q.prospects, sorted(q.mined + o.mined, key=lambda m: -m["t1"]), q.shot, o.db or q.db, q.spot
        self.ledger.moved(i, best[1])
        del self.rocks[i]

    def _replace_stand_ins(self):
        for i, s in list(self.rocks.items()):
            if not s.stand_in:
                continue
            c = [(np.linalg.norm(q.X - s.X) - q.radius, j) for j, q in self.rocks.items() if not q.stand_in and q.solid and not q.prospects and q.fits(s.spot) and q.radius > max(DEBRIS, .35 * s.radius)
                 and (s.sd > 200 or np.linalg.norm(q.X - s.X) < 60 + .5 * s.radius + .5 * s.sd)]
            if s.shot is not None and s.sd > 200:        # only the line of the shot is known: the nearest rock on it
                d, L = (s.X - s.shot) / max(np.linalg.norm(s.X - s.shot), 1), []
                for _, j in c:
                    v = self.rocks[j].X - s.shot
                    n = np.linalg.norm(v)
                    if n < 6000 and np.linalg.norm(v / n - d) < 1.1 * self.rocks[j].radius / n:
                        L.append((n, j))
                c = [(0.0, min(L)[1])] if L else c
            if c and min(c)[0] < (250 if s.sd > 200 else 60 + 0.5 * s.radius):
                q = self.rocks[min(c)[1]]
                q.prospects, q.mined, q.shot, q.spot = s.prospects, s.mined, s.shot, s.spot
                q.db = q.db or s.db
                self.ledger.moved(i, min(c)[1])
                del self.rocks[i]

    def view(self, t=None, R=None):
        """Mapped rocks as seen now: list of (id, rock, u, v, radius px, distance m)."""
        if self.C is None or not self.rocks:
            return []
        t = self.t if t is None else t
        ids = list(self.rocks)
        v = (np.array([self.rocks[i].X for i in ids]) - (self.C + self.V * (t - self.t))) @ self.ringR(t, R)
        uv, front = project(v)
        n = np.linalg.norm(v, axis=1)
        return [(i, self.rocks[i], *uv[k], self.rocks[i].radius / n[k] * F, n[k]) for k, i in enumerate(ids)
                if front[k] and -200 < uv[k, 0] < W + 200 and -200 < uv[k, 1] < H + 200]
