"""Ledger of what happened to which rock: prospector results, tonnes refined, cores cracked, manual marks.

The journal never says which asteroid an event belongs to, so it is worked out from where the ship was and pointed.
Measured on 938 real prospector results: one limpet in flight 90 % of the time, flight time 5-15 s (median 9 s);
refined ore follows the prospector by 26-123 s.
"""
import numpy as np
from .camera import F
from .journal import parse_prospect, stamp
from .names import key, mineral
from .solve import seen_from

LIMPET_SPEED = 200.0            # m/s, only used to choose between two limpets in flight and for unmapped rocks
FLIGHT = (1.5, 32.0)            # s
REACH, USUAL = 250.0, 110.0     # m/s from launch to result: more than any limpet did (40-206 on 24 rocks whose place was well known), and what they do on average
LATE = 15.0                     # s after the result in which the limpet may still show where it landed
SMALL = 45.0                    # m
WORK_RANGE = 900.0              # m from the surface: mining lasers reach 500 m, collectors make you hang back a little


class Ledger:
    def __init__(self, engine):
        self.e = engine
        self.launches, self.pending = [], []
        self.sent = []                        # the last launches, also those whose result is in
        self.landing, self.fired = [], -1e9       # results waiting for a look at the landed limpet; last launch
        self.unsure, self.away = [], []       # results placed by aim only (launch time, result); (t, ship, distance to the targeted limpet)
        self.near = []                        # (t, rock id, weight): rocks within working range, by how plausible each is
        self.stuck = False                    # the last limpet sits on its rock
        self.lost_tons = 0
        self.checks = []                      # how far off the map was where a limpet landed: (t, mapped distance, true one, error claimed)
        self.last = None                      # last thing that happened, for the status line

    # ------------------------------------------------------------------ events
    def event(self, ev, now=None):
        """Feed one journal event."""
        k = ev.get("event")
        if k == "LaunchDrone" and ev.get("Type") == "Prospector":
            self.launches.append(stamp(ev)); self.sent = self.sent[-9:] + [stamp(ev)]; self.fired, self.stuck = stamp(ev), False
            self.e.anchor = None                         # the panel shows the new limpet from now on
        elif k == "ProspectedAsteroid":
            self.landing.append(parse_prospect(ev)); self.fired, self.stuck = max(self.fired, stamp(ev)), True
            self.landed()
        elif k == "MiningRefined":
            self.refined(stamp(ev), ev.get("Type_Localised") or ev.get("Type", ""), ev.get("Type", ""))
        elif k == "AsteroidCracked":
            self.cracked(stamp(ev))

    def limpet_out(self, t):
        """Worth looking for a limpet marker?"""
        return t - self.fired < 60

    def landed(self, force=False):
        """The game targets the limpet: its marker and distance show the very spot on the rock. Best evidence there is."""
        e = self.e
        for r in self.landing[:]:
            if not force and e.limpets and e.t - r["t"] < 5 and r["t"] - 12 < e.limpets[-1][0]:
                continue                                 # give it time to settle: it may still be flying when the result comes in
            self.landing.remove(r)
            A = [a for a in e.limpets if r["t"] - 1.2 <= a[0] <= r["t"] + 9 and self._reached(r, a[1])]
            still = [a for a in A if a[0] > r["t"] - 0.3 and any(0.25 < abs(b[0] - a[0]) < 2.5 and np.linalg.norm(b[1] - a[1]) < 45 * abs(b[0] - a[0]) + 8 for b in A)]
            L = still[:1] or [a for a in A if a[0] < r["t"] + 2.5][-1:]
            if L:
                t, P, C, dist, d, on, S = L[0]
                if not still:                                    # last seen in flight: it went on a little
                    S = S + np.eye(3) * 60.0 ** 2
                e.anchor = (t, P, S)
                self._on_rock(r, P, C, dist, d, on, S)
                self.launches = [t for t in self.launches if r["t"] - t < 1]
            else:
                self.result(r)
        for u in self.unsure[:]:                         # the limpet is often targeted, or comes into view, a few seconds after the result
            t0, r = u
            A = [a for a in e.limpets if r["t"] - 0.3 <= a[0] <= r["t"] + LATE and self._reached(r, a[1])]
            if A and (A[-1][0] - A[0][0] > 0.4 or force):
                self.unsure.remove(u)
                self._take_back(r)
                t, P, C, dist, d, on, S = A[-1]
                e.anchor = (t, P, S)
                self._on_rock(r, P, C, dist, d, on, S)
            elif e.t - r["t"] > LATE or force:
                self.unsure.remove(u)
                self._by_distance(t0, r)

    def _reached(self, r, P):
        """Can the limpet of result r have come as far as P? If not, its distance on the panel was misread, or it is another one's."""
        L = [t for t in self.sent if FLIGHT[0] <= r["t"] - t + 1 and r["t"] - t <= FLIGHT[1]]
        C = self._shots(min(L)) if L else None
        return not C or np.linalg.norm(P - C[len(C) // 2][2]) < REACH * (r["t"] - min(L) + 1) + 300

    def _bring_near(self, q, t, r):
        """The ship pointed at rock q when it sent a limpet at time t, but the limpet cannot have come that far: the rock is nearer than the map says, and smaller. Only its direction was known."""
        L = self._shots(t)
        if not L:
            return
        C = L[len(L) // 2][2]
        v, T = q.X - C, r["t"] - t + 1
        n = np.linalg.norm(v)
        a = min(q.radius / max(n, 1), 0.9)               # as wide as it looks
        if n * (1 - a) <= REACH * T + 200:
            return
        far = float(np.clip(USUAL * T / (1 - a), 150, 600 / a))
        d = v / n; along = np.outer(d, d)
        with self.e.lock:
            q.radius *= far / n
            q.place(C + d * far, along * (.5 * far) ** 2 + (np.eye(3) - along) * (20 + .15 * a * far) ** 2)

    def _take_back(self, r):
        for i, q in list(self.e.rocks.items()):
            n = len(q.prospects)
            q.prospects = [p for p in q.prospects if abs(p["t"] - r["t"]) >= 0.5]
            if n and q.stand_in and not q.prospects and not q.mined and q.db is None:
                del self.e.rocks[i]
        self.pending = [p for p in self.pending if p[1] is not r]

    def _by_distance(self, t0, r):
        """The limpet was never on screen, but the panel told how far it was while the ship moved: does that fit the rock aimed at?"""
        A = [a for a in self.away if r["t"] + 0.3 <= a[0] <= r["t"] + LATE]
        L = self._shots(t0)
        if len(A) < 4 or not L:
            return
        C, r0 = np.array([a[1] for a in A]), np.array([a[2] for a in A])
        tt, R, C0 = L[len(L) // 2]
        miss = lambda P: float(np.median(np.abs(np.linalg.norm(P - C, axis=1) - r0)))
        old, best = None, None
        for i, q in self.e.rocks.items():
            if any(abs(p["t"] - r["t"]) < 0.5 for p in q.prospects):
                old = i
            if q.gone or q.stand_in or not q.visible:
                continue
            v = q.X - C0
            n = np.linalg.norm(v)
            off = np.arccos(np.clip(v @ self.e.ringR(tt, R)[:, 2] / n, -1, 1)) / np.arctan(q.radius / max(n, 1))
            m = miss(q.X - v / n * 0.85 * q.radius) / (25 + 0.3 * q.radius + min(q.sd, 100))
            if off < 2 and m < 2 and (best is None or m + off < best[0]):
                best = (m + off, i)
        if best is not None:
            if best[1] != old:
                self._take_back(r)
            return self._give(best[1], r, 0.95 - 0.2 * best[0])
        f = self.e.ringR(tt, R)[:, 2]                    # no mapped rock fits: remember the spot on the line of the shot that does
        s = np.arange(100, 4000, 20.0)
        k = np.array([miss(C0 + f * x) for x in s])
        if k.min() < 80:
            self._take_back(r)
            self.e.add_stand_in(C0 + f * (s[k.argmin()] + 60), 80.0, dict(r, confidence=0.4), sd=100.0 + k.min())

    def _on_rock(self, r, P, C, dist, d, on, S):
        """P: the landed limpet as seen from C. The rock it sits on covers that direction, and its centre lies a little deeper than the
        limpet. Only a rock for which both are true gets the result; if there is none, the spot itself is remembered."""
        e = self.e
        ids = [i for i, q in e.rocks.items() if q.visible and not q.gone and not q.stand_in]
        best, part = None, lambda ui, a, di: on is not None and di < 60 + 0.1 * dist and np.linalg.norm(ui - on[0]) + on[1] / F < 1.25 * a and on[1] / F < 0.8 * a      # only a piece of what the map knows, cut out by a strut or the glow
        if ids:
            u, n, side, deep = seen_from([e.rocks[i] for i in ids], C)
            for i, ui, ni, si, di in zip(ids, u, n, side, deep):
                a = min(e.rocks[i].radius / ni, 0.95)                  # as wide as it looks
                off = np.linalg.norm(ui - d) / (a + 0.015 + si / ni)
                size = a * dist / max(1 - 0.7 * a, 0.3)                # its radius if it is where the limpet is
                seen = on is not None and np.linalg.norm(ui - on[0]) < 0.6 * (a + 0.01) and abs(np.log(on[1] / F / a)) < 0.5      # this is the outline it is on
                miss = abs(ni - dist - 0.7 * size) / np.sqrt(di ** 2 + (0.35 * size + 25) ** 2 + (0.35 * dist if seen else 0.2 * ni) ** 2)      # rocks can be a fifth off however sure the map is: their spin fakes distances
                cost = miss + 0.5 * off
                if part(ui, a, di):
                    cost += 0.3
                elif on is not None:                                   # the outline the limpet was seen on should be this rock's
                    if di > 60 + 0.3 * dist and abs(np.log(on[1] / F / a)) > 0.5:
                        continue                                   # a vague entry that does not even look like it
                    cost += 0.5 * min(np.linalg.norm(ui - on[0]) / (a + 0.01), 1.5) + 0.5 * min(abs(np.log(on[1] / F / a)), 1.5)
                if off < 1.3 and miss < 2 and cost < 2.4 and (best is None or cost < best[0]):
                    best = (cost, i)
        if best is not None:
            q = e.rocks[best[1]]
            k = ids.index(best[1])
            far, a = n[k], min(q.radius / n[k], 0.95)
            # its distance was hardly known, or cannot be right: it gets the limpet's in any case
            vague = deep[k] > 60 + 0.3 * dist or abs(far - dist / max(1 - 0.7 * a, 0.3)) > 1.5 * np.hypot(deep[k], 25 + 0.35 * a * dist)
            if part(u[k], a, deep[k]):
                on = None
            fits = on is not None and 0.6 < on[1] / F * n[k] / q.radius < 1.7
            if vague and not fits:                                 # no outline of its own under the limpet: as large as the map says it looks
                on, fits = (u[k], F * a), True
            if fits:
                # the limpet sits on the near side, the outline gives direction and size: that fixes the rock's distance
                a = min(on[1] / F, 0.95)
                front = 0.8 * np.sqrt(max(1 - (np.linalg.norm(d - on[0]) / a) ** 2, 0.1))      # how far the limpet is in front of the centre, in radii
                depth = dist / max(1 - front * a, 0.4)
                X, s = C + on[0] * depth, 20 + 0.25 * a * depth
                flat = np.eye(3) - np.outer(on[0], on[0])
                I1 = np.outer(on[0], on[0]) / s ** 2 + flat / (20 + 0.15 * a * depth) ** 2
                with e.lock:
                    far = np.linalg.norm(q.X - C)
                    self.checks.append((r["t"], float(far), float(depth), q.sd))
                    I0 = np.linalg.inv(q.spread() + np.eye(3) * 15.0 ** 2)
                    if abs(far - depth) > 1.5 * np.hypot(s, 1 / np.sqrt(on[0] @ I0 @ on[0])):
                        I0 = np.eye(3) * 1e-7              # the distance was wrong, and nothing beats the limpet
                    q.place(np.linalg.solve(I0 + I1, I0 @ q.X + I1 @ X), np.linalg.inv(I0 + I1) + np.eye(3) * 5.0 ** 2)
                    q.radius *= float(np.linalg.norm(q.X - C) / far)       # it looks as big as before
            q.spot = P.copy()
            q.radius = max(q.radius, 0.75 * float(min(np.linalg.norm(q.X - P), 400)))      # the limpet sits on its surface
            return self._give(best[1], r, 0.98 - 0.12 * best[0])
        if on is not None:                               # not mapped yet, but its outline around the limpet gives centre and size
            dc, px = on
            a = px / F
            depth = dist / max(1 - 0.7 * a, 0.4)
            X, R = C + dc * depth, float(np.clip(a * depth, 10, 600))
        else:
            X, R = P + d * 70, 80.0
        same = [i for i, q in e.rocks.items() if q.stand_in and np.linalg.norm(q.X - X) < 60 + 0.6 * R]
        if same:
            return self._give(same[0], r, 0.8)
        e.add_stand_in(X, R, dict(r, confidence=0.8), sd=70.0 + np.sqrt(np.trace(S) / 3), spot=P.copy())
        self.last = (r["t"], "prospected", None)

    def result(self, r):
        L = [t for t in self.launches if FLIGHT[0] <= r["t"] - t + 1 and r["t"] - t <= FLIGHT[1]]
        self.launches = [t for t in self.launches if r["t"] - t <= FLIGHT[1]]
        best = None
        for t in L:                                              # usually one
            hit = self.aimed(t, r["t"] - t)
            if hit is None:
                continue
            i, conf, dist = hit
            off = abs((r["t"] - t) - (dist / LIMPET_SPEED + 1.5)) if len(L) > 1 else 0
            s = conf - 0.08 * off
            if best is None or s > best[0]:
                best = (s, t, i, conf)
        self.unsure.append((best[1] if best else L[0] if L else r["t"] - 9.0, r))
        if best is None:
            t = L[0] if L else r["t"] - 9.0
            self.pending.append((t, r))
        else:
            t = best[1]
            self._bring_near(self.e.rocks[best[2]], t, r)
            self._give(best[2], r, best[3])
        if t in self.launches:
            self.launches.remove(t)

    def retry(self, force=False):
        """After each map update: results whose rock was not mapped yet get another chance, then a stand-in rock."""
        self.landed(force)
        for p in self.pending[:]:
            t, r = p
            hit = self.aimed(t, r["t"] - t)
            if hit is not None:
                self._bring_near(self.e.rocks[hit[0]], t, r)
                self._give(hit[0], r, hit[1])
            elif force or self.e.t - r["t"] > 12:
                if not self._stand_in(t, r) and self.e.t - r["t"] < 60 and not force:
                    continue
            else:
                continue
            self.pending.remove(p)

    def _give(self, i, r, conf):
        q = self.e.rocks[i]
        if not any(abs(p["t"] - r["t"]) < 0.5 for p in q.prospects):
            q.prospects.insert(0, dict(r, confidence=round(float(conf), 2)))
        L = self._shots(r["t"])
        q.shot = L[0][2] if L else self.e.C
        self.last = (r["t"], "prospected", i)

    def _shots(self, t):
        return [p for p in self.e.pose_log if t - 0.6 <= p[0] <= t + 1.4 and p[2] is not None]

    def aimed(self, t, flight=20.0):
        """(rock id, confidence, distance) the ship pointed at when the limpet left, or None. flight: how long it flew."""
        L = self._shots(t)
        ids = [i for i, q in self.e.rocks.items() if q.visible and not q.gone]
        if not L or not ids:
            return None
        X, rad = np.array([self.e.rocks[i].X for i in ids]), np.array([self.e.rocks[i].radius for i in ids])
        score = np.zeros(len(ids))
        dist = np.linalg.norm(X - L[len(L) // 2][2], axis=1) - rad
        for tt, R, C in L:
            v = X - C
            n = np.linalg.norm(v, axis=1)
            f = self.e.ringR(tt, R)[:, 2]
            off = np.arccos(np.clip(v @ f / n, -1, 1)) / np.arctan(rad / np.maximum(n, 1))      # in units of the rock's own radius
            score += np.clip(1.6 - off, 0, 1) / len(L)
        C = L[len(L) // 2][2]                                    # too far for the limpet, unless its distance is hardly known
        d = (X - C) / np.maximum(np.linalg.norm(X - C, axis=1), 1)[:, None]
        deep = np.sqrt([x @ self.e.rocks[i].spread() @ x for x, i in zip(d, ids)])
        score *= dist - 2 * deep < REACH * (flight + 1) + 200
        if score.max() < 0.25:
            return None
        c = np.flatnonzero(score > 0.5 * score.max())
        c = c[rad[c] > SMALL] if (rad[c] > SMALL).any() else c   # what is smaller is mostly a piece of a rock
        i = c[dist[c].argmin()]                                  # the nearest rock along the shot stops the limpet
        return ids[i], float(score[i]), float(max(dist[i], 0))

    def _stand_in(self, t, r):
        """The rock itself was never mapped: remember the spot from the shot direction and the flight time."""
        L = self._shots(t)
        if not L:
            return False
        tt, R, C = L[len(L) // 2]
        d = float(np.clip((r["t"] - t) * LIMPET_SPEED, 300, 4000))
        self.e.add_stand_in(C + self.e.ringR(tt, R)[:, 2] * (d + 60), 60.0, dict(r, confidence=0.2), shot=C)
        self.last = (r["t"], "prospected", None)
        return True

    def moved(self, i, k):
        """Rock i goes by the number k from now on."""
        self.near = [(t, k if j == i else j, w) for t, j, w in self.near]
        if self.last is not None and self.last[2] == i:
            self.last = (*self.last[:2], k)

    # ------------------------------------------------------------------ mining
    def watch(self, t):
        """Called at every keyframe: which rock is the ship working on right now?"""
        e = self.e
        if e.to_limpet is not None and e.C is not None:
            self.away = [a for a in self.away if t - a[0] < 60] + [(t, e.C.copy(), e.to_limpet[0])]
        self.landed()
        ids = [i for i, q in e.rocks.items() if (q.sd < 150 + 0.5 * q.radius or q.prospects) and not q.gone]
        if e.C is None or not ids:
            return
        X, rad = np.array([e.rocks[i].X for i in ids]), np.array([e.rocks[i].radius for i in ids])
        v = X - e.C
        n = np.linalg.norm(v, axis=1)
        gap = n - rad
        off = np.arccos(np.clip(v @ e.ringR(t)[:, 2] / n, -1, 1)) / np.arctan(rad / np.maximum(n, 1))
        w = np.where(gap < WORK_RANGE, np.clip(1.8 - off, 0, 1) + 0.15, 0) * np.where([bool(e.rocks[i].prospects) for i in ids], 1.0, 0.5)
        for j in np.argsort(-w)[:4]:
            if w[j] > 0:
                self.near.append((t, ids[j], float(w[j])))
        self.near = [q for q in self.near if t - q[0] < 240]

    def _worked(self, t, material=None):
        """Rock most plausibly behind something refined at time t (ore takes a while from laser to refinery)."""
        s = {}
        for tt, i, w in self.near:
            if i in self.e.rocks and 0 <= t - tt < 150:
                s[i] = s.get(i, 0) + w * np.exp(-(t - tt) / 60)
        if not s:
            return None
        if material:
            m = [i for i in s if any(material in {mineral(k) for k in p["materials"]} for p in self.e.rocks[i].prospects[:1])]
            s = {i: s[i] for i in m} or {i: v for i, v in s.items() if not self.e.rocks[i].prospects}
        return max(s, key=s.get) if s else None

    def refined(self, t, name, raw=""):
        name = mineral(raw or name, name)
        i = self._worked(t, name)
        if i is None:
            self.lost_tons += 1
            return
        self._mark(i, t, "laser", 1, name)

    def cracked(self, t):
        e = self.e
        c = [i for i, q in e.rocks.items() if any(p["core"] for p in q.prospects)]
        if e.C is None:
            return
        c = c or list(e.rocks)
        d = {i: np.linalg.norm(e.rocks[i].X - e.C) - e.rocks[i].radius for i in c}
        i = min(d, key=d.get) if d else None
        if i is not None and d[i] < 3000:
            self._mark(i, t, "core", 0)

    def _mark(self, i, t, kind, tons, what=None):
        m = self.e.rocks[i].mined
        if m and m[0]["kind"] == kind and t - m[0]["t1"] < 1800:
            m[0]["t1"], m[0]["tons"] = max(t, m[0]["t1"]), m[0]["tons"] + tons
        else:
            m.insert(0, dict(t0=t, t1=t, kind=kind, tons=tons))
        if what:                                         # by mineral: many let their limpets ignore some, so the sum does not tell what the rock had
            w = m[0].setdefault("what", {}); w[what] = w.get(what, 0) + tons
        self.last = (t, "mined", i)

    def toggle(self, i, t):
        """Manual override from the hotkey: mined <-> not mined."""
        q = self.e.rocks[i]
        if q.state(t)[0] == "mined":
            q.mined.insert(0, dict(t0=t, t1=t, kind="clear", tons=0))
        else:
            q.mined.insert(0, dict(t0=t, t1=t, kind="manual", tons=0))

    def in_crosshair(self):
        """Rock the nose points at now, or None."""
        h = self.aimed(self.e.t - 0.4) if self.e.t is not None else None
        return None if h is None else h[0]
