"""The mapping process: takes frames from shared memory, follows the journal, talks to the map server, publishes what the overlay needs.
Runs apart from the user interface so that neither can make the other stutter."""
import multiprocessing
import os
import queue
import threading
import time
import traceback
from multiprocessing import shared_memory
import numpy as np

SHAPE = (1010, 2048, 3)


def publish(E, extra):
    """Compact picture of the engine for the overlay."""
    s = dict(extra)
    if E is None:
        return s
    from edmapper.engine import BIGGEST, DEBRIS
    now = E.t or time.time()
    s.update(night=E.night, status=E.status, att=E.att_source, t=E.t, t0=E.t0, w=E.w, R=E.R, C=E.C, V=E.V, sd=float(getattr(E, "vague", 1e4)), site=E.label or E.site_name, new=E.lone is not None, body=E.body,
             recognised=E.Q is not None and getattr(E, "match", None) is not None, place=E.site, Q=E.Q, dR=E.star.dR, target=E.other_target > 10,
             server=None if E.link is None else E.link.note, turn=E.motion.B if E.motion is not None and E.motion.good else None)
    names = {}
    if E.Q is None and E.lone is not None:                # a new place: enough to show a route through our own finds
        s.update(place=E.lone["site"], Q=E.lone["Q"]); names = E.lone["names"]
    q = (E.star.hits >= 4) & (E.star.hits / np.maximum(E.star.seen, 1) > 0.3)
    s["cat"] = E.star.cat[q]
    rk = []
    for i, r in E.rocks.items():
        if not (r.visible or r.prospects or r.mined) or r.gone:
            continue
        if not (r.prospects or r.mined or r.stored) and (not DEBRIS <= r.radius <= BIGGEST or r.sd > (600 if now - r.seen < 5 else 300)):
            continue                                     # fragments, and rocks at a guessed distance: they would not stay on their marks
        st, age = r.state(now)
        m = r.mined[0] if r.mined else None
        rk.append((i, r.X, r.radius, st, age, r.prospects[0] if r.prospects else None, 0 if m is None else m["tons"], r.stand_in, r.visible, r.stored, r.sure, r.db or names.get(i)))
    s["rocks"] = rk
    return s


def believed(E):
    """One line of what the mapper makes of a picture: time, attitude source, stars matched, uncertainty, position, attitude, recognised, rocks, status."""
    n = lambda a: " ".join(f"{x:.5g}" for x in np.ravel(a))
    return (f"{E.t:.3f} {E.att_source} {E.star.inliers} {float(getattr(E, 'vague', 1e4)):.1f} {n(np.full(3, np.nan) if E.C is None else E.C)} {n(np.full((3, 3), np.nan) if E.R is None else E.R)}"
            f" {int(E.Q is not None and E.match is not None)} {len(E.rocks)} {E.status.replace(' ', '_')}\n")


class Mapper:
    def __init__(self, folder, journal_folder=None, fixed=None, link=None):
        """folder: where settings and logs live; link: the line to the map server (link.Link) or None."""
        from edmapper.engine import Engine
        from edmapper.journal import Journal
        from edmapper.motion import Motion
        self.Engine, self.link = Engine, link
        self.journal = Journal(journal_folder) if journal_folder else Journal()
        self.folder = str(folder)
        self.fixed = fixed                       # (system, body, site) when replaying a recording without a journal
        self.E, self.place, self.jt = None, None, 0.0
        self.motion = None
        if fixed is None:                        # a recording has no controls to go with it
            self.motion = Motion(); self.motion.start()
        self.solving = self.aligning = None      # (thread, engine, problem, result box): ship path and rocks; recognising the place
        self.saved = self.first = 0.0
        self.log = []

    # ------------------------------------------------------------------ where are we
    def follow(self, now):
        if now - self.jt < 0.5:
            return
        self.jt = now
        ev = self.journal.poll()
        J = self.journal
        place = self.fixed or ((J.key, J.body) if J.in_ring and J.body else None)
        if place and not self.fixed:
            place = (*place, None)
        if (place and place[:2]) != (self.place and self.place[:2]) or any(e.get("event") in ("SupercruiseEntry", "FSDJump", "Shutdown", "Died") for e in ev if self.first):
            self.leave()
            if place:
                self.enter(place)
        self.place = place
        if self.E is not None and not self.E.site_name.strip("?") and not self.fixed:
            self.E.site_name = self.place_name()
        if self.E is not None and not self.fixed:
            n, fit = J.target()
            self.E.target_ok = None if n is None else bool(fit) and n == self.E.site_name
        if self.E is not None and not self.fixed:
            on = J.night_vision()
            self.E.night = self.E.night if on is None else on      # unknown for a moment (file being written): as before
        for e in ev:
            if self.E is not None and self.first and self.E.t is not None:
                self.E.ledger.event(e)
        self.first = 1.0

    def place_name(self):
        n, fit = self.journal.target()
        return n if fit else "?"

    def enter(self, place):
        system, body, site = place
        J = self.journal
        rate = None if self.fixed and not J.body else J.ring_spin_rate(body)
        kind, reserve = J.ring_info(body) if not self.fixed else (None, None)
        self.E = self.Engine(self.link, system, body, site or self.place_name(), rate, dict(system_name=J.system if not self.fixed else system, pos=J.pos, kind=kind, reserve=reserve))
        if self.link is not None:
            self.link.current = self.E.visit
        self.E.motion = self.motion
        if self.motion is not None:
            self.motion.use(self.journal.ship, self.folder)
        self.saved = time.time()

    def leave(self):
        if self.E is not None:
            self.finish_solve(wait=True)
            self.save(final=True)
            if self.motion is not None:
                self.motion.save(self.folder)
        self.E = None
        if self.link is not None:                    # what was just written down may go out now
            self.link.current = None

    def save(self, final=False):
        try:
            self.E.save(final=final)
        except Exception:
            self.log.append(traceback.format_exc())
        self.saved = time.time()

    # ------------------------------------------------------------------ mapping
    def frame(self, t, img):
        E = self.E
        if E is None:
            return
        E.step(t, img)
        self.finish_solve()
        if E.give_up:                                # keep what we have and begin a new piece; the server joins them
            self.leave(); self.enter(self.place)
            self.E.go_on_from(E)
            return
        if self.solving is None and E.want_solve():
            p = E.problem()
            if p is not None:
                self.solving = self.start(E, p, E.run)
        if self.aligning is None:                    # takes seconds, so it runs beside the other
            a = E.align_problem()
            if a is not None:
                self.aligning = self.start(E, a, E.align_run)
        if time.time() - self.saved > 20 and self.solving is None:
            self.save()

    @staticmethod
    def start(E, p, work):
        box = {}

        def go():
            try:
                box["done"] = work(p)
            except Exception:
                box["error"] = traceback.format_exc()
        th = threading.Thread(target=go, daemon=True)
        th.start()
        return th, E, p, box

    def finish_solve(self, wait=False):
        for name, use in (("solving", "absorb"), ("aligning", "align_absorb")):
            if getattr(self, name) is None:
                continue
            th, E, p, box = getattr(self, name)
            if wait:
                th.join(5)
            if th.is_alive():
                continue
            setattr(self, name, None)
            if "error" in box:
                self.log.append(box["error"])
            elif E is self.E and "done" in box:
                getattr(E, use)(p, box["done"])

    def command(self, c):
        """('mined', rock id or None) from the hotkey; None means whatever the nose points at."""
        E = self.E
        if E is None or E.t is None:
            return
        if c[0] == "mined":
            i = c[1] if c[1] is not None else E.ledger.in_crosshair()
            if i in E.rocks:
                E.ledger.toggle(i, E.t)


def main(shm_name, ready, conn, cmds, folder, journal_folder, fixed, stop, server=None):
    """Process entry. server: (address, invitation) or None. `ready` is a semaphore-like Value: 0 = worker wants a frame, >0 = time stamp of the frame in shared memory."""
    import cv2
    cv2.setNumThreads(2)
    try:                                             # stay out of the game's way
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except (AttributeError, OSError):
        pass
    parent = multiprocessing.parent_process()
    shm = shared_memory.SharedMemory(name=shm_name)
    buf = np.ndarray(SHAPE, np.uint8, shm.buf)
    link = None
    if server is not None:
        from edmapper.link import Link
        link = Link(server[0], folder, server[1]).start()
    M = Mapper(folder, journal_folder, fixed, link)
    from edmapper import warm
    threading.Thread(target=warm.up, daemon=True).start()          # the very first start compiles for half a minute: not in the middle of a flight
    cost, n = 0.0, 0
    diary = None
    if fixed is None:                                # what was believed when, to be laid beside a recording; the last ten are kept
        d = str(folder)
        for f in sorted(f for f in os.listdir(d) if f.startswith("flight_") and f.endswith(".log"))[:-9]:
            os.remove(os.path.join(d, f))
        diary = open(os.path.join(d, time.strftime("flight_%Y-%m-%d_%H%M%S.log")), "w", encoding="utf-8")
    logf = os.path.join(str(folder), "mapper.log")
    try:
        while not stop.is_set() and (parent is None or parent.is_alive()):       # the window process may have died
            now = time.time()
            try:
                M.follow(now)
                while True:
                    M.command(cmds.get_nowait())
            except queue.Empty:
                pass
            except Exception:
                M.log.append(traceback.format_exc())
            t = ready.value
            if t > 0 and M.E is not None:
                img = buf.copy()
                ready.value = 0.0
                t1 = time.perf_counter()
                try:
                    M.frame(t, img)
                    if diary and M.E is not None and M.E.t is not None:
                        diary.write(believed(M.E))
                        if n % 20 == 0:
                            diary.flush()
                except Exception:
                    M.log.append(traceback.format_exc())
                cost = 0.9 * cost + 0.1 * (time.perf_counter() - t1) if n else time.perf_counter() - t1
                n += 1
                conn.send(publish(M.E, dict(ms=cost * 1000, in_ring=True, errors=len(M.log))))
            else:
                if M.E is None:
                    ready.value = 0.0
                    if int(now * 2) != int((now - .02) * 2):
                        conn.send(dict(status="waiting - drop into a ring to start mapping", in_ring=False, rocks=[], ms=0, errors=len(M.log)))
                elif M.E.t is None and int(now * 5) != int((now - .005) * 5):
                    conn.send(publish(M.E, dict(ms=0, in_ring=True, errors=len(M.log))))       # pictures are only sent once we say we are in a ring
                time.sleep(0.005 if M.E is not None else 0.02)
            if M.log:
                with open(logf, "a", encoding="utf-8") as f:
                    f.write("\n".join(f"{time.strftime('%F %T')} {x}" for x in M.log[-5:]) + "\n")
                M.log.clear()
    except (BrokenPipeError, EOFError, KeyboardInterrupt):
        pass
    finally:
        M.leave()
        if link is not None:
            link.stop.set()
            try:
                link.flush()                         # else it goes out at the next start
            except Exception:
                pass
        if diary:
            diary.close()
        shm.close()
