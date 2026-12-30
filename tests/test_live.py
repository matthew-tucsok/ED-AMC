"""The two halves of the running program together: the capture side only sends pictures while the mapper says it is in a ring."""
import json
import multiprocessing as mp
import queue
import threading
import time
import conftest  # noqa: F401
import numpy as np
from multiprocessing import shared_memory
from app import worker
from app.tracker import Live


class Black:
    def grab(self):
        return time.time(), np.zeros((1010, 2048, 3), np.uint8)


def test_ring_entered_after_the_start(tmp_path):
    log = tmp_path / "Journal.2026-12-22T112509.01.log"
    say = lambda **e: log.open("a").write(json.dumps(dict(timestamp="2026-12-22T19:16:52Z", **e), separators=(",", ":")) + "\n")
    say(event="FSDJump", StarSystem="Test", SystemAddress=42, StarPos=[0, 0, 0])
    shm = shared_memory.SharedMemory(create=True, size=int(np.prod(worker.SHAPE)))
    ready, stop, (a, b) = mp.Value("d", 0.0), threading.Event(), mp.Pipe(False)
    th = threading.Thread(target=worker.main, args=(shm.name, ready, b, queue.Queue(), str(tmp_path), str(tmp_path), None, stop), daemon=True)
    live = Live(Black(), np.ndarray(worker.SHAPE, np.uint8, shm.buf), ready, a)
    th.start(); live.start()

    def wait(f, s):
        t = time.time()
        while time.time() - t < s and not f():
            time.sleep(.05)
        return f()
    try:
        assert wait(lambda: "waiting - drop" in live.state["status"], 20)
        for _ in range(2):                                       # in, out and in again
            say(event="SupercruiseExit", StarSystem="Test", SystemAddress=42, Body="Test 1 A Ring", BodyType="PlanetaryRing")
            assert wait(lambda: live.state["in_ring"] and live.state.get("ms", 0) > 0, 20), live.state
            say(event="SupercruiseEntry", StarSystem="Test", SystemAddress=42)
            assert wait(lambda: not live.state["in_ring"], 10)
    finally:
        stop.set(); live.stop.set(); th.join(10); live.join(2)
        live.buf = None; shm.close(); shm.unlink()


def test_night_vision_flag_reaches_the_mapper(tmp_path):
    """Flags as the game wrote them on 2026-12-22 with night vision off, and the same with bit 28 set."""
    from edmapper.journal import Journal
    J, f = Journal(tmp_path), tmp_path / "Status.json"
    assert J.night_vision() is None
    for flags, want in ((16842824, False), (16842824 | 1 << 28, True), (0, None)):
        f.write_text(json.dumps(dict(timestamp="2026-12-22T21:04:36Z", event="Status", Flags=flags)))
        assert J.night_vision() is want
    (tmp_path / "Journal.2026-12-22T112509.01.log").write_text(json.dumps(dict(timestamp="2026-12-22T19:16:52Z", event="Location", StarSystem="T", SystemAddress=4, StarPos=[0, 0, 0], Body="T 1 A Ring", BodyType="PlanetaryRing")) + "\n")
    M = worker.Mapper(str(tmp_path), str(tmp_path)); t = time.time()
    for k, (flags, want) in enumerate(((16842824, False), (0, False), (16842824 | 1 << 28, True))):       # a menu keeps the last answer
        f.write_text(json.dumps(dict(timestamp="2026-12-22T21:04:36Z", event="Status", Flags=flags)))
        M.follow(t + k)
        assert M.E.night is want and worker.publish(M.E, {})["night"] is want


def test_known_rocks_survive_flying_without_night_vision():
    """With night vision off every rock looks like empty sky: that must not count as the rock being gone."""
    from edmapper.camera import rays
    from edmapper.engine import Engine, Rock
    from edmapper.hud import BeaconObs
    from edmapper.rocks import DTYPE
    r = np.random.default_rng(1)
    st = np.c_[r.uniform(300, 1700, 60), r.uniform(20, 740, 60), np.full(60, 200.0)]
    gray, lab = np.full((505, 1024), 40, np.uint8), np.zeros((505, 1024), np.uint16)
    gone = {}
    for night in (False, True):
        E = Engine(None, "s", "r", "RES", 1.6e-4); E.target_ok, E.night = True, night
        for k in range(120):
            E.step(1000 + k * .1, None, (np.zeros(0, DTYPE), st, BeaconObs(1000.0, 500.0, 46.0, 900.0, 1.0, .9), gray, lab))
            if E.want_solve():
                E.map_now()
            if E.C is not None and not E.rocks:
                E.rocks[1] = Rock(E.C + 1500 * rays([[900.0, 300.0]])[0], 90.0, sd=10.0, solves=5, trust=1.0, stored=True, db="7")
        gone[night] = E.rocks[1].gone
    assert gone == {False: False, True: True}                       # the check itself works, and only then
