"""What website and game share: the list of minerals and the route, and how the route is shown and followed."""
import conftest  # noqa: F401
import json
import threading
import time
import numpy as np
import pytest
from test_app import live_with, qt, rock  # noqa: F401
from PySide6.QtGui import QImage, QPainter
from app import config, draw
from app.desk import Desk
from edmapper.camera import project
from edmapper.link import Locked, Offline, Old, Refused, Shut


class Server:
    """The map server's part of it."""
    def __init__(self, wanted=None, route=None):
        self.d, self.calls, self.away = dict(wanted=wanted, route=route), [], False

    def desk(self, **c):
        if self.away:
            raise Offline("away")
        self.calls.append(c); self.d.update(json.loads(json.dumps(c))); return json.loads(json.dumps(self.d))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOME", tmp_path); return tmp_path


def route(P, i="r1", site="s"):
    return dict(id=i, t=0.0, site=site, name="RES", stops=[dict(uid=u, X=list(map(float, X)), r=80.0) for u, X in P])


def flying(rocks=(), C=(0, 0, 0), Q=np.eye(3)):
    L = live_with(list(rocks), C=np.array(C, float)); L.state.update(place="s", Q=Q, sd=5.0); return L


def cfg(**k):
    return dict(json.loads(json.dumps(config.DEFAULT)), **k)


def test_whoever_changed_the_list_last_is_right(home):
    S, said = Server(), []; c = cfg(wanted={"Gold": 20.0}); d = Desk(S, c, flying(), said.append)
    d.ask(); assert c["wanted_new"]                                                         # nothing there yet: ours goes up
    d.ask(); assert S.d["wanted"] == {"Gold": 20.0} and not c["wanted_new"] and not said
    S.d["wanted"] = {"LowTemperatureDiamond": 5}; d.ask(); assert c["wanted"] == {"Low Temperature Diamonds": 5.0} and len(said) == 1
    assert json.loads((home / "config.json").read_text())["wanted"] == c["wanted"]
    S.away = True; d.look_for({"Osmium": 40.0}); S.d["wanted"] = {"Gold": 1.0}
    with pytest.raises(Offline):
        d.ask()
    assert c["wanted"] == {"Osmium": 40.0}; S.away = False; d.ask(); assert S.d["wanted"] == c["wanted"] == {"Osmium": 40.0} and not c["wanted_new"]

    def slow(**k):                                                                          # changed again while the answer is on its way
        r = Server.desk(S, **k); d.look_for({"Osmium": 50.0}); return r
    S.desk = slow; d.look_for({"Osmium": 45.0}); d.ask(); assert c["wanted"] == {"Osmium": 50.0} and c["wanted_new"]
    d = Desk(None, c, flying()); d.look_for({"Gold": 3.0}); assert not c["wanted_new"]; d.run()      # without sharing it ends by itself


def test_it_asks_by_itself_and_survives_a_server_that_is_away(home):
    S = Server({"Gold": 7.0}); S.away = True; c = cfg(); d = Desk(S, c, flying()); d.start(); time.sleep(.1)
    S.away = False; d.wake.set(); t = time.time()
    while c["wanted"] != {"Gold": 7.0} and time.time() - t < 3:
        time.sleep(.01)
    assert c["wanted"] == {"Gold": 7.0}; d.close(); d.join(2); assert not d.is_alive()


def until(f):
    t = time.time()
    while not f() and time.time() - t < 3:
        time.sleep(.005)
    return f()


def test_the_overlay_opens_once_the_server_lets_us_in(qt, home):  # noqa: F811
    from app.overlay import Overlay
    S, L = Server({"Gold": 7.0}), flying([rock(1, (0, 0, 1500), mats={"Platinum": 40.0})]); c = cfg(); say = {}; ask = S.desk

    def desk(**k):
        if say.get("e"):
            raise say["e"]
        return ask(**k)
    S.desk = desk; d = Desk(S, c, L)

    def shown():
        ov = Overlay.__new__(Overlay); ov.live, ov.cfg, ov.note, ov.width, ov.height, ov.desk = L, c, ("", 0), lambda: 2048, lambda: 1152, d
        q = QImage(2048, 1152, QImage.Format_ARGB32); q.fill(0); p = QPainter(q); ov.paint(p, time.time()); p.end()
        a = np.frombuffer(q.constBits(), np.uint8).reshape(1152, 2048, 4)[..., 3] > 0; assert a[:80, :400].any(); a = a.copy(); a[:120, :600] = False; return a.any()      # beyond the panel

    def now(e, f):
        say["e"] = e; d.wake.set(); assert until(f), e
    assert not d.open and not shown()
    say["e"] = Offline("[Errno 11001] getaddrinfo failed"); d.start(); assert until(lambda: "does not answer" in d.why) and not d.open and not d.shut and not shown()
    now(Locked(403), lambda: "locked" in d.why); assert not d.open
    now(None, lambda: d.open); assert shown()
    for e in (Offline("away"), Locked(302)):                                                # away for a while: nothing changes for the player
        now(e, lambda: d.why); time.sleep(.02); assert d.open and shown()
    now(None, lambda: not d.why); now(Refused("bad list"), lambda: not d.wake.is_set()); time.sleep(.02); assert d.open and not d.old
    now(Old(), lambda: d.old); time.sleep(.02); assert d.open and shown()                    # not in the middle of a flight
    L.state["in_ring"] = False; now(Old(), lambda: not d.open); assert "update needed" in d.why and not shown()
    L.state["in_ring"] = True; now(Offline("away"), lambda: not d.shut); assert not d.open    # an outage does not let anybody in
    now(None, lambda: d.open and not d.old); L.state["in_ring"] = False; now(Shut("this account is blocked"), lambda: not d.open); assert d.why == "this account is blocked" and not d.old
    d.close(); assert Desk(None, c, L).open                                                 # a replay


def test_nothing_starts_without_agreeing(qt, home, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QMessageBox
    from app.main import agree
    texts = []

    def press(n):
        def ex(m):
            texts.append(m.informativeText()); m.chosen = next(b for b in m.buttons() if b.text() == n)
        monkeypatch.setattr(QMessageBox, "exec", ex); monkeypatch.setattr(QMessageBox, "clickedButton", lambda m: m.chosen)
    press("Quit"); assert agree(cfg()) is False and config.load()["share"] is None
    press("Agree and continue"); assert agree(cfg()) is True and config.load()["share"] is True
    assert "https://ed-amc.bytedock.net/privacy" in texts[0] and "https://ed-amc.bytedock.net/terms" in texts[0]
    agree(cfg(), "https://x'><b>"); assert "<b>:" not in texts[-1] and "x&#x27;&gt;" in texts[-1]


def test_a_route_is_followed_stop_by_stop(home):
    P = [("a" * 32, (0, 0, 3000)), ("b" * 32, (3000, 0, 3000)), ("c" * 32, (3000, 0, 9000))]
    S, said = Server({"Gold": 1.0}, route(P)), []; L = flying(); c = cfg(); d = Desk(S, c, L, said.append); d.ask()
    assert d.now() == dict(stops=S.d["route"]["stops"], k=0) and "3 rocks" in said[-1] and "rock 1 of 3" in d.lines()[0][0]
    at = lambda gap: d.follow(np.array([0, 0, gap + 80.0, 80.0]))
    at(1500); at(600); at(2000); assert d.k == 0                                            # flown past too far away
    at(400); at(800); assert d.k == 0; at(1100); assert d.k == 1                            # been there and gone on
    at(2000); assert d.k == 1
    d.ask(); assert d.k == 1                                                                # the same route again
    d = Desk(S, c, L); d.ask(); assert d.k == 1                                             # and after a restart
    d.go(d.k - 1); assert d.k == 0; d.go(-5); assert d.k == 0; d.go(3); assert d.now() is None and d.lines() == []; d.go(d.k - 1); assert d.now()["k"] == 2
    for k, v in (("place", "other"), ("Q", None), ("in_ring", False)):
        L.state[k], old = v, L.state[k]; assert d.now() is None, k; L.state[k] = old
    L.state["place"] = "other"; assert "another place" in d.lines()[0][0]; L.state["place"] = None; assert "waiting" in d.lines()[0][0]; L.state["place"] = "s"
    c["route"] = False; assert d.now() is None and d.lines() == []; c["route"] = True
    S.d["route"] = route(P, "r2"); d.ask(); assert d.k == 0
    S.d["route"] = None; d.ask(); assert d.now() is None; d.go(1)


def picture(L, r, c=None):
    q = QImage(2048, 1152, QImage.Format_ARGB32); q.fill(0); p = QPainter(q); first = draw.path(p, r, L, c or cfg(), time.time(), (2048, 1152)); p.end()
    a = np.frombuffer(q.constBits(), np.uint8).reshape(1152, 2048, 4).astype(int)
    return first, (a[..., 2] > 200) & (a[..., 1] > 140) & (a[..., 1] < 200) & (a[..., 0] < 110) & (a[..., 3] > 235)        # full orange: the next stop only


def test_the_next_stop_is_ringed_where_the_rock_is(qt):  # noqa: F811
    a, b = np.radians(20), np.radians(-35); Q = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    X, C = np.array([700.0, -250, 2500]), np.array([300.0, 40, 100])
    r = dict(stops=[dict(uid="a" * 32, X=(Q @ X).tolist(), r=80.0), dict(uid="b" * 32, X=(Q @ np.array([0, 0, 9000.0])).tolist(), r=60.0)], k=0)
    for rocks in ([], [(*rock(1, X, mats={"Platinum": 40.0}), True, "a" * 32)]):          # by its place, and by its number on the map
        L = flying(rocks, C, Q); f, g = picture(L, r); assert np.allclose(f[:3], X - C, atol=1) and abs(f[3] - 80) < 1e-6
        u, v = project((X - C)[None])[0][0]; y, x = np.nonzero(g[int(v) - 70:int(v) + 71, int(u) - 70:int(u) + 71])
        e = np.hypot(x - 70, y - 70); assert np.sum(abs(e - max(1.25 * 80 / np.linalg.norm(X - C) * draw.F, 24)) < 3) > 150
    L = flying([(*rock(1, X + 50, mats={"Platinum": 40.0}), True, "a" * 32)], C, Q); assert np.allclose(picture(L, r)[0][:3], X + 50 - C, atol=1)      # the map knows better by now
    L.state["sd"] = 400.0; assert picture(L, r)[0] is None


def test_a_stop_out_of_view_gets_an_arrow_to_its_side(qt):  # noqa: F811
    for X, side in (((3000, 0, -200), 1), ((-3000, 0, -200), -1), ((-3000, 0, 100), -1), ((50, 0, -4000), 1)):
        f, g = picture(flying(), dict(stops=[dict(uid="a" * 32, X=X, r=80.0)], k=0)); x = np.nonzero(g)[1]
        assert len(x) > 200 and np.sign(x.mean() - 1024) == side and abs(x.mean() - 1024) < 420, X


def test_the_whole_overlay_paints_a_route(qt, home):  # noqa: F811
    from app.overlay import Overlay
    P = [(c * 32, X) for c, X in zip("abcdef", ((0, 0, 300), (900, 0, 3000), (0, 0, -3000), (0, 0, 5), (-2000, 100, 100), (0, 0, 9000)))]
    c = cfg(); L = flying([rock(1, (0, 0, 1500), mats={"Platinum": 40.0})]); ov = Overlay.__new__(Overlay); ov.live, ov.cfg, ov.note, ov.width, ov.height = L, c, ("", 0), lambda: 2048, lambda: 1152
    d = ov.desk = Desk(Server({}, route(P)), c, L); d.ask(); q = QImage(2048, 1152, QImage.Format_ARGB32)
    for k in range(7):
        d.go(k); p = QPainter(q); ov.paint(p, time.time()); p.end()
    for C in np.random.default_rng(0).normal(size=(40, 3)) * 3000:
        L.state["C"] = C; d.go(0); p = QPainter(q); ov.paint(p, time.time()); p.end()
    d.go(0); d.there = True; L.state["C"] = np.array([0, 0, -5000.0]); L.head.t = time.time(); p = QPainter(q); ov.paint(p, time.time()); p.end(); assert d.k == 1


def test_the_window_for_minerals(qt):  # noqa: F811
    from app.wanted import START, Wanted
    out = []; w = Wanted(cfg(), out.append, True); assert set(w.spin) == {"Platinum", "Osmium"} and w.more.findData("Platinum") == -1
    w.more.activated.emit(w.more.findData("Gold")); assert w.want["Gold"] == START; w.spin["Gold"].setValue(12.5); w.drop("Osmium"); assert w.more.findData("Osmium") > 0
    w.keep.click(); assert out == [{"Platinum": 30.0, "Gold": 12.5}]
    w = Wanted(cfg(wanted={}), out.append, False); w.keep.click(); assert out[-1] == {}


def test_tons_are_counted_by_mineral():
    """Limpets may ignore a mineral, so the sum alone does not tell what a rock had."""
    from edmapper.mining import Ledger
    r = type("R", (), dict(prospects=[dict(materials={"LowTemperatureDiamond": 20.0, "Gold": 5.0})], mined=[]))()
    m = Ledger.__new__(Ledger); m.e = type("E", (), dict(rocks={1: r})); m.near, m.lost_tons, m.last = [(95.0, 1, 1.0)], 0, None
    for n in ("Low Temperature Diamonds", "Gold", "Low Temperature Diamonds"):
        m.refined(100.0, n, {"Low Temperature Diamonds": "$LowTemperatureDiamond_Name;"}.get(n, n))
    assert r.mined[0]["tons"] == 3 and r.mined[0]["what"] == {"Low Temperature Diamonds": 2, "Gold": 1}


def test_the_ship_is_told_only_while_the_map_page_is_open(home, monkeypatch):
    import app.desk
    monkeypatch.setattr(app.desk, "TELL", .02)
    turn = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
    S, L, told = Server({"Gold": 7.0}), flying(C=(100, 20, 3), Q=turn), []; open_ = {"n": 0}
    ask = S.desk; S.desk = lambda **k: dict(ask(**k), **({"watched": True} if open_["n"] else {}))

    def here(site, X, to):
        told.append((site, X, to)); open_["n"] -= 1; return open_["n"] > 0
    S.here = here; d = Desk(S, cfg(wanted={"Gold": 7.0}), L); d.start()
    assert until(lambda: d.open); time.sleep(.1); assert not told
    open_["n"] = 3; d.wake.set(); assert until(lambda: len(told) == 3); time.sleep(.1); assert len(told) == 3 and not d.watched
    site, X, to = told[0]; assert site == "s" and np.allclose(X, turn @ [100, 20, 3], atol=.1) and abs(np.linalg.norm(to) - 1) < 1e-3
    q = np.array([400.0, 50.0, 900.0]); V = L.view(time.time()); at = (turn.T @ q - V["C"]) @ V["T"]                     # a rock of the map, seen from the ship as the route draws it
    assert abs((q - turn @ [100, 20, 3]) @ to - at[2]) < 1                                                              # agrees with the way the nose points
    L.state["place"] = None; assert L.where(time.time()) is None
    open_["n"] = 2; d.wake.set(); assert until(lambda: d.watched); time.sleep(.1); assert len(told) == 3                 # nothing to tell yet
    S.here = lambda *a: (_ for _ in ()).throw(Offline("away")); L.state["place"] = "s"; assert until(lambda: not d.watched); assert d.open
    d.close(); d.join(2); assert not d.is_alive()
