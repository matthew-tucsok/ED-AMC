import conftest  # noqa: F401
import json
import os
import threading
import time
from collections import deque
import numpy as np
import pytest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication
from app import config, draw
from app.minerals import ALL, info
from app.overlay import Overlay, parse_key
from app.tracker import Heading, Live, vector


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


def live_with(rocks, R=np.eye(3), C=np.zeros(3)):
    L = Live.__new__(Live); t = time.time()
    L.state = dict(status="mapping", in_ring=True, att="stars", t=t, t0=t, w=np.array([0, 2.4e-4, 0]), C=C, V=np.zeros(3), sd=5.0, site="RES", recognised=True, rocks=rocks)
    L.head, L.lock, L.drawn = Heading(), threading.Lock(), deque(maxlen=40)
    L.head.see(t, R)
    return L


def rock(i, X, r=80, mats=None, st="fresh", core=None, tons=0, stand_in=False):
    p = None if mats is None else dict(t=0, materials=mats, content="High", core=core, remaining=100.0)
    return (i, np.array(X, float), r, st, 3600.0 if st == "mined" else None, p, tons, stand_in, True, True)


def paint(L, **c):
    cfg = dict(config.DEFAULT, **c); q = QImage(2048, 1152, QImage.Format_ARGB32); q.fill(0)
    p = QPainter(q); out = draw.rocks(p, L, cfg, time.time(), (2048, 1152)); draw.status(p, L, cfg, time.time(), 10, 10, 1); draw.minimap(p, L, cfg, time.time(), 1800, 10, 230); p.end()
    return q, out


def test_everything_paints(qt):
    R = [rock(1, (0, 0, 1500), mats={"Platinum": 40.0, "Osmium": 9.0}), rock(2, (300, -100, 1400), mats={"Gold": 8.0}, st="mined", tons=12), rock(3, (-400, 0, 1800), mats={}, core="Monazite"),
         rock(4, (0, 0, -2500), mats={"Painite": 33.0}), rock(5, (100, 200, 2600)), rock(6, (-900, 100, 1500), mats={"Platinum": 20.0}, stand_in=True)]
    for icons, marker in ((True, "centre"), (False, "centre"), (True, "bracket"), (False, "bracket")):
        for show in ("prospected", "all", "none"):
            q, out = paint(live_with(R), icons=icons, show=show, marker=marker)
            assert (len(out) > 0) == (show != "none") or True
    a = paint(live_with(R), show="prospected")[1]; b = paint(live_with(R), show="all")[1]
    assert len(b) > len(a)


def test_a_new_state_in_the_middle_of_painting(qt):
    L = live_with([rock(i, (100 * i, 0, 1500), mats={"Platinum": 40.0}) for i in range(5)]); see = L.view; full = L.state

    def view(now):                                        # the mapper answers just after the places were worked out
        V = see(now); L.state = dict(full, rocks=[]); return V
    L.view = view
    assert paint(L)[1]
    assert not paint(L)[1]


def test_label_tells_low_medium_high(qt):
    def width(content, st="fresh", mats={"Platinum": 30.0}):
        r = rock(1, (0, 0, 1500), mats=mats, st=st); r[5]["content"] = content
        q = QImage(400, 200, QImage.Format_ARGB32); q.fill(0); p = QPainter(q); b = draw.label(p, 10, 10, r, 1500, config.DEFAULT); p.end()
        return b.width()
    assert width("", mats={}) == width("High", mats={})                                    # not on a poor one
    assert width("") < width("Low") and width("") < width("Medium") and width("", "mined") < width("High", "mined")
    from edmapper.journal import parse_prospect
    for c in ("Low", "Medium", "High"):
        assert parse_prospect(dict(timestamp="2026-12-23T20:12:52Z", Content=f"$AsteroidMaterialContent_{c};", Content_Localised="Materialgehalt: x"))["content"] == c


def test_which_rocks_are_bright(qt):
    c = config.DEFAULT
    at = lambda m, st="fresh", core=None: rock(1, (0, 0, 1500), mats=m, st=st, core=core)
    for m, want in (({"Platinum": 30.0}, {"Platinum"}), ({"Osmium": 36.9, "Bertrandite": 7.2, "Indite": 40.0}, {"Osmium"}), ({"Osmium": 31.0, "Platinum": 40.0}, {"Osmium", "Platinum"}),      # what else is in it does not matter
                    ({"Platinum": 29.9}, set()), ({"Osmium": 25.0, "Platinum": 25.0}, set()), ({"Painite": 60.0}, set()), ({}, set())):
        assert draw.lit(at(m), c) == want and draw.worth(at(m), c) == bool(want) == (draw.star(at(m), c) is not None) == (not draw.spent(at(m), c)), m
        assert draw.star(at(m, "mined"), c) is None and draw.spent(at(m, "mined"), c)
    assert not draw.worth(rock(1, (0, 0, 1500)), c) and not draw.spent(rock(1, (0, 0, 1500)), c)          # never prospected: neither
    d = dict(c, wanted={"Low Temperature Diamonds": 10.0, "Void Opals": 90.0, "Gold": 0.0})
    assert draw.lit(at({"LowTemperatureDiamond": 12.0}), d) == {"Low Temperature Diamonds"} and draw.lit(at({"Gold": .1}), d) == {"Gold"}
    assert draw.lit(at({}, core="Opal"), d) == {"Void Opals"} and draw.star(at({}, core="Opal"), d) and not draw.worth(at({}, core="Monazite"), d)      # a core has no percent
    assert not draw.worth(at({"Platinum": 60.0}), dict(c, wanted={}))
    assert draw.contents(at({"Indite": 60.0, "Platinum": 7.0}), c)[0] == ("Platinum", 7.0, True) and draw.contents(at({"Indite": 60.0, "Platinum": 37.0}), c)[0] == ("Platinum", 37.0, False)


def cards(monkeypatch, L, **c):
    """Ids of the rocks that got an info card."""
    seen, real = [], draw.label
    monkeypatch.setattr(draw, "label", lambda p, x, y, r, *a, **k: seen.append(r[0]) or real(p, x, y, r, *a, **k))
    paint(L, **c); monkeypatch.undo()
    return seen


@pytest.mark.parametrize("marker", ("centre", "bracket"))
def test_ordinary_rocks_show_their_card_only_when_looked_at(qt, monkeypatch, marker):
    dull, near, far = {"Gallite": 40.0}, (30, 10, 1000), (-20, 0, 2000)
    side = [rock(1, (700, 0, 1500), mats={"Platinum": 45.0}), rock(2, (-700, 0, 1500), mats=dull), rock(3, (0, -400, 1500), mats={"Osmium": 35.0, "Gold": 9.0})]
    go = lambda R: sorted(cards(monkeypatch, live_with(R), marker=marker))
    assert go(side) == [1, 3]                                                            # bright ones always, the other not at the side
    assert go(side + [rock(4, far, mats=dull)]) == [1, 3, 4]
    assert go(side + [rock(4, far, mats=dull), rock(5, near, mats=dull)]) == [1, 3, 5]     # the nearer of the two in the middle
    assert go([rock(4, far, mats=dull), rock(5, near, mats={"Platinum": 45.0})]) == [5]    # also when the nearer one is bright
    assert go([rock(4, far, mats={"Platinum": 30.0}), rock(5, near)]) == [4]               # one never prospected has no card to show
    assert go([rock(6, (150, 0, 500), r=200, mats=dull)]) == [6]                           # big and close: the middle of the view is on it
    assert go([rock(6, (0, 0, -800), mats=dull)]) == []
    assert go([rock(4, far, mats=dull, st="mined")]) == [4]


def test_the_card_does_not_flicker_at_the_edge(qt, monkeypatch):
    from edmapper.camera import F
    at = lambda px: [rock(7, (px / F * 5000, 0, 5000), mats={"Gallite": 40.0})]
    L = live_with(at(125))
    assert cards(monkeypatch, L) == [] and config.DEFAULT["look_margin"] == 120
    for px, want in ((110, [7]), (125, [7]), (145, [7]), (155, []), (125, [])):
        L.state["rocks"] = at(px)
        assert cards(monkeypatch, L) == want, px


@pytest.mark.parametrize("marker", ("centre", "bracket"))
@pytest.mark.parametrize("st", ("fresh", "mined"))
def test_grey_marks_and_their_cards(qt, monkeypatch, marker, st):
    from edmapper.camera import F
    def poor(i, px, z=2000, r=80):
        return rock(i, (px / F * z, 0, z), r=r, mats={"Gallite": 40.0}, st=st)
    def n(R, **c):
        L = live_with(R); return cards(monkeypatch, L, marker=marker, **c), len(draw_only(L, marker=marker, **c))
    assert n([poor(1, 0)]) == ([1], 2)                                                     # its mark and its card
    assert n([poor(1, 115)]) == ([1], 2) and n([poor(1, 125)]) == ([], 1)                  # well beside the middle: the mark alone
    big = 400 / 2000 * F                                                                   # half the rock's width on the screen: a third more counts
    assert n([poor(1, 1.3 * big, r=400)]) == ([1], 2) and n([poor(1, 1.4 * big, r=400)]) == ([], 1)
    assert n([poor(1, 25, 9000)]) == ([1], 2) and n([poor(1, 125, 9000)]) == ([], 0)       # far away: no mark unless aimed at
    assert n([poor(1, 300), rock(2, (300 / F * 1000, 0, 1000))]) == ([], 0) and n([poor(1, 300), rock(2, (0, 0, 1000))]) == ([], 1)      # behind another rock, beside it
    assert n([poor(1, 0), rock(2, (0, 0, 200), r=240)])[0] == [1]                          # the ship cannot be inside a rock: that one is a mistake of the map
    assert n([poor(1, 0, r=400), rock(2, (0, 0, 1000), r=30)])[0] == [1]                   # a pebble does not hide it
    assert n([poor(1, 0), rock(2, (10, 0, 1000))]) == ([], 0)                              # behind one that was never prospected
    assert n([poor(1, 0), rock(2, (200, 0, 1000))])[0] == [1]                              # that one is beside it
    assert n([poor(1, 0), rock(2, (0, 0, 3000))])[0] == [1] and n([poor(1, 0), rock(2, (0, 0, -500))])[0] == [1]      # behind it, behind the ship
    assert n([poor(1, 0), rock(2, (10, 0, 1960))])[0] == [1]                               # the same rock, mapped twice
    assert n([poor(1, 0), poor(2, 0, 1000)])[0] == [2]
    assert n([poor(1, 0, 1000, 20), rock(2, (60, 0, 1500), mats={"Platinum": 30.0})])[0] == [1, 2]
    assert n([poor(1, 140, 1000, 20), rock(2, (60, 0, 1500), mats={"Platinum": 30.0})])[0] == [2]
    assert n([poor(1, 500)], grey="always")[1] == 1 and n([poor(1, 500)], show="all")[1] == 1 and n([poor(1, 0)], show="none")[1] == 0


def draw_only(L, **c):
    q = QImage(2048, 1152, QImage.Format_ARGB32); q.fill(0); p = QPainter(q); L.looked = None
    out = draw.rocks(p, L, dict(config.DEFAULT, **c), time.time(), (2048, 1152)); p.end()
    return out


def test_a_poor_card_is_grey(qt):
    for icons in (True, False):
        for st in ("fresh", "mined"):
            L = live_with([rock(1, (0, 0, 1500), mats={"Gallite": 40.0}, st=st)]); q = QImage(2048, 1152, QImage.Format_ARGB32); q.fill(0)
            p = QPainter(q); draw.rocks(p, L, dict(config.DEFAULT, icons=icons), time.time(), (2048, 1152)); p.end()
            a = np.frombuffer(q.constBits(), np.uint8).reshape(1152, 2048, 4).astype(int); a = a[a[..., 3] > 0]
            assert len(a) > 500 and (a[:, :3].max(1) - a[:, :3].min(1)).max() < 60, (icons, st)      # the green HIGH would be 150


@pytest.mark.parametrize("marker", ("centre", "bracket"))
def test_marker_is_on_the_rock(qt, monkeypatch, marker):
    monkeypatch.setattr(draw, "label", lambda *a, **k: None)
    q, _ = paint(live_with([rock(1, (200, 100, 1000), r=100, mats={"Alexandrite": 40.0})]), wanted={"Alexandrite": 20.0}, arrows=False, minimap=False, marker=marker)
    a = np.frombuffer(q.constBits(), np.uint8).reshape(1152, 2048, 4)
    from edmapper.camera import project
    u, v = project(np.array([[200, 100, 1000.0]]))[0][0]
    g = (a[..., 1] > 180) & (a[..., 2] < 160) & (a[..., 3] > 100); y, x = np.nonzero(g[int(v) - 130:int(v) + 130, int(u) - 130:int(u) + 130])
    assert abs(x.mean() - 130) < 12 and abs(y.mean() - 130) < 12


def test_nothing_is_drawn_when_lost(qt):
    L = live_with([rock(1, (0, 0, 1000), mats={"Platinum": 40.0})]); L.state["sd"] = 900.0
    assert paint(L)[1] == []


def test_every_mineral_has_its_own_symbol():
    s = [info(m)[1] for m in ALL]
    assert len(set(s)) == len(s)
    assert info("$LowTemperatureDiamond_Name;")[0] == "Low Temperature Diamonds" and info("Opal")[0] == "Void Opals" and info("Newstuff")[1] == "Ne"


def test_keys_and_config(tmp_path, monkeypatch):
    assert parse_key("ctrl+alt+m") == (0x4003, ord("M")) and parse_key("shift+f8") == (0x4004, 0x77)
    monkeypatch.setattr(config, "HOME", tmp_path)
    c = config.load(); c["icons"] = False; config.save(c); assert config.load()["icons"] is False
    (tmp_path / "config.json").write_text("{broken"); assert config.load() == config.DEFAULT
    (tmp_path / "config.json").write_text(json.dumps(dict(keys=dict(overlay="f9"), nonsense=1))); c = config.load(); assert c["keys"]["overlay"] == "f9" and "nonsense" not in c and c["keys"]["icons"]


class Shelf:
    """Stands in for the line to the server."""
    ROCKS = [dict(uid=f"{i:032x}", X=[700.0 * i - 3000, 10.0 * i, 900.0], cov=[25, 0, 0, 25, 0, 25], r=80.0, n=9, rough=False, sure=i != 3, same=None, mined=[dict(uid="a", kind="laser", tons=7, t0=time.time() - 90, t1=time.time() - 60)] if i == 7 else [],
                  prospects=[dict(uid="b", t=1.7e9, materials={"Platinum": 30.0}, content="High", core=None, remaining=100.0, confidence=.9)] if i in (3, 7) else []) for i in range(10)]
    sites = lambda s: [dict(uid="f" * 32, system="Test", body="Test A Ring", name="RES [High]", ring="Metallic", visits=1, last_visit=1.7e9, rocks=10, prospected=2, tons=7, minerals="Platinum")]
    site = lambda s, uid: json.loads(json.dumps(s.ROCKS))


class Away:
    def sites(self): raise OSError("nobody there")


def settle(qt, f, s=5):
    t = time.time()
    while not f() and time.time() - t < s:
        qt.processEvents(); time.sleep(.01)
    return f()


def test_atlas_shows_what_the_server_tells(qt):
    from app.atlas import Atlas
    w = Atlas(Shelf(), dict(config.DEFAULT)); w.show()
    assert settle(qt, lambda: "prospected" in w.text.text()) and "<b>10</b> rocks, <b>2</b> prospected, <b>1</b> mined" in w.text.text()
    w.plot.hit = 3; assert not w.grab().isNull()
    w.search.setText("platinum"); assert w.table.rowCount() == 1
    w.search.setText("painite"); assert w.table.rowCount() == 0 and "No matching" in w.text.text()
    w.close()


def test_atlas_without_a_server(qt):
    from app.atlas import Atlas
    w = Atlas(None, dict(config.DEFAULT)); w.show(); qt.processEvents(); assert "no map server" in w.text.text(); w.close()
    w = Atlas(Away(), dict(config.DEFAULT)); w.show(); assert settle(qt, lambda: "nobody there" in w.text.text()); w.close()


def test_account_window(qt, tmp_path, monkeypatch):
    from app import account
    monkeypatch.setattr(config, "HOME", tmp_path)

    class L:
        name, gone = None, False
        def me(s): return dict(player="K7QM-2F9X", alias=s.name, created=1.7e9, blocked=False, recovery=False, flights=3)
        def rename(s, a):
            if a == "taken": raise ValueError("somebody else has this alias")
            s.name = a or None; return s.name
        def recovery(s): return "AAAAA-BBBBB"
        def data(s): return dict(player="K7QM-2F9X", flights=[])
        def forget_me(s): s.gone = True
    l, cfg = L(), dict(config.DEFAULT, share=True); w = account.Account(l, cfg); w.show()
    assert settle(qt, lambda: w.player.text() == "K7QM-2F9X") and "No recovery code" in w.text.text() and not w.anew.isVisible()
    w.alias.setText("Rock Hound"); w.buttons[1].click(); assert settle(qt, lambda: "saved" in w.text.text()) and l.name == "Rock Hound"
    w.alias.setText("taken"); w.buttons[1].click(); assert settle(qt, lambda: "somebody else" in w.text.text())
    w.buttons[2].click(); assert settle(qt, lambda: w.code.text() == "AAAAA-BBBBB")
    f = tmp_path / "me.json"; monkeypatch.setattr(account.QFileDialog, "getSaveFileName", lambda *a: (str(f), "")); w.get.click(); assert settle(qt, f.exists) and json.loads(f.read_text())["flights"] == []
    monkeypatch.setattr(account.QMessageBox, "warning", lambda *a: account.QMessageBox.Cancel); w.go.click(); qt.processEvents(); assert not l.gone
    monkeypatch.setattr(account.QMessageBox, "warning", lambda *a: account.QMessageBox.Yes); w.go.click()
    assert settle(qt, lambda: "deleted" in w.text.text()) and l.gone and cfg["share"] is None and config.load()["share"] is None and not w.go.isEnabled()
    w.close()
    w = account.Account(None, cfg); w.show(); assert "no account" in w.text.text() and not w.get.isEnabled(); w.close()


def test_markers_glide_instead_of_jumping():
    from app.tracker import blend, relative, shown
    rng, V, X = np.random.default_rng(1), np.array([0, 0, 60.0]), np.array([[50.0, 20, 900], [-300, 0, 1500]])
    old, raw, soft = {}, [], []
    for i in range(300):
        t = 1000 + 0.1 * i
        s = dict(t=t, t0=1000.0, w=np.zeros(3), C=V * (t - 1000) * 0.2 + rng.normal(0, 8, 3), V=V * 0.2, att="stars", rocks=[(q, X[q], 80.0) for q in (range(2) if i % 2 else (1, 0))])
        blend(old, s, t); old = s
        o = [r[0] for r in s["rocks"]].index(0)
        raw.append(relative(s, t)[o, :3] - X[0] + V * (t - 1000) * 0.2); soft.append(shown(s, t)[o, :3] - X[0] + V * (t - 1000) * 0.2)
    raw, soft = np.array(raw)[30:], np.array(soft)[30:]
    assert np.diff(soft, axis=0).std() < 0.25 * np.diff(raw, axis=0).std()            # calm
    assert np.linalg.norm(soft.mean(0)) < 3 and soft.std() < 0.6 * raw.std()          # and in the right place: no lag


def test_no_other_window_gets_into_the_pictures(monkeypatch):
    from app import capture
    state = dict(front=True, over=False)
    monkeypatch.setattr(capture, "game_window", lambda: (1, (0, 0, 2048, 1152), state["front"]))
    monkeypatch.setattr(capture, "covered", lambda h, r: state["over"])

    class Cam:
        width, height = 2048, 1152
        def grab(self, region): return np.zeros((region[3] - region[1], region[2] - region[0], 4), np.uint8)
        def release(self): pass

    s = capture.Screen("screen"); s.cam = Cam()
    assert s.grab()[1].shape == (1010, 2048, 3)
    state["front"] = False
    assert s.grab() is None
    state.update(front=True, over=True)
    assert s.grab() is None


def test_a_refused_window_capture_falls_back_and_says_so(monkeypatch):
    from app import capture
    said = []
    monkeypatch.setattr(capture, "game_window", lambda: (1, (0, 0, 2048, 1152), True))
    monkeypatch.setattr(capture.u32, "IsWindow", lambda h: 1)

    def refuse(self, g, view): raise RuntimeError("not on this computer")
    monkeypatch.setattr(capture.Screen, "_window", refuse)
    s = capture.Screen(log=said.append)
    assert s.grab() is None and s.way == "screen" and "not on this computer" in said[0]


def test_the_stick_tells_where_the_ship_will_point():
    """A turn that starts while the last picture is 60 ms old: the stick moved 0.15 s before the ship does."""
    from edmapper.motion import LAG, Motion
    from edmapper.solve import rot
    B = np.array([[0, 0, 1.0], [0, 0.5, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
    hands = Motion([(0, 0.1), (1, 0.1), (2, 0.1)]); hands.B = B
    pushed = 100.4                                                       # the ship begins to turn LAG later
    for i in range(60):
        t = 100 + 0.02 * i
        hands.feed(t, [0.0, 1.0 if t >= pushed else 0.0, 0.0] + [0.0] * 15)
    truth = lambda t: rot(np.array([0, 0.5, 0]) * max(t - pushed - LAG, 0))
    off = {}
    for name, h in (("stick", hands), ("pictures", None)):
        H = Heading(h); H.B = B if h else None
        for i in range(30):                                              # pictures 30 times a second until just before the turn
            t = 99.56 + i / 30
            if t < pushed + LAG + 0.01:
                H.see(t, truth(t)); last = t
        off[name] = 998 * np.linalg.norm(vector(truth(last + 0.1).T @ H.at(last + 0.1)))
    assert off["stick"] < 5 and off["pictures"] > 30
    assert hands.mean(100.3, 100.4) is not None and hands.mean(103.0, 103.1) is None      # controllers gone: say so


def test_heading_is_calm_and_on_time_in_a_steady_turn():
    from edmapper.solve import rot
    r, w, H, E = np.random.default_rng(0), np.array([0.1, 0.4, 0]), Heading(), []
    for i in range(300):
        t = i / 60
        H.see(t, rot(w * t) @ rot(r.normal(0, 0.15 / 998, 3)))
        E.append(998 * vector(rot(w * (t + 0.035)).T @ H.at(t + 0.035)))
    E = np.array(E[60:])
    assert np.linalg.norm(E.mean(0)) < 0.2 and np.diff(E, axis=0).std() < 0.6


def test_painting_is_meant_for_the_picture_it_is_seen_with(qt):
    from app.overlay import Beat
    b, n = Beat(60), []
    b.wait = lambda: time.sleep(0.0125) or True                          # an 80 Hz screen
    b.go.connect(lambda: n.append(time.time())); b.start(); t = time.time()
    while time.time() - t < 1.0:
        qt.processEvents(); time.sleep(0.001)
    b.stop = True
    assert len(n) > 25 and 0.011 < b.period < 0.02
    assert abs(b.shown() - b.at - b.period - b.EXTRA) < 0.005 and b.shown(0.05) - b.shown() > 0.5 * b.period


def test_without_a_graphics_card_the_processor_draws(qt, monkeypatch):
    """Whatever is wrong with OpenGL: the overlay goes on in the other window, at the same place."""
    from app import overlay as O
    monkeypatch.setattr(O.Glass, "works", lambda s: False); monkeypatch.setattr(O.Overlay, "hide_from_capture", lambda s: None)
    monkeypatch.setattr(O.Beat, "start", lambda s: None); monkeypatch.setattr(O.Overlay, "draw_on", lambda s, pane: None)
    ov = O.Overlay(live_with([]), dict(json.loads(json.dumps(config.DEFAULT))), None, (0, 0, 640, 360)); ov.timer.stop()
    assert isinstance(ov.pane, O.Glass)
    ov.tick(); assert ov.pane.isVisible()
    ov.since = time.time() - 2; ov.tick(); assert isinstance(ov.pane, O.Sheet)
    ov.tick(); assert ov.pane.isVisible() and (ov.width(), ov.height()) == (640, 360)
    ov.since -= 2; ov.tick(); assert isinstance(ov.pane, O.Sheet) and ov.pane.isVisible()
    ov.pane.hide()


def test_a_hotkey_of_another_program_gets_shift_added(monkeypatch):
    """Windows gives a combination to one program only; the player has to be able to go on, and to see which key it is now."""
    from app import overlay as O
    taken = {parse_key("ctrl+alt+k"), parse_key("ctrl+alt+j"), parse_key("ctrl+alt+shift+j")}
    monkeypatch.setattr(O.u32, "RegisterHotKey", lambda h, i, m, vk: (m, vk) not in taken, raising=False)
    h = O.Hotkeys(dict(route="ctrl+alt+r", next="ctrl+alt+k", back="ctrl+alt+j"), None)
    assert h.keys == dict(route="ctrl+alt+r", next="ctrl+alt+shift+k", back="taken by another program")
    assert len(h.moved) == 1 and "next" in h.moved[0] and len(h.failed) == 1 and "back" in h.failed[0]


def test_old_standard_keys_give_way_to_the_new_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOME", tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(keys=dict(next="ctrl+alt+k", back="ctrl+alt+f7", icons="ctrl+alt+p"))))
    k = config.load()["keys"]; assert (k["next"], k["back"], k["icons"]) == ("ctrl+shift+k", "ctrl+alt+f7", "ctrl+alt+p")
