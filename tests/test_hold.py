"""Going on without stars: the controls as the game understands them, and the printed speed."""
import conftest  # noqa: F401
import numpy as np
from edmapper import stick
from edmapper.camera import project
from edmapper.engine import Engine
from edmapper.motion import Motion
from edmapper.solve import rot

BINDS = """<Root><YawAxisRaw><Binding Device="T16000M" Key="Joy_RZAxis" /><Deadzone Value="0.06" /></YawAxisRaw>
<RollAxisRaw><Binding Device="T16000M" Key="Joy_XAxis" /><Deadzone Value="0.18" /></RollAxisRaw>
<PitchAxisRaw><Binding Device="231D0200" Key="Joy_YAxis" /><Deadzone Value="0.07" /></PitchAxisRaw></Root>"""


def test_axes_and_dead_zones_come_from_the_game(tmp_path):
    f = tmp_path / "x.binds"; f.write_text(BINDS)
    have = {1: (0x231D, 0x0200, "VKB Gladiator"), 2: (0x044F, 0xB10A, "T.16000M Joystick")}
    assert stick.turning(f, have) == [(2, 0, 0.18), (1, 1, 0.07), (2, 3, 0.06)]
    assert stick.turning(f, {2: have[2]}) is None and stick.turning(tmp_path / "none.binds", have) is None


def fly(M, n=600, off=0.10):
    """A stick that rests `off` centre in roll, inside its dead zone."""
    rng, R, t, out = np.random.default_rng(0), np.eye(3), 1000.0, []
    G = np.array([[0, 0, 1.2], [0.8, 0, 0], [0, 0.4, 0]])
    a = np.zeros(3)
    for k in range(n * 5):
        if k % 60 == 0:
            a = rng.uniform(-1, 1, 3) * (rng.random(3) < .5)
        x = np.zeros(18); x[:3] = np.where(a == 0, [off, 0, 0], np.sign(a) * (.18 + .82 * abs(a)))
        M.feed(t, x); R = R @ rot(a @ G * .02); t += .02
        if k % 5 == 4:
            out.append((t + .15, R.copy()))
    return out


def test_a_stick_resting_off_centre_does_not_turn_the_ship():
    M = Motion([(0, .18), (1, .18), (2, .18)]); M.log = __import__("collections").deque(maxlen=10 ** 5); P = fly(M)
    for (t0, a), (t1, b) in zip(P[:400], P[1:400]):
        M.learn(t0, a, t1, b)
    assert M.good
    ang = lambda D: np.degrees(np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1)))
    part = [(ang((P[i][1] @ M.turn(P[i][0], P[i + 20][0])).T @ P[i + 20][1]), max(ang(P[i][1].T @ P[i + 20][1]), 10)) for i in range(400, 575, 9)]
    assert np.median([e / w for e, w in part]) < 0.08                   # of the way turned
    t = P[-1][0] + 5
    for k in range(400):
        x = np.zeros(18); x[0] = .10; M.feed(t + k * .02, x)
    assert ang(M.turn(t + 1, t + 7)) < 0.01


def test_what_was_learnt_of_a_ship_is_kept(tmp_path):
    M = Motion([(0, .18), (1, .18), (2, .18)]); M.use("lakonminer", str(tmp_path)); P = fly(M, 400)
    for (t0, a), (t1, b) in zip(P, P[1:]):
        M.learn(t0, a, t1, b)
    B = M.B.copy(); M.use("anaconda", str(tmp_path)); assert not M.good and not M.B.any()
    M.use("lakonminer", str(tmp_path)); assert M.good and np.allclose(M.B, B)


def test_missing_digits_are_not_a_ship_that_stops():
    E = Engine(None, "s", "r", "x", 1.6e-4)
    for k in range(12):
        E._gauge(k * .1, (118.0, .9))
    for k in range(12, 45):
        E._gauge(k * .1, (1.0, .9)); assert E.hud_speed is None
    assert min(v for _, v in E.flow) > 100
    for k, v in enumerate((90, 70, 52, 30, 14, 5, 1, 1, 1, 1, 1, 1)):      # this one does stop
        E._gauge(4.5 + k * .3, (float(v), .9)); E._gauge(4.6 + k * .3, (float(v), .9)); E._gauge(4.7 + k * .3, (float(v), .9))
    assert E.hud_speed == 1.0


def held(off):
    """A ship 2 km from the beacon that goes on without stars, with an attitude that is `off` degrees wrong."""
    E = Engine(None, "s", "r", "x", 1.6e-4); E.t0 = E.t = 100.0; E.C, E.vague, E.target_ok = np.array([0, 0, -2000.0]), 40.0, True
    E.held, E.held_P = (100.0, rot(np.array([np.radians(off), 0, 0]))), np.eye(3) * np.radians(1.0) ** 2
    return E


def test_the_beacon_ends_a_wrong_hold():
    from types import SimpleNamespace
    mark = SimpleNamespace(u=1024.0, v=576.0, range_m=2000.0)            # straight ahead: the true attitude is the identity
    E = held(40); d = E.held[1]; out = [E._hold(100 + k * .13, mark, None) for k in range(1, 30)]
    nose = lambda R: np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    assert nose(d) > 39 and nose(E.held[1]) < 3
    assert out[-1] is None                                               # and it admits that the roll is unknown now
    E = held(40); [E._hold(100 + k * .13, mark if k % 5 == 0 else None, None) for k in range(1, 5)]
    assert nose(E.held[1]) > 39                                          # one odd picture changes nothing


def test_a_look_alike_pattern_far_away_does_not_move_the_ship(monkeypatch):
    from edmapper import engine
    to = {}
    monkeypatch.setattr(engine, "relocate", lambda *a, **k: (to["C"], 20.0))
    E = Engine(None, "s", "r", "x", 1.6e-4); Q = lambda i: type("Q", (), dict(solid=True, gone=False, X=np.array([i * 100.0, 0, 500]), radius=50, sd=3))()
    E.rocks = {i: Q(i) for i in range(6)}; det = {k: np.full(6, 30.0) for k in "uvr"}; det["clean"] = np.ones(6, bool)
    m = [(type("T", (), dict(n=5, landmark=None))(), j) for j in range(6)]; S = np.eye(6) * 70.0 ** 2
    for far, moved in ((2300, False), (150, True)):
        E.last_reloc, to["C"] = -1e9, np.array([far, 0.0, 0]); _, x = E._relocate(10.0, np.eye(3), S, np.zeros(3), m, det, None)
        assert (np.linalg.norm(x) > 1) == moved


def test_the_beacon_in_view_beats_a_path_that_went_astray():
    E = Engine(None, "s", "r", "x", 1.6e-4); E.t = E.last_rng = E.good_t = 50.0; E.C, E.P = np.array([0, 0, -1700.0]), np.eye(3) * 9
    s, old, e = dict(C=np.array([700.0, 0, -1550]), cov=np.eye(3) * 9), (50.0, np.zeros(3), np.zeros(3)), E.epoch
    assert [E._contradicted({}, s, old) for _ in range(3)] == [True] * 3 and E.moved == "map" and E.epoch == e + 1
    E.last_rng = 40.0; assert not E._contradicted({}, s, old)            # out of view: the path is the best there is
    E.last_rng = 50.0; assert not E._contradicted({}, dict(s, C=E.C + 20), old)


def test_a_ship_that_stands_still_does_not_drift_with_a_turning_rock():
    E = Engine(None, "s", "r", "x", 1.6e-4); E.C, E.V = np.array([0, 0, -2000.0]), np.zeros(3)
    for k in range(200):                                                 # 20 s with the gauge at 1, while the picture claims 6 m/s sideways
        E.hud_speed = 1.0; E.C = E.C + [.6, 0, 0]; E._stand(k * .1, False)
    assert abs(E.C[0]) < 35                                              # 1.5 m/s at most, not 120 m
    E.C = np.array([500.0, 0, -2000]); E._stand(20.0, True); assert E.C[0] == 500       # the beacon knows better
    E.hud_speed = 60.0; E._stand(20.1, False); E.C = E.C + [90, 0, 0]; E._stand(20.2, False); assert E.C[0] == 590


def test_few_stars_that_contradict_the_beacon_are_refused():
    from edmapper.stars import StarTracker
    rng = np.random.default_rng(3); T = StarTracker(); v = rng.normal(size=(300, 3)); T.cat = v / np.linalg.norm(v, axis=1, keepdims=True); T.hits, T.seen = np.full(300, 20.0), np.full(300, 20.0)
    from edmapper.camera import project
    uv, front = project(T.cat); ok = front & (uv[:, 0] > 300) & (uv[:, 0] < 1700) & (uv[:, 1] > 20) & (uv[:, 1] < 760); mine = np.c_[uv[ok], np.full((ok.sum(), 2), 5.0)][:10]
    junk = np.c_[rng.uniform(300, 1700, 24), rng.uniform(20, 760, 24), np.full((24, 2), 5.0)]
    assert len(mine) >= 8
    K = T.cat.copy()

    def go(stars, says):
        T.cat, T.hits, T.seen = K.copy(), np.full(300, 20.0), np.full(300, 20.0)
        T.R, T.dR, T.inliers, T.prior, T.witness = np.eye(3), np.eye(3), 0, None, lambda R: says
        return T.update(stars) is not None
    many = np.vstack([mine, junk])
    assert go(many, True) and not go(many, False)                       # ten stars among 34: the beacon decides
    assert go(mine, False)                                              # all of them fit: the position is wrong, not the attitude


def test_a_new_piece_of_sky_is_laid_over_the_known_one():
    from edmapper import stars
    rng = np.random.default_rng(5); v = rng.normal(size=(3000, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    known = v[(v[:, 2] > -.2)][:900]; there = v[v @ [.6, 0, .8] > .85]; mine = there[:14]
    lone = rng.normal(size=(30, 3)) * .25 + [.6, 0, .8]; lone /= np.linalg.norm(lone, axis=1, keepdims=True)
    known = np.vstack([known, mine]); M = rot(np.array([.7, -1.1, 2.0])); a = np.vstack([mine, lone]) @ M + rng.normal(size=(44, 3)) * .4 / 998
    a /= np.linalg.norm(a, axis=1, keepdims=True); q = stars.overlap(a, np.ones(44), known, np.ones(len(known)))
    assert q is not None and np.degrees(np.arccos(np.clip((np.trace(q[0].T @ M) - 1) / 2, -1, 1))) < .1
    assert stars.overlap(lone @ M, np.ones(30), known, np.ones(len(known))) is None              # nothing shared: no answer rather than a wrong one


def test_a_parked_ship_stays_where_it_is_while_the_pilot_reads_a_panel():
    def look_away(touch):
        E = held(0); E.held_P = np.eye(3) * np.radians(.1) ** 2; E.motion = M = Motion([(0, .18), (1, .07), (3, .06)], [6, 7, 8]); M.n, M.var, M.err = 999, 1.0, 0.0; E.gauged, E.front_t, E.posed = (100.0, 0.0), 100.0, 100.0
        E.still = [E.C.copy(), 0.0, 100.0]; ok = []
        for k in range(-100, 6000):                                      # two minutes
            x = np.zeros(18); x[0], x[14] = .1, .5 * np.sin(k); x[8] = -.6 if not touch or k < 1000 else .2      # stick rests off centre, an unused slider flutters, throttle where it was
            M.feed(100 + k * .02, x)
            if k > 0 and k % 5 == 0:
                t = 100 + k * .02; E.parked = E._parked(t); ok.append(E.parked); E._hold(t, None, None, False)
        return E, ok
    E, ok = look_away(False)
    assert all(ok[10:]) and np.degrees(np.sqrt(np.linalg.eigvalsh(E.held_P)[-1])) < 2.5 and np.allclose(E.held[1], np.eye(3))
    E.hud_speed = 0.0; E.C = E.C + [80, 0, 0]; E._stand(E.posed + .1, False); assert np.linalg.norm(E.C - [0, 0, -2000]) < 3
    E, ok = look_away(True); assert ok[150] and not ok[-1]               # somebody moved the throttle: no promise any more


def test_a_poor_start_does_not_keep_the_stars_of_a_better_piece_out():
    rng = np.random.default_rng(4); a = rng.normal(size=(60, 3)); a[:, 2] = np.abs(a[:, 2]) * 3 + 1; a[:, 1] -= .3; a /= np.linalg.norm(a, axis=1, keepdims=True)
    uv, ok = project(a); uv = uv[ok & (uv[:, 0] > 100) & (uv[:, 0] < 1900) & (uv[:, 1] > 60) & (uv[:, 1] < 700)][:40]
    E = held(0); b = rng.normal(size=(10, 3)); b[:, 2] = -np.abs(b[:, 2]); b /= np.linalg.norm(b, axis=1, keepdims=True)
    E.star.cat, E.star.hits, E.star.seen, E.star.R, E.star.inliers = b, np.full(10, 9.), np.full(10, 9.), np.eye(3), 0
    st = np.c_[uv, np.full(len(uv), 50.)]
    for k in range(40):
        R = E._new_sky(100 + k * .1, st, np.eye(3))
        if E.skies:
            break
    assert E.skies == 1 and len(E.star.cat) >= 12 and E.att_source == "stars"
