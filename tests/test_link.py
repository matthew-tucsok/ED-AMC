"""The line to the map server, with a server that is there, away, forgetful or unfriendly; and what the engine makes of its answers."""
import conftest  # noqa: F401
import json
import numpy as np
import pytest
from edmapper.engine import Engine, Rock
from edmapper.link import Link, Offline, Old, Refused, Shut, http
from edmapper.solve import rot


class Server:
    def __init__(self):
        self.mode, self.got, self.tokens = "ok", [], 0

    def __call__(self, method, path, body=None, token=None):
        if self.mode == "away":
            raise Offline("no route")
        if path == "/v1/account" and method == "POST":
            self.tokens += 1
            return 200, dict(token=f"t{self.tokens}")
        if path == "/v1/account/recover":
            return (200, dict(token=f"t{self.tokens}")) if body["code"] == "good" else (422, dict(error="no account has this code"))
        if token != f"t{self.tokens}":
            return 401, {}
        if self.mode == "refuse":
            return 422, dict(error="bad covariance")
        if self.mode == "old":
            return 426, dict(error="please update the mapper")
        if method == "DELETE":
            self.tokens += 100
            return 200, {}
        self.got.append((path, json.loads(json.dumps(body))))
        return 200, dict(known=False, wait=9)


def flight(k):
    return dict(visit=f"{k:032x}", rocks=[])


def test_nothing_is_lost_while_the_server_is_away(tmp_path):
    S = Server(); L = Link("https://a", tmp_path, send=S); S.mode = "away"
    L.current = flight(1)["visit"]
    assert L.sync(flight(1)) is None and L.note == "offline"
    for k in (1, 2, 3):
        L.keep(flight(k))
    assert L.flush() == 0 and len(list(L.box.glob("*.gz"))) == 3
    S.mode = "ok"
    assert L.flush() == 2 and {b["visit"] for _, b in S.got} == {flight(2)["visit"], flight(3)["visit"]} and all(b["final"] for _, b in S.got)      # not the running one
    L = Link("https://a", tmp_path, send=S)                # after a crash that one is over as well
    assert L.token == "t1" and L.flush() == 1 and not list(L.box.glob("*.gz")) and L.note == "online"


def test_a_server_that_forgot_us_and_one_that_refuses(tmp_path):
    S = Server(); L = Link("https://a", tmp_path, send=S); assert L.sync(flight(1))["wait"] == 9
    S.tokens = 7; L.keep(flight(4)); assert L.sync(flight(1)) is None and L.token == "t1" and "Account" in L.note and L.flush() == 0       # no new account in secret; the flight waits
    L.start_anew(); assert L.token == "t8" == Link("https://a", tmp_path, send=S).token and L.flush() == 1
    assert Link("https://b", tmp_path, send=S).token is None                             # a token is never shown to another server
    S.mode = "old"; assert L.sync(flight(1)) is None and "update" in L.note
    L.keep(flight(6)); assert L.flush() == 0 and (L.box / (flight(6)["visit"] + ".gz")).exists()      # it waits for the newer version
    with pytest.raises(Old):
        L.desk()
    (L.box / (flight(6)["visit"] + ".gz")).unlink()
    S.mode = "refuse"; L.keep(flight(5)); assert L.flush() == 0 and [f.suffix for f in L.box.iterdir()] == [".refused"]     # kept to look into, not sent for ever


def test_a_no_is_told_from_no_answer(tmp_path):
    for k, (code, kind) in enumerate(((401, Shut), (403, Shut), (426, Old), (429, Offline), (503, Offline), (422, Refused))):
        (tmp_path / str(k)).mkdir(); L = Link("https://a", tmp_path / str(k), send=lambda m, p, *a: (200, dict(token="t")) if p == "/v1/account" else (code, dict(error="x")))
        with pytest.raises(kind) as e:
            L.desk()
        assert type(e.value) is kind
        if code in (403, 426):                                                              # before there is an account
            L = Link("https://b", tmp_path / str(k), send=lambda *a: (code, dict(error="x")))
            with pytest.raises(kind):
                L.desk()
            assert L.note == str(e.value)


def test_deleting_the_account_ends_the_sending(tmp_path):
    S = Server(); window, mapper = Link("https://a", tmp_path, send=S), Link("https://a", tmp_path, send=S); mapper.sync(flight(1)); mapper.keep(flight(1))
    window.forget_me(); n = len(S.got), S.tokens
    assert not list(window.box.iterdir()); mapper.keep(flight(1)); assert not list(window.box.iterdir())            # the running flight is not kept either
    assert mapper.sync(flight(1)) is None and mapper.flush() == 0 and "deleted" in mapper.note and (len(S.got), S.tokens) == n
    again = Link("https://a", tmp_path, send=S); assert again.sync(flight(2)) is None
    again.come_back(); assert again.sync(flight(2)) is not None and mapper.sync(flight(3)) is not None and S.tokens == n[1] + 1


def test_both_processes_get_one_account(tmp_path):
    import threading, time
    S = Server(); ask = S.__call__

    def slow(*a):
        time.sleep(.2); return ask(*a)
    L = [Link("https://a", tmp_path, send=slow) for _ in range(2)]; T = [threading.Thread(target=l.sync, args=(flight(i),)) for i, l in enumerate(L)]
    [t.start() for t in T]; [t.join() for t in T]
    assert S.tokens == 1 and len(S.got) == 2 and not list(tmp_path.glob("*.lock"))


def test_an_account_from_another_pc(tmp_path):
    S = Server(); L = Link("https://a", tmp_path, send=S); L.sync(flight(1)); S.tokens = 5
    with pytest.raises(Exception, match="no account"):
        L.recover("bad")
    assert L.token == "t1"; L.recover("good"); assert L.token == "t5" == Link("https://a", tmp_path, send=S).token


def test_only_safe_addresses():
    for u in ("http://example.org", "ftp://x", "example.org"):
        with pytest.raises(ValueError):
            http(u)
    http("https://example.org"); http("http://127.0.0.1:8765")


def engine(link=object()):
    E = Engine(link, "42", "R", "RES", 1.6e-4); E.t0, E.t, E.C = 1000.0, 1300.0, np.zeros(3); E.R = np.eye(3)
    for i in range(1, 9):
        q = Rock(np.array([300.0 * i, 50, 900]), 70.0, 9, 1290.0, solves=9, trust=1.0, when=1280.0); q.place(q.X, np.eye(3) * 25.0); E.rocks[i] = q
    E.next = 9; E.rocks[2].prospects = [dict(t=1200.0, materials={"Gold": 20.123}, content="Low", core=None, remaining=100.0, confidence=.9)]
    return E


def answer(E, Q, w, **k):
    r = lambda uid, X, same=None, **a: dict(dict(uid=uid, X=list(map(float, X)), cov=[25.0, 0, 0, 25, 0, 25], r=70.0, n=5, rough=False, sure=False, same=same, prospects=[], mined=[]), **a)
    old = [dict(uid="p1", t=5.0, materials={"Platinum": 40.1}, content="High", core=None, remaining=100.0, confidence=.9)]
    return dict(dict(known=True, wait=10, site=dict(uid="s", name="RES"), Q=np.ravel(Q).tolist(), w=list(map(float, w)), w_info=(np.eye(3) * 1e12).ravel().tolist(), fitted=True, matched=1, rev="1",
                     rocks=[r("a", Q @ [600, 50, 900], 2, prospects=old), r("b", Q @ [0, 700, 100], prospects=old)]), **k)


def test_the_engine_takes_the_shared_map_over_and_lets_it_go_again():
    E, Q = engine(), rot(np.array([.2, 1.0, -.4])); s = E.snapshot(); a = dict(frames=E.frames)
    assert len(s["rocks"]) == 8 and s["rocks"][1]["prospects"][0]["uid"]
    E.align_absorb(a, answer(E, Q, [0, 0, 0]))
    b = next(q for q in E.rocks.values() if q.db == "b")
    assert len(E.rocks) == 9 and E.rocks[2].db == "a" and np.allclose(b.X, [0, 700, 100], atol=.1) and b.stored and not b.sure
    assert [p["materials"] for p in E.rocks[2].prospects] == [{"Gold": 20.123}, {"Platinum": 40.1}]
    s = E.snapshot(); assert len(s["rocks"]) == 8 and [len(r["prospects"]) for r in s["rocks"]] == [0, 1, 0, 0, 0, 0, 0, 0] and s["have"] == ["s", "1"]     # what others said is not sent back
    E.align_absorb(a, answer(E, Q, [0, 0, 0], rev="2", rocks=answer(E, Q, [0, 0, 0])["rocks"][:1])); assert len(E.rocks) == 8          # gone from the server's map
    E.align_absorb(a, dict(known=False, wait=5)); assert E.Q is None and len(E.rocks) == 8 and not any(q.stored or q.db for q in E.rocks.values()) and len(E.rocks[2].prospects) == 1


def test_a_new_place_shows_a_route_through_our_own_finds():
    from app.worker import publish
    E = engine(type("L", (), dict(note="online"))()); Q = rot(np.array([.1, .3, 0])); E.align_absorb(dict(frames=E.frames), dict(known=False, new=True, wait=10, site=dict(uid="s", name="RES"), Q=Q.ravel().tolist(), names=[[2, "u" * 32]]))
    s = publish(E, {}); assert E.Q is None and s["place"] == "s" and np.allclose(s["Q"], Q) and not s["recognised"]
    assert {r[0]: r[11] for r in s["rocks"]}[2] == "u" * 32 and sum(r[11] is not None for r in s["rocks"]) == 1 and not E.rocks[2].stored
    D = rot(np.array([0, .2, 0])); X = Q @ E.rocks[3].X; E._turn_map(D); assert np.allclose(E.lone["Q"].T @ X, E.rocks[3].X)
    E.align_absorb(dict(frames=E.frames), answer(E, Q, [0, 0, 0])); s = publish(E, {}); assert E.lone is None and s["place"] == "s" and {r[0]: r[11] for r in s["rocks"]}[2] == "a"
    E.align_absorb(dict(frames=E.frames), dict(known=False, wait=5)); assert publish(E, {})["place"] is None


def test_learning_the_spin_keeps_the_present_in_place():
    E, w = engine(), np.array([0, 1.6e-4, 0]); a = dict(frames=E.frames); before = E.ringR(E.t).T @ E.rocks[3].X
    E.align_absorb(a, answer(E, np.eye(3), w, rocks=[]))
    assert np.allclose(E.w, w) and np.linalg.norm(E.ringR(E.t).T @ E.rocks[3].X - before) < 5
    assert a["frames"] != E.frames; Q = E.Q; E.align_absorb(a, answer(E, rot(w * 1e4), w)); assert E.Q is Q                          # an answer to a question from before the change


def test_no_server_no_trouble():
    E = engine(None); E.save(final=True); E.try_align(); assert E.Q is None
    E = engine(); E.align_absorb(dict(frames=0), None); assert E.align_wait > 5


def test_a_long_stop_at_one_rock_does_not_crowd_out_the_way_there():
    """What is sent to recognise a place by has to show many parts of it, however long the pilot mined one rock."""
    from edmapper.engine import telling
    w, rng, L = np.array([0, 5.85e-4, 0]), np.random.default_rng(0), []
    for k in range(1500):                                  # two minutes of flight, then parked; everything as seen by the stars
        t = k * 2.0
        C = np.array([7000 - 100 * min(k, 60), 0, 50.0 * min(k, 60)]) + rng.normal(0, 3, 3)
        L.append((t, rot(-w * t) @ C, rot(-w * t) @ rot([0, .4 * np.sin(k / 5) * (k < 60), 0]), None))
        if len(L) > 240:
            L = telling(L, w, 0.0, 160)
    s = telling(L, w, 0.0, 60)
    assert len(s) == 60 and s[-1][0] == L[-1][0] and [a[0] for a in s] == sorted(a[0] for a in s)
    assert sum(a[0] < 120 for a in s) >= 40


def test_a_new_place_is_called_new():
    from app.worker import publish
    E = engine(type("L", (), dict(note="online"))()); s = publish(E, {}); assert not s["new"] and not s["recognised"]
    E.align_absorb(dict(frames=E.frames), dict(known=False, new=True, wait=10, site=dict(uid="s", name="Platinum Hotspot #2"), Q=np.eye(3).ravel().tolist(), names=[]))
    s = publish(E, {}); assert s["new"] and s["site"] == "Platinum Hotspot #2" and E.site_name != s["site"]
    E.align_absorb(dict(frames=E.frames), dict(known=False, wait=5)); s = publish(E, {}); assert not s["new"] and s["site"] == E.site_name
