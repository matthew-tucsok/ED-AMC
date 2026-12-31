"""Staying on the rocks: the beacon's distance from readings of which some are wrong, the turning of the ring, and what is not kept."""
import conftest  # noqa: F401
import numpy as np
import pytest
from edmapper.camera import F, project, rays
from edmapper.engine import Engine, Rock
from edmapper.solve import rot
from edmapper.turning import Turning

RATE = 3.1e-4


def ship(r=600.0, speed=0):
    E = Engine(None, "s", "r", "x", RATE)
    E.C, E.V, E.S = np.array([0, 0, -r]), np.zeros(3), np.diag([25.0] * 3 + [4.0] * 3)
    E.vague, E.hud_speed = 10.0, speed
    return E


def read(E, readings, marker=False, dt=.3, t=100.0):
    for r in readings:
        t += dt; E.t = t
        if r is not None:
            E._follow_run(t, r, 1.0, marker)
        E.steady = E._run_now(t)
    return t


def test_a_few_wrong_readings_do_not_move_the_ship():
    E = ship(); t = read(E, [600] * 10)
    assert E.proven and E.steady[2]
    read(E, [828, 828, 828], t=t)                        # three times the same wrong number
    assert abs(E.chain[-1][1] - 600) < 5
    E._by_run(); assert abs(np.linalg.norm(E.C) - 600) < 10


def test_a_wrong_position_gives_way_to_a_distance_that_goes_on():
    E = ship(2300); t = read(E, [600] * 4)
    assert not (E.steady and E.steady[2])                # 1.7 km off after a second: not yet
    read(E, [600] * 10, t=t)
    assert E.steady[2]
    E._by_run(); assert abs(np.linalg.norm(E.C) - 600) < 30


def test_the_ship_goes_on_as_fast_as_the_distance_changes():
    E = ship(600, 100); read(E, 600 + 30.0 * np.arange(1, 9))
    c, _, sure, k = E.steady
    assert sure and abs(c - 840) < 5 and abs(k - 100) < 5


@pytest.mark.parametrize("seen,meant", [(880, 380), (388, 388), (520, 520), (338, 388)])
def test_a_three_read_as_an_eight(seen, meant):
    E = ship(384); E.t = 100.0
    assert E._misread(seen, .3) == (meant if abs(seen - 384) > 200 else seen)


def field(w, seconds, rng, drift=(0, 0, 0), n=60, f=4):
    """What the detector sees from a ship that stands still: w is the turning of the rocks against the stars."""
    u = np.stack([rng.uniform(300, 1750, n), rng.uniform(150, 1000, n)], 1); size = rng.uniform(8, 60, n)
    D, far = rays(u), 80 * F / size
    for t in np.arange(0, seconds, 1 / f):
        X = (D * far[:, None]) @ rot(np.array(w) * t).T - np.array(drift) * t
        p = project(X)[0] + rng.normal(0, .6, (n, 2))
        d = np.zeros(n, [("u", "f4"), ("v", "f4"), ("r", "f4"), ("clean", "?")])
        d["u"], d["v"], d["r"], d["clean"] = p[:, 0], p[:, 1], size, True
        yield 1000 + t, d


@pytest.mark.parametrize("seed", range(4))
def test_the_turning_of_the_ring_shows_while_the_ship_stands_still(seed):
    rng = np.random.default_rng(seed); w = rng.normal(size=3); w *= RATE / np.linalg.norm(w)
    T, got = Turning(RATE), None
    for t, d in field(w, 45, rng, rng.normal(0, .1, 3)):
        T.see(t, np.eye(3), d, True); got = T.result(t) or got
    assert got is not None and np.degrees(np.arccos(np.clip(got[0] @ -w / RATE ** 2, -1, 1))) < 15


def test_nothing_is_said_about_the_turning_in_flight_or_without_its_speed():
    for rate, still in ((RATE, False), (RATE, None), (None, True)):
        T = Turning(rate)
        for t, d in field([0, RATE, 0], 20, np.random.default_rng(0)):
            T.see(t, np.eye(3), d, still); assert T.result(t) is None


def test_fragments_and_guesses_are_forgotten_but_nothing_that_counts():
    E = ship(); E.t = 1000.0
    def rock(radius, seen, sd=20.0, solves=9, **k):
        q = Rock(np.array([0, 0, 900.0]), radius, 5, seen, solves=solves, trust=1.0, born=900.0, when=seen)
        q.place(q.X, np.eye(3) * sd ** 2 / 3, 9)
        for a, b in k.items():
            setattr(q, a, b)
        E.rocks[len(E.rocks)] = q
        return len(E.rocks) - 1
    keep = [rock(120, 900), rock(20, 995), rock(20, 900, prospects=[dict(t=900)])]
    drop = [rock(20, 900), rock(900, 900)]
    E._not_there()
    assert set(keep) <= set(E.rocks) and not set(drop) & set(E.rocks)
