"""The rock map: how looks add up, how a correction of the ship's place is shared out, which entries are one rock."""
import conftest  # noqa: F401
import numpy as np
from edmapper import chart
from edmapper.camera import F
from edmapper.engine import Rock
from edmapper.rocks import DTYPE
from edmapper.sfm import Sfm


def rock(X, r=100, sd=20, **k):
    return Rock(np.array(X, float), r, **{**dict(sd=sd, solves=5, trust=1.0), **k})


def test_correction_is_shared_out_as_the_uncertainty_grew():
    s = Sfm()
    s.log = [(float(t), 25.0 if t < 50 else 25.0 + 100 * (t - 50)) for t in range(61)]        # sure until 50 s, then lost
    f = s.share(0.0)
    assert f(40) < .02 and .4 < f(55) < .6 and f(60) == 1
    R = {1: rock((0, 0, 500), when=20.0, seen=60.0), 2: rock((0, 0, 900), when=60.0, seen=60.0), 3: rock((0, 0, 900), when=60.0, seen=60.0, stored=True)}
    chart.carry(R, np.array([300.0, 0, 0]), f, 60.0)
    assert R[1].X[0] < 5 and R[2].X[0] == 300 and R[3].X[0] == 0


def test_lines_of_sight_cross_at_the_rock():
    """Its first distance is 30 % off; outlines seen from the side put it right."""
    X, q = np.array([0, 0, 1000.0]), rock((0, 0, 1300), sd=300)
    q.place(q.X, np.diag([10.0, 10, 300]) ** 2)
    for k, x in enumerate(np.linspace(0, 600, 60)):
        C = np.array([x, 0, 0]); v = X - C
        det = np.zeros(1, DTYPE); det["u"], det["v"] = 1024 + F * v[0] / v[2], 576; det["r"], det["clean"], det["k"] = F * 100 / np.linalg.norm(v), True, 1
        chart.fuse({1: q}, [], {1: 0}, C, .4 * k, det, np.eye(3))
    assert np.linalg.norm(q.X - X) < 25 and q.sd < 60


def test_many_looks_from_one_place_do_not_make_it_sure():
    q = rock((0, 0, 1300), sd=300)
    q.place(q.X, np.diag([10.0, 10, 300]) ** 2)
    det = np.zeros(1, DTYPE); det["u"], det["v"], det["r"], det["clean"], det["k"] = 1024, 576, 80, True, 1
    for k in range(200):
        chart.fuse({1: q}, [], {1: 0}, np.array([.1 * k, 0, 0]), .3 * k, det, np.eye(3))
    assert q.sd > 200


def test_overlapping_entries_are_one_rock():
    C = np.zeros(3)
    a = {1: rock((0, 0, 800), 100, 15), 2: rock((60, 0, 800), 60, 15), 3: rock((600, 0, 800), 100, 15)}
    o = chart.overlaps(a, C)
    assert len(o) == 1 and set(o[0][:2]) == {1, 2}
    a[2].sd = a[1].sd = 200                              # too vague to tell
    assert not chart.overlaps(a, C)
    a[2].sd = a[1].sd = 15; a[1].spot = np.array([0, 0, 720.0]); a[2].spot = np.array([400, 0, 800.0])      # limpets say otherwise
    assert not chart.overlaps(a, C)


def test_a_faked_distance_does_not_make_a_second_rock():
    """A hovering ship: the rock's own spin makes it look half as far away. The outline has its rock already."""
    q = rock((0, 0, 1200), 87, 20)
    det = np.zeros(1, DTYPE); det["u"], det["v"], det["r"], det["clean"], det["k"] = 1024, 576, F * 87 / 1200, True, 1
    fake = np.array([0, 0, 640.0]), 45.0, np.eye(3) / 40.0 ** 2, 8, 0, .09
    assert chart.fuse({1: q}, [fake], {1: 0}, np.zeros(3), 1.0, det, np.eye(3)) == [] and abs(q.X[2] - 1200) < 30
    assert len(chart.fuse({}, [fake], {}, np.zeros(3), 1.0, det, np.eye(3))) == 1


def test_a_stored_rock_does_not_creep_onto_its_neighbour():
    q = rock((0, 0, 1200), 100, 60); q.home = q.X.copy(), 60.0
    det = np.zeros(1, DTYPE); det["u"], det["v"], det["r"], det["clean"], det["k"] = 1024 + F * .3, 576, F * .08, True, 1
    for k in range(40):                                  # the outline of the rock next to it, again and again, from all sides
        C = np.array([60.0 * k - 1200, 0, 0]); v = np.array([700, 0, 1200.0]) - C
        det["u"] = 1024 + F * v[0] / v[2]
        chart.fuse({1: q}, [], {1: 0}, C, float(2 * k), det, np.eye(3))
    assert np.linalg.norm(q.X - q.home[0]) < 100 + 180 + 60
