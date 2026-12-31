import conftest  # noqa: F401
import numpy as np
from edmapper.engine import Engine, Rock
from edmapper.mining import key
from sim import ev, prospect_event

T = 1.76e9


def engine(rocks):
    """Ship at the origin looking along +z, hand-placed rocks."""
    E = Engine()
    E.t0, E.t, E.R, E.C = T, T, np.eye(3), np.zeros(3)
    for i, (x, r) in enumerate(rocks, 1):
        E.rocks[i] = Rock(np.array(x, float), r, sd=10, solves=5, trust=1.0)
    E.next = len(rocks) + 1
    return E


def fly(E, seconds, C=(0, 0, 0), dt=.3):
    for _ in range(int(seconds / dt)):
        E.t += dt
        E.C = np.array(C, float)
        E.pose_log.append((E.t, E.R, E.C.copy()))
        E.ledger.watch(E.t)


def test_nearest_rock_along_the_shot_is_prospected():
    E = engine([((0, 0, 2500), 200), ((10, 0, 1200), 80), ((900, 0, 1200), 80)])
    fly(E, 3); E.ledger.event(ev("LaunchDrone", E.t, Type="Prospector")); fly(E, 7)
    E.ledger.event(prospect_event(E.t, Platinum=40.0))
    assert [i for i, q in E.rocks.items() if q.prospects] == [2]
    assert E.rocks[2].state(E.t)[0] == "fresh"


def test_two_limpets_in_flight():
    E = engine([((0, 0, 900), 60), ((800, 0, 1800), 120)])
    fly(E, 3); E.ledger.event(ev("LaunchDrone", E.t, Type="Prospector"))
    fly(E, 2)
    v = np.array([800, 0, 1800.]) / np.linalg.norm([800, 0, 1800]); x = np.cross([0, 1, 0], v); x /= np.linalg.norm(x)
    E.R = np.c_[x, np.cross(v, x), v]                            # turn to the second rock
    fly(E, 2); E.ledger.event(ev("LaunchDrone", E.t, Type="Prospector"))
    fly(E, 1.2); E.ledger.event(prospect_event(E.t, Gold=20.0))
    fly(E, 8); E.ledger.event(prospect_event(E.t, Painite=30.0))
    assert "Gold" in E.rocks[1].prospects[0]["materials"] and "Painite" in E.rocks[2].prospects[0]["materials"]


def test_ore_goes_to_the_rock_that_holds_it():
    E = engine([((0, 0, 500), 80), ((250, 0, 520), 80)])
    E.rocks[1].prospects = [dict(t=T, materials={"Platinum": 40.0}, content="", core=None, remaining=100.0, confidence=1)]
    E.rocks[2].prospects = [dict(t=T, materials={"Osmium": 20.0}, content="", core=None, remaining=100.0, confidence=1)]
    fly(E, 40)
    for _ in range(4):
        E.ledger.event(ev("MiningRefined", E.t, Type="$platinum_name;", Type_Localised="Platinum")); fly(E, 3)
    E.ledger.event(ev("MiningRefined", E.t, Type="$osmium_name;", Type_Localised="Osmium"))
    assert E.rocks[1].mined[0]["tons"] == 4 and E.rocks[2].mined[0]["tons"] == 1
    assert E.rocks[1].state(E.t)[0] == "mined"


def test_unmapped_rock_gets_a_stand_in_and_is_replaced():
    E = engine([((5000, 0, 100), 80)])
    fly(E, 3); E.ledger.event(ev("LaunchDrone", E.t, Type="Prospector")); fly(E, 6)
    E.ledger.event(prospect_event(E.t, Platinum=40.0)); fly(E, 14); E.ledger.retry()
    s = [q for q in E.rocks.values() if q.stand_in]
    assert len(s) == 1 and 800 < s[0].X[2] < 1600
    E.rocks[50] = Rock(s[0].X + [60, 0, 90], 90, sd=10, solves=5, trust=1.0); E._replace_stand_ins()
    assert not any(q.stand_in for q in E.rocks.values()) and E.rocks[50].prospects[0]["materials"] == {"Platinum": 40.0}


def test_depleted_refilled_and_manual_marks():
    E = engine([((0, 0, 500), 80)]); q = E.rocks[1]; mk = lambda t, rem: dict(t=t, materials={"Gold": 9.0}, content="", core=None, remaining=rem, confidence=1)
    q.prospects = [mk(T, 0.0)]; assert q.state(T + 60)[0] == "mined"
    q.prospects = [mk(T, 100.0)]; q.mined = [dict(t0=T, t1=T + 100, kind="laser", tons=5)]; assert q.state(T + 200) == ("mined", 100)
    q.prospects.insert(0, mk(T + 9000, 100.0)); assert q.state(T + 9001)[0] == "fresh"        # found full again
    E.t = T + 9100; E.ledger.toggle(1, E.t); assert q.state(E.t)[0] == "mined"
    E.t += 5; E.ledger.toggle(1, E.t); assert q.state(E.t)[0] == "fresh"


def test_rocks_fill_up_again():
    E = engine([((0, 0, 500), 80)]); q = E.rocks[1]; H, D = 3600, 86400; mk = lambda core: dict(t=T - 50, materials={"Gold": 9.0}, content="", core=core, remaining=100.0, confidence=1)
    q.prospects, q.mined = [mk(None)], [dict(t0=T, t1=T, kind="laser", tons=5)]
    assert q.state(T + 2.9 * H)[0] == "mined" and q.state(T + 3.1 * H)[0] == "fresh"
    q.prospects, q.mined = [mk("Void Opal")], [dict(t0=T, t1=T, kind="core", tons=0)]
    assert q.state(T + 5.9 * D)[0] == "mined" and q.state(T + 6.1 * D)[0] == "fresh"
    q.mined.insert(0, dict(t0=T + 60, t1=T + 60, kind="laser", tons=2))      # its surface mined after the core: the core takes longer
    assert q.state(T + D)[0] == "mined"
    q.mined = [dict(t0=T, t1=T, kind="manual", tons=0)]; assert q.state(T + D)[0] == "mined"
    q.prospects = [mk(None)]; assert q.state(T + D)[0] == "fresh"


def test_cracked_core():
    E = engine([((0, 0, 700), 90), ((300, 0, 600), 60)])
    E.rocks[1].prospects = [dict(t=T, materials={}, content="", core="Void Opal", remaining=100.0, confidence=1)]
    fly(E, 5); E.ledger.event(ev("AsteroidCracked", E.t, Body="x"))
    assert E.rocks[1].mined[0]["kind"] == "core"


def test_names():
    assert key("$LowTemperatureDiamond_Name;") == "lowtemperaturediamond" and key("Void Opals") == "voidopals"


def test_same_contents_are_one_rock():
    """Prospected twice, mapped in two places: the entry with the limpet's landing place stays."""
    E = engine([((0, 0, 900), 80), ((700, 0, 900), 80), ((-900, 0, 900), 80)])
    p = lambda t, v: dict(t=t, materials=dict(Gold=10.831, Gallite=v), content="", core=None, remaining=100.0, confidence=.9)
    E.rocks[1].prospects, E.rocks[2].prospects, E.rocks[3].prospects = [p(T, 21.421)], [p(T + 700, 21.421)], [p(T + 800, 21.5)]
    E.rocks[2].spot = np.array([700, 0, 830.])
    E._join_pieces()
    assert sorted(E.rocks) == [2, 3] and [q["t"] for q in E.rocks[2].prospects] == [T + 700, T]


def test_result_goes_only_to_a_rock_the_limpet_can_sit_on():
    q = Rock(np.array([0, 0, 1000.]), 100, sd=20)
    assert q.fits(None) and q.fits(np.array([0, 0, 900.])) and not q.fits(np.array([0, 0, 500.]))


def test_a_limpet_gives_a_rock_its_distance():
    """Direction known, distance hardly: mapped 2000 m away, but the limpet landed after 700 m. No outline was found under it."""
    E = engine([((0, 0, 2000), 350)]); q = E.rocks[1]
    q.place(q.X, np.diag([20.0 ** 2, 20.0 ** 2, 1500.0 ** 2]))
    P = np.array([15, 0, 700.0])
    r = dict(t=T, materials=dict(Gold=10.8), content="", core=None, remaining=100.0, confidence=.9)
    E.ledger._on_rock(r, P, np.zeros(3), float(np.linalg.norm(P)), P / np.linalg.norm(P), None, np.eye(3) * 400)
    assert q.prospects and len(E.rocks) == 1 and 720 < q.X[2] < 900 and 100 < q.radius < 170


def test_a_limpet_beats_a_map_that_is_too_sure():
    """While the ship hovers a rock's spin fakes its distance: mapped at 611 m, sure to 10 m, but the limpet sits in the middle of it at 365 m."""
    E = engine([((0, 0, 611), 181), ((30, 100, 480), 27)]); P = np.array([40, 50, 360.0])
    r = dict(t=T, materials=dict(Gold=10.8), content="", core=None, remaining=100.0, confidence=.9)
    E.ledger._on_rock(r, P, np.zeros(3), float(np.linalg.norm(P)), P / np.linalg.norm(P), None, np.eye(3) * 100)
    q = E.rocks[1]
    assert q.prospects and not E.rocks[2].prospects and 420 < q.X[2] < 540 and 110 < q.radius < 170


def test_a_vague_entry_does_not_claim_a_limpet_on_another_outline():
    E = engine([((0, 0, 520), 359)]); q = E.rocks[1]; q.place(q.X, np.diag([30.0 ** 2, 30.0 ** 2, 450.0 ** 2])); P = np.array([0, 0, 856.0])
    r = dict(t=T, materials=dict(Gold=10.8), content="", core=None, remaining=100.0, confidence=.9)
    E.ledger._on_rock(r, P, np.zeros(3), 856.0, P / 856, (np.array([.1, 0, 1]) / 1.005, 237.0), np.eye(3) * 100)
    s = [z for z in E.rocks.values() if z.prospects]
    assert not q.prospects and len(s) == 1 and s[0].stand_in and 180 < s[0].radius < 300


def test_contents_of_a_misplaced_rock_are_kept():
    E = engine([((0, 0, 900), 200), ((900, 0, 900), 80)])
    for q in E.rocks.values(): q.trust, q.db, q.stored = -3.0, 5, True
    E.rocks[1].prospects = [dict(t=T, materials=dict(Gallite=42.8), content="", core=None, remaining=100.0, confidence=.9)]
    E._not_there()
    assert not E.rocks[1].gone and E.rocks[1].stand_in and E.rocks[1].prospects and E.rocks[2].gone
    E.rocks[3] = Rock(np.array([80, 0, 980.]), 180, sd=20, solves=6, trust=2.0)      # there it is
    E._replace_stand_ins()
    assert 1 not in E.rocks and E.rocks[3].prospects and E.rocks[3].db == 5


def test_every_language_gives_the_same_names():
    from edmapper.journal import parse_prospect
    from edmapper.names import MINERALS, mineral, place
    from app.minerals import ALL
    assert set(MINERALS) == set(ALL) and all(mineral(n) == n for n in MINERALS)
    q = parse_prospect(dict(timestamp="2026-12-23T20:12:52Z", Materials=[dict(Name="Platinum", Name_Localised="Platin", Proportion=31.0), dict(Name="LowTemperatureDiamond", Name_Localised="Tieftemperaturdiamanten", Proportion=9.0)],
                            MotherlodeMaterial="Opal", MotherlodeMaterial_Localised="Leerenopal"))
    assert q["materials"] == {"Platinum": 31.0, "Low Temperature Diamonds": 9.0} and q["core"] == "Void Opals"
    assert mineral("$opal_name;", "Leerenopal") == "Void Opals" and mineral("neuesmineral", "Neues Mineral") == "Neues Mineral"
    assert place("$MULTIPLAYER_SCENARIO79_TITLE;", "Ressourcenabbaugebiet [Gefährlich]") == "Resource Extraction Site [Hazardous]"
    assert place("$SAA_RingHotspot:#type=$Platinum_name;;", "Platin-Hotspot") == "Platinum Hotspot" and place("$SAA_RingHotspot:#type=$Opal_name;;") == "Void Opal Hotspot"
    assert place("$SAA_RingHotspot:#type=$New_name;;", "New Hotspot") == "New Hotspot" and place("Jameson Memorial") == "Jameson Memorial"


def test_a_limpet_cannot_have_flown_further_than_its_time_allows():
    """From a real flight: a rock seen once, taken to be 7.9 km away and so 5.6 km across; the limpet took 10 s."""
    def shoot(E, s=10):
        fly(E, 3); E.ledger.event(ev("LaunchDrone", E.t, Type="Prospector")); fly(E, s); E.ledger.event(prospect_event(E.t, Uraninite=9.1))
    E = engine([((0, 0, 7930), 2821)]); q = E.rocks[1]; q.place(q.X, np.diag([200.0 ** 2, 200.0 ** 2, 2950.0 ** 2])); w = q.radius / q.X[2]
    shoot(E); assert q.prospects and 900 < q.X[2] < 2500 and 300 < q.radius <= 600 and abs(q.radius / q.X[2] / w - 1) < .01 and not q.solid
    E = engine([((0, 0, 7930), 300)]); shoot(E); fly(E, 20); E.ledger.retry()                       # its distance is well known: then it was another rock, not mapped yet
    assert not E.rocks[1].prospects and E.rocks[1].X[2] == 7930 and [q.stand_in for q in E.rocks.values() if q.prospects] == [True]
    E = engine([((0, 0, 1500), 300)]); shoot(E); assert E.rocks[1].prospects and E.rocks[1].X[2] == 1500 and E.rocks[1].radius == 300      # nothing wrong with this one
    E = engine([((0, 0, 1500), 300)]); shoot(E); r = E.rocks[1].prospects[0]
    assert E.ledger._reached(r, np.array([0, 0, 1200.])) and not E.ledger._reached(r, np.array([0, 0, 5000.]))
