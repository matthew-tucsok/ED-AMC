"""What the journal says about rings, and distances in units that do not belong to a place we are in."""
import json
import conftest  # noqa: F401
import cv2
import numpy as np
from edmapper import hud
from edmapper.journal import Journal

RING = "Test 1 A Ring"


def journal(folder, *events):
    with open(folder / "Journal.2026-12-22T112509.01.log", "w") as f:
        for e in events:
            f.write(json.dumps(dict(timestamp="2026-12-22T19:09:25Z", **e), separators=(",", ":")) + "\n")
    j = Journal(folder); j.poll()
    return j


def test_ring_scan_alone_gives_the_orbit(tmp_path):
    j = journal(tmp_path, dict(event="Scan", BodyName=RING, OrbitalPeriod=37716.8))
    assert abs(2 * np.pi / j.ring_spin_rate(RING) - 37716.8) < 1 and j.ring_info(RING) == (None, None)


def test_planet_scan_gives_orbit_and_type(tmp_path):
    e = dict(event="Scan", BodyName="Test 1", MassEM=300.0, ReserveLevel="PristineResources", Rings=[dict(Name=RING, RingClass="eRingClass_Metalic", InnerRad=6e7, OuterRad=7e7)])
    j = journal(tmp_path, e)
    assert j.ring_info(RING) == ("Metallic", "Pristine") and 8000 < 2 * np.pi / j.ring_spin_rate(RING) < 12000


def test_scan_from_an_earlier_session(tmp_path):
    (tmp_path / "Journal.2026-11-01T000000.01.log").write_text('{"timestamp":"2026-11-01T00:00:00Z","event":"Scan","BodyName":"%s","OrbitalPeriod":20000.0}\n' % RING)
    assert abs(2 * np.pi / journal(tmp_path, dict(event="Fileheader")).ring_spin_rate(RING) - 20000) < 1


def text(reader, s, last=None):
    """A line of panel text made of the reader's own letters; `last` replaces the letter before the final one by a drawn one."""
    n = len(s)
    a = np.zeros((hud.BAND_H + 6, int(n * reader.pitch) + 24), np.float32)
    for i, c in enumerate(s):
        x = int(round(i * reader.pitch)) + 8
        if last and i == n - 2:
            g = np.zeros((hud.BAND_H, hud.CELL_W), np.uint8); cv2.putText(g, last, (0, 16), cv2.FONT_HERSHEY_SIMPLEX, .55, 200, 2); g = g.astype(np.float32)
        else:
            g = reader.t[reader.chars.index(c)]; g = (g - g.min()) / (g.max() - g.min()) * 200
        a[3:3 + hud.BAND_H, x:x + hud.CELL_W] = g
    return a


def test_only_a_real_k_is_a_kilometre():
    p = hud.PanelReader(); y = 3; s = "0.10km"
    cols = np.round(np.arange(len(s)) * p.pitch).astype(int) + 8
    assert p._is_km(text(p, s), y, cols)
    assert not p._is_km(text(p, s, "L"), y, cols) and not p._is_km(text(p, s, "M"), y, cols)
