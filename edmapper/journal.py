"""Follow the game's journal: where we are, limpet launches and prospector results."""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from . import names

FOLDER = Path(os.environ.get("USERPROFILE", "")) / "Saved Games/Frontier Developments/Elite Dangerous"


PLACES = tuple(f"$MULTIPLAYER_SCENARIO{n}_TITLE" for n in (14, 77, 78, 79)) + ("$SAA_RingHotspot",)      # RES: normal, low, high, hazardous


def stamp(e):
    """When an event happened, by this computer's clock if the journal reader has worked that out."""
    if "_t" in e:
        return e["_t"]
    return datetime.strptime(e["timestamp"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def parse_prospect(e):
    m = {names.mineral(x["Name"], x.get("Name_Localised")): round(x["Proportion"], 5) for x in e.get("Materials", [])}
    c = e.get("Content", "").rstrip(";").rpartition("_")[2]                   # "$AsteroidMaterialContent_Low;": the same in every language
    return dict(t=stamp(e), materials=m, content=c if c in ("Low", "Medium", "High") else e.get("Content_Localised", "").replace("Material Content: ", ""),
                core=names.mineral(e["MotherlodeMaterial"], e.get("MotherlodeMaterial_Localised")) if e.get("MotherlodeMaterial") else None, remaining=max(e.get("Remaining", 100.0), 0.0), confidence=0.0)


class Journal:
    def __init__(self, folder=FOLDER):
        self.folder, self.file, self.at, self.buf = Path(folder), None, 0, ""
        self.system, self.body, self.in_ring = None, None, False
        self.ship = None                          # its type
        self.key, self.pos_ly = "?", None         # system address (unique across the galaxy) and galactic position
        self.lead = []                            # recent samples of how far this computer's clock is ahead of the game's
        self.rings, self.periods = {}, {}         # planet scans by ring; orbit period (s) from the ring's own scan

    def _newest(self):
        f = [p for p in self.folder.glob("Journal.20*-*.log")]
        return max(f, key=lambda p: p.name) if f else None

    @property
    def offset(self):
        """Seconds this computer's clock is ahead of the game's (10 to 23 s were seen). A limpet flies for 9 s, so this matters.
        Game times are cut to whole seconds and files are written a moment later, hence the low end of the samples."""
        return float(np.percentile(self.lead, 10)) if self.lead else 0.0

    def _sync(self):
        """Status.json is rewritten every few seconds in flight: its time stamp is the game's clock, its file time ours."""
        p = self.folder / "Status.json"
        try:
            m = p.stat().st_mtime
            if self.lead and m == self._synced:
                return
            d = m - stamp(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError):
            return
        self._synced = m
        if self.lead and abs(d - np.median(self.lead)) > 5:
            self.lead = []                                # a clock was set
        self.lead = (self.lead + [d])[-60:]

    def poll(self):
        """New events since the last call. The first call replays the current file, so location is known at start-up."""
        self._sync()
        n = self._newest()
        if n is None:
            return []
        if n != self.file:
            self.file, self.at, self.buf = n, 0, ""
        with open(self.file, encoding="utf-8", errors="replace") as f:
            f.seek(self.at)
            self.buf += f.read()
            self.at = f.tell()
        *lines, self.buf = self.buf.split("\n")
        out = []
        for ln in lines:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if "timestamp" in e:
                e["_t"] = stamp(e) + self.offset
            k = e.get("event")
            if k in ("LoadGame", "Loadout") and e.get("Ship"):
                self.ship = e["Ship"].lower()
            elif k == "ShipyardSwap" and e.get("ShipType"):
                self.ship = e["ShipType"].lower()
            if "StarSystem" in e and k in ("Location", "FSDJump", "CarrierJump", "SupercruiseExit", "SupercruiseEntry"):
                self.system = e["StarSystem"]
                self.key = str(e.get("SystemAddress") or e["StarSystem"])
                self.pos_ly = e.get("StarPos") or (self.pos_ly if k.startswith("Supercruise") else None)
            if k in ("SupercruiseExit", "Location"):
                self.in_ring = e.get("BodyType") == "PlanetaryRing"
                self.body = e.get("Body") if self.in_ring else None
            elif k in ("SupercruiseEntry", "FSDJump", "StartJump", "Shutdown"):
                self.in_ring, self.body = False, None
            elif k == "Scan":
                self._note_scan(e)
            out.append(e)
        return out

    @property
    def pos(self):
        return self.pos_ly

    def target(self):
        """(name, whether it can be the centre of a map) of the locked navigation target, or (None, None) if there is none or unknown.
        Extraction sites and hotspots stay among the rocks; stations, planets and ships do not."""
        try:
            d = json.loads((self.folder / "Status.json").read_text(encoding="utf-8")).get("Destination") or {}
        except (OSError, ValueError):
            return None, None
        n = d.get("Name", "")
        return (names.place(n, d.get("Name_Localised")), n.startswith(PLACES)) if n else (None, None)

    def night_vision(self):
        """True or False from the game's status flags; None when unknown (in a menu, or not in a ship)."""
        try:
            f = int(json.loads((self.folder / "Status.json").read_text(encoding="utf-8")).get("Flags", 0))
        except (OSError, ValueError):
            return None
        return bool(f >> 28 & 1) if f >> 24 & 1 else None          # bit 24: in the main ship

    def _note_scan(self, e):
        """Keep what a scan says about rings. Probing a ring gives its orbit period directly."""
        if e.get("BodyName", "").endswith(" Ring") and e.get("OrbitalPeriod"):
            self.periods[e["BodyName"]] = abs(e["OrbitalPeriod"])
        if "MassEM" in e:
            for r in e.get("Rings", ()):
                self.rings[r["Name"]] = (e, r)

    def _planet_scan(self, body):
        """Latest detailed scan of the planet that owns this ring."""
        if not body:
            return None
        if body in self.rings:
            return self.rings[body]
        planet = body.rsplit(" ", 2)[0]
        planet_key, ring_key = f'"BodyName":"{planet}"', f'"BodyName":"{body}"'
        for f in sorted(self.folder.glob("Journal.20*-*.log"), reverse=True)[:150]:
            try:
                txt = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for ln in txt.splitlines() if planet_key in txt or ring_key in txt else ():
                if '"event":"Scan"' in ln and (planet_key in ln or ring_key in ln):
                    try:
                        self._note_scan(json.loads(ln))
                    except ValueError:
                        pass
            if body in self.rings:
                return self.rings[body]
        self.rings[body] = None
        return None

    def ring_info(self, body):
        """(ring type, reserve level), e.g. ('Metallic', 'Pristine')."""
        s = self._planet_scan(body)
        if s is None:
            return None, None
        clean = lambda x: (x or "").replace("eRingClass_", "").replace("Metalic", "Metallic").replace("MetalRich", "Metal rich").replace("Resources", "") or None
        return clean(s[1].get("RingClass")), clean(s[0].get("ReserveLevel"))

    def ring_spin_rate(self, body):
        """Orbital rate (rad/s) of a ring from its own scan or its planet's, or None. Ring rocks orbit at the Kepler rate."""
        s = self._planet_scan(body)
        if body in self.periods:
            return 2 * 3.141592653589793 / self.periods[body]
        if s is None:
            return None
        a = (s[1]["InnerRad"] + s[1]["OuterRad"]) / 2
        return (6.6743e-11 * s[0]["MassEM"] * 5.972e24 / a ** 3) ** 0.5
