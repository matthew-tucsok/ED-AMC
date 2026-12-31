"""What the player shares between the website and the game: the minerals to look for, and the route to fly. The server keeps both; whoever changed one last is right.
As it asks the server all the time, it also knows whether the player may use the map: the overlay works only once the server has let this program in."""
import json
import threading
import time
import numpy as np
from edmapper.link import Locked, Offline, Old, Refused, Shut, read, write
from . import config
from .draw import ROUTE
from .minerals import info

TELL = 2.0                                       # s between two words about where the ship is, while the player's map page is open
NEAR, LEFT = 500.0, 1000.0                       # m from the surface of a rock: closer, and one has been there; then farther, and the next one is due


class Desk(threading.Thread):
    def __init__(self, link, cfg, live, say=lambda t: None):
        """link: a line of its own to the server, or None in a replay; say: shows a short text in the game."""
        super().__init__(daemon=True)
        self.link, self.cfg, self.live, self.say = link, cfg, live, say
        self.route, self.k, self.there = None, 0, False      # as the server tells it; number of the next stop; has the ship been near it?
        self.wake, self.over = threading.Event(), False
        self.watched = False                                 # is the player's own map page open and waiting for the ship?
        self.open = link is None                             # has the server let us in? It stays open when the server is away for a while, and until the ship leaves the ring when it no longer wants us
        self.why, self.shut, self.old = "connecting to the map server...", False, False       # why not; the server said no; because this version is too old

    # ------------------------------------------------------------------ the server
    def run(self):
        while self.link is not None and not self.over:
            try:
                self.ask()
            except Refused:                                  # it did not like the message, but it knows us
                self.let_in()
            except Shut as e:
                self.why, self.shut, self.old = str(e), True, isinstance(e, Old)
                if not self.live.state.get("in_ring"):
                    self.open = False
            except (Offline, KeyError, TypeError, ValueError, OSError) as e:
                self.why, self.shut = str(e) if isinstance(e, Locked) else "the map server does not answer", False       # the status panel tells when it is away
            end = time.monotonic() + (8 if self.live.state.get("in_ring") or not self.open else 30)
            while self.watched and not self.over and not self.wake.is_set() and time.monotonic() < end - TELL:
                self.tell(); self.wake.wait(TELL)
            self.wake.wait(max(end - time.monotonic(), 0))
            self.wake.clear()

    def tell(self):
        """Where the ship is, for the player's own map page. Only while the server says that it is open."""
        try:
            p = self.live.where(time.time())
            if p is not None:
                self.watched = self.link.here(p[0], [round(float(x), 1) for x in p[1]], [round(float(x), 4) for x in p[2]])
        except (Offline, Refused, KeyError, TypeError, ValueError, OSError):
            self.watched = False                             # the next question tells more

    def close(self):
        self.over = True; self.wake.set()

    def let_in(self):
        self.open, self.why, self.shut, self.old = True, "", False, False

    def ask(self):
        c = self.cfg
        if c["wanted_new"]:
            mine = dict(c["wanted"]); d = self.link.desk(wanted=mine)
            if c["wanted"] == mine:                          # not changed once more meanwhile
                c["wanted_new"] = False; config.save(c)
        else:
            d = self.link.desk()
        self.let_in(); self.watched = d.get("watched") is True
        if d["wanted"] is None:                              # this account has no list yet: it gets the one from here
            c["wanted_new"] = True; self.wake.set()
        elif not c["wanted_new"]:
            w = {info(n)[0]: float(v) for n, v in d["wanted"].items()}
            if w != c["wanted"]:
                c["wanted"] = w; config.save(c); self.say("New list of minerals from the website")
        self.take(d["route"])

    def look_for(self, wanted):
        """The player changed the list here."""
        self.cfg["wanted"], self.cfg["wanted_new"] = dict(wanted), self.link is not None
        config.save(self.cfg); self.wake.set()

    # ------------------------------------------------------------------ the route
    def take(self, r):
        old = self.route and self.route["id"]
        if r is None or r["id"] == old:
            self.route = r and self.route
            return
        r["stops"] = [dict(uid=str(q["uid"]), X=[float(x) for x in q["X"]], r=float(q["r"])) for q in r["stops"]]
        b = read(config.HOME / "route.json")
        self.k, self.there = (min(max(int(b.get("k", 0)), 0), len(r["stops"])) if b.get("id") == r["id"] else 0), False
        self.route = r
        if self.k < len(r["stops"]):
            self.say(f"Route with {len(r['stops'])} rocks for {r['name']}")

    def go(self, k):
        """Make k the next stop."""
        if not self.route:
            return self.say("There is no route. Plan one on the map website")
        n = len(self.route["stops"]); self.k, self.there = min(max(k, 0), n), False
        self.say("End of the route" if self.k == n else f"Next: rock {self.k + 1} of {n}")
        try:
            write(config.HOME / "route.json", json.dumps(dict(id=self.route["id"], k=self.k)).encode())
        except OSError:
            pass

    def now(self):
        """dict(stops, k) while there is something to show here, else None."""
        r, s = self.route, self.live.state
        if not r or not self.cfg["route"] or self.k >= len(r["stops"]) or not s.get("in_ring") or s.get("place") != r["site"] or s.get("Q") is None:
            return None
        return dict(stops=r["stops"], k=self.k)

    def follow(self, first):
        """first: row (x, y, z, radius) of the next stop, seen from the ship. Been there and gone on: the one after it is next."""
        gap = float(np.linalg.norm(first[:3]) - first[3])
        if gap < NEAR:
            self.there = True
        elif self.there and gap > LEFT:
            self.go(self.k + 1)

    def lines(self):
        """For the status panel."""
        r, s = self.route, self.live.state
        if not r or not self.cfg["route"] or self.k >= len(r["stops"]) or not s.get("in_ring"):
            return []
        n = f"rock {self.k + 1} of {len(r['stops'])}"
        return [(f"route: {n}" if s.get("place") == r["site"] else f"route for {r['name']}: this is another place" if s.get("place") else f"route for {r['name']}: waiting until the place is recognised", ROUTE)]
