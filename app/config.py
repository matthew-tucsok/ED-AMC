"""User settings, kept as readable JSON."""
import json
import os
import threading
from pathlib import Path

HOME = Path(os.environ.get("EDAMC_HOME") or Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ED-AMC")
DEFAULT = dict(
    server="https://ed-amc.bytedock.net",       # the map server
    invite=None,                  # code the server may ask for when it is not open to everybody
    share=None,                   # True: the player agreed to send flights, without which ED-AMC does not work; anything else: ask at the start
    overlay=True,                 # visible at start; mapping runs either way
    icons=True,                   # mineral icons instead of names
    show="prospected",            # prospected | all | none: which rocks get a marker
    marker="centre",              # centre: a small mark on the middle of a rock | bracket: arcs around it, as big as the rock
    minimap=True,
    arrows=True,                  # edge arrows to unmined prospected rocks outside the view
    wanted=dict(Platinum=30.0, Osmium=30.0),   # what to look for: a rock shines when it has at least this many percent of one of them, or a core of it
    wanted_new=False,             # changed here and not yet told to the server, which keeps the list for the website
    route=True,                   # draw the route sent from the website
    look_margin=120,              # how close to the middle of the view (of 2048 across) a rock must be to get the first place for its card
    grey="aimed",                 # mined rocks and rocks without enough of anything wanted: aimed: a small mark up to 5 km away and not behind another rock, the card when the ship points at one | always: the marks at any distance
    max_materials=3,
    label_scale=1.0,
    visible_in_recordings=True,   # OBS and friends see the overlay when they capture the whole screen; the mapper itself never does
    fps=60,
    draw_on="graphics card",      # graphics card | processor: who draws the overlay. Goes to the processor by itself where the card cannot
    vision_hz=10,
    keys=dict(overlay="ctrl+alt+m", icons="ctrl+alt+i", show="ctrl+alt+a", minimap="ctrl+alt+n", mined="ctrl+alt+x", atlas="ctrl+alt+o", marker="ctrl+alt+b", route="ctrl+alt+r", next="ctrl+shift+k", back="ctrl+shift+j"),
)


BEFORE = {("next", "ctrl+alt+k"), ("back", "ctrl+alt+j")}      # keys as they once came with the program: whoever still has them never chose them

_ONE = threading.Lock()              # the window and the line to the server both write


def load():
    c = json.loads(json.dumps(DEFAULT))
    try:
        u = json.loads((HOME / "config.json").read_text(encoding="utf-8"))
        c.update({k: v for k, v in u.items() if k in c and k != "keys"})
        c["wanted"] = {str(k): float(v) for k, v in c["wanted"].items()} if isinstance(c["wanted"], dict) else dict(DEFAULT["wanted"])
        c["keys"].update({k: v for k, v in u.get("keys", {}).items() if k in c["keys"] and (k, v) not in BEFORE})
    except FileNotFoundError:
        save(c)
    except (ValueError, OSError) as e:
        print("config.json could not be read, using defaults:", e)
    return c


def save(c):
    with _ONE:
        HOME.mkdir(parents=True, exist_ok=True)
        t = HOME / "config.tmp"
        t.write_text(json.dumps(c, indent=2), encoding="utf-8")
        t.replace(HOME / "config.json")
