"""English names for what the game's journal mentions. It writes names in the language of the player, beside internal ones that are the same everywhere:
only by those can the finds of a German and an English player come together on one map."""
import re

MINERALS = ("Alexandrite", "Bauxite", "Benitoite", "Bertrandite", "Bromellite", "Cobalt", "Coltan", "Copper", "Cryolite", "Gallite", "Gold", "Goslarite", "Grandidierite", "Haematite", "Hydrogen Peroxide", "Indite",
            "Jadeite", "Lepidolite", "Liquid Oxygen", "Lithium Hydroxide", "Low Temperature Diamonds", "Methane Clathrate", "Methanol Monohydrate Crystals", "Moissanite", "Monazite", "Musgravite", "Osmium", "Painite",
            "Palladium", "Platinum", "Praseodymium", "Pyrophyllite", "Rhodplumsite", "Rutile", "Samarium", "Serendibite", "Silver", "Taaffeite", "Tritium", "Uraninite", "Void Opals", "Water")
SITES = {"14": "Resource Extraction Site", "77": "Resource Extraction Site [Low]", "78": "Resource Extraction Site [High]", "79": "Resource Extraction Site [Hazardous]"}


def key(name):
    return "".join(c for c in name.lower().strip("$;").replace("_name", "") if c.isalnum())


_BY = {key(n): n for n in MINERALS}
_BY.update(opal="Void Opals", voidopal="Void Opals", lowtemperaturediamond="Low Temperature Diamonds", lowtempdiamonds="Low Temperature Diamonds", methanolmonohydrate="Methanol Monohydrate Crystals")


def mineral(raw, shown=None):
    """raw: the internal name; shown: as the player reads it, for a mineral that is new to us."""
    return _BY.get(key(raw or "")) or _BY.get(key(shown or "")) or (shown or raw or "").title()


def place(raw, shown=None):
    """An extraction site or a hotspot."""
    m = re.match(r"\$MULTIPLAYER_SCENARIO(\d+)_TITLE", raw or "")
    if m and m[1] in SITES:
        return SITES[m[1]]
    m = re.match(r"\$SAA_RingHotspot\w*:#type=\$?(\w+?)(?:_name)?;", raw or "", re.I)
    if m and key(m[1]) in _BY:
        n = _BY[key(m[1])]
        return {"Void Opals": "Void Opal"}.get(n, n) + " Hotspot"
    return shown or raw
