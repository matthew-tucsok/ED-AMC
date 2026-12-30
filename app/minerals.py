"""What can be mined, how to abbreviate it and how to draw it. Metals are ingots, crystals are gems, ices and liquids are drops."""
from functools import lru_cache
from edmapper.mining import key

#            symbol, shape, colour, worth highlighting
_T = {
    "Platinum": ("Pt", "ingot", "#e8edf2", 3), "Palladium": ("Pd", "ingot", "#c9b8d8", 2), "Gold": ("Au", "ingot", "#ffcf40", 2),
    "Silver": ("Ag", "ingot", "#c0c8d0", 1), "Osmium": ("Os", "ingot", "#7fb2d9", 2), "Praseodymium": ("Pr", "ingot", "#b9d36c", 1),
    "Samarium": ("Sm", "ingot", "#d8c38a", 1), "Cobalt": ("Co", "ingot", "#5b8def", 0), "Copper": ("Cu", "ingot", "#e0874a", 0),
    "Tritium": ("H3", "drop", "#5fe3d0", 2),
    "Painite": ("Pa", "gem", "#ff6a4d", 3), "Low Temperature Diamonds": ("LD", "gem", "#a8ecff", 3), "Void Opals": ("VO", "gem", "#d58bff", 3),
    "Alexandrite": ("Ax", "gem", "#4fd08a", 3), "Benitoite": ("Be", "gem", "#5a9bff", 3), "Musgravite": ("Mu", "gem", "#c08a6a", 3),
    "Grandidierite": ("Gr", "gem", "#46d6c0", 3), "Monazite": ("Mz", "gem", "#e6a13c", 3), "Rhodplumsite": ("Rh", "gem", "#ff8fb8", 3),
    "Serendibite": ("Se", "gem", "#8f9bff", 3), "Taaffeite": ("Tf", "gem", "#cf9cf0", 3), "Bromellite": ("Br", "gem", "#f0f4c0", 2),
    "Bertrandite": ("Bt", "rock", "#d9b48c", 1), "Indite": ("In", "rock", "#8c96a8", 1), "Gallite": ("Ga", "rock", "#9aa7b5", 1),
    "Coltan": ("Ct", "rock", "#a08670", 0), "Uraninite": ("U", "rock", "#a6d64a", 0), "Lepidolite": ("Lp", "rock", "#d79ad0", 0),
    "Rutile": ("Ru", "rock", "#b8644a", 0), "Bauxite": ("Bx", "rock", "#c77a5a", 0), "Cryolite": ("Cy", "rock", "#d6e4ea", 0),
    "Haematite": ("Fe", "rock", "#a65a4a", 0), "Goslarite": ("Gs", "rock", "#d4dcc0", 0), "Pyrophyllite": ("Py", "rock", "#d8d0b0", 0), "Moissanite": ("Mo", "rock", "#cfe8d8", 0), "Jadeite": ("Ja", "rock", "#7ccf90", 0),
    "Methane Clathrate": ("MC", "drop", "#9fd0ff", 0), "Methanol Monohydrate Crystals": ("MM", "drop", "#b8d8ff", 0),
    "Hydrogen Peroxide": ("HP", "drop", "#d0e8ff", 0), "Liquid Oxygen": ("LO", "drop", "#8fc8ff", 0), "Lithium Hydroxide": ("LH", "drop", "#c8d4ff", 0), "Water": ("W", "drop", "#6fb4ff", 0),
}
_BY = {key(k): (k, *v) for k, v in _T.items()}
_ALIAS = {"lowtemperaturediamond": "lowtemperaturediamonds", "opal": "voidopals", "voidopal": "voidopals", "methanolmonohydrate": "methanolmonohydratecrystals"}


@lru_cache(4096)
def info(name):
    """(name, symbol, shape, colour, worth 0-3) for any spelling the game uses; unknown ones get a neutral badge."""
    k = key(name)
    k = _ALIAS.get(k, k)
    return _BY.get(k) or (name.title(), name[:2].title(), "rock", "#b0b0b0", 0)


ALL = sorted(_T)
