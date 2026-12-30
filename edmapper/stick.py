"""Read-only view of the flight controllers through Windows' joystick interface: works beside the game and sends nothing to it."""
import ctypes
import os
import re
import winreg
import xml.etree.ElementTree as xml
from ctypes import wintypes
from pathlib import Path

mm = ctypes.windll.winmm


class _Info(ctypes.Structure):
    _fields_ = [(n, wintypes.DWORD) for n in "size flags x y z r u v buttons number pov res1 res2".split()]


def read():
    """{device number: (x, y, z, r, u, v in -1..1, buttons, hat)} of the controllers that are plugged in."""
    out = {}
    for i in range(mm.joyGetNumDevs()):
        q = _Info(size=ctypes.sizeof(_Info), flags=0xFF)
        if mm.joyGetPosEx(i, ctypes.byref(q)) == 0:
            out[i] = (*((a - 32767.5) / 32767.5 for a in (q.x, q.y, q.z, q.r, q.u, q.v)), q.buttons, q.pov)
        if i >= 15:
            break
    return out


AXIS = {"Joy_XAxis": 0, "Joy_YAxis": 1, "Joy_ZAxis": 2, "Joy_RZAxis": 3, "Joy_UAxis": 4, "Joy_VAxis": 5}      # the game's names -> places in read()
MADE = {"T16000M": (0x044F, 0xB10A), "T16000MTHROTTLE": (0x044F, 0xB687)}                 # controllers whose name in the game is neither their Windows name nor their number


def _plain(name):
    return re.sub("[^A-Z0-9]", "", name.upper())


def devices():
    """{device number: (maker, product, name)}"""
    caps, out = (ctypes.c_ubyte * 1024)(), {}
    for i in range(min(mm.joyGetNumDevs(), 16)):
        if mm.joyGetDevCapsW(i, caps, 728) != 0:
            continue
        v, p = int.from_bytes(bytes(caps[0:2]), "little"), int.from_bytes(bytes(caps[2:4]), "little")
        name = ""
        for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(root, rf"System\CurrentControlSet\Control\MediaProperties\PrivateProperties\Joystick\OEM\VID_{v:04X}&PID_{p:04X}") as k:
                    name = name or winreg.QueryValueEx(k, "OEMName")[0]
            except OSError:
                pass
        out[i] = v, p, name
    return out


def bindings():
    """The file with the pilot's controls that was changed last among those in use, or None."""
    d = Path(os.environ.get("LOCALAPPDATA", "")) / "Frontier Developments/Elite Dangerous/Options/Bindings"
    try:
        used = {ln.strip() for f in d.glob("StartPreset*.start") for ln in f.read_text(errors="ignore").splitlines()}
        f = [f for f in d.glob("*.binds") if any(f.name.startswith(u + ".") for u in used if u)]
        return max(f, key=lambda f: f.stat().st_mtime, default=None)
    except OSError:
        return None


TURN, MOVE = ("RollAxisRaw", "PitchAxisRaw", "YawAxisRaw"), ("LateralThrustRaw", "VerticalThrustRaw", "AheadThrust", "ThrottleAxis")


def turning(file=None, have=None, names=TURN):
    """[(device number, axis, dead zone)] of roll, pitch and yaw as set in the game, or None when they cannot be told. Inside the dead zone the
    game sees nothing, however far off centre a worn stick rests. With names=MOVE the axes that push the ship; all others mean nothing to the game."""
    try:
        r = xml.parse(file or bindings()).getroot()
    except (OSError, TypeError, xml.ParseError):
        return None
    have, out = devices() if have is None else have, []
    for n in names:
        e = r.find(n)
        b = None if e is None else e.find("Binding")
        if b is None or b.get("Key") not in AXIS:
            continue
        d = b.get("Device", "")
        i = next((i for i, (v, p, name) in have.items() if d.upper() in (f"{v:04X}{p:04X}", f"{p:04X}{v:04X}") or MADE.get(d) == (v, p) or _plain(d) == _plain(name)), None)
        if i is None:
            return None
        z = e.find("Deadzone")
        out.append((i, AXIS[b.get("Key")], min(max(float(z.get("Value")) if z is not None else 0.0, 0.0), 0.9)))
    return out or None


if __name__ == "__main__":
    import time
    print("controllers", devices()); print("turning by (device, axis, dead zone)", turning(), "from", bindings())
    seen = {}
    for _ in range(100):
        for i, a in read().items():
            seen.setdefault(i, []).append(a[:6])
        time.sleep(.1)
    for i, a in seen.items():
        print("device", i, "axis range", [f"{min(c):+.2f}..{max(c):+.2f}" for c in zip(*a)])
    a = time.perf_counter(); read(); print(f"one reading takes {(time.perf_counter()-a)*1000:.1f} ms")
