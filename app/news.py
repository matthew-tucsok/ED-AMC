"""Is there a newer version? The map server says so, which is asked anyway: no further address learns that somebody uses ED-AMC.
The server only names a number and the checksum of the installer. Where to get it is written here and in update.py, so that a server in the wrong hands cannot send players elsewhere."""
import re
import threading
import webbrowser
from PySide6.QtCore import QObject, Signal
from edmapper import VERSION
from edmapper.link import Offline, access, http
from . import config

PAGE = "https://github.com/matthew-tucsok/ED-AMC/releases/latest"
EVERY = 6 * 3600                      # s


def newer(a, than=VERSION):
    """Is version a, as the server gave it, a later one?"""
    n = lambda v: tuple(map(int, v.split(".")))
    return isinstance(a, str) and re.fullmatch(r"\d{1,4}\.\d{1,4}\.\d{1,4}", a) is not None and n(a) > n(than)


class News(QObject):
    found = Signal(str, str)                              # once for each new version: its number, and the checksum of its installer or ""

    def __init__(self, url):
        """url: the map server, or None in a replay."""
        super().__init__()
        self.url, self.last, self.over, self.wake, self.must = url, None, False, threading.Event(), False

    def start(self):
        if self.url:
            threading.Thread(target=self._go, daemon=True).start()

    def hurry(self):
        """The server wants a newer version: ask now, and soon again if that fails."""
        if not self.must:
            self.must = True; self.wake.set()

    def close(self):
        self.over = True; self.wake.set()

    def ask(self):
        code, a = http(self.url, access(config.HOME, self.url))("GET", "/health")
        v = a.get("client") if code == 200 and isinstance(a, dict) else None
        if newer(v) and v != self.last:
            s = a.get("sha256")
            self.last = v; self.found.emit(v, s if isinstance(s, str) and re.fullmatch(r"[0-9a-f]{64}", s) else "")

    def _go(self):
        wait = 20
        while True:
            self.wake.wait(wait); self.wake.clear()
            if self.over:
                return
            try:
                self.ask(); wait = EVERY
            except (Offline, ValueError):
                wait = 120 if self.must else 1800
            except RuntimeError:                          # the program ends
                return

    @staticmethod
    def open():
        webbrowser.open(PAGE)
