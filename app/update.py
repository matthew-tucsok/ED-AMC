"""Installs a newer version when the player says so: fetches the installer, compares it with what the map server says about it, and hands over to it.
The file comes from this project's releases on GitHub and nowhere else, its checksum from the map server. Whoever breaks into one of the two cannot bring a false one to the players."""
import hashlib
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout
from edmapper import VERSION
from . import config
from .news import News, newer

FILES = "https://github.com/matthew-tucsok/ED-AMC/releases/download/v{v}/ED-AMC-setup-{v}.exe"
MOST = 1e9                            # bytes: no installer of ours is as big
ROOT = Path(__file__).resolve().parent.parent


class Stopped(Exception):
    """The player changed their mind."""


def installed():
    """Did the installer put this program here? From the source there is nothing that it could replace."""
    return (ROOT / "unins000.exe").exists() and Path(sys.executable).resolve().is_relative_to(ROOT / "python")


def folder():
    return config.HOME / "update"


def fetch(v, sha, step=lambda part: None, stop=lambda: False, files=FILES):
    """Download version v and return the file, if it has this checksum. OSError with a text for the player if not."""
    folder().mkdir(parents=True, exist_ok=True)
    to = folder() / f"ED-AMC-setup-{v}.exe"; part = folder() / f"{threading.get_ident()}.part"      # its own: a cancelled download may still be ending
    try:
        with urllib.request.urlopen(urllib.request.Request(files.format(v=v), headers={"User-Agent": "ED-AMC"}), timeout=30) as r, open(part, "wb") as f:
            size, n, h = int(r.headers.get("Content-Length") or 0), 0, hashlib.sha256()
            while b := r.read(1 << 18):
                n += len(b)
                if stop():
                    raise Stopped
                if n > MOST:
                    raise OSError("the file is far too big")
                h.update(b); f.write(b); step(n / size if size else 0)
        if n < size:
            raise OSError("the connection broke off")
        if h.hexdigest() != sha:
            raise OSError("the file is not the one that the map server describes, so it was deleted")
        part.replace(to)
        return to
    except urllib.error.HTTPError as e:
        raise OSError(f"GitHub does not hand out the file (error {e.code})") from None
    except urllib.error.URLError as e:
        raise OSError(f"GitHub cannot be reached ({e.reason})") from None
    finally:
        part.unlink(missing_ok=True)


def install(file):
    """The last thing this program does: the installer waits until it has ended, and starts the new version. True if the installer runs."""
    try:
        subprocess.Popen([str(file), "/SILENT", "/NOCANCEL", "/NORESTART", f"/DIR={ROOT}", f"/AFTER={os.getpid()}"], cwd=config.HOME)
        return True
    except OSError:                                       # Windows or a virus scanner does not let it run
        return False


def outcome():
    """At the start: what became of an update? A text for the player, or None."""
    for f in folder().glob("ED-AMC-setup-*.exe"):
        v = f.stem.rsplit("-", 1)[1]
        if v == VERSION:
            return f"Updated to version {v}."
        if newer(v):
            return f"Version {v} was not installed. Try again from the tray menu, or get the installer from the download page."
    return None


def tidy():
    """Remove what an update left. The installer may still be ending: then the next start does it."""
    for f in (*folder().glob("ED-AMC-setup-*.exe"), *folder().glob("*.part")):
        try:
            f.unlink()
        except OSError:
            pass


class Update(QDialog):
    came, ended = Signal(int), Signal(object, str)        # parts in a thousand; (the file or None, trouble)

    def __init__(self, v, sha, go, flying=lambda: False, get=fetch):
        """go(file): end the program and install; flying: is a flight being mapped right now?"""
        super().__init__()
        self.v, self.sha, self.go, self.flying, self.get, self.off = v, sha, go, flying, get, threading.Event()
        self.setWindowTitle("ED-AMC - update"); self.setMinimumWidth(460); self.setWindowIcon(__import__("app.overlay", fromlist=["icon"]).icon())
        self.text, self.bar = QLabel(), QProgressBar(maximum=1000); self.text.setWordWrap(True); self.bar.hide()
        self.yes, self.what, self.no = QPushButton("Update now"), QPushButton("What's new"), QPushButton("Later")
        self.yes.clicked.connect(self.begin); self.what.clicked.connect(News.open); self.no.clicked.connect(self.reject); self.what.setAutoDefault(False)
        h = QHBoxLayout(); [h.addWidget(b) for b in (self.yes, self.what, self.no)]; h.addStretch(1)
        w = QVBoxLayout(self); w.addWidget(self.text); w.addWidget(self.bar); w.addSpacing(8); w.addLayout(h)
        self.came.connect(self.bar.setValue); self.ended.connect(self.end)

    def showEvent(self, e):
        if self.yes.isEnabled():
            self.text.setText(f"<b>Version {self.v} is available.</b> You have {VERSION}.<br><br>ED-AMC downloads the update from GitHub, checks it, installs it and starts again. Your settings and account stay."
                              + ("<br><br>The current flight is saved first. Mapping pauses during the update." if self.flying() else ""))

    def begin(self):
        self.off = off = threading.Event()                # of this download: one that was cancelled may still be ending
        self.yes.setEnabled(False); self.no.setText("Cancel"); self.bar.setValue(0); self.bar.show(); self.text.setText(f"Downloading version {self.v}...")

        def run():
            last = [-1]

            def step(part):
                k = int(1000 * part)
                if k != last[0]:
                    last[0] = k; self.came.emit(k)
            try:
                a = self.get(self.v, self.sha, step, off.is_set), ""
            except Stopped:
                return
            except Exception as e:
                a = None, str(e) or type(e).__name__
            try:
                if not off.is_set():
                    self.ended.emit(*a)
            except RuntimeError:
                pass                                      # the window is gone
        threading.Thread(target=run, daemon=True).start()

    def end(self, file, trouble):
        if self.yes.isEnabled():                          # cancelled in the last moment
            return
        if file is None:
            self.rest(); return self.text.setText(f"The update did not work: {trouble}. Nothing was changed.")
        self.text.setText("Restarting..."); self.no.setEnabled(False); self.go(file)

    def rest(self):
        self.yes.setEnabled(True); self.no.setText("Later"); self.bar.hide()

    def reject(self):
        self.off.set(); self.rest(); super().reject()
