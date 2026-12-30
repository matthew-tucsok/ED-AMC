"""Which map server, with what keys; and the way to its website."""
import re
import threading
import webbrowser
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout
from edmapper import PROTOCOL
from edmapper.link import Locked, access, http, set_access
from . import config


def beside(signal, f):
    """Run f beside the window, which must not freeze meanwhile, and send what it returns."""
    def go():
        try:
            a = f()
        except Exception as e:
            a = str(e) or type(e).__name__
        try:
            signal.emit(a)
        except RuntimeError:
            pass                                          # the window is gone
    threading.Thread(target=go, daemon=True).start()


def clean(t):
    """What was meant by a pasted text: Cloudflare shows its keys as `CF-Access-Client-Id: ...`."""
    return re.sub(r"^\s*[\"']?\s*CF-Access-Client-(Id|Secret)\s*:\s*", "", t, flags=re.I).strip().strip("\"'").strip()


def look(url, key):
    """Try a server, without an account. Returns what to tell the player."""
    try:
        code, a = http(url, key)("GET", "/health")
    except Locked as e:
        return "The server is there, but locked. " + (
            "It needs an access key." if not key else
            "It does not accept this access key: a part of it is wrong, or it has expired (error 401)." if e.code == 401 else
            f"No rule there lets this access key in; its owner has to add one (error {e.code}).")
    if code != 200 or not a.get("ok"):
        return f"Something answers there, but it is no ED-AMC map server (error {code})."
    return "The map server answers." if a.get("protocol") == PROTOCOL else "The map server answers, but needs another version of ED-AMC."


class Server(QDialog):
    tried = Signal(str)

    def __init__(self, cfg, restart):
        """restart: called after saving, when a mapper runs that has to begin anew; None: just save."""
        super().__init__()
        self.cfg, self.restart = cfg, restart
        self.setWindowTitle("ED-AMC - map server"); self.setMinimumWidth(560); self.setWindowIcon(__import__("app.overlay", fromlist=["icon"]).icon())
        key = access(config.HOME, cfg["server"]) or ("", "")
        self.url, self.invite, self.id, self.secret, self.text = QLineEdit(cfg["server"]), QLineEdit(cfg["invite"] or ""), QLineEdit(key[0]), QLineEdit(key[1]), QLabel()
        self.secret.setEchoMode(QLineEdit.Password); self.text.setWordWrap(True)
        g = QGridLayout()
        for i, (name, w, why) in enumerate((("Address", self.url, "Begins with https://, unless the server runs on this PC."),
                                            ("Invitation", self.invite, "Only for a new account, and only if the server asks for one."),
                                            ("Access key ID", self.id, "Only while the server is closed to the public. Its owner makes these two for you."),
                                            ("Access key secret", self.secret, "Keep it to yourself. It is stored on this PC and sent to this server only."))):
            q = QLabel(why); q.setWordWrap(True); q.setStyleSheet("color: gray")
            g.addWidget(QLabel(name), 2 * i, 0); g.addWidget(w, 2 * i, 1); g.addWidget(q, 2 * i + 1, 1)
        g.setColumnStretch(1, 1)
        self.test, self.keep, self.no = QPushButton("Test"), QPushButton("Save and restart ED-AMC" if restart else "Save"), QPushButton("Cancel")
        self.test.clicked.connect(self.try_it); self.keep.clicked.connect(self.save); self.no.clicked.connect(self.reject)
        self.test.setAutoDefault(False)
        h = QHBoxLayout(); [h.addWidget(b) for b in (self.test, self.keep, self.no)]; h.addStretch(1)
        v = QVBoxLayout(self); v.addLayout(g); v.addSpacing(8); v.addLayout(h); v.addWidget(self.text)
        self.tried.connect(self.told)

    def entered(self):
        """(address, key or None), or ValueError."""
        url, key = self.url.text().strip().rstrip("/"), (clean(self.id.text()), clean(self.secret.text()))
        if any(key) and not all(key):
            raise ValueError("the access key has two parts, ID and secret")
        key = key if all(key) else None
        http(url, key)                                    # says what is wrong with them
        return url, key

    def try_it(self):
        try:
            url, key = self.entered()
        except ValueError as e:
            return self.text.setText(f"Not possible: {e}.")
        self.test.setEnabled(False); self.text.setText("Asking..."); beside(self.tried, lambda: look(url, key))

    def told(self, t):
        self.test.setEnabled(True); self.text.setText(t)

    def save(self):
        try:
            url, key = self.entered()
        except ValueError as e:
            return self.text.setText(f"Not possible: {e}.")
        config.HOME.mkdir(parents=True, exist_ok=True)
        set_access(config.HOME, url, key)
        self.cfg["server"], self.cfg["invite"] = url, self.invite.text().strip() or None
        config.save(self.cfg); self.accept()
        if self.restart:
            self.restart()


class Website(QObject):
    """Opens the map website, signed in. trouble: why it could not."""
    trouble, _done = Signal(str), Signal(object)

    def __init__(self, line):
        super().__init__()
        self.line = line; self._done.connect(self.go)

    def open(self):
        link = self.line()
        if link is None:
            return self.trouble.emit("There is no map server in a replay.")
        beside(self._done, lambda: (link.website(),))

    def go(self, a):
        if isinstance(a, tuple):
            webbrowser.open(a[0])
        else:
            self.trouble.emit(f"The map website could not be opened: {a}.")
