"""The account window: who you are on the map server, and everything you can do about it."""
import json
import threading
import time
from pathlib import Path
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout, QWidget
from . import config


class Account(QWidget):
    done = Signal(str, object, str)                       # (what, answer, trouble) from the thread that talks to the server

    def __init__(self, link, cfg):
        super().__init__()
        self.link, self.cfg = link, cfg
        self.setWindowTitle("ED-AMC - account"); self.setMinimumWidth(560); self.setWindowIcon(__import__("app.overlay", fromlist=["icon"]).icon())
        self.player, self.alias, self.code, self.old, self.text = QLabel("-"), QLineEdit(maxLength=24), QLineEdit(readOnly=True), QLineEdit(), QLabel()
        self.player.setStyleSheet("font-size: 20px; font-weight: bold"); self.text.setWordWrap(True)
        self.alias.setPlaceholderText("none"); self.code.setPlaceholderText("none shown - press New code to make one"); self.old.setPlaceholderText("XXXXX-XXXXX-XXXXX-XXXXX-XXXXX")

        def button(text, f):
            b = QPushButton(text); b.clicked.connect(lambda: f()); return b
        g = QGridLayout(); self.buttons = []
        rows = (("Player ID", self.player, "Copy", lambda: self.copy(self.player.text()), "Tell this to the owner of the server when you need help. It is not a secret."),
                ("Alias", self.alias, "Save", self.rename, "Optional. Other players see it only if you join the leaderboard on the website. It is never shown beside a place where you fly. Removing it takes you off the leaderboard."),
                ("Recovery code", self.code, "New code", self.recovery, "Brings this account to another PC or back after a reinstall. Keep it secret. A new code replaces the one before."),
                ("Have a code?", self.old, "Use it", self.recover, "This PC then goes on with that account. Flights sent before stay with the present one."))
        for i, (name, w, t, f, why) in enumerate(rows):
            b = button(t, f); self.buttons.append(b); q = QLabel(why); q.setWordWrap(True); q.setStyleSheet("color: gray")
            g.addWidget(QLabel(name), 2 * i, 0); g.addWidget(w, 2 * i, 1); g.addWidget(b, 2 * i, 2); g.addWidget(q, 2 * i + 1, 1, 1, 2)
        g.setColumnStretch(1, 1)
        self.anew = button("Start a new account", lambda: self.ask("new", self.link.start_anew)); self.get, self.go = button("Download my data...", self.download), button("Delete my data...", self.delete)
        h = QHBoxLayout(); [h.addWidget(b) for b in (self.get, self.go, self.anew)]; h.addStretch(1)
        v = QVBoxLayout(self); v.addLayout(g); v.addSpacing(8); v.addLayout(h); v.addWidget(self.text)
        self.done.connect(self.take); self.enable(False)

    def enable(self, on, known=True):
        for b in (*self.buttons, self.get, self.go):
            b.setEnabled(on)
        self.buttons[3].setEnabled(self.link is not None)
        self.anew.setVisible(not known)

    def showEvent(self, e):
        self.reload()

    def reload(self):
        if self.link is None:
            self.enable(False); self.text.setText("There is no account in a replay.")
        else:
            self.text.setText("Asking the map server..."); self.ask("me", self.link.me)

    def ask(self, what, f):
        """Ask the server beside the window, which must not freeze meanwhile."""
        def go():
            try:
                a = what, f(), ""
            except Exception as e:
                a = what, None, str(e) or type(e).__name__
            try:
                self.done.emit(*a)
            except RuntimeError:
                pass                                      # the window is gone
        threading.Thread(target=go, daemon=True).start()

    def take(self, what, a, trouble):
        if trouble:
            self.text.setText(f"That did not work: {trouble}.")
            if what == "me":
                self.enable(False, "unknown account" not in trouble)
            return
        if what == "me":
            self.enable(True); self.player.setText(a["player"]); self.alias.setText(a["alias"] or "")
            self.text.setText(f"{a['flights']} flights since {time.strftime('%Y-%m-%d', time.localtime(a['created']))}. " + ("<b>This account is blocked.</b>" if a["blocked"] else "" if a["recovery"] else
                              "No recovery code yet: without one the account is lost with this PC."))
        elif what == "alias":
            self.alias.setText(a or ""); self.text.setText("Alias saved." if a else "Alias removed.")
        elif what == "code":
            self.code.setText(a); self.text.setText("Write this code down or store it in a password manager. It is not shown again.")
        elif what == "data":
            self.text.setText(f"Saved to {a}.")
        elif what == "gone":
            self.cfg["share"] = None; config.save(self.cfg); self.link = None
            self.player.setText("-"); self.alias.clear(); self.code.clear(); self.enable(False)
            self.text.setText("Your account and all its flights are deleted from the server. ED-AMC does not work without an account. If you start it again, it asks whether you want a new one.")
        else:                                             # another account on this PC
            self.old.clear(); self.code.clear(); self.reload()

    # ------------------------------------------------------------------ the buttons
    def copy(self, t):
        QApplication.clipboard().setText(t); self.text.setText("Copied.")

    def rename(self):
        t = self.alias.text().strip(); self.ask("alias", lambda: self.link.rename(t))

    def recovery(self):
        self.ask("code", self.link.recovery)

    def recover(self):
        t = self.old.text().strip()
        if t:
            self.ask("other", lambda: self.link.recover(t))

    def download(self):
        f, _ = QFileDialog.getSaveFileName(self, "Save my data", str(Path.home() / "ED-AMC my data.json"), "JSON (*.json)")
        if f:
            def go():
                Path(f).write_text(json.dumps(self.link.data(), indent=1, ensure_ascii=False), encoding="utf-8"); return f
            self.text.setText("Fetching..."); self.ask("data", go)

    def delete(self):
        if QMessageBox.warning(self, "ED-AMC", "Delete your account and every flight you sent from the map server?\n\nThis cannot be undone. Your rocks disappear from the shared map unless others found them too, "
                               "and ED-AMC stops working on this PC until you agree to share again.", QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel) == QMessageBox.Yes:
            self.text.setText("Deleting..."); self.ask("gone", self.link.forget_me)
