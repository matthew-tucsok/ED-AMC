"""The atlas: browse the sites you helped to map and see their rocks from above. Everything comes from the map server."""
import threading
import time
import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QLabel, QLineEdit, QMainWindow, QPushButton,
                               QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)
from edmapper.engine import Rock
from . import draw
from .minerals import info


def state_of(r, now):
    return Rock(r["X"], r["radius"], prospects=r["prospects"], mined=r["mined"]).state(now)


class Plot(QWidget):
    """Top view of one site, beacon in the middle. Wheel zooms, drag moves."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.R, self.n, self.zoom, self.off, self.hit = cfg, [], None, 1.0, np.zeros(2), None
        self.setMouseTracking(True); self.setMinimumSize(420, 420)

    def load(self, rocks, axis):
        self.R, self.zoom, self.off, self.hit = rocks, 1.0, np.zeros(2), None
        X = np.array([r["X"] for r in rocks]).reshape(-1, 3)
        if axis is None:                                      # rings are flat: the direction of least spread is the axis
            axis = np.linalg.svd(X - X.mean(0))[2][2] if len(X) > 3 else np.array([0, 1.0, 0])
        a = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < .8 else [0, 1.0, 0]); a /= np.linalg.norm(a)
        self.P = np.c_[X @ a, X @ np.cross(axis, a)]
        self.H = X @ axis
        self.span = max(np.abs(self.P).max() * 1.08, 1500) if len(X) else 3000
        self.update()

    def to(self, q):
        return np.array([self.width() / 2, self.height() / 2]) + (q + self.off) * min(self.width(), self.height()) / 2 / self.span * self.zoom

    def paintEvent(self, e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing); p.fillRect(self.rect(), QColor("#0b1018"))
        z = min(self.width(), self.height()) / 2 / self.span * self.zoom; now = time.time()
        c = self.to(np.zeros(2)); p.setPen(QPen(QColor(90, 130, 170, 70), 1))
        for m in range(1, 12):
            p.drawEllipse(QPointF(*c), m * 1000 * z, m * 1000 * z)
        p.setPen(QPen(QColor("#ffa53c"), 2)); p.drawEllipse(QPointF(*c), 5, 5); p.setFont(draw.font(11)); p.drawText(QPointF(c[0] + 9, c[1] + 4), "beacon")
        for i in np.argsort([bool(r["prospects"]) for r in self.R]) if self.R else []:
            r = self.R[i]; u, v = self.to(self.P[i]); s = max(r["radius"] * z, 2.0); st, _ = state_of(r, now); row = self.row(r, st)
            if not r["prospects"] and st != "mined":
                p.setPen(Qt.NoPen); p.setBrush(QColor(110, 150, 190, 150)); p.drawEllipse(QPointF(u, v), s, s); continue
            draw.bracket(p, u, v, max(s, 10), draw.MINED if st == "mined" else draw.FRESH, 1.6, cross=st == "mined")
            m = r["prospects"][0]["core"] or (draw.contents(row, self.cfg)[0][0] if draw.contents(row, self.cfg) else None) if r["prospects"] else None
            if m and st != "mined":
                draw.badge(p, u, v, 17, m, not draw.worth(row, self.cfg))
        if self.hit is not None:
            r = self.R[self.hit]; u, v = self.to(self.P[self.hit]); st, age = state_of(r, now)
            draw.label(p, u + 14, v + 10, self.row(r, st, age), np.linalg.norm(r["X"]), dict(self.cfg, icons=False, max_materials=6), 1 if u < self.width() * .7 else -1)

    @staticmethod
    def row(r, st, age=None):
        return (r["uid"], r["X"], r["radius"], st, age, r["prospects"][0] if r["prospects"] else None, r["mined"][0]["tons"] if r["mined"] else 0, r["stand_in"], True, True, r["sure"])

    def mouseMoveEvent(self, e):
        q = np.array([e.position().x(), e.position().y()])
        if e.buttons() & Qt.LeftButton:
            self.off += (q - self.last) / (min(self.width(), self.height()) / 2 / self.span * self.zoom)
        elif self.R:
            d = np.linalg.norm(np.array([self.to(a) for a in self.P]) - q, axis=1); i = int(d.argmin()); self.hit = i if d[i] < 16 else None
        self.last = q; self.update()

    def mousePressEvent(self, e):
        self.last = np.array([e.position().x(), e.position().y()])

    def wheelEvent(self, e):
        self.zoom = float(np.clip(self.zoom * 1.0015 ** e.angleDelta().y(), .5, 40)); self.update()


class Atlas(QMainWindow):
    COLS = ("System", "Ring", "Site", "Type", "Rocks", "Prospected", "Tonnes", "Visits", "Last visit")
    came = Signal(object, object, str)                    # (what was asked for, answer, trouble) from the thread that talks to the server

    def __init__(self, link, cfg):
        super().__init__()
        self.link, self.cfg, self.all, self.sites, self.have, self.trouble = link, cfg, [], [], {}, ""
        self.setWindowTitle("ED-AMC - asteroid atlas"); self.resize(1180, 720); self.setWindowIcon(__import__("app.overlay", fromlist=["icon"]).icon())
        self.table = QTableWidget(0, len(self.COLS)); self.table.setHorizontalHeaderLabels(self.COLS); self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers); self.table.verticalHeader().hide(); self.table.itemSelectionChanged.connect(self.pick)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.search = QLineEdit(placeholderText="Filter by system, ring, site or mineral"); self.search.textChanged.connect(self.fill)
        self.plot, self.text = Plot(cfg), QLabel(); self.text.setWordWrap(True)
        b = QPushButton("Refresh"); b.clicked.connect(self.reload)
        L = QWidget(); l = QVBoxLayout(L); l.addWidget(self.search); l.addWidget(self.table); l.addWidget(b)
        Rr = QWidget(); r = QVBoxLayout(Rr); r.addWidget(self.plot, 1); r.addWidget(self.text)
        s = QSplitter(); s.addWidget(L); s.addWidget(Rr); s.setSizes([600, 560]); self.setCentralWidget(s)
        self.came.connect(self.take); self.pick()

    def showEvent(self, e):
        self.reload()

    def fetch(self, what, f):
        """Ask the server beside the window, which must not freeze meanwhile."""
        def go():
            try:
                a = what, f(), ""
            except Exception as e:
                a = what, None, str(e) or type(e).__name__
            try:
                self.came.emit(*a)
            except RuntimeError:
                pass                                     # the window is gone
        threading.Thread(target=go, daemon=True).start()

    def reload(self):
        if self.link is not None:
            self.have = {}; self.fetch(None, self.link.sites)

    def take(self, what, a, trouble):
        self.trouble = trouble
        if a is not None and what is None:
            self.all = a; self.fill(); return
        if a is not None:
            self.have[what] = [dict(r, X=np.array(r["X"], float), radius=r["r"], stand_in=r["rough"]) for r in a]
        self.pick()

    def fill(self):
        f = self.search.text().lower().strip(); keep = self.current()
        self.sites = [s for s in self.all if not f or any(f in str(s[k] or "").lower() for k in ("system", "body", "name", "minerals"))]
        self.table.blockSignals(True); self.table.setRowCount(len(self.sites))
        for i, s in enumerate(self.sites):
            ring = s["body"].replace(s["system"] or "", "").strip()
            for j, v in enumerate((s["system"], ring, s["name"], s["ring"] or "", s["rocks"], s["prospected"], s["tons"], s["visits"], draw.ago(max(time.time() - (s["last_visit"] or 0), 0)))):
                self.table.setItem(i, j, QTableWidgetItem(str(v)))
        self.table.blockSignals(False)
        ids = [s["uid"] for s in self.sites]
        if ids:
            self.table.selectRow(ids.index(keep) if keep in ids else 0)
        self.pick()

    def current(self):
        r = self.table.currentRow()
        return self.sites[r]["uid"] if 0 <= r < len(self.sites) else None

    def pick(self):
        i = self.current()
        if i not in self.have:
            self.plot.load([], None)
            self.text.setText("There is no map server in a replay." if self.link is None else f"The map server does not answer: {self.trouble}" if self.trouble else
                              "Loading..." if i is not None else "No matching sites." if self.search.text().strip() else "Nothing mapped yet.")
            if i is not None and not self.trouble:
                self.fetch(i, lambda: self.link.site(i))
            return
        R = self.have[i]; self.plot.load(R, None); now = time.time(); tot = {}
        for r in R:
            for m, v in (r["prospects"][0]["materials"].items() if r["prospects"] else ()):
                tot.setdefault(info(m)[0], []).append(v)
        best = sorted(tot.items(), key=lambda q: (-info(q[0])[4], -len(q[1])))[:8]
        mined = sum(state_of(r, now)[0] == "mined" for r in R)
        self.text.setText(f"<b>{len(R)}</b> rocks, <b>{sum(bool(r['prospects']) for r in R)}</b> prospected, <b>{mined}</b> mined.<br>" +
                          " &nbsp; ".join(f"{m}: {len(v)} rocks, best {max(v):.0f}%" for m, v in best))
