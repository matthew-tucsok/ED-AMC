"""The window for what to look for: minerals, and how much of each makes a rock worth a visit."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDialog, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget
from .minerals import ALL, info

START = 30.0                                     # percent for a mineral just added; the website does the same


class Wanted(QDialog):
    def __init__(self, cfg, done, shared):
        """done: called with {mineral: least percent} after Save. shared: the website uses the same list."""
        super().__init__()
        self.done_, self.want = done, {info(n)[0]: float(v) for n, v in cfg["wanted"].items()}
        self.setWindowTitle("ED-AMC - minerals to look for"); self.setMinimumWidth(420); self.setWindowIcon(__import__("app.overlay", fromlist=["icon"]).icon())
        t = QLabel("A rock is highlighted when it has at least this much of one of these, whatever else is in it. A core of one of them always counts. All other prospected rocks stay grey."
                   + (" The website uses the same list." if shared else "")); t.setWordWrap(True)
        self.box, self.more = QWidget(), QComboBox()
        self.keep, no = QPushButton("Save"), QPushButton("Cancel"); self.keep.clicked.connect(self.save); no.clicked.connect(self.reject); self.keep.setDefault(True)
        h = QHBoxLayout(); h.addWidget(self.keep); h.addWidget(no); h.addStretch(1)
        self.v = QVBoxLayout(self); self.v.addWidget(t); self.v.addWidget(self.box); self.v.addWidget(self.more); self.v.addSpacing(8); self.v.addLayout(h)
        self.more.activated.connect(lambda i: self.add(self.more.itemData(i))); self.fill()

    def fill(self):
        new, self.spin = QWidget(), {}; g = QGridLayout(new); g.setContentsMargins(0, 6, 0, 6); g.setColumnStretch(1, 1)
        for i, (n, v) in enumerate(self.want.items()):
            c = QLabel(); c.setFixedSize(12, 12); c.setStyleSheet(f"background: {info(n)[3]}; border: 1px solid #555; border-radius: 2px")
            s = QDoubleSpinBox(); s.setRange(0, 100); s.setDecimals(1); s.setSingleStep(5); s.setPrefix("at least "); s.setSuffix(" %"); s.setValue(v); s.setAccessibleName(f"Least percent of {n}")
            s.valueChanged.connect(lambda x, n=n: self.want.update({n: x})); self.spin[n] = s
            b = QPushButton("Remove"); b.setAutoDefault(False); b.setAccessibleName(f"Remove {n}"); b.clicked.connect(lambda _=False, n=n: self.drop(n))
            for k, w in enumerate((c, QLabel(n), s, b)):
                g.addWidget(w, i, k)
        if not self.want:
            g.addWidget(QLabel("Nothing chosen: no rock is highlighted."), 0, 0, 1, 4, Qt.AlignLeft)
        self.v.replaceWidget(self.box, new); self.box.hide(); self.box.deleteLater(); self.box = new
        self.more.clear(); self.more.addItem("Add a mineral...", None)
        for n in sorted(set(ALL) - set(self.want), key=lambda n: (-info(n)[4], n)):
            self.more.addItem(n, n)

    def add(self, n):
        if n:
            self.want[n] = START; self.fill()

    def drop(self, n):
        self.want.pop(n, None); self.fill()

    def save(self):
        for s in self.spin.values():
            s.interpretText()                    # a number typed and not yet confirmed
        self.done_(self.want); self.accept()
