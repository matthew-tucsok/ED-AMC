"""The transparent, click-through window over the game, the hotkeys and the tray icon."""
import ctypes
import os
import threading
import time
from ctypes import wintypes
from PySide6.QtCore import QAbstractNativeEventFilter, QObject, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QIcon, QPainter, QPixmap, QSurfaceFormat
from PySide6.QtOpenGL import QOpenGLWindow
from PySide6.QtWidgets import QMenu, QSystemTrayIcon, QWidget
from . import config, draw
from .capture import game_window, view_of

os.environ.setdefault("QT_QPA_UPDATE_IDLE_TIME", "0")        # Qt would wait 5 ms before each painting of Glass: with it, one picture in ten came a picture late
u32 = ctypes.windll.user32
MOD = dict(alt=1, ctrl=2, shift=4, win=8)
SHOW = ["prospected", "all", "none"]


def parse_key(s):
    """'ctrl+alt+m' -> (modifiers, virtual key)."""
    m, vk = 0x4000, 0                                        # MOD_NOREPEAT
    for t in s.lower().replace(" ", "").split("+"):
        if t in MOD:
            m |= MOD[t]
        elif len(t) == 1 and t.isalnum():
            vk = ord(t.upper())
        elif t[0] == "f" and t[1:].isdigit():
            vk = 0x6F + int(t[1:])
    return m, vk


class Hotkeys(QAbstractNativeEventFilter):
    def __init__(self, keys, act):
        super().__init__()
        self.act, self.names, self.failed, self.moved, self.keys = act, list(keys), [], [], dict(keys)        # keys: what really works
        for i, n in enumerate(self.names):
            for k in (keys[n], f"+{'alt' if 'shift' in keys[n] else 'shift'}+".join(keys[n].rsplit("+", 1))):           # another program may have the first one: Windows gives a combination to one only
                m, vk = parse_key(k)
                if vk and u32.RegisterHotKey(None, 0x5100 + i, m, vk):
                    self.keys[n] = k
                    if k != keys[n]:
                        self.moved.append(f"{n}: {k} instead of {keys[n]}")
                    break
            else:
                self.keys[n] = "taken by another program"; self.failed.append(f"{n} ({keys[n]})")

    def nativeEventFilter(self, kind, msg):
        if kind == b"windows_generic_MSG":
            m = wintypes.MSG.from_address(int(msg))
            if m.message == 0x0312 and 0 <= m.wParam - 0x5100 < len(self.names):
                self.act(self.names[m.wParam - 0x5100])
                return True, 0
        return False, 0

    def close(self):
        for i in range(len(self.names)):
            u32.UnregisterHotKey(None, 0x5100 + i)


class Beat(QObject):
    """Tells when Windows has just put a picture on the screen. A mark painted now is seen with a later picture, and always equally much later
    when painting starts on this beat. Measured on a 60 Hz screen: marks painted by a timer for the moment of painting
    trailed 18 ms behind the game, 10 to 25; on the beat and one picture plus 5 ms ahead, 0 on average."""
    go = Signal()
    EXTRA = 0.005                                                 # s; rest of the delay beyond whole pictures

    def __init__(self, fps):
        super().__init__()
        self.at, self.period, self.fps, self.stop = time.time(), 1 / 60, fps, False
        self.wait = lambda: ctypes.windll.dwmapi.DwmFlush() == 0

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        told = 0.0
        while not self.stop:
            a = time.time()
            if not self.wait() or time.time() - a < 0.001:        # nothing is shown (screen off), or no beat to be had
                time.sleep(1 / 60)
            t = time.time()
            if 0.003 < t - self.at < 0.03:
                self.period += 0.02 * (t - self.at - self.period)
            self.at = t
            if t - told > 0.8 / self.fps:                         # a fast screen need not be painted every time
                told = t
                try:
                    self.go.emit()
                except RuntimeError:                              # the program is closing
                    return

    def shown(self, paint=0.0):
        """When will be seen what is painted now? paint: s one painting takes; if it does not fit between two pictures it comes one later."""
        return self.at + (1 + (paint > 0.7 * self.period)) * self.period + self.EXTRA


FLAGS = Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus


class Glass(QOpenGLWindow):
    """The window as the graphics card draws it: straight into its memory, instead of a picture of the whole screen copied there each time."""
    def __init__(self, draw_on, shown):
        super().__init__()
        f = QSurfaceFormat(); f.setAlphaBufferSize(8); f.setSamples(4); f.setSwapInterval(0)       # Beat tells when to paint; waiting for the screen too would halve the rate
        self.setFormat(f); self.setFlags(FLAGS)
        self.draw_on, self.shown = draw_on, shown

    def paintGL(self):
        g = self.context().functions(); g.glClearColor(0, 0, 0, 0); g.glClear(0x4000)
        self.draw_on(self)

    def place(self, x, y, w, h):
        self.setGeometry(x, y, w, h - 1)                      # exactly as big as the screen, and drivers may take it for a game and switch the desktop off

    def works(self):
        """Has it got a graphics card, and not a program that plays one?"""
        if not self.isValid():
            return False
        n = self.context().functions().glGetString(0x1F01) or ""
        return not any(q in str(n).lower() for q in ("gdi generic", "llvmpipe", "softpipe", "swiftshader"))

    def showEvent(self, e):
        super().showEvent(e); self.shown()


class Sheet(QWidget):
    """The window as the processor draws it, where the other one does not work."""
    def __init__(self, draw_on, shown):
        super().__init__(None, FLAGS)
        self.setAttribute(Qt.WA_TranslucentBackground); self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.draw_on, self.shown = draw_on, shown

    def paintEvent(self, e):
        self.draw_on(self)

    def place(self, *r):
        self.setGeometry(*r)

    def works(self):
        return True

    def showEvent(self, e):
        self.shown()


class Overlay(QObject):
    def __init__(self, live, cfg, cmds, rect=None):
        """rect: fixed screen rectangle for replays; None follows the game window."""
        super().__init__()
        self.live, self.cfg, self.cmds, self.fixed, self.desk = live, cfg, cmds, rect, None        # desk: desk.Desk, the route
        self.note, self.checked, self.front = ("", 0), 0, True
        self.paint_ms, self.hidden, self.paints, self.since, self.rect = 0.0, None, 0, 0.0, None
        self.pane = (Glass if cfg["draw_on"] == "graphics card" else Sheet)(self.draw_on, self.fresh)
        self.timer = QTimer(self, timeout=self.tick)
        self.timer.start(250)
        self.beat = Beat(cfg["fps"])
        self.beat.go.connect(self.redraw)
        self.beat.start()

    def width(self):
        return self.pane.width()

    def height(self):
        return self.pane.height()

    def fresh(self):
        self.hidden, self.since = None, time.time(); self.hide_from_capture()

    def fall_back(self):
        """The graphics card cannot do it here, or its driver was started anew."""
        self.pane.hide()
        self.retired, self.pane = self.pane, Sheet(self.draw_on, self.fresh)        # kept: taking a window with a broken driver apart can end the program
        self.checked, self.rect = 0, None

    def hide_from_capture(self):
        """Screen capture must not see the overlay when the user says so, or when the mapper itself has to copy the screen."""
        h = not self.cfg["visible_in_recordings"] or getattr(getattr(self.live, "src", None), "way", "") == "screen"
        if h != self.hidden:
            self.hidden = h
            u32.SetWindowDisplayAffinity(wintypes.HWND(int(self.pane.winId())), 0x11 if h else 0)

    def say(self, text):
        self.note = (text, time.time() + max(2.5, len(text) / 15))

    def action(self, n):
        c = self.cfg
        if n == "overlay":
            c["overlay"] = not c["overlay"]
        elif n == "icons":
            c["icons"] = not c["icons"]; self.say("Showing icons" if c["icons"] else "Showing names")
        elif n == "show":
            c["show"] = SHOW[(SHOW.index(c["show"]) + 1) % 3]; self.say({"prospected": "Prospected rocks only", "all": "All mapped rocks", "none": "Markers off"}[c["show"]])
        elif n == "marker":
            c["marker"] = "bracket" if c["marker"] != "bracket" else "centre"; self.say("Brackets around the rocks" if c["marker"] == "bracket" else "Marks on the centres")
        elif n == "minimap":
            c["minimap"] = not c["minimap"]
        elif n == "route":
            c["route"] = not c["route"]; self.say("Route shown" if c["route"] else "Route hidden")
        elif n in ("next", "back") and self.desk is not None:
            self.desk.go(self.desk.k + (1 if n == "next" else -1))
        elif n == "mined":
            self.cmds.put(("mined", None)); self.say("Mined mark switched for the rock ahead")
        config.save(c)

    def tick(self):
        now = time.time()
        if now - self.checked > 0.2:                          # follow the game window
            self.checked = now
            if self.fixed is None:
                g = game_window()
                self.front = bool(g and g[2])
                if g:
                    x, y, w, h = view_of(g[1])
                    s = self.pane.devicePixelRatio()
                    r = (int(x / s), int(y / s), int(w / s), int(h / s))
                    if r != self.rect:
                        self.rect = r; self.pane.place(*r)
            elif self.rect != self.fixed:
                self.rect = self.fixed; self.pane.place(*self.fixed)
            want = self.cfg["overlay"] and self.front
            if want != self.pane.isVisible():
                self.pane.setVisible(want)
        if self.pane.isVisible():
            if time.time() - self.since > 1 and not self.pane.works():
                return self.fall_back()
            self.hide_from_capture()

    def redraw(self):
        if self.pane.isVisible():
            self.pane.update()

    def draw_on(self, pane):
        a = time.perf_counter()
        p = QPainter(pane)
        p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        now = time.time()
        self.paint(p, max(self.beat.shown(self.paint_ms / 1000), now))
        p.end()
        self.paints += 1
        self.paint_ms = 0.95 * self.paint_ms + 0.05 * (time.perf_counter() - a) * 1000

    def paint(self, p, now):
        w, h = self.width(), self.height()
        k = w / 2048
        if self.desk is not None and not self.desk.open:
            return draw.locked(p, self.desk.why, 14 * k, 14 * k, k * 1.1 * self.cfg["label_scale"])
        V = self.live.view(now)
        route = self.desk.now() if self.desk is not None else None
        if route:
            first = draw.path(p, route, self.live, self.cfg, now, (w, h), V)
            if first is not None:
                self.desk.follow(first)
        draw.rocks(p, self.live, self.cfg, now, (w, h), V)
        draw.status(p, self.live, self.cfg, now, 14 * k, 14 * k, k * 1.1 * self.cfg["label_scale"], self.desk.lines() if self.desk is not None else [])
        if self.cfg["minimap"]:
            draw.minimap(p, self.live, self.cfg, now, w - 250 * k, 12 * k, 236 * k, route, V)
        if now < self.note[1]:
            r = QRectF(w / 2 - 260 * k, 60 * k, 520 * k, 34 * k)
            p.setPen(Qt.NoPen); p.setBrush(draw.BACK); p.drawRoundedRect(r, 6, 6)
            p.setPen(draw.TEXT); p.setFont(draw.font(17 * k, True)); p.drawText(r, Qt.AlignCenter, self.note[0])


def icon():
    m = QPixmap(64, 64); m.fill(Qt.transparent)
    p = QPainter(m); p.setRenderHint(QPainter.Antialiasing)
    draw.bracket(p, 32, 32, 28, draw.FRESH, 5); draw.badge(p, 32, 32, 34, "Platinum"); p.end()
    return QIcon(m)


class Tray(QSystemTrayIcon):
    def __init__(self, overlay, open_atlas, open_website, open_account, open_server, quit_, open_wanted=None, keys=None):
        super().__init__(icon())
        k = keys or overlay.cfg["keys"]
        m = self.menu = QMenu()
        for t, f in ((f"Show / hide overlay\t{k['overlay']}", lambda: overlay.action("overlay")), (f"Icons / names\t{k['icons']}", lambda: overlay.action("icons")),
                     (f"Which rocks\t{k['show']}", lambda: overlay.action("show")), (f"Centre marks / brackets\t{k['marker']}", lambda: overlay.action("marker")), (f"Mini-map\t{k['minimap']}", lambda: overlay.action("minimap")),
                     (f"Show / hide route\t{k['route']}", lambda: overlay.action("route")), (f"Next rock of the route\t{k['next']}", lambda: overlay.action("next")), (f"Rock before\t{k['back']}", lambda: overlay.action("back")),
                     ("Minerals to look for...", open_wanted), (f"Atlas...\t{k['atlas']}", open_atlas), ("Open the map website", open_website), ("Account...", open_account), ("Map server...", open_server), ("Quit", quit_)):
            a = QAction(t, m); a.triggered.connect(f); m.addAction(a)
        self.setContextMenu(m)
        self.setToolTip("ED-AMC - Elite Dangerous Advanced Mining Computer")
        self.activated.connect(lambda r: open_atlas() if r == QSystemTrayIcon.DoubleClick else None)
        self.newer = None
        self.show()

    def offer(self, version, get, must=False):
        """There is a newer version: say so once, and keep a way to it at the top of the menu. Nothing is fetched or installed before the player says so."""
        if self.newer is None:
            self.newer = QAction(self.menu); self.newer.triggered.connect(lambda: self.get())
            self.menu.insertAction(self.menu.actions()[0], self.newer)
        self.get = get; self.newer.setText(f"Update to version {version}...")
        self.showMessage("ED-AMC", f"Update required: ED-AMC needs version {version} to stay connected. Right-click the tray icon to update." if must else f"Version {version} is available. Right-click the tray icon to update.")
