"""Frame sources. All frames leave here as BGR in the canonical 2048x1152 geometry, whatever the game's resolution:
the vertical field of view is what the game fixes, so scale by height and take the central 16:9 part."""
import ctypes
import time
from ctypes import wintypes
import cv2
from edmapper.camera import H, W

USED = 1010                       # rows below this hold nothing we need
TITLE = "Elite - Dangerous (CLIENT)"
u32 = ctypes.windll.user32
u32.FindWindowW.restype = u32.GetForegroundWindow.restype = u32.GetWindow.restype = wintypes.HWND


def game_window():
    """(handle, (left, top, width, height) of the client area, is in front) or None."""
    h = u32.FindWindowW(None, TITLE)
    if not h or u32.IsIconic(h):
        return None
    r, p = wintypes.RECT(), wintypes.POINT(0, 0)
    u32.GetClientRect(h, ctypes.byref(r))
    u32.ClientToScreen(h, ctypes.byref(p))
    return (h, (p.x, p.y, r.right, r.bottom), u32.GetForegroundWindow() == h) if r.right > 600 else None


def view_of(rect):
    """Central 16:9 part of the game window: (left, top, width, height) in screen pixels."""
    x, y, w, h = rect
    vw = min(w, int(round(h * W / H)))
    return x + (w - vw) // 2, y, vw, h


def covered(h, rect):
    """Is another window lying over a good part of this one? (Our own overlay lets clicks through and does not count.)"""
    x, y, w, hh = rect
    r, cloak, n = wintypes.RECT(), wintypes.DWORD(), 0
    k = u32.GetWindow(wintypes.HWND(h), 3)                    # the next one above
    while k and n < 500:
        n += 1
        if u32.IsWindowVisible(wintypes.HWND(k)) and not u32.IsIconic(wintypes.HWND(k)) and not u32.GetWindowLongW(wintypes.HWND(k), -20) & 0x20:
            cloak.value = 0
            ctypes.windll.dwmapi.DwmGetWindowAttribute(wintypes.HWND(k), 14, ctypes.byref(cloak), 4)
            u32.GetWindowRect(wintypes.HWND(k), ctypes.byref(r))
            a = max(0, min(r.right, x + w) - max(r.left, x)) * max(0, min(r.bottom, y + hh) - max(r.top, y))
            if not cloak.value and a > 0.02 * w * hh:
                return True
        k = u32.GetWindow(wintypes.HWND(k), 3)
    return False


class Screen:
    """Pictures of the game's window. Windows hands them out per window, so whatever lies on top is not in them. Where that is not to be had
    (`way` = "screen"), the part of the screen is copied instead, and only while the game is in front with nothing over it."""
    live = True

    def __init__(self, way="window", log=lambda what: None):
        self.way, self.log, self.win, self.cam, self.since = way, log, None, None, None

    def _window(self, g, view):
        if self.win is None or self.win.hwnd != g[0]:
            self._drop()
            from .window import Window
            self.win, self.since = Window(g[0]), time.time()
        r = self.win.grab(view)
        if r is not None:
            self.since = None
        elif self.since is not None and g[2] and time.time() - self.since > 4:
            raise RuntimeError("the window gives no pictures")
        return r

    def _screen(self, g, view):
        if not g[2] or covered(g[0], view):
            return None
        if self.cam is None:
            import dxcam
            self.cam = dxcam.create(output_color="BGRA")
        x, y, w, h = view
        f = self.cam.grab(region=(max(x, 0), max(y, 0), min(x + w, self.cam.width), min(y + h, self.cam.height)))
        t = time.time()
        g = game_window()                                     # still in front? switching takes a moment on the screen
        return (t, f) if f is not None and g and g[2] else None

    def grab(self):
        """(time, frame) or None when nothing new was drawn."""
        g = game_window()
        if g is None:
            return None
        x, y, w, h = view_of(g[1])
        view = (x, y, w, int(h * USED / H))
        if self.way == "window":
            try:
                r = self._window(g, view)
            except Exception as e:
                if self.win is not None and not u32.IsWindow(wintypes.HWND(self.win.hwnd)):
                    self._drop()                              # the game was closed in this very moment
                    return None
                self.way = "screen"; self.log(f"no window capture, copying the screen instead ({type(e).__name__}: {e})")
                self._drop()
                return None
        else:
            r = self._screen(g, view)
        if r is None:
            return None
        s = H / h
        f = cv2.resize(r[1], (W, USED), interpolation=cv2.INTER_AREA if s < 0.75 else cv2.INTER_LINEAR)
        return r[0], cv2.cvtColor(f, cv2.COLOR_BGRA2BGR)

    def _drop(self):
        if self.win is not None:
            w, self.win = self.win, None
            try:
                w.close()
            except Exception:
                pass

    def close(self):
        self._drop()
        if self.cam is not None:
            self.cam.release()


class Video:
    """Plays a recording in real time as if it were the game (for testing without the game)."""
    live = False

    def __init__(self, path, start=0.0, speed=1.0):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 60
        self.n = int(start * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.n)
        self.first, self.t0, self.speed, self.last, self.over = self.n, None, speed, None, False

    def grab(self):
        now = time.time()
        if self.t0 is None:
            self.t0 = now
        want = self.first + int((now - self.t0) * self.fps * self.speed)
        if want <= self.n:
            return None
        while self.n < want:
            if not self.cap.grab():
                self.over = True
                return None
            self.n += 1
        ok, f = self.cap.retrieve()
        if not ok:
            return None
        if f.shape[:2] != (H, W):
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        self.last = f
        return self.t0 + (self.n - self.first) / self.fps / self.speed, f[:USED]

    def close(self):
        self.cap.release()
