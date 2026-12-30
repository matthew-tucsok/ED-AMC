"""Pictures of one window, whatever lies on top of it (Windows.Graphics.Capture through the parts dxcam brings along).
Other windows and our own overlay are never in them, and they keep coming while the window is covered or not in front."""
import ctypes
import time
from ctypes import wintypes
import numpy as np
import dxcam
from dxcam._libs.d3d11 import D3D11_BOX
from dxcam.core.stagesurf import StageSurface
from dxcam.core.winrt_duplicator import WinRTDuplicator, _WinRTCaptureBindings
from winrt.windows.graphics.capture.interop import create_for_window

ctypes.windll.ole32.CoIncrementMTAUsage(ctypes.byref(ctypes.c_void_p()))      # Windows makes the pictures on threads of its own, which need this to exist


def origin(h):
    """Top left corner of what the capture shows of a window (its visible frame), in screen pixels."""
    r = wintypes.RECT()
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(wintypes.HWND(h), 9, ctypes.byref(r), ctypes.sizeof(r)):
        ctypes.windll.user32.GetWindowRect(wintypes.HWND(h), ctypes.byref(r))
    return r.left, r.top


class _Item(WinRTDuplicator):
    """dxcam's monitor capture, pointed at a window."""
    hwnd = 0

    def _create_capture_session(self, output, device):
        load = _WinRTCaptureBindings.load
        b = load()
        object.__setattr__(b, "create_for_monitor", lambda _: create_for_window(self.hwnd))
        _WinRTCaptureBindings.load = lambda: b
        try:
            super()._create_capture_session(output, device)
        finally:
            _WinRTCaptureBindings.load = load
        s = self._capture_item.size
        self.size = (int(s.width), int(s.height))

    def _register_frame_arrived_event(self):
        """No callback: Windows makes it on a thread of its own, which crashed the program. The tracker asks often enough."""

    def _frame_size_mismatch(self, frame):
        s = (int(frame.content_size.width), int(frame.content_size.height))
        if s == self.size:
            return False
        self.size = s
        return True


class Window:
    def __init__(self, hwnd, fps=60):
        self.cam = dxcam.create(output_color="BGRA")               # for its device; its own screen capture stays unused
        self.hwnd, self.out, self.dev = hwnd, self.cam._output, self.cam._device
        self.item = type("Item", (_Item,), dict(hwnd=hwnd, _resolve_bool_env=lambda s, n: False,      # no mouse pointer, no yellow border
                                                _resolve_min_update_interval_seconds=lambda s: 0.8 / fps))(output=self.out, device=self.dev)
        self.stage = StageSurface(output=self.out, device=self.dev)

    def grab(self, rect):
        """(time the picture was put together, BGRA copy of the part `rect` = left, top, width, height in screen pixels) or None."""
        d = self.item
        if not d.update_frame(wait_for_frame=True) or not d.updated:
            return None
        try:
            ox, oy = origin(self.hwnd)
            W, H = d.size
            x0, y0 = max(rect[0] - ox, 0), max(rect[1] - oy, 0)
            x1, y1 = min(rect[0] - ox + rect[2], W), min(rect[1] - oy + rect[3], H)
            if x1 - x0 < 64 or y1 - y0 < 64:
                return None
            if (self.stage.width, self.stage.height) != (x1 - x0, y1 - y0):
                self.stage.release()
                self.stage.rebuild(self.out, self.dev, (x1 - x0, y1 - y0))
            box = D3D11_BOX(); box.left, box.top, box.right, box.bottom, box.front, box.back = x0, y0, x1, y1, 0, 1
            d.enter_multithread()
            try:
                self.dev.im_context.CopySubresourceRegion(self.stage.texture, 0, 0, 0, 0, d.texture, 0, ctypes.byref(box))
            finally:
                d.leave_multithread()
            age = time.perf_counter() - d.latest_frame_time       # both count from the start of the computer
            m = self.stage.map()
            try:
                h, w = y1 - y0, x1 - x0
                f = np.ctypeslib.as_array(ctypes.cast(m.pBits, ctypes.POINTER(ctypes.c_ubyte)), (h, m.Pitch))[:, :w * 4].reshape(h, w, 4).copy()
            finally:
                self.stage.unmap()
            return time.time() - (age if 0 <= age < 0.25 else 0.0), f
        finally:
            d.release_frame()

    def close(self):
        self.item.release(); self.stage.release(); self.cam.release()
