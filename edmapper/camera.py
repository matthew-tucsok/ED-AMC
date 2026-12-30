"""Pinhole camera at the canonical 2048x1152 processing size. Camera axes: x right, y down, z forward."""
import os
import re
from pathlib import Path
import numpy as np

W, H = 2048, 1152
CENTER = np.array([(W - 1) / 2, (H - 1) / 2])


def game_vfov():
    """Vertical field of view from the game's own settings (degrees)."""
    p = Path(os.environ.get("LOCALAPPDATA", "")) / "Frontier Developments/Elite Dangerous/Options/Graphics/Settings.xml"
    try:
        return float(re.search(r"<FOV>([\d.]+)</FOV>", p.read_text(errors="ignore")).group(1))
    except (OSError, AttributeError):
        return 60.0


F = H / 2 / np.tan(np.radians(game_vfov() / 2))


def rays(uv):
    """Unit view directions (n,3) of pixels (n,2)."""
    uv = np.asarray(uv, float).reshape(-1, 2)
    d = np.c_[(uv - CENTER) / F, np.ones(len(uv))]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def project(d):
    """Pixels (n,2) and an in-front flag for camera-frame points or directions (n,3)."""
    d = np.asarray(d, float).reshape(-1, 3)
    z = np.where(d[:, 2] > 1e-6, d[:, 2], np.nan)
    return d[:, :2] / z[:, None] * F + CENTER, d[:, 2] > 1e-6
