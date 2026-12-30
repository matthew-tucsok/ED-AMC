"""Small geometry helpers."""
import numpy as np


def rot(w):
    """Rotation matrix for a turn about the axis w by |w| radians."""
    a = np.linalg.norm(w)
    if a < 1e-15:
        return np.eye(3)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / a
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def seen_from(rocks, C):
    """Rocks as seen from C: (unit directions, distances, error across the line of sight, error along it), all but the first in metres."""
    v = np.array([q.X for q in rocks]).reshape(-1, 3) - C
    n = np.maximum(np.linalg.norm(v, axis=1), 1.0)
    u = v / n[:, None]
    K = np.array([q.spread() for q in rocks]).reshape(-1, 3, 3)
    P = np.eye(3) - u[:, :, None] * u[:, None, :]
    return u, n, np.sqrt(np.maximum(np.linalg.eigvalsh(P @ K @ P)[:, -1], 0)), np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", u, K, u), 0))
