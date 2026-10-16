"""Shared geometry in normalised coordinates (defending goal centre at (-L/2, 0))."""
from __future__ import annotations

import numpy as np


def goal_side_point(px, py, offset: float, pitch_length: float):
    """Point `offset` metres from (px, py) toward the defending goal centre."""
    gx, gy = -pitch_length / 2 - np.asarray(px, float), -np.asarray(py, float)
    n = np.maximum(np.hypot(gx, gy), 1e-9)
    return px + offset * gx / n, py + offset * gy / n


def segment_projection(ax, ay, bx, by, px, py):
    """Fraction s along segment a->b of the closest point to p, and p's distance to the line.

    s is unclipped, so 0 < s < 1 means p lies between a and b along the segment.
    """
    dx, dy = bx - ax, by - ay
    s = ((px - ax) * dx + (py - ay) * dy) / np.maximum(dx * dx + dy * dy, 1e-9)
    cx, cy = ax + s * dx, ay + s * dy
    return s, np.hypot(px - cx, py - cy)


def closest_on_segment(ax, ay, bx, by, px, py):
    """Closest point to p on the closed segment a->b."""
    s, _ = segment_projection(ax, ay, bx, by, px, py)
    s = np.clip(s, 0.0, 1.0)
    return ax + s * (bx - ax), ay + s * (by - ay)


def diagonal_cover_point(qx, qy, px, py, offset: float, angle_deg: float, pitch_length: float):
    """Cover point `offset` m from presser q, rotated `angle_deg` off the q -> goal line
    toward the side of the coverer p (decided per frame)."""
    gx, gy = -pitch_length / 2 - np.asarray(qx, float), -np.asarray(qy, float)
    n = np.maximum(np.hypot(gx, gy), 1e-9)
    ux, uy = gx / n, gy / n
    side = np.sign(ux * (py - qy) - uy * (px - qx))       # +1: coverer left of q -> goal
    side = np.where(side == 0, 1.0, side)
    a = np.radians(angle_deg) * side
    rx, ry = ux * np.cos(a) - uy * np.sin(a), ux * np.sin(a) + uy * np.cos(a)
    return qx + offset * rx, qy + offset * ry
