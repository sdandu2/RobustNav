"""Obstacle geometry; all coordinates are measured in meters."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def right(self):
        return self.x + self.w

    @property
    def bottom(self):
        return self.y + self.h

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x <= self.right and self.y <= y <= self.bottom


def circle_rect_overlap(x: float, y: float, radius: float, rect: Rect) -> bool:
    closest_x = min(max(x, rect.x), rect.right)
    closest_y = min(max(y, rect.y), rect.bottom)
    return (x - closest_x)**2 + (y - closest_y)**2 <= radius**2


def ray_rect_distance(x: float, y: float, dx: float, dy: float, rect: Rect) -> float:
    """Distance to first ray entry into an axis-aligned box; inf if no hit."""
    t_enter, t_exit = -math.inf, math.inf
    for pos, direction, lo, hi in ((x, dx, rect.x, rect.right), (y, dy, rect.y, rect.bottom)):
        if abs(direction) < 1e-12:
            if not (lo <= pos <= hi):
                return math.inf
            continue
        near = (lo - pos) / direction
        far = (hi - pos) / direction
        if near > far:
            near, far = far, near
        t_enter = max(t_enter, near)
        t_exit = min(t_exit, far)
        if t_enter > t_exit:
            return math.inf
    if t_exit < 0:
        return math.inf
    return max(0.0, t_enter)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi
