"""Reproducible open, corridor and cluttered obstacle layouts."""
from dataclasses import dataclass
import random
from .geometry import Rect, circle_rect_overlap


@dataclass(frozen=True)
class World:
    name: str
    width: float
    height: float
    start: tuple[float, float]
    goal: tuple[float, float]
    obstacles: tuple[Rect, ...]
    robot_radius: float = 0.18
    initial_heading: float = 0.0

    def collides(self, x: float, y: float, extra_clearance: float = 0.0) -> bool:
        r = self.robot_radius + extra_clearance
        if x <= r or y <= r or x >= self.width - r or y >= self.height - r:
            return True
        return any(circle_rect_overlap(x, y, r, box) for box in self.obstacles)


def make_world(name: str = "open", seed: int = 31) -> World:
    """Three map families with small seed-controlled obstacle variations."""
    rng = random.Random(seed)
    width, height = 12.0, 8.0
    start, goal = (0.9, 4.0), (11.1, 4.0)

    def shifted(x, y, w, h, jitter=0.16):
        return Rect(x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter), w, h)

    if name == "open":
        obstacles = (
            shifted(3.0, 1.1, 1.05, 1.5),
            shifted(5.1, 5.4, 1.1, 1.4),
            shifted(8.1, 1.7, 1.0, 1.5),
        )
    elif name == "corridor":
        # A continuous traversable central corridor 1.5m wide.
        obstacles = (
            Rect(2.3, 0.5, 7.2, 2.7),
            Rect(2.3, 4.75, 7.2, 2.75),
        )
    elif name == "cluttered":
        obstacles = (
            shifted(2.4, 0.8, 1.0, 2.4),
            shifted(3.5, 4.8, 1.5, 2.1),
            shifted(5.7, 1.4, 1.25, 2.25),
            shifted(7.4, 4.2, 1.4, 2.2),
            shifted(9.7, 1.5, 1.0, 2.3),
        )
    else:
        raise ValueError(f"Unknown map '{name}'. Choose open, corridor or cluttered.")

    world = World(name, width, height, start, goal, obstacles)
    assert not world.collides(*start) and not world.collides(*goal)
    return world
