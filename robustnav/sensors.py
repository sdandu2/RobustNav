"""Twelve 360-degree distance sensors based on analytical ray casting."""
import math
import numpy as np
from .geometry import Rect, ray_rect_distance
from .robot import RobotState
from .world import World

NUM_RAYS = 12
MAX_DISTANCE = 3.0


def measure(world: World, state: RobotState, max_distance: float = MAX_DISTANCE) -> np.ndarray:
    distances = np.full(NUM_RAYS, max_distance, dtype=np.float64)
    bounds = Rect(0.0, 0.0, world.width, world.height)
    for i in range(NUM_RAYS):
        angle = state.theta + 2.0 * math.pi * i / NUM_RAYS
        dx, dy = math.cos(angle), math.sin(angle)
        # Ray origin at robot center. Since we start within the world rectangle,
        # ray-box EXIT is found by checking each of the four outer boundaries.
        wall_distances = []
        if dx > 1e-12:
            wall_distances.append((bounds.right - state.x) / dx)
        elif dx < -1e-12:
            wall_distances.append((bounds.x - state.x) / dx)
        if dy > 1e-12:
            wall_distances.append((bounds.bottom - state.y) / dy)
        elif dy < -1e-12:
            wall_distances.append((bounds.y - state.y) / dy)
        d = min(max_distance, *wall_distances)
        for obstacle in world.obstacles:
            d = min(d, ray_rect_distance(state.x, state.y, dx, dy, obstacle))
        distances[i] = max(0.0, d)
    return distances


def normalized(world: World, state: RobotState) -> np.ndarray:
    """Valid readings always lie in [0,1]; future dropout sentinel is -1."""
    return (measure(world, state) / MAX_DISTANCE).astype(np.float32)
