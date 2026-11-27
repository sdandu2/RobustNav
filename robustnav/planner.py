"""Eight-connected A* on a robot-radius-inflated grid."""
import heapq
import math
from .world import World


class AStarPlanner:
    def __init__(self, resolution: float = 0.16, clearance: float = 0.13):
        self.resolution = resolution
        self.clearance = clearance

    def plan(self, world: World) -> list[tuple[float, float]]:
        resolution = self.resolution
        cols = math.ceil(world.width / resolution)
        rows = math.ceil(world.height / resolution)

        def to_cell(point):
            return (min(cols - 1, int(point[0] / resolution)),
                    min(rows - 1, int(point[1] / resolution)))

        def to_point(cell):
            return ((cell[0] + 0.5) * resolution, (cell[1] + 0.5) * resolution)

        blocked = [[world.collides(*to_point((x, y)), self.clearance)
                    for y in range(rows)] for x in range(cols)]

        def free(cell):
            x, y = cell
            return 0 <= x < cols and 0 <= y < rows and not blocked[x][y]

        start, goal = to_cell(world.start), to_cell(world.goal)
        if not (free(start) and free(goal)):
            raise ValueError("Start or goal obstructed after inflation")
        heap = [(0.0, 0.0, start)]
        costs = {start: 0.0}
        parent = {}
        reached = False

        while heap:
            _, popped_g, current = heapq.heappop(heap)
            if popped_g > costs[current] + 1e-12:
                continue
            if current == goal:
                reached = True
                break
            cx, cy = current
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    target = cx + dx, cy + dy
                    if not free(target):
                        continue
                    if dx != 0 and dy != 0 and (not free((cx + dx, cy)) or not free((cx, cy + dy))):
                        continue
                    g = costs[current] + math.hypot(dx, dy) * resolution
                    if g < costs.get(target, math.inf):
                        costs[target] = g
                        parent[target] = current
                        hx = (goal[0] - target[0]) * resolution
                        hy = (goal[1] - target[1]) * resolution
                        heapq.heappush(heap, (g + math.hypot(hx, hy), g, target))

        if not reached:
            raise ValueError(f"No A* path in {world.name} map")
        nodes = [goal]
        while nodes[-1] != start:
            nodes.append(parent[nodes[-1]])
        nodes.reverse()
        route = [world.start] + [to_point(cell) for cell in nodes[1:-1]] + [world.goal]
        result = self._smooth(world, route)
        if not all(self._safe_segment(world, p, q) for p, q in zip(result, result[1:])):
            raise ValueError("Unsafe continuous route")
        return result

    def _safe_segment(self, world, p, q):
        length = math.dist(p, q)
        pieces = max(1, math.ceil(length / 0.04))
        for k in range(pieces + 1):
            t = k / pieces
            x = p[0] * (1 - t) + q[0] * t
            y = p[1] * (1 - t) + q[1] * t
            if world.collides(x, y, self.clearance):
                return False
        return True

    def _smooth(self, world, route):
        if len(route) <= 2:
            return route
        # Skip unnecessary grid waypoints only when the entire continuous
        # shortcut retains robot-radius clearance.
        smooth = [route[0]]
        i = 0
        while i < len(route) - 1:
            j = len(route) - 1
            while j > i + 1 and not self._safe_segment(world, route[i], route[j]):
                j -= 1
            smooth.append(route[j])
            i = j
        return smooth
