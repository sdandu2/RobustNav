"""Deterministic waypoint-following expert (not machine learning)."""
import math
from .robot import Command, RobotState
from .geometry import wrap_angle


class WaypointExpert:
    def __init__(self, path: list[tuple[float, float]]):
        if len(path) < 2:
            raise ValueError("Need a start and a goal waypoint")
        self.path = path
        self.index = 1

    @property
    def target(self):
        return self.path[min(self.index, len(self.path) - 1)]

    def advance(self, robot: RobotState):
        while self.index < len(self.path) - 1 and math.dist((robot.x, robot.y), self.target) < 0.18:
            self.index += 1
        return self.target

    def act(self, robot: RobotState) -> Command:
        target = self.advance(robot)
        distance = math.dist((robot.x, robot.y), target)
        if distance < 0.23 and self.index == len(self.path) - 1:
            return Command(0.0, 0.0)
        desired = math.atan2(target[1] - robot.y, target[0] - robot.x)
        error = wrap_angle(desired - robot.theta)
        # Turn in place for sharp heading errors to avoid cutting corners.
        if abs(error) > 0.65:
            v = 0.0
        else:
            v = min(0.75, 1.5 * distance) * max(0.22, 1.0 - abs(error) / 0.85)
        omega = max(-2.4, min(2.4, 2.8 * error))
        return Command(v, omega)
