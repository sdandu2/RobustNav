"""One physics engine for both Pygame rendering and headless runs."""
from dataclasses import dataclass
import math
import numpy as np
from .robot import Command, RobotState, propagate
from .world import World
from .sensors import normalized
from .geometry import wrap_angle


@dataclass
class Outcome:
    status: str
    steps: int
    traveled: float
    elapsed_seconds: float


class Simulator:
    def __init__(self, world: World, dt: float = 0.1, max_steps: int = 1800):
        self.world = world
        self.dt = dt
        self.max_steps = max_steps
        self.robot = RobotState(*world.start, theta=world.initial_heading)
        self.trail = [(self.robot.x, self.robot.y)]
        self.steps = 0
        self.traveled = 0.0
        self.status = "running"

    def observe(self, waypoint: tuple[float, float]) -> np.ndarray:
        """Stable 15-dimensional interface for future behavior cloning."""
        x, y = self.robot.x, self.robot.y
        d = math.dist((x, y), waypoint)
        heading = math.atan2(waypoint[1] - y, waypoint[0] - x)
        return np.concatenate((normalized(self.world, self.robot), np.array([
            min(d / 3.0, 1.0),
            wrap_angle(heading - self.robot.theta) / math.pi,
            self.robot.v / 0.8,
        ], dtype=np.float32)))

    def step(self, command: Command) -> str:
        if self.status != "running":
            return self.status
        if not (math.isfinite(command.v) and math.isfinite(command.omega)):
            raise ValueError("Non-finite action")
        # Move in substeps to prevent tunneling through thin obstacles.
        pieces = 5
        candidate = self.robot
        for _ in range(pieces):
            next_state = propagate(candidate, command, dt=self.dt / pieces)
            if self.world.collides(next_state.x, next_state.y):
                self.status = "collision"
                self.steps += 1
                return self.status
            candidate = next_state
        self.traveled += math.dist((self.robot.x, self.robot.y), (candidate.x, candidate.y))
        self.robot = candidate
        self.trail.append((self.robot.x, self.robot.y))
        self.steps += 1
        if math.dist((self.robot.x, self.robot.y), self.world.goal) <= 0.23:
            self.status = "success"
        elif self.steps >= self.max_steps:
            self.status = "timeout"
        return self.status

    def outcome(self) -> Outcome:
        return Outcome(self.status, self.steps, round(self.traveled, 4), round(self.steps * self.dt, 3))
