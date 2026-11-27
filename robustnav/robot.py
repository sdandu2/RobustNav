"""Simplified differential-drive (unicycle) dynamics."""
from dataclasses import dataclass
import math
from .geometry import wrap_angle


@dataclass(frozen=True)
class Command:
    v: float
    omega: float


@dataclass(frozen=True)
class RobotState:
    x: float
    y: float
    theta: float = 0.0
    v: float = 0.0
    omega: float = 0.0


def propagate(state: RobotState, command: Command, dt: float = 0.1,
              v_max: float = 0.8, omega_max: float = 2.4) -> RobotState:
    if dt <= 0:
        raise ValueError("dt must be positive")
    v = min(max(float(command.v), 0.0), v_max)
    omega = min(max(float(command.omega), -omega_max), omega_max)
    return RobotState(
        x=state.x + v * math.cos(state.theta) * dt,
        y=state.y + v * math.sin(state.theta) * dt,
        theta=wrap_angle(state.theta + omega * dt),
        v=v,
        omega=omega,
    )
