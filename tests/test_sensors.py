import math
from robustnav.sensors import measure, normalized
from robustnav.robot import RobotState
from robustnav.world import World
from robustnav.geometry import Rect


def test_twelve_readings_wall_distance():
    world = World("test", 10.0, 10.0, (1.0, 5.0), (8.0, 5.0), ())
    state = RobotState(1, 5, theta=0)
    distances = measure(world, state)
    assert len(distances) == 12
    assert math.isclose(distances[6], 1.0)
    assert math.isclose(distances[0], 3.0)
    obs = normalized(world, state)
    assert obs.shape == (12,)
    assert obs.min() >= 0 and obs.max() <= 1


def test_sensor_detects_obstacle():
    world = World("test", 10, 10, (2, 5), (8, 5), (Rect(3, 4, 1, 2),))
    assert math.isclose(measure(world, RobotState(2, 5))[0], 1.0)
