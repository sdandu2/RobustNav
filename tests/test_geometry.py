import math
from robustnav.geometry import Rect, circle_rect_overlap, ray_rect_distance
from robustnav.robot import RobotState, Command, propagate
from robustnav.world import make_world


def test_unicycle_straight():
    result = propagate(RobotState(1.0, 1.0, 0.0), Command(0.5, 0.0))
    assert math.isclose(result.x, 1.05)
    assert math.isclose(result.y, 1.0)


def test_unicycle_turn():
    result = propagate(RobotState(1.0, 1.0), Command(0.0, 1.0))
    assert math.isclose(result.theta, 0.1)


def test_circle_rect_and_ray():
    box = Rect(2, 1, 1, 1)
    assert circle_rect_overlap(1.9, 1.5, 0.2, box)
    assert not circle_rect_overlap(0.0, 0.0, 0.2, box)
    assert math.isclose(ray_rect_distance(0, 1.5, 1, 0, box), 2.0)
    assert ray_rect_distance(0, 3.0, 1, 0, box) == math.inf


def test_worlds_start_goal_free():
    for name in ("open", "corridor", "cluttered"):
        world = make_world(name, seed=31)
        assert not world.collides(*world.start)
        assert not world.collides(*world.goal)
