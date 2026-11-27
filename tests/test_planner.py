import math
import pytest
from robustnav.world import World, make_world
from robustnav.geometry import Rect
from robustnav.planner import AStarPlanner
from robustnav.simulator import Simulator


@pytest.mark.parametrize("kind", ["open", "corridor", "cluttered"])
def test_planner_collision_safe(kind):
    world = make_world(kind, seed=31)
    planner = AStarPlanner()
    path = planner.plan(world)
    assert path[0] == world.start and path[-1] == world.goal
    assert all(planner._safe_segment(world, p, q) for p, q in zip(path, path[1:]))


def test_blocked_world_no_route():
    world = World("blocked", 6, 5, (1, 2.5), (5, 2.5), (Rect(2.7, 0, 0.6, 5),))
    with pytest.raises(ValueError, match="No A\\* path"):
        AStarPlanner().plan(world)


def test_observation_contract():
    world = make_world("open", 31)
    obs = Simulator(world).observe(world.goal)
    assert obs.shape == (15,)
    assert -1 <= obs.min() <= 1
    assert obs.max() <= 1
