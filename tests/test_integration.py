import pytest
from scripts.run_demo import create_run


@pytest.mark.parametrize("name", ["open", "corridor", "cluttered"])
def test_expert_navigation_seed31(name):
    world, path, expert, sim = create_run(name, 31, 1800)
    while sim.status == "running":
        sim.step(expert.act(sim.robot))
    assert sim.status == "success", f"{name}: {sim.outcome()}"
