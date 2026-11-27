"""Launch a graphical demo or a deterministic headless run."""
import argparse
import json
from pathlib import Path
from robustnav.world import make_world
from robustnav.planner import AStarPlanner
from robustnav.controller import WaypointExpert
from robustnav.simulator import Simulator


def create_run(map_name: str, seed: int, max_steps: int):
    world = make_world(map_name, seed)
    path = AStarPlanner().plan(world)
    return world, path, WaypointExpert(path), Simulator(world, max_steps=max_steps)


def main():
    parser = argparse.ArgumentParser(description="RobustNav Phase 1 demo")
    parser.add_argument("--map", choices=["open", "corridor", "cluttered"], default="open")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--mode", choices=["visual", "headless"], default="visual")
    parser.add_argument("--max-steps", type=int, default=1800)
    parser.add_argument("--window-scale", type=float, default=1.0, help="Scale the visual window (e.g., 0.75 or 0.60)")
    args = parser.parse_args()
    world, path, expert, sim = create_run(args.map, args.seed, args.max_steps)
    print(f"Map={world.name} seed={args.seed} obstacles={len(world.obstacles)} waypoints={len(path)}")
    if args.mode == "visual":
        from robustnav.renderer import run_window
        run_window(world, sim, expert, path, args.seed, window_scale=args.window_scale)
    else:
        while sim.status == "running":
            sim.step(expert.act(sim.robot))
    result = {"map": args.map, "seed": args.seed, "waypoints": len(path), **vars(sim.outcome())}
    print(json.dumps(result, indent=2))
    if args.mode == "headless":
        folder = Path("reports/phase1/logs")
        folder.mkdir(parents=True, exist_ok=True)
        outfile = folder / f"demo_{args.map}_seed{args.seed}.json"
        outfile.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Log saved: {outfile}")
    return 0 if sim.status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
