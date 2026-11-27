"""Generate evidence figures from actual simulated expert trajectories."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from scripts.run_demo import create_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args()
    output = Path("reports/phase1/figures")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("open", "corridor", "cluttered"):
        world, path, expert, sim = create_run(name, args.seed, 1800)
        while sim.status == "running":
            sim.step(expert.act(sim.robot))
        fig, ax = plt.subplots(figsize=(10.5, 6.3))
        fig.patch.set_facecolor("#101c2e")
        ax.set_facecolor("#17273b")
        ax.set_xlim(0, world.width)
        ax.set_ylim(world.height, 0)
        ax.set_aspect("equal")
        for rect in world.obstacles:
            ax.add_patch(Rectangle((rect.x, rect.y), rect.w, rect.h,
                                   facecolor="#697d93", edgecolor="#b1c3d3", linewidth=1.0))
        px, py = zip(*path)
        ax.plot(px, py, color="#4a9ff2", linewidth=2.1, linestyle="--", label="A* planned route")
        tx, ty = zip(*sim.trail)
        ax.plot(tx, ty, color="#f4bf62", linewidth=2.2, label="Executed trajectory")
        ax.scatter(*world.start, s=80, c="#a9c5db", marker="o", label="Start", zorder=5)
        ax.scatter(*world.goal, s=170, facecolors="none", edgecolors="#55dda7", linewidth=2.5,
                   label="Goal", zorder=5)
        ax.add_patch(Circle((sim.robot.x, sim.robot.y), world.robot_radius,
                            facecolor="#7cb5f7", edgecolor="white", linewidth=1.1, zorder=6))
        ax.set_title(f"RobustNav | {name.title()} | seed={args.seed} | {sim.status.upper()} | "
                     f"{sim.steps} steps | {sim.traveled:.2f} m", color="white", pad=13)
        ax.set_xlabel("x (m)", color="#cfdeec")
        ax.set_ylabel("y (m)", color="#cfdeec")
        ax.tick_params(colors="#bbcbdd")
        for spine in ax.spines.values():
            spine.set_edgecolor("#678099")
        legend = ax.legend(loc="lower left", facecolor="#243950", edgecolor="#597087")
        for text in legend.get_texts():
            text.set_color("#eef4fb")
        fig.tight_layout()
        target = output / f"{name}_seed{args.seed}_trajectory.png"
        fig.savefig(target, dpi=145, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"Saved: {target}")


if __name__ == "__main__":
    main()
