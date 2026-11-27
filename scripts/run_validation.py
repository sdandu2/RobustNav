"""Reproducible Phase 1 integration evidence (without opening Pygame)."""
import argparse
import csv
import json
from pathlib import Path
from scripts.run_demo import create_run

MAPS = ("open", "corridor", "cluttered")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[31, 32, 33])
    parser.add_argument("--max-steps", type=int, default=1800)
    args = parser.parse_args()
    folder = Path("reports/phase1/logs")
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for map_name in MAPS:
        for seed in args.seeds:
            world, path, expert, sim = create_run(map_name, seed, args.max_steps)
            while sim.status == "running":
                sim.step(expert.act(sim.robot))
            record = {"map": map_name, "seed": seed, "waypoints": len(path), **vars(sim.outcome())}
            records.append(record)
            print(f"{map_name:10} seed={seed:4} {sim.status:9} steps={sim.steps:4} traveled={sim.traveled:.2f} m")
    (folder / "phase1_validation.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    with (folder / "phase1_validation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    success = sum(r["status"] == "success" for r in records)
    print(f"Summary: {success}/{len(records)} successes; see {folder}")
    return 0 if success == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
