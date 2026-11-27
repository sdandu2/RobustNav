"""Capture an environment manifest for the Phase 1 submission."""
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    packages = {}
    for name in ("numpy", "pygame", "pytest", "matplotlib", "pandas", "scikit-learn"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "NOT INSTALLED"
    record = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
    }
    filename = Path("reports/phase1/logs/environment.json")
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    print(f"Saved: {filename}")


if __name__ == "__main__":
    main()
