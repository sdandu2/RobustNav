RobustNav window size update

Extract this ZIP to C:\Users\sammy\Projects\RobustNav and overwrite matching files.
Launch the simulator with:
.\.venv\Scripts\python.exe -m scripts.run_demo --map open --seed 31 --mode visual --window-scale 0.75

Other values: 0.60 = 60%, 0.85 = 85%, 1.0 = original full size.
The robot world, speeds, distances, and physics do not change.

This update replaces only robustnav/renderer.py and scripts/run_demo.py.
