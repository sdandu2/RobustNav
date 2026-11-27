# Advanced generalization benchmark (M6.1–M6.4)

## Design
The original 30-map / 1,080-episode benchmark and all original models and data are preserved. A separate geometry-qualified suite uses 40 development maps (10 per family) and 60 test maps (15 per family): complex corridors, U-shaped obstacle formations, extreme clutter and hybrid labyrinths. The test seed ranges start at 70000, 71000, 72000 and 73000. The development ranges start at 40000, 41000, 42000 and 43000. Future V2 training/validation/fresh test seed ranges are reserved, but not executed. Static geometry acceptance uses route tortuosity, total turns, minimum sampled route clearance and obstacle union density. All static routes are A*-feasible; no maps are selected based on learned-policy outcomes. Advanced A* uses 0.12 m resolution and 0.13 m additional clearance rather than the original 0.16 m and 0.23 m. This is a joint geometry/route-guidance stress test, not an isolated map-complexity ablation.

The 40-map development suite achieved 40/40 expert successes and 40/40 successes for both frozen MLPs in clean and strong conditions (seed 31). Consequently the original architecture and models were retained for the primary advanced experiment. The 60-map test suite evaluates four controllers, five conditions and three existing fitted seeds (31–33): 3,600 episodes. Original clean/mild/strong conditions are unchanged; severe adds Gaussian sigma .25 and independent 30% ray dropout; extreme adds sigma .35 and independent 50% dropout. All controllers receive the same route and paired random streams. The expert uses true rays as an oracle; it is intentionally sensor-corruption invariant. Each episode retains the original 700-step (70-second) deadline.

## Results
All 900 robust MLP episodes succeeded, as did all 900 expert episodes. Clean MLP: 862/900 successes, 38 timeouts, no collisions. Reactive: 858/900 successes, 39 collisions, 3 timeouts. Under severe noise clean MLP success was 173/180 (96.11%) versus robust 180/180; under extreme noise clean was 149/180 (82.78%) versus robust 180/180. At extreme noise the paired success difference was 17.22 percentage points (stratified map-bootstrap 95% interval 16.67–18.33 points, conditional on the three fitted seeds). The time advantage among 149 jointly successful extreme-noise pairs was 18.51 seconds (95% interval 17.97–19.03). The robust MLP's successful navigation time was 28.49 s on clean inputs and 28.32 s on extreme inputs. The clean MLP's corresponding means were 29.36 s and 44.91 s; these latter means are conditional on success and are not directly paired. Under strong noise (the original proposal's maximum) both models succeeded on every map, but paired travel time favored robust by 6.14 s (95% interval 5.94–6.34).

## Failure diagnostics and limitations
The 38 clean MLP timeouts were replayed with identical random streams and a 1,400-step budget in a post-hoc diagnostic. All 38 succeeded: the severe timeout subset averaged 73.51 s, the extreme timeout subset 93.91 s. This demonstrates a deadline/slowdown mechanism, not permanent navigation failure. The main benchmark remains unchanged. A separate post-hoc constant-ray ablation (60 maps, seed 31, clean condition, all 12 rays replaced with 1) yielded 60/60 successes for each MLP, showing that waypoint guidance remains sufficient on these static environments. Neither MLP collided on this suite. Do not claim noise augmentation improves collision avoidance or fully autonomous sensor-based planning. Reactive control's increasing success with corruption is an observed result, possibly related to conservative missing-ray handling; no causal claim is made. Dynamic obstacles, persistent dropout, sensor bias, physical robot validation and V2 training were not run. V2 is an optional follow-up rather than necessary to establish the original research question; if pursued, use the reserved independent split and a fresh test suite. Do not tune on the existing advanced test data.

## Reproduction
Run from repository root with the existing requirements-experiment.txt environment:
- `python -m pytest -q`
- `python -m scripts.audit_artifacts`
- `python -m scripts.run_advanced --split development`
- `python -m scripts.run_advanced --split test`
- `python -m scripts.plot_advanced`
- `python -m scripts.diagnose_timeouts`
- `python -m scripts.advanced_ablation`
- `python -m scripts.audit_advanced`

The benchmark CSVs, manifest geometries, first-map traces, complexity metrics, paired intervals and figures are included. Re-running numerical experiments on a different OS may produce small numerical differences; the artifact audit checks bundled original artifacts against their recorded hashes. The new GUI remains future M7 work.
