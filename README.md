# RobustNav

**Noise-aware imitation learning for autonomous mobile robot navigation**

RobustNav is a continuous 2D robotics simulator built to investigate how a learned navigation policy behaves when its range sensors become unreliable. The project compares a privileged A* waypoint-following oracle, a reactive controller, a clean-trained neural network and a noise-augmented neural network under controlled sensor corruption.

The accompanying Navigation Studio lets users configure environments, compare controllers and inspect recorded trajectories. The browser plays back episodes computed by the Python simulator rather than approximating the robot dynamics in JavaScript.

![RobustNav Navigation Studio](reports/web/studio/overview.png)

## Research question

Can training a local navigation policy on corrupted sensor observations help it maintain performance when the same sensors become unreliable at inference time?

I built RobustNav to explore that question in a controlled simulator. A shared A* route supplies waypoints to the controllers, which lets the experiment focus on local motion decisions instead of conflating local control with global route discovery. The two learned policies use the same architecture and matched training budgets; the principal intervention is noise augmentation during training.

## Results at a glance

| Evaluation | Held-out maps | Episodes |
| --- | ---: | ---: |
| Original benchmark | 30 | 1,080 |
| Advanced generalization benchmark | 60 | 3,600 |
| Crossed-seed model audit | 60 reused advanced maps | 2,160 |
| Total | 90 distinct held-out maps | 6,840 |

The primary benchmark comprises 4,680 episodes. The additional 2,160 episodes reuse advanced maps with fresh corruption streams and are reported separately. Six frozen MLP model instances cover three matched training seeds per training regime.

### Original benchmark: navigation time

| Controller | Clean (s) | Mild (s) | Strong (s) |
| --- | ---: | ---: | ---: |
| A* waypoint oracle | 16.76 | 16.76 | 16.76 |
| Reactive | 18.70 | 18.79 | 19.59 |
| Clean-trained MLP | 16.86 | 17.69 | 19.54 |
| Noise-augmented MLP | 16.70 | 16.67 | 16.64 |

All four controllers reached their goals in all 1,080 original benchmark episodes without collisions or timeouts. Under strong corruption, the noise-augmented MLP completed routes an average of 2.90 seconds faster than the clean-trained MLP. The reported map-stratified bootstrap interval for the paired difference (noise-augmented minus clean) was -3.05 to -2.77 seconds, conditional on the three fitted repetitions.

The result demonstrates robustness in travel time for this benchmark, not a higher success rate or better collision avoidance. The original suite had a success-rate ceiling. The advanced evaluation introduces more demanding environments and reports failures as well as successful runs; its 3,600 episodes produced 3,520 successes across all evaluated controllers and conditions combined.

![Navigation trajectories from the advanced benchmark](reports/advanced/figures/07_trajectories.png)

## Navigation Studio

The local browser laboratory exposes the underlying simulator and frozen policies. Users can select from 90 held-out maps or construct a custom rectangle-based environment, adjust sensor faults and time limits, and compare controller behavior. The interface includes a spatial view, synchronized motion plots, model inspection, and a batch experiment workspace (up to 60 episodes).

| Controller comparison | Policy inspection |
| --- | --- |
| ![Controller comparison](reports/web/studio/comparison.png) | ![Policy inspection](reports/web/studio/inspection.png) |
| **Spatial navigation** | **Research dashboard** |
| ![Spatial navigation](reports/web/studio/spatial.png) | ![Research dashboard](reports/web/studio/research.png) |

The oracle is deliberately privileged: its speed modulation uses clean forward-ray readings, while the other controllers receive their configured corrupted observations. The interface reflects this distinction.

## System architecture

```mermaid
flowchart TD
    A[Map, obstacles, start and goal] --> B[A* global planner]
    B --> C[Shared waypoint route]
    A --> D[Continuous 2D simulator]
    D --> E[12 range rays and robot state]
    E --> F[Sensor corruption]
    E --> O[Privileged oracle]
    C --> O
    C --> G[Reactive controller or MLP policy]
    F --> G
    O --> H[Forward speed and turning rate]
    G --> H
    H --> D
    D --> I[Episode traces and metrics]
    I --> J[Python-backed Navigation Studio]
    I --> K[Benchmark reports]
```

The simulator uses a 0.1-second time step and a maximum episode length of 700 steps for the original benchmark. Both learned policies map a 15-dimensional observation to two actions using a 15 -> 64 -> 64 -> 2 MLP with ReLU activations and Adam optimization. Training uses identical data rows, the same clean-data feature scaler, normalized action targets and equal optimization budgets. The augmented model mixes clean, mild and strong observations during training.

For the original mild and strong conditions, normalized Gaussian range-noise standard deviations are 0.05 and 0.15, and independent ray dropout probabilities are 0.05 and 0.15. Dropped readings use a -1 sentinel. Waypoint and speed channels are not corrupted in this experiment.

## Run locally

Use Python 3.13 for the closest compatibility with the packaged artifacts; Python 3.12 is an alternative if the pinned dependencies install. The browser application does not require npm or a CDN. Only deserialize joblib model files from a trusted source, and use the pinned scikit-learn version.

From the repository root on Windows PowerShell:

```powershell
py -3.13 -m venv .venv
$p = '.\.venv\Scripts\python.exe'
& $p -m pip install -r requirements-web.txt
& $p -m pytest -q
& $p -m scripts.run_web
```

Open <http://127.0.0.1:8000>. If port 8000 is occupied, use `& $p -m scripts.run_web --port 8001` instead. Keep the server terminal open. This is a local application, not a hosted public service.

### Run a policy without the browser

```powershell
& $p -m scripts.run_policy --map hybrid_labyrinth --map-seed 73000 --controller robust_mlp --condition extreme --save-trace
```

The legacy Phase 1 graphical simulator requires Pygame and can be launched with `& $p -m scripts.run_demo --map corridor --seed 31 --mode visual` after installing Pygame. It is the expert-only view, distinct from the four-controller studio.

## Verify the evidence

The final local pre-release regression run reported **68 passing tests** and one non-blocking Starlette/AnyIO deprecation warning. Three scientific artifact audits passed; a release-specific web check also passed after accounting for an intentional `.gitignore` maintenance change.

Run these from the project root:

```powershell
$p = '.\.venv\Scripts\python.exe'
& $p -m scripts.audit_artifacts
& $p -m scripts.audit_advanced
& $p -m scripts.audit_model_performance
& $p -m scripts.audit_release
```

The release check retains the original web checkpoint manifest and explicitly reports allowed changes to README.md and .gitignore. It still checks every other listed file, all research dashboard episode totals, and the map/figure counts. The historical `scripts.audit_web` remains unchanged and may flag intentional documentation or packaging edits.

### Research documentation

- [Original benchmark research summary](reports/RESEARCH_SUMMARY.md) and [held-out episode results](reports/test.csv)
- [Advanced generalization research summary](reports/advanced/RESEARCH_SUMMARY.md) and [advanced held-out results](reports/advanced/test_v1.csv)
- [Frozen model performance audit](reports/model_audit/RESEARCH_SUMMARY.md) and [crossed-seed episode results](reports/model_audit/crossed_episodes.csv)
- [Browser laboratory implementation](reports/web/IMPLEMENTATION.md) and [Navigation Studio design review](reports/web/studio/DESIGN_REVIEW.md)

## Reproduce the experiments

Reproduction is separate from the release audit. The supplied models and evaluation results are frozen; retraining or regenerating reports in this checkout may overwrite them. Use a separate copy of the repository for new experiments. Exact serialized model bytes are not guaranteed to match across operating systems.

The original training and evaluation sequence is:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
& $p -m scripts.audit_development
& $p -m scripts.collect_demonstrations
& $p -m scripts.train_models
& $p -m scripts.run_benchmark --split validation
& $p -m scripts.run_benchmark --split validation --ablate
& $p -m scripts.analyze_ablation
& $p -m scripts.run_benchmark --split test --all-seeds
& $p -m scripts.summarize_results
& $p -m scripts.generate_figures
& $p -m scripts.audit_artifacts
```

For the advanced benchmark, use `& $p -m scripts.run_advanced --split test` followed by `& $p -m scripts.plot_advanced` in a separate experiment copy. Model selection must not use held-out test results. The model audit report documents the additional seed experiment, prediction and maneuver diagnostics, learning replay, feature permutation and inference latency.

## Limitations

RobustNav is a simulation study, not a physical robot deployment. Its learned controllers rely on shared waypoint routes and are not end-to-end map-free navigation systems. The oracle has privileged clean observations and is a reference rather than an equivalent sensor-limited competitor. The original benchmark's perfect success rate and constant-ray ablation limit what can be concluded about sensor dependence. The additional crossed-seed experiments reuse the advanced maps, and the reported uncertainty is conditional on the fitted policies and evaluation design. Performance on physical sensors or unseen real-world environments remains unverified.

