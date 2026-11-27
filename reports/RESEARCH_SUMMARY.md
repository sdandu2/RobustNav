# RobustNav — M2–M6 Research Checkpoint

## Research question
Can a lightweight learned local controller follow a global A* route on unseen maps, and does training with corrupted sensors improve robustness? This experiment preserves the proposed continuous robot model, 12 rays, 15 input features, two control outputs, four controllers, and three noise regimes.

## Gates and evidence
| Milestone | Evidence | Outcome |
|---|---|---|
| M2 | 300 distinct development environments, 100 per family | 300/300 expert successes, no collisions |
| M3 | 300 training maps, 60 validation maps, 30 reserved maps | 51,860 training and 10,290 validation rows; disjoint IDs, finite labels |
| M4 | Three clean MLP fits, validation rollouts | 60/60 clean validation successes at seed 31 |
| M5 | Three noise-augmented fits and corruption tests | 60/60 strong-noise validation successes at seed 31; substantially lower action error |
| M6 | 30 held-out maps × four controllers × three noise regimes × three repetitions | 1,080/1,080 successes; zero collisions/timeouts |
| Regression | Original 14 + 12 new unit/integration tests | 26/26 |

Development and training scenarios are disjoint. All accepted routes are continuously checked for clearance. Feasibility rejection is based on the planner, not policy performance. Training and validation expert runs all succeeded. Seed ranges were fixed before benchmark execution. No held-out result was used to revise models.

## Primary results
| Controller | Clean time (s) | Mild time (s) | Strong time (s) |
|---|---:|---:|---:|
| A* oracle | 16.763 | 16.763 | 16.763 |
| Reactive | 18.700 | 18.787 | 19.590 |
| Clean MLP | 16.857 | 17.689 | 19.541 |
| Noise-augmented MLP | 16.702 | 16.669 | 16.638 |

All cells contain 90 episodes, with 100% observed success and 0% observed collision rate. Relative to the clean MLP, the robust MLP used 14.86% less time under strong noise. The clean model slowed by 15.93% from clean to strong; the robust model's mean time changed by −0.39%. The paired strong-condition difference was −2.903 seconds (map-stratified bootstrap 95% interval: −3.049 to −2.767 seconds). The interval accounts for clustering on maps and is conditional on the three model seeds, not a guarantee for other environments or model training runs. The empirical success-difference bootstrap degenerates to zero because both models succeeded on every map; it should not be interpreted as a population-level certainty.

## Sensor dependence and limitations
At seed 31, all 120 constant-ray ablation validation episodes succeeded. Substitution of constant rays nevertheless changed learned action predictions and increased imitation error (see `ablation_actions.json`). The results indicate some sensitivity to sensors but do not establish that the models require sensors for navigation in these maps. Waypoint information is highly informative; the planner's inflated clearance reduces the need for reactive avoidance. The robust model primarily demonstrates resistance to noisy-input slowdown, not superior collision avoidance. The expert has privileged clean rays for speed control and is invariant to noise. No collision or timeout case was observed in this benchmark, so a representative failure cannot honestly be shown. Additional stress experiments could be separately preregistered without altering these results. Noisy readings are independently sampled per step; persistent hardware failures, localization errors, moving obstacles, and physical dynamics are outside the scope.

The success-weighted capped path efficiency is 1 in every episode. Actual traveled/reference ratios are reported separately; values below 1 reflect goal tolerance and corner-cutting relative to the A* polyline. Minimum clearance is sampled at simulation step boundaries (collision episodes would be assigned zero); it is not an exact continuous minimum.

## Reproduction
See repository README. `data/manifest.json`, `reports/development.json`, `reports/training.json`, `reports/validation.csv`, `reports/validation_ablation.csv`, `reports/test.csv`, `reports/summary.csv`, and `reports/paired_intervals.json` hold the raw evidence. `reports/figures/` has eleven PNG figures (ten numbered topics, two path metrics). `reports/trajectories/` holds 12 fixed-case traces, not selectively chosen successes. `reports/artifact_audit.json` records coverage and hashes. The supplied model files were generated on Python 3.13.5 / scikit-learn 1.8.0 under Linux. The Windows and graphical final release audit remains pending.
