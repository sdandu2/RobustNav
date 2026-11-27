# M6.5 — Frozen model audit

The original six models and primary benchmarks were not altered. This is a follow-up diagnostic on previously evaluated advanced maps, not a new held-out map set. No model selection or tuning used the audit.

- 60 advanced maps × two MLP variants × three model seeds × three fresh noise streams × two conditions = 2,160 closed-loop episodes. Noise streams 101/202/303 are independent of model seeds 31/32/33, paired between policies at each map and step. The same 70 s time limit applies.
- Severe: clean 520/540; robust 540/540. Extreme: clean 444/540; robust 540/540. All 116 failures are timeouts; no collisions. In extreme, seed 31 clean succeeds 85/180, seed 32 180/180, seed 33 179/180; all robust seeds 180/180. The seed-31 failure is consistent across new streams, but only three initializations have been studied.
- Mean elapsed time including failures: severe 41.494 vs 28.317 s; extreme 49.529 vs 28.313 s (clean vs robust). Paired map-stratified bootstrap (3,000 replicates) yields extreme success difference +17.78 pp [16.85,19.07], elapsed-time reduction 21.216 s [20.820,21.589]; conditional on fixed model/noise seeds. Elapsed time includes timeouts, so this is not a successful-run travel-time comparison.
- Offline validation: 10,290 observations from 60 disjoint validation maps, all six models, 5 new corruption streams per non-clean condition. Extreme linear RMSE 0.14043 vs 0.02003 m/s, angular 0.15786 vs 0.02141 rad/s (means of per-model/stream metrics). Clean RMSE train/validation linear 0.01124/0.01215 (clean model) and 0.01276/0.01283 (robust). No large clean-condition generalization gap, not proof of absence of overfitting. Clean-trained seed-31 strong-noise normalized RMSE worsens late in training; robust improves. Checkpoint curves replay seed 31 only; final validation predictions exactly reproduce the frozen models in this Linux environment. No checkpoint selection or replacement.
- Maneuvers use expert |omega| <0.15, 0.15–<1, >=1 rad/s (8,449/1,189/652 rows). Extreme sharp-turn angular RMSE 0.22635 vs 0.04642 rad/s. Class sizes are unequal.
- Group permutation on clean validation rows shows waypoint heading dominates steering; ray perturbation has smaller nonzero effect. Permutation creates off-distribution feature combinations, so this is sensitivity rather than causal feature importance. Prior constant-ray ablation shows that waypoint guidance is enough for these static maps; independent obstacle avoidance remains unestablished.
- Each network has 5,314 trainable parameters; serialized policy file 94,474 bytes including scaler and optimizer state. Warm single-observation inference on the Linux audit host, 3,000 observations per model, median about 13 microseconds, p95 below 15 microseconds. Excludes sensor simulation, planner, rendering, I/O. Not a hardware real-time guarantee. Batch and single prediction max difference <1.4e-6 on measured observations.

## Reproduce
Run from project root with the pinned experiment dependencies. Scripts write only new reports under `reports/model_audit/` (the latency timing will vary by host).

```sh
python -m scripts.model_audit_predictions
python -m scripts.model_audit_learning
python -m scripts.model_audit_crossed --workers 4
python -m scripts.summarize_model_audit
python -m scripts.model_audit_latency
python -m scripts.plot_model_audit
python -m scripts.audit_model_performance
```

The independent seed audit is diagnostic and does not enlarge the count of unique held-out maps. No claim of physical deployment, safety certification, or sensor-only obstacle avoidance is made.
