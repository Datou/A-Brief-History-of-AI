# First learned driving candidate — 2026-11-09

Later runtime update: the main UI now runs the separately named **constrained-neural-v1 hybrid** by
default. [Its documented constraints and validation](../../../_audit/jev/docs/local-autonomy.md) do not
change the raw student's failed results below. The manual-only statements below describe that earlier
checkpoint, not the current UI.

**Decision: not accepted for deployment.** The full observation → trained neural trajectory → CPU JS
inference → vehicle controller → closed-loop evaluation chain now runs. The candidate fails the first
driving acceptance checks; the interactive Driving Lab page remains manual. No external decision API is used.

## Data and model

All data uses `fusion-v5.pt`, the accepted `light_head_kenney.pt`, current Kenney assets, GPU LiDAR,
same-tick camera, online shadows and the local baseline with `routeHint=false`.
Ground truth is available to the evaluator only. The network receives no simulator traffic, signal
phase, route nodes or teacher debug state. Teacher actions supervise training only.

| Split | Town seeds | Frames | Outcome of collecting teacher |
|---|---|---:|---|
| Train | 2, 3, 5 | 3,861 | All complete, zero crashes/red entries/amber entries/off-road |
| Validation | 4 | 1,083 | Complete; used to select the epoch |
| Test | 6 | 1,658 | Complete; measured after model selection |

Every collecting log passed same-engine bit-exact replay. Raw data SHA-256, sensor checkpoint metadata
and the exact episode split are in `out/policy-net-2026-11-09/model/training-report.json`. No random
frame-level split or reuse of a training seed as a test episode was used.

Model: 689,392 parameters, dense 128/64 hidden layers, 5 pooled BEV channels + 0.8s public-input context.
Validation selected epoch 26; early stopping ended at epoch 46. Training took about 4 seconds on this
4090; collecting the rendered sensor episodes takes substantially longer. This is imitation of a
development teacher, not human demonstrations or a validated general driver.

## Offline result

| Split / ablation | Trajectory ADE over 3s (m) | Final-point error (m) | 0.2s speed MAE (m/s) |
|---|---:|---:|---:|
| Train | 0.198 | 0.268 | 0.138 |
| Validation | 1.370 | 2.397 | 1.118 |
| Test | 1.334 | 2.205 | 1.205 |
| Test, BEV zeroed | 4.208 | 6.538 | 2.611 |
| Test, context zeroed | 3.127 | 5.441 | 2.245 |

The held-out test includes 686 frames where the teacher's next reference speed is <0.1m/s.
The candidate proposes >0.5m/s on **445** of these. This alone disqualifies it. The stop metric compares
to the teacher; it does not assert that each frame would produce a real violation. The ablations show
that this fitted model uses BEV and context; they do not prove sufficient perception dependence or safety.

## Actual neural control

Both runs below use the candidate's action directly, with no teacher fallback. The teacher runs only
for disagreement diagnostics. Actions still pass the standard validator/trajectory controller.

| Town seed | Result | Time (sim s) | Distance (m) | Maximum route offset (m) |
|---|---|---:|---:|---:|
| 6 | Collision with a vehicle | 18.475 | 33.39 | 4.84 |
| 8 | Reached the 30s diagnostic limit; route incomplete | 30.0 | 48.36 | 3.01 |

Both logs replay exactly, and have zero invalid/expired actions. Neither is a successful autonomous
route. Format validity and an absence of action timeouts clearly do not imply good driving.

A separate 30s shadow run on town 6 (teacher controls, network only proposes) found 68 proposals to move
on teacher-stop frames, ADE 1.97m and p95 policy latency 2.1ms. The teacher travelled 143m without a
collision in this short check; this is not neural driving success and is not a complete-route result.

PyTorch-to-JS maximum normalized output difference: **2.33e-8** on an actual validation observation.
Standalone Node CPU inference p50/p95 ~0.95/1.92ms; browser closed-loop p95 **2.7–3.0ms**. This model
uses CPU for online inference, leaving the 4090 to rendering/perception. These measurements do not
establish full-system real-time latency: the harness waits for sensor inference in simulation time.

## Follow-up priorities

1. Collect more independent road layouts, turns, stopped queues, red/amber/unknown heads and recovery
   trajectories. Three successful teacher routes do not provide enough state coverage.
2. Add explicit stopping/state supervision and stronger temporal memory; test per-scenario stop recall.
   A short observation window cannot reliably encode a long red→green waiting state.
3. Address covariate shift with evaluated recovery demonstrations/DAgger-style iterations. The large
   closed-loop route offset is much worse than imitation error on teacher-driven states.
4. Require held-out complete routes, collision/stop violations and sensor-failure braking tests before
   connecting the network to a live UI switch. Roundabouts/U-turns/highways remain outside this first run.

## Files and review

Generated files (gitignored) live in `out/policy-net-2026-11-09/{train,heldout,model,student,shadow}`.
`candidate.pt` / `candidate.json` are experimental; the export explicitly carries
`acceptedForDeployment=false`. `js-parity.json` and the student logs preserve the measurements above.

Four network-input/decoder tests and the existing 78 harness tests pass. The simulator's relevant 17
asset/collision/roundabout tests pass. The UI removal is separately verified by
`_audit/jev/scripts/verify-driving-ui.mjs`, including no external decision/auth requests; its production
build passes. Tests ran against the existing working tree, including the earlier uncommitted light
integration. This task preserves those earlier changes instead of bundling them into its commits.

Review `encode.js` for data boundaries, `browser.js` for who actually controls the car, `train.py` for
episode isolation/model selection, and `network.js` / `check-export.mjs` for export parity.
