# Small driving policy, first learned candidate

Runtime update: the interactive simulator now defaults to an experimental **constrained hybrid**
using these weights, a sensor/nav reference corridor and explicit stop constraints. It is not the raw
student evaluated below, nor a claim that its failed neural-only evaluation has passed. See
[`local-autonomy.md`](../../../_audit/jev/docs/local-autonomy.md). `constrained.js` bounds learned lateral
corrections and cruise-speed changes; `lidar-ground.js` confirms only directly measured flat ground.

This is the next step from trained perception + a rule driver to a self-trained driving network.
It is independent of the removed external decision API and does not require an API key or a vision-language model.
It is an experimental behavior-cloning candidate, not an accepted replacement for the closed-loop baseline.

## Inputs and output

`encode.js` takes ONLY the harness observation. The input is 5×32×32 pooled sensor/model BEV planes
(occupied maximum, unknown fraction, dashed/solid paint, dynamic semantic classes), plus 8 frames of
speed/acceleration/steering, maneuver command/distance, remaining distance, speed limit, perception age,
model light colour and the ego footprint. Static light identities are used only to discard a result for
the wrong approach. Identity strings, route nodes, absolute pose, teacher debug/state and simulator
objects never enter the tensor.

The BEV already comes from the same-tick camera + GPU LiDAR fusion model. This driving network does not
directly process camera pixels or bypass perception. 32×32 pooling loses detail; maximum pooling retains
thin obstacle faces and paint, but cannot create missing evidence or turn `free` into drivable road.
The 0.8s history is short, especially for traffic-light/stop-sign state. These are explicit limitations.

The 3-layer MLP (128/64 hidden units) emits 16 `(right, ahead, speed)` points at 0.2s spacing. Exported
weights run on CPU in browser JS; PyTorch is needed for training only. `decodeAction` clips physical bounds
and projects ahead to non-decreasing values; this format repair is not a collision/traffic safety check.
`DriveEnv` still validates actions, measures the actual inference deadline and applies its existing
expired/invalid-action braking. There is no hidden rule-driver fallback in student mode.

## Collection, training and evaluation

Start the accepted fusion/light service (see the parent harness README). Its allowed origin must include
`http://localhost:5197`. Run from `capstone/drive-harness`:

```powershell
node --test policy-net/encode.test.mjs
node policy-net/run.mjs --mode collect --seeds 2,3,5 --out out/policy-net-2026-11-09/train
node policy-net/run.mjs --mode collect --seeds 4,6 --out out/policy-net-2026-11-09/heldout
& C:/Users/doggi/AppData/Local/Programs/Python/Python312/python.exe policy-net/train.py --train out/policy-net-2026-11-09/train/town-2.meta.json out/policy-net-2026-11-09/train/town-3.meta.json out/policy-net-2026-11-09/train/town-5.meta.json --val out/policy-net-2026-11-09/heldout/town-4.meta.json --test out/policy-net-2026-11-09/heldout/town-6.meta.json --out out/policy-net-2026-11-09/model
node policy-net/check-export.mjs out/policy-net-2026-11-09/model/candidate.json out/policy-net-2026-11-09/model/parity.json out/policy-net-2026-11-09/model/js-parity.json
node policy-net/run.mjs --mode shadow --seeds 6 --model out/policy-net-2026-11-09/model/candidate.json --out out/policy-net-2026-11-09/shadow
node policy-net/run.mjs --mode student --seeds 6 --max-time 30 --model out/policy-net-2026-11-09/model/candidate.json --out out/policy-net-2026-11-09/student
```

Modes:

- **collect**: the local rule baseline drives without route-node hints; record the observation BEFORE its
  action executes. The teacher still uses declared stop-line/navigation priors and geometry conventions;
  it is a development expert, not a human demonstration or proof of general driving competence.
- **shadow**: that same baseline drives; the network only proposes. Trajectory/speed disagreements and
  proposals to move when the teacher would stop are recorded. A completed shadow route is the teacher's
  result and must never be reported as neural closed-loop success.
- **student**: the network actually controls the simulator through the trajectory controller. Invalid/
  late actions are handled by `DriveEnv`; crashes/off-road/violations and intervention-free completion
  are evaluated with held-out GT on the evaluator side only. The teacher's action is diagnostic only.

Data files are gzip-compressed float32 rows `[input | supervised_action]` with a JSON schema/episode
metadata file and deterministic replay log. Training checks disjoint episode seeds and raw-data hashes,
and selects epochs using validation only. Test is measured after model selection. `run.mjs` refuses
training-seed reuse in evaluation. No random frame split from one trajectory is called held-out validation.
The standalone browser host disables HMR during collection so an editor save cannot reload the data page.

The raw model stays `acceptedForDeployment=false`. A first small dataset is expected to leave gaps; successful
loading, low imitation error or fast CPU inference alone do not justify enabling autonomous control in
the public simulator. More driving scenarios, recovery demonstrations, temporal state and closed-loop
regressions are required. Current baseline support still excludes roundabouts/U-turns/highways.

## Review guide

1. `encode.js`: public-input whitelist, conservative pooling, missing observations and context resets.
2. `browser.js` / `run.mjs`: observation/action alignment, actual acting mode, logs/replay and seed isolation.
3. `train.py`: teacher provenance, episode split, validation-only model selection and reported test ablations.
4. `network.js` / `check-export.mjs`: PyTorch weight order, JS parity, physical decoding and CPU timing.

Generated data/weights/logs stay in the harness's gitignored `out/`. Results are recorded in `RESULTS.md`.
