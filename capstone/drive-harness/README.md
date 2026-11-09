# drive-harness — headless closed loop: JevPilot sim × the car's own BEV × baseline policy

The car drives the JevPilot simulator (`_audit/jev/src/simulation.js`) from its **own model BEV plus declared
navigation priors**, without ground-truth traffic or signal state. Every episode is logged and replays
bit-exactly on the engine that recorded it. The Kenney light integration also updates the shared crop/capture
code in `_audit/jev` and the light training/serving tools in `capstone/bev-poc`.

There are two perception paths. Only the first is the online route ("不要纯雷达模型，直接走前融合路线"):

| path | entry | runs in | sensors | checkpoint |
|---|---|---|---|---|
| **front fusion** (default) | `run-fusion.js` | headless Chrome (GPU), modules served by Vite | GPU LiDAR + same-tick camera rendered from one `DriveScene`, as in the panel and `capture-fusion.js` | fusion checkpoint (`fusion-v5.pt`) |
| LiDAR-only, **interim A/B only** | `run.js` | Node | box-collider LiDAR (`sensors.js scanMount`), no camera | LiDAR-only checkpoint (`bev10.pt`) with `BEV_ALLOW_LIDAR_ONLY=1` |

```
 sim.step() 40 Hz ◄── pedals/stick ◄── TrajectoryController (pure pursuit + speed PI)         src/controller.js
     │                                         ▲ validated action (spec §4.2, expiry §7.1)     src/action.js
     │ every 0.1 s                             │
     ├─► scanner(sim) -> frame ─► bev-serve /bev2?pas=0&t=&ct= ─► semantic + occupancy        src/perception.js
     │     browser: FusionRig = DriveScene.render(0,false) + GpuLidar + FusionCamera (JPEG)    browser/fusion-rig.js
     │     Node:    scanLidar = box colliders, range only                                      src/perception.js
     ├─► navHint(sim): planned route + localisation only                                      src/nav.js
     └─► buildObservation(whitelist) ──────────► agent.act(obs) (BevBaselinePolicy)           src/observation.js
                                                                                               src/policy-bev-baseline.js
 EpisodeMetrics (ground truth, evaluator side only) · action log + state hash per tick        src/metrics.js, src/env.js
```

Both paths share the `DriveEnv`, policy, controller and metrics code; only the scanner differs.

## Run

**1. Start bev-serve with the fusion and accepted Kenney light checkpoints.** The defaults for the light model
are now `model/light_head_kenney.pt`; the legacy `light_head.pt` failed the new-asset acceptance check.
Allow the page origin(s) the harness uses, and check that nothing
else is already listening on the port: on Windows two servers can bind the same port silently.

```bash
cd D:/brilliant/capstone/bev-poc && BEV_CKPT=model/fusion-v5.pt LIGHT_CKPT=model/light_head_kenney.pt BEV_PORT=8765 BEV_ALLOWED_ORIGINS=http://localhost:5196,http://localhost:5197,http://localhost:5198,http://localhost:5199 /c/Users/doggi/AppData/Local/Programs/Python/Python312/python.exe bev-serve.py
```

(The default `python` here has no torch.) Before starting Chrome, `run-fusion.js` checks from Node that the
checkpoint has a camera branch and that its origin is allowed.

**2. Tests.** Node tests need no server (~3 s). The browser self-test needs Chrome and the GPU but no server (~30 s):

```bash
cd D:/brilliant/capstone/drive-harness && npm test
```

```bash
cd D:/brilliant/capstone/drive-harness && npm run test:browser
```

**3. Front-fusion closed loop on N seeds**, printing a markdown table. One instance runs at roughly sim speed to 1.6×
slower. Use different `--port` / `--cdp-port` values to run several instances in parallel.

```bash
cd D:/brilliant/capstone/drive-harness && node run-fusion.js --seeds 1-6 --type town --bev-url http://127.0.0.1:8765 --bev-label fusion-v5 --out out/fusion
```

Options: `--shadows online|frozen` (see Finding 3), `--max-time S`, `--no-route-hint`, `--allow-lidar-only` (GPU
LiDAR with a LiDAR-only checkpoint, A/B only), `--chrome PATH`, `--no-lights` (perception A/B: signals become
unknown and the policy keeps stopping; it does not restore the old timeout-based signal policy).
`node test-lights-browser.js http://127.0.0.1:8765` checks red/amber/green using real rendered pixels at a stop line.

**4. Replay / re-score.** `replay.js` re-simulates saved logs with no sensors, checks the state hash at every tick
(exit code 1 on mismatch) and prints the table with the current metrics code. Fusion logs were recorded in
Chrome, so replay them there:

```bash
cd D:/brilliant/capstone/drive-harness && node replay.js --browser out/2026-11-02-fusion/town-1.log.json out/2026-11-02-fusion/town-2.log.json
```

**LiDAR-only A/B (interim, not the online route):** start bev-serve with `BEV_CKPT=model/bev10.pt
BEV_ALLOW_LIDAR_ONLY=1`, then run `node run.js --seeds 1-6 --type town --bev-url http://127.0.0.1:8765 --bev-label
"bev10 lidar-only A/B" --out out/lidar --replay-check`. Replay those logs with `node replay.js <logs>` (Node).

## Decisions the spec left open (stated, not hidden)

| Topic | Choice | Why |
|---|---|---|
| Ego origin | **Body centre** (sim pose), not the rear axle the spec names | The sim pose, its bicycle model (`integratePose` turns about that point), the LiDAR points and the BEV grid are all centred there. A rear-axle origin would be ~1.35 m behind it and nothing in the sim uses it. See `src/frames.js`. |
| Trajectory | Time-parametrised, `dt = 0.2 s`, 2–16 points (t = 0 … 3 s). Optional `speed_profile_mps`; without it, speed = spacing / dt | Spec §4.1 option A (recommended). Longer trajectories are truncated, so an agent cannot dodge expiry with a 100 s plan. |
| Monotonic `ahead` | Non-decreasing (equal allowed, 1e-6 m slack) | A time-parametrised stop has repeated points. Consequence: turns of more than 90° (U-turns) cannot be expressed in one trajectory; the baseline cuts its horizon short there. |
| Validation | Every row of spec §4.2, one test each (`test/action.test.js`). `candidate_id` is always rejected (no candidate set is offered). `probabilities` and `bev` are only checked or ignored, never used | |
| Expiry | Discarded action (rejected, or `act()` wall time > `actBudgetMs` = 100 ms per §5.1) → previous trajectory continues ("stale"). Past its horizon the speed reference decays at 3 m/s² (§7.1). 3 consecutive discards → episode ends `agent_fault`, reported separately from crashes | The 100 ms budget is wall clock, so it is logged per tick and the replay re-applies the logged decision instead of re-timing. |
| Rates (sim time) | control 40 Hz, decision 10 Hz, perception 10 Hz, perception latency 1 tick (BEV `age_s` = 0.1) | Spec §7 ranges. The sim waits for sensors and server, so wall-clock latency never leaks into results. |
| Fusion frame | GPU LiDAR and camera rendered from the same scene state; `t_ms = ct_ms` = sim time in ms (bev-serve rejects skew > 0) | Same-tick pairing as the panel and the training capture. |
| Episode end | `crash` > `complete` > `agent_fault` > `stuck` (speed < 0.2 m/s for 40 s) > `timeout` (max(120 s, route_m / 3 + 60 s)); limits compared with a 1e-9 s tolerance because sim time is a float sum | A signal cycle is 24 s, so 40 s still covers a full red plus the queue ahead. |
| Actuation | `sim.autopilot = false`; pedals plus steering stick through `pedalPhysics()` | No Jev planner, safety envelope or `maneuver` code runs. The controller's pedal and stick inverses are tested against `pedalPhysics()` itself. |
| Determinism | Bit-exact replay **per JS engine**. Each log records `meta.engine` | `Math.sin/atan2/exp/...` differ in the last bit between V8 versions (Finding 4). |

## Observation (the only downlink, `buildObservation()`)

`protocol_version, tick, sim_time_s, ego{speed_mps, accel_mps2, steering, footprint_m}, nav{…}, sensors{lidar_bev, traffic_light}, history[10]`.
Heading is deliberately absent (whitelist §3.1). `sensors.lidar_bev` = `{source, grid, classes, semantic, occupancy,
seq, scan_time_s, age_s}`, or `null` before the first frame. The field name is historical: in the fusion path it
holds the fusion BEV, and `source` says which (`bev-serve:<ckpt>:front-fusion|lidar-only[label]`).

`sensors.traffic_light` is null before the first frame, then
`{source, target_key, color, confidence, seq, scan_time_s, age_s}`. Color is a **model prediction** from RGB
head crops of the very same FusionCamera render used for the fusion JPEG, sent to `/light` as 32×32 RGB.
Static `signalPrior()` geometry selects the ROI and binds it to the current approach; no signal phase or colour
is read by the scanner, perception client or policy. Shared `light-crops.js` performs the same projection,
display conversion input, resampling and label-independent three-slot visibility gate as `light-capture.html`.

`nav` holds the spec fields plus three **declared map-prior extensions** (MAP-PRIOR-SPEC §3 red line 3: explicit and
switchable). They are tagged in `nav.src`:

- `next_control`: the static control type of the next junction (`signal` / `stop` / `roundabout`). This is never a
  signal colour.
- `next_control_key`: a static junction/approach identity, binding a light prediction to the control it governs.
- `route_ego`: the next ≤4 route **nodes** (junction centres) in the ego frame. `--no-route-hint` removes it.
  The policy then uses the standard maneuver command/distance and wheel/speed odometry to keep a single
  commanded turn anchored through the junction. It retains generic road-width, right-angle-turn and stop-line
  geometry priors (3 m lane offset, 11 m trim, stop line 10.5 m before the junction centre); it has no later route
  nodes or map headings. Both modes use the same dwell and BEV motion test.
- Caveat: this world is a grid of straight 12 m roads, so junction centres plus the right-hand-traffic convention
  pin the lane geometry almost exactly (`test/policy.test.js` rebuilds the route to within 0.3 m). The hint is strong.

Tests cover exact key sets, a deep forbidden-key scan, and a no-leak test that moves every NPC and pedestrian,
re-phases every signal and checks that the observation is unchanged (`test/observation.test.js`).

## Baseline policy (`src/policy-bev-baseline.js`)

- **Lateral**: builds the lane path from `route_ego` with the same construction as `makeRoute` (lane centre 3 m right
  of the road centre, quadratic arcs 11 m into and out of junctions). It shifts that path by a **BEV lane-line
  correction only when both lines agree** (divider and edge, consistent and matching each other within 0.3 m).
  Without route nodes, left/right/straight commands select a nominal junction path. Measured wheel steering and
  speed carry that path into later ego frames, preserving its outgoing road axis when nav advances mid-turn.
- **Longitudinal**: speed limit; lateral acceleration ≤ 2 m/s² from curvature; stop for **BEV occupancy** in a
  corridor of vehicle half-width + 0.35 m along the path, sampled every 0.125 m, ignoring a single isolated cell;
  sight distance (always able to stop before the BEV edge); destination stop; stop when the BEV is missing or older
  than 0.5 s; straight-line ego-motion compensation by `v · age_s`. Braking is planned at 3 m/s² toward one exact
  stop station.
- **Signals**: red, amber, missing/occluded, low-confidence, wrong-approach or stale (>0.3 s) light observations
  plan a stop with the front bumper 1 m before the line. Green requires confidence ≥ **0.985** from every visible
  head on the approach and two distinct fresh frames. The conservative entry policy first parks at the line and
  observes a red/amber→green transition; a first-seen green of unknown duration cannot release it. Starting entry
  is limited to the first 2 s after that observed transition, so a blocked car waits for the next cycle.
  There is no timeout-based release. After entering on an
  accepted green the car clears the junction, even if the light subsequently leaves the camera view.
- **Stop signs**: dwell ≥1 s, then proceed after the junction zone (±22 m) has appeared static for 1.5 s, or after
  15 s. Occupancy along the planned path continues to constrain both kinds of junction.
- **Unsupported (the car stops and the episode ends `stuck`)**: roundabouts, U-turns. Highway worlds are rejected
  by `DriveEnv.reset()`.

## Metrics (`src/metrics.js`; evaluator side, reads ground truth)

Sim counters: `crash`, `collisions`, `sim_violations`, `distance_m`, `complete`. Added on top:

| metric | definition |
|---|---|
| `red_light_runs` / `_off_route` / `amber_runs` | the **front bumper** crosses the stop line (10.5 m before the centre) of **any** signal approach, travelling within 60° of it and inside that arm's incoming half, while that approach is red (amber is counted separately). The sim's own count only covers its route, by body centre, within 4 m of the route. |
| `speeding_s`, `max_over_limit_mps` | time with speed > limit + 0.5 m/s (limit as reported by nav) |
| `offroad_s`, `max_offroad_fraction` | time with > 5 % of the footprint outside the road surfaces (`roadOccupancy`) |
| `mean/max_route_offset_m` | body centre's distance from the current route lane polyline (lane-keeping quality) |
| `min_ttc_s`, `near_misses`, `min_gap_moving_m` | continuous constant-velocity TTC over 5 s: swept separating-axis intervals for oriented boxes, analytic circle/rounded-box intersections for circular footprints. Brief contacts between sample times are included. Measured against every vehicle and pedestrian within 40 m while ego speed is at least 0.5 m/s. A near miss = TTC < 1.5 s, counted once per encounter; stopping preserves the encounter. Re-armed when moving TTC exceeds 3 s, or the object leaves the measured range/world. |
| comfort | longitudinal accel, jerk and lateral accel (v · yaw rate) sampled every 0.1 s; max and p95. The crash impulse is excluded. |
| `progress_m`, `route_completion`, `reroutes` | accumulated signed route-station gain. On route replacement, the old and new stations are compared at the same physical pose, so detours/shortcuts earn no instant progress. `route_m` is accumulated progress plus current remaining distance; its denominator changes with a detour, while `initial_route_m` retains the original length. Completion is progress / `route_m` (clamped to 0–1, 1 on arrival). |
| agent | `invalid_actions`, `expired_actions`, `stale_ticks`, `fallback_control_s`, `agent_fault` |
| `stuck_diagnosis` | for `stuck` episodes: NPCs deadlocked at a stop sign by the sim bug (Finding 1) |
| BEV lane gate | share of decisions where the policy's BEV lane-line gate passed, including zero residuals. The JSON field `bev_lane_fix_share` keeps its historical name; this is a consistency rate, not a measure of steering contribution. |

Current summaries and new logs identify **`metrics_version: 2`**: continuous TTC, encounters retained across
stop/resume, and reroute-continuous progress. Replay always re-scores with the current metrics version.

## Results

All runs: 2026-11-02. `_audit/jev` at `495b3f4` plus `fusion-camera.js` (+ worker) as later committed in `b103c06`
(same-tick pairing; the harness does not use `sensor-panels.js`), `bev-serve.py` working copy, default config (control 40 Hz,
decision and BEV 10 Hz, latency 1 tick, route hint on). Logs are in `out/` (git-ignored). The fusion tables below
are re-scored with metrics v2 using `replay.js`; all 16 fusion/frozen-shadow logs replay bit-exactly in Chrome.
The LiDAR-only table is explicitly retained as a historical metrics-v1 snapshot.

### Current front fusion + accepted Kenney light classifier

The light dataset was re-captured with current Kenney geometry, online shadows and the exact FusionCamera /
shared light-head crop pipeline used in the closed loop. Train/validation/test seeds are disjoint:
3456 / 384 / 768 crops. Legacy `light_head.pt` scored **73.57%** on the new test set, so it was preserved and a
separate **`light_head_kenney.pt`** was trained. The new checkpoint scores **99.74% (766/768)**, with **0 red/amber
predicted green**, both offline and through the actual `/light` endpoint. Excluding exact RGB duplicates shared
with train/validation leaves 283 test crops: **99.65% (282/283)**, also 0 unsafe green predictions.
Acceptance, confidence calibration, duplicate audit, coverage limits and reproduction:
[`lights-kenney-2026-11-02/README.md`](../bev-poc/data/lights-kenney-2026-11-02/README.md).

Town seeds 1–6: **5 routes complete; 0 red entries, 0 amber entries, 0 crashes, 0 off-road and 0 speeding**.
The completed routes cover 8 signal junctions. Town 1 remains blocked by the pre-existing Coach STOP deadlock.
All **6 saved logs replay exactly in Chrome**. 78 Node tests, 9 browser rig checks and 6 real-model three-phase /
static-frame-schema checks pass. Logs: `out/2026-11-02-lights-kenney-conservative/town-1-3/` and `town-4-6/`.

| seed | done | t s | progress m (%) | reroutes | crash | red any/off-route | amber | sim viol | speeding s | offroad s | route offset mean/max m | min TTC s | near miss | \|a\| max/p95 | jerk max/p95 | a_lat max | invalid/expired | BEV lane gate | replay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | stuck (Coach@j2-1) | 59.2 | 111/437 (25%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.00/0.00 | 1.49 | 1 | 3.4/2.5 | 39.2/6.4 | 0.0 | 0/0 | 100% | ok (592) |
| 2 | complete | 214.2 | 670/670 (100%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.01/0.28 | 1.40 | 1 | 4.2/2.9 | 37.9/9.4 | 2.3 | 0/0 | 90% | ok (2142) |
| 3 | complete | 70.5 | 371/372 (100%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.01/0.29 | 1.82 | 0 | 3.2/3.0 | 27.2/7.2 | 2.4 | 0/0 | 84% | ok (705) |
| 4 | complete | 108.1 | 435/435 (100%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.03/0.40 | 1.43 | 3 | 7.8/3.0 | 65.1/11.7 | 2.5 | 0/0 | 59% | ok (1081) |
| 5 | complete | 101.1 | 496/496 (100%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.02/0.31 | 1.42 | 1 | 4.0/3.0 | 28.0/10.0 | 2.3 | 0/0 | 67% | ok (1012) |
| 6 | complete | 176.2 | 609/609 (100%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.01/0.29 | 1.40 | 2 | 8.0/3.0 | 58.4/8.1 | 2.3 | 0/0 | 86% | ok (1762) |

The conservative policy waits for an observed fresh green after parking, so it also stops at a first-seen green
whose remaining duration is unknown. Completion times can increase (town 3: 56.3→70.5 s; town 6: 146.7→176.2 s).
Hard braking remains visible in the comfort columns (town 4: 7.8 m/s²; town 6: 8.0 m/s²). These are still a
trained perception model plus a rule-based driver/controller; no driving-policy network was trained.
The initial light integration's premature-green attempt is preserved under `out/2026-11-02-lights-kenney/`;
the acceptance table uses the corrected conservative policy above.

### Historical front fusion — before light integration, `fusion-v5.pt`, online shadows

Logs: `out/2026-11-02-fusion/`; table: `node replay.js --browser out/2026-11-02-fusion/town-*.log.json`.
Chrome 156 on the RTX 4090 (ANGLE D3D11).

**town, seeds 1–6**

| seed | done | t s | progress m (%) | reroutes | crash | red any/off-route | amber | sim viol | speeding s | offroad s | route offset mean/max m | min TTC s | near miss | \|a\| max/p95 | jerk max/p95 | a_lat max | invalid/expired | BEV lane gate | replay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | stuck (Coach@j2-1) | 59.2 | 111/437 (25%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.00/0.00 | 1.49 | 1 | 3.4/2.5 | 39.2/6.4 | 0.0 | 0/0 | 100% | ok (592) |
| 2 | complete | 214.2 | 670/670 (100%) | 0 | - | 0/0 | 1 | 0 | 0.0 | 0.0 | 0.01/0.28 | 1.40 | 2 | 4.2/2.9 | 38.9/11.0 | 2.3 | 0/0 | 90% | ok (2142) |
| 3 | complete | 56.3 | 371/372 (100%) | 0 | - | 1/0 | 0 | 1 | 0.0 | 0.0 | 0.02/0.29 | 1.82 | 0 | 3.2/3.0 | 37.7/8.6 | 2.4 | 0/0 | 80% | ok (563) |
| 4 | complete | 108.1 | 435/435 (100%) | 0 | - | 1/0 | 0 | 1 | 0.0 | 0.0 | 0.03/0.40 | 1.43 | 3 | 4.2/3.0 | 34.8/12.0 | 2.4 | 0/0 | 72% | ok (1081) |
| 5 | complete | 93.0 | 496/496 (100%) | 0 | - | 1/0 | 0 | 1 | 0.0 | 0.0 | 0.02/0.31 | 1.42 | 1 | 4.0/3.0 | 36.3/11.0 | 2.3 | 0/0 | 73% | ok (930) |
| 6 | complete | 146.7 | 609/609 (100%) | 0 | - | 2/0 | 0 | 2 | 0.0 | 0.0 | 0.01/0.29 | 1.25 | 3 | 8.0/3.0 | 58.3/10.2 | 2.3 | 0/0 | 83% | ok (1467) |

**city, seeds 1–2**

| seed | done | t s | progress m (%) | reroutes | crash | red any/off-route | amber | sim viol | speeding s | offroad s | route offset mean/max m | min TTC s | near miss | \|a\| max/p95 | jerk max/p95 | a_lat max | invalid/expired | BEV lane gate | replay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | stuck | 86.8 | 292/646 (45%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.01/0.28 | 1.41 | 1 | 8.0/2.9 | 95.0/7.1 | 2.3 | 0/0 | 44% | ok (868) |
| 2 | stuck (Coach@j2-1) | 53.2 | 80/445 (18%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.00/0.00 | 1.58 | 0 | 3.4/2.2 | 28.6/4.0 | 0.0 | 0/0 | 100% | ok (532) |

How to read it:

- **The fusion loop works end to end.** 5/6 town routes completed with 0 crashes, 0 off-road, 0 speeding, lane offset
  ≤ 0.40 m, and 0 invalid or expired actions. Town seed 1 and city seed 2 are blocked behind the stop-sign deadlock
  (Finding 1), not by the policy. City seed 1 stops at the roundabout, which the baseline does not support.
- **BEV lane gate 72–100 %** on town (bev10: 0–5 %). This measures consistency with the strong navigation prior.
  The measured shift is 0 (at the gate's 0.125 m resolution) in ≥ 95 % of the decisions that pass, with rare outliers
  up to 0.75 m that smoothing damps. It does not establish a camera contribution or sensor-driven lane keeping.
  This A/B changes both LiDAR source and checkpoint: the frozen `bev-v5mix` branch already has lane IoU
  0.6055/0.6814 versus fusion's 0.6145/0.6742 on the same 503 GPU frames (`fusion-v5.pt.ablation.json`). A matched
  camera ablation is needed to attribute any closed-loop improvement to the camera.
- **Red lights are the expected failure.** The 5 completed routes crossed 8 signal junctions: 5 red runs, 1 amber,
  2 green. Colour isn't read; "junction looks static → go" only helps when there is cross traffic. The sim's own
  count agrees on every episode. No stop sign was missed.
- **Hard braking (max |a| = 8 m/s², the controller limit) in two episodes.** Town 6 is real: creeping in a queue,
  the fusion occupancy edge sits 1.3–1.7 m short of the stopped car's rear, so the car creeps and then stops hard.
  City 1 is a phantom on a real building shadow (Finding 3). Everything else stays ≤ 4.2 m/s².
- **Completion times match the LiDAR-only A/B within 0.5 s.** The episode clock is set by stop-line waits and NPC
  queues. Individual decisions do differ (town 3: 398 of 563 planned speeds identical; lateral plans differ by up to
  0.33 m).
- **Wall clock**: 1.0–1.6× sim time per episode with 2–3 Chrome instances sharing one server. Per frame:
  15–25 ms GPU LiDAR, 30–45 ms camera render+encode, 50–160 ms bev-serve round trip under that load.

### Historical route nodes off — before light integration

The repaired `--no-route-hint` mode was run on **town seed 4**, which contains both left and right turns, with
`fusion-v5.pt`, GPU LiDAR, same-tick camera and online shadows. It completed in **108.3 s**, with **0 crashes,
0 off-road time, 0 speeding**, route offset mean/max **0.17/0.57 m**, 0 invalid/expired actions, and exact Chrome
replay of all **1083 ticks**. There was still **1 red run**; signal colour remains outside the policy input.
Max acceleration/jerk were **5.7 m/s² / 64.3 m/s³**, higher than the route-hinted seed-4 run (4.2 / 34.8).
This is a one-seed integration check, not a full route-hint or camera-contribution ablation.

Log: `out/review-fixes/no-route-hint/town-4.log.json`; replay with
`node replay.js --browser out/review-fixes/no-route-hint/town-4.log.json`.
`test/policy.test.js` additionally checks command selection, identical static-junction dwell in both modes,
moving cross traffic, unsupported U-turns and full quiet-world routes with synthetic clear BEV on town seeds 1/4.

### Historical shadow A/B — before light integration, `--shadows frozen`

Logs: `out/2026-11-02-fusion-frozen/`. Phantom brakes at 8 m/s² on town 3, town 4 and city 2 (the shadow of the
start area slides along in front of the car; Finding 3), plus the town 6 queue. Rows: town seeds 1–6, then city seeds 1–2.

| seed | done | t s | progress m (%) | reroutes | crash | red any/off-route | amber | sim viol | speeding s | offroad s | route offset mean/max m | min TTC s | near miss | \|a\| max/p95 | jerk max/p95 | a_lat max | invalid/expired | BEV lane gate | replay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | stuck (Coach@j2-1) | 59.2 | 111/437 (25%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.00/0.00 | 1.49 | 1 | 3.4/2.5 | 39.2/6.4 | 0.0 | 0/0 | 100% | ok (592) |
| 2 | complete | 214.2 | 670/670 (100%) | 0 | - | 0/0 | 1 | 0 | 0.0 | 0.0 | 0.01/0.28 | 1.40 | 2 | 4.2/2.9 | 38.9/11.2 | 2.3 | 0/0 | 90% | ok (2142) |
| 3 | complete | 56.3 | 371/372 (100%) | 0 | - | 1/0 | 0 | 1 | 0.0 | 0.0 | 0.02/0.28 | 1.88 | 0 | 8.0/3.0 | 95.0/10.2 | 2.3 | 0/0 | 80% | ok (563) |
| 4 | complete | 108.1 | 435/435 (100%) | 0 | - | 1/0 | 0 | 1 | 0.0 | 0.0 | 0.03/0.37 | 1.42 | 3 | 8.0/3.0 | 74.6/11.9 | 2.5 | 0/0 | 72% | ok (1081) |
| 5 | complete | 93.0 | 496/496 (100%) | 0 | - | 1/0 | 0 | 1 | 0.0 | 0.0 | 0.02/0.31 | 1.42 | 1 | 4.0/3.0 | 36.3/11.0 | 2.3 | 0/0 | 73% | ok (930) |
| 6 | complete | 146.5 | 609/609 (100%) | 0 | - | 2/0 | 0 | 2 | 0.0 | 0.0 | 0.01/0.29 | 1.25 | 3 | 8.0/3.0 | 95.0/11.7 | 2.3 | 0/0 | 83% | ok (1466) |
| 1 | stuck | 86.5 | 292/646 (45%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.01/0.28 | 1.41 | 1 | 3.9/2.9 | 27.1/6.9 | 2.3 | 0/0 | 44% | ok (865) |
| 2 | stuck (Coach@j2-1) | 50.5 | 66/445 (15%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.00/0.00 | 2.84 | 0 | 8.0/1.5 | 58.7/0.0 | 0.0 | 0/0 | 100% | ok (505) |

### LiDAR-only A/B — `bev10.pt`, Node, box LiDAR, no camera (interim, not the online route)

Logs: `out/2026-11-02/`; replay with `node replay.js`. Recorded before the episode-end tolerance fix: under the
current code, town 1 and city 2 (`stuck`) end one tick earlier, so `replay.js` reports "replay ended early" for those
two (every state hash up to there matches). The rows below are the original run. Rows: town seeds 1–6, then city seeds 1–2.

| seed | done | t s | progress m (%) | reroutes | crash | red any/off-route | amber | sim viol | speeding s | offroad s | route offset mean/max m | min TTC s | near miss | \|a\| max/p95 | jerk max/p95 | a_lat max | invalid/expired | BEV lane gate | replay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | stuck (Coach@j2-1) | 59.1 | 111/437 (25%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.00/0.00 | 1.48 | 1 | 3.5/2.5 | 38.0/6.6 | 0.0 | 0/0 | 0% | ok (591) |
| 2 | complete | 214.2 | 670/670 (100%) | 0 | - | 0/0 | 1 | 0 | 0.0 | 0.0 | 0.01/0.28 | 1.41 | 2 | 4.2/2.9 | 37.9/10.1 | 2.3 | 0/0 | 2% | ok (2142) |
| 3 | complete | 56.3 | 371/372 (100%) | 0 | - | 1/0 | 0 | 1 | 0.0 | 0.0 | 0.02/0.28 | 1.82 | 0 | 3.2/3.0 | 40.0/8.1 | 2.3 | 0/0 | 4% | ok (563) |
| 4 | complete | 108.1 | 435/435 (100%) | 0 | - | 1/0 | 0 | 1 | 0.0 | 0.0 | 0.03/0.43 | 1.41 | 3 | 4.2/3.0 | 34.8/11.8 | 2.5 | 0/0 | 2% | ok (1081) |
| 5 | complete | 93.0 | 496/496 (100%) | 0 | - | 1/0 | 0 | 1 | 0.0 | 0.0 | 0.02/0.28 | 1.42 | 1 | 4.0/3.0 | 36.3/10.6 | 2.3 | 0/0 | 2% | ok (930) |
| 6 | complete | 146.2 | 609/609 (100%) | 0 | - | 2/0 | 0 | 2 | 0.0 | 0.0 | 0.02/0.28 | 1.25 | 3 | 4.2/3.0 | 34.7/10.5 | 2.3 | 0/0 | 2% | ok (1463) |
| 1 | stuck | 86.5 | 292/646 (45%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.02/0.33 | 1.42 | 1 | 4.3/2.9 | 35.1/7.1 | 2.3 | 0/0 | 4% | ok (865) |
| 2 | stuck (Coach@j2-1) | 53.3 | 80/445 (18%) | 0 | - | 0/0 | 0 | 0 | 0.0 | 0.0 | 0.00/0.00 | 1.58 | 0 | 3.4/2.2 | 28.6/4.1 | 0.0 | 0/0 | 0% | ok (533) |

## Findings (outside this folder; described, not patched)

1. **Sim bug: long NPCs deadlock at stop signs.** `simulation.js rule()` counts a stop as served only when the
   *body centre* is < 5.5 m before the line, but NPCs stop with their centre `depth/2 + 0.2` before it
   (`speedEnvelope` and `step`). Bus 11.2 m, Coach 11.7 m and Truck-with-trailer 12.5 m stop at 5.8–6.5 m, so they
   are never served and wait forever with the whole queue behind them. With the ego parked, this happens within
   120 s on **18/20 town and 20/20 city seeds**. Town seed 1 has a Coach at `j2-1`, the first junction of every town
   route. Possible fix: measure the window from the front bumper.
2. **bev10 (LiDAR-only) lane classes are unusable on the current world**: lane IoU ≈ 0.00–0.05 on live headless
   scans, against 0.80/0.86 in `bev10.pt.test.json`. With **fusion-v5** the lane gate passes 72–100 % of town
  decisions. That establishes consistency with the route prior; the matched v5 LiDAR/fusion ablation above shows
  why this comparison does not establish that the camera branch reads the paint.
3. **Ghost shadows in every `render(0, false)` capture, including `capture-fusion.js`, and fusion-v5 brakes for
   shadow edges.** `DriveScene` sets `shadowMap.autoUpdate = false` and only requests a refresh inside
   `render(dt, draw = true)` (`scene.js` ~1347), while `sun` follows the ego on every call. A capture that never
   draws keeps the shadow map from `prepare()`, so shadows of whatever stood near the start pose (a car, a building)
   slide along the road in front of the camera. With those frozen shadows, fusion-v5 marked occupied cells
   ~1 m ahead of the bumper on the shadow edge: 8 m/s² phantom brakes on town 3, town 4 and city 2, with the real lead
   car 13–24 m away. This was reproduced deterministically by re-sensing with the same render history. Refreshing the
   shadow map before each camera frame (`--shadows online`, the default, which is what the app's main loop does)
   removed all three. One phantom remains with correct shadows (city 1, t = 43.2 s, 0.6 s of hard braking, nothing
   in the corridor, a real building shadow across the lane). So the model reacts to road shadows as such. Frames:
   `out/2026-11-02-fusion/evidence/` (frozen ghosts on town 3 and 4, the same city-2 state rendered by a freshly
   prepared scene with no ghost, and the online city-1 building shadow). The two v5
   training frames I looked at show no road shadows at all; training and online inputs probably differ here, which
   is worth checking in the dataset.
4. **Replay is bit-exact only on the same JS engine.** Chrome 156 (V8 15.6) and Node 25 (V8 14.1) return different
   last bits for `Math.atan2` (17.6 % of random inputs), `sin`/`cos` (~3.4 %), `exp`, `log`, `tan`, `atan`, `asin`.
   The sim is deterministic per engine (every log here replays exactly in the engine that wrote it), but a Chrome
   log replayed in Node diverges within 0–70 ticks. Spec §1.5 "可重放" needs a pinned engine. Logs record
   `meta.engine`, and `replay.js` says when a mismatch is cross-engine.
5. **"Free" in the occupancy map does not mean drivable.** The geometric definition (`bev_common.occupancy_from_range`,
   which bev10's head reproduces bit for bit) marks a cell occupied only if its own returns span > 0.3 m in height. A
   cell that sees only an object's top comes out free; a scooter was 21 of 24 cells free. The planner must stop at the
   first occupied cell. My first corridor check sampled every 0.5 m, skipped the scooter's one occupied row and
   rear-ended it. That was my bug, fixed by 0.125 m sampling and locked by a test.
6. `bev-serve.py` GPU path (~line 381): with an occupancy-head checkpoint, `BEV_OCC_GEOMETRY=1` still returns the
   network argmax, despite its startup message (no visible effect for bev10, see 5). `/health` does not report it.

## Not done / limitations

- Light classification has finite acceptance coverage: clean Kenney city/town views, measured lamp sizes of
  roughly 3.5–8 px, current daylight/camera/asset configuration. Occluded or unobservable heads produce unknown
  and stop the car. A stopped, permanently unobservable signal can end an episode as `stuck`.
- No Python `RemoteAgent` bridge; the JS baseline is for development and baselines only (spec §5.2).
- Perception latency is a fixed 1 tick in sim time. TTC is constant-velocity. Red-light checks cover signals only.
- The policy has no hysteresis on obstacle distance. With the fusion occupancy edge 1.3–1.7 m short of a stopped
  car's rear, it creeps and stops hard in queues (town 6).
- The junction state machine also binds its state to `next_control_key`, so a nearer rerouted junction cannot
  inherit the old junction's accepted green/go state.

## Review guide

**What changed**: the harness, shared Kenney light crop/capture code in `_audit/jev`, and light training/evaluation/
serving tools in `capstone/bev-poc`. The accepted light checkpoint is separate from the preserved legacy model.

**Where to look first**

1. `browser/fusion-rig.js: sense()`: render sync → GPU LiDAR → shadow refresh → camera, the same state for both
   sensors, and its checks (≥ 2000 echoes, camera meta = checkpoint meta, no box fallback).
2. `src/perception.js: perceive()`: the wire format (`range ‖ JPEG`, `?pas=0&t=&ct=`), refusal of camera-less frames
   for fusion checkpoints. `test/perception.test.js` pins the bytes.
3. `src/env.js: step()`: validate → install or keep stale → 4 control steps → metrics → perception → log and hash;
   done precedence and the float-time tolerance.
4. `src/observation.js` + `src/nav.js`: the only downlink, and what `navHint` reads from the sim.
5. `src/metrics.js: updateStopLines()` and `constantVelocityTtc()`.

**Least sure about**

- `--shadows online` refreshes the shadow map every 0.1 s; the app refreshes when ≥ 0.12 s passed or the car moved
  ≥ 0.8 m. Close, not identical.
- Signal release relies on calibrated model confidence, fresh pixels and correct static ROI geometry; unknown
  does not permit release. Camera/lighting/asset changes need a new acceptance run.
- `route_ego` is a strong prior in this grid world; whether it is fair for a Sensor Track is a spec decision.
  The repaired `--no-route-hint` mode has the one-seed integration check above; a full matched route-node/camera
  ablation is still needed. Generic junction geometry and vehicle-calibration priors remain in both modes.
- Small sample: 6 town and 2 city seeds per configuration.
