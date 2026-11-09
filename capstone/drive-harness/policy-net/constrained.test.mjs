import test from "node:test";
import assert from "node:assert/strict";
import { ConstrainedNeuralPolicy } from "./constrained.js";
import { BevBaselinePolicy } from "../src/policy-bev-baseline.js";
import { validateAction } from "../src/action.js";
import { simAt, obsFor, syntheticBev, straightAction } from "../test/helpers.js";
import { AutonomousDriver, drivingFaultMessage } from "../../../_audit/jev/src/autonomous-driver.js";
import { DriveEnv } from "../src/env.js";
import { navHint } from "../src/nav.js";
import { pedalPhysics } from "../../../_audit/jev/src/planning.js";
import { egoToWorld } from "../src/frames.js";
import { TrajectoryController } from "../src/controller.js";
import { maximumBrakingDistance } from "../../../_audit/jev/src/braking.js";

function policy(proposal = straightAction(20, 16, 19)) {
  const p = new ConstrainedNeuralPolicy(null);
  p.neural.act = () => proposal;
  return p;
}
test("neural correction is bounded and cannot lift obstacle, red/unknown signal or missing-BEV stops", () => {
  for (const kind of ["clear", "obstacle", "signal", "missing"]) {
    const sim = simAt(6, "town", 20, 2);
    const bev = kind === "missing" ? null : syntheticBev({ occupied: kind === "obstacle" ? [[-1, 1, 5, 6]] : [] });
    const obs = obsFor(sim, { bev, routeHint: false });
    if (kind === "signal") { obs.nav.next_control = "signal"; obs.nav.distance_to_maneuver_m = 5; }
    const p = policy(), ref = new BevBaselinePolicy({ corridorMargin: 0.55 }).act(obs);
    const a = p.act(obs);
    assert.equal(validateAction(a).status, "accepted");
    assert(a.trajectory.every((q, i) => Math.abs(q[0] - ref.trajectory[i][0]) <= 0.2));
    assert(a.speed_profile_mps.every((v, i) => v <= ref.speed_profile_mps[i]));
    if (ref.debug.reason !== "cruise") {
      assert.deepEqual(a.trajectory, ref.trajectory);
      assert.deepEqual(a.speed_profile_mps, ref.speed_profile_mps);
    }
  }
});
test("network inference failures propagate instead of silently falling back", () => {
  const p = policy(); p.neural.act = () => { throw Error("invalid weights"); };
  assert.throws(() => p.act(obsFor(simAt(1, "town", 10), { bev: syntheticBev(), routeHint: false })), /invalid weights/);
});
test("a distant roundabout does not cap the approach road at ring speed, while entry still requires a stop", () => {
  const sim = simAt(42, "city", 20, 10), base = obsFor(sim, { bev: syntheticBev(), routeHint: false });
  base.nav = { ...base.nav, command: "straight", next_control: "roundabout", next_control_key: "ring",
    distance_to_maneuver_m: 120, remaining_m: 1000 };
  const far = new BevBaselinePolicy({ roundabouts: true }).act(base);
  assert(far.speed_profile_mps[1] > base.ego.speed_mps, "distant ring must allow approach acceleration");
  const near = new BevBaselinePolicy({ roundabouts: true }).act({ ...base, ego: { ...base.ego, speed_mps: 0 },
    nav: { ...base.nav, distance_to_maneuver_m: base.ego.footprint_m[1] / 2 + 1 } });
  assert(near.speed_profile_mps.every((v) => v === 0));
  assert.equal(near.debug.reason, "yield-roundabout");
});
test("rolling cruise plans accelerate below the neural ceiling instead of repeatedly discounting current speed", () => {
  const p = policy(straightAction(8)), controller = new TrajectoryController(), bev = syntheticBev();
  const v = { x: 0, z: 0, heading: 0, speed: 0, steering: 0, wheelSteering: 0 };
  let t = 0, action;
  for (let step = 0; step < 1500; step++) {
    if (step % 5 === 0) { // 10Hz replanning, 50Hz physics on a measured clear straight
      action = p.act({ sim_time_s: t,
        ego: { speed_mps: v.speed, accel_mps2: 0, steering: v.steering, footprint_m: [2, 4.7] },
        nav: { command: "straight", next_control: null, next_control_key: null,
          distance_to_maneuver_m: 1000, remaining_m: 1000, speed_limit_mps: 18 },
        sensors: { lidar_bev: { ...bev, age_s: 0 }, traffic_light: null }, history: [] });
      controller.setTrajectory(validateAction(action).action, v, t);
    }
    const cmd = controller.update(v, v.speed, t, 0.02);
    pedalPhysics(v, cmd.steer, cmd.throttle, cmd.brake, 0.02); t += 0.02;
  }
  // The old discount plateaued at 6.85m/s. The requested 100km/h->40m brake
  // calibration sets the visibility ceiling, including 0.7s response reserve.
  assert(v.speed > 13.5 && v.speed < 16, `clear-road cruise ${v.speed}m/s`);
  assert(maximumBrakingDistance(v.speed) + v.speed * 0.7 <= action.debug.sight_distance_m + 0.1);
  assert(action.debug.neural_speed_cap_mps <= action.debug.speed_ceiling_mps);
});
test("main UI controller brakes on absent/old sensors and never enables legacy autopilot", () => {
  const sim = simAt(1, "town", 10, 5), driver = new AutonomousDriver(sim);
  driver.update(0.025);
  assert(sim.pedals.brake > 0.5); assert.equal(sim.autopilot, false);
  driver.ready = true; driver.lastScan = sim.time - 1; driver.lastWall = performance.now(); driver.update(0.025);
  assert.equal(driver.state, "waiting-sensors"); assert.equal(sim.pedals.throttle, 0);
  driver.failed(Error("service offline")); driver.update(0.025);
  assert.equal(driver.state, "fault"); assert.equal(driver.stats().error, "service offline");
});

test("a rolling ego crosses a confirmed clear green without a line stop or STOP dwell", () => {
  const p = policy(straightAction(8)), controller = new TrajectoryController(), bev = syntheticBev();
  const v = { x: 0, z: 0, heading: 0, speed: 6, steering: 0, wheelSteering: 0 };
  let t = 0, minSpeed = v.speed, sawGreen = false, sawCommitted = false;
  for (let step = 0; step < 300; step++) {
    if (step % 5 === 0) {
      const action = p.act({ sim_time_s: t,
        ego: { speed_mps: v.speed, accel_mps2: 0, steering: v.steering, footprint_m: [2, 4.7] },
        nav: { command: "straight", next_control: "signal", next_control_key: "green-flow",
          distance_to_maneuver_m: Math.max(0, 25 + v.z), remaining_m: 1000, speed_limit_mps: 18 },
        sensors: { lidar_bev: { ...bev, age_s: 0 }, traffic_light: { color: "green", confidence: 0.999,
          target_key: "green-flow", seq: step, age_s: 0 } }, history: [] });
      sawGreen ||= action.debug.junction === "signal:green";
      sawCommitted ||= action.debug.junction === "signal:committed";
      assert(!["stop-line", "wait-dwell", "wait-traffic"].includes(action.debug.reason));
      controller.setTrajectory(validateAction(action).action, v, t);
    }
    const cmd = controller.update(v, v.speed, t, 0.02);
    pedalPhysics(v, cmd.steer, cmd.throttle, cmd.brake, 0.02); t += 0.02;
    minSpeed = Math.min(minSpeed, v.speed);
  }
  assert(sawGreen && sawCommitted); assert(v.z < -30, `did not cross the line: ${v.z}`);
  assert(minSpeed > 4, `unnecessary stop on green: ${minSpeed}`);
});
test("reset discards an outstanding observation without installing its old trajectory", async () => {
  const sim = simAt(1, "town", 10), driver = new AutonomousDriver(sim);
  driver.ready = true;
  const context = driver.capture(); let resolve;
  driver.perception.perceive = () => new Promise((r) => { resolve = r; });
  const pending = driver.consume({}, context);
  driver.reset(); resolve({});
  assert.equal(await pending, null); assert.equal(driver.controller.points, null);
});

test("fresh perception can recover a stopped driver after its old CAN window expires", async () => {
  const sim = simAt(42, "city", 20), d = new AutonomousDriver(sim), free = syntheticBev();
  d.ready = true; d.policy = policy(straightAction(8)); d.policy.planner.p.measuredOdometry = true;
  d.ground.correct = (x) => x;
  d.perception = { source: "recovery-fixture", classes: free.classes,
    async perceive() { return { semantic: free.semantic, occupancy: free.occupancy }; } };
  d.history = [{ dt: 0.1, speed: 0, steering: 0 }];
  await d.consume({}, d.capture());
  sim.time = 10; sim.player.speed = 4;
  d.history = [{ dt: 0.1, speed: 4, steering: 0 }];
  await assert.rejects(d.consume({}, d.capture()), /CAN odometry history/);
  assert.equal(d.temporalResets, 0, "a moving car must brake before re-anchoring");
  d.failed(Error("CAN odometry history does not cover the perception interval"));
  d.update(0.02); assert.equal(sim.pedals.brake, 1);
  sim.player.speed = 0; sim.time += 1;
  d.history = [{ dt: 0.1, speed: 0, steering: 0 }];
  const stale = d.capture(); stale.wall -= 501;
  await assert.rejects(d.consume({}, stale), /Perception frame stale/);
  assert.equal(d.temporalResets, 0, "stale input cannot restart the controller");
  await d.consume({}, d.capture());
  assert.equal(d.temporalResets, 1); assert.equal(d.error, null); assert.equal(d.frames, 2);
  sim.time += 0.05; // the accepted trajectory starts at zero speed at its capture time.
  d.update(0.02); assert.notEqual(d.state, "fault"); assert(sim.pedals.throttle > 0);
});

test("fault status distinguishes stale data, CAN history and service failure", () => {
  assert.match(drivingFaultMessage("Perception frame stale"), /感知数据超时/);
  assert.match(drivingFaultMessage("CAN odometry history does not cover the perception interval"), /里程计历史不足/);
  assert.match(drivingFaultMessage("Failed to fetch"), /感知服务异常/);
});
function intentDriver() {
  // No road, actors or route exist in this fixture: display needs only own pose.
  const sim = { time: 10, player: { x: 10, z: 20, heading: 0 }, world: { type: "city" } };
  const driver = new AutonomousDriver(sim);
  driver.ready = true; driver.lastScan = sim.time; driver.lastWall = performance.now();
  const accepted = validateAction({ trajectory: [[0, 0], [1, 2], [2, 4]] }).action;
  driver.controller.setTrajectory(accepted, sim.player, sim.time);
  return driver;
}
test("BEV intent uses accepted controller points, reprojected into current ego pose without extending them", () => {
  const d = intentDriver();
  d.lastAction = { trajectory: [[20, 100], [20, 100]] }; // raw/rejected debug output must not leak into display
  assert.deepEqual(d.intent().points, [[0, 0], [1, 2], [2, 4]]);
  d.sim.time += 0.25;
  Object.assign(d.sim.player, { x: 11, z: 19, heading: Math.PI / 2 });
  const intent = d.intent();
  assert.equal(intent.source, "accepted-controller-trajectory");
  assert(Math.abs(intent.horizon_s - 0.15) < 1e-9);
  assert.equal(intent.points.length, 2);
  for (const [i, expected] of [[0, [-1, 0]], [1, [-3, 1]]])
    assert(Math.hypot(intent.points[i][0] - expected[0], intent.points[i][1] - expected[1]) < 1e-9);
  intent.points[0][0] = 999;
  assert.notEqual(d.intent().points[0][0], 999, "display must not mutate the control trajectory");
});
test("BEV intent hides on takeover, faults, stale frames, unsupported world, expiry and reset", () => {
  for (const change of [
    (d) => { d.enabled = false; }, (d) => { d.ready = false; },
    (d) => d.failed(Error("offline")), (d) => { d.sim.crash = { type: "vehicle" }; },
    (d) => { d.sim.world.type = "highway"; }, (d) => { d.lastScan -= 0.51; },
    (d) => { d.lastWall -= 501; }, (d) => { d.sim.time -= 0.01; },
    (d) => { d.sim.time += 0.45; }, (d) => d.reset(),
  ]) {
    const d = intentDriver(); assert(d.intent()); change(d); assert.equal(d.intent(), null);
  }
  const d = intentDriver();
  d.controller.reset(); d.lastAction = { trajectory: [[0, 0], [0, 10]] };
  assert.equal(d.intent(), null, "raw output alone is not an executable intent");
});
test("city navigation without route nodes traverses the real ring and completes a closed loop", async () => {
  const free = syntheticBev();
  let env;
  const perception = { source: "clear-ring-fixture", classes: free.classes, async perceive() {
    return { semantic: free.semantic, occupancy: free.occupancy,
      light: { source: "synthetic-cycle", target_key: navHint(env.sim).next_control_key,
        color: env.sim.time % 10 < 6 ? "red" : "green", confidence: 1 } };
  } };
  env = new DriveEnv({ perception, scanner: () => null, routeHint: false, maxTimeS: 220 });
  let { obs } = await env.reset(42, "city");
  env.sim.traffic = []; env.sim.pedestrians = [];
  const p = policy(straightAction(15)); let result, sawRing = false;
  // Exercise the live adapter's physics-rate CAN path, including green entry
  // without a mandatory stop. The harness normally retains only 10Hz history.
  p.planner.p.measuredOdometry = true;
  const motion = [], step = env.sim.step.bind(env.sim);
  env.sim.step = (dt) => {
    step(dt); const v = env.sim.player;
    motion.push({ dt_s: dt, speed_mps: v.speed, accel_mps2: 0, steering: v.steering });
    if (motion.length > 300) motion.shift();
  };
  do {
    obs.history = motion.slice();
    sawRing ||= obs.nav.next_control === "roundabout";
    result = await env.step(p.act(obs)); obs = result.obs;
  } while (!result.done);
  assert(sawRing);
  assert.equal(result.info.done_reason, "complete", JSON.stringify(result.metrics));
  assert.equal(result.metrics.crash, null);
  assert.equal(result.metrics.offroad_s, 0);
  assert(result.metrics.max_route_offset_m < 1.5, JSON.stringify(result.metrics));
});
test("irregular camera intervals preserve the road anchor through a turn using high-rate CAN only", () => {
  const sim = simAt(42, "city", 20, 5), p = new BevBaselinePolicy({ measuredOdometry: true });
  const original = p.commandRoute(obsFor(sim, { routeHint: false }));
  const anchor = egoToWorld(sim.player, [original.entry.x, original.entry.y]);
  const history = [];
  for (let i = 1; i <= 200; i++) {
    const dt = i % 3 === 0 ? 0.02 : 0.0167;
    pedalPhysics(sim.player, i < 80 ? -0.7 : i < 110 ? 0.5 : 0, 0.1, 0, dt); sim.time += dt;
    history.push({ dt, speed: sim.player.speed, accel: 0, steering: sim.player.steering });
    if (i % 7 !== 0 && i !== 200) continue;
    const next = p.commandRoute(obsFor(sim, { routeHint: false, history }));
    const actual = egoToWorld(sim.player, [next.entry.x, next.entry.y]);
    assert(Math.hypot(actual.x - anchor.x, actual.z - anchor.z) < 1e-7);
  }
  assert.throws(() => p.commandRoute({ ...obsFor(sim, { routeHint: false }), sim_time_s: sim.time + 1 }), /odometry history/);
});
