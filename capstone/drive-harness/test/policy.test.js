import test from "node:test";
import assert from "node:assert/strict";
import { nearestOnPath } from "../../../_audit/jev/src/math.js";
import { navHint } from "../src/nav.js";
import { BevBaselinePolicy, lanePath } from "../src/policy-bev-baseline.js";
import { validateAction } from "../src/action.js";
import { egoToWorld, bevIndex } from "../src/frames.js";
import { simAt, obsFor, syntheticBev } from "./helpers.js";
import { DriveEnv } from "../src/env.js";

test("lane path rebuilt from nav route nodes + prior matches the planned route (town, no roundabouts)", () => {
  for (const seed of [1, 2, 3, 42]) {
    const route = simAt(seed, "town", 0).player.route;
    for (let s = 5; s < route.length - 45; s += 7) {
      const sim = simAt(seed, "town", s);
      const nav = obsFor(sim).nav;
      const { raw, unsupported } = lanePath(nav.route_ego);
      assert.equal(unsupported, null);
      for (const p of raw) {
        const w = egoToWorld(sim.player, [p.x, p.y]);
        const near = nearestOnPath(w, route.points);
        if (near.s < s - 1 || near.s > s + 45) continue;   // only the stretch the policy plans over
        assert.ok(near.distance < 0.3, `seed ${seed} s=${s}: prior path is ${near.distance.toFixed(2)} m off the route`);
      }
    }
  }
});

function act(policy, sim, bev, options = {}) {
  const a = policy.act(obsFor(sim, { bev, ...options }));
  const check = validateAction(a);
  assert.equal(check.status, "accepted", JSON.stringify(check.errors));
  assert.deepEqual(check.warnings, []);
  return a;
}

test("clear BEV from standstill: accelerates along the route, valid action", () => {
  const sim = simAt(1, "town", 20, 0);
  const a = act(new BevBaselinePolicy(), sim, syntheticBev());
  assert.equal(a.debug.reason, "cruise");
  assert.ok(a.speed_profile_mps.at(-1) > 3);
  for (let i = 1; i < a.speed_profile_mps.length; i++) assert.ok(a.speed_profile_mps[i] >= a.speed_profile_mps[i - 1]);
});

test("occupied cells 15 m ahead in the corridor: slows to stop short of them", () => {
  const sim = simAt(1, "town", 20, 8);
  const bev = syntheticBev({ occupied: [[-0.5, 0.5, 15, 16]] });
  const a = act(new BevBaselinePolicy(), sim, bev);
  assert.equal(a.debug.reason, "obstacle");
  assert.ok(Math.abs(a.debug.obstacle_m - 15) < 0.6, `obstacle at ${a.debug.obstacle_m}`);
  assert.ok(a.speed_profile_mps.at(-1) < 1);
  const last = a.trajectory.at(-1)[1];
  assert.ok(last < 15 - sim.player.depth / 2, `plans to drive to ${last} m`);
});

test("occupied cells beside the corridor (adjacent lane) do not change the plan", () => {
  const sim = simAt(1, "town", 20, 8);
  const a = act(new BevBaselinePolicy(), sim, syntheticBev({ occupied: [[-4.5, -2.5, 8, 20]] }));
  const clear = act(new BevBaselinePolicy(), sim, syntheticBev());
  assert.equal(a.debug.obstacle_m, null);
  assert.deepEqual(a.speed_profile_mps, clear.speed_profile_mps);
  assert.ok(a.speed_profile_mps[1] > a.speed_profile_mps[0]);   // still accelerating now
});

test("a one-cell-thick face (a single occupied BEV row) is still detected", () => {
  // LiDAR sees only the near face of a vehicle; its occupied footprint is often one 0.25 m row.
  for (const a of [4.3, 4.45, 7.1, 7.2]) {
    const sim = simAt(1, "town", 20, 1);
    const policy = act(new BevBaselinePolicy(), sim, syntheticBev({ occupied: [[-0.5, 1.25, a, a]] }));
    assert.ok(policy.debug.obstacle_m !== null && Math.abs(policy.debug.obstacle_m - a) < 0.3, `row at ${a}: ${policy.debug.obstacle_m}`);
  }
});

test("a single isolated occupied cell is treated as noise", () => {
  const sim = simAt(1, "town", 20, 8);
  const a = act(new BevBaselinePolicy(), sim, syntheticBev({ occupied: [[0, 0, 12, 12]] }));
  assert.equal(a.debug.obstacle_m, null);
});

function withLaneLines(bev, dividerX, edgeX) {
  const dashed = bev.classes.indexOf("lane_dashed"), solid = bev.classes.indexOf("lane_solid");
  for (let a = 0; a <= 25; a += 0.25) {
    if (dividerX !== null) bev.semantic[bevIndex(dividerX, a)] = dashed;
    if (edgeX !== null) bev.semantic[bevIndex(edgeX, a)] = solid;
  }
  return bev;
}

test("BEV lane lines shift the path only when both lines agree", () => {
  const sim = simAt(1, "town", 20, 5);   // straight road, ego on the lane centre (divider -3 m, edge +2.5 m)
  const run = (dividerX, edgeX) => act(new BevBaselinePolicy(), sim, withLaneLines(syntheticBev(), dividerX, edgeX));
  const both = run(-2.5, 3.0);
  assert.ok(Math.abs(both.debug.lane_shift_m - 0.5) < 0.13, `shift ${both.debug.lane_shift_m}`);
  assert.ok(both.trajectory[3][0] > 0.1, "path moved right towards the measured lane centre");
  assert.equal(run(-2.5, null).debug.lane_shift_m, null);         // one line only
  assert.equal(run(-2.5, 2.0).debug.lane_shift_m, null);          // lines disagree (+0.5 vs -0.5)
  assert.equal(run(null, null).debug.lane_shift_m, null);
});

test("stale or missing BEV -> stop", () => {
  const sim = simAt(1, "town", 20, 6);
  sim.time = 5;
  const stale = act(new BevBaselinePolicy(), sim, syntheticBev({ scanTime: 4 }));
  assert.equal(stale.debug.reason, "stale-bev");
  assert.ok(stale.speed_profile_mps.slice(1).every((v) => v === 0), JSON.stringify(stale.speed_profile_mps));
  assert.equal(act(new BevBaselinePolicy(), sim, null).debug.reason, "no-bev");
});

test("stop junction: stops at the line, waits for dwell + a static BEV, then goes", () => {
  const base = simAt(1, "town", 0);
  const c = base.player.route.crossings[0];
  const front = base.player.depth / 2;
  const sim = simAt(1, "town", c.stopS - front - 1.0, 0);   // front bumper 1 m before the stop line
  const policy = new BevBaselinePolicy();
  const states = [];
  for (let k = 0; k < 40; k++) {
    sim.time = k * 0.1;
    const a = act(policy, sim, syntheticBev({ seq: k + 1, scanTime: sim.time }));
    states.push(a.debug.junction);
    if (k < 10) assert.ok(a.speed_profile_mps.every((v) => v === 0), `moved at k=${k}`);
  }
  assert.equal(states[0], "stop:approach");
  assert.ok(states.includes("stop:wait"));
  const go = states.indexOf("stop:go");
  assert.ok(go > 0, JSON.stringify(states));
  assert.ok(go * 0.1 >= policy.p.quietS, `went after ${go * 0.1} s`);
});

test("waiting at the line: changing occupancy keeps the car waiting past the former 15s timeout", () => {
  const base = simAt(1, "town", 0);
  const c = base.player.route.crossings[0];
  const sim = simAt(1, "town", c.stopS - base.player.depth / 2 - 1.0, 0);
  const policy = new BevBaselinePolicy();
  let last;
  for (let k = 0; k < 220; k++) {
    sim.time = k * 0.1;
    // a "car" sweeping across the junction, 14 m ahead, moving 1 m per frame
    const x = -12 + (k % 24);
    last = act(policy, sim, syntheticBev({ seq: k + 1, scanTime: sim.time, occupied: [[x, x + 4, 13, 15]] })).debug;
  }
  assert.equal(last.junction, "stop:wait");
  assert.equal(last.reason, "wait-traffic");
});

test("destination: plans to stop at the end of the route", () => {
  const base = simAt(1, "town", 0);
  const sim = simAt(1, "town", base.player.route.length - 12, 6);
  const a = act(new BevBaselinePolicy(), sim, syntheticBev());
  assert.equal(a.debug.reason, "destination");
  assert.ok(a.speed_profile_mps.at(-1) < 0.5);
});

test("without route nodes, left/right/straight commands produce distinct valid trajectories", () => {
  const sim = simAt(1, "town", 20, 6);
  const observation = obsFor(sim, { bev: syntheticBev(), routeHint: false });
  assert.equal(observation.nav.route_ego, undefined);
  const plans = {};
  for (const command of ["left", "right", "straight"]) {
    const obs = { ...observation, nav: { ...observation.nav, command, distance_to_maneuver_m: 3, next_control: null } };
    plans[command] = new BevBaselinePolicy().act(obs);
    assert.equal(validateAction(plans[command]).status, "accepted");
  }
  assert.ok(plans.left.trajectory.at(-1)[0] < -1);
  assert.ok(plans.right.trajectory.at(-1)[0] > 1);
  assert.ok(plans.straight.trajectory.every(([x]) => Math.abs(x) < 1e-9));
});

test("without route nodes, static-junction dwell matches the hinted policy and cross traffic still blocks", () => {
  const base = simAt(1, "town", 0), c = base.player.route.crossings[0];
  const firstGo = [];
  for (const routeHint of [true, false]) {
    const sim = simAt(1, "town", c.stopS - base.player.depth / 2 - 1, 0);
    const quiet = new BevBaselinePolicy(), traffic = new BevBaselinePolicy();
    let go = null, last;
    for (let k = 0; k < 40; k++) {
      sim.time = k * 0.1;
      const frame = { seq: k + 1, scanTime: sim.time };
      const q = act(quiet, sim, syntheticBev(frame), { routeHint });
      if (go === null && q.debug.junction === "stop:go") go = sim.time;
      const x = -12 + k % 24;
      last = act(traffic, sim, syntheticBev({ ...frame, occupied: [[x, x + 4, 13, 15]] }), { routeHint });
    }
    firstGo.push(go);
    assert.ok(go !== null && go < 3, `routeHint=${routeHint}: must not wait for the 15 s timeout`);
    assert.equal(last.debug.junction, "stop:wait");
    assert.equal(last.debug.reason, "wait-traffic");
  }
  assert.equal(firstGo[0], firstGo[1]);
});

test("without route nodes, U-turns remain explicitly unsupported", () => {
  const sim = simAt(1, "town", 20, 5);
  const obs = obsFor(sim, { bev: syntheticBev(), routeHint: false });
  obs.nav.command = "uturn"; obs.nav.next_control = "stop"; obs.nav.distance_to_maneuver_m = 10;
  assert.equal(new BevBaselinePolicy().act(obs).debug.reason, "unsupported-maneuver");
});

test("without route nodes, closed-loop turns survive nav advancing before the arc ends", async () => {
  // Isolate maneuver/control behavior: synthetic clear perception and no traffic. Ground truth
  // is used only for scenario setup and scoring; the agent receives the ordinary observation.
  const free = syntheticBev(), commands = new Set();
  for (const seed of [1, 4]) {
    const perception = { source: "clear-test", classes: free.classes,
      async perceive() { return { semantic: free.semantic, occupancy: free.occupancy,
        light: { source: "synthetic-cycle", target_key: navHint(env.sim).next_control_key,
          color: env.sim.time % 10 < 6 ? "red" : "green", confidence: 1 } }; } };
    const env = new DriveEnv({ perception, scanner: () => null, routeHint: false, maxTimeS: 100 });
    let { obs } = await env.reset(seed, "town");
    env.sim.traffic = []; env.sim.pedestrians = [];
    const policy = new BevBaselinePolicy();
    let result;
    do {
      assert.equal(obs.nav.route_ego, undefined);
      commands.add(obs.nav.command);
      result = await env.step(policy.act(obs));
      obs = result.obs;
    } while (!result.done);
    assert.equal(result.info.done_reason, "complete", `seed ${seed}`);
    assert.equal(result.metrics.crash, null);
    assert.equal(result.metrics.offroad_s, 0);
    assert.equal(result.metrics.invalid_actions, 0);
    assert.ok(result.metrics.max_route_offset_m < 1, `seed ${seed}: offset ${result.metrics.max_route_offset_m}`);
  }
  assert.ok(commands.has("left") && commands.has("right") && commands.has("straight"));
});

function signalFixture() {
  const base = simAt(2, "town", 0);
  const c = base.player.route.crossings.find((c) => base.world.byId[c.nodeId].control === "signal");
  const sim = simAt(2, "town", c.stopS - base.player.depth / 2 - 1, 0);
  const key = navHint(sim).next_control_key;
  const observation = (color, seq, extra = {}) => {
    sim.time = seq * 0.1;
    return obsFor(sim, { bev: syntheticBev({ scanTime: sim.time }), light: color === null ? null : {
      source: "synthetic-camera", target_key: key, color, confidence: 0.999, seq, scanTime: sim.time, ...extra,
    } });
  };
  return { sim, key, observation };
}

test("red/amber/missing/uncertain signals stay stopped past the old 15-second timeout", () => {
  for (const color of ["red", "amber", "unknown", null]) {
    const { observation } = signalFixture(), policy = new BevBaselinePolicy();
    for (let tick = 0; tick <= 200; tick++) {
      const action = policy.act(observation(color, tick));
      assert.ok(action.speed_profile_mps.every((v) => v === 0), `${color} moved at ${tick / 10}s`);
    }
  }
});

test("green release needs two new, confident, fresh frames on this approach", () => {
  const { observation } = signalFixture(), policy = new BevBaselinePolicy();
  policy.act(observation("red", 0));
  assert.equal(policy.act(observation("green", 1)).debug.junction, "signal:unknown");
  assert.equal(policy.act(observation("green", 1)).debug.junction, "signal:unknown", "reusing one sequence is not confirmation");
  assert.equal(policy.act(observation("green", 2)).debug.junction, "signal:green");
  assert.equal(policy.act(observation("amber", 3)).debug.junction, "signal:amber", "a prior go cannot override amber");
  assert.equal(policy.act(observation("green", 4, { confidence: 0.98 })).debug.junction, "signal:unknown");
  assert.equal(policy.act(observation("green", 5, { scanTime: 0 })).debug.junction, "signal:unknown");
  assert.equal(policy.act(observation("green", 6, { target_key: "another-approach" })).debug.junction, "signal:unknown");
  assert.equal(policy.act(observation(null, 7)).debug.junction, "signal:unknown");
});

test("repeated sensed green below the release threshold stays stopped without accumulating confirmation", () => {
  const { observation } = signalFixture(), policy = new BevBaselinePolicy();
  for (let tick = 0; tick <= 200; tick++) {
    const action = policy.act(observation("green", tick, { confidence: 0.98 }));
    assert.equal(action.debug.junction, "signal:unknown");
    assert(action.speed_profile_mps.every((v) => v === 0), "displayed green must not bypass the control gate");
  }
});

test("an accepted green clears the entered junction, and a new approach cannot inherit it", () => {
  const { observation, sim } = signalFixture(), policy = new BevBaselinePolicy();
  policy.act(observation("red", 0));
  policy.act(observation("green", 1)); policy.act(observation("green", 2));
  const entered = observation(null, 3); entered.nav.distance_to_maneuver_m = 0;
  assert.equal(policy.act(entered).debug.junction, "signal:committed");
  const next = observation("red", 4); next.nav.next_control_key = "new-signal-approach";
  next.nav.distance_to_maneuver_m = sim.player.depth / 2 + 1;
  assert.equal(policy.act(next).debug.junction, "signal:unknown");
});

test("confirmed first-seen green releases, and a queue cannot expire a still-valid green", () => {
  const { observation } = signalFixture(), policy = new BevBaselinePolicy();
  assert.equal(policy.act(observation("green", 0)).debug.junction, "signal:unknown");
  for (let i = 1; i < 100; i++) assert.equal(policy.act(observation("green", i)).debug.junction, "signal:green");
  assert.equal(policy.act(observation("amber", 100)).debug.junction, "signal:amber");
  assert.equal(policy.act(observation("green", 101)).debug.junction, "signal:unknown");
  assert.equal(policy.act(observation("green", 102)).debug.junction, "signal:green");
});
