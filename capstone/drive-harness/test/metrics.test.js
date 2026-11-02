import test from "node:test";
import assert from "node:assert/strict";
import { Simulation } from "../../../_audit/jev/src/simulation.js";
import { signalState, makeRoute } from "../../../_audit/jev/src/world.js";
import { move, nearestOnPath } from "../../../_audit/jev/src/math.js";
import { EpisodeMetrics, constantVelocityTtc, signalStopLines, stopSignDeadlocks } from "../src/metrics.js";
import { footprintClearance } from "../../../_audit/jev/src/traffic-safety.js";

/** Find a time in [0, 24) when `line`'s approach shows `color`. */
function timeWith(line, color) {
  for (let t = 0; t < 24; t += 0.05) if (signalState(line.node, t, line.heading).color === color) return t;
  throw new Error(`no ${color} phase`);
}

/** Drive the ego in a straight line across `line` (front bumper from +4 m to -4 m), kinematically. */
function crossLine(sim, metrics, line, { reverse = false } = {}) {
  const h = reverse ? line.heading + Math.PI : line.heading;
  const front = sim.player.depth / 2;
  const start = move(move(line, line.heading + Math.PI / 2, 3), line.heading, reverse ? 4 + front : -4 - front);
  Object.assign(sim.player, { x: start.x, z: start.z, heading: h, speed: 5 });
  for (let k = 0; k < 64; k++) {
    Object.assign(sim.player, move(sim.player, h, 0.125));
    metrics.afterControlStep(0.025);
  }
}

function quietSim(seed = 1) {
  const sim = new Simulation(seed, "town");
  sim.traffic = [];
  sim.pedestrians = [];
  return sim;
}

test("one stop line per (signal junction, incoming arm)", () => {
  const sim = quietSim();
  const expected = sim.world.nodes.filter((n) => n.control === "signal").reduce((a, n) => a + n.neighbors.length, 0);
  assert.equal(signalStopLines(sim.world).length, expected);
});

test("red-light run is counted on an approach that is NOT on the ego route; green and leaving are not", () => {
  const sim = quietSim();
  const onRoute = new Set(sim.player.route.crossings.map((c) => c.nodeId));
  const line = signalStopLines(sim.world).find((l) => !onRoute.has(l.node.id));
  for (const [color, expected] of [["red", 1], ["green", 0]]) {
    const m = new EpisodeMetrics(sim);
    sim.time = timeWith(line, color);
    crossLine(sim, m, line);
    assert.equal(m.summary().red_light_runs, expected, color);
    assert.equal(m.summary().red_light_runs_off_route, expected, color);
  }
  const m = new EpisodeMetrics(sim);
  sim.time = timeWith(line, "red");
  crossLine(sim, m, line, { reverse: true });   // driving away from the junction across the same line
  assert.equal(m.summary().red_light_runs, 0);
});

test("amber crossings are reported separately from red", () => {
  const sim = quietSim();
  const line = signalStopLines(sim.world)[0];
  const m = new EpisodeMetrics(sim);
  sim.time = timeWith(line, "amber");
  crossLine(sim, m, line);
  assert.deepEqual([m.summary().red_light_runs, m.summary().amber_runs], [0, 1]);
});

test("speeding time accrues only above limit + tolerance", () => {
  const sim = quietSim(), m = new EpisodeMetrics(sim), limit = sim.world.theme.limit;
  sim.player.speed = limit + 0.4;
  for (let k = 0; k < 10; k++) m.afterControlStep(0.1);
  sim.player.speed = limit + 1;
  for (let k = 0; k < 10; k++) m.afterControlStep(0.1);
  assert.ok(Math.abs(m.summary().speeding_s - 1) < 1e-9);
  assert.ok(Math.abs(m.summary().max_over_limit_mps - 1) < 1e-9);
});

test("off-road time accrues when the footprint leaves the road surface", () => {
  const sim = quietSim(), m = new EpisodeMetrics(sim);
  for (let k = 0; k < 10; k++) m.afterControlStep(0.1);   // spawn pose is on the road
  assert.equal(m.summary().offroad_s, 0);
  const node = sim.world.byId[sim.player.route.ids[0]];
  Object.assign(sim.player, { x: node.x + 30, z: node.z + 30 });   // inside a block
  for (let k = 0; k < 10; k++) m.afterControlStep(0.1);
  assert.ok(Math.abs(m.summary().offroad_s - 1) < 1e-9);
  assert.ok(Math.abs(m.summary().max_offroad_fraction - 1) < 1e-9);
});

test("TTC against a stopped car ahead and the near-miss count", () => {
  const sim = quietSim(), v = sim.player;
  const other = { id: "vehicle-x", type: "car", width: 1.9, depth: 4.7, speed: 0, heading: v.heading, ...move(v, v.heading, 12) };
  sim.traffic = [other];
  Object.assign(v, { speed: 10 });
  const m = new EpisodeMetrics(sim);
  m.afterControlStep(0.025);
  const gap = 12 - (v.depth + other.depth) / 2;
  assert.ok(Math.abs(m.summary().min_ttc_s - gap / 10) < 1e-3);
  assert.equal(m.summary().near_misses, 1);   // 0.73 s < 1.5 s
  m.afterControlStep(0.025);
  assert.equal(m.summary().near_misses, 1);   // same encounter is counted once
  v.speed = 0;
  m.afterControlStep(0.025);
  assert.equal(m.summary().near_misses, 1);   // not measured while (almost) stopped
});

test("continuous TTC catches a corner collision entirely between 0.1 s samples", () => {
  const a = { x: 0, z: 0, heading: 0, speed: 10, width: 1.9, depth: 4.7 };
  const b = { x: -3.7, z: 2.7, heading: Math.PI / 2, speed: 10, width: 1.9, depth: 4.7 };
  const at = (p, t) => ({ ...p, ...move(p, p.heading, p.speed * t) });
  assert.ok(footprintClearance(a, b) > 0);
  assert.ok(footprintClearance(at(a, 0.05), at(b, 0.05)) < 0);
  assert.ok(footprintClearance(at(a, 0.1), at(b, 0.1)) > 0);
  for (const [first, second] of [[a, b], [b, a]])
    assert.ok(Math.abs(constantVelocityTtc(first, second) - 0.04) < 1e-10);
});

test("continuous TTC respects rotation, parallel motion and the five-second horizon", () => {
  for (const heading of [0, 0.7, -2.1]) {
    const a = { x: 10, z: 20, heading, speed: 2, width: 2, depth: 4 };
    const b = { ...a, ...move(a, heading, 10), speed: 0 };
    assert.ok(Math.abs(constantVelocityTtc(a, b) - 3) < 1e-10);
    assert.equal(constantVelocityTtc(a, { ...b, speed: 2 }), Infinity);
    assert.equal(constantVelocityTtc(a, { ...b, ...move(a, heading, 15) }), Infinity);
    assert.equal(constantVelocityTtc(a, { ...b, ...move(a, heading, 14) }), 5);
    assert.equal(constantVelocityTtc(a, a), 0);
  }
});

test("continuous TTC handles circles and rounded box corners without false positives", () => {
  const circle = { x: 0, z: 0, heading: 0, speed: 1, radius: 0.5 };
  assert.equal(constantVelocityTtc(circle, { ...circle, z: -4, speed: 0 }), 3);
  assert.equal(constantVelocityTtc(circle, { ...circle, x: 1.1, z: -4, speed: 0 }), Infinity);
  const box = { x: 0, z: -5, heading: 0, speed: 0, width: 2, depth: 2 };
  const side = { ...circle, x: 1.3 };
  const expected = 4 - Math.sqrt(0.5 ** 2 - 0.3 ** 2);
  assert.ok(Math.abs(constantVelocityTtc(side, box) - expected) < 1e-10);
  assert.equal(constantVelocityTtc(side, box), constantVelocityTtc(box, side));
  // This point is inside the expanded bounding rectangle, outside the actual rounded corner.
  assert.equal(constantVelocityTtc({ ...circle, x: 1.4, z: -3.6, speed: 0 }, box), Infinity);
});

test("one near miss survives stop/resume and re-arms only after a clear encounter", () => {
  const sim = quietSim(), v = sim.player;
  const other = { id: "same-car", type: "car", width: 1.9, depth: 4.7, speed: 0, heading: v.heading, ...move(v, v.heading, 12) };
  sim.traffic = [other];
  const m = new EpisodeMetrics(sim);
  for (const speed of [10, 0, 10, 0.4, 10]) {
    v.speed = speed;
    m.afterControlStep(0.025);
    assert.equal(m.summary().near_misses, 1);
  }
  v.speed = 1; m.afterControlStep(0.025);  // TTC > 3 s: the encounter is now clear.
  v.speed = 10; m.afterControlStep(0.025);
  assert.equal(m.summary().near_misses, 2);
  sim.traffic = []; m.afterControlStep(0.025);
  sim.traffic = [other]; m.afterControlStep(0.025);
  assert.equal(m.summary().near_misses, 3, "a departed and returning object starts a new encounter");
});

test("oncoming car in the other lane and a pedestrian walking alongside are not near misses", () => {
  const sim = quietSim(), v = sim.player;
  const lane = (d, side) => move(move(v, v.heading, d), v.heading + Math.PI / 2, side);
  sim.traffic = [{ id: "oncoming", type: "car", width: 1.9, depth: 4.7, speed: 14, heading: v.heading + Math.PI, ...lane(20, -6) }];
  sim.pedestrians = [{ id: "walker", type: "pedestrian", width: 0.6, depth: 0.8, speed: 0.9, heading: v.heading, ...lane(6, 4) }];
  v.speed = 10;
  const m = new EpisodeMetrics(sim);
  m.afterControlStep(0.025);
  assert.deepEqual([m.summary().near_misses, m.summary().min_ttc_s], [0, null]);
  // the same oncoming car in OUR lane is a near miss: closing 24 m/s over a ~15 m gap
  sim.traffic[0] = { ...sim.traffic[0], ...lane(20, 0) };
  m.afterControlStep(0.025);
  assert.equal(m.summary().near_misses, 1);
  assert.ok(Math.abs(m.summary().min_ttc_s - (20 - (v.depth + 4.7) / 2) / 24) < 1e-3);
});

test("progress is measured on the current route and survives a reroute (v.s resets)", () => {
  const sim = quietSim(), v = sim.player, m = new EpisodeMetrics(sim);
  const old = v.route;
  // Same destination, new route object starting at the next node: what installRoute() does.
  const next = makeRoute(sim.world, old.ids.slice(1));
  const p = next.points[20];
  const sOld = nearestOnPath(p, old.points).s, sNew = nearestOnPath(p, next.points).s;
  Object.assign(v, { x: p.x, z: p.z, s: sOld });
  const before = m.summary().progress_m;
  v.route = next; v.s = sNew;
  const after = m.summary().progress_m;
  assert.ok(sNew < sOld - 50, "the station really did reset");
  assert.ok(Math.abs(after - before) < 1.5, `progress jumped ${before} -> ${after}`);
  assert.ok(Math.abs(before - sOld) < 1e-6);
});

test("progress is continuous through a real detour, shortcut and further movement", () => {
  const sim = quietSim(), v = sim.player, m = new EpisodeMetrics(sim);
  const original = v.route;
  const detour = makeRoute(sim.world, ["j1-1", "j2-1", "j3-1", "j3-2", "j2-2", "j2-3"]);
  const p = original.points[20];
  Object.assign(v, { x: p.x, z: p.z, s: p.s });
  const before = m.summary();
  v.route = detour; v.s = nearestOnPath(v, detour.points).s;
  const after = m.summary();
  assert.ok(after.route_m > before.route_m + 200, "the new route really contains a detour");
  assert.ok(Math.abs(after.progress_m - before.progress_m) < 1e-9);
  assert.equal(after.initial_route_m, before.initial_route_m);
  assert.ok(after.route_completion > 0 && after.route_completion < before.route_completion);
  assert.deepEqual(m.summary(), after, "repeated summaries must not change the offset");
  const q = detour.points[30], gain = q.s - v.s;
  Object.assign(v, { x: q.x, z: q.z, s: q.s });
  assert.ok(Math.abs(m.summary().progress_m - (before.progress_m + gain)) < 1e-9);
  const advanced = m.summary().progress_m;
  v.route = original; v.s = nearestOnPath(v, original.points).s;
  assert.ok(Math.abs(m.summary().progress_m - advanced) < 1e-9, "a shortcut earns no instant progress");
  assert.ok(m.summary().route_completion < 1);
});

test("comfort: accel and jerk are sampled at the decision period", () => {
  const sim = quietSim(), m = new EpisodeMetrics(sim);
  for (const speed of [0, 1, 2, 3, 3]) { sim.player.speed = speed; m.afterDecisionTick(0.1); }
  const s = m.summary();
  assert.ok(Math.abs(s.max_abs_accel_mps2 - 10) < 1e-9);
  assert.ok(Math.abs(s.max_abs_jerk_mps3 - 100) < 1e-9);   // 10 -> 0 m/s² in one 0.1 s step
});

test("stopSignDeadlocks finds long NPCs stuck short of the 5.5 m served window (sim bug)", () => {
  const sim = new Simulation(1, "town");
  for (let i = 0; i < 800; i++) sim.step(0.05);   // ego parked at spawn, 40 s
  const found = stopSignDeadlocks(sim, 1e9);
  assert.ok(found.some((d) => d.node === "j2-1" && d.depth_m > 10.6 && d.centre_to_line_m > 5.5), JSON.stringify(found));
});
