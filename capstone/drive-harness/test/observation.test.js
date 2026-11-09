// Observation whitelist and no-leak tests (interface spec §3, §11 protocol / no-leak).
import test from "node:test";
import assert from "node:assert/strict";
import { OBS_KEYS, EGO_KEYS, NAV_KEYS, BEV_KEYS, LIGHT_KEYS, HISTORY_KEYS, buildObservation } from "../src/observation.js";
import { simAt, obsFor, syntheticBev } from "./helpers.js";

// Names of simulator state that must never appear anywhere in an observation.
const FORBIDDEN = ["traffic", "pedestrians", "world", "perception", "sensorRange", "objects", "signal",
  "signalState", "color", "walk", "edges", "laneLines", "route", "points", "crossings", "destination",
  "x", "z", "heading", "heading_deg", "position", "id", "lock", "stops", "player", "discovered"];

function walk(value, path, visit) {
  visit(value, path);
  if (value && typeof value === "object" && !ArrayBuffer.isView(value))
    for (const [k, v] of Object.entries(value)) walk(v, `${path}.${k}`, visit);
}

test("observation has exactly the whitelisted keys at every level", () => {
  const sim = simAt(1, "town", 40, 3);
  const history = [{ dt: 0.1, speed: 3, accel: 0, steering: 0 }];
  const obs = obsFor(sim, { bev: syntheticBev({ scanTime: 0 }), history });
  assert.deepEqual(Object.keys(obs), OBS_KEYS);
  assert.deepEqual(Object.keys(obs.ego), EGO_KEYS);
  assert.deepEqual(Object.keys(obs.nav).sort(), [...NAV_KEYS].sort());
  assert.deepEqual(Object.keys(obs.sensors), ["lidar_bev", "traffic_light"]);
  assert.equal(obs.sensors.traffic_light, null);
  assert.deepEqual(Object.keys(obs.sensors.lidar_bev), BEV_KEYS);
  for (const h of obs.history) assert.deepEqual(Object.keys(h), HISTORY_KEYS);
  assert.equal(obsFor(sim, { routeHint: false }).nav.route_ego, undefined);
});

test("no forbidden key and no non-plain value anywhere in the observation", () => {
  const obs = obsFor(simAt(2, "city", 60, 5), { bev: syntheticBev() });
  walk(obs, "obs", (value, path) => {
    const key = path.split(".").at(-1);
    assert.ok(!FORBIDDEN.includes(key) || path === "obs.sensors.traffic_light.color", `forbidden key at ${path}`);
    const ok = value === null || ["number", "string", "boolean"].includes(typeof value) || Array.isArray(value)
      || ArrayBuffer.isView(value) || Object.getPrototypeOf(value) === Object.prototype;
    assert.ok(ok, `non-plain value at ${path}`);
  });
});

test("perceived light has an exact whitelist and never copies extra server/GT fields", () => {
  const light = { source: "model:test", target_key: "j2:0", color: "amber", confidence: 0.997,
    seq: 4, scanTime: 1, signalState: "red", world: { offset: 123 } };
  const observation = buildObservation({ tick: 1, simTime: 1.1,
    ego: { speed: 0, accel: 0, steering: 0, width: 2, depth: 4 },
    nav: { command: "straight", destination_ego: [0, 10], next_control_key: "j2:0" },
    light, bev: null, history: [] });
  assert.deepEqual(Object.keys(observation.sensors.traffic_light), LIGHT_KEYS);
  assert.equal(observation.sensors.traffic_light.color, "amber");
  assert.ok(Math.abs(observation.sensors.traffic_light.age_s - 0.1) < 1e-10);
  assert.equal(observation.sensors.traffic_light.world, undefined);
  light.color = "green";
  assert.equal(observation.sensors.traffic_light.color, "amber", "the observation owns its scalar copy");
});

test("observation does not change when dynamic world state (traffic, pedestrians, signals) changes", () => {
  const a = simAt(3, "town", 80, 6), b = simAt(3, "town", 80, 6);
  for (const v of b.traffic) { v.x += 37; v.z -= 11; v.speed = 9; v.heading += 1; }
  for (const p of b.pedestrians) { p.x += 5; p.walking = !p.walking; }
  for (const n of b.world.nodes) n.offset = (n.offset + 7) % 24;
  b.time = 13.7;
  const oa = obsFor(a), ob = obsFor(b);
  ob.sim_time_s = oa.sim_time_s;   // the clock is allowed to differ; nothing else is
  assert.deepEqual(ob, oa);
});

test("BEV age is reported in sim time; missing BEV is null, not a fake frame", () => {
  const sim = simAt(1, "town", 40);
  sim.time = 2.5;
  const obs = obsFor(sim, { bev: syntheticBev({ scanTime: 2.3 }) });
  assert.ok(Math.abs(obs.sensors.lidar_bev.age_s - 0.2) < 1e-12);
  assert.equal(obsFor(sim).sensors.lidar_bev, null);
});

test("nav hint fields: command, distances and ego-frame destination are consistent", () => {
  const sim = simAt(1, "town", 40);
  const nav = obsFor(sim).nav;
  const c = sim.player.route.crossings[0];
  assert.ok(Math.abs(nav.distance_to_maneuver_m - (c.stopS - 40)) < 1e-6);
  assert.ok(Math.abs(nav.remaining_m - (sim.player.route.length - 40)) < 1e-6);
  assert.equal(nav.speed_limit_mps, sim.world.theme.limit);
  assert.equal(nav.next_control, sim.world.byId[c.nodeId].control);
  assert.equal(nav.route_ego.length, 4);
  // first junction of every town route is a left turn at j2-1 (see README)
  assert.equal(nav.command, "left");
});
