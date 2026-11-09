import test from "node:test";
import assert from "node:assert/strict";
import { SPEC, INPUTS, GRID_FEATURES, PolicyEncoder, actionTarget } from "./encode.js";
import { decodeAction, forward } from "./network.js";
import { validateAction } from "../src/action.js";
import { syntheticBev, obsFor, simAt } from "../test/helpers.js";

test("encoder ignores map route nodes, identities and injected truth", () => {
  const sim = simAt(3, "town", 0), obs = obsFor(sim, { bev: syntheticBev() });
  const a = new PolicyEncoder().encode(obs);
  const changed = structuredClone(obs);
  changed.nav.route_ego = [[999, 999], [0, -333]]; changed.traffic = sim.traffic; changed.world = sim.world;
  changed.nav.next_control_key = "another-static-id";
  assert.deepEqual(a, new PolicyEncoder().encode(changed));
  assert.equal(a.length, INPUTS);
});
test("missing BEV stays unknown, one-cell obstacles and thin paint survive pooling", () => {
  const sim = simAt(3, "town", 0), obs = obsFor(sim);
  const a = new PolicyEncoder().encode(obs), area = SPEC.grid ** 2;
  assert(a.subarray(area, 2 * area).every((x) => x === 1));
  obs.sensors.lidar_bev = { ...syntheticBev(), grid: { n: 256, cell_m: .25, half_m: 32 }, age_s: .1 };
  obs.sensors.lidar_bev.occupancy[257] = 2; obs.sensors.lidar_bev.semantic[257] = 6;
  const b = new PolicyEncoder().encode(obs);
  assert.equal(b[0], 1); assert.equal(b[3 * area], 1);
});
test("context resets between episodes and rejects a different label table", () => {
  const obs = obsFor(simAt(3, "town", 0)), encoder = new PolicyEncoder();
  encoder.encode(obs); const b = encoder.encode(obs);
  assert.notDeepEqual(b, new PolicyEncoder().encode(obs));
  encoder.reset(); assert.deepEqual(encoder.encode(obs), new PolicyEncoder().encode(obs));
  obs.sensors.lidar_bev = { ...syntheticBev(), grid: { n: 256, cell_m: .25, half_m: 32 }, classes: ["wrong"] };
  assert.throws(() => encoder.encode(obs), /incompatible/);
});
test("layer ordering, non-finite rejection, and decoded action validity", () => {
  const bias = Array(48).fill(.1), model = { spec: SPEC, layers: [{ weight: Array(INPUTS * 48).fill(0), bias }] };
  const y = forward(model, new Float32Array(INPUTS));
  assert(Math.abs(y[10] - .1) < 1e-6);
  assert.equal(validateAction(decodeAction(y)).status, "accepted");
  model.layers[0].bias[2] = NaN; assert.throws(() => forward(model, new Float32Array(INPUTS)), /invalid/);
  const teacher = { trajectory: [[0, 0], [1, 2]], speed_profile_mps: [0, 4] };
  const target = actionTarget(teacher);
  assert(Math.abs(target[47] - .2) < 1e-6);
  assert.equal(GRID_FEATURES, 5120);
});
