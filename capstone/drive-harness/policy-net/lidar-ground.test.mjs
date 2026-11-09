import test from "node:test";
import assert from "node:assert/strict";
import { LidarGroundConfirmation } from "./lidar-ground.js";
import { bevIndex } from "../src/frames.js";
test("flat-ground confirmation clears measured road errors, preserves raised objects, unknown and unobserved cells", () => {
  const semantic = new Uint8Array(65536).fill(1), occupancy = new Uint8Array(65536).fill(0), points = [];
  for (let a = 4; a < 9; a += 0.125) points.push({ right: -1, ahead: a, up: 0.065 - 1.52 });
  const flat = bevIndex(0.5, 3.5), raised = bevIndex(1, 5), unseen = bevIndex(0, 12), object = bevIndex(-0.5, 5);
  for (const i of [flat, raised, unseen, object]) occupancy[i] = 2;
  semantic[object] = 2;
  for (const [right, ahead, height] of [[0.5, 3.5, 0.065], [1, 5, 0.065], [1, 5, 0.5], [-0.5, 5, 0.065]])
    for (let k = 0; k < 2; k++) points.push({ right, ahead, up: height - 1.52 });
  const result = new LidarGroundConfirmation().correctPoints({ semantic, occupancy }, points);
  assert.equal(result.occupancy[flat], 1);
  for (const i of [raised, unseen, object]) assert.equal(result.occupancy[i], 2);
  assert.equal(result.occupancy[bevIndex(2, 5)], 0);
  assert.equal(occupancy[flat], 2, "original network result retained");
  assert.equal(result.groundCorrections, 1);
});
