import test from "node:test";
import assert from "node:assert/strict";
import { encodePassage, LIDAR_COMMON } from "../../../_audit/jev/src/sensors.js";
import { rng } from "../../../_audit/jev/src/math.js";
import { worldToEgo, egoToWorld, bevIndex, bevCellCenter, BEV_CELL_M } from "../src/frames.js";

test("world -> ego -> world round trip is exact to 1e-9 (spec §2.2)", () => {
  const r = rng(7);
  for (let k = 0; k < 1000; k++) {
    const ego = { x: (r() - 0.5) * 800, z: (r() - 0.5) * 800, heading: (r() - 0.5) * 20 };
    const p = { x: (r() - 0.5) * 800, z: (r() - 0.5) * 800 };
    const back = egoToWorld(ego, worldToEgo(ego, p));
    assert.ok(Math.abs(back.x - p.x) < 1e-9 && Math.abs(back.z - p.z) < 1e-9);
  }
});

test("ego axes: heading 0 faces north (-z), heading 90deg faces east (+x)", () => {
  const near = ([r, a], [er, ea]) => assert.ok(Math.abs(r - er) < 1e-9 && Math.abs(a - ea) < 1e-9, `[${r}, ${a}]`);
  const north = { x: 0, z: 0, heading: 0 };
  near(worldToEgo(north, { x: 0, z: -10 }), [0, 10]);   // ahead
  near(worldToEgo(north, { x: 3, z: 0 }), [3, 0]);      // right
  const east = { x: 0, z: 0, heading: Math.PI / 2 };
  near(worldToEgo(east, { x: 10, z: 0 }), [0, 10]);
  near(worldToEgo(east, { x: 0, z: 3 }), [3, 0]);       // south is right of east
});

test("bevIndex matches the grid that sensors.js encodePassage writes", () => {
  for (const [right, ahead] of [[5.1, 12.3], [-17.8, 3.3], [0.06, -20.4], [30.9, 31.2]]) {
    const q = { right, ahead, distance: Math.hypot(right, ahead - LIDAR_COMMON.mountAhead) };
    const pas = encodePassage([q]);
    assert.ok(pas[bevIndex(right, ahead)] > 0, `end cell of ray to [${right}, ${ahead}] not marked`);
    // every marked cell lies on the ray from the mount to the point
    for (let i = 0; i < pas.length; i++) {
      if (!pas[i]) continue;
      const [cr, ca] = bevCellCenter(i);
      const dx = right, da = ahead - LIDAR_COMMON.mountAhead, L = Math.hypot(dx, da);
      const off = Math.abs((cr * da - (ca - LIDAR_COMMON.mountAhead) * dx) / L);
      assert.ok(off <= BEV_CELL_M * Math.SQRT1_2 + 1e-9, `cell ${i} is ${off} m off the ray`);
    }
  }
  assert.equal(bevIndex(32.1, 0), -1);
  assert.equal(bevIndex(0, -32.1), -1);
});
