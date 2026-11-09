// Shared test fixtures. Ground truth is used here only to SET UP scenarios and to CHECK results.
import { Simulation } from "../../../_audit/jev/src/simulation.js";
import { pointAt, heading } from "../../../_audit/jev/src/math.js";
import { CLASS_NAME } from "../../../_audit/jev/src/sensors.js";
import { navHint } from "../src/nav.js";
import { buildObservation } from "../src/observation.js";
import { bevIndex } from "../src/frames.js";

/** A sim with the ego teleported onto its planned route at station s, heading along the route. */
export function simAt(seed, type, s, speed = 0) {
  const sim = new Simulation(seed, type);
  const route = sim.player.route;
  const p = pointAt(route.points, s), q = pointAt(route.points, s + 1);
  Object.assign(sim.player, { x: p.x, z: p.z, heading: heading(p, q), speed, s });
  return sim;
}

/** Synthetic BEV: everything observed and free; `occupied` = [[right0, right1, ahead0, ahead1], ...]. */
export function syntheticBev({ occupied = [], seq = 1, scanTime = 0 } = {}) {
  const semantic = new Uint8Array(65536).fill(1), occupancy = new Uint8Array(65536).fill(1);
  for (const [r0, r1, a0, a1] of occupied)
    for (let r = r0; r <= r1; r += 0.25) for (let a = a0; a <= a1; a += 0.25) {
      const i = bevIndex(r, a);
      if (i >= 0) { occupancy[i] = 2; semantic[i] = 2; }
    }
  return { source: "test", classes: CLASS_NAME, semantic, occupancy, seq, scanTime };
}

export function obsFor(sim, { tick = 0, bev = null, light = null, history = [], routeHint = true } = {}) {
  const v = sim.player;
  return buildObservation({
    tick,
    simTime: sim.time,
    ego: { speed: v.speed, accel: 0, steering: v.steering || 0, width: v.width, depth: v.depth },
    nav: navHint(sim, { routeHint }),
    bev,
    light,
    history,
  });
}

/** Constant-speed straight-ahead action (time-parametrised, dt = 0.2 s). */
export function straightAction(speed, n = 16, right = 0) {
  const trajectory = [], speeds = [];
  for (let i = 0; i < n; i++) { trajectory.push([right, speed * 0.2 * i]); speeds.push(speed); }
  return { protocol_version: 1, trajectory, speed_profile_mps: speeds };
}
