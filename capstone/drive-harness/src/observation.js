// observation.js — the ONLY place an observation is assembled (interface spec §3).
//
// buildObservation() takes plain values that the env has already extracted (numbers, arrays,
// typed arrays) and copies whitelisted fields one by one. It never receives the Simulation, so
// it cannot leak it; test/observation.test.js locks the exact key sets.
import { BEV_CELL_M, BEV_HALF_M, BEV_N } from "./frames.js";
import { PROTOCOL_VERSION } from "./action.js";

export const OBS_KEYS = ["protocol_version", "tick", "sim_time_s", "ego", "nav", "sensors", "history"];
export const EGO_KEYS = ["speed_mps", "accel_mps2", "steering", "footprint_m"];
export const NAV_KEYS = ["command", "distance_to_maneuver_m", "remaining_m", "speed_limit_mps",
  "destination_ego", "next_control", "next_control_key", "route_ego", "src"];
export const LIGHT_KEYS = ["source", "target_key", "color", "confidence", "seq", "scan_time_s", "age_s"];
export const BEV_KEYS = ["source", "grid", "classes", "semantic", "occupancy", "seq", "scan_time_s", "age_s"];
export const HISTORY_KEYS = ["dt_s", "speed_mps", "accel_mps2", "steering"];

// Grid description for the agent: constant, so it is shared rather than rebuilt per tick.
export const BEV_GRID = Object.freeze({
  n: BEV_N, cell_m: BEV_CELL_M, half_m: BEV_HALF_M, origin: "body_centre",
  index: "row * n + col; col = floor((right + half_m) / cell_m); row = floor((half_m - ahead) / cell_m)",
  occupancy_values: "0 unknown, 1 free, 2 occupied",
});

/**
 * @param src.tick, src.simTime
 * @param src.ego     { speed, accel, steering, width, depth }
 * @param src.nav     output of navHint()
 * @param src.bev     null, or { source, classes, semantic, occupancy, seq, scanTime }
 * @param src.light   null, or model { source, target_key, color, confidence, seq, scanTime }
 * @param src.history [{ dt, speed, accel, steering }] oldest first
 */
export function buildObservation(src) {
  const nav = {
    command: src.nav.command,
    distance_to_maneuver_m: src.nav.distance_to_maneuver_m,
    remaining_m: src.nav.remaining_m,
    speed_limit_mps: src.nav.speed_limit_mps,
    destination_ego: [src.nav.destination_ego[0], src.nav.destination_ego[1]],
    next_control: src.nav.next_control,
    next_control_key: src.nav.next_control_key,
    src: src.nav.src,
  };
  if (src.nav.route_ego) nav.route_ego = src.nav.route_ego.map(([r, a]) => [r, a]);
  const bev = src.bev
    ? {
        source: src.bev.source,
        grid: BEV_GRID,
        classes: src.bev.classes,
        semantic: src.bev.semantic,
        occupancy: src.bev.occupancy,
        seq: src.bev.seq,
        scan_time_s: src.bev.scanTime,
        age_s: src.simTime - src.bev.scanTime,
      }
    : null;
  return {
    protocol_version: PROTOCOL_VERSION,
    tick: src.tick,
    sim_time_s: src.simTime,
    ego: {
      speed_mps: src.ego.speed,
      accel_mps2: src.ego.accel,
      steering: src.ego.steering,
      footprint_m: [src.ego.width, src.ego.depth],
    },
    nav,
    sensors: { lidar_bev: bev, traffic_light: src.light ? {
      source: src.light.source, target_key: src.light.target_key,
      color: src.light.color, confidence: src.light.confidence,
      seq: src.light.seq, scan_time_s: src.light.scanTime, age_s: src.simTime - src.light.scanTime,
    } : null },
    history: src.history.map((h) => ({ dt_s: h.dt, speed_mps: h.speed, accel_mps2: h.accel, steering: h.steering })),
  };
}
