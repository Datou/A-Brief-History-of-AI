// metrics.js — evaluator-side episode metrics. These read ground truth freely (that is what an
// evaluator is for); nothing here is ever passed to the agent.
//
// On top of the simulator's own counters (crash, collisions, violations, distance, complete):
//   red_light_runs     front bumper crosses ANY signal approach's stop line while that approach is
//                      red, travelling roughly along it (the sim only counts its own route's
//                      crossings, by body centre, within 4 m of the route)
//   amber_runs         same, on amber (reported separately; amber entry can be legal)
//   speeding_s         time with speed > limit + SPEED_TOL_MPS (limit = what nav reports)
//   offroad_s          time with more than OFFROAD_FRACTION of the footprint outside road surfaces
//   min_ttc_s          constant-velocity time-to-collision: both footprints are moved along their
//                      current heading at their current speed until they first overlap (<= TTC_HORIZON_S),
//                      against every vehicle / pedestrian, only while the ego moves faster than MOVING_MPS.
//                      (A range / range-rate TTC was tried first: it flags every oncoming car in the
//                      other lane and every pedestrian on the pavement, none of which can collide.)
//   near_misses        episodes of TTC < NEAR_MISS_TTC_S (per other agent, debounced)
//   comfort            longitudinal accel, jerk and lateral accel, sampled at the decision rate
//   progress_m         signed station gain, carried across route replacements at the same pose
//   route offset       |distance| of the body centre from the current route's lane polyline
//                      (lane-keeping quality; includes junction arcs)
import { angle, move, nearestOnPath } from "../../../_audit/jev/src/math.js";
import { signalState } from "../../../_audit/jev/src/world.js";
import { routeSpeedLimit, stopLineDistance } from "../../../_audit/jev/src/planning.js";
import { localRoads, roadOccupancy } from "../../../_audit/jev/src/road-geometry.js";
import { collisionPose } from "../../../_audit/jev/src/collisions.js";
import { footprintClearance } from "../../../_audit/jev/src/traffic-safety.js";

export const STOP_LINE_BEFORE_NODE_M = 10.5;  // makeRoute(): stop target 10.5 m before the junction centre
export const METRICS_VERSION = 2;            // continuous TTC, pause-stable encounters, continuous reroute progress
export const APPROACH_LATERAL_M = [-1, 7];    // right of the arm's centreline: incoming half (6 m) + margin
export const APPROACH_HEADING_RAD = Math.PI / 3;
export const SPEED_TOL_MPS = 0.5;
export const OFFROAD_FRACTION = 0.05;
export const MOVING_MPS = 0.5;
export const NEAR_MISS_TTC_S = 1.5;
export const NEAR_MISS_CLEAR_TTC_S = 3;
export const TTC_RANGE_M = 40;
export const TTC_HORIZON_S = 5;

// Intersect continuous time intervals |position + velocity * t| <= radius on each axis.
function slabEntry(slabs) {
  let enter = 0, leave = TTC_HORIZON_S;
  for (const [position, velocity, radius] of slabs) {
    if (velocity === 0) { if (Math.abs(position) > radius) return Infinity; continue; }
    const t0 = (-radius - position) / velocity, t1 = (radius - position) / velocity;
    enter = Math.max(enter, Math.min(t0, t1));
    leave = Math.min(leave, Math.max(t0, t1));
    if (enter > leave) return Infinity;
  }
  return enter;
}

function circleEntry(x, y, vx, vy, radius) {
  const c = x * x + y * y - radius * radius;
  if (c <= 0) return 0;
  const a = vx * vx + vy * vy, b = x * vx + y * vy;
  if (a === 0 || b >= 0) return Infinity;
  const discriminant = b * b - a * c;
  if (discriminant < 0) return Infinity;
  // Equivalent to (-b - sqrt(discriminant)) / a, without cancellation near contact.
  const t = c / (-b + Math.sqrt(discriminant));
  return t <= TTC_HORIZON_S ? t : Infinity;
}

const footprintAxes = (p) => {
  const s = Math.sin(p.heading || 0), c = Math.cos(p.heading || 0);
  return [{ x: s, z: -c, r: (p.depth || 4.2) / 2 }, { x: c, z: s, r: (p.width || 1.9) / 2 }];
};
const velocity = (p) => ({ x: Math.sin(p.heading || 0) * (p.speed || 0), z: -Math.cos(p.heading || 0) * (p.speed || 0) });

/** First contact in [0, TTC_HORIZON_S] for fixed-heading, constant-velocity footprints.
 * Boxes use swept SAT; circles use ray/circle intersections. No time sampling can skip a graze. */
export function constantVelocityTtc(a, b) {
  const va = velocity(a), vb = velocity(b);
  if (a.radius && b.radius)
    return circleEntry(b.x - a.x, b.z - a.z, vb.x - va.x, vb.z - va.z, a.radius + b.radius);
  if (a.radius || b.radius) {
    const circle = a.radius ? a : b, box = a.radius ? b : a;
    const vc = a.radius ? va : vb, vr = a.radius ? vb : va;
    const axes = footprintAxes(box), dx = circle.x - box.x, dz = circle.z - box.z;
    const vx = vc.x - vr.x, vz = vc.z - vr.z;
    const project = (axis, x, z) => axis.x * x + axis.z * z;
    const x = project(axes[1], dx, dz), y = project(axes[0], dx, dz);
    const ux = project(axes[1], vx, vz), uy = project(axes[0], vx, vz);
    const w = axes[1].r, h = axes[0].r, r = circle.radius;
    // A rectangle dilated by a circle is two rectangles plus its four corner disks.
    let t = Math.min(slabEntry([[x, ux, w + r], [y, uy, h]]), slabEntry([[x, ux, w], [y, uy, h + r]]));
    for (const sx of [-1, 1]) for (const sy of [-1, 1])
      t = Math.min(t, circleEntry(x - sx * w, y - sy * h, ux, uy, r));
    return t;
  }
  const axes = [...footprintAxes(a), ...footprintAxes(b)];
  return slabEntry(axes.map((axis) => [
    (b.x - a.x) * axis.x + (b.z - a.z) * axis.z,
    (vb.x - va.x) * axis.x + (vb.z - va.z) * axis.z,
    axes.reduce((sum, edge) => sum + Math.abs(axis.x * edge.x + axis.z * edge.z) * edge.r, 0),
  ]));
}

const percentile = (xs, q) => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(q * s.length))];
};
const maxAbs = (xs) => (xs.length ? Math.max(...xs.map(Math.abs)) : null);

/** All signal stop lines: one per (signal junction, incoming arm). */
export function signalStopLines(world) {
  const lines = [];
  for (const node of world.nodes) {
    if (node.control !== "signal") continue;
    for (const id of node.neighbors) {
      const from = world.byId[id];
      const h = Math.atan2(node.x - from.x, from.z - node.z);   // heading(from, node)
      const p = move(node, h, -STOP_LINE_BEFORE_NODE_M);
      lines.push({ key: `${node.id}<${id}`, node, x: p.x, z: p.z, heading: h });
    }
  }
  return lines;
}

/**
 * Known simulator bug (reported, not patched): a stop sign is "served" only when the BODY CENTRE is
 * < 5.5 m before the line, but NPCs stop with their centre depth/2 + 0.2 m before it, so vehicles
 * longer than ~10.6 m (bus, coach, truck with trailer) wait forever. Returns such NPCs within
 * `radius` of the ego, so a "stuck" episode can be attributed correctly.
 */
export function stopSignDeadlocks(sim, radius = 60) {
  const out = [];
  for (const v of sim.traffic) {
    const c = sim.crossingFor(v);
    if (!c || Math.hypot(v.x - sim.player.x, v.z - sim.player.z) > radius) continue;
    const node = sim.world.byId[c.nodeId], delta = c.stopS - v.s;
    // Head of the queue only: stopped at its own stop position (centre depth/2 + 0.2 m before the line).
    if (node.control === "stop" && Math.abs(v.speed) < 0.05 && delta >= 5.5 && delta <= v.depth / 2 + 0.5 && !v.stops[node.id]?.served)
      out.push({ id: v.id, model: v.model, depth_m: v.depth, node: node.id, centre_to_line_m: delta });
  }
  return out;
}

export class EpisodeMetrics {
  constructor(sim) {
    this.sim = sim;
    this.lines = signalStopLines(sim.world);
    this.lineState = new Map();   // key -> last signed front-bumper distance (only while on that arm)
    this.redRuns = [];
    this.amberRuns = [];
    this.speedingS = 0;
    this.maxOverLimit = 0;
    this.offroadS = 0;
    this.maxOffroadFraction = 0;
    this.routeOffsetIntegral = 0;
    this.maxRouteOffset = 0;
    this.minTtc = Infinity;
    this.minGapMoving = Infinity;
    this.nearMisses = 0;
    this.inNearMiss = new Set();
    this.comfort = { accel: [], jerk: [], lat: [] };
    this.lastSample = null;
    this.remaining0 = Math.max(0, sim.player.route.length - sim.player.s);
    this.progressRoute = sim.player.route;
    this.progressOffset = -sim.player.s;
    this.time = 0;
  }

  /** Call after every sim.step(dt). */
  afterControlStep(dt) {
    const sim = this.sim, v = sim.player;
    this.time += dt;
    this.progress();
    this.updateStopLines();
    const limit = Math.min(sim.world.theme.limit, routeSpeedLimit(v, v.s));
    const over = v.speed - limit;
    if (over > SPEED_TOL_MPS) this.speedingS += dt;
    this.maxOverLimit = Math.max(this.maxOverLimit, over);
    const { outside_fraction } = roadOccupancy(v, localRoads(sim.world, v, 30));
    if (outside_fraction > OFFROAD_FRACTION) this.offroadS += dt;
    this.maxOffroadFraction = Math.max(this.maxOffroadFraction, outside_fraction);
    const offset = nearestOnPath(v, v.route.points).distance;
    this.routeOffsetIntegral += offset * dt;
    this.maxRouteOffset = Math.max(this.maxRouteOffset, offset);
    this.updateTtc();
  }

  updateStopLines() {
    const sim = this.sim, v = sim.player;
    const front = move(v, v.heading, v.depth / 2);
    for (const line of this.lines) {
      if (Math.abs(front.x - line.x) > 30 || Math.abs(front.z - line.z) > 30) { this.lineState.delete(line.key); continue; }
      const lateral = (front.x - line.node.x) * Math.cos(line.heading) + (front.z - line.node.z) * Math.sin(line.heading);
      const along = Math.abs(angle(v.heading - line.heading)) < APPROACH_HEADING_RAD;
      if (!along || lateral < APPROACH_LATERAL_M[0] || lateral > APPROACH_LATERAL_M[1]) { this.lineState.delete(line.key); continue; }
      const d = stopLineDistance(v, line);   // > 0: front bumper before the line
      const prev = this.lineState.get(line.key);
      this.lineState.set(line.key, d);
      if (prev === undefined || !(prev > 0 && d <= 0)) continue;
      const color = signalState(line.node, sim.time, line.heading).color;
      const event = { line: line.key, time_s: sim.time, color, on_route: v.route.crossings.some((c) => c.nodeId === line.node.id) };
      if (color === "red") this.redRuns.push(event);
      else if (color === "amber") this.amberRuns.push(event);
    }
  }

  updateTtc() {
    const sim = this.sim, v = sim.player;
    // Pausing does not end an encounter: otherwise stop/creep queues count it repeatedly.
    if (Math.abs(v.speed) < MOVING_MPS) return;
    const ego = collisionPose(v);
    const nearby = new Set();
    for (const o of [...sim.traffic, ...sim.pedestrians]) {
      if (Math.hypot(o.x - v.x, o.z - v.z) > TTC_RANGE_M) continue;
      nearby.add(o.id);
      const other = collisionPose(o);
      const gap = footprintClearance(ego, other);
      this.minGapMoving = Math.min(this.minGapMoving, gap);
      if (gap <= 0) continue;   // already touching: that is a collision, reported by the sim
      const ttc = constantVelocityTtc(ego, other);
      this.minTtc = Math.min(this.minTtc, ttc);
      if (ttc < NEAR_MISS_TTC_S && !this.inNearMiss.has(o.id)) { this.inNearMiss.add(o.id); this.nearMisses++; }
      else if (ttc > NEAR_MISS_CLEAR_TTC_S) this.inNearMiss.delete(o.id);
    }
    for (const id of this.inNearMiss) if (!nearby.has(id)) this.inNearMiss.delete(id);
  }

  /** Call once per decision tick (fixed period `dt`): comfort is sampled at this rate. */
  afterDecisionTick(dt) {
    const v = this.sim.player;
    // A crash zeroes the speed instantly; that impulse is reported as the crash, not as comfort.
    if (this.sim.crash) return;
    const sample = { speed: v.speed, heading: v.heading, accel: null };
    const last = this.lastSample;
    if (last) {
      sample.accel = (v.speed - last.speed) / dt;
      this.comfort.accel.push(sample.accel);
      if (last.accel !== null) this.comfort.jerk.push((sample.accel - last.accel) / dt);
      this.comfort.lat.push(((v.speed + last.speed) / 2) * (angle(v.heading - last.heading) / dt));
    }
    this.lastSample = sample;
  }

  remaining() {
    const v = this.sim.player;
    return Math.max(0, v.route.length - v.s);
  }

  progress() {
    const v = this.sim.player;
    if (v.route !== this.progressRoute) {
      // Compare both routes at the CURRENT physical pose; changing route length earns no progress.
      this.progressOffset += nearestOnPath(v, this.progressRoute.points).s - v.s;
      this.progressRoute = v.route;
    }
    return this.progressOffset + v.s;
  }

  summary() {
    const sim = this.sim, progress = this.progress(), routeLength = Math.max(0, progress + this.remaining());
    const finite = (x) => (Number.isFinite(x) ? x : null);
    return {
      metrics_version: METRICS_VERSION,
      time_s: this.time,
      complete: sim.complete,
      crash: sim.crash ? { type: sim.crash.type, object_id: sim.crash.object_id, time_s: sim.crash.time_s, impact_speed_mps: sim.crash.impact_speed_mps } : null,
      collisions: sim.collisions,
      sim_violations: sim.violations,
      distance_m: sim.distance,
      initial_route_m: this.remaining0,
      route_m: routeLength,
      progress_m: progress,
      route_completion: sim.complete ? 1 : Math.max(0, Math.min(1, progress / (routeLength || 1))),
      reroutes: sim.routeVersion,
      red_light_runs: this.redRuns.length,
      red_light_runs_off_route: this.redRuns.filter((e) => !e.on_route).length,
      amber_runs: this.amberRuns.length,
      red_light_events: this.redRuns,
      speeding_s: this.speedingS,
      max_over_limit_mps: this.maxOverLimit,
      offroad_s: this.offroadS,
      max_offroad_fraction: this.maxOffroadFraction,
      mean_route_offset_m: this.time > 0 ? this.routeOffsetIntegral / this.time : 0,
      max_route_offset_m: this.maxRouteOffset,
      min_ttc_s: finite(this.minTtc),
      min_gap_moving_m: finite(this.minGapMoving),
      near_misses: this.nearMisses,
      max_abs_accel_mps2: maxAbs(this.comfort.accel),
      p95_abs_accel_mps2: percentile(this.comfort.accel.map(Math.abs), 0.95),
      max_abs_jerk_mps3: maxAbs(this.comfort.jerk),
      p95_abs_jerk_mps3: percentile(this.comfort.jerk.map(Math.abs), 0.95),
      max_abs_lat_accel_mps2: maxAbs(this.comfort.lat),
      p95_abs_lat_accel_mps2: percentile(this.comfort.lat.map(Math.abs), 0.95),
    };
  }
}
