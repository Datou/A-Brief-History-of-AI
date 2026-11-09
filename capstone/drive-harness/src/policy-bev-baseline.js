// policy-bev-baseline.js — rule-based baseline that consumes ONLY the observation (spec §5.2 Agent).
//
// Inputs it uses: ego speed / footprint, nav (route nodes, stop-line distance, speed limit,
// remaining distance, static junction control identity), model BEV (occupancy + lane classes), and
// a fresh camera-classified traffic_light observation bound to that control.
// It does not import the simulator. What each input is used for:
//   lateral       path rebuilt from nav.route_ego + right-hand-traffic prior (lane centre 3 m right
//                 of the road centreline, junction arcs 11 m from the centre — mirrors makeRoute);
//                 shifted by a BEV lane-line correction only when the lane fit passes a gate.
//   longitudinal  speed limit; lateral-accel cap from path curvature; stop for BEV-occupied
//                 cells in a corridor along the path; signals require two fresh, confident
//                 green observations; stop signs use dwell + BEV motion. Stop at destination;
//                 stop when the BEV is missing or stale.
import { PROTOCOL_VERSION, TRAJ_DT_S, TRAJ_MAX_POINTS, AHEAD_EPS_M } from "./action.js";
import { bevIndex } from "./frames.js";
import { LIGHT_GREEN_CONFIDENCE } from "./light.js";
// Vehicle calibration only: measured wheel steering -> curvature, no planner or sim state.
import { steeringCurvature } from "../../../_audit/jev/src/planning.js";
import { ROUNDABOUT, roundaboutPath } from "../../../_audit/jev/src/roundabout.js";
import { visibilitySpeedLimit } from "../../../_audit/jev/src/braking.js";

const P = {
  laneOffset: 3, junctionTrim: 11,      // lane geometry prior (see header)
  stopLineToCentre: 10.5,              // generic junction geometry for the route-node ablation
  dividerOffset: -3, edgeOffset: 2.5,   // expected lane lines relative to the lane centre
  pathStep: 0.5, pathLength: 60, curvatureWindow: 3, // geometric reference covers 3s at the 18m/s city limit
  corridorMargin: 0.35, standoff: 3.0,  // corridor half-width = half vehicle width + margin; gap to obstacle
  accel: 1.5, brake: 3.0, latAccel: 2.0, junctionSpeed: 6,
  stopLineGap: 1.0,                     // front bumper stops this far before the stop line
  dwellS: 1.0, quietS: 1.5, moveCells: 6, junctionZone: 22,
  maxBevAge: 0.5,
  laneMinSamples: 6, laneMaxMad: 0.3, laneMaxShift: 1.0, laneSmoothing: 0.3,
  maxLightAge: 0.3, greenFrames: 2,
  roundabouts: false,                 // opt-in nominal ring geometry; no world/traffic queries
  measuredOdometry: false,            // high-rate CAN history, instead of 10 Hz endpoint approximation
};

const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y });
const add = (a, b, k = 1) => ({ x: a.x + b.x * k, y: a.y + b.y * k });
const unit = (a, b) => { const d = sub(b, a), l = Math.hypot(d.x, d.y) || 1; return { x: d.x / l, y: d.y / l }; };
const rightOf = (u) => ({ x: u.y, y: -u.x });          // ego frame: x = right, y = ahead
const median = (xs) => { const s = [...xs].sort((a, b) => a - b), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

/** Lane-centre polyline (ego frame, x = right, y = ahead) through route nodes; mirrors makeRoute(). */
export function lanePath(nodes, p = P) {
  const N = nodes.map(([r, a]) => ({ x: r, y: a }));
  const raw = [add(N[0], rightOf(unit(N[0], N[1])), p.laneOffset)];
  let unsupported = null;
  for (let i = 1; i < N.length - 1; i++) {
    const uin = unit(N[i - 1], N[i]), uout = unit(N[i], N[i + 1]);
    const a = add(add(N[i], uin, -p.junctionTrim), rightOf(uin), p.laneOffset);
    const b = add(add(N[i], uout, p.junctionTrim), rightOf(uout), p.laneOffset);
    raw.push(a);
    if (uin.x * uout.x + uin.y * uout.y < -0.99) { unsupported = "uturn"; break; }
    const det = uin.x * uout.y - uin.y * uout.x;
    if (Math.abs(det) < 0.1) { raw.push(b); continue; }
    // Quadratic Bezier with its control point where the two lane lines meet (as makeRoute).
    const d = sub(b, a), t = (d.x * uout.y - d.y * uout.x) / det, c = add(a, uin, t);
    for (let k = 1; k <= 16; k++) {
      const s = k / 16, u = 1 - s;
      raw.push({ x: u * u * a.x + 2 * u * s * c.x + s * s * b.x, y: u * u * a.y + 2 * u * s * c.y + s * s * b.y });
    }
  }
  if (!unsupported) {
    const last = N.length - 1, uin = unit(N[last - 1], N[last]);
    raw.push(add(add(N[last], uin, -p.junctionTrim), rightOf(uin), p.laneOffset));
  }
  return { raw, unsupported };
}

// A single nominal junction, using only the standard maneuver command/distance. It has no route
// nodes, map heading or later turns. The road-width / right-angle / trim priors remain explicit.
function commandPlan(nav, p, reference = { point: { x: 0, y: 0 }, direction: { x: 0, y: 1 } }) {
  const u = reference.direction, n = rightOf(u), q = reference.point;
  const foot = add(q, u, -(q.x * u.x + q.y * u.y));
  const ring = p.roundabouts && nav.next_control === "roundabout";
  const centre = add(add(foot, u, nav.distance_to_maneuver_m + (ring ? ROUNDABOUT.yieldDistance : p.stopLineToCentre)), n, -p.laneOffset);
  const exitDirection = nav.command === "left" ? { x: -u.y, y: u.x }
    : nav.command === "right" ? n
    : nav.command === "uturn" ? { x: -u.x, y: -u.y } : { ...u };
  const span = Math.max(100, nav.distance_to_maneuver_m + p.stopLineToCentre + p.pathLength);
  if (ring) {
    // Generic asset-scale geometry prior, not the simulator's actual route or
    // junction pose. Only the navigation maneuver/distance anchors this template.
    const exit = nav.command === "left" ? -Math.PI / 2 : nav.command === "right" ? Math.PI / 2 : nav.command === "uturn" ? Math.PI : 0;
    const curve = roundaboutPath({ x: 0, z: 0 }, 0, exit).map((q) => add(add(centre, n, q.x), u, -q.z));
    return { raw: [add(curve[0], u, -span), ...curve, add(curve.at(-1), exitDirection, span)],
      unsupported: null, centre, entry: curve[0], exit: curve.at(-1),
      entryDirection: { ...u }, exitDirection, turn: true, pending: false };
  }
  const nodes = [add(centre, u, -span), centre, add(centre, exitDirection, span)];
  const plan = lanePath(nodes.map((q) => [q.x, q.y]), p);
  return { ...plan, centre, entry: plan.raw[1], exit: plan.raw.at(-2),
    entryDirection: { ...u }, exitDirection, turn: ["left", "right"].includes(nav.command), pending: false };
}

/** Resample a polyline at `step` m starting from the projection of the ego origin onto it. */
function resampleFromEgo(raw, step, length) {
  let best = Infinity, bi = 0, bt = 0;
  for (let i = 0; i < raw.length - 1; i++) {
    const a = raw[i], d = sub(raw[i + 1], a), l2 = d.x * d.x + d.y * d.y;
    if (l2 < 1e-12) continue;
    const t = Math.max(0, Math.min(1, -(a.x * d.x + a.y * d.y) / l2));
    const dist = Math.hypot(a.x + d.x * t, a.y + d.y * t);
    if (dist < best) { best = dist; bi = i; bt = t; }
  }
  const start = add(raw[bi], sub(raw[bi + 1], raw[bi]), bt);
  const pts = [{ ...start, s: 0 }];
  let i = bi, from = start, s = 0, carry = step;
  while (s < length && i < raw.length - 1) {
    const to = raw[i + 1], seg = Math.hypot(to.x - from.x, to.y - from.y);
    if (seg >= carry) {
      from = add(from, unit(from, to), carry);
      s += carry;
      pts.push({ ...from, s });
      carry = step;
    } else {
      carry -= seg;
      from = to;
      i++;
    }
  }
  return pts;
}

/** Unit tangent and right normal at path sample i. */
function frameAt(path, i) {
  const a = path[Math.max(0, i - 1)], b = path[Math.min(path.length - 1, i + 1)];
  const u = a === b ? { x: 0, y: 1 } : unit(a, b);
  return { u, n: rightOf(u) };
}

export class BevBaselinePolicy {
  constructor(options = {}) {
    this.p = { ...P, ...options };
    this.reset();
  }
  reset() {
    this.junction = null;       // { control, lastDistance, state, since, quietSince, waitStart }
    this.prevOcc = null;        // occupancy of the previous BEV frame while waiting (motion check)
    this.prevSeq = null;
    this.laneShift = 0;
    this.commandPlan = null;
    this.commandPrevious = null;
    this.junctionCentre = null;
  }

  /** Keep a commanded turn anchored while ego heading changes, using only wheel/speed odometry.
   * Rebuilding a 90-degree turn in the current ego frame every tick would command an endless turn.
   * Keep the outgoing segment until the car has left the arc, even if nav has advanced a junction. */
  commandRoute(obs) {
    const nav = obs.nav, previous = this.commandPrevious, speed = obs.ego.speed_mps;
    let plan = this.commandPlan;
    let reference;
    if (plan && previous) {
      const dt = Math.max(0, obs.sim_time_s - previous.time);
      let yaw = 0.5 * (previous.speed * steeringCurvature(previous.steering, previous.speed)
        + speed * steeringCurvature(obs.ego.steering, speed)) * dt;
      const distance = 0.5 * (previous.speed + speed) * dt;
      let dx = Math.sin(yaw / 2) * distance, dy = Math.cos(yaw / 2) * distance;
      if (this.p.measuredOdometry) {
        let remaining = dt; const steps = [];
        for (let i = obs.history.length - 1; i >= 0 && remaining > 1e-8; i--) {
          const row = obs.history[i], duration = Math.min(remaining, row.dt_s);
          if (duration <= 0) continue;
          steps.unshift({ ...row, duration }); remaining -= duration;
        }
        if (remaining > 1e-6) throw new Error("CAN odometry history does not cover the perception interval");
        yaw = dx = dy = 0;
        for (const row of steps) {
          yaw += row.speed_mps * steeringCurvature(row.steering, row.speed_mps) * row.duration;
          dx += Math.sin(yaw) * row.speed_mps * row.duration;
          dy += Math.cos(yaw) * row.speed_mps * row.duration;
        }
      }
      const c = Math.cos(yaw), s = Math.sin(yaw);
      const rotate = (q) => ({ x: c * q.x - s * q.y, y: s * q.x + c * q.y });
      const transform = (q) => rotate({ x: q.x - dx, y: q.y - dy });
      plan.raw = plan.raw.map(transform);
      for (const key of ["centre", "entry", "exit"]) plan[key] = transform(plan[key]);
      for (const key of ["entryDirection", "exitDirection"]) plan[key] = rotate(plan[key]);
      const dot = (a, b) => a.x * b.x + a.y * b.y;
      const entered = dot(plan.entry, plan.entryDirection) < 0;
      const exited = dot(plan.exit, plan.exitDirection) < -1;
      const changed = nav.next_control !== previous.control || nav.command !== previous.command
        || nav.distance_to_maneuver_m > previous.distance + 10;
      // Carry the established road axis/lateral anchor into the next maneuver. Resetting it to
      // the current vehicle heading would amplify a small exit-heading error along the next road.
      reference = exited ? { point: plan.exit, direction: plan.exitDirection }
        : { point: plan.entry, direction: plan.entryDirection };
      if (changed) {
        if (plan.turn && entered && !exited) plan.pending = true;
        else plan = null;
      }
      if (plan?.pending && exited) plan = null;
    }
    this.commandPrevious = { time: obs.sim_time_s, speed, steering: obs.ego.steering,
      control: nav.next_control, command: nav.command, distance: nav.distance_to_maneuver_m };
    this.commandPlan = plan || commandPlan(nav, this.p, reference);
    return this.commandPlan;
  }

  act(obs) {
    const p = this.p, ego = obs.ego, nav = obs.nav, bev = obs.sensors.lidar_bev;
    const v0 = Math.max(0, ego.speed_mps), front = ego.footprint_m[1] / 2;
    const halfWidth = ego.footprint_m[0] / 2 + p.corridorMargin;
    const debug = { reason: "cruise", lane_shift_m: null, obstacle_m: null, junction: null };

    // ---- lateral reference ----
    const hinted = nav.route_ego && nav.route_ego.length >= 2;
    const route = hinted ? lanePath(nav.route_ego, p) : this.commandRoute(obs);
    this.junctionCentre = hinted ? { x: nav.route_ego[1][0], y: nav.route_ego[1][1] } : route.centre;
    const raw = route.raw;
    let path = resampleFromEgo(raw, p.pathStep, Math.min(p.pathLength, nav.remaining_m + 1));
    if (path.length < 2) path = [{ x: 0, y: 0, s: 0 }, { x: 0, y: p.pathStep, s: p.pathStep }];

    const fresh = bev && bev.age_s <= p.maxBevAge;
    // Straight-line ego-motion compensation: the BEV is age_s old, so query it shifted by v * age.
    const shift = fresh ? v0 * bev.age_s : 0;
    const cell = (x, y) => bevIndex(x, y + shift);
    if (fresh) {
      const r = this.laneResidual(path, bev, cell);
      if (r !== null) this.laneShift += p.laneSmoothing * (r - this.laneShift);
      else this.laneShift *= 1 - p.laneSmoothing;
      debug.lane_shift_m = r;
      if (Math.abs(this.laneShift) > 1e-3)
        path = path.map((q, i) => ({ ...add(q, frameAt(path, i).n, this.laneShift), s: q.s }));
    }

    // ---- longitudinal ----
    // (1) Per-sample speed ceiling (limit, curvature, junction "go" cap) + backward braking envelope.
    // (2) One exact stop station (the nearest of all stop reasons): sqrt(2·brake·distance).
    // Stops are kept exact rather than written into the 0.5 m samples: quantising the stop point
    // makes it jump by up to a sample between ticks, which shows up as jerk at every stop.
    const ceiling = path.map(() => nav.speed_limit_mps);
    // Curvature over ±curvatureWindow samples: the resampled Bezier has small kinks at its raw
    // vertices, and a per-sample estimate alternates 0 / 2x there (the speed cap then oscillates).
    const w = p.curvatureWindow, dir = (i) => Math.atan2(path[i + 1].x - path[i].x, path[i + 1].y - path[i].y);
    for (let i = w; i + w < path.length - 1; i++) {
      const dh = dir(i + w) - dir(i - w);
      const kappa = Math.abs(Math.atan2(Math.sin(dh), Math.cos(dh))) / (2 * w * p.pathStep);
      if (kappa > 1e-3) ceiling[i] = Math.min(ceiling[i], Math.sqrt(p.latAccel / kappa));
    }
    let stop = { s: Infinity, reason: null };
    const stopAt = (s, reason = null) => { if (s < stop.s) stop = { s, reason }; };
    if (!fresh) {
      stopAt(0, bev ? "stale-bev" : "no-bev");
    } else {
      const obstacle = this.firstOccupied(path, bev, cell, halfWidth, front);
      debug.obstacle_m = obstacle;
      if (obstacle !== null) stopAt(obstacle - front - p.standoff, "obstacle");
      // The grid edge rolls forward with fresh observations. Cap cruising by
      // measured sight distance + maximum braking, reserving the full sensor
      // freshness budget and one control-frame interval. Ordinary stops still
      // use the comfortable p.brake envelope below; never invent free map cells.
      const exit = path.findIndex((q) => cell(q.x, q.y) < 0);
      if (exit >= 0) {
        const sight = Math.max(0, path[exit].s - front - p.standoff);
        const speed = visibilitySpeedLimit(sight, p.maxBevAge + TRAJ_DT_S, nav.speed_limit_mps);
        debug.sight_distance_m = sight; debug.sight_speed_limit_mps = speed;
        for (let i = 0; i < ceiling.length; i++) ceiling[i] = Math.min(ceiling[i], speed);
      }
    }
    this.junctionLogic(obs, path, ceiling, stopAt, debug, front, route && route.unsupported, cell);
    stopAt(nav.remaining_m - 0.5, "destination");
    if (stop.reason && stop.s <= path.at(-1).s) debug.reason = stop.reason;

    const cap = new Array(path.length);
    cap[path.length - 1] = ceiling[path.length - 1];
    for (let i = path.length - 2; i >= 0; i--)
      cap[i] = Math.min(ceiling[i], Math.sqrt(cap[i + 1] ** 2 + 2 * p.brake * (path[i + 1].s - path[i].s)));
    const curveCap = (s) => {
      const f = Math.max(0, s / p.pathStep), i = Math.min(cap.length - 1, Math.floor(f));
      return i + 1 < cap.length ? cap[i] + (cap[i + 1] - cap[i]) * (f - i) : cap[i];
    };
    const stopCap = (s) => Math.sqrt(2 * p.brake * Math.max(0, stop.s - s));
    // Available cruise ceiling, independent of how far a 3s acceleration
    // horizon happens to reach. Keep the same one-step braking reserve below.
    debug.speed_ceiling_mps = Math.max(0, Math.min(cap[0], stopCap(0) - p.brake * TRAJ_DT_S));
    debug.stop_distance_m = Number.isFinite(stop.s) ? Math.max(0, stop.s) : null;
    const pathAt = (s) => {
      const i = Math.min(path.length - 2, Math.max(0, Math.floor(s / p.pathStep)));
      const t = Math.max(0, Math.min(1, (s - path[i].s) / ((path[i + 1].s - path[i].s) || 1)));
      return [path[i].x + (path[i + 1].x - path[i].x) * t, path[i].y + (path[i + 1].y - path[i].y) * t];
    };

    // ---- time-parametrised trajectory, ahead kept non-decreasing (spec §2.3) ----
    const trajectory = [pathAt(0)], speeds = [v0];
    let s = 0, v = v0;
    for (let k = 1; k < TRAJ_MAX_POINTS; k++) {
      // stopCap(s) - brake·dt: on the stop envelope this is exactly constant braking at `brake`
      // and lands on stopCap(s_next); above the envelope (late detection) it brakes harder.
      const next = Math.max(0, Math.min(v + p.accel * TRAJ_DT_S, curveCap(s + v * TRAJ_DT_S), stopCap(s) - p.brake * TRAJ_DT_S));
      s = Math.min(path.at(-1).s, s + 0.5 * (v + next) * TRAJ_DT_S);
      v = next;
      const pt = pathAt(s), prevAhead = trajectory.at(-1)[1];
      if (pt[1] < prevAhead - AHEAD_EPS_M) break;   // a >90° turn ahead: stop the horizon here
      trajectory.push([pt[0], Math.max(pt[1], prevAhead)]);
      speeds.push(v);
    }
    if (trajectory.length < 2) { trajectory.push([...trajectory[0]]); speeds.push(0); }
    return { protocol_version: PROTOCOL_VERSION, trajectory, speed_profile_mps: speeds, debug };
  }

  /**
   * Distance along the path to the first BEV-occupied corridor cell, or null. The corridor is
   * sampled every 0.125 m (half a cell) both along and across the path: a vehicle's visible face
   * is often a single row of occupied cells, which a coarser step can skip entirely. A lone
   * occupied cell is treated as noise: two DISTINCT cells first seen within 1 m are required.
   */
  firstOccupied(path, bev, cell, halfWidth, front) {
    const occ = bev.occupancy, seen = new Set(), firsts = [];
    const fine = 0.125;
    for (let i = 0; i + 1 < path.length; i++) {
      const a = path[i], b = path[i + 1], { n } = frameAt(path, i);
      for (let t = 0; t < 1 - 1e-9; t += fine / this.p.pathStep) {
        const s = a.s + (b.s - a.s) * t;
        if (s <= front) continue;
        const x = a.x + (b.x - a.x) * t, y = a.y + (b.y - a.y) * t;
        for (let o = -halfWidth; o <= halfWidth + 1e-9; o += fine) {
          const idx = cell(x + n.x * o, y + n.y * o);
          if (idx < 0 || occ[idx] !== 2 || seen.has(idx)) continue;
          seen.add(idx);
          firsts.push(s);
          if (firsts.length >= 2 && s - firsts.at(-2) <= 1) return firsts.at(-2);
        }
      }
    }
    return null;
  }

  /**
   * Lateral offset of the real lane from the prior path, measured from BEV lane-line cells, or
   * null when the gate fails. For each path sample (4..20 m ahead) the nearest lane cell within
   * ±1 m of the expected divider (left) and edge (right) line is taken. Gate: both lines seen at
   * >= laneMinSamples/2 samples, each consistent (MAD <= laneMaxMad), both implying the same shift
   * (within laneMaxMad), and the shift <= laneMaxShift. A real lane moves both lines together;
   * hallucinated lines rarely do.
   */
  laneResidual(path, bev, cell) {
    const dashed = bev.classes.indexOf("lane_dashed"), solid = bev.classes.indexOf("lane_solid");
    const sem = bev.semantic, found = { divider: [], edge: [] };
    for (let i = 0; i < path.length; i++) {
      if (path[i].s < 4 || path[i].s > 20) continue;
      const { n } = frameAt(path, i);
      for (const [line, expected] of [["divider", this.p.dividerOffset], ["edge", this.p.edgeOffset]]) {
        let hit = null;
        for (let d = 0; d <= 1 + 1e-9 && hit === null; d += 0.125) {
          for (const o of d === 0 ? [expected] : [expected - d, expected + d]) {
            const idx = cell(path[i].x + n.x * o, path[i].y + n.y * o);
            if (idx >= 0 && (sem[idx] === dashed || sem[idx] === solid)) { hit = o - expected; break; }
          }
        }
        if (hit !== null) found[line].push(hit);
      }
    }
    const shifts = [];
    for (const residuals of [found.divider, found.edge]) {
      if (residuals.length < this.p.laneMinSamples / 2) return null;
      const m = median(residuals);
      if (median(residuals.map((r) => Math.abs(r - m))) > this.p.laneMaxMad) return null;
      shifts.push(m);
    }
    if (Math.abs(shifts[0] - shifts[1]) > this.p.laneMaxMad) return null;
    const shift = (shifts[0] + shifts[1]) / 2;
    return Math.abs(shift) <= this.p.laneMaxShift ? shift : null;
  }

  /** Stop / wait / go state machine for the next junction: caps `ceiling` (go) or calls stopAt(). */
  junctionLogic(obs, path, ceiling, stopAt, debug, front, unsupported, cell) {
    const p = this.p, nav = obs.nav, t = obs.sim_time_s, bev = obs.sensors.lidar_bev;
    const d = nav.distance_to_maneuver_m, control = nav.next_control;
    const j = this.junction;
    if (!j || control !== j.control || nav.next_control_key !== j.key || d > j.lastDistance + 10) {
      this.junction = { control, key: nav.next_control_key, lastDistance: d, state: "approach", since: t,
        quietSince: t, waitStart: null, greenCount: 0, greenSeq: null, greenLast: false, committed: false,
      };
      this.prevOcc = null;
    }
    const J = this.junction;
    J.lastDistance = d;
    debug.junction = `${control}:${J.state}`;
    if (control === null) return;
    if (unsupported || (control === "roundabout" && !p.roundabouts)) {
      stopAt(d - front - p.stopLineGap, "unsupported-maneuver");
      return;
    }
    const lineGap = d - front;   // front bumper to stop line
    if (control === "roundabout") {
      // The ring speed applies from the yield station, not to the whole road
      // just because a distant ring is the next navigation maneuver.
      for (let i = 0; i < path.length; i++) if (path[i].s >= Math.max(0, lineGap - p.stopLineGap))
        ceiling[i] = Math.min(ceiling[i], ROUNDABOUT.speed);
      if (J.state === "go") return;
      if (obs.ego.speed_mps < 0.2 && lineGap < 3 && J.state === "approach") {
        J.state = "wait"; J.waitStart = t; J.quietSince = t;
      }
      if (J.state === "wait") {
        if (this.junctionMotion(obs, bev, cell)) J.quietSince = t;
        if (t - J.waitStart >= p.dwellS && t - J.quietSince >= p.quietS) { J.state = "go"; return; }
      }
      stopAt(lineGap - p.stopLineGap, "yield-roundabout");
      return; // no timeout may override observed circulating traffic
    }
    if (control === "signal") {
      const light = obs.sensors.traffic_light;
      const fresh = light && Number.isFinite(light.age_s) && light.age_s >= 0 && light.age_s <= p.maxLightAge
        && typeof nav.next_control_key === "string" && nav.next_control_key.length > 0
        && light.target_key === nav.next_control_key;
      const green = fresh && light.color === "green" && light.confidence >= LIGHT_GREEN_CONFIDENCE;
      if (green) {
        if (light.seq !== J.greenSeq) { J.greenCount++; J.greenSeq = light.seq; }
      } else { J.greenCount = 0; J.greenSeq = null; }
      // Confirm the CURRENT green on this approach. Requiring an observed phase
      // transition or a two-second start window strands a car that missed that
      // transition or was temporarily blocked by another vehicle.
      const allowed = green && J.greenCount >= p.greenFrames;
      // Once the front bumper entered on an accepted green, clear the junction even when the
      // signal leaves the camera view or changes behind us. A new approach gets a fresh key/state.
      if (lineGap <= 0 && J.greenLast) J.committed = true;
      J.greenLast = allowed;
      debug.light = light ? { color: light.color, confidence: light.confidence, age_s: light.age_s,
        target_key: light.target_key, source: light.source } : null;
      if (J.committed || allowed) {
        J.state = "go";
        debug.junction = J.committed ? "signal:committed" : "signal:green";
        for (let i = 0; i < path.length; i++) if (path[i].s < d + 20) ceiling[i] = Math.min(ceiling[i], p.junctionSpeed);
      } else {
        J.state = "wait";
        const color = fresh && ["red", "amber"].includes(light.color) ? light.color : "unknown";
        debug.junction = `signal:${color}`;
        stopAt(lineGap - p.stopLineGap, `signal-${color}`);
      }
      return;  // Signals never use the stop-sign quiet-zone/15-second timeout heuristic.
    }
    if (J.state === "go") {
      for (let i = 0; i < path.length; i++) if (path[i].s < d + 20) ceiling[i] = Math.min(ceiling[i], p.junctionSpeed);
      return;
    }
    // Stop signs: approach / dwell / wait for a quiet junction.
    if (J.state === "approach" && obs.ego.speed_mps < 0.2 && lineGap < 3) {
      J.state = "wait"; J.waitStart = t; J.quietSince = t;
    }
    if (J.state === "wait") {
      if (this.junctionMotion(obs, bev, cell)) J.quietSince = t;
      const waited = t - J.waitStart;
      // A display countdown never grants right of way or overrides measured motion.
      if (waited >= p.dwellS && t - J.quietSince >= p.quietS) {
        J.state = "go";
        debug.junction = `${control}:go`;
        return;
      }
    }
    // Body centre stops where the front bumper is stopLineGap before the line.
    const reason = J.state !== "wait" ? "stop-line" : J.quietSince === t ? "wait-traffic" : "wait-dwell";
    stopAt(lineGap - p.stopLineGap, reason);
  }

  /** While stopped, compare consecutive BEV frames inside the junction zone: changed cells = motion. */
  junctionMotion(obs, bev, cell) {
    if (!bev || bev.age_s > this.p.maxBevAge || obs.ego.speed_mps > 0.1) { this.prevOcc = null; return true; }
    if (bev.seq === this.prevSeq) return false;
    const prev = this.prevOcc, occ = bev.occupancy;
    this.prevOcc = occ.slice();
    this.prevSeq = bev.seq;
    if (!prev || !this.junctionCentre) return true;
    const { x: jr, y: ja } = this.junctionCentre, Z = this.p.junctionZone;
    let changed = 0;
    for (let y = Math.max(1, ja - Z); y <= ja + Z; y += 0.25)
      for (let x = jr - Z; x <= jr + Z; x += 0.25) {
        const idx = cell(x, y);
        if (idx < 0 || occ[idx] === 0 || prev[idx] === 0) continue;
        if ((occ[idx] === 2) !== (prev[idx] === 2)) changed++;
      }
    return changed >= this.p.moveCells;
  }
}
