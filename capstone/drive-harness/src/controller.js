// controller.js — platform-side trajectory follower (spec §7: "Controller（平台提供）").
//
// Lateral: pure pursuit about the body centre (the point the simulator's bicycle model turns
// about, see frames.js). Longitudinal: speed reference from the time-parametrised trajectory,
// feed-forward + PI, mapped onto the simulator's MANUAL pedal model (sim.autopilot = false), so no
// Jev planning code runs. The pedal and steering-stick inverses below mirror pedalPhysics()
// in _audit/jev/src/planning.js; test/controller.test.js checks them against that function.
import { steeringForCurvature } from "../../../_audit/jev/src/planning.js";
import { egoToWorld, worldToEgo } from "./frames.js";
import { TRAJ_DT_S } from "./action.js";

const THROTTLE_ACCEL_MPS2 = 5;     // pedalPhysics: acceleration = throttle * 5
const BRAKE_DECEL_MPS2 = 11;       // pedalPhysics: braking = brake * 11
const ENGINE_BRAKE_MPS2 = 0.32;    // pedalPhysics: extra resistance whenever |throttle| < 0.01
const MIN_THROTTLE = 0.01;
const rollingResistance = (v) => 0.18 + 0.0017 * v * v;

/** Steering-stick position that makes pedalPhysics settle at normalised wheel angle `wheel`. */
export function stickForWheel(wheel, speed) {
  const v = Math.abs(speed);
  const speedLimit = Math.min(1, (0.72 * 1.4) / (1 + (v / 7) ** 1.4));
  const blend = Math.max(0, Math.min(1, (v - 3) / 5));
  const limit = 1 + (speedLimit - 1) * blend;
  const shaped = Math.max(-1, Math.min(1, wheel / limit));
  // pedalPhysics shapes the stick as shaped = x * (0.2 + 0.8 |x|); solve for x >= 0, restore sign.
  const x = (-0.2 + Math.sqrt(0.04 + 3.2 * Math.abs(shaped))) / 1.6;
  return Math.sign(shaped) * x;
}

/**
 * Throttle/brake for a desired longitudinal acceleration at speed v (no reverse).
 * Exact except in the dead band between coasting (-(res + 0.32)) and the smallest throttle
 * (0.05 - res): pedalPhysics cannot produce those values, so the car coasts and the PI loop dithers.
 */
export function pedalsForAccel(accel, v) {
  const res = rollingResistance(Math.abs(v));
  const throttle = (accel + res) / THROTTLE_ACCEL_MPS2;
  if (throttle >= MIN_THROTTLE) return { throttle: Math.min(1, throttle), brake: 0 };
  const brake = (-accel - res - ENGINE_BRAKE_MPS2) / BRAKE_DECEL_MPS2;
  return { throttle: 0, brake: Math.max(0, Math.min(1, brake)) };
}

export class TrajectoryController {
  constructor({ kp = 1.0, ki = 0.3, fallbackDecel = 3, minLookahead = 3, maxLookahead = 12 } = {}) {
    Object.assign(this, { kp, ki, fallbackDecel, minLookahead, maxLookahead });
    this.reset();
  }
  reset() {
    this.points = null;   // world-frame trajectory points
    this.speeds = null;
    this.t0 = 0;
    this.integral = 0;
  }
  /** Install a validated action. pose0 / t0 = ego pose and sim time of the observation it answers. */
  setTrajectory(action, pose0, t0) {
    const pts = action.trajectory.map((p) => egoToWorld(pose0, p));
    let speeds = action.speeds;
    if (!speeds) {
      // No speed channel: speed of segment i is its length / dt; the last point repeats the last segment.
      speeds = pts.map((p, i) => {
        const j = Math.min(i, pts.length - 2);
        return Math.hypot(pts[j + 1].x - pts[j].x, pts[j + 1].z - pts[j].z) / TRAJ_DT_S;
      });
    }
    this.points = pts;
    this.speeds = speeds;
    this.t0 = t0;
  }
  /** Speed reference at sim time t: interpolated inside the horizon, decaying after it (spec §7.1). */
  speedReference(t) {
    if (!this.points) return { vRef: 0, aFF: 0, mode: "none" };
    const n = this.points.length, tau = t - this.t0, horizon = (n - 1) * TRAJ_DT_S;
    if (tau <= horizon) {
      const k = Math.min(n - 2, Math.max(0, Math.floor(tau / TRAJ_DT_S)));
      const f = Math.min(1, Math.max(0, tau / TRAJ_DT_S - k));
      const a = this.speeds[k], b = this.speeds[k + 1];
      return { vRef: a + (b - a) * f, aFF: (b - a) / TRAJ_DT_S, mode: "track" };
    }
    const vRef = Math.max(0, this.speeds[n - 1] - this.fallbackDecel * (tau - horizon));
    return { vRef, aFF: vRef > 0 ? -this.fallbackDecel : 0, mode: "expired" };
  }
  /** Pure-pursuit curvature towards the trajectory, extended straight past its last point. */
  curvature(pose, speed) {
    const pts = this.points;
    if (!pts) return 0;
    let best = Infinity, bi = 0, bt = 0;
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1], dx = b.x - a.x, dz = b.z - a.z, l2 = dx * dx + dz * dz;
      if (l2 < 1e-12) continue;
      const t = Math.max(0, Math.min(1, ((pose.x - a.x) * dx + (pose.z - a.z) * dz) / l2));
      const d = Math.hypot(pose.x - (a.x + dx * t), pose.z - (a.z + dz * t));
      if (d < best) { best = d; bi = i; bt = t; }
    }
    if (best === Infinity) return 0;   // every point identical: standing-still trajectory
    const lookahead = Math.max(this.minLookahead, Math.min(this.maxLookahead, 2.5 + 0.6 * Math.abs(speed)));
    let remaining = lookahead, target = null, lastDir = null;
    for (let i = bi; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1], len = Math.hypot(b.x - a.x, b.z - a.z);
      if (len < 1e-6) continue;
      lastDir = { x: (b.x - a.x) / len, z: (b.z - a.z) / len };
      const avail = i === bi ? len * (1 - bt) : len;
      const from = i === bi ? { x: a.x + (b.x - a.x) * bt, z: a.z + (b.z - a.z) * bt } : a;
      if (avail >= remaining) {
        target = { x: from.x + lastDir.x * remaining, z: from.z + lastDir.z * remaining };
        break;
      }
      remaining -= avail;
    }
    if (!target) {
      const end = pts.at(-1);
      target = lastDir ? { x: end.x + lastDir.x * remaining, z: end.z + lastDir.z * remaining } : end;
    }
    const [r, a] = worldToEgo(pose, target);
    const d2 = r * r + a * a;
    return d2 > 1e-6 ? (2 * r) / d2 : 0;
  }
  /** One control step. Returns pedal/stick commands for sim.pedals / sim.steeringInput. */
  update(pose, speed, t, dt) {
    const { vRef, aFF, mode } = this.speedReference(t);
    const kappa = this.curvature(pose, speed);
    const steer = stickForWheel(steeringForCurvature(kappa, speed), speed);
    if (vRef < 0.05 && Math.abs(speed) < 0.5) {
      this.integral = 0;
      return { throttle: 0, brake: 0.6, steer, vRef, kappa, mode: mode === "track" ? "hold" : mode };
    }
    const err = vRef - speed;
    const unclamped = aFF + this.kp * err + this.ki * this.integral;
    const accel = Math.max(-8, Math.min(3, unclamped));
    if (accel === unclamped) this.integral = Math.max(-3, Math.min(3, this.integral + err * dt));   // anti-windup
    const { throttle, brake } = pedalsForAccel(accel, speed);
    return { throttle, brake, steer, vRef, kappa, mode };
  }
}
