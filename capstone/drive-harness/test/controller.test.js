// Controller inverses are checked against the simulator's own pedalPhysics(), so they cannot drift.
import test from "node:test";
import assert from "node:assert/strict";
import { pedalPhysics } from "../../../_audit/jev/src/planning.js";
import { stickForWheel, pedalsForAccel, TrajectoryController } from "../src/controller.js";
import { validateAction } from "../src/action.js";
import { worldToEgo } from "../src/frames.js";
import { straightAction } from "./helpers.js";

const car = (speed = 0) => ({ x: 0, z: 0, heading: 0, speed, steering: 0, steeringProgress: 0, width: 1.9, depth: 4.75 });

test("stickForWheel inverts pedalPhysics' stick shaping and speed limit", () => {
  for (const v of [0, 2, 5, 9, 14]) {
    for (const wheel of [-0.25, -0.1, 0.05, 0.2]) {   // all inside the 14 m/s limit (~0.277)
      const c = car(v);
      const hold = pedalsForAccel(0, v);   // keep the speed (and so the speed-dependent limit) constant
      for (let k = 0; k < 120; k++) pedalPhysics(c, stickForWheel(wheel, v), hold.throttle, hold.brake, 0.025);
      assert.ok(Math.abs(c.speed - v) < 1e-9);
      assert.ok(Math.abs(c.wheelSteering - wheel) < 1e-9, `v=${v} wheel=${wheel} got ${c.wheelSteering}`);
    }
  }
  assert.equal(stickForWheel(0.6, 14), 1);    // beyond the speed-dependent limit: full stick, saturated
  assert.equal(stickForWheel(-0.6, 14), -1);
});

test("pedalsForAccel produces the requested acceleration in pedalPhysics", () => {
  for (const v of [1, 5, 10, 14]) {
    for (const a of [-6, -2, -1, 0.5, 1.5, 2.5]) {
      const c = car(v), { throttle, brake } = pedalsForAccel(a, v);
      pedalPhysics(c, 0, throttle, brake, 0.025);
      assert.ok(Math.abs((c.speed - v) / 0.025 - a) < 1e-6, `v=${v} a=${a} got ${(c.speed - v) / 0.025}`);
    }
  }
});

test("closed loop on pedalPhysics: converges onto a trajectory 1 m to the right at 8 m/s", () => {
  const c = car(8), ctl = new TrajectoryController();
  let t = 0;
  for (let tick = 0; tick < 60; tick++) {   // re-plan every 0.1 s like the env; the world line x = 1 runs north
    const trajectory = Array.from({ length: 16 }, (_, i) => worldToEgo(c, { x: 1, z: c.z - 8 * 0.2 * i }));
    const a = { trajectory, speed_profile_mps: trajectory.map(() => 8) };
    ctl.setTrajectory(validateAction(a).action, { x: c.x, z: c.z, heading: c.heading }, t);
    for (let k = 0; k < 4; k++) {
      const cmd = ctl.update(c, c.speed, t, 0.025);
      pedalPhysics(c, cmd.steer, cmd.throttle, cmd.brake, 0.025);
      t += 0.025;
    }
  }
  assert.ok(Math.abs(c.x - 1) < 0.1, `lateral error ${c.x - 1}`);
  assert.ok(Math.abs(c.speed - 8) < 0.3, `speed ${c.speed}`);
});

test("after the horizon the speed reference decays at fallbackDecel (spec §7.1), then holds", () => {
  const ctl = new TrajectoryController({ fallbackDecel: 3 });
  ctl.setTrajectory(validateAction(straightAction(5, 3)).action, { x: 0, z: 0, heading: 0 }, 10);   // horizon 0.4 s
  assert.equal(ctl.speedReference(10.2).mode, "track");
  const r = ctl.speedReference(11.0);
  assert.equal(r.mode, "expired");
  assert.ok(Math.abs(r.vRef - (5 - 3 * 0.6)) < 1e-9);
  assert.equal(ctl.speedReference(20).vRef, 0);
  assert.equal(new TrajectoryController().update(car(0), 0, 0, 0.025).mode, "none");
});

test("speed is derived from point spacing when no speed profile is given", () => {
  const ctl = new TrajectoryController();
  const { speed_profile_mps, ...a } = straightAction(6, 5);
  ctl.setTrajectory(validateAction(a).action, { x: 0, z: 0, heading: 0 }, 0);
  assert.ok(Math.abs(ctl.speedReference(0.3).vRef - 6) < 1e-9);
});
