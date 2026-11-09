import test from "node:test";
import assert from "node:assert/strict";
import { DriveEnv, replayLog } from "../src/env.js";
import { straightAction, syntheticBev } from "./helpers.js";

// Perception stub: a fixed synthetic BEV. scanner stub: the env must not need the real LiDAR here.
function stubPerception() {
  const bev = syntheticBev();
  return {
    source: "stub", classes: bev.classes, calls: 0,
    async perceive(frame) { this.calls++; assert.ok(frame.range instanceof Uint16Array); return { semantic: bev.semantic, occupancy: bev.occupancy }; },
  };
}
const stubScanner = () => ({ range: new Uint16Array(128 * 1024) });
const NAN_ACTION = { trajectory: [[0, 0], [NaN, 1]] };

test("reset/step advance tick and sim time by one decision period", async () => {
  const env = new DriveEnv();
  const { obs } = await env.reset(1, "town");
  assert.deepEqual([obs.tick, obs.sim_time_s, obs.sensors.lidar_bev], [0, 0, null]);
  const r = await env.step(straightAction(0, 16));
  assert.equal(r.obs.tick, 1);
  assert.ok(Math.abs(r.obs.sim_time_s - 0.1) < 1e-9);
  assert.equal(r.info.status, "accepted");
  assert.equal(r.done, false);
  assert.equal(env.sim.autopilot, false);   // manual mode: no Jev planner in the loop
});

test("BEV from a scan at tick k is delivered at tick k + latency with age_s", async () => {
  const perception = stubPerception();
  const env = new DriveEnv({ perception, scanner: stubScanner, perceptionLatencyTicks: 1 });
  let { obs } = await env.reset(1, "town");
  assert.equal(obs.sensors.lidar_bev, null);
  obs = (await env.step(straightAction(0))).obs;
  assert.equal(obs.sensors.lidar_bev.seq, 1);
  assert.equal(obs.sensors.lidar_bev.scan_time_s, 0);
  assert.ok(Math.abs(obs.sensors.lidar_bev.age_s - 0.1) < 1e-9);
  obs = (await env.step(straightAction(0))).obs;
  assert.equal(obs.sensors.lidar_bev.seq, 2);
  assert.equal(perception.calls, 3);
});

test("light predictions share BEV latency and a missing/new unknown frame clears the old green", async () => {
  const bev = syntheticBev();
  let light = { source: "stub-light", target_key: "j2:0", color: "green", confidence: 0.999 };
  const perception = { source: "stub", classes: bev.classes,
    async perceive() { return { semantic: bev.semantic, occupancy: bev.occupancy, light }; } };
  const env = new DriveEnv({ perception, scanner: stubScanner });
  let { obs } = await env.reset(1, "town");
  assert.equal(obs.sensors.traffic_light, null);
  light = { ...light, color: "unknown", confidence: 0 };
  obs = (await env.step(straightAction(0))).obs;
  assert.equal(obs.sensors.traffic_light.color, "green", "the reset sample is delivered one tick later");
  assert.equal(obs.sensors.traffic_light.seq, obs.sensors.lidar_bev.seq);
  assert.ok(Math.abs(obs.sensors.traffic_light.age_s - 0.1) < 1e-9);
  light = null;
  obs = (await env.step(straightAction(0))).obs;
  assert.equal(obs.sensors.traffic_light.color, "unknown");
  obs = (await env.step(straightAction(0))).obs;
  assert.equal(obs.sensors.traffic_light, null, "a missing frame cannot retain a stale green");
});

test("rejected action keeps the previous trajectory (stale); 3 in a row is an agent fault, not a crash", async () => {
  const env = new DriveEnv();
  await env.reset(1, "town");
  await env.step(straightAction(2));
  let r = await env.step(NAN_ACTION);
  assert.deepEqual([r.info.status, r.info.errors], ["rejected", ["trajectory_non_finite"]]);
  assert.equal(r.metrics.stale_ticks, 1);
  r = await env.step(NAN_ACTION);
  assert.equal(r.done, false);
  r = await env.step(NAN_ACTION);
  assert.deepEqual([r.done, r.info.done_reason, r.metrics.agent_fault, r.metrics.crash], [true, "agent_fault", true, null]);
  assert.equal(r.metrics.invalid_actions, 3);
  await assert.rejects(env.step(straightAction(2)), /after done/);
});

test("a valid action resets the consecutive-failure counter", async () => {
  const env = new DriveEnv();
  await env.reset(1, "town");
  for (const a of [NAN_ACTION, NAN_ACTION, straightAction(1), NAN_ACTION, NAN_ACTION]) assert.equal((await env.step(a)).done, false);
});

test("act() over budget is discarded as expired", async () => {
  const env = new DriveEnv({ actBudgetMs: 100 });
  await env.reset(1, "town");
  const r = await env.step(straightAction(2), { actMs: 150 });
  assert.equal(r.info.status, "expired");
  assert.deepEqual([r.metrics.expired_actions, r.metrics.invalid_actions], [1, 0]);
});

test("when the trajectory horizon runs out the controller falls back to braking", async () => {
  const env = new DriveEnv({ maxFailures: 100 });
  await env.reset(1, "town");
  for (let k = 0; k < 30; k++) await env.step(straightAction(6));   // get moving
  const moving = env.sim.player.speed;
  await env.step(straightAction(6, 2));                              // horizon 0.2 s
  for (let k = 0; k < 20; k++) await env.step(NAN_ACTION);          // nothing new for 2 s
  assert.ok(env.summary().fallback_control_s > 1.5);
  assert.ok(env.sim.player.speed < moving - 3, `speed ${moving} -> ${env.sim.player.speed}`);
});

async function scripted(env, n) {
  await env.reset(4, "town");
  for (let k = 0; k < n; k++) {
    const r = await env.step(straightAction(Math.min(8, k * 0.2), 16, k > 40 ? 0.5 : 0), { actMs: k === 10 ? 500 : 1 });
    if (r.done) break;
  }
  return env.log;
}

test("deterministic: same seed + same actions -> identical per-tick state hashes", async () => {
  const a = await scripted(new DriveEnv(), 80), b = await scripted(new DriveEnv(), 80);
  assert.deepEqual(a.ticks.map((t) => t.hash), b.ticks.map((t) => t.hash));
  assert.ok(new Set(a.ticks.map((t) => t.hash)).size > 70, "hash must change as the state changes");
});

test("replay from the (JSON round-tripped) action log matches; a tampered log is caught", async () => {
  const log = JSON.parse(JSON.stringify(await scripted(new DriveEnv({ perception: stubPerception(), scanner: stubScanner }), 80)));
  const ok = await replayLog(log);
  assert.equal(ok.ok, true);
  assert.equal(ok.ticks, log.ticks.length);
  log.ticks[50].action.speed_profile_mps[0] += 0.01;   // [0] is used within the 0.1 s before the next action
  const bad = await replayLog(log);
  assert.equal(bad.ok, false);
  assert.equal(bad.mismatch.tick, 50);
});

test("live loop (policy + perception stub) is repeatable: same seed -> same actions and hashes", async () => {
  const { BevBaselinePolicy } = await import("../src/policy-bev-baseline.js");
  const { runEpisode } = await import("../src/runner.js");
  const run = async () => {
    const env = new DriveEnv({ perception: stubPerception(), scanner: stubScanner, maxTimeS: 8 });
    return (await runEpisode(env, new BevBaselinePolicy(), 5, "town")).log.ticks;
  };
  const a = await run(), b = await run();
  assert.equal(a.length, 80);
  assert.deepEqual(a.map((t) => [t.hash, JSON.stringify(t.action.trajectory)]), b.map((t) => [t.hash, JSON.stringify(t.action.trajectory)]));
  assert.ok(a.at(-1).action.speed_profile_mps[0] > 3, "the policy actually drove");
});

test("maxTimeS ends the episode after exactly maxTimeS of sim time (float-sum tolerant)", async () => {
  for (const maxTimeS of [3, 8, 10.5]) {
    const env = new DriveEnv({ maxTimeS });
    await env.reset(1, "town");
    let r;
    do r = await env.step(straightAction(0)); while (!r.done);
    assert.equal(r.info.done_reason, "timeout");
    assert.equal(env.tick, Math.round(maxTimeS * 10), `maxTimeS ${maxTimeS}`);
  }
});
