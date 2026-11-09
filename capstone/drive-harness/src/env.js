// env.js — headless closed-loop environment around the JevPilot Simulation.
//
//   const env = new DriveEnv({ perception });          // BevHttpPerception, or null (replay/tests)
//   let { obs } = await env.reset(seed, "town");
//   while (true) { const r = await env.step(agent.act(obs), { actMs }); obs = r.obs; if (r.done) break; }
//
// Timing (all in SIM time, so results do not depend on machine speed):
//   control     controlHz (40)  TrajectoryController -> sim.pedals / sim.steeringInput -> sim.step()
//   decision    decisionHz (10) one step() call = one observation + one action
//   perception  every `perceptionEvery` decisions; a scan taken at tick k is delivered to the
//               observation of tick k + perceptionLatencyTicks (age_s reports the difference).
//               scanner(sim) -> frame (may be async: the browser rig reads back GPU buffers);
//               perception.perceive(frame) -> { semantic, occupancy }. See perception.js.
// The vehicle is driven in MANUAL mode (sim.autopilot = false): no Jev planner, no safety envelope.
//
// Action handling (spec §4.2 / §7.1): a rejected action, or one whose act() wall time exceeded
// actBudgetMs ("expired"), is discarded and the previous trajectory keeps running (stale). When a
// trajectory's horizon runs out the controller brakes at fallbackDecel. maxFailures consecutive
// discarded actions end the episode as "agent_fault" (not a crash).
//
// Determinism: the simulator is seeded; the env adds no randomness. Every step() is logged with
// the raw action, its act() time and a hash of the resulting sim state; replayLog() re-applies the
// log WITHOUT perception and checks that every hash matches (spec §1.5 / §11 replay:check).
import { Simulation } from "../../../_audit/jev/src/simulation.js";
import { validateAction } from "./action.js";
import { TrajectoryController } from "./controller.js";
import { EpisodeMetrics, stopSignDeadlocks, METRICS_VERSION } from "./metrics.js";
import { navHint } from "./nav.js";
import { buildObservation } from "./observation.js";
import { makeLidar, scanLidar } from "./perception.js";

export const HISTORY_LENGTH = 10;

/** The JS engine running the sim. Bit-exact replay holds only on the same engine version:
 *  ECMAScript leaves Math.sin/atan2/exp/... precision to the engine, and V8 versions differ in the last bit. */
export function engineId() {
  if (globalThis.process?.versions?.v8) return `node ${globalThis.process.version} v8 ${globalThis.process.versions.v8}`;
  return globalThis.navigator?.userAgent ?? "unknown";
}
const STUCK_SPEED_MPS = 0.2;
const TIME_EPS_S = 1e-9;

export const DEFAULT_CONFIG = {
  controlHz: 40,
  decisionHz: 10,
  perceptionEvery: 1,
  perceptionLatencyTicks: 1,
  actBudgetMs: 100,
  maxFailures: 3,
  maxTimeS: null,        // null: max(120, route_m / 3 + 60)
  stuckS: 40,           // ego slower than 0.2 m/s this long -> done (a signal cycle is 24 s)
  routeHint: true,
};

/** FNV-1a over the float64 bytes of the dynamic sim state. Any divergence changes it. */
export function stateHash(sim) {
  const vals = [sim.time];
  const v = sim.player;
  vals.push(v.x, v.z, v.heading, v.speed, v.steering || 0, v.wheelSteering || 0, v.steeringProgress || 0, v.s, v.route.length, sim.routeVersion);
  for (const o of sim.traffic) vals.push(o.x, o.z, o.heading, o.speed, o.s);
  for (const o of sim.pedestrians) vals.push(o.x, o.z, o.progress);
  const bytes = new Uint8Array(new Float64Array(vals).buffer);
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) { h ^= bytes[i]; h = Math.imul(h, 0x01000193) >>> 0; }
  return h.toString(16).padStart(8, "0");
}

export class DriveEnv {
  constructor({ perception = null, scanner = null, ...config } = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    const c = this.config;
    if (!Number.isInteger(c.controlHz / c.decisionHz)) throw new Error("controlHz must be a multiple of decisionHz");
    this.perception = perception;
    // scanner(sim) -> frame. Defaults to the Node box-collider LiDAR (no camera) when perception is set.
    this.scanner = scanner || null;
    if (perception && !this.scanner) {
      const lidar = makeLidar();
      this.scanner = (sim) => scanLidar(sim, lidar);
    }
    this.controller = new TrajectoryController();
  }

  async reset(seed, type = "town") {
    if (type === "highway") throw new Error("DriveEnv: highway worlds are not supported (see nav.js)");
    const c = this.config;
    this.sim = new Simulation(seed, type);
    this.sim.autopilot = false;
    this.sim.pedals = { throttle: 0, brake: 0 };
    this.sim.steeringInput = 0;
    this.controller.reset();
    this.metrics = new EpisodeMetrics(this.sim);
    this.tick = 0;
    this.done = false;
    this.doneReason = null;
    this.lastSpeed = 0;
    this.accel = 0;
    this.history = [];
    this.pending = [];
    this.bev = null;
    this.light = null;
    this.bevSeq = 0;
    this.failures = 0;
    this.stoppedSince = 0;
    this.counters = { invalid_actions: 0, expired_actions: 0, stale_ticks: 0, warnings: 0, fallback_control_s: 0, bev_frames: 0, scan_ms: 0, infer_ms: 0 };
    this.maxTimeS = c.maxTimeS ?? Math.max(120, this.metrics.remaining0 / 3 + 60);
    this.log = { meta: { seed, type, engine: engineId(), metrics_version: METRICS_VERSION, config: { ...c } }, ticks: [] };
    await this.perceive();
    return { obs: this.observe(), info: { max_time_s: this.maxTimeS } };
  }

  async perceive() {
    const c = this.config;
    if (this.perception && this.tick % c.perceptionEvery === 0) {
      const t0 = performance.now();
      const frame = await this.scanner(this.sim);
      const t1 = performance.now();
      const out = await this.perception.perceive(frame);
      this.counters.scan_ms += t1 - t0;
      this.counters.infer_ms += performance.now() - t1;
      this.pending.push({ availableTick: this.tick + c.perceptionLatencyTicks, scanTime: this.sim.time, ...out });
    }
    while (this.pending.length && this.pending[0].availableTick <= this.tick) {
      const r = this.pending.shift();
      this.bev = { source: this.perception.source, classes: this.perception.classes, semantic: r.semantic, occupancy: r.occupancy, seq: ++this.bevSeq, scanTime: r.scanTime };
      this.light = r.light ? { ...r.light, scanTime: r.scanTime, seq: this.bevSeq } : null;
      this.counters.bev_frames++;
    }
  }

  observe() {
    const v = this.sim.player;
    return buildObservation({
      tick: this.tick,
      simTime: this.sim.time,
      ego: { speed: v.speed, accel: this.accel, steering: v.steering || 0, width: v.width, depth: v.depth },
      nav: navHint(this.sim, { routeHint: this.config.routeHint }),
      bev: this.bev,
      light: this.light,
      history: this.history,
    });
  }

  async step(action, { actMs = 0 } = {}) {
    if (this.done) throw new Error("DriveEnv.step() after done; call reset()");
    const c = this.config, sim = this.sim, v = sim.player;
    const answered = this.tick, tObs = sim.time;
    const check = validateAction(action);
    let status = check.status;
    if (status === "accepted" && actMs > c.actBudgetMs) status = "expired";
    if (status === "accepted") {
      this.controller.setTrajectory(check.action, { x: v.x, z: v.z, heading: v.heading }, tObs);
      this.failures = 0;
    } else {
      this.failures++;
      this.counters.stale_ticks++;
      if (status === "rejected") this.counters.invalid_actions++;
      else this.counters.expired_actions++;
    }
    this.counters.warnings += check.warnings.length;

    const dt = 1 / c.controlHz, steps = c.controlHz / c.decisionHz;
    let elapsed = 0;
    for (let k = 0; k < steps; k++) {
      const cmd = this.controller.update({ x: v.x, z: v.z, heading: v.heading }, v.speed, sim.time, dt);
      if (cmd.mode !== "track" && cmd.mode !== "hold") this.counters.fallback_control_s += dt;
      sim.pedals = { throttle: cmd.throttle, brake: cmd.brake };
      sim.steeringInput = cmd.steer;
      sim.step(dt);
      elapsed += dt;
      this.metrics.afterControlStep(dt);
      if (sim.crash || sim.complete) break;
    }
    this.tick++;
    this.metrics.afterDecisionTick(elapsed);
    this.accel = (v.speed - this.lastSpeed) / elapsed;
    this.lastSpeed = v.speed;
    this.history.push({ dt: elapsed, speed: v.speed, accel: this.accel, steering: v.steering || 0 });
    if (this.history.length > HISTORY_LENGTH) this.history.shift();
    if (Math.abs(v.speed) >= STUCK_SPEED_MPS) this.stoppedSince = sim.time;

    if (sim.crash) this.doneReason = "crash";
    else if (sim.complete) this.doneReason = "complete";
    else if (this.failures >= c.maxFailures) this.doneReason = "agent_fault";
    // sim.time is a running sum of 1/controlHz steps (e.g. 3 s -> 2.9999999999999996): compare with
    // a tolerance so a limit of N s ends after exactly N s, not one decision tick later.
    else if (sim.time - this.stoppedSince >= c.stuckS - TIME_EPS_S) this.doneReason = "stuck";
    else if (sim.time >= this.maxTimeS - TIME_EPS_S) this.doneReason = "timeout";
    this.done = this.doneReason !== null;

    if (!this.done) await this.perceive();
    const hash = stateHash(sim);
    this.log.ticks.push({ tick: answered, t: tObs, action, act_ms: actMs, status, errors: check.errors, warnings: check.warnings, hash });
    return {
      obs: this.done ? null : this.observe(),
      metrics: this.summary(),
      done: this.done,
      info: { status, errors: check.errors, warnings: check.warnings, done_reason: this.doneReason },
    };
  }

  summary() {
    const n = Math.max(1, this.counters.bev_frames);
    return {
      seed: this.log.meta.seed,
      type: this.log.meta.type,
      done_reason: this.doneReason,
      ticks: this.tick,
      ...this.metrics.summary(),
      invalid_actions: this.counters.invalid_actions,
      expired_actions: this.counters.expired_actions,
      stale_ticks: this.counters.stale_ticks,
      action_warnings: this.counters.warnings,
      fallback_control_s: this.counters.fallback_control_s,
      agent_fault: this.doneReason === "agent_fault",
      // Evaluator-side attribution of "stuck" (ground truth): see stopSignDeadlocks() in metrics.js.
      stuck_diagnosis: this.doneReason === "stuck" ? stopSignDeadlocks(this.sim) : null,
      bev_frames: this.counters.bev_frames,
      mean_scan_ms_wall: this.counters.scan_ms / n,
      mean_infer_ms_wall: this.counters.infer_ms / n,
    };
  }
}

/** Re-apply a logged episode without perception; every per-tick state hash must match. */
export async function replayLog(log) {
  const env = new DriveEnv({ ...log.meta.config });   // no perception: dynamics must not depend on it
  await env.reset(log.meta.seed, log.meta.type);
  for (let i = 0; i < log.ticks.length; i++) {
    const entry = log.ticks[i];
    const r = await env.step(entry.action, { actMs: entry.act_ms });
    const hash = env.log.ticks.at(-1).hash;
    if (hash !== entry.hash) return { ok: false, ticks: i + 1, mismatch: { tick: entry.tick, expected: entry.hash, got: hash } };
    if (r.done && i !== log.ticks.length - 1) return { ok: false, ticks: i + 1, mismatch: { tick: entry.tick, reason: "replay ended early" } };
  }
  return { ok: true, ticks: log.ticks.length, final: env.summary() };
}
