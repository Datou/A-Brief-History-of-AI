import { DriveEnv, replayLog } from "../src/env.js";
import { BevHttpPerception } from "../src/perception.js";
import { BevBaselinePolicy } from "../src/policy-bev-baseline.js";
import { FusionRig } from "../browser/fusion-rig.js";
import { INPUTS, SPEC, PolicyEncoder, actionTarget } from "./encode.js";
import { decodeAction, forward } from "./network.js";

let rows = [], progress = null;
export function status() { return progress; }
export function drain(count = 64) {
  const chunk = rows.splice(0, count), bytes = new Uint8Array(chunk.length * (INPUTS + SPEC.outputs) * 4);
  const floats = new Float32Array(bytes.buffer);
  chunk.forEach((row, i) => floats.set(row, i * row.length));
  let binary = "";
  for (let i = 0; i < bytes.length; i += 16384) binary += String.fromCharCode(...bytes.subarray(i, i + 16384));
  return { count: chunk.length, base64: btoa(binary) };
}

// Teacher sees the same whitelisted observation; GT appears only in metrics
// and deterministic replay. The student's encoder deliberately ignores route_ego.
export async function episode({ seed, type = "town", bevUrl, maxTimeS = 240, mode = "collect", model = null }) {
  if (!["collect", "shadow", "student"].includes(mode)) throw new Error("invalid network mode");
  if (mode !== "collect" && !model) throw new Error("network checkpoint required");
  rows = [];
  const perception = new BevHttpPerception({ url: bevUrl }); await perception.connect();
  if (!perception.fusion) throw new Error("driving network requires front-fusion perception");
  const rig = new FusionRig(perception.camera);
  const env = new DriveEnv({ perception, scanner: (sim) => rig.sense(sim), routeHint: false, maxTimeS });
  const teacher = new BevBaselinePolicy(), encoder = new PolicyEncoder();
  const errors = [], times = [], reasons = {}, faults = [];
  teacher.reset(); encoder.reset();
  try {
    let { obs } = await env.reset(seed, type), result;
    while (true) {
      const target = teacher.act(obs), x = encoder.encode(obs), y = actionTarget(target);
      let action = target, actMs = 0, pred = null;
      if (mode === "collect") {
        const row = new Float32Array(INPUTS + SPEC.outputs); row.set(x); row.set(y, INPUTS); rows.push(row);
      } else {
        const t0 = performance.now();
        try {
          pred = forward(model, x);
          if (mode === "student") action = decodeAction(pred);
        } catch (e) {
          if (mode !== "student") throw e;
          faults.push({ tick: obs.tick, error: e.message }); action = null;
        }
        actMs = performance.now() - t0; times.push(actMs);
        if (pred) errors.push({ tick: obs.tick, speed: obs.ego.speed_mps, reason: target.debug.reason,
          command: obs.nav.command, distance: obs.nav.distance_to_maneuver_m,
          ade: Array.from({ length: 15 }, (_, j) => Math.hypot((pred[3 * (j + 1)] - y[3 * (j + 1)]) * 20,
            (pred[3 * (j + 1) + 1] - y[3 * (j + 1) + 1]) * 40)).reduce((a, b) => a + b, 0) / 15,
          speedError: Math.abs(pred[5] - y[5]) * 20,
          unsafeStop: target.speed_profile_mps[1] < 0.1 && pred[5] * 20 > 0.5 });
      }
      reasons[target.debug.reason] = (reasons[target.debug.reason] || 0) + 1;
      // There is deliberately no hidden baseline fallback in student mode.
      // Invalid/late neural actions go through DriveEnv's existing expiry brake.
      result = await env.step(action, { actMs: mode === "student" ? actMs : 0 });
      progress = { seed, mode, tick: env.tick, simTime: env.sim.time, samples: rows.length, reason: target.debug.reason, done: result.done };
      if (result.done) break;
      obs = result.obs;
    }
    const replay = await replayLog(JSON.parse(JSON.stringify(env.log)));
    const sortedTimes = times.slice().sort((a, b) => a - b);
    const evaluation = errors.length ? { frames: errors.length,
      ade_m: errors.reduce((n, e) => n + e.ade, 0) / errors.length,
      speed_0_2s_mae_mps: errors.reduce((n, e) => n + e.speedError, 0) / errors.length,
      unsafe_move_on_teacher_stop: errors.filter((e) => e.unsafeStop).length,
      policy_p50_ms: sortedTimes[Math.floor(sortedTimes.length * .5)],
      policy_p95_ms: sortedTimes[Math.floor(sortedTimes.length * .95)] } : null;
    return { summary: result.metrics, samples: rows.length, reasons, errors, faults, times, evaluation, replay: replay.ok,
      log: env.log, perception: perception.source, spec: SPEC, inputs: INPUTS, mode };
  } finally { rig.dispose(); }
}
