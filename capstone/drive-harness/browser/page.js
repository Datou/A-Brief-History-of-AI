// page.js — browser entry for the front-fusion closed loop. run-fusion.js (Node) imports this module
// into a headless Chrome page served by Vite and calls runFusionEpisode() once per seed.
// The episode loop is the same DriveEnv / BevBaselinePolicy / runEpisode as in Node; only the
// scanner differs (FusionRig instead of the Node box LiDAR).
import { DriveEnv, replayLog } from "../src/env.js";
import { BevHttpPerception } from "../src/perception.js";
import { BevBaselinePolicy } from "../src/policy-bev-baseline.js";
import { runEpisode } from "../src/runner.js";
import { laneFixShare } from "../src/report.js";
import { FusionRig } from "./fusion-rig.js";
import { CLASS_NAME } from "../../../_audit/jev/src/sensors.js";

/** Re-simulate a saved log in THIS engine (no sensors) and return the summary recomputed by the
 *  current metrics code: { ok, ticks, final | mismatch } as a JSON string. Used by replay.js --browser. */
export async function replayEpisode(logJson) {
  const log = JSON.parse(logJson);
  const r = await replayLog(log);
  if (r.ok) r.final.bev_lane_fix_share = laneFixShare(log);
  return JSON.stringify(r);
}

/** Controlled three-phase test: GT is used to arrange/score the fixture, never as model input. */
export async function lightSelfTest({ bevUrl }) {
  const { simAt } = await import("../test/helpers.js");
  const { signalState } = await import("../../../_audit/jev/src/world.js");
  const { navHint } = await import("../src/nav.js");
  const base = simAt(2, "town", 0);
  const crossing = base.player.route.crossings.find((c) => base.world.byId[c.nodeId].control === "signal");
  const sim = simAt(2, "town", crossing.stopS - base.player.depth / 2 - 1, 0);
  const perception = new BevHttpPerception({ url: bevUrl });
  await perception.connect();
  const rig = new FusionRig(perception.camera), checks = [];
  try {
    for (const color of ["red", "amber", "green"]) {
      for (let t = 0; t < 24; t += 0.1) {
        if (signalState(sim.world.byId[crossing.nodeId], t, crossing.approach).color === color) { sim.time = t; break; }
      }
      const frame = await rig.sense(sim), result = await perception.perceive(frame);
      checks.push({ name: `at-stop-line ${color}: visible RGB crop and correct classifier result`,
        ok: frame.light.count > 0 && result.light.color === color && result.light.target_key === navHint(sim).next_control_key,
        detail: JSON.stringify({ crops: frame.light.count, result: result.light }) });
      checks.push({ name: `${color}: scanner exports pixels and static identity only`,
        ok: Object.keys(frame.light).sort().join(",") === "count,rgb,target_key" });
    }
  } finally { rig.dispose(); }
  return JSON.stringify(checks);
}

/**
 * Browser self-test of the rig (no bev-serve needed: a stub perception returns an all-free BEV).
 * Returns a JSON string [{ name, ok, detail }]. Run with `npm run test:browser`.
 */
export async function selfTest() {
  const results = [], check = (name, ok, detail = "") => results.push({ name, ok: !!ok, detail: String(detail) });
  const free = new Uint8Array(65536).fill(1), frames = [];
  const perception = { source: "selftest", classes: CLASS_NAME, fusion: true,
    async perceive(frame) { frames.push(frame); return { semantic: free, occupancy: free }; } };
  const rig = new FusionRig(null);
  const env = new DriveEnv({ perception, scanner: (sim) => rig.sense(sim), maxTimeS: 3 });
  try {
    const { log } = await runEpisode(env, new BevBaselinePolicy(), 3, "town");
    check("3 s episode = 30 ticks", log.ticks.length === 30, log.ticks.length);
    check("one fused frame at reset + one per non-final tick", frames.length === 30, frames.length);
    const hits = frames.map((f) => f.range.reduce((n, q) => n + (q ? 1 : 0), 0));
    check("every GPU range image has >= 2000 echoes", Math.min(...hits) >= 2000, `min ${Math.min(...hits)}`);
    check("every camera frame is a JPEG", frames.every((f) => f.jpeg[0] === 0xff && f.jpeg[1] === 0xd8 && f.jpeg.at(-2) === 0xff && f.jpeg.at(-1) === 0xd9));
    const bmp = await createImageBitmap(new Blob([frames[0].jpeg], { type: "image/jpeg" }));
    check("JPEG size = camera meta", bmp.width === rig.camera.meta.w && bmp.height === rig.camera.meta.h, `${bmp.width}x${bmp.height}`);
    check("LiDAR and camera stamped with the same sim time", frames.every((f) => f.t_ms === f.ct_ms));
    check("sample times advance 100 ms per frame", frames.every((f, i) => i === 0 || f.t_ms - frames[i - 1].t_ms === 100),
      frames.slice(0, 4).map((f) => f.t_ms).join(","));
    // The same state scanned twice must give the same range image (GPU rendering is deterministic here).
    const again = (await rig.sense(env.sim)).range, last = await rig.sense(env.sim);
    check("two scans of one state are identical", again.every((q, i) => q === last.range[i]));
    const r = await replayLog(JSON.parse(JSON.stringify(log)));
    check("rendering in the loop does not perturb the sim (sensor-free replay matches every hash)", r.ok, JSON.stringify(r.mismatch ?? ""));
  } finally {
    rig.dispose();
  }
  return JSON.stringify(results);
}

/** Returns a JSON string { summary, log, replay, health } (a string keeps the CDP transfer simple). */
export async function runFusionEpisode({ seed, type, bevUrl, label = "", config = {}, allowLidarOnly = false, shadows = "online", lights = true }) {
  const perception = new BevHttpPerception({ url: bevUrl, label, lights });
  let health;
  try {
    health = await perception.connect();
  } catch (e) {
    // A CORS refusal surfaces as a bare "Failed to fetch": name the likely cause.
    throw new Error(`${e.message} (from ${location.origin}: bev-serve must list this origin in BEV_ALLOWED_ORIGINS)`);
  }
  if (!perception.fusion && !allowLidarOnly)
    throw new Error(`${health.ckpt} has no camera branch: online BEV is front fusion only (pass --allow-lidar-only for an A/B run)`);
  const rig = new FusionRig(perception.camera, { shadows, lights });
  const env = new DriveEnv({ perception, scanner: (sim) => rig.sense(sim), ...config });
  try {
    const { summary, log } = await runEpisode(env, new BevBaselinePolicy(), seed, type);
    summary.shadows = shadows;
    summary.bev_lane_fix_share = laneFixShare(log);
    // Provenance only (replay ignores it): which sensors and model produced the BEV this episode drove on.
    log.meta.sensors = { rig: "browser: GPU LiDAR + same-tick FusionCamera", shadows, perception: perception.source,
      camera: perception.camera, light: perception.lightSource };
    const gl = rig.scene.renderer.getContext(), info = gl.getExtension("WEBGL_debug_renderer_info");
    summary.rig = { ...rig.stats, gpu: gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER) };
    // Same-engine determinism check: re-simulate without any sensors and compare every state hash.
    const replay = await replayLog(JSON.parse(JSON.stringify(log)));
    return JSON.stringify({ summary, log, replay: replay.ok ? "ok" : replay.mismatch, health });
  } finally {
    rig.dispose();
  }
}
