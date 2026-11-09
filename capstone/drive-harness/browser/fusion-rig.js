// fusion-rig.js — browser-side sensor rig for FRONT FUSION: GPU LiDAR + same-tick camera, both
// rendered from one DriveScene that mirrors the live Simulation. This is the platform's sensor
// simulation (like scanLidar() in Node); the perception model only ever sees the frame it returns.
//
// Must match the training capture (_audit/jev/src/capture-fusion.js) and the online panel
// (_audit/jev/src/sensor-panels.js), otherwise the fusion model sees a different input distribution:
//   - GpuLidar(renderer, { faceSize: 512, samples: 1 }), own car excluded, no box fallback
//   - scene.render(0, false) before sampling: writes the sim state into the meshes (same tick)
//   - offscreen DriveScene: ResizeObserver disconnected, viewport = camera size, pixelRatio 1, mode "hood"
//   - FusionCamera configured from the checkpoint's /health camera meta (512x288, fov 52, eye = LiDAR mount)
// Both sensors sample the same sim instant, so the frame carries t_ms === ct_ms (server checks skew).
//
// Shadows (the one deliberate difference from capture-fusion.js): DriveScene sets
// shadowMap.autoUpdate = false and only requests a refresh inside render(dt, draw = true). Capture
// paths call render(0, false), so the shadow map stays frozen at prepare() while the sun keeps
// following the ego: shadows of whatever stood near the START pose then slide along the road in
// front of the camera ("ghost shadows"). The online app draws every frame, so its shadow map is
// refreshed (>= 8 Hz). shadows: "online" (default) refreshes it before every camera frame, as the
// deployed panel sees it; "frozen" reproduces the capture-fusion.js behaviour.
import { DriveScene } from "../../../_audit/jev/src/scene.js";
import { GpuLidar } from "../../../_audit/jev/src/gpu-lidar.js";
import { FusionCamera } from "../../../_audit/jev/src/fusion-camera.js";
import { signalPrior, signalKey } from "../../../_audit/jev/src/map-prior.js";
import { LightCropper } from "../../../_audit/jev/src/light-crops.js";

export const GPU_LIDAR_OPTIONS = { faceSize: 512, samples: 1 };
// capture-fusion.js treats fewer echoes than this as "the cube depth map was not drawn".
export const MIN_RANGE_HITS = 2000;

export class FusionRig {
  /** cameraMeta: /health "camera" of a fusion checkpoint (null -> FusionCamera defaults). */
  constructor(cameraMeta, { shadows = "online", lights = true } = {}) {
    if (!["online", "frozen"].includes(shadows)) throw new Error(`FusionRig shadows must be "online" or "frozen", got ${shadows}`);
    this.cameraMeta = cameraMeta;
    this.shadows = shadows;
    this.lights = lights;
    this.sim = null;
    this.stats = { frames: 0, renderSyncMs: 0, lidarMs: 0, cameraMs: 0, minHits: Infinity, jpegBytes: 0 };
  }

  async attach(sim) {
    this.dispose();
    this.camera = new FusionCamera();
    this.camera.configure(this.cameraMeta);
    if (this.cameraMeta)
      for (const [k, v] of Object.entries(this.cameraMeta))
        if (Number.isFinite(v) && k in this.camera.meta && this.camera.meta[k] !== +v)
          throw new Error(`FusionCamera ${k}=${this.camera.meta[k]} != checkpoint camera ${k}=${v}`);
    const { w, h } = this.camera.meta;
    this.lightCropper = this.lights ? new LightCropper(w, h) : null;
    // A fresh canvas per scene: dispose() forces context loss, and a lost canvas stays black.
    const canvas = document.createElement("canvas");
    canvas.width = w; canvas.height = h;
    const scene = new DriveScene(canvas, sim, document.createElement("div"));
    // Offscreen DriveScene fix-ups, copied from capture-fusion.js (see its comments for why).
    scene.resizeObserver.disconnect();
    scene.viewport = { width: w, height: h };
    scene.renderer.setPixelRatio(1);
    scene.mode = "hood";
    await scene.prepare();   // HDR / vehicle models / buildings loaded, shaders compiled
    this.lidar = new GpuLidar(scene.renderer, GPU_LIDAR_OPTIONS);
    this.scene = scene;
    this.sim = sim;
  }

  /** scanner(sim) for DriveEnv: one fused frame of the CURRENT sim state. */
  async sense(sim) {
    if (sim !== this.sim) await this.attach(sim);
    const v = sim.player, pose = { x: v.x, z: v.z, heading: v.heading };
    let t = performance.now();
    this.scene.render(0, false);   // sim -> meshes; reads the sim, writes nothing back
    this.stats.renderSyncMs += performance.now() - t;
    t = performance.now();
    // GpuLidar returns its internal, reused buffer: copy before the next scan can overwrite it.
    const range = (await this.lidar.sampleAsync(this.scene.scene, pose, [this.scene.player])).slice();
    this.stats.lidarMs += performance.now() - t;
    let hits = 0;
    for (let i = 0; i < range.length; i++) if (range[i]) hits++;
    if (hits < MIN_RANGE_HITS) throw new Error(`GPU LiDAR returned only ${hits} echoes (cube depth map not drawn?)`);
    this.stats.minHits = Math.min(this.stats.minHits, hits);
    t = performance.now();
    // Consumed by the camera render below (the LiDAR cube pass reads depth only, no shadows).
    if (this.shadows === "online") this.scene.renderer.shadowMap.needsUpdate = true;
    const pending = this.camera.capture(this.scene, pose);   // renders synchronously, same scene state
    if (!pending) throw new Error("FusionCamera busy: captures must not overlap");
    const jpeg = await pending;
    this.stats.cameraMs += performance.now() - t;
    if (!jpeg?.length) throw new Error("FusionCamera produced an empty JPEG");
    this.stats.frames++;
    this.stats.jpegBytes += jpeg.length;
    const tMs = Math.round(sim.time * 1000);   // sim clock: both sensors sampled at this instant
    let light = null;
    if (this.lightCropper) {
      // Only static route/ROI geometry is read here. No signal phase/state enters the frame.
      const crossing = sim.crossingFor(v);
      const target = crossing && sim.world.byId[crossing.nodeId].control === "signal"
        ? signalKey(crossing.nodeId, crossing.approach) : null;
      const candidates = target ? signalPrior(sim.world, pose).filter((sig) => signalKey(sig.nodeId, sig.approach) === target) : [];
      const crops = this.lightCropper.extract(this.camera.buf, this.camera.cam, candidates).slice(0, 3);
      const rgb = new Uint8Array(crops.length * 32 * 32 * 3);
      crops.forEach((crop, i) => rgb.set(crop.rgb, i * 32 * 32 * 3));
      light = { target_key: target, rgb, count: crops.length };
    }
    return { range, jpeg, light, t_ms: tMs, ct_ms: tMs };
  }

  dispose() {
    if (this.lidar) { this.lidar.dispose(); this.lidar = null; }
    if (this.camera) {
      // FusionCamera has no dispose(): stop its encoder worker and free its render target here,
      // otherwise every episode leaves one worker and one RT behind.
      this.camera.worker?.terminate();
      this.camera.rt?.dispose();
      this.camera = null;
    }
    if (this.scene) {
      this.scene.dispose();
      try { this.scene.renderer.forceContextLoss(); } catch (e) { console.warn("[fusion-rig] forceContextLoss", e); }
      this.scene = null;
    }
    this.sim = null;
  }
}
