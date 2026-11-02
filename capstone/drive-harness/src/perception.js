// perception.js — the vehicle's own perception: simulated sensors -> bev-serve.py -> BEV.
//
// Split on purpose:
//   scanner(sim) -> frame   SENSOR SIMULATION (platform side). The only piece that touches the
//                           simulator, the way real sensors "touch" the world. A frame is
//                           { range: Uint16Array(128*1024), jpeg?: Uint8Array, t_ms?, ct_ms? }.
//                           - Node:    scanLidar() below, box colliders, no camera (LiDAR-only A/B).
//                           - Browser: browser/fusion-rig.js, GPU LiDAR + same-tick camera (front fusion).
//   BevHttpPerception       PERCEPTION MODEL client. Receives only the frame; never sees the sim.
//                           Runs unchanged in Node and in the browser (fetch + typed arrays only).
// Errors are thrown, not swallowed: a dead or mismatched server is a setup problem and must stop
// the run rather than silently turning into "stale BEV" episodes.
import { makeSensors, buildColliders, scanMount, encodeRangeImage, CLASS_NAME } from "../../../_audit/jev/src/sensors.js";

export const RANGE_IMAGE_SHAPE = [128, 1024];

export function makeLidar() {
  return makeSensors();
}

/** Ideal (noise-free) box-collider scan of the current sim state -> a LiDAR-only frame. */
export function scanLidar(sim, sensors) {
  buildColliders(sim, sensors.col);
  const pts = scanMount(sim, sensors);   // noise = null: no RNG is consumed, sim is only read
  return { range: encodeRangeImage(pts) };
}

export class BevHttpPerception {
  /** label: free text recorded in the BEV source tag, e.g. how the server was started
   *  (/health does not report every server flag, so the caller has to state it). */
  constructor({ url = "http://127.0.0.1:8765", timeoutMs = 15000, label = "" } = {}) {
    this.url = url.replace(/\/$/, "");
    this.timeoutMs = timeoutMs;
    this.label = label;
    this.source = null;
    this.fusion = false;     // true: the checkpoint has a camera branch; every frame needs a JPEG
    this.camera = null;      // the checkpoint's camera meta from /health (fov, w, h, eye*, lookAhead)
  }
  /** Checks the server and its class table; must be called before perceive(). */
  async connect() {
    const res = await fetch(`${this.url}/health`, { signal: AbortSignal.timeout(this.timeoutMs) });
    if (!res.ok) throw new Error(`bev-serve /health HTTP ${res.status}`);
    const health = await res.json();
    // Newer bev-serve refuses LiDAR-only checkpoints unless BEV_ALLOW_LIDAR_ONLY=1: online BEV is
    // front fusion only. Say so up front instead of failing on every frame.
    if (health.bev_disabled) throw new Error(`bev-serve has BEV disabled: ${health.bev_disabled}`);
    if (JSON.stringify(health.classes) !== JSON.stringify(CLASS_NAME))
      throw new Error(`bev-serve class table ${JSON.stringify(health.classes)} != sensors.js CLASS_NAME`);
    this.classes = health.classes;
    this.fusion = !!health.has_camera;
    this.camera = health.camera || null;
    if (this.fusion && !this.camera) throw new Error("bev-serve reports a camera branch but no camera meta in /health");
    this.source = `bev-serve:${health.ckpt}:${this.fusion ? "front-fusion" : "lidar-only"}${this.label ? `[${this.label}]` : ""}`;
    return health;
  }
  /** frame: see the header. Resolves to { semantic, occupancy } (Uint8Array(65536) each). */
  async perceive(frame) {
    if (!this.source) throw new Error("BevHttpPerception.perceive() before connect()");
    if (!(frame?.range instanceof Uint16Array) || frame.range.length !== 128 * 1024)
      throw new Error("perceive(): frame.range must be a 128x1024 Uint16Array range image");
    if (this.fusion && !frame.jpeg?.length)
      throw new Error("front-fusion checkpoint: every frame needs a same-tick camera JPEG (headless Node has none; use run-fusion.js)");
    // ?pas=0: the body has no passage map; the server derives it from the range image (GPU path).
    // ?t= / ?ct=: LiDAR and camera sample times (ms) — the server rejects the frame if they differ.
    let url = `${this.url}/bev2?pas=0`;
    if (Number.isFinite(frame.t_ms) && Number.isFinite(frame.ct_ms)) url += `&t=${frame.t_ms}&ct=${frame.ct_ms}`;
    const body = frame.jpeg?.length ? new Blob([frame.range, frame.jpeg]) : frame.range;
    const res = await fetch(url, { method: "POST", body, signal: AbortSignal.timeout(this.timeoutMs) });
    if (!res.ok) throw new Error(`bev-serve /bev2 HTTP ${res.status}: ${await res.text()}`);
    const buf = new Uint8Array(await res.arrayBuffer());
    if (buf.length !== 2 * 65536) throw new Error(`bev-serve /bev2 returned ${buf.length} bytes, expected 131072`);
    return { semantic: buf.slice(0, 65536), occupancy: buf.slice(65536) };
  }
}
