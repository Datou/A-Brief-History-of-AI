import { decodeRangeImage, LIDAR_COMMON } from "../../../_audit/jev/src/sensors.js";
import { bevIndex } from "../src/frames.js";

// A learned occupied/free head occasionally labels a few flat road returns as
// occupied. Correct ONLY directly measured flat ground, never an unseen cell.
// This is sensor evidence, not a world-road mask or a semantic-only override.
export class LidarGroundConfirmation {
  constructor() {
    this.points = []; this.count = new Uint16Array(65536);
    this.low = new Float32Array(65536); this.high = new Float32Array(65536);
  }
  correct(out, range) { return this.correctPoints(out, decodeRangeImage(range, this.points)); }
  correctPoints(out, points) {
    this.count.fill(0); this.low.fill(Infinity); this.high.fill(-Infinity);
    const histogram = new Uint32Array(101);
    for (const p of points) {
      const height = p.up + LIDAR_COMMON.mountHeight, idx = bevIndex(p.right, p.ahead);
      if (idx < 0) continue;
      this.count[idx]++; this.low[idx] = Math.min(this.low[idx], height); this.high[idx] = Math.max(this.high[idx], height);
      if (Math.abs(p.right) < 3 && p.ahead > 3 && p.ahead < 10 && height >= -1 && height <= 1)
        histogram[Math.min(100, Math.floor((height + 1) / 0.02))]++;
    }
    let mode = 0;
    for (let i = 1; i < histogram.length; i++) if (histogram[i] > histogram[mode]) mode = i;
    if (histogram[mode] < 20) return { ...out, groundCorrections: 0 };
    const ground = mode * 0.02 - 1 + 0.01, occupancy = out.occupancy.slice();
    let corrected = 0;
    for (let i = 0; i < occupancy.length; i++) {
      if (occupancy[i] !== 2 || ![1, 5, 6].includes(out.semantic[i])) continue;
      if (this.count[i] >= 2 && this.high[i] <= ground + 0.12 && this.low[i] >= ground - 0.12) {
        occupancy[i] = 1; corrected++;
      }
    }
    return { ...out, occupancy, groundCorrections: corrected };
  }
}
