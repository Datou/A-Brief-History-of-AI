import { BevBaselinePolicy } from "../src/policy-bev-baseline.js";
import { NeuralPolicy } from "./network.js";

// Experimental hybrid, not the failed raw student. The trained network chooses
// bounded lateral corrections and a cruise-speed reduction. The sensor/nav
// planner supplies the reference corridor and hard stopping constraints.
// No simulator, dynamic ground truth or external decision API enters this file.
export class ConstrainedNeuralPolicy {
  constructor(model, { measuredOdometry = false } = {}) {
    this.neural = new NeuralPolicy(model);
    // Reserve the full learned lateral deviation in obstacle clearance.
    this.planner = new BevBaselinePolicy({ corridorMargin: 0.55, roundabouts: true, measuredOdometry });
    this.reset();
  }
  reset() { this.neural.reset(); this.planner.reset(); this.offset = 0; }
  act(obs) {
    const proposal = this.neural.act(obs); // failure must propagate, never silently substitute a rule driver
    const reference = this.planner.act(obs);
    const braking = reference.debug.reason !== "cruise";
    // Compare paths at the same distance, not at the same time: the raw model's
    // speed error otherwise becomes a steering error when approaching a turn.
    let delta = 0, count = 0;
    for (const [r, a] of reference.trajectory) {
      if (a < 3 || a > 12) continue;
      const i = proposal.trajectory.findIndex((p) => p[1] >= a);
      if (i < 1) continue;
      const p = proposal.trajectory[i - 1], q = proposal.trajectory[i];
      const t = (a - p[1]) / Math.max(1e-6, q[1] - p[1]);
      delta += Math.max(-0.2, Math.min(0.2, p[0] + (q[0] - p[0]) * t - r)); count++;
    }
    this.offset = braking ? 0 : this.offset * 0.8 + (count ? delta / count : 0) * 0.2;
    const speedRatio = braking ? 1 : Math.max(0.85, Math.min(1,
      proposal.speed_profile_mps[5] / Math.max(0.1, reference.speed_profile_mps[Math.min(5, reference.speed_profile_mps.length - 1)])));
    // Discount the cruise ceiling, not every future speed. Scaling each point
    // after the fixed current-speed anchor creates a braking step on every replan.
    const speedCap = !braking && speedRatio < 1 ? reference.debug.speed_ceiling_mps * speedRatio : null;
    return { ...reference,
      trajectory: reference.trajectory.map(([r, a]) => [r + this.offset * Math.min(1, Math.max(0, a) / 5), a]),
      speed_profile_mps: reference.speed_profile_mps.map((v, i) =>
        i && speedCap !== null ? Math.min(v, speedCap) : v),
      debug: { ...reference.debug, actor: "constrained-neural-v1", neural_offset_m: this.offset,
        neural_speed_ratio: speedRatio, neural_speed_cap_mps: speedCap, raw_student_accepted: false },
    };
  }
}
