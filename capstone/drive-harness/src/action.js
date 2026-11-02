// action.js — Action protocol v1 and the platform-side validator (interface spec §4).
//
// Time parametrisation (spec §4.1 option A, the recommended one): trajectory[i] is the ego-frame
// position [right, ahead] the agent wants at t = i * TRAJ_DT_S after the observation it answers.
// trajectory[0] is "now" (normally [0, 0]). Equal consecutive `ahead` values are allowed so that a
// trajectory can express standing still; a strictly decreasing `ahead` is a reversal and rejected.
// speed_profile_mps is optional; when absent the controller derives speed from point spacing.

export const PROTOCOL_VERSION = 1;
export const TRAJ_DT_S = 0.2;
export const TRAJ_MAX_POINTS = 16;        // t = 0 .. 3.0 s; longer trajectories are truncated
export const MAX_RIGHT_M = 20;
export const MAX_AHEAD_M = 100;
export const AHEAD_EPS_M = 1e-6;          // float slack for "non-decreasing ahead"
export const PROBABILITY_TOL = 1e-3;

/**
 * Validate one raw action. Never throws for bad agent output: the result says what happened.
 * @returns {{ status: "accepted" | "rejected", action: null | { trajectory, speeds, horizon_s },
 *             errors: string[], warnings: string[] }}
 * `speeds` is null when the speed channel was absent or ignored.
 */
export function validateAction(raw) {
  const errors = [], warnings = [];
  const reject = (code) => {
    errors.push(code);
    return { status: "rejected", action: null, errors, warnings };
  };
  if (!raw || typeof raw !== "object") return reject("action_not_object");
  if (raw.protocol_version !== undefined && raw.protocol_version !== PROTOCOL_VERSION)
    return reject("protocol_version_mismatch");
  // This harness offers no candidate set, so any candidate_id is "not in this tick's set" (spec §4.2).
  if (raw.candidate_id !== undefined && raw.candidate_id !== null) return reject("unknown_candidate_id");
  const traj = raw.trajectory;
  if (!Array.isArray(traj) || traj.length < 2) return reject("trajectory_missing_or_short");
  for (const p of traj) {
    if (!Array.isArray(p) || p.length !== 2 || !Number.isFinite(p[0]) || !Number.isFinite(p[1]))
      return reject("trajectory_non_finite");
  }
  for (let i = 1; i < traj.length; i++) {
    if (traj[i][1] < traj[i - 1][1] - AHEAD_EPS_M) return reject("ahead_not_monotonic");
  }
  let points = traj;
  if (points.length > TRAJ_MAX_POINTS) {
    warnings.push("trajectory_truncated");
    points = points.slice(0, TRAJ_MAX_POINTS);
  }
  let clipped = false;
  points = points.map(([right, ahead]) => {
    const r = Math.max(-MAX_RIGHT_M, Math.min(MAX_RIGHT_M, right));
    const a = Math.min(MAX_AHEAD_M, ahead);
    if (r !== right || a !== ahead) clipped = true;
    return [r, a];
  });
  if (clipped) warnings.push("trajectory_clipped");

  let speeds = null;
  const sp = raw.speed_profile_mps;
  if (sp !== undefined && sp !== null) {
    if (!Array.isArray(sp) || sp.length !== traj.length) warnings.push("speed_profile_length_mismatch_ignored");
    else if (!sp.every((v) => Number.isFinite(v) && v >= 0)) warnings.push("speed_profile_invalid_ignored");
    else speeds = sp.slice(0, points.length);
  }

  // probabilities are not used by this harness; only the spec's normalise-and-warn rule applies.
  const prob = raw.probabilities;
  if (prob !== undefined && prob !== null) {
    const vals = typeof prob === "object" ? Object.values(prob) : [];
    if (!vals.length || !vals.every((v) => Number.isFinite(v) && v >= 0)) warnings.push("probabilities_invalid_ignored");
    else {
      const sum = vals.reduce((a, b) => a + b, 0);
      if (Math.abs(sum - 1) > PROBABILITY_TOL) warnings.push("probabilities_normalized");
    }
  }
  // `bev` (model BEV output) is not scored here; it is ignored whatever its shape (spec §4.2 last row).

  return {
    status: "accepted",
    action: { trajectory: points, speeds, horizon_s: (points.length - 1) * TRAJ_DT_S },
    errors,
    warnings,
  };
}
