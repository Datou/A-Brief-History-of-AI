// One test per row of interface spec §4.2 (plus the time-parametrisation rules this harness picks).
import test from "node:test";
import assert from "node:assert/strict";
import { validateAction, TRAJ_DT_S, TRAJ_MAX_POINTS } from "../src/action.js";
import { straightAction } from "./helpers.js";

test("valid time-parametrised action is accepted with horizon (n-1)*dt", () => {
  const r = validateAction(straightAction(5, 16));
  assert.equal(r.status, "accepted");
  assert.deepEqual(r.warnings, []);
  assert.equal(r.action.horizon_s, 15 * TRAJ_DT_S);
  assert.equal(r.action.speeds.length, 16);
});

test("missing / too short trajectory is rejected", () => {
  assert.equal(validateAction({}).status, "rejected");
  assert.equal(validateAction({ trajectory: [[0, 0]] }).status, "rejected");
  assert.equal(validateAction(null).status, "rejected");
  assert.deepEqual(validateAction({ trajectory: "x" }).errors, ["trajectory_missing_or_short"]);
});

test("NaN / Infinity anywhere rejects the whole trajectory", () => {
  for (const bad of [NaN, Infinity, -Infinity]) {
    const r = validateAction({ trajectory: [[0, 0], [0, 1], [bad, 2]] });
    assert.deepEqual([r.status, r.errors], ["rejected", ["trajectory_non_finite"]]);
  }
  assert.equal(validateAction({ trajectory: [[0, 0], [0, 1, 2]] }).status, "rejected");
});

test("decreasing ahead is rejected; equal ahead (standing still) is allowed", () => {
  assert.deepEqual(validateAction({ trajectory: [[0, 0], [0, 2], [0, 1.9]] }).errors, ["ahead_not_monotonic"]);
  assert.equal(validateAction({ trajectory: [[0, 0], [0, 0], [0, 0]] }).status, "accepted");
});

test("|right| > 20 m and ahead > 100 m are clipped with a warning, not rejected", () => {
  const r = validateAction({ trajectory: [[0, 0], [25, 50], [-30, 150]] });
  assert.equal(r.status, "accepted");
  assert.deepEqual(r.action.trajectory, [[0, 0], [20, 50], [-20, 100]]);
  assert.ok(r.warnings.includes("trajectory_clipped"));
});

test("speed profile of the wrong length (or invalid) is ignored with a warning", () => {
  const a = straightAction(5, 4);
  const short = validateAction({ ...a, speed_profile_mps: [5, 5] });
  assert.equal(short.status, "accepted");
  assert.equal(short.action.speeds, null);
  assert.ok(short.warnings.includes("speed_profile_length_mismatch_ignored"));
  const neg = validateAction({ ...a, speed_profile_mps: [5, -1, 5, 5] });
  assert.equal(neg.action.speeds, null);
  assert.ok(neg.warnings.includes("speed_profile_invalid_ignored"));
});

test("any candidate_id is rejected (no candidate set is offered) — never silently replaced", () => {
  const r = validateAction({ ...straightAction(5, 4), candidate_id: "v3" });
  assert.deepEqual([r.status, r.errors], ["rejected", ["unknown_candidate_id"]]);
  assert.equal(validateAction({ ...straightAction(5, 4), candidate_id: null }).status, "accepted");
});

test("probabilities not summing to 1 -> warning (normalised), action still accepted", () => {
  const r = validateAction({ ...straightAction(5, 4), probabilities: { a: 0.5, b: 0.2 } });
  assert.equal(r.status, "accepted");
  assert.ok(r.warnings.includes("probabilities_normalized"));
  assert.deepEqual(validateAction({ ...straightAction(5, 4), probabilities: { a: 0.7, b: 0.3 } }).warnings, []);
});

test("wrong protocol_version is rejected; missing is treated as v1", () => {
  assert.equal(validateAction({ ...straightAction(5, 4), protocol_version: 2 }).status, "rejected");
  const { protocol_version, ...noVersion } = straightAction(5, 4);
  assert.equal(validateAction(noVersion).status, "accepted");
});

test("trajectories longer than the 3 s horizon are truncated (expiry cannot be bypassed)", () => {
  const r = validateAction(straightAction(5, 40));
  assert.equal(r.action.trajectory.length, TRAJ_MAX_POINTS);
  assert.equal(r.action.speeds.length, TRAJ_MAX_POINTS);
  assert.ok(r.warnings.includes("trajectory_truncated"));
});

test("a bev field of any shape is ignored and does not affect acceptance", () => {
  assert.equal(validateAction({ ...straightAction(5, 4), bev: { nonsense: true } }).status, "accepted");
});
