// report.js — the metrics table printed by run.js and replay.js (one row per episode).

const f = (x, d = 1) => (x === null || x === undefined ? "-" : Number(x).toFixed(d));

/** Share of decisions where the baseline's BEV lane-line fit passed its gate (policy debug field). */
export function laneFixShare(log) {
  return log.ticks.filter((t) => Number.isFinite(t.action?.debug?.lane_shift_m)).length / Math.max(1, log.ticks.length);
}

export const TABLE_HEADER = [
  "| seed | done | t s | progress m (%) | reroutes | crash | red any/off-route | amber | sim viol | speeding s | offroad s | route offset mean/max m | min TTC s | near miss | \\|a\\| max/p95 | jerk max/p95 | a_lat max | invalid/expired | BEV lane gate | replay |",
  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
];

export function tableRow(s, replay) {
  const crash = s.crash ? `${s.crash.type}@${f(s.crash.time_s)}s ${f(s.crash.impact_speed_mps)}m/s` : "-";
  const stuck = s.stuck_diagnosis?.length ? ` (${s.stuck_diagnosis.map((d) => `${d.model}@${d.node}`).join(",")})` : "";
  return `| ${s.seed} | ${s.done_reason}${stuck} | ${f(s.time_s)} | ${f(s.progress_m, 0)}/${f(s.route_m, 0)} (${f(100 * s.route_completion, 0)}%) | ${s.reroutes} | ${crash} | ${s.red_light_runs}/${s.red_light_runs_off_route} | ${s.amber_runs} | ${s.sim_violations} | ${f(s.speeding_s)} | ${f(s.offroad_s)} | ${f(s.mean_route_offset_m, 2)}/${f(s.max_route_offset_m, 2)} | ${f(s.min_ttc_s, 2)} | ${s.near_misses} | ${f(s.max_abs_accel_mps2)}/${f(s.p95_abs_accel_mps2)} | ${f(s.max_abs_jerk_mps3)}/${f(s.p95_abs_jerk_mps3)} | ${f(s.max_abs_lat_accel_mps2)} | ${s.invalid_actions}/${s.expired_actions} | ${f(100 * s.bev_lane_fix_share, 0)}% | ${replay} |`;
}
