// nav.js — host-side navigation hint (declared map prior + localisation; no dynamic world state).
//
// What it reads: the ego pose (localisation), the PLANNED route (sim.player.route: node ids, stop
// line stations, static junction control types) and the posted speed limit. It never reads
// traffic, pedestrians, signal phases or any sensor ground truth.
//
// Spec §3 fields: command, distance_to_maneuver_m, remaining_m, speed_limit_mps, destination_ego.
// Extensions (declared, MAP-PRIOR-SPEC §3 red line 3: explicit + switchable):
//   next_control  static control type of the next junction ("signal" | "stop" | "roundabout" | null)
//   next_control_key  static junction/approach identity; never a phase, colour or live signal state
//   route_ego     SD-map-level route: the next few route NODES (junction centres) in the ego frame,
//                 starting with the junction we last left. Omitted when routeHint = false.
//   src           provenance tag for everything above.
// Caveat: this world is a regular grid of straight 12 m roads, so junction centres plus the
// right-hand-traffic convention pin the lane geometry almost exactly. The hint is strong.
import { angle } from "../../../_audit/jev/src/math.js";
import { routeSpeedLimit } from "../../../_audit/jev/src/planning.js";
import { worldToEgo } from "./frames.js";
import { signalKey } from "../../../_audit/jev/src/map-prior.js";

export const ROUTE_HINT_NODES = 4;

function commandFor(crossing) {
  if (!crossing) return "arrive";
  const turn = angle(crossing.exit - crossing.approach);   // same thresholds as sim.navigation()
  if (Math.abs(turn) > 3) return "uturn";
  if (Math.abs(turn) < 0.3) return "straight";
  return turn > 0 ? "right" : "left";
}

/** @returns plain data only (numbers, strings, arrays) — safe to put in an observation. */
export function navHint(sim, { routeHint = true } = {}) {
  if (sim.world.type === "highway") throw new Error("navHint: highway routes are not supported (crossings do not map to route nodes)");
  const v = sim.player, route = v.route;
  // sim.crossingFor() only reads the planned route's crossings and the ego station v.s.
  const crossing = sim.crossingFor(v) || null;
  const remaining = Math.max(0, route.length - v.s);
  const hint = {
    command: commandFor(crossing),
    distance_to_maneuver_m: crossing ? Math.max(0, crossing.stopS - v.s) : remaining,
    remaining_m: remaining,
    speed_limit_mps: Math.min(sim.world.theme.limit, routeSpeedLimit(v, v.s)),
    destination_ego: worldToEgo(v, route.points.at(-1)),
    next_control: crossing ? sim.world.byId[crossing.nodeId].control : null,
    next_control_key: crossing ? signalKey(crossing.nodeId, crossing.approach) : null,
    src: routeHint ? "map-prior:route-nodes+stop-lines+speed-limit" : "map-prior:stop-lines+speed-limit",
  };
  if (routeHint) {
    // makeRoute() emits one crossing per interior node, in order: crossings[k] is node ids[k + 1].
    const k = crossing ? route.crossings.indexOf(crossing) : route.ids.length - 2;
    hint.route_ego = route.ids
      .slice(k, k + ROUTE_HINT_NODES)
      .map((id) => worldToEgo(v, sim.world.byId[id]));
  }
  return hint;
}
