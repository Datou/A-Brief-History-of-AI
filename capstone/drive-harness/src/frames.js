// frames.js — the only coordinate conventions used by the harness.
//
// World (simulator): x = east, z = south, heading 0 = north, clockwise positive.
// Ego (interface spec §2.2): [right, ahead] in metres.
//
// Ego origin: the spec says "rear-axle centre", but the simulator pose (sim.player.x/z) is the
// BODY CENTRE, and the simulator integrates its bicycle model about that same point
// (planning.js integratePose: x += sin(h)·v·dt with curvature tan(δ)/WHEELBASE). The LiDAR
// points and the BEV grid are also centred on it (sensors.js decodeRangeImage: "ahead" is
// measured from the vehicle origin, the mount is +0.4 m ahead of it). So this harness uses the
// BODY CENTRE as the ego origin everywhere — observation, actions, controller, metrics.
// A real rear-axle origin would sit ~1.35 m behind it; nothing here pretends otherwise.

/** World point -> ego [right, ahead]. Same formula as interface spec §2.2. */
export function worldToEgo(ego, p) {
  const c = Math.cos(ego.heading), s = Math.sin(ego.heading);
  const dx = p.x - ego.x, dz = p.z - ego.z;
  return [dx * c + dz * s, dx * s - dz * c];
}

/** Ego [right, ahead] -> world point. The 2x2 matrix is its own inverse (spec §2.2). */
export function egoToWorld(ego, [right, ahead]) {
  const c = Math.cos(ego.heading), s = Math.sin(ego.heading);
  return { x: ego.x + right * c + ahead * s, z: ego.z + right * s - ahead * c };
}

// BEV grid served by bev-serve.py /bev2. Must match bev_common.py (G, N, HALF) and the
// sensors.js encodePassage/rasterizeLabels defaults (n = 256, cell = 0.25, half = 32):
//   col = floor((right + HALF) / CELL), row = floor((HALF - ahead) / CELL), index = row * N + col
// i.e. row 0 is the far front edge (ahead ≈ +32 m), col 0 the far left edge (right ≈ -32 m).
export const BEV_N = 256;
export const BEV_CELL_M = 0.25;
export const BEV_HALF_M = 32;

/** BEV cell index containing ego point [right, ahead], or -1 when outside the grid. */
export function bevIndex(right, ahead) {
  const col = Math.floor((right + BEV_HALF_M) / BEV_CELL_M);
  const row = Math.floor((BEV_HALF_M - ahead) / BEV_CELL_M);
  if (col < 0 || row < 0 || col >= BEV_N || row >= BEV_N) return -1;
  return row * BEV_N + col;
}

/** Ego [right, ahead] of the centre of BEV cell `index`. */
export function bevCellCenter(index) {
  const row = Math.floor(index / BEV_N), col = index % BEV_N;
  return [col * BEV_CELL_M - BEV_HALF_M + BEV_CELL_M / 2, BEV_HALF_M - row * BEV_CELL_M - BEV_CELL_M / 2];
}
