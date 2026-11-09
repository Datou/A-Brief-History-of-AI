#!/usr/bin/env node
// run-fusion.js — front-fusion closed loop: the episode runs inside headless Chrome (sim + DriveScene +
// GPU LiDAR + same-tick camera + policy + metrics, browser/page.js); this script only serves the
// modules and drives Chrome (src/browser-host.js), writes the logs and prints the table.
//
//   node run-fusion.js --seeds 1-6 --type town --bev-url http://127.0.0.1:8765 --out out/fusion
//
// bev-serve must (a) run a fusion checkpoint (has_camera) unless --allow-lidar-only, and
// (b) allow this page's origin: start it with BEV_ALLOWED_ORIGINS=http://localhost:<--port>.
// Options: --seeds a-b|a,b  --type town|city  --bev-url URL  --bev-label TEXT  --port 5197 (Vite)
//          --cdp-port 9461  --chrome PATH  --max-time S  --no-route-hint  --out DIR  --allow-lidar-only
//          --shadows online|frozen (default online = refreshed like the app; frozen = capture-fusion.js, see fusion-rig.js)
//          --no-lights (explicit A/B: signals remain unknown/stopped)
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { replayLog } from "./src/env.js";
import { tableRow, TABLE_HEADER } from "./src/report.js";
import { startBrowserHost, pageUrl, DEFAULT_CHROME } from "./src/browser-host.js";
import { LIGHT_LABELS } from "./src/light.js";

function parseArgs(argv) {
  const args = { seeds: "1-3", type: "town", "bev-url": "http://127.0.0.1:8765", "bev-label": "", port: "5197",
    "cdp-port": "9461", chrome: DEFAULT_CHROME, shadows: "online" };
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i].replace(/^--/, "");
    if (["no-route-hint", "allow-lidar-only", "no-lights"].includes(key)) args[key] = true;
    else if (argv[i].startsWith("--") && i + 1 < argv.length) args[key] = argv[++i];
    else throw new Error(`unknown argument ${argv[i]}`);
  }
  const m = /^(\d+)-(\d+)$/.exec(args.seeds);
  args.seedList = m ? Array.from({ length: +m[2] - +m[1] + 1 }, (_, k) => +m[1] + k) : args.seeds.split(",").map(Number);
  if (!args.seedList.every(Number.isInteger)) throw new Error(`bad --seeds ${args.seeds}`);
  return args;
}

/** Pre-flight from Node: fusion checkpoint, and the page origin is allowed (CORS), before starting Chrome. */
async function preflight(bevUrl, origin, allowLidarOnly, lights) {
  const res = await fetch(`${bevUrl}/health`, { headers: { Origin: origin }, signal: AbortSignal.timeout(10000) });
  if (!res.ok) throw new Error(`bev-serve /health HTTP ${res.status}`);
  const health = await res.json();
  if (health.bev_disabled) throw new Error(`bev-serve has BEV disabled: ${health.bev_disabled}`);
  if (!health.has_camera && !allowLidarOnly) throw new Error(`${health.ckpt} is LiDAR-only; online BEV is front fusion only (--allow-lidar-only for A/B)`);
  if (health.has_camera && lights && (health.light?.asset_mode !== "kenney" || health.light?.crop !== 32
    || JSON.stringify(health.light?.labels) !== JSON.stringify(LIGHT_LABELS)))
    throw new Error("front fusion requires the accepted 32x32 Kenney light-head classifier (--no-lights is a stopped-signal A/B)");
  if (res.headers.get("access-control-allow-origin") !== origin)
    throw new Error(`bev-serve does not allow origin ${origin}: restart it with BEV_ALLOWED_ORIGINS=${origin}`);
  return health;
}

const args = parseArgs(process.argv.slice(2));
const origin = `http://localhost:${args.port}`;
const health = await preflight(args["bev-url"], origin, args["allow-lidar-only"], !args["no-lights"]);
const mode = health.has_camera ? "front fusion" : "LiDAR-only A/B";
console.error(`bev-serve ${args["bev-url"]}: ${health.ckpt} (${mode}) camera ${JSON.stringify(health.camera)}`);
const config = { routeHint: !args["no-route-hint"] };
if (args["max-time"]) config.maxTimeS = +args["max-time"];
if (args.out) mkdirSync(args.out, { recursive: true });

const host = await startBrowserHost({ port: +args.port, cdpPort: +args["cdp-port"], chrome: args.chrome });
console.error(`browser: ${host.version.product} (V8 ${host.version.jsVersion}); node V8 ${process.versions.v8}`);
const rows = [], summaries = [];
try {
  for (const seed of args.seedList) {
    const wall = Date.now();
    const request = { seed, type: args.type, bevUrl: args["bev-url"], label: args["bev-label"], config,
      allowLidarOnly: !!args["allow-lidar-only"], shadows: args.shadows, lights: !args["no-lights"] };
    const json = await host.evaluate(`(async () => (await import(${JSON.stringify(pageUrl("browser", "page.js"))})).runFusionEpisode(${JSON.stringify(request)}))()`);
    const { summary, log, replay } = JSON.parse(json);
    summary.wall_s = (Date.now() - wall) / 1000;
    // The authoritative replay ran in the same browser engine. Node's V8 is a different version and its
    // Math.sin/atan2/... differ in the last bit, so a Node replay of this log is expected to diverge.
    const node = await replayLog(log);
    summary.replay = { browser: replay, node: node.ok ? "ok" : node.mismatch };
    const replayCell = `browser ${replay === "ok" ? `ok (${log.ticks.length})` : `MISMATCH@${replay.tick}`}`;
    if (args.out) writeFileSync(join(args.out, `${args.type}-${seed}.log.json`), JSON.stringify(log));
    const r = summary.rig;
    console.error(`seed ${seed}: ${summary.done_reason} at ${summary.time_s.toFixed(1)} s sim, ${summary.wall_s.toFixed(0)} s wall; ` +
      `per frame ${(r.lidarMs / r.frames).toFixed(0)} ms GPU LiDAR + ${(r.cameraMs / r.frames).toFixed(0)} ms camera, ` +
      `${summary.mean_infer_ms_wall.toFixed(0)} ms bev-serve; node cross-engine replay ${node.ok ? "ok" : `diverges at tick ${node.mismatch.tick}`}`);
    summaries.push(summary);
    rows.push(tableRow(summary, replayCell));
  }
} finally {
  if (host.errors.length) console.error("browser errors/warnings (first 5):\n  " + host.errors.slice(0, 5).join("\n  "));
  await host.close();
}
if (args.out) writeFileSync(join(args.out, "summary.json"), JSON.stringify({ config, health: { ckpt: health.ckpt, camera: health.camera, light: health.light },
  browser: host.version, type: args.type, episodes: summaries }, null, 1));
console.log([`type=${args.type}  perception=bev-serve:${health.ckpt} (${mode})  lidar=GPU  camera=${health.camera ? "same-tick" : "none"}  lights=${args["no-lights"] ? "disabled" : health.light?.ckpt}  shadows=${args.shadows}  routeHint=${config.routeHint}`,
  "", ...TABLE_HEADER, ...rows].join("\n"));
