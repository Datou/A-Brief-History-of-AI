#!/usr/bin/env node
// run.js — LiDAR-only A/B (interim, NOT the online route): Node, box-collider LiDAR, no camera.
// The online route is front fusion: run-fusion.js. This runs the BEV baseline on N seeds and prints a metrics table.
//
//   node run.js --seeds 1-5 --type town --bev-url http://127.0.0.1:8765 --bev-label "bev10 occ=geometry"
//
// Options: --seeds a-b | a,b,c   --type town|city   --bev-url URL   --bev-label TEXT
//          --perception-every N (decision ticks per LiDAR+BEV frame, default 1 = 10 Hz)
//          --max-time S   --no-route-hint   --out DIR (summary.json + one action log per episode)
//          --replay-check (re-simulate every episode from its action log and compare state hashes)
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { DriveEnv, replayLog } from "./src/env.js";
import { BevHttpPerception } from "./src/perception.js";
import { BevBaselinePolicy } from "./src/policy-bev-baseline.js";
import { runEpisode } from "./src/runner.js";
import { laneFixShare, tableRow, TABLE_HEADER } from "./src/report.js";

function parseArgs(argv) {
  const args = { seeds: "1-3", type: "town", "bev-url": "http://127.0.0.1:8765", "bev-label": "", "perception-every": "1" };
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i].replace(/^--/, "");
    if (["no-route-hint", "replay-check"].includes(key)) args[key] = true;
    else if (argv[i].startsWith("--") && i + 1 < argv.length) args[key] = argv[++i];
    else throw new Error(`unknown argument ${argv[i]}`);
  }
  const m = /^(\d+)-(\d+)$/.exec(args.seeds);
  args.seedList = m ? Array.from({ length: +m[2] - +m[1] + 1 }, (_, k) => +m[1] + k) : args.seeds.split(",").map(Number);
  if (!args.seedList.every(Number.isInteger)) throw new Error(`bad --seeds ${args.seeds}`);
  return args;
}

const args = parseArgs(process.argv.slice(2));
const perception = new BevHttpPerception({ url: args["bev-url"], label: args["bev-label"] });
const health = await perception.connect();
// This Node path has no camera: it can only drive a LiDAR-only checkpoint (interim A/B). Front fusion = run-fusion.js.
if (perception.fusion) throw new Error(`${health.ckpt} is a front-fusion checkpoint; run.js has no camera. Use run-fusion.js.`);
console.error(`bev-serve ${args["bev-url"]}: ${health.ckpt} on ${health.dev}, source tag "${perception.source}"`);
const config = { perceptionEvery: +args["perception-every"], routeHint: !args["no-route-hint"] };
if (args["max-time"]) config.maxTimeS = +args["max-time"];
if (args.out) mkdirSync(args.out, { recursive: true });

const rows = [], summaries = [];
for (const seed of args.seedList) {
  const env = new DriveEnv({ perception, ...config });
  const wall = Date.now();
  const { summary, log } = await runEpisode(env, new BevBaselinePolicy(), seed, args.type);
  // Share of decisions where the BEV lane-line fit passed; the accepted residual can be zero.
  summary.bev_lane_fix_share = laneFixShare(log);
  summary.wall_s = (Date.now() - wall) / 1000;
  let replay = "not run";
  if (args["replay-check"]) {
    const r = await replayLog(JSON.parse(JSON.stringify(log)));   // via JSON: the on-disk form must replay too
    replay = r.ok ? `ok (${r.ticks})` : `MISMATCH at tick ${r.mismatch.tick}`;
    summary.replay = r.ok ? "ok" : r.mismatch;
  }
  if (args.out) writeFileSync(join(args.out, `${args.type}-${seed}.log.json`), JSON.stringify(log));
  console.error(`seed ${seed}: ${summary.done_reason} at ${summary.time_s.toFixed(1)} s sim, ${summary.wall_s.toFixed(0)} s wall`);
  summaries.push(summary);
  rows.push(tableRow(summary, replay));
}
if (args.out) writeFileSync(join(args.out, "summary.json"), JSON.stringify({ config, perception: perception.source, type: args.type, episodes: summaries }, null, 1));
console.log([`type=${args.type}  perception=${perception.source}  perceptionEvery=${config.perceptionEvery}  routeHint=${config.routeHint}`, "", ...TABLE_HEADER, ...rows].join("\n"));
