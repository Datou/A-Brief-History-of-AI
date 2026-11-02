#!/usr/bin/env node
// replay.js — re-simulate saved action logs (no BEV server needed), check every per-tick state hash,
// and print the metrics table recomputed by the CURRENT metrics code.
//
//   node replay.js out/town/town-1.log.json ...             replay in Node (logs from run.js)
//   node replay.js --browser out/fusion/town-1.log.json ...  replay in headless Chrome (logs from run-fusion.js)
//
// Bit-exact replay needs the engine that produced the log (log.meta.engine): Math.sin/atan2/exp/...
// differ in the last bit between V8 versions, and the sim amplifies that. A mismatch on a different
// engine is reported as such, not as a determinism failure. Exit code 1 if any log fails to replay.
import { readFileSync } from "node:fs";
import { replayLog, engineId } from "./src/env.js";
import { laneFixShare, tableRow, TABLE_HEADER } from "./src/report.js";

const argv = process.argv.slice(2);
const inBrowser = argv[0] === "--browser";
const files = inBrowser ? argv.slice(1) : argv;
if (!files.length) throw new Error("usage: node replay.js [--browser] <episode.log.json>...");

let host = null, engine = engineId();
if (inBrowser) {
  const { startBrowserHost } = await import("./src/browser-host.js");
  host = await startBrowserHost({ port: 5196, cdpPort: 9460 });
  engine = host.version.userAgent;
}
const { pageUrl } = await import("./src/browser-host.js");
const rows = [];
let failed = 0;
try {
  for (const file of files) {
    const text = readFileSync(file, "utf8"), log = JSON.parse(text);
    const r = host
      ? JSON.parse(await host.evaluate(`(async () => (await import(${JSON.stringify(pageUrl("browser", "page.js"))})).replayEpisode(${JSON.stringify(text)}))()`))
      : await replayLog(log);
    if (!r.ok) {
      failed++;
      const sameEngine = log.meta.engine === undefined || log.meta.engine === engine;
      console.error(`${file}: MISMATCH ${JSON.stringify(r.mismatch)} after ${r.ticks} ticks` +
        (sameEngine ? "" : ` — log was recorded on "${log.meta.engine}", replayed on "${engine}" (expected across V8 versions)`));
      continue;
    }
    rows.push(tableRow({ ...r.final, bev_lane_fix_share: laneFixShare(log) }, `ok (${r.ticks})`));
  }
} finally {
  await host?.close();
}
console.log([...TABLE_HEADER, ...rows].join("\n"));
process.exitCode = failed ? 1 : 0;
