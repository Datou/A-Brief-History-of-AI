// Reproducible Kenney light-head capture through light-capture.html, on the same GPU camera as fusion.
import { spawn } from "node:child_process";
import { parseArgs } from "node:util";
import { mkdirSync, existsSync, writeFileSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { createHash } from "node:crypto";
import { startBrowserHost } from "../drive-harness/src/browser-host.js";

const { values: args } = parseArgs({ options: {
  seeds: { type: "string" }, types: { type: "string", default: "town,city" }, out: { type: "string" },
  dists: { type: "string", default: "8,10,12,16,20,24" }, offsets: { type: "string", default: "3" },
  approaches: { type: "string", default: "8" }, port: { type: "string", default: "5198" },
  "cdp-port": { type: "string", default: "9462" }, "recv-port": { type: "string", default: "8777" },
} });
if (!args.seeds || !args.out) throw new Error("usage: node capture-lights.mjs --seeds 9301-9304 --out data/lights-kenney/test");
const match = /^(\d+)-(\d+)$/.exec(args.seeds);
const seeds = match ? Array.from({ length: +match[2] - +match[1] + 1 }, (_, i) => +match[1] + i) : args.seeds.split(",").map(Number);
if (!seeds.length || !seeds.every(Number.isInteger)) throw new Error("invalid seeds");
const out = resolve(args.out);
if (existsSync(resolve(out, "index.json"))) throw new Error(`refusing to overwrite ${out}`);
mkdirSync(out, { recursive: true });
const sourcePaths = ["../../_audit/jev/light-capture.html", "../../_audit/jev/src/light-crops.js", "../../_audit/jev/src/map-prior.js", "../../_audit/jev/src/road-kit-specs.js", "../../_audit/jev/src/fusion-camera.js"];
const sourceHashes = () => Object.fromEntries(sourcePaths.map((path) => [path, createHash("sha256").update(readFileSync(path)).digest("hex")]));
const hashes = sourceHashes();
const receiver = spawn(process.execPath, ["recv-lights.mjs"], { cwd: process.cwd(),
  env: { ...process.env, LIGHT_OUT: out, LIGHT_PORT: args["recv-port"] }, stdio: ["ignore", "pipe", "pipe"] });
let host;
try {
  await new Promise((resolveReady, reject) => {
    receiver.once("error", reject); receiver.once("exit", (code) => reject(new Error(`receiver exited ${code}`)));
    receiver.stdout.on("data", (chunk) => { process.stdout.write(chunk); if (String(chunk).includes("listening")) resolveReady(); });
    receiver.stderr.on("data", (chunk) => process.stderr.write(chunk));
  });
  host = await startBrowserHost({ port: +args.port, cdpPort: +args["cdp-port"] });
  await host.send("Page.navigate", { url: `${host.origin}/light-capture.html` });
  let ready = false;
  for (let i = 0; i < 60 && !ready; i++) {
    ready = await host.evaluate("typeof window.__captureLights === 'function'").catch(() => false);
    if (!ready) await new Promise((r) => setTimeout(r, 500));
  }
  if (!ready) throw new Error("light-capture.html did not load");
  const config = { seeds, types: args.types.split(","), dists: args.dists.split(",").map(Number),
    lateralOffsets: args.offsets.split(",").map(Number), maxApproaches: +args.approaches,
    recv: `http://127.0.0.1:${args["recv-port"]}`, perColor: 1 };
  const stats = await host.evaluate(`window.__captureLights(${JSON.stringify(config)})`);
  if (JSON.stringify(sourceHashes()) !== JSON.stringify(hashes)) throw new Error("capture sources changed during the run; recapture with fixed sources");
  writeFileSync(resolve(out, "provenance.json"), JSON.stringify({ captured_at: new Date().toISOString(), config,
    browser: host.version, stats, source_sha256: hashes }, null, 2));
  console.log(JSON.stringify(stats));
} finally { await host?.close(); receiver.kill(); }
