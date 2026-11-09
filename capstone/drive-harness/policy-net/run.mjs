import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { gzipSync } from "node:zlib";
import { startBrowserHost, pageUrl } from "../src/browser-host.js";
import { SPEC, INPUTS } from "./encode.js";

const args = { seeds: "2,3,5", type: "town", mode: "collect", out: "out/policy-net", "bev-url": "http://127.0.0.1:8765", "max-time": "240" };
for (let i = 2; i < process.argv.length; i += 2) {
  const name = process.argv[i].replace(/^--/, "");
  if ((!(name in args) && !["model", "port", "cdp-port"].includes(name)) || !process.argv[i + 1]) throw new Error(`bad option ${process.argv[i]}`);
  args[name] = process.argv[i + 1];
}
const seeds = args.seeds.split(",").map(Number);
if (!seeds.length || !seeds.every(Number.isInteger)) throw new Error("seeds must be comma-separated integers");
if (!Number.isFinite(+args["max-time"]) || +args["max-time"] <= 0) throw new Error("max-time must be finite and positive");
const out = resolve(args.out); mkdirSync(out, { recursive: true });
for (const seed of seeds) {
  try { readFileSync(join(out, `${args.type}-${seed}.meta.json`)); throw new Error(`existing episode ${seed}; choose another output`); }
  catch (e) { if (e.code !== "ENOENT") throw e; }
}
const port = +(args.port || 5197), module = pageUrl("policy-net", "browser.js");
const healthResponse = await fetch(`${args["bev-url"]}/health`, { headers: { Origin: `http://localhost:${port}` }, signal: AbortSignal.timeout(10000) });
if (!healthResponse.ok) throw new Error(`BEV health HTTP ${healthResponse.status}`);
const health = await healthResponse.json();
if (!health.has_camera || health.bev_disabled || health.light?.asset_mode !== "kenney" ||
  healthResponse.headers.get("access-control-allow-origin") !== `http://localhost:${port}`) throw new Error("fusion/light/CORS preflight failed");
const model = args.model ? JSON.parse(readFileSync(args.model, "utf8")) : null;
if (args.mode !== "collect" && !model) throw new Error("--model required for shadow/student");
if (args.mode !== "collect" && seeds.some((seed) => model.trainingSeeds?.includes(`${args.type}-${seed}`)))
  throw new Error("evaluation seeds overlap the policy training split");
const host = await startBrowserHost({ port, cdpPort: +(args["cdp-port"] || 9461), hmr: false });
const episodes = [];
try {
  if (model) await host.evaluate(`(async()=>{globalThis.__policyModel=${JSON.stringify(model)};return true})()`);
  for (const seed of seeds) {
    const request = { seed, type: args.type, mode: args.mode, bevUrl: args["bev-url"], maxTimeS: +args["max-time"] };
    const wall = performance.now();
    const job = host.evaluate(`(async()=>(await import(${JSON.stringify(module)})).episode({...${JSON.stringify(request)},model:globalThis.__policyModel}))()`);
    const timer = setInterval(async () => {
      try { console.error(JSON.stringify(await host.evaluate(`(async()=>(await import(${JSON.stringify(module)})).status())()`))); }
      catch (e) { console.error(e.message); }
    }, 20000);
    let result;
    try { result = await job; } finally { clearInterval(timer); }
    const { summary, log, ...details } = result;
    if (args.mode === "collect") {
      const buffers = []; let n = 0;
      while (true) {
        const chunk = await host.evaluate(`(async()=>(await import(${JSON.stringify(module)})).drain())()`);
        if (!chunk.count) break; buffers.push(Buffer.from(chunk.base64, "base64")); n += chunk.count;
      }
      if (n !== result.samples) throw new Error("collection row count mismatch");
      writeFileSync(join(out, `${args.type}-${seed}.f32.gz`), gzipSync(Buffer.concat(buffers)));
    }
    const meta = { seed, type: args.type, ...details, summary, spec: SPEC, inputs: INPUTS, health: { ckpt: health.ckpt, light: health.light },
      teacherRouteHint: false, engine: host.version, wallSeconds: (performance.now() - wall) / 1000 };
    writeFileSync(join(out, `${args.type}-${seed}.meta.json`), JSON.stringify(meta, null, 2));
    writeFileSync(join(out, `${args.type}-${seed}.log.json`), JSON.stringify(log));
    episodes.push(meta); console.log(JSON.stringify({ seed, mode: args.mode, samples: result.samples, replay: result.replay,
      done: summary.done_reason, distance_m: summary.distance_m, crash: summary.crash, evaluation: result.evaluation, wall: meta.wallSeconds }));
  }
  if (host.errors.length) throw new Error(host.errors.slice(0, 5).join("\n"));
} finally { await host.close(); }
writeFileSync(join(out, "summary.json"), JSON.stringify({ mode: args.mode, health, episodes }, null, 2));
