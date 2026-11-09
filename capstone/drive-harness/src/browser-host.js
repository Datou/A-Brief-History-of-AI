// browser-host.js (Node only) — serve the harness + jev modules with Vite and drive a headless Chrome
// page over CDP. Used by run-fusion.js (live front-fusion episodes) and replay.js --browser.
//
// Chrome flags follow capstone/bev-poc/run-capture-gpu.mjs (ANGLE D3D11 = the real GPU, not SwiftShader).
// The Vite server uses configFile: false: the jev config only adds the /api Jev middleware, which
// this loop does not need. Its fs.allow is widened to this folder so /@fs/<harness>/... resolves.
import { spawn } from "node:child_process";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const HARNESS = join(dirname(fileURLToPath(import.meta.url)), "..");
export const JEV = join(HARNESS, "..", "..", "_audit", "jev");
export const DEFAULT_CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Module URL of a harness file as the page imports it. */
export const pageUrl = (...parts) => `/@fs/${join(HARNESS, ...parts).replace(/\\/g, "/")}`;

export async function startBrowserHost({ port = 5197, cdpPort = 9461, chrome = DEFAULT_CHROME, hmr = true } = {}) {
  const { createServer } = await import(pathToFileURL(join(JEV, "node_modules", "vite", "dist", "node", "index.js")).href);
  const vite = await createServer({ configFile: false, root: JEV, logLevel: "warn",
    server: { host: "localhost", port, strictPort: true, hmr, fs: { allow: [JEV, HARNESS] } } });
  await vite.listen();
  const proc = spawn(chrome, ["--headless=new", "--hide-scrollbars", "--use-angle=d3d11", "--enable-gpu-rasterization",
    "--ignore-gpu-blocklist", `--remote-debugging-port=${cdpPort}`, "--window-size=800,600", "--force-device-scale-factor=1",
    `--user-data-dir=${join(tmpdir(), `drive-harness-chrome-${cdpPort}`)}`, "--no-first-run", "--no-default-browser-check",
    "about:blank"], { stdio: "ignore" });
  const host = { origin: `http://localhost:${port}`, vite, proc, ws: null, errors: [], id: 0, pending: new Map() };
  host.close = async () => { host.ws?.close(); proc.kill(); await vite.close(); };
  try {
    let target = null;
    for (let i = 0; i < 60 && !target; i++) {
      try { target = (await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json()).find((x) => x.type === "page"); }
      catch { /* Chrome still starting */ }
      if (!target) await sleep(500);
    }
    if (!target) throw new Error(`Chrome DevTools endpoint on ${cdpPort} did not come up (${chrome})`);
    host.ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => { host.ws.addEventListener("open", resolve); host.ws.addEventListener("error", reject); });
    host.ws.addEventListener("message", (e) => {
      const m = JSON.parse(e.data);
      if (m.id && host.pending.has(m.id)) { host.pending.get(m.id)(m); host.pending.delete(m.id); return; }
      if (m.method === "Runtime.exceptionThrown") host.errors.push(m.params.exceptionDetails?.exception?.description || "exception");
      if (m.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(m.params.type))
        host.errors.push(`[console.${m.params.type}] ` + m.params.args.map((a) => a.value ?? a.description ?? "").join(" "));
    });
    host.send = (method, params = {}) => {
      const id = ++host.id;
      host.ws.send(JSON.stringify({ id, method, params }));
      return new Promise((resolve) => host.pending.set(id, resolve));
    };
    /** Evaluate an expression (awaiting promises); page exceptions become Node exceptions. */
    host.evaluate = async (expression) => {
      const r = await host.send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
      if (r.error) throw new Error(`CDP: ${r.error.message}`);
      if (r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text);
      return r.result.result.value;
    };
    await host.send("Page.enable");
    await host.send("Runtime.enable");
    await host.send("Page.navigate", { url: `${host.origin}/capture.html` });   // blank jev page: sets window.__ready
    let ready = false;
    for (let i = 0; i < 60 && !ready; i++) { ready = (await host.evaluate("window.__ready === true").catch(() => false)) === true; if (!ready) await sleep(500); }
    if (!ready) throw new Error(`${host.origin}/capture.html did not load`);
    host.version = (await host.send("Browser.getVersion")).result;
    return host;
  } catch (e) {
    await host.close();
    throw e;
  }
}
