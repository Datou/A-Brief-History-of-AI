// Same-camera, real-model red/amber/green test at a stop line. Requires bev-serve.
import { startBrowserHost, pageUrl } from "./src/browser-host.js";
const bevUrl = process.argv[2] || "http://127.0.0.1:8765";
const host = await startBrowserHost({ port: 5196, cdpPort: 9460 });
try {
  const checks = JSON.parse(await host.evaluate(`(async () => (await import(${JSON.stringify(pageUrl("browser", "page.js"))})).lightSelfTest(${JSON.stringify({ bevUrl })}))()`));
  for (const check of checks) console.log(`${check.ok ? "ok" : "FAIL"} ${check.name} ${check.detail || ""}`);
  if (checks.some((check) => !check.ok)) process.exitCode = 1;
} finally { await host.close(); }
