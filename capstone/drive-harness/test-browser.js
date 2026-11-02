#!/usr/bin/env node
// test-browser.js — runs browser/page.js selfTest() in headless Chrome (GPU). No bev-serve needed.
//   npm run test:browser
import { startBrowserHost, pageUrl } from "./src/browser-host.js";

const host = await startBrowserHost({ port: 5199, cdpPort: 9463 });
let failed = 0;
try {
  console.log(`browser: ${host.version.product} (V8 ${host.version.jsVersion})`);
  const results = JSON.parse(await host.evaluate(`(async () => (await import(${JSON.stringify(pageUrl("browser", "page.js"))})).selfTest())()`));
  for (const r of results) {
    if (!r.ok) failed++;
    console.log(`${r.ok ? "ok  " : "FAIL"} ${r.name}${r.detail ? `  (${r.detail})` : ""}`);
  }
  console.log(`${results.length - failed}/${results.length} passed`);
} finally {
  if (host.errors.length) console.error("browser errors/warnings (first 5):\n  " + host.errors.slice(0, 5).join("\n  "));
  await host.close();
}
process.exitCode = failed ? 1 : 0;
