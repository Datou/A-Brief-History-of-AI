// BevHttpPerception wire protocol against a stub bev-serve (no GPU, no model).
import test from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { CLASS_NAME } from "../../../_audit/jev/src/sensors.js";
import { BevHttpPerception } from "../src/perception.js";

const CAMERA = { fov: 52, w: 512, h: 288, eyeHeight: 1.52, eyeForward: 0.4, eyeLeft: 0, lookAhead: 25 };

async function stubServer(health, { status = 200, reply = null, lightReply = null, waitForLight = false } = {}) {
  const requests = [];
  let heldBev = null, receivedLight = false;
  const server = createServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      if (req.url.startsWith("/health")) { res.end(JSON.stringify(health)); return; }
      requests.push({ url: req.url, body: Buffer.concat(chunks) });
      if (req.url.startsWith("/light")) {
        receivedLight = true;
        const n = Number(new URL(req.url, "http://localhost").searchParams.get("n"));
        const rows = lightReply ?? Array.from({ length: n }, () => [0.001, 0.001, 0.998]).flat();
        res.end(Buffer.from(new Float32Array(rows).buffer));
        if (heldBev) { heldBev.end(reply ?? Buffer.alloc(2 * 65536, 1)); heldBev = null; }
        return;
      }
      if (waitForLight && !receivedLight) { heldBev = res; return; }
      res.statusCode = status;
      res.end(reply ?? Buffer.alloc(2 * 65536, 1));
    });
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  return { url: `http://127.0.0.1:${server.address().port}`, requests, close: () => new Promise((r) => server.close(r)) };
}

const fusionHealth = { ok: true, ckpt: "model/fusion-v5.pt", classes: CLASS_NAME, has_camera: true, camera: CAMERA, bev_disabled: null,
  light: { ckpt: "model/light_head_kenney.pt", labels: ["red", "amber", "green"], crop: 32, asset_mode: "kenney" } };
const lidarHealth = { ok: true, ckpt: "model/bev10.pt", classes: CLASS_NAME, has_camera: false, camera: null, bev_disabled: null };
const range = () => { const r = new Uint16Array(128 * 1024); for (let i = 0; i < r.length; i++) r[i] = (i * 7919) & 0xffff; return r; };

test("fusion checkpoint: body = range bytes + JPEG bytes, sample times in the query", async () => {
  const s = await stubServer(fusionHealth);
  try {
    const p = new BevHttpPerception({ url: s.url });
    await p.connect();
    assert.equal(p.fusion, true);
    assert.deepEqual(p.camera, CAMERA);
    assert.match(p.source, /front-fusion/);
    const r = range(), jpeg = new Uint8Array([0xff, 0xd8, 1, 2, 3, 0xff, 0xd9]);
    const out = await p.perceive({ range: r, jpeg, t_ms: 5775, ct_ms: 5775 });
    assert.equal(out.semantic.length, 65536);
    assert.equal(s.requests.length, 1);
    assert.equal(s.requests[0].url, "/bev2?pas=0&t=5775&ct=5775");
    const expected = Buffer.concat([Buffer.from(r.buffer), Buffer.from(jpeg)]);
    assert.ok(s.requests[0].body.equals(expected), "body must be the little-endian range image followed by the JPEG");
  } finally { await s.close(); }
});

test("fusion checkpoint: a frame without a JPEG is refused before anything is sent", async () => {
  const s = await stubServer(fusionHealth);
  try {
    const p = new BevHttpPerception({ url: s.url });
    await p.connect();
    await assert.rejects(p.perceive({ range: range() }), /same-tick camera JPEG/);
    assert.equal(s.requests.length, 0);
  } finally { await s.close(); }
});

test("LiDAR-only checkpoint (A/B): range only, no sample-time query", async () => {
  const s = await stubServer(lidarHealth);
  try {
    const p = new BevHttpPerception({ url: s.url, label: "ab" });
    await p.connect();
    assert.equal(p.fusion, false);
    assert.match(p.source, /lidar-only\[ab\]/);
    const r = range();
    await p.perceive({ range: r });
    assert.equal(s.requests[0].url, "/bev2?pas=0");
    assert.ok(s.requests[0].body.equals(Buffer.from(r.buffer)));
  } finally { await s.close(); }
});

test("connect() fails loudly: BEV disabled, class table drift, fusion without camera meta", async () => {
  for (const [health, pattern] of [
    [{ ...lidarHealth, bev_disabled: "pure LiDAR ckpt" }, /BEV disabled/],
    [{ ...fusionHealth, classes: CLASS_NAME.slice(0, 9) }, /class table/],
    [{ ...fusionHealth, camera: null }, /no camera meta/],
    [{ ...fusionHealth, light: { err: "missing" } }, /requires a \/light classifier/],
    [{ ...fusionHealth, light: { ...fusionHealth.light, asset_mode: "legacy" } }, /Kenney light-head/],
    [{ ...fusionHealth, light: { ...fusionHealth.light, crop: 24 } }, /32x32 Kenney/],
  ]) {
    const s = await stubServer(health);
    try { await assert.rejects(new BevHttpPerception({ url: s.url }).connect(), pattern); }
    finally { await s.close(); }
  }
});

test("light-head wire bytes are RGB crops; preserve sensed confidence and require all heads to agree on green", async () => {
  for (const [rows, color] of [
    [[0.001, 0.001, 0.998, 0.002, 0.002, 0.996], "green"],
    [[0.001, 0.001, 0.998, 0.999, 0.0005, 0.0005], "red"],
    [[0.001, 0.001, 0.998, 0.001, 0.998, 0.001], "amber"],
    // A sensed 98% green is displayed as green, but cannot pass the planner's
    // unchanged 98.5% release gate (covered in policy.test.js).
    [[0.001, 0.001, 0.998, 0.01, 0.01, 0.98], "green"],
  ]) {
    const s = await stubServer(fusionHealth, { lightReply: rows });
    try {
      const p = new BevHttpPerception({ url: s.url }); await p.connect();
      const rgb = new Uint8Array(2 * 32 * 32 * 3).map((_, i) => i % 251);
      const result = await p.perceive({ range: range(), jpeg: new Uint8Array([1]), light: { target_key: "j1:0", rgb, count: 2 } });
      assert.equal(result.light.color, color);
      assert.equal(result.light.target_key, "j1:0");
      if (color === "green") assert(Math.abs(result.light.confidence - Math.min(rows[2], rows[5])) < 1e-6);
      // Head requests are concurrent; arrival order is not part of the protocol.
      const request = s.requests.find((r) => r.url === "/light?n=2");
      assert(request); assert.ok(request.body.equals(Buffer.from(rgb)));
    } finally { await s.close(); }
  }
});

test("light request starts before BEV completes, without changing either input frame", async () => {
  const s = await stubServer(fusionHealth, { waitForLight: true });
  try {
    const p = new BevHttpPerception({ url: s.url, timeoutMs: 1000 }); await p.connect();
    const out = await p.perceive({ range: range(), jpeg: new Uint8Array([1]),
      light: { target_key: "same-frame", count: 1, rgb: new Uint8Array(3072) } });
    assert.equal(out.light.color, "green"); assert.equal(out.semantic.length, 65536);
    assert.equal(s.requests.length, 2);
  } finally { await s.close(); }
});

test("missing ROI never reuses green, and malformed crops/probabilities are refused", async () => {
  const s = await stubServer(fusionHealth);
  try {
    const p = new BevHttpPerception({ url: s.url }); await p.connect();
    const frame = { target_key: "current", rgb: new Uint8Array(32 * 32 * 3), count: 1 };
    assert.equal((await p.perceiveLight(frame)).color, "green");
    assert.equal((await p.perceiveLight({ target_key: "next", count: 0 })).color, "unknown");
    assert.equal(s.requests.length, 1);
    await assert.rejects(p.perceiveLight({ ...frame, rgb: new Uint8Array(1) }), /bad light-head/);
  } finally { await s.close(); }
  for (const rows of [[NaN, 0, 1], [0, -1, 2], [0, 0, 0], [1, 0]]) {
    const bad = await stubServer(fusionHealth, { lightReply: rows });
    try {
      const p = new BevHttpPerception({ url: bad.url }); await p.connect();
      await assert.rejects(p.perceiveLight({ target_key: "j", count: 1, rgb: new Uint8Array(3072) }), /probabilit/);
    } finally { await bad.close(); }
  }
});

test("server rejection (e.g. 422 camera/LiDAR skew) and wrong response size are errors, not stale BEV", async () => {
  let s = await stubServer(fusionHealth, { status: 422, reply: "skew 100 ms" });
  try {
    const p = new BevHttpPerception({ url: s.url });
    await p.connect();
    await assert.rejects(p.perceive({ range: range(), jpeg: new Uint8Array([1]), t_ms: 0, ct_ms: 100 }), /HTTP 422: skew 100 ms/);
  } finally { await s.close(); }
  s = await stubServer(fusionHealth, { reply: Buffer.alloc(65536) });
  try {
    const p = new BevHttpPerception({ url: s.url });
    await p.connect();
    await assert.rejects(p.perceive({ range: range(), jpeg: new Uint8Array([1]) }), /65536 bytes, expected 131072/);
  } finally { await s.close(); }
});

test("perceive() before connect() and malformed range images are rejected", async () => {
  const p = new BevHttpPerception({ url: "http://127.0.0.1:1" });
  await assert.rejects(p.perceive({ range: range() }), /before connect/);
  p.source = "x";
  await assert.rejects(p.perceive({ range: new Uint16Array(10) }), /128x1024/);
  await assert.rejects(p.perceive(new Uint16Array(128 * 1024)), /128x1024/);   // old call style: bare array
});
