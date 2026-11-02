// BevHttpPerception wire protocol against a stub bev-serve (no GPU, no model).
import test from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { CLASS_NAME } from "../../../_audit/jev/src/sensors.js";
import { BevHttpPerception } from "../src/perception.js";

const CAMERA = { fov: 52, w: 512, h: 288, eyeHeight: 1.52, eyeForward: 0.4, eyeLeft: 0, lookAhead: 25 };

async function stubServer(health, { status = 200, reply = null } = {}) {
  const requests = [];
  const server = createServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      if (req.url.startsWith("/health")) { res.end(JSON.stringify(health)); return; }
      requests.push({ url: req.url, body: Buffer.concat(chunks) });
      res.statusCode = status;
      res.end(reply ?? Buffer.alloc(2 * 65536, 1));
    });
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  return { url: `http://127.0.0.1:${server.address().port}`, requests, close: () => new Promise((r) => server.close(r)) };
}

const fusionHealth = { ok: true, ckpt: "model/fusion-v5.pt", classes: CLASS_NAME, has_camera: true, camera: CAMERA, bev_disabled: null };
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
  ]) {
    const s = await stubServer(health);
    try { await assert.rejects(new BevHttpPerception({ url: s.url }).connect(), pattern); }
    finally { await s.close(); }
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
