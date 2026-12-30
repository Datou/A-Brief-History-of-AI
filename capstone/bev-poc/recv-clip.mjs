// recv-clip.mjs — 接收 capture-reality.js 的片段日志（captureClips），写成"真车原始日志"格式：
//   <clip>/index.json        标定、雷达参数、每帧时间戳 + CAN（车速、横摆角速度）
//   <clip>/ranges.bin        每帧一张 128x1024 uint16 距离图像（0 = 无回波），按帧顺序拼接
//   <clip>/images/<idx>_c<k>.jpg   6 路环视
//   <clip>/_audit_labels.json      仅 audit 片段：仿真物体框与自车真值，只给自动标注验收用，训练代码不读
//
// 与 recv-fusion.mjs 的区别：这里**不**做 rasterizeLabels，不写任何真值标签；日志里只有车上传感器能产生的东西。
// 安全边界照搬 recv-fusion.mjs：只认本机 vite Origin、out 必须在工作目录内、请求体上限。
import { createServer } from "node:http";
import { mkdirSync, writeFileSync, existsSync, openSync, writeSync, closeSync } from "node:fs";
import { resolve, sep } from "node:path";

const NCH = 128, AZ = 1024, RANGE_BYTES = NCH * AZ * 2;
const PORT = +(process.env.PORT || 8766);
const ALLOWED_ORIGINS = new Set((process.env.RECV_ALLOWED_ORIGINS || "http://localhost:5173,http://127.0.0.1:5173").split(",").filter(Boolean));
const MAX_BODY = +(process.env.RECV_MAX_BODY || 64 * 1024 * 1024);
const ROOT = resolve(process.cwd());

let S = null;
const corsFor = (req) => {
  const o = req.headers.origin;
  return o && ALLOWED_ORIGINS.has(o)
    ? { "Access-Control-Allow-Origin": o, "Access-Control-Allow-Headers": "*", "Access-Control-Allow-Methods": "POST, OPTIONS", "Vary": "Origin" }
    : {};
};

function handle(url, body) {
  if (url.startsWith("/start")) {
    const dir = resolve(ROOT, String(body.out));
    if (!dir.startsWith(ROOT + sep)) throw new Error(`out 必须在接收端工作目录 ${ROOT} 之内：${body.out}`);
    if (existsSync(dir + "/index.json")) {
      if (body.skipIfExists) return { skip: true, dir };
      throw new Error(`目录 ${dir} 已有 index.json，拒绝覆盖`);
    }
    if (S && S.fd != null) closeSync(S.fd);
    mkdirSync(dir + "/images", { recursive: true });
    // 半截片段（上次中断）：ranges.bin 用 "w" 重新打开即截断，图片按帧号覆盖
    S = { dir, meta: body.meta, audit: !!body.audit, coverage: body.coverage, coverageFrames: [], frames: [], auditFrames: [], gtViews: [], fd: openSync(dir + "/ranges.bin", "w") };
    return { dir };
  }
  if (!S) throw new Error("没有 /start");
  if (url.startsWith("/frame")) {
    if (S.coverage && !body.coverage) throw new Error("coverage frame missing");
    const rangeBuf = Buffer.from(body.range, "base64");
    if (rangeBuf.length !== RANGE_BYTES) throw new Error("距离图像长度 " + rangeBuf.length);
    const idx = S.frames.length, stem = String(idx).padStart(5, "0");
    writeSync(S.fd, rangeBuf);
    const imgs = body.cams.map((b64, k) => {
      const name = `images/${stem}_c${k}.jpg`;
      writeFileSync(`${S.dir}/${name}`, Buffer.from(b64, "base64"));
      return name;
    });
    S.frames.push({ t: body.t, can: body.can, imgs });
    if (S.coverage) {
      S.coverageFrames.push({ idx, t: body.t, ...body.coverage });
    }
    // GT 验收视角（产品视角 + 拖动范围抽样）：只有 audit 片段才写，训练代码不读
    if (body.gt && body.gt.length) {
      mkdirSync(S.dir + "/_gt", { recursive: true });
      body.gt.forEach((g, k) => {
        const name = `_gt/${String(idx).padStart(5, "0")}_${k}.jpg`;
        writeFileSync(`${S.dir}/${name}`, Buffer.from(g.image, "base64"));
        S.gtViews.push({ frame: idx, k, az: g.az, el: g.el, dist: g.dist, lookAhead: g.lookAhead, lookH: g.lookH, fov: g.fov, tag: g.tag ?? null, w: g.w, h: g.h, img: name });
      });
    }
    if (S.audit && body.audit) S.auditFrames.push({ idx, t: body.t, ...body.audit });
    return { idx };
  }
  if (url.startsWith("/done")) {
    closeSync(S.fd); S.fd = null;
    if (S.coverage) writeFileSync(S.dir + "/_coverage.json", JSON.stringify({
      version: 1, note: "Acquisition inventory only; simulator identities/poses forbidden as training inputs or supervision.",
      catalog: S.coverage, frames: S.coverageFrames }));
    if (S.audit) writeFileSync(S.dir + "/_audit_labels.json", JSON.stringify({
      note: "仿真真值，仅用于自动标注验收（相当于人工标注验证集）。训练与教师重建代码禁止读取。",
      frames: S.auditFrames }));
    if (S.gtViews.length) writeFileSync(S.dir + "/_gt.json", JSON.stringify({
      note: "GT 验收视角：仿真在同一相机位姿下的渲染。只给验收/诊断用，禁止进训练。",
      views: S.gtViews }));
    writeFileSync(S.dir + "/index.json", JSON.stringify({
      version: 1, kind: "clip", ...S.meta, crashed: body.crashed || null,
      rangeBytes: RANGE_BYTES, frames: S.frames }, null, 1));
    const out = { frames: S.frames.length, dir: S.dir };
    S = null;
    return out;
  }
  throw new Error("unknown path");
}

createServer((req, res) => {
  const CORS = corsFor(req);
  if (req.headers.origin && !ALLOWED_ORIGINS.has(req.headers.origin)) { res.writeHead(403, { Connection: "close" }).end(); req.destroy(); return; }
  if (req.method === "OPTIONS") { res.writeHead(204, CORS).end(); return; }
  if (req.method !== "POST") { res.writeHead(404, CORS).end(); return; }
  const chunks = []; let size = 0;
  req.on("data", (c) => {
    size += c.length;
    if (size > MAX_BODY) { res.writeHead(413, { ...CORS, Connection: "close" }).end(); req.destroy(); return; }
    chunks.push(c);
  });
  req.on("end", () => {
    if (size > MAX_BODY) return;
    let out;
    try { out = { ok: true, ...handle(req.url, JSON.parse(Buffer.concat(chunks).toString("utf8"))) }; }
    catch (e) { out = { ok: false, err: String(e && e.message || e) }; }
    res.writeHead(200, { "Content-Type": "application/json", ...CORS });
    res.end(JSON.stringify(out));
  });
}).listen(PORT, "127.0.0.1", () => console.log(`片段接收端监听 127.0.0.1:${PORT}，根目录 ${ROOT}`));
