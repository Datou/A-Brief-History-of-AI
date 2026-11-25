// recv-fusion.mjs — 接收浏览器抓取端发来的"同一 tick"帧，写成与 gen-data.mjs 完全相同的分片格式，
// 外加一个 images/ 目录存相机 JPEG。
//
// 为什么标签在接收端算而不是在浏览器里算：标签必须只有一份实现。
// 浏览器把 sim 的物体状态发过来，这里调 sensors.js 的 rasterizeLabels（与数据生成器同一份）。
import { createServer } from "node:http";
import { mkdirSync, writeFileSync, existsSync } from "node:fs";
import { resolve, sep } from "node:path";
import { rasterizeLabels, LIDAR_COMMON, LIDAR_CORE_CFG, LIDAR_WIDE_CFG, CLASS_NAME } from "../../_audit/jev/src/sensors.js";

// 传感器几何一律从 sensors.js 取，不要在接收端抄一份数字。
// 【已踩实】这里原来写死 mountAhead: 1.2 / mountHeight: 1.75，而 LIDAR_COMMON 实际是
// 0.4 / 1.52（挂点从 1.75 挪到前挡风玻璃顶部 1.52）。index.json 里写的是错误的外参，
// 下游任何人拿它把距离图像还原成点云都会整体偏 80cm / 23cm，而且完全静默。
// 教训同 MOUNT_H：加了常量不等于改完了，必须 grep 一遍字面量。
const N = 256;
const AZ = LIDAR_COMMON.azimuthSamples;
const NCH = LIDAR_CORE_CFG.channels + LIDAR_WIDE_CFG.channels;
const FRAME_BYTES = NCH * AZ * 2 + N * N + N * N;
const PORT = +(process.env.PORT || 8766);

let S = null;   // 当前分片状态

// 安全边界（原来 ACAO: * + 客户端随便给 out 目录）：浏览器里打开的任何网页都能发一个不触发预检的
// text/plain POST，让这里在磁盘任意位置建目录、写文件。现在：
//   ① 只接受本机 vite 页面的 Origin（不带 Origin 的本地脚本照常），换主机名用 RECV_ALLOWED_ORIGINS；
//   ② out 必须落在接收端工作目录之内；③ 请求体上限 RECV_MAX_BODY（默认 64MB，一帧 JSON 约 0.5MB）。
const ALLOWED_ORIGINS = new Set((process.env.RECV_ALLOWED_ORIGINS || "http://localhost:5173,http://127.0.0.1:5173").split(",").filter(Boolean));
const MAX_BODY = +(process.env.RECV_MAX_BODY || 64 * 1024 * 1024);
const ROOT = resolve(process.cwd());
const corsFor = (req) => {
  const o = req.headers.origin;
  return o && ALLOWED_ORIGINS.has(o)
    ? { "Access-Control-Allow-Origin": o, "Access-Control-Allow-Headers": "*", "Access-Control-Allow-Methods": "POST, OPTIONS", "Vary": "Origin" }
    : {};
};
const server = createServer((req, res) => {
  const CORS = corsFor(req);
  if (req.headers.origin && !ALLOWED_ORIGINS.has(req.headers.origin)) {
    console.warn(`拒绝来自 ${req.headers.origin} 的 ${req.method} ${req.url}（不在 RECV_ALLOWED_ORIGINS）`);
    res.writeHead(403, { Connection: "close" }).end(); req.destroy(); return;
  }
  if (req.method === "OPTIONS") { res.writeHead(204, CORS).end(); return; }
  if (req.method !== "POST") { res.writeHead(404, CORS).end(); return; }
  const chunks = [];
  let size = 0;
  req.on("data", (c) => {
    size += c.length;
    if (size > MAX_BODY) { res.writeHead(413, { ...CORS, Connection: "close" }).end(); req.destroy(); return; }
    chunks.push(c);
  });
  req.on("end", () => {
    if (size > MAX_BODY) return;
    let out = { ok: true };
    try {
      const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
      if (req.url.startsWith("/start")) {
        const { out: rel, seed, type, objects, lanes, meta } = body;
        const dir = resolve(ROOT, String(rel));
        if (!dir.startsWith(ROOT + sep)) throw new Error(`out 必须在接收端工作目录 ${ROOT} 之内：${rel}`);
        // 防静默覆盖：同一目录二次 /start 且已有 index 时直接报错（这个坑真踩过，代价是整类世界的数据）
        // 断点续跑（capture-reality-all.mjs）：显式要求时，已完成的分片回 skip 而不是报错
        if (existsSync(dir + "/index.json") && body.skipIfExists) { out.skip = true; out.dir = dir; S = null; }
        else {
          if (existsSync(dir + "/index.json")) throw new Error(`目录 ${dir} 已有 index.json，拒绝覆盖（请换目录或先删除）`);
          mkdirSync(dir + "/images", { recursive: true });
          S = { dir, seed, type, objects, lanes: lanes || null, meta, frames: [], bytes: [] };
          out.dir = dir;
        }
      } else if (req.url.startsWith("/frame")) {
        if (!S) throw new Error("没有 /start");
        const { t, ego, traffic, pedestrians, range, passage, image } = body;
        const rangeBuf = Buffer.from(range, "base64"), pasBuf = Buffer.from(passage, "base64");
        if (rangeBuf.length !== NCH * AZ * 2) throw new Error("距离图像长度 " + rangeBuf.length);
        if (pasBuf.length !== N * N) throw new Error("通过图长度 " + pasBuf.length);
        // 标签：与 gen-data.mjs 共用 rasterizeLabels，且只在可观测域取值。
        // lanes 由浏览器侧用 road-geometry.laneLines() 算好发过来（唯一真源）。
        const paint = rasterizeLabels({ objects: S.objects, traffic, pedestrians, player: ego },
          { n: N, cell: 0.25, half: 32, lanes: S.lanes });
        const label = Buffer.alloc(N * N);
        let obs = 0;
        for (let i = 0; i < N * N; i++) {
          if (!pasBuf[i]) continue;
          obs++; label[i] = paint[i] || 1;      // 1 = free
        }
        const idx = S.frames.length;
        const stem = String(idx).padStart(5, "0");
        const imgBuf = Buffer.from(image, "base64");
        writeFileSync(`${S.dir}/images/${stem}.jpg`, imgBuf);
        // Reality View 抓取（capture-reality.js）额外带 views：环视输入 cams[] + 轨道目标 targets[]。
        // 图片落盘，index.json 里只留文件名和相机参数；没有 views 的旧抓取行为不变。
        let extra = {};
        if (body.views) {
          const save = (list, tag) => (list || []).map((v, k) => {
            const { image: b64, ...rest } = v;
            const name = `images/${stem}_${tag}${k}.jpg`;
            writeFileSync(`${S.dir}/${name}`, Buffer.from(b64, "base64"));
            return { ...rest, img: name };
          });
          extra = { cams: save(body.views.cams, "c"), targets: save(body.views.targets, "t") };
        }
        S.bytes.push(rangeBuf, label, pasBuf);
        S.frames.push({ off: idx * FRAME_BYTES, seed: S.seed, type: S.type, t,
          ego: [+ego.x.toFixed(2), +ego.z.toFixed(2), +ego.heading.toFixed(4)],
          img: `images/${stem}.jpg`, imgBytes: imgBuf.length,
          obsPct: +(100 * obs / (N * N)).toFixed(1),
          traffic: traffic.length, pedestrians: pedestrians.length,
          motorcycles: traffic.filter((v) => v.type === "motorcycle").length, ...extra });
        out.idx = idx;
      } else if (req.url.startsWith("/done")) {
        if (!S) throw new Error("没有 /start");
        writeFileSync(S.dir + "/frames.bin", Buffer.concat(S.bytes));
        writeFileSync(S.dir + "/index.json", JSON.stringify({
          version: 2, grid: { n: N, cell: 0.25, half: 32, origin: "ego: right,ahead; row0 = ahead +32m" },
          lidar: { channels: NCH, core: LIDAR_CORE_CFG.channels, wide: LIDAR_WIDE_CFG.channels,
                   azimuths: AZ, range: LIDAR_COMMON.range,
                   mountAhead: LIDAR_COMMON.mountAhead, mountHeight: LIDAR_COMMON.mountHeight },
          camera: S.meta && S.meta.camera, classes: CLASS_NAME,
          ...(S.meta && S.meta.reality ? { reality: S.meta.reality } : {}),
          frameBytes: FRAME_BYTES, frames: S.frames }, null, 1));
        out.frames = S.frames.length; out.dir = S.dir;
        S = null;
      } else out = { ok: false, err: "unknown path" };
    } catch (e) { out = { ok: false, err: String(e && e.message || e) }; }
    res.writeHead(200, { "Content-Type": "application/json", ...CORS });
    res.end(JSON.stringify(out));
  });
});
server.listen(PORT, "127.0.0.1", () => console.log(`接收端监听 127.0.0.1:${PORT}`));