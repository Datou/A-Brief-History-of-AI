// recv-lights.mjs — 灯色裁剪数据集的接收端（与 recv-fusion.mjs 同一套路，但只收裁剪）。
//   数据布局：data/lights/crops.bin  = count * CROP * CROP * 3 字节（RGB，行优先）
//             data/lights/index.json = [{label, seed, type, node, approach, idx, dist, diam, t, px, py}, ...]
//             data/lights/stats.json = 采集端自报的分布（采集端算，避免两边各算一份漂移）
import { createServer } from "node:http";
import { mkdirSync, writeFileSync } from "node:fs";

const PORT = Number(process.env.LIGHT_PORT || 8767);
const OUT = process.env.LIGHT_OUT || "data/lights";
mkdirSync(OUT, { recursive: true });
const chunks = [], index = [];
let crop = 0, stats = null, finished = false;

// 采集页在 localhost:5173，本服务在 127.0.0.1:8767 —— 跨源，必须显式放行（recv-fusion.mjs 同样）。
const CORS = { "access-control-allow-origin": "*", "access-control-allow-headers": "content-type", "access-control-allow-methods": "POST,OPTIONS" };
const send = (res, code, obj) => { const b = JSON.stringify(obj); res.writeHead(code, { ...CORS, "content-type": "application/json", "content-length": Buffer.byteLength(b) }); res.end(b); };

createServer((req, res) => {
  if (req.method === "OPTIONS") { res.writeHead(204, CORS); return res.end(); }
  let body = "";
  req.on("data", (c) => { body += c; });
  req.on("end", () => {
    try {
      if (req.method !== "POST") return send(res, 405, { ok: false, err: "POST only" });
      const j = body ? JSON.parse(body) : {};
      if (req.url === "/crops") {
        if (crop && j.crop !== crop) return send(res, 400, { ok: false, err: `crop 尺寸不一致 ${j.crop} != ${crop}` });
        crop = j.crop;
        const buf = Buffer.from(j.bytes, "base64");
        const expected = j.count * crop * crop * 3;
        if (buf.length !== expected) return send(res, 400, { ok: false, err: `字节数 ${buf.length} != ${expected}` });
        if (j.meta.length !== j.count) return send(res, 400, { ok: false, err: `meta ${j.meta.length} != ${j.count}` });
        chunks.push(buf);
        for (const m of j.meta) index.push(m);
        console.log(`[recv] +${j.count} 张 (seed ${j.seed}/${j.type}) 累计 ${index.length}`);
        return send(res, 200, { ok: true, total: index.length });
      }
      if (req.url === "/done") {
        stats = j.stats || null;
        const all = Buffer.concat(chunks);
        writeFileSync(`${OUT}/crops.bin`, all);
        writeFileSync(`${OUT}/index.json`, JSON.stringify({ crop, count: index.length, frames: index }, null, 0));
        writeFileSync(`${OUT}/stats.json`, JSON.stringify(stats, null, 1));
        finished = true;
        console.log(`[recv] done: ${index.length} 张, ${(all.length / 1048576).toFixed(2)} MB -> ${OUT}`);
        return send(res, 200, { ok: true, count: index.length });
      }
      send(res, 404, { ok: false, err: "unknown path" });
    } catch (e) { send(res, 500, { ok: false, err: String((e && e.message) || e) }); }
  });
}).listen(PORT, "127.0.0.1", () => console.log(`[recv] listening 127.0.0.1:${PORT} -> ${OUT}${finished ? "" : ""}`));