// pngstats.mjs — 解码 PNG 并给出统计，用来"看"我看不见的图
// 用途：判断截图是渲染成功的 3D 画面（颜色多样），还是卡在加载页（几乎纯色）
import { inflateSync } from "node:zlib";
import { readFileSync } from "node:fs";

export function decodePNG(path) {
  const b = readFileSync(path);
  if (b[0] !== 137 || b[1] !== 80) throw new Error("not png");
  let pos = 8, w = 0, h = 0, bitDepth = 0, colorType = 0;
  const idat = [];
  while (pos < b.length) {
    const len = b.readUInt32BE(pos);
    const type = b.toString("ascii", pos + 4, pos + 8);
    const data = b.subarray(pos + 8, pos + 8 + len);
    if (type === "IHDR") {
      w = data.readUInt32BE(0); h = data.readUInt32BE(4);
      bitDepth = data[8]; colorType = data[9];
    } else if (type === "IDAT") idat.push(data);
    else if (type === "IEND") break;
    pos += 12 + len;
  }
  if (bitDepth !== 8) throw new Error("only bit depth 8 supported, got " + bitDepth);
  const channels = colorType === 6 ? 4 : colorType === 2 ? 3 : colorType === 0 ? 1 : -1;
  if (channels < 0) throw new Error("unsupported color type " + colorType);
  const raw = inflateSync(Buffer.concat(idat));
  const stride = w * channels;
  const out = Buffer.alloc(h * stride);
  let prev = Buffer.alloc(stride);
  for (let y = 0; y < h; y++) {
    const ft = raw[y * (stride + 1)];
    const line = raw.subarray(y * (stride + 1) + 1, y * (stride + 1) + 1 + stride);
    const cur = Buffer.from(line);
    for (let x = 0; x < stride; x++) {
      const a = x >= channels ? cur[x - channels] : 0;
      const bb = prev[x];
      const c = x >= channels ? prev[x - channels] : 0;
      if (ft === 1) cur[x] = (cur[x] + a) & 255;
      else if (ft === 2) cur[x] = (cur[x] + bb) & 255;
      else if (ft === 3) cur[x] = (cur[x] + ((a + bb) >> 1)) & 255;
      else if (ft === 4) {
        const p = a + bb - c, pa = Math.abs(p - a), pb = Math.abs(p - bb), pc = Math.abs(p - c);
        cur[x] = (cur[x] + (pa <= pb && pa <= pc ? a : pb <= pc ? bb : c)) & 255;
      }
    }
    cur.copy(out, y * stride);
    prev = cur;
  }
  return { w, h, channels, data: out };
}

export function stats(path) {
  const { w, h, channels, data } = decodePNG(path);
  const counts = new Map();
  let sr = 0, sg = 0, sb = 0, n = 0;
  for (let y = 0; y < h; y += 2) {
    for (let x = 0; x < w; x += 2) {
      const i = (y * w + x) * channels;
      const r = data[i], g = data[i + 1], bb = data[i + 2];
      sr += r; sg += g; sb += bb; n++;
      const key = ((r >> 3) << 10) | ((g >> 3) << 5) | (bb >> 3);
      counts.set(key, (counts.get(key) || 0) + 1);
    }
  }
  const top = [...counts.entries()].sort((a, b) => b[1] - a[1])[0];
  return {
    size: `${w}x${h}`, channels,
    mean: [Math.round(sr / n), Math.round(sg / n), Math.round(sb / n)],
    uniqueColors: counts.size,
    topColorShare: (100 * top[1] / n).toFixed(1) + "%",
    topColor: top[0],
  };
}

if (process.argv[2]) {
  for (const p of process.argv.slice(2)) {
    const s = stats(p);
    console.log(`${p}\n  ${s.size} ch=${s.channels} mean=rgb(${s.mean.join(",")}) 不同颜色=${s.uniqueColors} 最多颜色占比=${s.topColorShare}`);
  }
}