// test-png.mjs — 验证编码器与字体
import { writeFileSync } from "node:fs";
import { Canvas, encodePNG } from "./png.mjs";

const c = new Canvas(560, 150, [18, 20, 26]);
c.text(10, 10, "DRIVING ARENA BEV RENDER TEST", [235, 238, 245], 2);
c.text(10, 34, "ABCDEFGHIJKLMNOPQRSTUVWXYZ", [120, 200, 255], 1);
c.text(10, 46, "0123456789 .:-/+()[]=<>%*?", [255, 190, 120], 1);
const swatches = [
  [[46, 204, 113], "DRIVABLE"],
  [[241, 196, 15], "LANE"],
  [[231, 76, 60], "VEHICLE"],
  [[155, 89, 182], "PEDESTRIAN"],
  [[149, 165, 166], "BUILDING"],
  [[52, 73, 94], "UNKNOWN"],
];
swatches.forEach(([col, label], i) => {
  const y = 64 + i * 13;
  c.rect(10, y, 10, 9, col);
  c.text(26, y + 1, label, [220, 226, 235], 1);
});
c.line(200, 64, 540, 140, [90, 220, 160], 3);
c.border();
writeFileSync("out/test-png.png", encodePNG(c.w, c.h, c.data));
console.log("wrote out/test-png.png");