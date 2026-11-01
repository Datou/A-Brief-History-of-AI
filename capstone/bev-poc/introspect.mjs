import { Simulation } from "../../_audit/jev/src/simulation.js";
const sim = new Simulation(42, "city");
const byType = {};
for (const o of sim.world.objects) (byType[o.type] ??= []).push(o);
console.log("=== world.objects 类型统计 ===");
for (const [t, arr] of Object.entries(byType)) console.log(`  ${t}: ${arr.length}`);
console.log("\n=== 各类型样本字段与取值 ===");
for (const [t, arr] of Object.entries(byType)) {
  console.log(`  ${t}: [${Object.keys(arr[0]).join(", ")}]`);
  console.log(`     ${JSON.stringify(arr[0])}`);
}
console.log("\n=== 节点 ===");
console.log("  " + JSON.stringify(sim.world.nodes[0]));
console.log("=== 边 ===");
console.log("  " + JSON.stringify(sim.world.edges[0]));
console.log("=== 交通车 ===");
console.log("  " + JSON.stringify({ ...sim.traffic[0], route: undefined }));
console.log("=== 行人 ===");
console.log("  " + JSON.stringify(sim.pedestrians[0]));
console.log("=== route 点 ===");
console.log("  " + JSON.stringify(sim.world.route.points[0]) + "  " + JSON.stringify(sim.world.route.points[1]));
console.log("=== bounds ===");
console.log("  " + JSON.stringify(sim.world.bounds));