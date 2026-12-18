# 已否决的短半径侧视试验（r=9m / focal=300）：仅第1帧无遮挡，第2帧被灯杆遮挡37%

2026-12-18 更正　[修改前后 2×2 对照](clear-yaw90-before-after.jpg) · [truth+ego 帧25](tr-10207-city-f24/truth-with-ego-00025.png) · [truth+ego 帧28（问题帧）](tr-10207-city-f24/truth-with-ego-00028.png) · [冻结高斯+自车帧25](eval/tr-10207-city-f24/original-with-ego-00025.png)

**结论先说：这个尝试被否决，不能作为无遮挡的替代视角，`clearance_orbit_camera` 已从 `fsd_views.py` 删除。** 前面的 2×2 对照只看了 frame25；补做 `ego-full` 全轮廓审计后发现：

- city f24 yaw+90，r=17.74 m 原机位：frame25 被建筑遮 **14.7%**，frame28 只遮0.25%（建筑移开）。
- 晚四改用 r=9 m / focal300：frame25 遮挡仅0.15%（通过），但 **frame28 被一根路灯杆遮37.0%**（见 [帧28 truth](tr-10207-city-f24/truth-with-ego-00028.png)）；因此不合格。
- r=8 m 与 r=7.5 m 只做单帧预览，没有完成两帧全轮廓验证，也不能声称可用。
- 之前的 `clear-yaw90-before-after.jpg` 只有第一帧，是误导性的“成功”对照；保留作失败记录，不能作为通过的证据。

**正确口径**：不再找某一个半径“看起来不挡”的替代机位；改为对每个候选机位/时刻做**全轮廓遮挡审计**：`render_ego_probe.mjs` 只渲染自车网格得到 `ego-full` 完整剪影，`truth-with-ego`−`truth` 得到实际可见自车，`occluded=1-|可见∩完整|/|完整|`；阈值≤1%才算清洁。城市 f24 yaw+90（原半径）和该 r9 试验都被剔除。审计结果、清洁帧数和修正后的冻结高斯基线见 [reality-orbit-20261217/REPORT.md](../reality-orbit-20261217/REPORT.md) 第7节与 [occlusion.json](../reality-orbit-20261217/occlusion.json)（72非零帧中57清洁）。

相关文件：本轮新增/删除的代码改动在 `capstone/reality-view/unified/fsd_views.py`（删除 clearance trial）、`evaluation/render_ego_probe.mjs`、`evaluation/orbit_visibility_audit.py`。本目录的渲染数据只保留为失败审计，不进入训练或验收口径。图中自车仍是已知资产合成，仅用于显示；指标按无自车 truth。
