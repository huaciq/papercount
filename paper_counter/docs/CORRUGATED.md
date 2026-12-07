# 瓦楞纸框检测

另有独立实验路线 `corrugated_wave_projection_v1`，从波浪芯层投影出发进行单/双/三瓦纸板归组。
它不调用下面的接触缝分段算法，使用说明见 [波浪投影与归组](CORRUGATED_PROJECTION.md)，设计分析见 [算法分析](CORRUGATED_PROJECTION_ANALYSIS.md)。

当前研究版使用 `PaperDetector(recipe="corrugated_side_v2")` 或命令行 `--recipe corrugated_side_v2`。
迁移基线 `corrugated_side_v1` 和旧 `preset="corrugated"` 仍可用于对照。
瓦楞纸策略独立管理准备、分段与验证，数值算法保持原行为；旧配置与预设仍兼容。见 [流水线说明](PIPELINES.md)。

瓦楞纸使用 `configs/corrugated.yaml` 或 `PaperDetector(preset="corrugated")`。
它属于 `regions`，不是第三套算法。`region_material: generic` 使用通用分段流程；
`region_material: corrugated` 使用瓦楞纸的实测横向缝隙分段。

```powershell
conda activate pytorch
python scripts/batch_detect.py --input "F:\纸张\数据\261112瓦楞纸" --config configs/corrugated.yaml
python scripts/batch_detect.py --input "F:\纸张\数据\261112瓦楞纸" --recipe corrugated_side_v2
```

自动几何先通过亮度双群体提取纸堆主体，排除远离主体的孤立亮夹具；邻近较暗纸层必须有灰度边缘证据才能扩展 ROI。
窄区选择后，通过最终仿射矩阵直接采样原图，并保留到输入坐标的逆变换。

瓦楞分段保留每列的原始灰度。只有存在左右纸身支撑的实测灰度凹槽才能成为切分候选。
开放空腔较多时，横穿空腔的亮色瓦楞筋会否决内部切线；模糊、压实的接触缝允许使用较弱的实测灰度对比。
厚度先验只比较已经检测到的缝隙，无法生成等距切点，也没有强制最大框高。
没有新缝隙的宽纸身保留为一个待复核框，记录在 `unresolved_contact_regions`，可能仍包含多张相贴纸。

实测全暗间隔保留为空，不计作纸身。完整重复结构外侧、仅含单个亮带且远薄于主体的残片，
记录到 `excluded_partial_edges` 后不计入完整纸身。内部薄层不会仅凭厚度被删除。

`debug_info.region_detection.thickness_postprocess` 记录：

- `observed_seams`：横向灰度、列覆盖、空腔筋证据、背景间隔；
- `selected_seams` / `rejected_seams`：实际采用及舍弃的候选；
- `excluded_partial_edges` / `background_intervals_excluded`：外侧残片与空背景；
- `unresolved_contact_regions`：缺少进一步缝隙证据的宽纸身。

规则没有使用图片编号、人工张数或本批图片的预期计数。缺少逐层真值时，只能检查框位置、
背景误检和切分证据，不能把计数变化当作准确率提升。

## v2：强实测缝隙与非均匀厚度

第一轮材料算法优化调整了分段目标函数。原实现对保留边界收取代价，却不显式计算舍弃强实测缝隙的损失；
厚度排序可能因此跳过清楚的横向灰缝，转而选择更接近等厚位置的弱纹理。
v2 增加了舍弃强缝隙的代价，让原始灰度证据可以抵消小幅厚度变化。

强缝隙同时要求较高的逐列支持、足够的相对灰度凹槽深度和较少的亮筋跨越。
它是软约束，不要求强缝全部成为切线；内部多层结构和宽空背景仍由整段序列共同判定。
新增代价默认与原有最小保留边界代价相同，避免把所有内部暗纹都变成独立纸身。

候选生成、空腔亮筋否决、ROI 和外侧薄残片规则沿用 v1，切线位置只能来自同一批实测候选。
没有采用直接放宽弱缝候选的实验方案：该方案在过曝纸面上产生了额外误切。

v2 配方新增 `parameters.segmentation`，包含舍弃强缝隙的代价、支持覆盖、亮筋比例及相对凹槽深度条件。
将 `strong_seam_skip_cost` 设为 0 可用于消融对照；旧平铺配置仍选择 v1，需用新配方显式选择 v2。
审计中的 `thickness_postprocess.boundary_selection` 保存每条候选的原始支持、舍弃代价、是否被选中及未选中的强候选。

本轮基线、离线实验、测试和全量结果在 `output/corrugated_body_v2_20261116/`。
完整测试 450 项通过；60 张全部导出，6 张计数变化、14 张边界变化，46 张检测图字节一致。
17、22 图由 25 变为 26，18 图保持 26；27、47、55 图的既有处理保持不变。
这些是行为和证据核对，尚不能作为准确率评价。仍有 15 张图带宽纸身待复核标记，详见该目录的 `REPORT.md` 与 `REVIEW.html`。
开放空腔、压实、过曝和模糊样本需要分别复核；v2 不保证恢复没有可见接触缝的纸张。
