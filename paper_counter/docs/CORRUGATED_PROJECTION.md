# 波浪投影与多瓦纸板归组

这是独立于接触缝分段的实验策略。输入可以是 uint8/uint16 灰度或不透明彩色图；自动方向判断、旋正和原图坐标还原由本策略负责。处理保留原生像素尺度，不使用旧 regions 的约 225 px 窄区或周期缩放。

## 使用

在 `F:\纸张\paper_counter` 下运行，Python 使用 `pytorch` 环境：

```powershell
conda activate pytorch
python main.py --image "图片.bmp" --recipe corrugated_wave_projection_strip_v2 --output output/projection_single --full-debug
python scripts/batch_detect.py --input "F:\纸张\数据\261116瓦楞纸" --recipe corrugated_wave_projection_strip_v2 --material-map configs/corrugated_projection_261116_materials.json --output output/projection_batch
python scripts/report_projection_batch.py output/projection_batch
```

批量输出目录必须是新目录。源码、配方和输入哈希保存在 `audit/`，结果图在 `images/`。最后一个命令生成 `REVIEW.html` 与 `PROJECTION_REPORT.md`，用于逐图核对芯层归属；目录名中的张数仅供人工对照，不进入算法。

```python
from paper_counter import PaperDetector, Recipe

payload = Recipe.load("corrugated_wave_projection_strip_v2").to_dict()
payload["parameters"]["grouping"]["flute_layers_per_board"] = 2  # 每张确实为双瓦时设置
detector = PaperDetector(recipe=Recipe.from_dict(payload))
result = detector.detect("图片.bmp", output_dir="output/projection_double")
print(result.count, result.status)  # 所选完整纸板分组假设及其复核状态
print(result.core_layers)          # 芯层位置、原图多边形与观测支持
print(result.to_dict()["wave_projection"]["grouping"])
```

每个纸堆结构固定时优先指定 `flute_layers_per_board`：单瓦为 1、双瓦为 2、三瓦为 3；这里不是构成纸层总数 3/5/7。默认 `null` 表示未知结构，按 `allowed_layers` 中的 1～3 个芯层构造候选并进行序列归组。材料信息是显式先验，不从目录张数或旧算法计数推断。

同一批次不同子目录使用不同结构时，可传 `--material-map`。JSON 可直接写“相对输入目录 → 每张芯层数”，也可在 `materials` 中写该映射，并用 `excluded_directories` 指定跳过的相对目录。优先匹配最深目录，可用 `.` 指定整个输入目录；有图片未匹配时批处理会明确报错。逐图选择的材料配方、映射来源与哈希都会保存在 `audit/`。

261116 的现行材料配置包含四组：T 型单瓦、三叉正方形双瓦、十字型单瓦和长方形单瓦。选区不清晰的正方形组和十字型下的“薄厚”目录由材料配置自动跳过。早期 167 张的五组结果保留在该次批量报告中。

## 推理耗时与旋正精度

内置配方 `corrugated_wave_projection_strip_v2` 默认开启 `parameters.preparation.fast_deskew`。仅用于估计倾角的图像最长边限制为 768 像素，直线搜索步长为 0.5°。实际倾角仍根据线段端点计算。旋正从原始灰度图采样，选带、255 像素宽的投影、波浪验证和纸板归组沿用原来的尺度与阈值。

倾角的差异可能影响选带位置、框坐标、单框复核标记和计数。需要复现旧版几何结果时，在创建检测器前设置 `payload["parameters"]["preparation"]["fast_deskew"] = False`。旧版独立配方缺少该字段时也采用原来的 1400 像素、0.1° 搜索。其他检测策略沿用原设置。

连续推理时复用检测器。下面的计时包含定位、旋正、选带、投影、邻带复核和归组。图像解码、首次加载和导出单独计时。

```python
from time import perf_counter
import numpy as np
from paper_counter.preprocessing import read_image

image = read_image("图片.bmp")
detector.detect(image)  # 预热一次，detector 用上面的材料配方创建
times = []
for _ in range(10):
    start = perf_counter()
    result = detector.detect(image)
    times.append((perf_counter() - start) * 1000)
print("计数", result.count, "中位耗时（毫秒）", round(float(np.median(times)), 1))
```

批量检测多张波浪瓦楞纸时，工作进程复用本批次的源码快照。每张图独立加载对应材料配方，不复用上一张的角度或检测结果。`audit/results.json` 中的 `cli_ms` 包含该图的配方加载、读图、检测和导出，不包含工作进程初始化与外层批次校验。需要检查中间图和曲线时再加 `--full-debug`，制图和压缩会增加导出耗时。

## 已实现的处理

1. 原生灰度和单次仿射采样，记录有效像素掩膜及逆变换；轻度去噪、缓慢照明校正、主体行筛选。
2. 波浪活动与原始平纸/接触灰度双通道。切向梯度与方向权重抑制直线；限制强反光/纤维列的影响，保留原图供复核。
3. 五个重叠窗口分别投影，再稳健融合。双阈值生成活动带；薄平纸未让活动响应完全降到零时，必须同时有长平纸支持和明显活动谷，才在宽带内部再分层。合并波浪响应瓣时，检查斜坡相位相符或上下半波的横向活动互补且周期相近，并要求没有实测平纸隔断。
4. 芯层要求横向支持、交替斜坡、原灰度对比及沿波浪方向的重复性。重复性分数衡量主频邻域能量占比，默认阈值为 0.2，不等同于张数周期；纤维纹理缺少连贯起伏时会被排除。记录尺度变化，不按周期补层。
5. 相邻芯层间比较原灰度两侧凹槽，允许小范围曲率漂移，记录分界与板内连接支持。未知结构采用动态规划，保留不同张数和分组的替代方案；固定结构检查每组芯层数及强接触证据冲突。
6. 残缺芯层、固定芯层数不整除及无法归属的芯层单列，不四舍五入或补造芯层。所有波浪层和纸板框可映射到输入坐标，手动旋转与自动旋正可以组合。

## 结果语义

`result.count` 是**所选完整纸板分组假设数量**，不是经人工确认的真实总张数。`status` 为 `ok` 只表示本算法内部检查通过；`review_required` 表示归组、尺度、亮部截断或候选排除需要复核；`insufficient_evidence` 表示没有验证到可用的波浪芯层。`confidence` 是未校准的一致性分数。

`wave_projection.json` 包含可见芯层、芯层归属、替代分组、未归属芯层及条件计数范围。范围依赖已检测到的芯层及允许结构，不能保证涵盖因过曝、遮挡或低分辨率漏掉芯层后的真实总数。只看总数是否接近目录标签不能判断算法正确。

`instances.json` 的单位为 `board`，每个所选纸板包含芯层证据引用；状态 `observed` 表示有结构支持，`uncertain` 表示分组不确定。缺少原图或材料证据时不能把动态规划中的一个最优分组当成确定身份。

精简导出包含纸板框与旋正裁图的对照图、原图框坐标、芯层与归组 JSON、CSV、配方和诊断。`--full-debug` 可查看每个投影阶段：

- `prepared_input.png` 显示定位纸堆、裁剪并旋正后的原生尺度灰度图。
- `projection_source.png` 显示照明校正和轻度去噪后的梯度输入。`projection_support.png` 标记可以贡献投影的像素。
- `wave_activity.png` 显示由斜向梯度计算出的波浪活动。各窗口沿旋正图 **X 方向**逐行汇总，曲线的行位置为 **Y**。`projection_profiles.png` 同时显示窗口曲线、融合结果和平纸证据。数值存于 `projection_arrays.npz`。

条带 v2 用 `parameters.preparation.refine_stack_crop: true` 启用旋正后的二次裁剪。该选项把第一次裁出的纸堆作为旋转的采样范围，在纸堆首末有足够宽度支持的行之外保留照明校正余量，再去掉上下余白。投影仍保留原生尺度和足够的横向波浪周期。裁剪偏移计入原图坐标变换。

筛选后的 123 张样本中，试验裁剪收紧了 20 张。15 张长方形每张去掉 285～336 行余白，估计仍均为 26 张。另有两张的估计计数受旋转边角像素范围影响而变化。7 张的 [裁剪和投影过程对照](../output/corrugated_projection_preprocessing_20261117/REVIEW.html) 可分别查看上一轮与试验结果。

## 自适应窄条带

`corrugated_wave_projection_strip_v2` 在定位、旋正与收紧上下边界后，横向扫描多个候选位置，保留一条 255 像素宽且贯穿纸堆高度的原生条带。评分使用局部方向一致的斜向响应、较弱高度区段的响应、纸堆行覆盖与亮部饱和比例。入选后沿整条带宽度投影，使用与该宽度相配的平滑和波浪强度验证确认候选芯层。双瓦和三瓦归组可以在实测强板缝处重新对齐，无法成组的芯层单列。

条带宽度通过 `parameters.preparation.strip_width_px` 设定。`--full-debug` 生成 `strip_selection.png`（整块旋正图上的橙色选区）、`strip_selection.json`（候选位置与评分）以及实际送入检测的 `prepared_input.png`。`strip_selection` 中的 X 范围以选取条带前的旋正裁图为基准，最终检测框继续映射到原图坐标。

横向波浪跨度检查会剔除集中在少数列的毛边响应。合并过宽的候选带根据连续、倾斜或局部偏暗的面纸分开。对于在主条带中响应较弱的波浪，在附近条带核验其位置及重复性。两个已测芯层之间缺少局部波峰时，要求旁边至少两条候选条带在相同邻层之间观测到独立波浪，并且主条带要有连续上下边界和可测响应，才恢复并标为待核。无法核验但仍有波浪证据的区域会保留间隙，邻框在其边缘结束。

```powershell
python scripts/batch_detect.py --input "F:\纸张\数据\261116瓦楞纸" --recipe corrugated_wave_projection_strip_v2 --material-map configs/corrugated_projection_261116_materials.json --full-debug --output output/corrugated_projection_strip_test
python scripts/report_projection_batch.py output/corrugated_projection_strip_test
```

## 适用限制

若波浪完全不可见，本路线不会转而用旧算法结果代替波浪证据。极端过曝、压实、模糊和弯曲纸层仍可能造成芯层漏检或重复。板间两张平纸压紧到与板内一层平纸不可区分时，未知结构不能仅靠投影唯一归组；固定材料参数可以减少这种歧义，但不能弥补芯层漏检。

分析依据和最初 18 张诊断见 [算法分析](CORRUGATED_PROJECTION_ANALYSIS.md)。新策略须在有芯层归属标注的数据上评价后，才能确认纸板计数精度。

## 2026-11-17 本轮实现验证

按用户确认的材料映射处理 167 张，排除“薄厚”目录 18 张。167 张均成功导出，输入哈希保持不变，冻结源码与当前算法源码一致；纸板框重叠为 0，所选纸板与排除/未归属芯层构成完整且不重复的芯层归属划分。

最终状态：75 张 `insufficient_evidence`，90 张 `review_required`，2 张 `ok`。37 张的纸板假设计数与目录数字相同；这是开发批次中的名义计数对照，不是经逐层真值验证的准确率。清晰双瓦示例可见 20 个芯层归为 10 张，清晰单瓦示例可见 26 个芯层归为 26 张；这些示例不代表整批效果。

最终相关回归 56 项通过，包含固定单双三瓦、未知结构歧义、非均匀楞高、弯曲、纤维纹理排除、框非重叠、材料映射/目录排除、原图坐标和 CLI 批量冻结。先前全套 470 项通过；后续改动由相关回归覆盖。安装包重新构建并在隔离目录验证了资源加载和 API 调用。

本轮说明工程链路已完成，不能说明自动计数已稳定。当前主要限制是过曝或压实后缺少可验证波浪，以及弱层和纹理的区分；后续需结合芯层归属标注进一步优化。

结果：[全量报告](../output/corrugated_projection_v1_20261117/PROJECTION_REPORT.md)、[逐图复核](../output/corrugated_projection_v1_20261117/REVIEW.html)、[实现验证记录](../output/corrugated_projection_v1_20261117/audit/implementation_validation.json)。
