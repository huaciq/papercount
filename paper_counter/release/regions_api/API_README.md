# 通用框检测 Python API

把 `paper_regions_counter_api_0.6.1.zip` 整包交给使用者即可。包内有 wheel、源码、调用示例和 wheel 的 SHA256 校验值。接口使用 `regions_generic_v1`，每次只处理当前帧，不缓存历史张数。

0.6.1 修正了亮纸边被重复计数的问题。检测到疑似纸缝时，会检查锐化前同一位置的灰度，并根据实际纸身宽度判断窄边旁的弱反光。局部可见的真实纸缝仍可用于拆分粘连。调用方式和返回字段不变。

**上位机升级注意事项**　请读取 `result.usable_count`，返回 `None` 时丢弃本帧并提示重拍。原有 `result.count` 仍是整数框数。严重过曝时没有可用的框，`count` 为 0，不能据此判断纸垛为空。旧代码也可以先判断 `result.status == "insufficient_evidence"`，跳过这类帧。

默认配方遇到黑底、亮纸边、层间距约 5 至 13 像素的狭长相机画面时，会尝试在原始分辨率上沿纸边多处取样，跟踪各层局部倾斜，并沿整个计数方向查找分离的端纸。纸缝在中部消失时，结合两侧缝隙和纸身宽度判断是否拆分。输出仍为中心条带的框和轮廓。宽幅图像、证据不充分的画面以及指定结构、采样宽度或目标间距的非默认设置沿用通用条带流程。

通过 `result.to_dict()["geometry_preprocessing"].get("geometry_method")` 查看所用方法。`native_station_alignment` 表示启用了上述原始分辨率处理。密集或偏暗的纸边会根据局部纸身宽度、亮纹偏移和纸缝在多处的可见程度判断粘连。两个推断框均标记 `thickness_inferred=True`，在结果图上以橙色绘制。可用 `sum(b["thickness_inferred"] for b in result.boxes)` 查看涉及推断的框数。

若 `warnings` 提示检查纸垛末端，请确认两端都有留白且最暗的边缘也有照明。大面积饱和且局部明暗起伏消失时，默认狭长图像流程返回 `insufficient_evidence`。局部遮挡或轻度反光仍可能影响张数，请对照原图核验。

## 安装

使用 Python 3.9 或更高版本，在解压目录运行以下命令。Linux 或 macOS 上可用 `./` 替换命令中的 `.\`。

```powershell
python -m pip install --upgrade .\paper_regions_counter-0.6.1-py3-none-any.whl
```

依赖包括 NumPy、OpenCV 4.x、SciPy、Matplotlib 和 PyYAML。已有依赖时可用 `--no-deps` 安装 wheel。接口不依赖 PyQt、PyTorch 或模型文件。

## 接收相机帧

可以在相机工作线程中创建并复用一个 `RegionsDetector`。每次拿到一张原始图像，调用 `detect`，从本次返回值读取张数、状态和框。帧调度、确认张数和显示策略由上位机处理。

```python
from paper_regions_counter import RegionsDetector

counter = RegionsDetector()

# 每帧调用。frame 是相机 SDK 提供的 NumPy 图像。
result = counter.detect(frame)
if result.usable_count is None:
    print("本帧无法计数，请检查曝光并重拍", result.warnings)
else:
    print(result.usable_count, result.status)
    # 在当前帧上，可按 input_outline 绘制贴合纸边的轮廓。
    boxes = result.boxes
```

从 0.3.0 的 `RegionsStreamDetector` 迁移时，改用上面的 `RegionsDetector.detect(frame)`，读取 `result.usable_count` 和 `result.boxes`。

## 单帧调用

```python
from paper_regions_counter import detect_regions

result = detect_regions("纸张.bmp")
print(result.usable_count, result.status)
for box in result.boxes:
    print(box["number"], box.get("input_outline", box["input_polygon"]))
```

批量调用可复用同一个检测器。输入支持文件路径、`pathlib.Path` 或非空 NumPy 数组。数组可以是 `uint8` 或 `uint16` 灰度、OpenCV BGR 或不透明 BGRA。RGB 图像请先转换为 BGR，透明图像请先合成背景。

```python
from pathlib import Path
from paper_regions_counter import RegionsDetector

detector = RegionsDetector()
for path in Path("样图").glob("*.bmp"):
    result = detector.detect(path)
    print(path.name, result.usable_count, result.status)

# frame 是相机或 OpenCV 提供的图像数组
# result = detector.detect(frame, orientation="keep")
```

| 参数 | 用法 |
|---|---|
| `orientation` | 默认 `"auto"` 自动判断横竖方向。`"keep"` 保持输入方向，`"ccw90"` 固定逆时针转 90°。条带内的小角度矫正由配方控制。 |
| `output_dir` | 传入目录后生成 `result_overlay.png`、框坐标 JSON/CSV 和诊断数据。默认只返回内存结果。批量时每张图使用独立目录。 |
| `recipe` | 可选通用框检测配方 YAML 路径。默认使用包内的 `regions_generic_v1.yaml`。 |

## 返回值

| 字段 | 含义 |
|---|---|
| `usable_count` | 建议上位机读取此属性。证据不足时为 `None`，其余情况与 `count` 相同。仍需按 `status` 和 `warnings` 处理待复核结果。 |
| `count` | 检测到的可见结构数，与 `len(result.boxes)` 一致。使用原有 JSON 接口时应同时读取 `status`。 |
| `boxes` | 检测框。默认三条带模式的 `input_outline` 是沿局部纸边采样的原图轮廓，可直接闭合绘制。`input_polygon` 是检测矩形映回原图的四角，`input_xyxy` 是该四边形的外接矩形。`detection_outline` 对应取样条带。 |
| `status`、`warnings` | 检测状态和复核提示。遇到 `review_required` 时可用原图框或结果图检查。 |
| `confidence`、`period` | 未校准的一致性分数，以及检测图中的估计层间距。间距估计不可用时为 `None`。 |
| `to_dict()` | 可直接用 `json.dumps(..., ensure_ascii=False)` 序列化。含方向、配方和坐标变换。 |

计数单位为 `optical_unit`。同一可见结构能否对应一张物理纸，取决于实际纸边形态和拍摄条件。文件不存在会抛出 `FileNotFoundError`，不能读取会抛出 `OSError`，解码失败或无效参数会抛出 `ValueError`，输入类型错误会抛出 `TypeError`。

## 运行示例

```powershell
python example.py --image "纸张.bmp" --output "单图结果"
python example.py --folder "样图" --output "批量结果" --orientation auto
```

修改源码后，可在包内 `source` 目录运行 `python scripts/build_api_release.py` 重新打包。需要安装 setuptools 和 wheel，也可用 `python -m pip install .` 从源码安装。
