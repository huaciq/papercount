# 美甲薄膜计数 Python API

把 `nail_film_counter_api_0.1.1.zip` 整包发给使用者即可，包内有 wheel、源码、示例和本说明。无需数据集、人工标注或历史结果，无需训练或下载模型。本接口是本地 Python 函数，不需要启动服务。

适用图像：塑料薄膜上规律贴好美甲片、叠放后从侧面拍摄的灰度或彩色图，每层薄膜在图中是一条贯穿纸堆的细线。

## 安装

Python 3.9 或更高版本。在解压目录执行：

```powershell
python -m pip install .\nail_film_counter-0.1.1-py3-none-any.whl
```

pip 会安装 NumPy、OpenCV（4.x）、SciPy，需要能访问依赖源。已有这些依赖时可离线安装：`python -m pip install --no-deps .\nail_film_counter-0.1.1-py3-none-any.whl`。也可在 `source` 目录执行 `python -m pip install .`。安装后可以在任意目录导入。

OpenCV 请用 4.x：5.x 改变了部分函数的返回格式，依赖声明已限定 `<5`。

## 一次调用

```python
from nail_film_counter import detect_films

result = detect_films("美甲.bmp")
print(result.count)
print(result.status, result.warnings)
data = result.to_dict()  # 可直接 json.dumps(data, ensure_ascii=False)
```

薄膜方向（图中竖线或横线）自动判断，不需要旋转图像；也不缩放图像。方向判断出错时可强制指定：`detect_films("美甲.bmp", orientation="vertical")`。

## 批量与内存图像

```python
import cv2
from nail_film_counter import FilmDetector

detector = FilmDetector()                    # 批量时复用
image = cv2.imread("sample.bmp")             # OpenCV BGR 顺序
result = detector.detect(image)
result2 = detector.detect("另一张.bmp", output_dir="result/sample2")
```

支持 `str` / `pathlib.Path` 路径（包括中文路径），或非空 NumPy 数组。数组支持 uint8 / uint16 灰度、BGR 或完全不透明 BGRA。Pillow/RGB 图像须先转 BGR；透明图须先合成背景。不会修改传入数组。

调用默认不写文件。指定 `output_dir` 后生成：

- `result_overlay.png`：检测图；
- `film_detections.json`：每层薄膜坐标与状态；
- `debug_info.json`：完整诊断。

同名文件会覆盖，每张图请使用单独的输出目录。

## 速度与实时集成

5000×1340 的 8 位图，单张检测约 0.3–0.55 秒，平均 0.38 秒（开发机，单进程，21 张）。

实时场景请**常驻一个进程，创建一次 `FilmDetector` 后反复调用 `detect()`**，不要每拍一张图就启动一次 Python：仅导入本包（NumPy、SciPy、OpenCV）就要约 0.6–1 秒，比检测本身还久。同一进程中第一次调用不会额外变慢。

直接传入相机给出的 uint8 数组（`detector.detect(frame)`）比先写文件再读更快，结果相同。默认不写文件；只在需要留档时传 `output_dir`，导出检测图约多花 0.1–0.2 秒。

## 配置

默认配置就是验证过的版本，一般不用改。可调项：

| 参数 | 默认 | 含义 |
|---|---|---|
| `orientation` | `auto` | 薄膜方向：`auto` / `vertical`（竖线）/ `horizontal`（横线） |
| `min_pitch`, `max_pitch` | 25, 150 | 相邻薄膜间距的搜索范围（像素）；相机或放大倍率改变很大时才需要调整 |
| `paths` | 7 | 穿过干净暗带的采样带条数 |
| `trust` | 0.6 | 各采样带计数一致的权重比例达到多少才直接采信 |
| `irregular_ok` | 0.75 | 间距不规则度超过该值时状态为 `review_required` |
| `display_max_width` | 1600 | 输出检测图宽度 |

```python
detector = FilmDetector(min_pitch=40, max_pitch=200)        # 关键字覆盖
detector = FilmDetector(config={"orientation": "vertical"}) # 字典
from nail_film_counter import FilmConfig
detector = FilmDetector(config=FilmConfig(paths=9))         # 对象
detector = FilmDetector(config="my_config.yaml")            # YAML，需 pip install PyYAML
```

未知参数名、越界取值会抛出 ValueError。

## 返回值

`detect_films()` 与 `FilmDetector.detect()` 都返回 `DetectionResult`：

| 字段 | 含义 |
|---|---|
| `count` | 最终薄膜层数 |
| `status` | `ok` 或 `review_required`；无法检测时为 `no_periodic_signal` / `no_films`，计数为 0 |
| `warnings` | 需复核的原因（英文）：采样带不一致、间距异常、没有完整干净带等 |
| `confidence` | 0–1 的一致性分数，未校准，不能当成正确概率 |
| `period` | 估计的薄膜间距（像素），无法检测时为 None |
| `orientation` | 检测到的薄膜方向：`vertical` 或 `horizontal` |
| `original_shape` | 输入数组尺寸（高、宽、可选通道） |
| `films` | 每层薄膜一项，按从左到右（横线时从上到下）编号 |
| `algorithm_version` | 算法版本 |
| `raw_result` | 完整底层结果，包含诊断和中间数组；不包含在 `to_dict()` 中 |

`films` 每项含 `number`、`input_x`、`input_y`、`evidence`：

- `input_x/y` 是该薄膜在采样带上的位置，输入图像素坐标；
- `evidence` 是 0–1 的图像证据，低于 0.6 的在检测图中用橙色编号标出。

图片不存在会抛出 FileNotFoundError，不能读取会抛出 OSError，解码失败、非法图像或配置会抛出 ValueError，传入类型错误会抛出 TypeError。调用方可捕获这些异常用于业务提示。

## 算法与效果范围

只用一条事实：没有甲片和反光的地方，薄膜是暗底上的一条细亮线。程序自动找出弯曲的干净暗带，用多条采样带取线，再按"与相邻薄膜同时存在 + 线宽一致 + 本图间距规律"选出薄膜。没有线的地方不会补层，不判断明暗极性。

在开发用的 174 张图（长/短豹纹、粉甲、绿色）中，除去一批不再使用的正常曝光粉甲后共 134 张，计数正确 127 张（94.8%），平均每张数错 0.12 层。其中 11 层误差来自两张拍到薄膜散尾的图。这些图参与过开发，不是独立的泛化保证。

仍可能出错的情况：

- 画面拍到薄膜散尾，一层散成多条线；
- 干净暗带很短，只有约 100 像素高；
- 两层在中段贴死，与一层起皮分叉形态相同。

`ok` 不等于一定正确：在上述 134 张中，有 3 张数错仍为 `ok`。请结合 `status`、`warnings` 和检测图复核。

## 修改源码后重新打包

在交付包的 `source` 目录（或项目的 `nail_film_api` 目录）执行 `python scripts/build_api_release.py`，需要安装 setuptools 和 wheel。在项目目录中构建时，会先从 `../paper_counter/paper_counter` 复制最新检测代码。生成的 `dist/nail_film_counter_api_0.1.1.zip` 包含 wheel、源码、示例和 wheel 的 SHA256 校验值，不包含数据集和历史结果。
