# 纸张计数：区域、轨迹与波浪投影

统一引擎按配方调度材料策略。瓦楞纸接缝分段使用 `--recipe corrugated_side_v2`，旧 `corrugated` 预设也调用这条路线。
普通区域与原轨迹分别使用 `regions_generic_v1`、`tracks_existing_v1`。
API、目录和新增策略方式见 [流水线说明](docs/PIPELINES.md)。
两人分支协作、首次克隆及开发环境说明见 [协作指南](docs/COLLABORATION.md)。

瓦楞纸波浪投影使用 `--recipe corrugated_wave_projection_strip_v2`。它在自适应窄条带上提取波浪芯层，再归组为整张纸板。
支持固定单/双/三瓦、未知结构候选归组，以及按目录指定材料结构的批量处理。用法与限制见 [波浪投影说明](docs/CORRUGATED_PROJECTION.md)。

旧平铺配置支持 `tracks` 与 `regions`；新增波浪投影由独立材料配方选择。`legacy`、`narrow` 已移除，传入这些名称会明确报错。
历史实验脚本、旧说明和重复源码已备份到项目外；原始数据不修改，历史检测结果保留在 `output/`。

| 算法 | 配置 | 用途与输出 |
| --- | --- | --- |
| `regions` | `configs/regions.yaml` | 旋正、缩放、约225像素窄区、3条带灰度观测、纸身分段，输出矩形框 |
| `corrugated_side_v2` | `--recipe corrugated_side_v2` 或 `configs/corrugated.yaml` | 实测横向接缝分段、空腔筋检查、背景与外侧残片排除 |
| `tracks` | `configs/default.yaml` | 多条带梯度观测、轨迹关联、恢复与验证，输出轨迹 |
| `tracks_preprocessed` | `configs/tracks_preprocessed.yaml` | 在 tracks 前端增加横向抑噪、暗缝增强和终端近重复清理；可选自动旋正 |
| `corrugated_wave_projection_strip_v2` | `--recipe corrugated_wave_projection_strip_v2` | 原生分辨率窄条带投影、邻条带复核与多瓦归组，输出纸板假设及不确定性 |

命令行默认仍为 **tracks**，没有借清理改变默认检测方案。
`paper_layers_v4` 及压实/复合层纹是 tracks 的配置与增强模块，不是额外算法。
`tracks_preprocessed` 是可独立回归的 tracks 变体；它保留原图做 RAW 纸身证据，只把增强图用于梯度候选。

## 桌面测试工具

在 `paper_counter` 目录运行 `./run_gui.ps1` 即可在 `pytorch` 环境中启动。也可直接运行模块。

```powershell
conda activate pytorch
python -m paper_counter.gui
```

可以批量添加或拖入图片和文件夹，选择算法后检测当前图或整个队列。勾选“包含子文件夹”会一并导入下级文件夹里的图片。界面显示原图标注、算法检测图、计数、耗时和诊断。参考张数用于显示偏差。

在主窗口选好算法和方向，点击“相机回放”，可按文件名的数字顺序播放当前图片队列或指定文件夹。默认每秒送 5 帧，可设置开始帧和结束帧。每张已检测原图独立计数，完成后立即显示该帧的结果。

- “生产模拟”在检测忙时跳过新帧。
- “逐帧对比”保留全部帧并按顺序检测。表中“耗时”记录实际检测计算，每行可点开看原图和该帧的框。

“导出当前图片”保存一张检测结果图。批量导出会保存检测图、坐标、配方和 CSV/JSON 汇总。排查计数时可在检测前勾选“生成过程图和数据”，再通过批量导出保存这些资料。

“待复核”表示已有计数，需要对照原图核对检测位置和数量。“检测参考分”反映这张图为当前计数提供的依据，界面按满分 100 显示。

方向默认按每张图的纸边纹理自动判断。需要覆盖时，可选择“保持原方向”或“逆时针 90°”。结果状态和导出汇总会记录实际使用的方向。

两种瓦楞纸算法均可选择单瓦或双瓦。波浪瓦楞纸按瓦型归组芯层，框瓦楞纸按实测接缝分段并在输出配方中记录瓦型。用 `python -m pip install '.[gui]'` 安装时可通过 `paper-counter-gui` 启动。

## 单张图片

简易推理入口为 `infer.py`。先修改文件开头的 `INPUT_PATH`（单张图片或目录）、
`OUTPUT_PATH`、`CONFIG_PATH` 和 `ROTATE_CCW`，然后运行：

```powershell
conda activate pytorch
python infer.py
python infer.py --all
```

默认在输出目录的 `compact/` 下保存检测图、坐标和基本数据；`--all` 在 `all/` 下保存全部中间过程图和诊断数据。
两种模式均有 `summary.json`，包含计数、状态、提示及耗时。目录输入会递归处理图片，逐图保留相对路径与扩展名；
同一模式再次运行会覆盖同名结果，其他历史文件保留。默认使用 tracks 配置；需要框检测时将 `CONFIG_PATH` 改为 `configs/regions.yaml`。

本机默认使用 `pytorch` 环境。先执行 `conda activate pytorch`。

```powershell
python main.py --image "F:\纸张\数据\新测试\1.bmp" --config configs/regions.yaml --output output/regions_single
python main.py --image "图片路径" --config configs/default.yaml --rotate-ccw --output output/tracks_single
```

regions 配置启用自动方向判断；tracks 的输入需要纸层沿 y 方向排列，横向拍摄时使用 `--rotate-ccw`。
精简导出包含结果图和坐标；加 `--full-debug` 可导出完整中间信号。

## 文件夹与多组数据

统一使用一个批量程序：

```powershell
python scripts/batch_detect.py --input "F:\纸张\数据\新测试" --config configs/regions.yaml
python scripts/batch_detect.py --datasets "测试集/260921-覆膜铜板纸3" "新测试" --config configs/regions.yaml --workers 2
```

`--datasets` 的路径相对于项目旁的 `数据/`。任意绝对目录用 `--input`。
每轮生成独立的 `output/batch_算法_时间/`：

- `images/`：最终结果图。
- `audit/`：冻结源码、展开后的配置、逐图日志和坐标、验证结果。
- `REPORT.md`：逐图计数和运行状态。

若算法输出了重叠框，批处理会记录问题并原样导出，不会偷偷改框或把导出成功当成检测正确。
旧的 `scripts/run_three_strip_batch.py` 仅保留一个很短的 regions 兼容入口，共用上述程序。

## Python 调用

```python
from paper_counter import PaperDetector

regions = PaperDetector(preset="regions")
result = regions.detect("图片路径", output_dir="output/api_regions")
print(result.count, result.boxes)

tracks = PaperDetector(preset="tracks")
result = tracks.detect("图片路径", rotate_ccw=True)

horizontal_tracks = PaperDetector(preset="tracks_preprocessed")
result = horizontal_tracks.detect("图片路径", rotate_ccw=True)
```

API 的旧预设名 `e3_3`、`paper_layers_v4` 仍可使用；原来的 API 默认值保持不变。
详见 [API说明](API_README.md)。

## 目录与检查

```text
main.py          单张图片入口
paper_counter/   两套算法及共用模块
configs/         两套入口配置、tracks增强配置
scripts/         统一批处理、打包、计数标注检查
tests/           保留算法的回归测试
docs/            算法结构、坐标与验证说明
annotations/     人工标注及其版本记录
output/          历史结果和新结果（不参与算法源码）
```

```powershell
python -m pytest tests -q
```

结构说明见 [算法说明](docs/ALGORITHMS.md)，坐标说明见 [坐标说明](docs/COORDINATES.md)，
清理前已有的问题和本轮核对见 [验证说明](docs/VALIDATION.md)。
