# 瓦楞芯层计数 Worker

沿用现有 Qt 通用框通道。握手返回协议版本 1，预设名保留为 `regions_generic_v1`。真正的检测管线是 `corrugated_wave_projection_v1`。输入使用原先的会话号、帧号、绝对图像路径和输出目录，无需添加单瓦或双瓦字段。

## 计数单位

沿用 `corrugated_wave_projection_strip_v2` 的自动方向、快速旋正、选带、波浪检测和复核规则。Worker 内部把每一层通过检测的完整瓦楞芯单独成框。`count`、`boxes` 和 `instances` 的数量一致。接口使用 `optical_unit`，框的 `structure` 为 `flute_layer`。原始配方中每组固定为 1 是输出粒度，不代表系统已经识别了纸堆的材料类型。

上位机根据人工选择将芯层数折算为纸板张数。双瓦检测到 20 层时，Worker 返回 20，界面应显示 10 张。奇数结果仍按检测值原样返回，建议上位机对双瓦奇数提示复核。`insufficient_evidence` 表示本帧无法可靠计数，需重拍。

## 构建

在项目根目录运行以下命令。输出目录须为新目录。默认读取上一级目录中的原始 `special_counter` 和 `通用框打包工具/build_regions_worker.py`。原打包工具会校验基线文件哈希。

~~~powershell
conda activate pytorch
python release\wave_worker\build_worker.py output\wave_worker_build
~~~

构建机使用 PyYAML 和 Pillow 将配方、中文标注字样嵌入模块。最后由原版工具在 Python 3.11 下生成与原 Worker 匹配的字节码，可通过 `--python311` 指定该解释器。生产机沿用原始 `_internal` 运行库。升级包仅包含 `special_counter/paper_regions_worker.exe`。

## 现场核对

退出上位机，先把现有 `special_counter` 备份到安装目录之外，在副本中替换同名文件。核对单瓦、双瓦、无效帧、标注图方向和通道切换。替换后原通用框入口执行瓦楞检测，恢复原通用框算法需换回原 EXE。
