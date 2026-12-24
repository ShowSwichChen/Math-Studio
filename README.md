# Math Studio

[![License MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**从数学断言到可复核的讲解视频** · Python · Manim · FFmpeg

Math Studio connects mathematical claims, numerical models and narrated animations. The Taylor–Green example combines symbolic checks, a 2D solver and a 3D visualization of the initial field.

[![Taylor–Green 涡的红蓝涡量场和速度箭头](docs/gallery/vortex.jpg)](docs/gallery/vortex.jpg)

## 成片画廊 · Gallery

**涡为什么会自己消失？** 从手绘提问开始，把模拟算出的能量与解析解画在同一张图上，再从两个角度观察三维初始场。点击画面可查看原图。

| [![手绘开场，为什么涡会自己消失](docs/gallery/question.jpg)](docs/gallery/question.jpg) | [![能量衰减的数值点与解析解](docs/gallery/energy.jpg)](docs/gallery/energy.jpg) |
| :--- | :--- |
| **提出问题** · 手绘开场卡 | **核对结果** · 数值点与解析曲线 |
| [![三维涡量采样](docs/gallery/sampling.jpg)](docs/gallery/sampling.jpg) | [![三维初始场的最大强度投影](docs/gallery/projection.jpg)](docs/gallery/projection.jpg) |
| **观察空间分布** · 三维初值采样 | **压缩深度信息** · 沿每条视线取最大值 |

### 更多作品 · Selected frames

| [![三维环面中相对面的粘合](docs/gallery/topology.jpg)](docs/gallery/topology.jpg) | [![杨–米尔斯理论中耦合随尺度的变化](docs/gallery/coupling.jpg)](docs/gallery/coupling.jpg) |
| :--- | :--- |
| **拓扑学** · 如何把立方体的相对面粘合起来？ | **杨–米尔斯理论** · 耦合强度怎样随尺度变化？ |

以上均为现有作品的关键帧。仓库附有 Taylor–Green 示例源码，拓扑学与杨–米尔斯课程仅展示截图。画廊图片不在软件的 MIT 授权范围内。

## 示例 · 涡为什么会自己消失？

从[分镜和旁白](projects/taylor_green/storyboard.md)开始，沿着每一段的编号查阅[断言与依据](projects/taylor_green/claims.yaml)和[概念依赖](projects/taylor_green/concepts.yaml)。[二维求解器](mathstudio/models/tg2d.py)将涡量与解析解对比并计算能量预算。[三维部分](projects/taylor_green/scenes/tg3d.py)展示初始场的采样，未模拟三维时间演化。

| 阶段 | 可以检查什么 |
| --- | --- |
| 分镜 | 断言引用是否存在，概念是否按先修顺序出现 |
| 数值计算 | 离散参数、误差、散度与能量收支 |
| 动画 | 词级时间轴、整数帧和画面事件的对应关系 |
| 交付 | 成片、字幕、关键帧、事件记录和质检报告 |

断言登记检查引用和元数据。数学论证仍需人工审阅，画面遮挡、字幕和发音也需要观看成片确认。

## 快速开始 · Windows PowerShell

推荐 Python 3.13。在仓库根目录运行以下命令。前两组检查无需生成视频或使用在线配音。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
python -m mathstudio claims --strict
python -m mathstudio concepts
~~~

单独复核二维和三维公式：

~~~powershell
python projects/taylor_green/scenes/derive_tg.py
python projects/taylor_green/scenes/derive_tg3d.py
~~~

## 生成视频

安装支持 libass 的 FFmpeg、带 dvisvgm 的 LaTeX 发行版、Edge 或 Chrome 和微软雅黑字体。将 ffmpeg、latex、dvisvgm 加入 PATH。首次使用 MiKTeX 时可能需要安装宏包。示例开场卡由浏览器从本地 HTML 生成。

~~~powershell
python -m mathstudio doctor
python -m mathstudio build projects/taylor_green --jobs 1
~~~

默认配音通过 [edge-tts](https://github.com/rany2/edge-tts) 将旁白发送到在线服务。只运行可信项目，场景脚本会执行 Python 代码。完整构建会计算模型、配音、渲染、合成和检查，交付目录为 projects/taylor_green/dist/。仅计算数据可执行 python -m mathstudio data。

## 开发与扩展

- [命令行入口](mathstudio/cli.py) · [模型注册表](mathstudio/models/__init__.py) · [场景基类](mathstudio/scene.py) · [质检](mathstudio/qa.py)
- 可选本地语音适配器需要另备模型和依赖。配置 local_voice 后，通过 MATHSTUDIO_WHISPER_DIR 指向本地对齐模型。Qwen 使用 MATHSTUDIO_QWEN_PYTHON 和 MATHSTUDIO_QWEN_DIR，IndexTTS 使用 MATHSTUDIO_INDEX_PYTHON、MATHSTUDIO_INDEX_SRC 和 MATHSTUDIO_INDEX_DIR。
- 公开版包含框架、测试和一个示例项目。未打包课程成片、参考音频、模型权重或第三方程序。

感谢 [Manim Community](https://github.com/ManimCommunity/manim)、[FFmpeg](https://ffmpeg.org/)、[PyAV](https://github.com/PyAV-Org/PyAV)、[NumPy](https://numpy.org/)、[SciPy](https://scipy.org/) 和 [SymPy](https://www.sympy.org/)。

## 开源许可与项目参考 · License and credits

本仓库原创软件及配套文档采用 [MIT License](LICENSE)。分发软件副本或实质性部分时，请保留版权声明和许可声明。第三方依赖、外部素材及单独授权的课程作品沿用各自条款。

- [Manim Community](https://github.com/ManimCommunity/manim) 用于数学动画和场景渲染。参见 [3Blue1Brown 的 MIT 许可](https://github.com/ManimCommunity/manim/blob/main/LICENSE) 和 [Manim 社区的 MIT 许可](https://github.com/ManimCommunity/manim/blob/main/LICENSE.community)。
- [BB-Video](https://github.com/BubbleBrainBB/BB-Video)（Dylan Deng，[MIT](https://github.com/BubbleBrainBB/BB-Video/blob/main/LICENSE)）为手绘插图和开场卡提供了设计参考。运行本示例无需安装 BB-Video。
