---
name: math-studio
description: 在 Math Studio 仓库内编排数学讲解视频，检查断言、概念依赖、数值模型和动画时间轴。
---

从仓库根目录工作。阅读 README.md 和目标项目的 studio.yaml、storyboard.md、claims.yaml、concepts.yaml。以 projects/taylor_green 为示例，保持分镜编号稳定。区分定理、数值结果和视觉示意，列出假设和来源。

先运行 python -m mathstudio claims PROJECT --strict 和 python -m mathstudio concepts PROJECT，将 PROJECT 替换为项目目录。修改数值模型时检查误差和守恒量。按用户需要选择 data、render 或 build。在线配音会发送文本，处理私人稿件前确认配音方式。检查质检报告和关键帧，报告未验证的环节。
