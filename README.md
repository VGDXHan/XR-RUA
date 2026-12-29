<h1 align="center">XR-RUA: A Full-Duplex Interactive Robot Agent Framework with Real-Time Perception</h1>

<p align="center"><strong>具备实时感知能力的全双工交互式机器人智能体框架</strong></p>

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a>
  <br>
  <a href="#核心能力">核心能力</a> · <a href="#快速开始">快速开始</a> · <a href="#开发示例">开发示例</a> · <a href="#文档">文档</a>
</p>

| [▶ 双臂协作倒可乐 · 1:33](docs/demos/1/RUA-合剪.mp4) | [▶ 中途把雪碧换成可乐 · 1:52](docs/demos/2/RUA-合剪.mp4) |
| :---: | :---: |
| [![X1 双臂分别拿起饮料罐和杯子，配合完成倾倒](docs/demos/1/preview.webp)](docs/demos/1/RUA-合剪.mp4) | [![用户更改指令后，X1 右手继续拿杯，左手放下雪碧，改拿可乐](docs/demos/2/preview.webp)](docs/demos/2/RUA-合剪.mp4) |

<p align="center"><sub>实机演示 · 8 倍速预览 · 点击画面查看原速视频</sub></p>

右侧视频里，X1 刚抓住雪碧和杯子，用户就发来一句「算了，我要可乐吧」。机器人右手继续拿杯，左手放回雪碧，换拿可乐。

XR-RUA 让机器人在执行任务时也能接收新指令。大模型根据实时三维场景生成 Python 代码，本地控制器负责规划和执行动作。机械臂还在运动时，模型就可以准备下一步。

## 核心能力

- **[全双工交互](x1_rua/agent/session.py)**　任务中途可以发消息打断当前轮次，模型会结合新指令和现场状态重新规划。
- **[实时感知与异步决策](x1_rua/agent/lookahead.py)**　模型推理和机械臂运动期间，相机与关节反馈持续更新三维场景。
- **[流式代码执行](x1_rua/agent/executor.py)**　模型还在生成代码时，执行器就能运行完整的顶层 Python 语句。循环、条件分支等复合语句要等整轮回复结束。
- **[视觉语言模型监测](#监测器何时介入)**　独立的视觉语言模型（VLM）按需对比前后画面和执行反馈，能调节下放速度或中断双臂动作。
- **[双臂异步调度](#moveit-2-双臂异步规划)**　左右臂独立接收动作，跨轮执行。倾倒前，控制器会等两臂都准备好。
- **[动态技能加载](#添加技能)**　模型按需读取并组合技能。倒饮料时会用到[透明杯](skills/cup/SKILL.md)和[倾倒](skills/pour/SKILL.md)两份手册。

## 快速开始

**适配平台**　X2Robot X1 · Ubuntu 24.04（x86-64）· Python 3.12 · ROS 2 Jazzy · MoveIt 2

工作站需要图形桌面和支持 BF16 的 NVIDIA GPU。请另行准备 X1 SDK 1.0.9 的 wheel 包、SAM3 源码与权重、LingBot-Depth v0.5 ViT-L 权重。

按 [X1 部署指南](DEPLOY.md) 安装系统依赖、配置 SSH，并在项目根目录完成安装。

<details>
<summary>展开配置与安装命令</summary>

```bash
cp robot.example.sh robot.local.sh
```

在 `robot.local.sh` 中填写 SDK wheel 和 SAM3 源码路径、机器人地址、SSH 别名、容器名和设备标识。权重默认放在 `weights/sam3/sam3.pt` 和 `weights/lingbot-depth/model.pt`，也可以在配置中指定其他位置。

```bash
./deploy.sh
```

脚本会创建本地环境，安装 ROS 2 Jazzy 和 MoveIt 2 依赖，编译项目组件并运行本地检查。安装期间不会连接机器人。请确认输出中有 `CUDA True`。

</details>

### 离线预览抓取

```bash
./run.sh --scene-demo
```

窗口中会出现一个放着雪克壶和杯子的虚拟桌面。选中一种抓法，就能查看机械臂的接近路径。预览使用本地规划器，无需连接 X1 或调用模型 API。

### 实机只读预检

先对照实机的相机、夹爪和末端附件核对[标定参数](docs/标定参数.md)。修改几何参数后，运行 `native/build.sh` 重新编译，再执行只读预检。

```bash
./run.sh --preflight
```

打开 `logs/preflight-x1-*/` 下的 `report.json` 和 `candidates.png`，检查关节与夹爪读数、相机时间差、物体分割轮廓和深度覆盖情况。预检只采集反馈，不下发运动指令，也不验证轨迹或停车距离。

> [!WARNING]
> 在工作台发送任务可能让双臂开始运动。模型响应有延迟，中断操作无法撤回已经下发的指令。请确保随时能按下硬件急停按钮。VLM 监测器不能替代硬件急停。

### 启动工作台

确认标定和工作区无误后，设置 OpenAI API 密钥。

```bash
./set-api-key.sh gpt
./run.sh
```

工作台启动后会自动连接机器人。模型请求可能将任务指令、相机画面和机器人状态发送给所选服务商。请勿公开密钥、本地配置或会话日志。

## 开发示例

### MoveIt 2 双臂异步规划

模型用 `robot.find` 定位饮料罐 `can` 和杯子 `cup` 后，可以在同一轮中提交两个抓取动作。下面的代码在智能体的 Python 会话中运行，接入真机时会驱动机械臂。

```python
left = robot.grasp(can, "left", wait=False)
right = robot.grasp(cup, "right", wait=False)
```

传入 `wait=False` 后，调用会返回动作票据。模型在后续轮次中仍能用 `left.status` 和 `right.status` 分别查询进度。[MoveIt 2](ros2_ws/src/x1_rua_moveit/src/plan.cpp) 根据共享场景的快照为两臂分别规划路径。[轨迹协调器](x1_rua/station/coordinator.py) 将两条轨迹按时间对齐，检查是否有冲突，再下发动作。

### 监测器何时介入

放杯子时，主模型可以让[监测器](x1_rua/agent/monitor.py)观察杯底与桌面的距离变化。监测器只能调节本次调用中竖直下放动作（`contact=True`）的速度。发出停止请求时，所有正在执行的动作都会中断。即使动作跨越多个决策轮次，监测也会持续到本次调用的动作全部结束。

带监测的调用要等参数全部生成后才开始执行。要启用[流式执行](x1_rua/agent/executor.py)，模型需在 Python 工具参数的开头写明 `"monitor": null`。

### 添加技能

如果现有工具已经够用，可以直接用自然语言写一份技能手册。例如，在 `skills/inventory/SKILL.md` 中写入以下内容。

```markdown
---
name: 清点桌面物品
description: 清点桌上的杯子和饮料罐，保持双臂不动。
---
用头部相机分别统计能看到的杯子和饮料罐。遇到被遮挡、无法辨认的物体，
说明它在哪里，以及能看到哪些部分。
```

[技能目录](x1_rua/skills.py)先向模型展示名称和简介。模型选中技能后才会读取正文。需要配参考图时，可以看[透明杯手册](skills/cup/SKILL.md)的写法。

## 文档

- **实机与仿真**　[X1 部署](DEPLOY.md) · [工作台操作](WORKBENCH.md) · [标定参数](docs/标定参数.md) · [MuJoCo 仿真](SIMULATION.md)
- **开发**　[机器人接口](prompts/common/03_station.md) · [技能手册](skills/) · [会话与恢复](docs/会话与恢复.md)
- **项目资料**　[系统架构图](docs/系统架构.html)（下载后打开） · [第三方声明](THIRD_PARTY_NOTICES.md)
