<p align="center">
  <img src="docs/media/xr-rua-hero.webp" width="100%" alt="XR-RUA 国风插画，青花瓷纹双臂机器人在江南水榭中将可乐倒入冰杯">
</p>

<h1 align="center">
  <img src="docs/media/xr-rua-logo.svg" width="72%" alt="XR-RUA: A Full-Duplex Interactive Robot Agent Framework with Real-Time Perception" title="XR-RUA: A Full-Duplex Interactive Robot Agent Framework with Real-Time Perception">
</h1>

<p align="center">
  <strong>面向真实双臂操作的全双工机器人智能体框架<br>
  实时三维感知 · 交互式重规划 · 双臂避障 · 技能编排</strong>
</p>

<p align="center"><b>简体中文</b> · <a href="README.en.md">English</a></p>

<p align="center">
  <a href="DEPLOY.md"><img src="https://img.shields.io/badge/Robot-X2Robot%20X1-0F766E?style=flat-square" alt="X2Robot X1"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12"></a>
  <a href="ros2_ws/src/"><img src="https://img.shields.io/badge/ROS%202-Jazzy-22314E?style=flat-square" alt="ROS 2 Jazzy"></a>
  <a href="ros2_ws/src/x1_rua_moveit/"><img src="https://img.shields.io/badge/Planning-MoveIt%202-7C3AED?style=flat-square" alt="MoveIt 2"></a>
  <a href="SIMULATION.md"><img src="https://img.shields.io/badge/Simulation-MuJoCo-2563EB?style=flat-square" alt="MuJoCo"></a>
</p>

<p align="center">
  <a href="#demos">实机演示</a> ·
  <a href="#features">项目对比</a> ·
  <a href="#timing">真机时序</a> ·
  <a href="#architecture">系统架构</a> ·
  <a href="#setup">配置速查</a> ·
  <a href="#quickstart">快速开始</a> ·
  <a href="#examples">开发示例</a> ·
  <a href="#docs">仓库与文档</a> ·
  <a href="#contributors">贡献者</a>
</p>

<a id="demos"></a>

## 🥤 实机演示

> **「算了，我要可乐吧。」** X1 已经左手拿着雪碧，右手拿着杯子。收到新消息后，它用右手继续持杯，左手放回雪碧，换拿可乐。

<p align="center">
  <a href="docs/demos/2/RUA-合剪.mp4"><img src="docs/demos/2/preview.webp" width="100%" alt="X1 右手继续拿杯，左手放回雪碧，改拿可乐"></a>
  <br>
  <strong>中途改指令，雪碧换可乐</strong> · 动作 8 倍速 · <a href="docs/demos/2/RUA-合剪.mp4">▶ 查看原速视频 (1:52)</a>
</p>

### 双臂倾倒与避障归位

**从 0:14 看左臂。** X1 把饮料罐和杯子放回原位后，规划器发现左夹爪连杆直接归位会碰到水瓶。智能体用 `dry_run=True` 分段试算，先抬高左臂，再确认回撤路径可行，绕开水瓶归位。

<p align="center">
  <a href="docs/demos/1/RUA-合剪.mp4"><img src="docs/demos/1/preview.webp" width="100%" alt="X1 双臂倒可乐后，左臂抬高绕过水瓶归位。实机画面、三维场景和规划日志同步显示。"></a>
  <br>
  <strong>双臂倾倒与避障归位</strong> · <a href="docs/demos/1/RUA-合剪.mp4">▶ 查看完整演示（0:32）</a>
</p>

<a id="features"></a>

## ⚡ PEAR、OpenRUA、Fast-RUA 与 XR-RUA

**机械臂还在动，模型能做什么？** XR-RUA 在运动中持续更新三维场景，允许两臂独立接收动作。满足条件时，模型还能提前起草下一步。用户中途改口，系统就按最新观测重新规划。

<p align="center">
  <a href="docs/media/xr-rua-comparison.zh.svg"><img src="docs/media/xr-rua-comparison.zh.svg" width="100%" alt="PEAR 预测位姿增量，OpenRUA 通过 ROS 2 编程，Fast-RUA 调用 Python 工具。XR-RUA 逐句调度，结合实时感知、提前推理和双臂异步执行。"></a>
</p>

各项目的典型流程见 [PEAR 论文](https://arxiv.org/abs/2611.18562) · [OpenRUA](https://github.com/terminalworld/OpenRUA) · [Fast-RUA](https://roboterax.github.io/Fast-RUA/) · [XR-RUA 执行器](x1_rua/agent/executor.py)。

<a id="timing"></a>

## ⏱️ 真机时序对比 · 推理与动作怎样并行？

在早期 GLM 仿真完成的 34 次任务中，双臂同时等待模型的时间占比中位数为 **27%**。下面用两次 X1 真机运行的三个片段，展示 XR-RUA 如何让原本需要排队的工作同时进行。

<p align="center">
  <a href="docs/media/xr-rua-timing.zh.svg"><img src="docs/media/xr-rua-timing.zh.svg" width="100%" alt="同一组片段串行重排与 XR-RUA 真机时序对照。抓取调用提前 493 ms，3.012 s 的草稿生成全过程与当前动作重叠，左右臂指令窗口重叠 564 ms。"></a>
</p>

**读图方法**　左侧把同一组片段按先后顺序重排，右侧保留真机日志时序，橙色表示重叠。各行独立计时。三项数据衡量的是不同事件，不能相加，也不能据此推算相对其他项目的端到端提速。

<details>
<summary>查看 A1、B1 真机事件时间戳和计算方法</summary>

时间以各次运行开始为零点，单位为秒。A1 和 B1 是两次独立运行，表中列出控制日志里的关键事件。

| 片段 | 事件时间戳（秒） | 计算结果 |
| --- | --- | --- |
| A1 · 第 3 轮 | `23.441579` 开始调用右臂 `grasp`，`23.934698` 模型结束生成，`24.373571` 下发右臂首条指令 | 抓取调用比生成结束早 **493 ms**。实际下发指令在生成结束后。 |
| A1 · 第 3 至 4 轮 | `23.939758` 开始起草第 4 轮，`26.951854` 草稿生成完毕，`31.323536` 第 3 轮等待结束，`31.330064` 采用草稿 | 草稿生成耗时 **3.012 s**，全部落在第 3 轮执行期间。 |
| B1 · 第 2 至 4 轮 | `19.922097` 左臂提交抓罐末段轨迹，`20.634685` 右臂下发首条提杯指令，`21.198488` 左臂轨迹返回，`21.462838` 右臂轨迹返回 | 从右臂首条指令到左臂返回，指令窗口重叠 **564 ms**。 |

第一行从 A1 的第 23 秒截取，第三行从 B1 的第 20 秒截取。图中记录的是调用和控制事件，未用外部传感器测量机械臂的实际运动时间。

</details>

> **真机回看**　用户把雪碧换成可乐时，观察右手的杯子。X1 保持右手持杯，左手放回雪碧再拿可乐。[▶ 查看中途改指令的原速视频（1:52）](docs/demos/2/RUA-合剪.mp4)

<details>
<summary>查看执行条件和源码</summary>

- **什么时候能先执行？** [流式执行器](x1_rua/agent/executor.py)可以先提交完整的顶层表达式和赋值。循环和条件分支等待整轮回复结束，带监测的调用等待参数齐全。
- **提前生成的代码会直接驱动机械臂吗？** [后台推理](x1_rua/agent/lookahead.py)只生成草稿。当前同步动作正常返回、上下文和场景通过复核后，前台才会采用草稿。
- **两臂何时同步？** [左右臂独立排队](#moveit-2-双臂异步规划)，[轨迹协调器](x1_rua/station/coordinator.py)以 50 Hz 为目标频率协调下发，并检查轨迹冲突。倾倒前，两臂都要到达准备位。
- **执行中如何改指令？** [会话管理器](x1_rua/agent/session.py)中断当前轮次，模型结合[最新场景](x1_rua/station/scene.py)重新决策，再[按需读取技能](#为垂类任务添加技能)。

</details>

<a id="architecture"></a>

## 🏗️ 全双工架构与技能编排

<p align="center">
  <a href="docs/media/xr-rua-architecture.zh.svg"><img src="docs/media/xr-rua-architecture.zh.svg" width="100%" alt="XR-RUA 全双工架构与技能编排，从 RAP 状态协议、模型决策和 Python 工具到 ROS 2 感知、规划与双臂执行"></a>
</p>

**以换饮料为例**，收到新消息时，[会话管理器](x1_rua/agent/session.py)中断当前轮次。[下一轮输入](x1_rua/agent/context.py)包含最新观测，模型据此判断右手是否仍握住杯子、左手该把雪碧放在哪里。每次规划使用当时的场景快照，感知进程继续更新现场。

[放大架构图](docs/media/xr-rua-architecture.zh.svg) · [机器人决策规则](prompts/common/rap.md) · [会话与持物状态恢复](docs/会话与恢复.md)

<a id="setup"></a>

## 📋 X1 配置速查

| 组件 | 部署要求 | 配置入口 |
| --- | --- | --- |
| 工作站 | Ubuntu 24.04 x86-64、图形桌面、Python 3.12、支持 BF16 的 NVIDIA GPU | [部署指南](DEPLOY.md) · [Python 依赖](requirements.txt) |
| 机器人 | X2Robot X1、SDK 1.0.9 wheel、可通过 SSH 访问的 ROS 反馈容器 | [本地配置模板](robot.example.sh) |
| 视觉 | 配套 SAM3 源码及权重、LingBot-Depth v0.5 ViT-L 权重 | `weights/sam3/sam3.pt`、`weights/lingbot-depth/model.pt` |
| 运动规划 | ROS 2 Jazzy、MoveIt 2、与实机一致的相机和末端几何 | [构建脚本](deploy.sh) · [标定参数](docs/标定参数.md) |
| 模型服务 | 工作台支持 OpenAI 和 GLM，需具备所选模型的访问权限 | [密钥设置](set-api-key.sh) · [模型切换](DEPLOY.md#工作台) |

<a id="quickstart"></a>

## 🚀 快速开始

### 克隆仓库并离线检查技能

以下命令使用 SSH 克隆仓库。离线检查只需 Python 3.12 和标准库，无需安装 SDK、下载权重或配置 API 密钥。

```bash
git clone git@github.com:VGDXHan/XR-RUA.git
cd XR-RUA
python3.12 -X utf8 -B -S -m unittest tests.test_skills
```

预期看到 `Ran 4 tests` 和 `OK`。测试会核对技能目录、手册及配套数据。双臂倒饮料示例涉及[透明杯识别](skills/cup/SKILL.md)和[倾倒](skills/pour/SKILL.md)。新增技能后，请同步更新[测试中的目录断言](tests/test_skills.py)。

### 安装工作站环境

按 [X1 部署指南](DEPLOY.md) 安装系统依赖，另行准备 SDK、SAM3 源码和两份权重。以下命令均在 Ubuntu 项目根目录运行。

```bash
cp robot.example.sh robot.local.sh
```

编辑 `robot.local.sh`，填写 `X1_SDK_WHEEL`、`SAM3_SOURCE` 的绝对路径和机器人连接参数。`RUA_SSH` 与 `RUA_SDK` 应指向同一台 X1，`RUA_SDK_CONTAINER` 填实际容器名。每台设备使用唯一且稳定的 `RUA_DEVICE_ID`，避免混用持物记录。

```bash
./deploy.sh
```

脚本创建本地环境、安装依赖、编译规划组件并运行测试，全程不连接机器人。确认输出包含 `CUDA True`。

### 离线预览抓取

```bash
./run.sh --scene-demo
```

在虚拟桌面上选择一种候选抓法，就能查看机械臂接近目标的路径。预览使用本地规划器，无需连接 X1 或调用模型 API。

> 想在 MuJoCo 中运行完整任务？先按[仿真指南](SIMULATION.md)准备独立的 `.sim-venv` 和本地依赖。`./sim.sh --workbench` 可打开仿真工作台，启动模型任务会调用外部服务。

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

工作台启动后会自动连接机器人。先核对三维场景和相机画面，再发送「观察桌面并描述物体，不要移动」，对照现场检查模型的回答。右侧对话区可以查看代码和执行反馈，详见[工作台操作](WORKBENCH.md)。

模型请求可能将任务指令、相机画面和机器人状态发送给所选服务商。请勿公开密钥、本地配置或会话日志。

<a id="examples"></a>

## 🛠️ 开发示例

### MoveIt 2 双臂异步规划

[部署脚本](deploy.sh)会构建 ROS 2 接口和 MoveIt 2 规划节点。分步构建和日志位置见[工作台操作](WORKBENCH.md#moveit-2-双臂异步规划)。

模型用 `robot.find` 定位饮料罐 `can` 和杯子 `cup` 后，可以在同一轮中提交两个抓取动作。下面的代码在智能体的 Python 会话中运行，接入真机时会驱动机械臂。

```python
left = robot.grasp(can, "left", wait=False)
right = robot.grasp(cup, "right", wait=False)
```

传入 `wait=False` 后，调用会返回动作票据。模型在后续轮次中仍能用 `left.status` 和 `right.status` 分别查询进度。[MoveIt 2](ros2_ws/src/x1_rua_moveit/src/plan.cpp) 根据共享场景的快照为两臂分别规划路径。[轨迹协调器](x1_rua/station/coordinator.py) 以 50 Hz 的统一时钟协调两臂，下发前检查轨迹冲突。规划使用场景快照，采样检查无法保证两次采样之间或环境变化后的路径安全。

### 监测器何时介入

放杯子时，主模型可以让独立的[视觉语言模型（VLM）监测器](x1_rua/agent/monitor.py)观察杯底与桌面的距离变化。监测器只能调节本次调用中竖直下放动作（`contact=True`）的速度。发出停止请求时，所有正在执行的动作都会中断。即使动作跨越多个决策轮次，监测也会持续到本次调用的动作全部结束。

带监测的调用要等参数全部生成后才开始执行。要启用[流式执行](x1_rua/agent/executor.py)，模型需在 Python 工具参数的开头写明 `"monitor": null`。

### 为垂类任务添加技能

「来一杯 7 号」在不同门店可能指完全不同的饮品。假设一家店把预调柚子茶叫作「7 号」，规定只用带冰的透明杯。可以把这条店规写在 `skills/drink-07/SKILL.md` 里。

```markdown
---
name: 7 号柚子茶
description: 顾客点 7 号时，用带冰的透明杯盛装预调柚子茶。
---
找到标有「柚子茶」的壶。
按透明杯手册辨认带冰的杯子。看不清杯里有没有冰时，先向店员确认。
确认杯里有冰后，按倾倒手册把柚子茶倒进杯里。
```

[技能目录](x1_rua/skills.py)先向模型展示名称和简介。收到「来一杯 7 号」后，模型可以读取这份店规，再查阅[透明杯手册](skills/cup/SKILL.md)里的参考图和[倾倒手册](skills/pour/SKILL.md)里的操作要求。

如果门店把 7 号改成去冰，更新这份手册即可。只要现有工具能完成所需动作，就无需改动底层控制代码或重新训练模型。

<a id="docs"></a>

## 📂 仓库与文档

| 想做什么 | 从哪里开始 |
| --- | --- |
| 部署 X1，检查工作台反馈 | [部署](DEPLOY.md) · [工作台操作](WORKBENCH.md) · [标定](docs/标定参数.md) |
| 复现仿真或查看运行记录 | [MuJoCo 指南](SIMULATION.md) · [仿真代码](x1_rua/sim/) · [会话与恢复](docs/会话与恢复.md) |
| 修改模型决策或扩展任务 | [Agent](x1_rua/agent/) · [提示词编辑](prompts/README.md) · [机器人接口](prompts/common/03_station.md) · [技能目录](skills/) |
| 排查感知、规划和执行 | [三维工位](x1_rua/station/) · [ROS 2 节点](x1_rua/ros2/) · [MoveIt 2](ros2_ws/src/x1_rua_moveit/) · [测试](tests/) |

<a id="contributors"></a>

## 🤝 贡献者

<p>
  <a href="https://github.com/VGDXHan" title="@VGDXHan"><img src="docs/media/contributors/VGDXHan.svg" width="64" height="64" alt="@VGDXHan"></a>
  <a href="https://github.com/loulouzy" title="@loulouzy"><img src="docs/media/contributors/loulouzy.svg" width="64" height="64" alt="@loulouzy"></a>
  <a href="https://github.com/fingt" title="@fingt"><img src="docs/media/contributors/fingt.svg" width="64" height="64" alt="@fingt"></a>
  <a href="https://github.com/kaijuTAT" title="@kaijuTAT"><img src="docs/media/contributors/kaijuTAT.svg" width="64" height="64" alt="@kaijuTAT"></a>
  <a href="https://github.com/MakerWang0629" title="@MakerWang0629"><img src="docs/media/contributors/MakerWang0629.svg" width="64" height="64" alt="@MakerWang0629"></a>
  <a href="https://github.com/Tongshiyan" title="@Tongshiyan"><img src="docs/media/contributors/Tongshiyan.svg" width="64" height="64" alt="@Tongshiyan"></a>
  <a href="https://github.com/usernamevvvy" title="@usernamevvvy"><img src="docs/media/contributors/usernamevvvy.svg" width="64" height="64" alt="@usernamevvvy"></a>
</p>
