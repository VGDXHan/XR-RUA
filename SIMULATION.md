# X1 双臂调酒仿真

## 选择桌面场景

工作台「新建仿真」按抓取空间、障碍高度和搬运通道的预估难度从易到难排列，默认选中「06 调酒台 · 基酒瓶、酒杯与冰桶」。随机酒具的难度随种子变化，单列在末尾。命令行用 `./sim.sh --scripted --layout bar --video` 离线运行，省略 `--layout` 仍为无障碍桌面。

| 场景 | 桌面酒具（尺寸单位 mm） |
| --- | --- |
| `default` | 原始壶杯位置，无障碍 |
| `offset` | 双杯布局的壶杯位置，无障碍 |
| `single` | 壶侧一只烈酒杯，高 74，也可用 `--obstacles` |
| `dual` / `tall` | 左右各一只酒杯，杯侧高 88 / 120 |
| `bar` | 木桌、灰垫、两瓶基酒、托盘、冰桶、烈酒杯、厚底杯、长饮杯和高脚杯 |
| `divider` | 中央排杯，高 130 |
| `stagger-low` / `stagger` | 交错排杯，壶侧高 85 / 135 |
| `posts-wide` / `posts` | 两只酒杯与两瓶基酒，前者两瓶各向中线移动 45 |
| `divider-high` | 中央排瓶，高 235 |
| `random-整数种子` | 如 `random-7`，随机生成壶杯位置与 3–6 个酒具摆放区域 |

雪克壶为金属外壳和黑色握带，透明杯有卷边和杯底。渲染使用独立的外观网格。杯壁和壶身的夹持、摩擦及出液仍由 MuJoCo 物理模型计算。

## 路径规划

工位共用 [MoveIt 2 双臂异步规划](README.md#moveit-2-双臂异步规划)，构建步骤见该节。感知使用独立 ROS 2 节点，三维数据只来自 LingBot-Depth。操作工具不读取仿真物体 ID、物体坐标、接触对或液滴计数。评测器独立统计成功与失败。旧版自研轨迹优化的验收结果仅供历史对照。

每次规划的耗时、动作时长、最小间距和失败原因写入 `events.jsonl` 的 `planning` 事件。

默认无窗口渲染使用 EGL。无可用 EGL 时可在单次脚本命令前设置 `MUJOCO_GL=osmesa` 使用软件渲染，腕部 RGB 关闭阴影以降低采集延迟。保留三路相机分辨率、头部 RGB 光照和深度检查。软件渲染的采集时延需单独核对。

同一脚本任务也可以通过 `native/launch.sh backend:=mujoco layout:=default` 启动。ROS 2 Jazzy 使用 `.cache/` 内的独立前缀，DDS 限于本机回环。默认不加载 X1 SDK，不建立实机连接。启动文件里的 `backend:=depth` 只启动 LingBot-Depth 节点。

## Agent 工作台

用 `./sim.sh --workbench` 启动浅色 PyQt5 桌面应用。点击「新建仿真」再点「开始仿真」，GLM-5.3-Flash 会按三维工位流程（`station`）执行并保存视频。仿真画面和反馈会发送给智谱，按用量计费。打开工作台和查看历史记录不请求模型。

```bash
./sim.sh --workbench
./sim.sh --agent-replay sim-output/glm-light-20261219-125422
./sim.sh --glm --workbench --video
```

- 第二条直接打开指定回放。第三条直接启动三维工位仿真并请求 GLM。离线脚本和对照实验仅通过命令行选择。
- 右侧聊天框保留本次运行的全部轮次。回复、代码、执行结果和报错按轮次追加。向上滚动会停用自动跟随，点「跟随最新」恢复。左侧选轮次只定位消息和画面。
- 顶部显示运行时长，回放时保留本次总耗时。播放器单独显示当前播放位置。下方按所选轮次或提前请求列出实发图片名称和数量。
- 首轮默认发送六张状态图。之后鼓励模型为下一轮明确选择一张合适的相机图，信息不足再补充。原生 python 工具的 `views` 与 `code` 并列。例如 `["left_wrist","XY"]` 发左腕和俯视图。只选三维图时自动补 head，省略参数时恢复六图。可选的起点参考图和定制附图另计。
- 实时预览使用独立快照。录制视频时先结束预览线程，再生成 `cocktail.mp4`。完成后可直接播放，拖动时间轴会同步切换轮次。无视频时可以回看已保存的相机图和反馈。需要独立三维窗口时，给 Agent 任务附加 `--live`。
- 关闭正在运行的工作台会询问是否停止本次仿真。关闭回放不会删除历史文件。

### 同屏查看感知与规划

「三维状态」固定显示 XY 俯视图、YZ 正视图和 ISO 等轴测图。三图由同一份地图快照渲染。实时运行时随地图更新，回放时随视频时间轴更新，点击任一张可放大。切换右侧聊天页不会隐藏这三张图。

「实时相机」固定显示头部、左腕、右腕。三路画面取自同一个仿真快照，点击可放大。运行时翻看早期消息，相机继续更新。回放时相机跟随时间轴。三维图和相机预览都在本地绘制，不会被自动附加到模型请求。

工作台同时显示 MuJoCo 画面和三维地图，窄窗口自动上下排列。拖动分隔条调整大小。地图中左键旋转，右键平移，滚轮缩放。点选轮次或拖动视频进度条时，地图读取对应时刻最近的快照。实时运行时翻阅聊天不会暂停仿真。

地图使用 `lift_link` 坐标系。工位点云来自 LingBot-Depth 预测深度，目标框来自 SAM3 分割、跟踪和几何拟合。腕部只提供 RGB。蓝色表示左臂，橙色表示右臂。圆点是当前指尖中心，方框是路径末端。可单独显示点云、目标、双臂、碰撞体、路径和选定的抓取姿态。碰撞体只用于查看几何边界，不代表通过碰撞检查。

「抓取」图层在原抓取位置画出夹爪朝向和闭合轴，虚线表示进爪路径。「抓取规划」按钮只用于查看旧记录中的联合搜索，新的运行不再产生这类记录。

新运行将同步相机帧保存到 `cameras/`，将感知及规划快照保存到 `map/`。缺少这些数据且有 `trajectory.npz` 时，工作台在本机补建缺少的图像或点云，以前 1 秒至后 3 秒的控制目标绘制「重建 · 指令轨迹」。重建不会请求模型或执行动作。模型输入清单始终读取当轮实际请求。

### C++ 工具与 ROS 2 可视化

`native/build.sh` 将运动学、碰撞几何、轨迹检查和深度反投影和轨迹优化编译为 `.cache/native/` 下的 `x1_core`。没有 NumPy 备用实现，未构建时程序不能启动。先运行一次 `native/setup_dev.sh` 取得头文件。

ROS 2 Jazzy 与 RViz2 使用 Ubuntu 24.04 amd64 项目内环境。在 RUA 根目录运行以下命令。已有独立环境时可跳过安装。将最后一行的路径换成含 `map/` 的运行目录。

```bash
native/setup_ros.sh
native/build.sh
native/build_ros.sh
./sim.sh --python native/bridge.py sim-output/运行目录 --rviz
```

C++ 节点读取运行目录最新的仿真地图快照，发布 `/x1/points`、`/x1/scene`、`/x1/joint_states` 和双侧 TCP 的 `/tf`。节点仅在本机的 ROS 域 83 通信，不订阅控制指令。RViz2 与工作台互相独立。另一个终端可用 `native/ros.sh test` 校验订阅。实机下发继续使用厂商 SDK。

## 三维工位接口

工作台新建调酒仿真、`./sim.sh --glm` 和 `./sim.sh --scripted` 默认使用 `station`。实机调酒共用同一接口。只读定位沿用独立接口。[工具手册](prompts/common/03_station.md)列出基础接口。主模型通过原生 `skill` 按需读取 [skills/](skills/) 的手册，读取后才可调用相应的倾倒、回放接口。下面是空爪已张开时的一次异步接近，尚未合爪。

```python
shaker = robot.find("雪克壶")
cup = robot.find("透明塑料杯")
robot.goto("left", shaker, wait=False)
robot.goto("right", cup, wait=False)
moves = robot.wait()
print(moves["left"].actual_pose, moves["right"].actual_pose)
```

- [场景](x1_rua/station/scene.py) 发布观测，[抓取几何](x1_rua/station/planning.py) 提供抓取候选，[MoveIt 客户端](x1_rua/ros2/planning.py) 请求规划。
- [运动调度](x1_rua/station/motion.py) 按臂提交和收取结果。[协调器](x1_rua/station/coordinator.py) 检查对齐后的轨迹并统一下发。试算不下发。
- [摇酒](x1_rua/station/shake.py) 只占用左手。[倾倒](x1_rua/station/pour.py) 先等双臂，再用联合规划到达倾倒位置。

## Agent 离线回归与对照

```bash
./sim.sh --scripted --video
./sim.sh --scripted --layout divider-high
native/rua_ros.sh -m unittest tests.test_dynamic_occupancy tests.test_motion tests.test_station_motion
```

`--scripted` 使用固定的工具调用，经 Agent、内核、推理模型及实时物理线程执行，不请求云端。

## GLM-5.3-Flash 决策

```bash
./sim.sh --glm --live --video
```

此命令将仿真图像、提示词和执行反馈发给智谱，按 API 用量计费。优先使用 `BIGMODEL_API_KEY`、`ZHIPU_API_KEY` 或 `GLM_API_KEY`，也可用 `./set-api-key.sh` 配置项目密钥。默认最多 24 轮，可传 `--max-turns 12` 调整。提前请求可生成下一轮动作，须等上一轮检查通过才允许执行。丢弃的请求也计入 API 用量。

每次写入新的 `sim-output/glm-<时间>/`。可用 `--output` 指定项目内的空目录。用 `--agent-replay` 打开已有运行目录，`report.json` 查看物理验收，`logs/<时间>/` 查看各轮输入、模型生成的代码和实际调用。工位在模型调用 `finish("done")` 后结束，再按[验收条件](#验收与局限)评判。旧接口满足条件后自动结束。服务报错或轮数用尽时停止，保留已有轨迹。

- `--live` 在首轮决策前打开三维窗口，鼠标旋转、缩放，左上角显示仿真秒数、阶段和入杯数。关闭窗口仅停止显示。省略 `--live` 仍实时运行。`--video` 在结束后生成视频和交互回放，保留推理期间的画面。

## 实时时钟与异步双臂

[物理线程](x1_rua/sim/realtime.py) 每 20 ms 推进 10 个 2 ms 物理步。物理时钟在模型推理和规划期间持续前进。控制器在两个关节序列共同通过复核后下发。相机数据在独立副本中渲染，时间戳取自采集，不用推理完成时间代替。

## 摇酒与同步移杯

仿真按 X1-VLA 的 `vla_default` 标准上下摇 **3 次**。工位用 `robot.shake("left", "摇酒")` 播放，旧接口用 `task.shake()`，都只调用一次。原始[定制示教](skills/shake/recordings/摇酒.json)包含 5 次摇动。[仿真适配](x1_rua/sim/shake.py)在第三次回落后选择接近竖直、关节速度较低的帧，再沿用平滑退出。RUA 实机仍使用完整的原始示教，只向左臂发送回放轨迹。

仿真默认将起摇点和整段核心动作沿 `lift_link` 的 +X 方向前移 400 mm，逐帧保持原姿态求逆解。参考起摇点约为 (0.677, 0.266, 0.389) m。三维工位将原示教作为壶体参考，通过夹持变换逐帧反求腕部目标。`--shake-forward-mm 0` 可复核旧位置，仍按 3 次摇动执行。距离非负，无法满足逆解精度或关节余量时拒绝启动。倒酒偏移实验使用独立参数 `--offset-mm`。

试提和撤手高度依据观测障碍上沿、容器和手指几何确定。受夹持物的相对位姿决定接酒与倾倒目标。报告里的 `duration_s` 和 `wall_seconds` 分别为仿真和墙钟用时，`routing.plans` 包含预演和实际动作产生的规划请求。

## 本地运行与回放

`./sim.sh --scripted --video` 生成本次运行的轨迹、统计、视频和本地回放页面。用 `--output` 指定空目录。使用 `--camera head` 可查看头部画面。给 `--agent-replay` 提供现有运行目录可以检查任务时间线。

## 首次配置

新检出时运行一次 `./sim.sh --setup`，从本机现成的 Python 3.12 环境复制依赖到独立的 `.sim-venv`。脚本从 `RUA_SOURCE`（默认 `项目根目录`）读取常用包，从 `X1_SOURCE`（需指定外部依赖根目录）下的 `piper_x1_teleop/.venv` 读取 MuJoCo 3.16 及其依赖。缓存写入本 worktree 的 `.cache/sim`。

[场景](x1_rua/sim/scene.py) 解析 [厂家 URDF](assets/ex001_robot.urdf)。设置 `X1_MODEL_DIR` 可指定包含 `mesh/` 的厂家模型目录，默认只读使用 `assets`。无需加载 X1-VLA 启动脚本。

## 控制与复现

仿真从微弯的无碰撞关节位启动。全零姿态在厂家碰撞网格中存在二、四号连杆干涉。回位以会话实测起点为准。

`step(action)` 每次推进 20 ms，内部执行 10 个 2 ms 物理步。输入和返回均为 14 维，依次为左臂六轴角度、左爪开度、右臂六轴角度、右爪开度，角度单位 rad，开度 0 到 1。省略动作时保持上次指令。`reset()` 重置道具、执行状态和计数。相机可用 `env.frame("head")` 读取 RGB-D 和内外参，两个腕部视角只提供 RGB 和标定。

重发保存的控制指令可以单独验证物理结果。下面的命令不把物体位置写回仿真。复核 GLM 时将文件路径换成对应实验的 `trajectory.npz`。

```bash
./sim.sh --python - <<'PY'
import numpy as np
from x1_rua.sim import CocktailEnv

with np.load("sim-output/运行目录/trajectory.npz") as trace, CocktailEnv(start_joints=[0,.05,-.10,.05,0,0]) as env:
    for command, opened in zip(trace["command"], trace["open_spout"], strict=True):
        env.step(command, open_spout=opened)
    print("入杯", env.in_cup(), "异常接触", env.collisions)
PY
```

`trajectory.npz` 还保存全场 `qpos`、实际双臂 `state`、壶杯中心、壶轴、双手持物判定、累计释放量、当前杯内数和异常接触计数。`report.json` 保存阶段时间和验收结果。

## 验收与局限

- 壶和杯是自由刚体，靠摩擦夹持。持物要求同侧两片指垫接触对应物体，且中心比桌面初始高度高至少 20 mm。摇酒期间逐帧检查两手持物及左臂关节余量。壶轴倾角峰值突出度至少 12°，相邻峰值间隔至少 0.24 秒，目标 3 次。摇酒次数、持物和关节余量另行记录。异常接触必须为零。
- 倾倒开始时显式打开壶口。壶轴接近水平或朝下时，从实际壶口沿壶轴发射最多 24 颗有质量的粒子，落点由重力、碰撞及杯内壁决定。按杯体局部坐标统计最终留存，底层 poured 字段沿用 90% 判据，完整任务的 success 要求 24/24 入杯。没有连续流体、晃荡、混合程度或真实毫升数模型。
- 另外两项要求是壶杯均直立接触桌面或桌垫，双手停稳。双臂无在执行的队列，关节速度连续 0.1 秒低于 0.02 rad/s，指爪速度低于 0.001 m/s，视为停稳。按 50 Hz 观察双臂之间、手臂与道具、台面、简化躯干和壶杯间的接触。指垫接触目标物体属于预期动作。同一手臂的自碰撞未建模，短于采样周期的碰撞可能漏记。
- 工位还检查以下几项。两爪实测开度均大于 0.95（`hands_open`）。从松爪位置起，两臂各自沿 −X 撤出 0.12 m，沿用到位容差 8 mm（`hands_retracted`，仅旧队列）。末帧各关节距起始角不超过 0.01 rad（`arms_home`）。报告的 `returned` 同时要求已出液、壶杯放稳和这三项通过。
- 指垫、容器、躯干和相机使用近似几何。伺服增益、重力补偿、负载和摩擦参数未做实机标定，仿真偏差无法代替持壶实测误差。这里的通过结果只适用于该仿真场景。
