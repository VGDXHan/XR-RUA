<p align="center">
  <img src="docs/media/xr-rua-hero.webp" width="100%" alt="XR-RUA in a Chinese riverside pavilion, a dual-arm robot with blue porcelain motifs pouring cola over ice">
</p>

<h1 align="center">
  <img src="docs/media/xr-rua-logo.svg" width="72%" alt="XR-RUA: A Full-Duplex Interactive Robot Agent Framework with Real-Time Perception" title="XR-RUA: A Full-Duplex Interactive Robot Agent Framework with Real-Time Perception">
</h1>

<p align="center">
  <strong>A Full-Duplex Interactive Robot Agent Framework with Real-Time Perception<br>
  Live 3D tracking · Mid-task replanning · Dual-arm obstacle avoidance · On-demand skills</strong>
</p>

<p align="center"><a href="README.md">简体中文</a> · <b>English</b></p>

<p align="center">
  <a href="DEPLOY.md"><img src="https://img.shields.io/badge/Robot-X2Robot%20X1-0F766E?style=flat-square" alt="X2Robot X1"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12"></a>
  <a href="ros2_ws/src/"><img src="https://img.shields.io/badge/ROS%202-Jazzy-22314E?style=flat-square" alt="ROS 2 Jazzy"></a>
  <a href="ros2_ws/src/x1_rua_moveit/"><img src="https://img.shields.io/badge/Planning-MoveIt%202-7C3AED?style=flat-square" alt="MoveIt 2"></a>
  <a href="SIMULATION.md"><img src="https://img.shields.io/badge/Simulation-MuJoCo-2563EB?style=flat-square" alt="MuJoCo"></a>
</p>

<p align="center">
  <a href="#demos">Demos</a> ·
  <a href="#features">Comparison</a> ·
  <a href="#timing">Timing</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#setup">Requirements</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#docs">Repository guide</a> ·
  <a href="#contributors">Contributors</a>
</p>

<a id="demos"></a>

## 🥤 Hardware demos

> **“Actually, make that a Coke.”** The X1 already has a Sprite in its left hand and a cup in its right. It keeps holding the cup, puts the Sprite back, and picks up a Coke.

<p align="center">
  <a href="docs/demos/2/RUA-合剪.mp4"><img src="docs/demos/2/preview.webp" width="100%" alt="The X1 keeps the cup in one hand and swaps cans with the other."></a>
  <br>
  <strong>Switching from Sprite to Coke mid-task</strong> · 8× motion · <a href="docs/demos/2/RUA-合剪.mp4">▶ Watch at normal speed (1:52)</a>
</p>

### Pouring and returning around an obstacle

**Watch the left arm from 0:14.** After the X1 puts the can and cup back, the planner detects that a link on the left gripper would hit the water bottle on the direct path home. The agent checks the route in stages with `dry_run=True`, raises the arm, then verifies the return path before moving past the bottle.

<p align="center">
  <a href="docs/demos/1/RUA-合剪.mp4"><img src="docs/demos/1/preview.webp" width="100%" alt="The X1 pours a drink, then raises its left arm to clear a water bottle on the way home. The video shows the robot, 3D scene and planning log together."></a>
  <br>
  <strong>Pouring and returning around an obstacle</strong> · <a href="docs/demos/1/RUA-合剪.mp4">▶ Watch the full demo (0:32)</a>
</p>

<a id="features"></a>

## ⚡ PEAR, OpenRUA, Fast-RUA and XR-RUA

**What can the model do while the arms are moving?** XR-RUA updates the 3D scene during motion and schedules each arm independently. During eligible motions, the model can draft the next step. If the user changes the order, the agent replans from fresh observations.

<p align="center">
  <a href="docs/media/xr-rua-comparison.en.svg"><img src="docs/media/xr-rua-comparison.en.svg" width="100%" alt="PEAR predicts pose deltas, OpenRUA writes ROS 2 programs, and Fast-RUA calls Python tools. XR-RUA combines statement streaming, live tracking, lookahead and independent arm schedules."></a>
</p>

For the workflows shown above, see [PEAR](https://arxiv.org/abs/2611.18562), [OpenRUA](https://github.com/terminalworld/OpenRUA), [Fast-RUA](https://roboterax.github.io/Fast-RUA/) and the [XR-RUA executor](x1_rua/agent/executor.py).

<a id="timing"></a>

## ⏱️ When do inference and motion overlap on the X1?

Across 34 completed runs in early GLM simulations, the median share of task time both arms spent waiting for the model was **27%**. Three excerpts from two X1 hardware runs show where XR-RUA can overlap work.

<p align="center">
  <a href="docs/media/xr-rua-timing.en.svg"><img src="docs/media/xr-rua-timing.en.svg" width="100%" alt="Serial illustration and XR-RUA hardware events. A grasp call started 493 ms early, drafting took 3.012 s during execution, and arm command windows overlapped by 564 ms."></a>
</p>

**Reading the chart.** The left column arranges the same intervals in sequence. The right preserves their logged timing, with overlaps in orange. Each row has its own scale. These intervals cannot be added together or used to infer end-to-end speedups over other projects.

<details>
<summary>Inspect event times and calculations for hardware runs A1 and B1</summary>

Times are in seconds from the start of each run. A1 and B1 are independent recordings.

| Excerpt | Logged events (seconds) | Measurement |
| --- | --- | --- |
| A1 · Turn 3 | `23.441579` right-arm `grasp` call starts, `23.934698` generation ends, `24.373571` first right-arm command sent | The call started **493 ms** before generation ended. The first command went out afterward. |
| A1 · Turns 3–4 | `23.939758` turn 4 draft starts, `26.951854` draft ready, `31.323536` turn 3 wait completes, `31.330064` draft adopted | All **3.012 s** of drafting fell within turn 3 execution. |
| B1 · Turns 2–4 | `19.922097` left arm submits final grasp segment, `20.634685` first right-arm lift command, `21.198488` left trajectory returns, `21.462838` right trajectory returns | The interval from the first right-arm command to the left trajectory returning was **564 ms**. |

The first row starts at 23 s in A1 and the third at 20 s in B1. The measurements come from software and controller events. Physical motion was not independently timed.

</details>

> **Watch the right hand.** When the user changes the order from Sprite to Coke, the X1 keeps hold of the cup while its left arm returns the Sprite and picks up a Coke. [▶ Watch the switch at normal speed (1:52)](docs/demos/2/RUA-合剪.mp4)

<details>
<summary>Execution conditions and source code</summary>

- **What can run early?** The [streaming executor](x1_rua/agent/executor.py) can submit complete top-level expressions and assignments. Loops and branches wait for the full response. Monitored calls require all arguments first.
- **Can a draft move the arms?** [Lookahead](x1_rua/agent/lookahead.py) only drafts code. The foreground turn can use it after the synchronous motion succeeds and the context and scene checks pass.
- **When do the arms synchronize?** [Each arm has its own queue](#two-arms-one-scene). The [coordinator](x1_rua/station/coordinator.py) checks both trajectories for conflicts and targets 50 Hz dispatch. A pour waits for both arms to reach their ready poses.
- **What happens when the user changes the order?** The [session manager](x1_rua/agent/session.py) interrupts the turn. The agent checks the [latest scene](x1_rua/station/scene.py), replans, and [loads skills as needed](#adding-domain-specific-skills).

</details>

<a id="architecture"></a>

## 🏗️ Full-duplex architecture and skill orchestration

<p align="center">
  <a href="docs/media/xr-rua-architecture.en.svg"><img src="docs/media/xr-rua-architecture.en.svg" width="100%" alt="XR-RUA full-duplex architecture and skill orchestration from RAP observations and model decisions through Python tools to ROS 2 perception, planning and control"></a>
</p>

In the drink swap, the [session manager](x1_rua/agent/session.py) interrupts the current turn when the new message arrives. The [next model request](x1_rua/agent/context.py) includes fresh observations so the agent can check the right hand’s grip and decide where to put the Sprite. Planning uses a snapshot while perception continues to update the scene.

[Open full-size diagram](docs/media/xr-rua-architecture.en.svg) · [Agent instructions](prompts/common/rap.md) · [Session and object recovery](docs/会话与恢复.md)

<a id="setup"></a>

## 📋 X1 requirements

| Component | What to prepare | Reference |
| --- | --- | --- |
| Workstation | Ubuntu 24.04 x86-64, graphical desktop, Python 3.12, NVIDIA GPU with BF16 support | [Deployment](DEPLOY.md) · [Python packages](requirements.txt) |
| Robot | X2Robot X1, SDK 1.0.9 wheel, SSH access to the ROS feedback container | [Configuration template](robot.example.sh) |
| Vision | Compatible SAM3 source and weights, LingBot-Depth v0.5 ViT-L weights | `weights/sam3/sam3.pt` and `weights/lingbot-depth/model.pt` |
| Motion | ROS 2 Jazzy, MoveIt 2, camera and tooling geometry matching your X1 | [Build script](deploy.sh) · [Calibration](docs/标定参数.md) |
| Model access | An OpenAI or GLM account with access to the selected model | [API key setup](set-api-key.sh) · [Switching models](DEPLOY.md#工作台) |

<a id="quickstart"></a>

## 🚀 Quickstart

### Clone and check the skills offline

Clone over SSH using a key with repository access. The offline check uses only Python 3.12 and its standard library. You can run it without the SDK, model weights, or API keys.

```bash
git clone git@github.com:VGDXHan/XR-RUA.git
cd XR-RUA
python3.12 -X utf8 -B -S -m unittest tests.test_skills
```

Expect `Ran 4 tests` and `OK`. The tests check the skill catalog, guides, and supporting data. For the drink demo, see [cup identification](skills/cup/SKILL.md) and [pouring](skills/pour/SKILL.md). If you add a skill, update the [expected catalog](tests/test_skills.py) as well.

### Set up the workstation

Follow the [X1 deployment guide](DEPLOY.md) to install system packages. Obtain the SDK, SAM3 source, and both sets of weights separately. Run the following commands from the project root on Ubuntu.

```bash
cp robot.example.sh robot.local.sh
```

Edit `robot.local.sh`. Set absolute paths for `X1_SDK_WHEEL` and `SAM3_SOURCE`. Point `RUA_SSH` and `RUA_SDK` at the same X1 and set `RUA_SDK_CONTAINER` to its container name. Give each robot a unique, stable `RUA_DEVICE_ID` to keep held-object records separate.

```bash
./deploy.sh
```

The script creates a local environment, installs dependencies, builds the planner, and runs tests without connecting to the robot. Look for `CUDA True` in the output.

### Preview a grasp offline

```bash
./run.sh --scene-demo
```

Select a grasp candidate in the virtual tabletop scene to inspect the arm’s approach path. This preview uses the local planner without connecting to an X1 or calling a model API.

> To run a full task in MuJoCo, first prepare the separate `.sim-venv` and local dependencies described in the [simulation guide](SIMULATION.md). Use `./sim.sh --workbench` to open the simulator. Starting a model-driven task calls an external service.

<a id="实机只读预检"></a>

### Connect to an X1

Verify the [calibration](docs/标定参数.md) against your cameras, grippers, and tooling, and rebuild with `native/build.sh` if you change the geometry. Then run the read-only hardware check.

```bash
./run.sh --preflight
```

Inspect `report.json` and `candidates.png` in `logs/preflight-x1-*/` for joint and gripper readings, camera timing, object masks, and depth coverage. This check sends no motion commands and does not validate trajectories or stopping distances.

> [!WARNING]
> Sending a task from the workbench can move both arms. Model responses take time, and an interruption cannot undo commands already sent. Keep the hardware emergency stop within reach. The VLM monitor cannot replace it.

### Start the workbench

Once you’ve checked the calibration and workspace, set your OpenAI API key.

```bash
./set-api-key.sh gpt
./run.sh
```

The workbench connects to the robot on startup. Check the 3D scene and camera views, then try “Describe the tabletop without moving.” The conversation panel shows generated code and execution feedback. See the [workbench guide](WORKBENCH.md) for details.

Model requests can send instructions, camera images, and robot state to your chosen provider. Keep keys, local configuration, and session logs private.

<a id="examples"></a>

## 🛠️ Examples

<a id="moveit-2-双臂异步规划"></a>

### Two arms, one scene

The [deployment script](deploy.sh) builds the ROS 2 interfaces and MoveIt 2 planning node. See the [workbench guide](WORKBENCH.md#moveit-2-双臂异步规划) for individual build steps and log locations.

The agent can submit both grasps in the same turn, using `can` and `cup` objects already located with `robot.find`. This snippet runs inside the agent's Python session and commands real motion on hardware.

```python
left = robot.grasp(can, "left", wait=False)
right = robot.grasp(cup, "right", wait=False)
```

Each call returns a ticket so the agent can check `left.status` and `right.status` in later turns. [MoveIt 2](ros2_ws/src/x1_rua_moveit/src/plan.cpp) plans each arm's path from a snapshot of the shared scene, and the [trajectory coordinator](x1_rua/station/coordinator.py) coordinates both arms on a shared 50 Hz clock and checks for conflicts before dispatch. Snapshot-based checks can miss collisions between samples or after the scene changes.

### When the monitor runs

The agent can ask a separate [vision-language model (VLM)](x1_rua/agent/monitor.py) to watch the cup approach the table. The monitor can adjust the vertical descent speed for that call (`contact=True`), and a stop request interrupts all active motions. Monitoring ends when the actions from that call finish, even if they span several turns.

The executor waits for all arguments before starting a monitored call. To allow [streaming execution](x1_rua/agent/executor.py), the model puts `"monitor": null` first in the Python tool arguments.

### Adding domain-specific skills

“Make me a number 7” only makes sense if you know the menu. Suppose a café serves premixed yuzu tea as number 7 and always uses a clear cup with ice. The café can put that rule in `skills/drink-07/SKILL.md`.

```markdown
---
name: Number 7 yuzu tea
description: Serve number 7 as premixed yuzu tea in a clear cup with ice.
---
Use the pitcher marked “Yuzu Tea”.
Follow the cup guide to identify a clear cup with ice. If you can't tell
whether the cup contains ice, ask a staff member before proceeding.
Once confirmed, follow the pouring guide.
```

The [catalog](x1_rua/skills.py) initially shows the agent each skill’s name and description. When a customer orders a number 7, the agent can read the café’s instructions, consult the reference photos in the [cup guide](skills/cup/SKILL.md), and follow the [pouring guide](skills/pour/SKILL.md).

If the café switches to serving number 7 without ice, edit the recipe. As long as the existing tools support the required actions, there’s no need to change the controller or retrain the model.

<a id="docs"></a>

## 📂 Repository guide

The supporting guides are in Chinese.

| Goal | Start here |
| --- | --- |
| Deploy the X1 and inspect feedback | [Deployment](DEPLOY.md) · [Workbench](WORKBENCH.md) · [Calibration](docs/标定参数.md) |
| Run a simulation or review a session | [MuJoCo guide](SIMULATION.md) · [Simulator](x1_rua/sim/) · [Session recovery](docs/会话与恢复.md) |
| Change agent behavior or add a task | [Agent](x1_rua/agent/) · [Prompt editor](prompts/README.md) · [Robot API](prompts/common/03_station.md) · [Skills](skills/) |
| Investigate perception, planning, or execution | [Station](x1_rua/station/) · [ROS 2 nodes](x1_rua/ros2/) · [MoveIt 2](ros2_ws/src/x1_rua_moveit/) · [Tests](tests/) |

<a id="contributors"></a>

## 🤝 Contributors

<p>
  <a href="https://github.com/VGDXHan" title="@VGDXHan"><img src="docs/media/contributors/VGDXHan.svg" width="64" height="64" alt="@VGDXHan"></a>
  <a href="https://github.com/loulouzy" title="@loulouzy"><img src="docs/media/contributors/loulouzy.svg" width="64" height="64" alt="@loulouzy"></a>
  <a href="https://github.com/fingt" title="@fingt"><img src="docs/media/contributors/fingt.svg" width="64" height="64" alt="@fingt"></a>
  <a href="https://github.com/kaijuTAT" title="@kaijuTAT"><img src="docs/media/contributors/kaijuTAT.svg" width="64" height="64" alt="@kaijuTAT"></a>
  <a href="https://github.com/MakerWang0629" title="@MakerWang0629"><img src="docs/media/contributors/MakerWang0629.svg" width="64" height="64" alt="@MakerWang0629"></a>
  <a href="https://github.com/Tongshiyan" title="@Tongshiyan"><img src="docs/media/contributors/Tongshiyan.svg" width="64" height="64" alt="@Tongshiyan"></a>
  <a href="https://github.com/usernamevvvy" title="@usernamevvvy"><img src="docs/media/contributors/usernamevvvy.svg" width="64" height="64" alt="@usernamevvvy"></a>
</p>
