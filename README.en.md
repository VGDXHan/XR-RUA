<h1 align="center">XR-RUA</h1>

<p align="center"><strong>A Full-Duplex Interactive Robot Agent Framework with Real-Time Perception</strong></p>

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b>
  <br>
  <a href="#features">Features</a> · <a href="#quickstart">Quickstart</a> · <a href="#examples">Examples</a> · <a href="#documentation">Documentation</a>
</p>

| [▶ Pouring a Coke with both arms · 1:33](docs/demos/1/RUA-合剪.mp4) | [▶ Switching from Sprite to Coke mid-task · 1:52](docs/demos/2/RUA-合剪.mp4) |
| :---: | :---: |
| [![The X1 picks up the can and cup with separate arms and tilts the can over the cup.](docs/demos/1/preview.webp)](docs/demos/1/RUA-合剪.mp4) | [![The X1 keeps hold of the cup while switching from Sprite to Coke.](docs/demos/2/preview.webp)](docs/demos/2/RUA-合剪.mp4) |

<p align="center"><sub>X2Robot X1 · 8× previews · Click either video to watch at normal speed</sub></p>

“Actually, make that a Coke.” In the second demo, the X1 is already holding a Sprite and a cup. It keeps the cup in its right hand, puts the Sprite back, and picks up a Coke with its left.

XR-RUA lets you change a robot’s instructions while its arms are moving. The agent uses a live 3D view of the workspace to write Python commands. While the local controller moves the arms, the model can plan the next step.

## Features

- **[Full-duplex interaction](x1_rua/agent/session.py)**. A follow-up message interrupts the current turn. The agent replans using your new instruction and the latest robot state.
- **[Real-time perception and asynchronous reasoning](x1_rua/agent/lookahead.py)**. Cameras and joint sensors keep updating the 3D scene while the model plans and the arms move.
- **[Streaming code execution](x1_rua/agent/executor.py)**. Complete top-level Python statements can run as the response streams in. Compound statements wait for the full response.
- **[VLM-based execution monitoring](#when-the-monitor-runs)**. A separate vision-language model can watch selected actions, adjust descent speed, or interrupt both arms.
- **[Asynchronous dual-arm control](#two-arms-one-scene)**. Each arm has its own queue across turns. A pour waits for both arms.
- **[Dynamic skill loading](#add-a-skill)**. The agent reads and combines guides on demand, such as [cup](skills/cup/SKILL.md) and [pour](skills/pour/SKILL.md).

## Quickstart

**Platform** &nbsp; X2Robot X1 · Ubuntu 24.04 (x86-64) · Python 3.12 · ROS 2 Jazzy · MoveIt 2

The workstation needs a graphical desktop and an NVIDIA GPU with BF16 support. Obtain the X1 SDK 1.0.9 wheel, SAM3 source and weights, and LingBot-Depth v0.5 ViT-L weights separately.

Follow the [X1 deployment guide](DEPLOY.md) to install system packages and set up SSH. Run the installation commands from the project root.

<details>
<summary>Show configuration and build commands</summary>

```bash
cp robot.example.sh robot.local.sh
```

In `robot.local.sh`, set the SDK wheel and SAM3 source paths, robot address, SSH alias, container name, and device ID. Place the weights at `weights/sam3/sam3.pt` and `weights/lingbot-depth/model.pt`, or set their paths in the same file.

```bash
./deploy.sh
```

This script builds the local environment along with the ROS 2 Jazzy and MoveIt 2 components, then runs local checks without connecting to the robot. Look for `CUDA True` in the output.

</details>

### Preview a grasp offline

```bash
./run.sh --scene-demo
```

The viewer opens a synthetic tabletop with a shaker and a cup. Select a grasp candidate to inspect its approach path. This preview uses the local planner without connecting to an X1 or calling a model API.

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

The workbench connects to the robot on startup. Model requests can send instructions, camera images, and robot state to your chosen provider. Keep keys, local configuration, and session logs private.

## Examples

<a id="moveit-2-双臂异步规划"></a>

### Two arms, one scene

The agent can submit both grasps in the same turn, using `can` and `cup` objects already located with `robot.find`. This snippet runs inside the agent's Python session and commands real motion on hardware.

```python
left = robot.grasp(can, "left", wait=False)
right = robot.grasp(cup, "right", wait=False)
```

Each call returns a ticket so the agent can check `left.status` and `right.status` in later turns. [MoveIt 2](ros2_ws/src/x1_rua_moveit/src/plan.cpp) plans each arm's path from a snapshot of the shared scene, and the [trajectory coordinator](x1_rua/station/coordinator.py) checks how the paths align in time before dispatching them.

### When the monitor runs

During a placement, the agent can have the [monitor](x1_rua/agent/monitor.py) watch the cup approach the table. The monitor can adjust the vertical descent speed for that call (`contact=True`), and a stop request interrupts all active motions. Monitoring ends when the actions from that call finish, even if they span several turns.

The executor waits for all arguments before starting a monitored call. To allow [streaming execution](x1_rua/agent/executor.py), the model puts `"monitor": null` first in the Python tool arguments.

### Add a skill

For a task that uses existing tools, add a file such as `skills/inventory/SKILL.md`.

```markdown
---
name: Tabletop inventory
description: List the cups and cans on the table without moving the arms.
---
Use the head camera to count visible cups and cans. If an object is partly
hidden and you can't identify it, describe where it is and what you can see.
```

The [catalog](x1_rua/skills.py) shows the model the name and description first. The model reads the instructions when it selects the skill. See [cup](skills/cup/SKILL.md) for an example with reference photos.

## Documentation

The following guides are in Chinese.

- **Hardware and simulation** &nbsp; [X1 deployment](DEPLOY.md) · [Workbench](WORKBENCH.md) · [Calibration](docs/标定参数.md) · [MuJoCo](SIMULATION.md)
- **Development** &nbsp; [Robot API](prompts/common/03_station.md) · [Skill guides](skills/) · [Session recovery](docs/会话与恢复.md)
- **Project** &nbsp; [Architecture diagram](docs/系统架构.html) (open locally) · [Third-party notices](THIRD_PARTY_NOTICES.md)
