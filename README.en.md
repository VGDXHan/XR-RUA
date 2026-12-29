<h1 align="center">XR-RUA: A Full-Duplex Interactive Robot Agent Framework with Real-Time Perception</h1>

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b>
  <br>
  <a href="#features">Features</a> · <a href="#quickstart">Quickstart</a> · <a href="#examples">Examples</a> · <a href="#documentation">Documentation</a>
</p>

<p align="center">
  <a href="docs/demos/2/RUA-合剪.mp4"><img src="docs/demos/2/preview.webp" width="100%" alt="The X1 keeps the cup in one hand and swaps cans with the other."></a>
  <br>
  <strong>Switching from Sprite to Coke mid-task</strong> · 8× motion · <a href="docs/demos/2/RUA-合剪.mp4">▶ Watch at normal speed (1:52)</a>
</p>

## Features

- **[Streaming code execution](x1_rua/agent/executor.py)**. Complete top-level Python statements can run as the response streams in. Compound statements wait for the full response.
- **[Real-time perception and asynchronous reasoning](x1_rua/agent/lookahead.py)**. Cameras and joint sensors keep updating the 3D scene while the model plans and the arms move.
- **[Asynchronous dual-arm control](#two-arms-one-scene)**. Each arm has its own queue across turns. A pour waits for both arms.
- **[Full-duplex interaction](x1_rua/agent/session.py)**. A follow-up message interrupts the current turn. The agent replans using your new instruction and the latest robot state.
- **[Dynamic skill loading](#adding-domain-specific-skills)**. A general-purpose model may lack the recipes or equipment procedures specific to your workplace. Write them into skill guides that the agent can load and combine as needed.

“Actually, make that a Coke.” The X1 is already holding a Sprite and a cup when the user changes the order. It keeps the cup in its right hand, puts the Sprite back, and picks up a Coke with its left.

XR-RUA lets you change a robot’s instructions while its arms are moving. The agent uses a live 3D view of the workspace to write Python commands. While the local controller moves the arms, the model can plan the next step.

<p align="center">
  <a href="docs/demos/1/RUA-合剪.mp4"><img src="docs/demos/1/preview.webp" width="100%" alt="The X1 picks up the can and cup with separate arms and tilts the can over the cup."></a>
  <br>
  <strong>Pouring a Coke with both arms</strong> · 8× preview · <a href="docs/demos/1/RUA-合剪.mp4">▶ Watch at normal speed (1:33)</a>
</p>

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

## Documentation

The following guides are in Chinese.

- **Hardware and simulation** &nbsp; [X1 deployment](DEPLOY.md) · [Workbench](WORKBENCH.md) · [Calibration](docs/标定参数.md) · [MuJoCo](SIMULATION.md)
- **Development** &nbsp; [Robot API](prompts/common/03_station.md) · [Skill guides](skills/) · [Session recovery](docs/会话与恢复.md)
- **Project** &nbsp; [Architecture diagram](docs/系统架构.html) (open locally) · [Third-party notices](THIRD_PARTY_NOTICES.md)
