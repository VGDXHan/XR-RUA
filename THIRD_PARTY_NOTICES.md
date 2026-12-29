# 迁移来源

- Fast-RUA harness 的原生工具代理、结果类型、隔离内核、几何和视觉代码位于 `vendor/src/rua_harness`，许可与声明见 `vendor/LICENSE` 和 `vendor/NOTICE`。本地提取了 Python 和 finish 的工具描述，按 X1 实现更新双臂帮助，内核增加暂停轮询并修复错误日志文件关闭。双臂结果显示开度、effort 和接触估计，移动结果报告实测误差，实际执行与试算可达性分开表示。
- `x1_rua/manual.py` 的 Home 参考 X1-VLA 的 `x1_inference/initial_pose.py`、`initial_pose_worker.py` 和 `motion_worker.py`，使用本项目的升降目标与控制会话。
- SAM3 使用本机 Fast-RUA 配套实现和权重。许可见 `vendor/SAM3_LICENSE`。
- LingBot-Depth 的 mdm 推理代码来自本机 lingbot-depth 项目，原说明见 `vendor/LINGBOT_LEGAL.md`。
- X1 URDF 与许可位于 `assets`。X1-VLA 的 ROS 2 反馈与 SDK 适配来自 piper_x1_teleop。运动学、TF、摇酒规划分别提取自 x1_probes/kinematics_bimanual.py、x1_inference/bkfs_depth.py 和 x1_inference/shake_routine.py。已去除原路径依赖、训练、录制编辑和策略连接，保留执行所需部分。
- `skills/shake/recordings/摇酒.json` 为左臂摇酒动作示例。离线录制照片未随包分发。
- `x1_rua/sim/` 直接解析本仓库的 X1 URDF，运行时只读加载厂家 Quanta X1 SDK 网格，授权见 `assets/X2ROBOT_LICENSE`。双臂模型和指垫设计参考 X1-VLA 的 `piper_x1_teleop/teleop/mujoco_model.py` 与 `x1_probes/sim_bimanual_env.py`。本实现使用自由壶杯、独立接触和粒子计数。
- `assets/ex001_robot.urdf` 和 SDK 原始碰撞网格来自 X2Robot SDK 1.0.9 的 quanta_x1 机械资料包，许可见 `assets/X2ROBOT_LICENSE`。`assets/mesh/ex001_base_dvt1/` 和 `assets/mesh/ex001_6dof_arm_pvt1/` 来自现场 X1 部署的厂家描述包，对应 `assets/calibration/vendor.yaml`。`assets/calibration/local/` 保存本机实测修形的夹爪网格及辅助爪。
- 流式观察、执行记录和提前推理的设计参考 [PyRUA-Duplex](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/a99f7520256e656236c40364b8a224339b2d0cae/src/pyrualean/skydive)，X1 实现使用本项目隔离内核与设备反馈。
