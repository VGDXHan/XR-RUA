"""MuJoCo simulation CLI. Cloud inference is opt-in."""

import argparse
import json
import os
import sys
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np

from ..config import ROOT
from .env import CocktailEnv
from .layouts import LAYOUTS, resolve_layout
from .live import live_view
from .replay import view, write_player, write_video
from .shake import DEFAULT_FORWARD_MM


def main():
    parser = argparse.ArgumentParser(description="X1 抓壶、摇酒和倒酒 · MuJoCo", allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--scripted",
        action="store_true",
        help="离线脚本策略，经 Agent、内核和实时仿真执行",
    )
    modes.add_argument(
        "--glm",
        action="store_true",
        help="使用智谱 GLM-5.3-Flash 决策，发送仿真图像和反馈，按量计费",
    )
    modes.add_argument("--agent-replay", type=Path, help="在桌面应用内回看已有仿真，不请求模型")
    parser.add_argument(
        "--workbench",
        action="store_true",
        help="打开原生 Agent 工作台，跟随仿真或浏览历史",
    )
    parser.add_argument("--max-turns", type=int, help="Agent 决策轮数上限，默认 24")
    parser.add_argument("--experiment", choices=("station",), help="调酒任务使用统一的 ROS 2 工位")
    parser.add_argument("--delay-ms", type=int, default=0, help="脚本倾倒轮后的决策延迟，毫秒")
    parser.add_argument("--task", choices=("cocktail",), default="cocktail")
    parser.add_argument("--video", action="store_true", help="渲染 MP4 和本地回放页面")
    parser.add_argument("--live", action="store_true", help="运行时打开实时三维窗口")
    parser.add_argument("--viewer", action="store_true", help="打开可自由转动的 MuJoCo 3D 回放")
    parser.add_argument(
        "--camera",
        choices=(
            "auto",
            "head",
            "left_wrist",
            "right_wrist",
            "overview",
            "side",
            "pour",
            "swing",
        ),
        default="auto",
    )
    parser.add_argument(
        "--shake-forward-mm",
        type=float,
        default=DEFAULT_FORWARD_MM,
        help="摇酒轨迹沿 lift_link 的 +X 前移，单位 mm，默认 %(default)g，0 保留原位置",
    )
    parser.add_argument("--output", type=Path, help="本工作区内的输出目录")
    parser.add_argument("--preview-frames", action="store_true", help=argparse.SUPPRESS)
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument(
        "--layout", default="default", help="调酒桌面场景：" + ", ".join(LAYOUTS) + " 或 random-整数种子"
    )
    layouts.add_argument(
        "--obstacles", dest="layout", action="store_const", const="single", help="使用壶侧单杯场景"
    )
    args = parser.parse_args()
    try:
        resolve_layout(args.layout)
    except ValueError as exc:
        parser.error(str(exc))
    agent = args.glm or args.scripted or not (args.workbench or args.agent_replay)
    args.scripted = agent and not args.glm
    if args.experiment is None:
        args.experiment = "station" if agent else "baseline"
    if agent and args.experiment != "station":
        parser.error("调酒仿真统一使用 station 感知与运动管线")
    if args.layout != "default" and not (agent and args.experiment == "station"):
        parser.error("偏置场景需要 --scripted 或 --glm 的 station 调酒任务")
    if not args.preview_frames and (args.workbench or args.agent_replay or (agent and args.live)):
        python = ROOT / ".venv/bin/python"
        if not python.is_file() or not python.resolve().is_relative_to(ROOT):
            parser.error("桌面应用需要 RUA 独立的 .venv")
        opts = [arg for arg in sys.argv[1:] if arg != "--workbench"]
        if args.agent_replay:
            directory = args.agent_replay.resolve()
            if not directory.is_relative_to(ROOT) or not (directory / "logs").is_dir():
                parser.error("请选择项目内含 logs 的仿真目录")
            opts = ["--replay", str(directory)]
        elif not agent:
            opts = []
        os.execv(python, [str(python), "-B", "-m", "x1_rua.sim.desktop", *opts])
    if args.max_turns is not None and (not agent or args.max_turns < 1):
        parser.error("--max-turns 需要 Agent 模式和正整数")
    if args.delay_ms < 0 or (args.delay_ms and not args.scripted):
        parser.error("延迟只适用于离线脚本，须为非负数")
    default = (
        ROOT
        / "sim-output"
        / datetime.now().strftime(("glm" if args.glm else "scripted") + "-%Y%m%d-%H%M%S-%f")
    )
    dest = (args.output or default).resolve()
    if not dest.is_relative_to(ROOT):
        parser.error("输出目录必须在 RUA worktree 内")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(dest.iterdir()):
        parser.error("Agent 仿真请指定空目录或省略 --output，以保留每次验收结果")
    print(f"仿真输出 · {dest}", flush=True)
    try:
        simulation = CocktailEnv(
            shake_forward_mm=args.shake_forward_mm,
            layout=args.layout,
            start_joints=(0, 0.05, -0.10, 0.05, 0, 0) if args.experiment == "station" else None,
        )
    except ValueError as exc:
        parser.error(str(exc))
    from ..model import MODEL
    from .monitor import preview
    from .rua import run_glm
    from .scripted import ScriptedPolicy

    policy = MODEL if args.glm else "scripted"
    model = None if args.glm else ScriptedPolicy(args.experiment, delay_ms=args.delay_ms)
    with simulation as env:
        # Stop preview snapshots before the video exporter reuses env.data.
        with (
            preview(env, dest, shared=args.experiment == "station") if args.preview_frames else nullcontext(),
            live_view(env, policy) if args.live else nullcontext(),
        ):
            trace = run_glm(env, dest, max_turns=args.max_turns or 24, policy=model, profile=args.experiment)
        report = trace.report(env)
        report.update(policy=policy, experiment=args.experiment, delay_ms=args.delay_ms)
        if args.scripted and report["agent"].get("interrupted_turns"):
            report.update(
                success=False,
                verdict="failed",
                error=report["error"] or "脚本存在未完成步骤，请检查 interrupted_turns",
            )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        (dest / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        if not env.tick:
            return 1
        a = trace.arrays()
        np.savez_compressed(dest / "trajectory.npz", **a)
        if args.video:
            write_video(env, a, trace.markers, dest, args.camera, policy=report["policy"])
            if not args.preview_frames:
                write_player(a, report, dest)
        if args.viewer:
            view(env, a, trace.markers)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
