from argparse import ArgumentParser

from x1_rua.config import CAMS, ROOT


def main():
    parser = ArgumentParser(description="X1-RUA 摇酒倒酒工作台")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--calibrate-gripper", action="store_true", help="打开双爪开度标定工具，手动连接实机")
    modes.add_argument("--scene-demo", action="store_true", help="离线合成场景与轨迹预演，不连接实机")
    modes.add_argument(
        "--prompts", action="store_true", help="打开本机提示词编辑服务，不加载模型或连接设备"
    )
    modes.add_argument("--observe", action="store_true", help="检查实机观测和相机标定，不接管控制")
    modes.add_argument("--preflight", action="store_true", help="实机只读检查反馈、桌面和壶杯候选")
    modes.add_argument("--preflight-photo", metavar="图片", help="仅在本地照片上核对二维候选，不连接实机")
    modes.add_argument("--find", metavar="目标", help="只读查询实机头部相机，输出 SAM3 掩膜和三维估计")
    modes.add_argument("--screenshot", action="store_true", help="保存未连接的工作台截图并退出")
    args = parser.parse_args()
    if args.calibrate_gripper:
        from x1_rua.gripper_calibration import launch

        return launch()
    if args.preflight or args.preflight_photo is not None:
        from x1_rua.preflight import run

        raise SystemExit(run(args.preflight_photo))
    if args.scene_demo:
        from x1_rua.demo import launch

        return launch()
    if args.prompts:
        from x1_rua.prompt_editor import serve

        return serve()
    if args.find:
        import time

        import cv2

        from x1_rua.l0.camera import RosCameras
        from x1_rua.l1.sam import Segmenter
        from x1_rua.l1.services import VisionServices
        from x1_rua.l1.vision import Vision

        segmenter = Segmenter()
        cameras = RosCameras()
        try:
            deadline = time.monotonic() + 12
            while True:
                try:
                    cameras.frame("head")
                    break
                except (RuntimeError, ValueError):
                    if cameras.proc.poll() is not None or time.monotonic() > deadline:
                        raise
                    time.sleep(0.1)
            vision = Vision(cameras, segmenter.find, lambda *a: None)
            masks = vision.find("head", args.find)
            print(masks)
            if not masks:
                print("当前画面未检出目标。")
                return
            frame = vision.scenes[masks[0].seq]
            from rua_harness.vision.overlay import render

            marked, _ = render(frame.rgb, cam="head", outlines=[(m.pixels, f"#{m.id}") for m in masks])
            path = ROOT / "logs" / time.strftime("find-%Y%m%d-%H%M%S.png")
            cv2.imwrite(str(path), cv2.cvtColor(marked, cv2.COLOR_RGB2BGR))
            print(path)
        finally:
            cameras.close()
        vision.completion = VisionServices().dense
        for mask in masks:
            print(f"#{mask.id}", vision.measure(mask))
    elif args.observe:
        from x1_rua.l0.device import X1

        device = X1()
        try:
            print("双臂", device.state())
            print(f"升降台 {device.height():.3f} m")
            for c in CAMS:
                frame = device.cameras.frame(c)
                print(c, frame.rgb.shape, "实时 TF" if frame.pose is not None else "RGB")
        finally:
            device.close()
    else:
        from x1_rua.gui import launch

        launch(ROOT / "logs/workbench.png" if args.screenshot else None)


if __name__ == "__main__":
    main()
