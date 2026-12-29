"""Read only published simulator snapshots. Pipe numeric records to rclcpp."""

import argparse
import struct
import subprocess
import time

import numpy as np

from x1_rua.config import ARMS, ROOT
from x1_rua.l0.kinematics import DEFAULT_TCP_OFFSET, X1BimanualKinematics


def packet(file):
    with np.load(file, allow_pickle=False) as frame:
        xyz = frame["points"].astype("<f4")
        rgb = frame["colors"].astype("<u4")
        if xyz.shape != rgb.shape or xyz.shape[1:] != (3,):
            raise ValueError("invalid point cloud")
        rgba = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
        points = np.column_stack((xyz, rgba.view("<f4")))
        paths = [np.asarray(frame.get(a, []), dtype="<f8").reshape(-1, 6) for a in ARMS]
        header = struct.pack("<4I", len(xyz), len(paths[0]), len(paths[1]), int(frame["replay"]))
        state = np.asarray(frame["state"], dtype="<f8").reshape(14)
        boxes = [frame.get(k, np.zeros(6)) for k in ("table", "shaker", "cup")]
        return b"".join(
            [
                header,
                points.tobytes(),
                state.tobytes(),
                np.array(boxes, dtype="<f8").reshape(3, 6).tobytes(),
                *(p.tobytes() for p in paths),
            ]
        )


def send(folder, pipe):
    kin = X1BimanualKinematics()
    for arm in ARMS:
        pipe.write(kin.chains[arm].native_params.tobytes())
    pipe.write(DEFAULT_TCP_OFFSET.tobytes())
    last = data = None
    while True:
        file = max(folder.glob("[0-9]*.npz"), default=None)
        if file and file.resolve() == file:
            if file != last:
                data = packet(file)
                last = file
            pipe.write(data)
            pipe.flush()
        time.sleep(0.2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=str)
    parser.add_argument("--rviz", action="store_true")
    args = parser.parse_args()
    directory = (ROOT / args.directory / "map").resolve()
    if not directory.is_relative_to(ROOT) or not directory.is_dir():
        parser.error("选择项目内含 map/ 的仿真运行目录")
    processes = []
    try:
        node = subprocess.Popen(["native/ros.sh", "map"], stdin=subprocess.PIPE)
        processes.append(node)
        if args.rviz:
            processes.append(subprocess.Popen(["native/ros.sh", "rviz"]))
        send(directory, node.stdin)
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
