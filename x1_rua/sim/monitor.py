"""Publish the latest overview to the native viewer without stepping physics."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Thread

from PIL import Image

from .map_data import INTERVAL, capture, save_cameras, save_scene


@contextmanager
def preview(env, directory, *, shared=False):
    replica = env.render_copy()
    env.preview_paths = {}
    stop = Event()

    def render():
        try:
            with replica:
                last = -INTERVAL
                while not stop.is_set():
                    if shared:
                        packet = env.station_snapshot
                        if packet is None or packet[0] == last:
                            stop.wait(0.01)
                            continue
                        last, scene, frames, plans = packet
                        index = max(0, last - 1)
                        save_cameras(replica, directory, index, frames=frames)
                        save_scene(scene, directory, index, plans)
                    env.snapshot(replica)
                    if not shared:
                        save_cameras(replica, directory, max(0, replica.tick - 1))
                    image = Image.fromarray(replica.render("overview", 960, 540))
                    with NamedTemporaryFile(dir=directory, delete=False) as stream:
                        temp = Path(stream.name)
                        try:
                            image.save(stream, format="JPEG", quality=88)
                            stream.flush()
                            temp.replace(directory / "preview.jpg")
                        finally:
                            temp.unlink(missing_ok=True)
                    if not shared and replica.tick - last >= INTERVAL:
                        try:
                            capture(
                                replica,
                                directory,
                                max(0, replica.tick - 1),
                                replica.preview_paths,
                            )
                        except (OSError, ValueError, RuntimeError) as exc:
                            print(f"感知地图未更新 · {exc}", flush=True)
                        last = replica.tick
                    if not shared:
                        stop.wait(1 / 12)
        except (RuntimeError, OSError, ValueError) as exc:
            print(f"仿真预览已停止 · {exc}", flush=True)

    worker = Thread(target=render, name="workbench-camera", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()
        env.preview_paths = None
        env.station_snapshot = None
