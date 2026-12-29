"""Read-only 3D monitor. Neither the viewer nor its camera controls step the world."""

from contextlib import contextmanager
from threading import Event, Thread

from ..config import HZ
from .scene import DROPS


@contextmanager
def live_view(env, policy):
    import glfw
    import mujoco.viewer

    if not glfw.init():
        raise RuntimeError("无法打开本机图形显示，请检查 DISPLAY")
    display = env.render_copy()
    stop = Event()
    with mujoco.viewer.launch_passive(
        display.model, display.data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0.45, 0, 0.26]
            viewer.cam.azimuth = -150
            viewer.cam.elevation = -22
            viewer.cam.distance = 1.40

        def refresh():
            while viewer.is_running() and not stop.is_set():
                with viewer.lock():
                    env.snapshot(display)
                    text = (
                        f"{display.tick / HZ:6.2f} s\n{display.stage.upper()}\n{display.in_cup()} / {DROPS}"
                    )
                viewer.set_texts((None, None, f"X1  /  {policy.upper()}\nSTAGE\nIN CUP", text))
                viewer.sync()
                stop.wait(1 / HZ)

        thread = Thread(target=refresh, name="sim-view")
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
