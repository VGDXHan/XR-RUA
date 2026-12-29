"""Replay sampled poses, strictly separate from stepping the physics."""

import time
from pathlib import Path

import mujoco
import numpy as np

from ..config import HZ
from .demo import STAGES
from .scene import DROPS


def set_frame(env, a, i):
    d, m = env.data, env.model
    d.qpos[:] = a["qpos"][i]
    d.ctrl[:] = env._ctrl(a["command"][i])
    d.time = i / HZ
    released = np.arange(DROPS) < a["released"][i]
    m.geom_rgba[env._bead_ids, 3] = released
    m.body_gravcomp[env._drop_ids] = ~released
    mujoco.mj_forward(m, d)


def view(env, a, markers):
    import glfw
    import mujoco.viewer

    cursor = 0.0
    paused = False
    total = len(a["qpos"])

    def key(code):
        nonlocal cursor, paused
        if code == glfw.KEY_SPACE:
            paused = not paused
        if code == glfw.KEY_R:
            cursor = 0.0
        if glfw.KEY_1 <= code <= glfw.KEY_8:
            cursor = markers.get(list(STAGES)[code - glfw.KEY_1], cursor)
        if code in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            paused = True
            cursor = np.clip(int(cursor) + (1 if code == glfw.KEY_RIGHT else -1), 0, total - 1)

    set_frame(env, a, 0)
    with mujoco.viewer.launch_passive(
        env.model, env.data, key_callback=key, show_left_ui=False, show_right_ui=False
    ) as viewer:
        viewer.cam.lookat[:] = [0.45, 0, 0.32]
        viewer.cam.azimuth = -150
        viewer.cam.elevation = -22
        viewer.cam.distance = 1.35
        last = time.monotonic()
        while viewer.is_running():
            now = time.monotonic()
            if not paused:
                cursor = (cursor + HZ * (now - last)) % total
            last = now
            with viewer.lock():
                set_frame(env, a, int(cursor))
            viewer.sync()
            time.sleep(1 / 90)


def shot(stage, seconds):
    if stage == "pick" and seconds > 1.8:
        return "pickup"
    if stage == "cup" and seconds > 2.2:
        return "glass"
    if stage == "shake":
        return "overview" if seconds < 4.5 else "side"
    if stage == "pour" or (stage == "return" and seconds < 1.9):
        return "pour"
    return "overview"


def stage_titles(policy):
    if policy == "reference":
        return STAGES
    # The model may approach both objects before it closes either gripper.
    return {**STAGES, "pick": "双臂抓取", "cup": "离桌试提"}


def write_video(env, a, markers, directory, camera="auto", *, policy="reference"):
    import av
    from PIL import Image, ImageDraw, ImageFont

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    zh = font.is_file()
    label = ImageFont.truetype(str(font) if zh else "DejaVuSans.ttf", 24)
    mono = ImageFont.truetype("DejaVuSansMono.ttf", 18)
    total = len(a["qpos"])
    titles = stage_titles(policy)
    stage = "pick"
    with av.open(str(directory / "cocktail.mp4"), "w", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=HZ // 2)
        stream.width, stream.height, stream.pix_fmt = 1280, 720, "yuv420p"
        stream.options = {"crf": "17", "preset": "veryfast"}
        for i in range(0, total, 2):
            set_frame(env, a, i)
            stage = next(k for k in reversed(markers) if i >= markers[k])
            name = shot(stage, (i - markers[stage]) / HZ) if camera == "auto" else camera
            if camera == "auto" and policy != "reference" and stage in ("pick", "cup"):
                name = "overview"
            im = Image.fromarray(env.render(name, 1280, 720))
            g = ImageDraw.Draw(im, "RGBA")
            g.rounded_rectangle((24, 24, 306, 80), radius=10, fill=(9, 22, 30, 218))
            g.text(
                (42, 51),
                f"X1  /  {list(STAGES).index(stage) + 1:02d}",
                font=mono,
                fill="#60e5c6",
                anchor="lm",
            )
            g.text((158, 50), titles[stage] if zh else stage, font=label, fill="white", anchor="lm")
            if policy != "reference":
                g.text(
                    (42, 101),
                    policy.upper(),
                    font=mono,
                    fill="white",
                    anchor="lm",
                    stroke_width=2,
                    stroke_fill="#101d24",
                )
            g.rounded_rectangle((1050, 24, 1256, 80), radius=10, fill=(9, 22, 30, 218))
            if stage in ("pour", "return", "release"):
                text = f"IN CUP   {a['caught'][i]:02d} / {DROPS}"
            elif stage in ("shake", "prepare"):
                text = f"J2   {a['state'][i, 1]:.3f} rad"
            else:
                text = f"SIM    {i / HZ:05.2f} s"
            g.text((1153, 51), text, font=mono, fill="white", anchor="mm")
            g.rectangle((0, 715, 1280 * (i + 2) / total, 720), fill="#4bd5b8")
            if stage == "pour" and a["caught"][i] in (10, 11):
                im.save(directory / "pour.jpg", quality=95)
            for packet in stream.encode(av.VideoFrame.from_image(im)):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def write_player(a, report, directory):
    import base64
    import json

    from ..tasks.cocktail.shake import JOINT_INSET_RAD

    rows = [
        [
            round(float(q[1]), 5),
            round(float(x[2]) * 1000),
            round(float(np.degrees(np.arccos(np.clip(axis[2], -1, 1)))), 1),
            *held.tolist(),
            int(inside),
            int(out),
            int(hits),
        ]
        for q, x, axis, held, inside, out, hits in zip(
            *(a[k] for k in ("state", "shaker", "axis", "holding", "caught", "released", "collisions")),
            strict=True,
        )
    ]
    titles = stage_titles(report.get("policy", "reference"))
    payload = json.dumps(
        {"stats": report, "data": rows, "titles": titles, "hz": HZ, "inset": JOINT_INSET_RAD},
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    html = Path(__file__).with_name("player.html").read_text()
    video = base64.b64encode((directory / "cocktail.mp4").read_bytes()).decode("ascii")
    (directory / "replay.html").write_text(html.replace("__DATA__", payload).replace("__VIDEO__", video))
