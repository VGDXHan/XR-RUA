"""Fixed glassware for the RGB-D station. Dimensions below are millimetres."""

import numpy as np

from .scene import DESK, TABLE_Z, camera, geom, node

GLASS = (0.69, 0.86, 0.91, 0.29)
EDGE = (0.89, 0.96, 1.0, 0.83)
GOLD = (0.86, 0.61, 0.26, 1.0)
INK = (0.075, 0.102, 0.104, 1.0)
LIQUORS = (
    (0.76, 0.32, 0.055, 0.85),
    (0.9, 0.68, 0.21, 0.7),
    (0.65, 0.85, 0.79, 0.48),
    (0.56, 0.10, 0.055, 0.8),
)


def _profile(asset, body, key, rings, color, *, collision=False, material="crystal", sides=32, power=1.0):
    """Revolve (radius, height) rings. The convex hull provides the external contact surface."""
    angles = np.linspace(0, 2 * np.pi, sides + 1)
    xy = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    xy[abs(xy) < 1e-9] = 0
    xy = np.sign(xy) * abs(xy) ** power
    vertices = []
    faces = []
    uv = []
    for i, (r, z) in enumerate(rings):
        vertices.extend(np.column_stack((xy * r, np.full(sides + 1, z))) / 1000)
        uv.extend(zip(angles / (2 * np.pi), np.full(sides + 1, 1 - i / (len(rings) - 1))))
        if i:
            for j in range(sides):
                a = (i - 1) * (sides + 1) + j
                b = a + sides + 1
                faces.extend(((a, a + 1, b), (b, a + 1, b + 1)))
    node(
        asset,
        "mesh",
        name=key,
        vertex=np.round(vertices, 7).ravel(),
        face=np.ravel(faces),
        texcoord=np.round(uv, 6).ravel(),
        inertia="shell",
    )
    node(
        body,
        "geom",
        name=key,
        type="mesh",
        mesh=key,
        rgba=color,
        material=material,
        contype=DESK if collision else 0,
        conaffinity=31 if collision else 0,
    )


def _disc(body, radius, bottom, top, color, name=None):
    contact = dict(name=name, mask=DESK, hits=31) if name else {}
    geom(
        body,
        "cylinder",
        (0, 0, (bottom + top) / 2000),
        (radius / 1000, (top - bottom) / 2000),
        color,
        material="crystal",
        **contact,
    )


def _glass(asset, body, key, r, h, index):
    # Thick base, open lip, inside wall, and a visible meniscus.
    liquid = LIQUORS[index % len(LIQUORS)]
    base = min(10, h * 0.105)
    foot = r * (0.72 if h < 85 else 0.88)
    fill = h * (0.43, 0.6, 0.32, 0.52)[index % 4]
    inner = foot - 2
    radius = inner + (r - foot) * fill / h
    _profile(
        asset,
        body,
        key,
        [(1, 0), (foot - 1, 0), (foot, 2), (r, h - 1), (r - 0.4, h), (r - 2, h), (inner, base), (1, base)],
        GLASS,
        collision=True,
    )
    _profile(asset, body, key + "_spirit", [(inner, base), (radius, fill), (1, fill)], liquid, sides=24)
    _profile(asset, body, key + "_lip", [(r + 0.1, h - 1.6), (r + 0.1, h), (r - 2, h)], EDGE)
    _disc(body, foot, 0, 2.5, (0.65, 0.77, 0.79, 0.8))
    # Narrow facets catch the light on the lower half of the glass.
    for angle in np.arange(12) * np.pi / 6:
        radius = foot + 0.23 * (r - foot)
        geom(
            body,
            "box",
            (radius * np.cos(angle) / 1000, radius * np.sin(angle) / 1000, h * 0.00023),
            (0.00055, 0.00068, h * 0.00018),
            (0.85, 0.97, 1.0, 0.48),
            euler=(0, np.arctan2(r - foot, h), angle),
            material="crystal",
        )


def _coupe(asset, body, key, r, h):
    _disc(body, r * 0.77, 0, 4, EDGE, key + "_foot")
    _disc(body, 3.8, 4, h * 0.61, EDGE, key + "_stem")
    _profile(
        asset,
        body,
        key,
        [
            (4, h * 0.61),
            (0.62 * r, 0.68 * h),
            (0.94 * r, 0.81 * h),
            (r, h),
            (r - 2, h),
            (0.94 * r - 2, 0.81 * h),
            (0.62 * r - 2, 0.68 * h),
            (2, 0.65 * h),
        ],
        GLASS,
        collision=True,
    )
    _profile(
        asset,
        body,
        key + "_wine",
        [
            (3, h * 0.65),
            (0.62 * r - 3, 0.70 * h),
            (0.94 * r - 3, 0.82 * h),
            (0.96 * r - 3, 0.89 * h),
            (1, 0.89 * h),
        ],
        (0.72, 0.075, 0.09, 0.86),
    )
    _profile(asset, body, key + "_lip", [(r + 0.1, h - 1.6), (r + 0.1, h), (r - 2, h)], EDGE)


def _bottle(asset, body, key, r, h, index):
    green = index % 2 == 0
    tint = (0.085, 0.36, 0.265, 0.78) if green else (0.52, 0.20, 0.046, 0.86)
    neck = 0.39 * r
    _profile(
        asset,
        body,
        key,
        [
            (1, 0),
            (0.89 * r, 0),
            (r, 0.045 * h),
            (r, 0.60 * h),
            (0.96 * r, 0.65 * h),
            (0.83 * r, 0.69 * h),
            (neck, 0.76 * h),
        ],
        tint,
        collision=True,
    )
    _disc(body, neck, h * 0.76, h * 0.94, tint, key + "_neck")
    _disc(body, r * 0.95, 2, h * 0.045, tint)
    _disc(body, neck * 1.05, h * 0.875, h * 0.94, GOLD)
    _disc(body, neck * 1.06, h * 0.89, h * 0.925, tint)
    _disc(body, neck * 1.10, h * 0.94, h, INK if green else GOLD, key + "_cap")
    _profile(
        asset,
        body,
        key + "_paper",
        [(r + 0.15, 0.15 * h), (r + 0.15, 0.56 * h)],
        (1, 1, 1, 1),
        material="gin" if green else "rum",
    )


def _serve(asset, world):
    # A low wooden tray with a raised rim and two tasting glasses.
    tray = node(world, "body", name="tray", pos=(0.874, -0.091, TABLE_Z))
    _profile(
        asset,
        tray,
        "ware_tray",
        [(1, 0), (86, 0), (91, 5), (92, 13), (85, 13), (82, 6), (1, 6)],
        (0.48, 0.26, 0.12, 1),
        collision=True,
        power=0.28,
        sides=48,
    )
    for i, y in enumerate((-0.043, 0.043)):
        name = f"ware_tasting_{i}"
        body = node(tray, "body", name=name, pos=(0, y, 0.006))
        _glass(asset, body, name, 23, 65, i)
    bucket = node(world, "body", name="ice_bucket", pos=(0.818, 0.402, TABLE_Z))
    _profile(
        asset,
        bucket,
        "ware_bucket",
        [(1, 0), (66, 0), (81, 122), (77, 122), (62, 6), (1, 6)],
        (0.68, 0.67, 0.64, 1),
        collision=True,
        material="inox",
    )
    for y in (-0.081, 0.081):
        geom(bucket, "capsule", (0, y, 0.092), (0.004, 0.027), (0.33, 0.32, 0.31, 1), euler=(0, 1.57, 0))
    _profile(asset, bucket, "ice_lip", [(81, 119), (81, 122), (77, 122)], EDGE)
    rng = np.random.default_rng(174)
    for i in range(40):
        angle = i * 2.4
        r = 0.049 * np.sqrt(rng.random())
        geom(
            bucket,
            "box",
            (r * np.cos(angle), r * np.sin(angle), 0.024 + 0.0019 * i),
            (0.013, 0.014, 0.013),
            (0.75, 0.9, 0.96, 0.68),
            euler=rng.random(3) * 3,
            material="crystal",
        )


def furnish(asset, world, slots, service):
    node(asset, "material", name="crystal", specular=0.95, shininess=0.72)
    overview = world.find("camera[@name='overview']")
    world.remove(overview)
    camera(world, "overview", (1.68, 0.585, 0.985), (0.636, 0.0, 0.237), 39.5)
    node(asset, "texture", name="walnut", type="cube", builtin="flat", width=512, height=512)
    node(asset, "material", name="wood", texture="walnut", specular=0.25, shininess=0.3)
    table = world.find("geom[@name='table']")
    table.set("material", "wood")
    table.set("rgba", "1 1 1 1")
    for name in ("gin", "rum"):
        node(asset, "texture", name=name, type="2d", builtin="flat", width=768, height=256)
        node(asset, "material", name=name, texture=name, specular=0.10)
    if service:
        world.find("geom[@name='mat']").set("size", ".35 .411 .0015")
        world.find("geom[@name='mat']").set("rgba", ".32 .34 .34 1")
        _serve(asset, world)
    index = 0
    for slot, (x, y, w, depth, h) in slots:
        # Rows of glasses replace long walls. Each piece fits its own slot.
        span, width = max(w, depth), min(w, depth)
        count = max(1, int(span / (width + 4)))
        pitch = span / count
        for j in range(count):
            offset = (j - (count - 1) / 2) * pitch
            pos = ((x + offset * (w >= depth)) / 1000, (y + offset * (w < depth)) / 1000, TABLE_Z)
            key = slot if j == 0 else f"{slot}_{j}"
            if service and abs(pos[1]) > 0.411:
                pos = (*pos[:2], TABLE_Z - 0.003)
            body = node(world, "body", name=key, pos=pos, euler=(0, 0, -0.87))
            radius = min(width, pitch - 2, 80) / 2
            if h >= 160:
                _bottle(asset, body, key, radius, h, index)
            elif h >= 120 and width >= 70:
                _coupe(asset, body, key, radius, h)
            else:
                _glass(asset, body, key, radius, h, index)
            index += 1


def paint_textures(model):
    """Wrap small paper labels around the bottles before the first render."""
    from PIL import Image, ImageDraw, ImageFont

    tex = model.texture("walnut")
    size = int(tex.width[0])
    y, x = np.mgrid[:size, :size] / size
    rng = np.random.default_rng(42)
    grain = x + 0.006 * np.sin(16 * y + 11 * x) + 0.003 * np.cos(9 * y - 30 * x)
    tone = 1 + 0.055 * np.sin(670 * grain) + 0.035 * np.sin(219 * grain) + 0.048 * np.cos(71 * grain)
    tone += rng.normal(0, 0.024, x.shape)
    pixels = (tone[..., None] * [112, 76, 55]).astype(np.uint8)
    start = int(tex.adr[0])
    model.tex_data[start : start + pixels.size * 6] = np.tile(pixels.ravel(), 6)
    for name, title, accent in (("gin", "GIN", "#13524a"), ("rum", "RUM", "#71311a")):
        tex = model.texture(name)
        image = Image.new("RGB", (768, 256), "#f2e7cd")
        draw = ImageDraw.Draw(image)
        for x in (192, 576):
            draw.rounded_rectangle((x - 173, 10, x + 173, 245), 10, outline=accent, width=5)
            draw.rectangle((x - 156, 24, x + 156, 232), outline="#b38b43", width=3)
            for y, text, size in ((58, "X 1   /   B A R", 27), (127, title, 82), (201, "SMALL BATCH", 22)):
                draw.text(
                    (x, y),
                    text,
                    font=ImageFont.truetype("DejaVuSerif-Bold.ttf", size),
                    anchor="mm",
                    fill=accent,
                )
        start = int(tex.adr[0])
        model.tex_data[start : start + image.width * image.height * 3] = np.asarray(image).ravel()


def vessels(asset, shaker, cup):
    """Render the workpieces separately from their calibrated contact surfaces."""
    node(asset, "texture", name="brushed", type="2d", builtin="flat", width=512, height=256)
    node(asset, "material", name="inox", texture="brushed", specular=0.94, shininess=0.55)
    node(asset, "material", name="sleeve", specular=0.12, shininess=0.45)
    node(asset, "material", name="pet", specular=0.94, shininess=0.8)
    bright = (1.0, 1.0, 1.0, 1.0)
    steel = (0.79, 0.79, 0.77, 1)
    rubber = (0.045, 0.041, 0.039, 1.0)
    # Rounded steel base, rubber grip, flared double-wall lip and open interior.
    _profile(
        asset,
        shaker,
        "body_steel",
        [
            (1, -92),
            (31, -92),
            (33, -91),
            (34, -88),
            (34, 33),
            (35, 61),
            (36, 78),
            (37, 86),
            (36.5, 87),
            (35.4, 87),
            (34, 78),
            (32, 40),
            (31, -85),
            (1, -85),
        ],
        bright,
        material="inox",
        sides=80,
    )
    _profile(
        asset,
        shaker,
        "grip",
        [(33, -49), (34.4, -48), (34.4, 14), (34, 15)],
        rubber,
        material="sleeve",
        sides=64,
    )
    for z in range(-46, 14, 9):
        geom(
            shaker,
            "cylinder",
            (0, 0, z * 0.001),
            (0.03455, 0.00032),
            (0.08, 0.076, 0.07, 1),
            material="sleeve",
        )
    # Partial cover and recessed spout, aligned with the fluid emission site.
    for i in range(18):
        x = (i + 0.5) * 0.002
        y = np.sqrt(0.036**2 - x**2)
        geom(shaker, "box", (x, 0, 0.086), (0.00101, y, 0.00075), steel, material="pet")
    _profile(
        asset,
        shaker,
        "spout",
        [(24, 86), (22, 93), (13, 100), (10, 103), (10, 120), (9.5, 121), (8.5, 121), (8.5, 104), (1, 100)],
        bright,
        material="inox",
        sides=56,
    )
    _profile(
        asset,
        cup,
        "clear_wall",
        [
            (1, -54),
            (28, -54),
            (30, -53),
            (31, -48),
            (33, 6),
            (34, 48),
            (34, 54),
            (33.1, 54),
            (33, 48),
            (32, 6),
            (30, -48),
            (28, -51),
            (1, -51),
        ],
        (0.89, 0.91, 0.93, 0.18),
        material="pet",
        sides=64,
    )
    _profile(
        asset,
        cup,
        "rolled_lip",
        [(33, 51), (35, 52), (35.5, 54), (35, 55), (33, 55), (32.8, 53)],
        (0.96, 0.96, 0.95, 0.77),
        material="pet",
        sides=64,
    )
    for i, (z, r) in enumerate([(-52, 30), (-48, 31), (43, 34), (48, 34)]):
        _profile(
            asset,
            cup,
            "rib_" + str(i),
            [(r, z - 1), (r + 0.4, z), (r, z + 0.6)],
            (0.96, 0.94, 0.90, 0.38),
            material="pet",
            sides=64,
        )


def brush(model):
    """Long reflections of the work lights and finely streaked brushed steel."""
    tex = model.texture("brushed")
    y, x = np.mgrid[:256, :512]
    rng = np.random.default_rng(28)
    angle = x * np.pi / 256
    tone = 0.54 + 0.15 * np.sin(6 * angle) + 0.11 * np.cos(11 * angle)
    tone += 0.38 * np.maximum(0.0, np.cos(9 * angle)) ** 8 + 0.14 * np.cos(3 * angle)
    tone += rng.normal(0, 0.034, (1, 512)) + rng.normal(0, 0.015, x.shape) + 0.04 * np.sin(y / 27)
    pixels = np.clip(tone[:, :, None] * [248, 245, 242], 0, 255).astype(np.uint8)
    start = int(tex.adr[0])
    model.tex_data[start : start + pixels.size] = pixels.ravel()


def studio(asset, world):
    """Neutral work surface and distant cabinetry, outside the reachable workspace."""
    node(asset, "texture", name="rubber", type="cube", builtin="flat", width=512, height=512)
    node(asset, "material", name="worktop", texture="rubber", specular=0.11, shininess=0.18)
    mat = world.find("geom[@name='mat']")
    mat.set("material", "worktop")
    mat.set("rgba", "1 1 1 1")
    # Soft cabinetry and brushed handles behind the workcell.
    geom(world, "box", (2.05, 0, 0.25), (0.03, 2.0, 1.55), (0.59, 0.59, 0.56, 1))
    geom(world, "box", (1.68, 0, -0.25), (0.26, 1.85, 0.32), (0.21, 0.22, 0.23, 1))
    geom(world, "box", (1.68, 0, 0.094), (0.29, 1.87, 0.024), (0.65, 0.59, 0.52, 1))
    for i in range(-4, 5):
        y = 0.404 * i
        geom(world, "box", (1.407, y, -0.236), (0.013, 0.199, 0.302), (0.64, 0.62, 0.59, 1))
        geom(world, "capsule", (1.386, y, 0.015), (0.006, 0.071), (0.29, 0.28, 0.26, 1), euler=(1.5708, 0, 0))


def surface_texture(model):
    tex = model.texture("rubber")
    y, x = np.mgrid[:512, :512]
    rng = np.random.default_rng(42)
    tone = (
        1
        + 0.022 * np.sin(y * 0.8) * np.cos(x * 0.8)
        + 0.017 * np.cos(0.04 * y)
        + rng.normal(0, 0.043, x.shape)
    )
    pixels = np.clip(tone[:, :, None] * [84, 84, 84], 0, 255).astype(np.uint8)
    start = int(tex.adr[0])
    model.tex_data[start : start + pixels.size * 6] = np.tile(pixels.ravel(), 6)
