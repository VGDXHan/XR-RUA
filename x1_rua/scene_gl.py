"""The scene as one 3D view with the mouse control of RViz. Drawing only, no robot or model access."""

from ctypes import CDLL, c_float, c_int, c_ubyte, c_uint
from dataclasses import replace
from itertools import pairwise
from math import cos, radians, sin

import numpy as np
from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt

from .config import ARMS
from .l0.geometry import mesh
from .l1.perception_view import PALETTE
from .l1.tracking import robot_boxes

# Azimuth and elevation of the eye in degrees, its distance and the point it looks at, in lift_link.
START = (212, 36, 1.20, (0.56, 0.02, 0.17))
BACKGROUND = "#f5f7f9"
TABLE, GRID = (0.90, 0.93, 0.95, 1), (0.796, 0.835, 0.882, 1)
ARM_COLORS = {"left": (0.56, 0.69, 0.82, 1), "right": (0.81, 0.70, 0.58, 1)}
TORSO = (0.42, 0.47, 0.50, 1)
OBSTACLE = (1.0, 0.51, 0.05, 1.0)
ROUTE = np.array([(0.12, 0.35, 0.86), (0.00, 0.61, 0.48)])  # from its start to its end
RIGHT_ROUTE = np.array([(0.27, 0.31, 0.82), (0.61, 0.26, 0.79)])
AXES = np.array([(0.84, 0.17, 0.16), (0.06, 0.54, 0.25), (0.13, 0.38, 0.86)])
POINT = 0.0055  # m, a little more than the spacing of the depth samples on the table

VERTEX = """
#version 120
attribute vec3 position; attribute vec3 normal; attribute vec4 color;
uniform mat4 mvp; uniform mat4 view; uniform float size;
varying vec4 shade; varying vec3 facing;
void main() {
    gl_Position = mvp * vec4(position, 1.0);
    gl_PointSize = clamp(size / gl_Position.w, 1.5, 7.0);
    shade = color; facing = mat3(view) * normal;
}"""
FRAGMENT = """
#version 120
varying vec4 shade; varying vec3 facing;
uniform bool lit; uniform bool dots;
void main() {
    if (dots && length(gl_PointCoord - vec2(0.5)) > 0.5) discard;
    float light = 1.0;
    if (lit) {
        vec3 n = normalize(facing);
        light = 0.30 + 0.48 * abs(n.z) + 0.30 * max(0.0, dot(n * sign(n.z), normalize(vec3(-0.4, 0.8, 0.5))));
    }
    gl_FragColor = vec4(shade.rgb * light, shade.a);
}"""


class GL:
    """The few calls Qt does not wrap, straight from the system library.

    The ROS environment brings its own PyQt5, whose OpenGL function modules do not match the one in .venv.
    """

    GL_LINES, GL_TRIANGLES, GL_POINTS, GL_FLOAT = 0x1, 0x4, 0x0, 0x1406
    GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT = 0x4000, 0x100
    GL_DEPTH_TEST, GL_BLEND, GL_MULTISAMPLE = 0xB71, 0xBE2, 0x809D
    GL_POINT_SPRITE, GL_VERTEX_PROGRAM_POINT_SIZE = 0x8861, 0x8642
    GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA = 0x302, 0x303

    def __init__(self):
        library = CDLL("libGL.so.1")
        for name, *types in (
            ("glClearColor", c_float, c_float, c_float, c_float), ("glClear", c_uint),
            ("glEnable", c_uint), ("glDisable", c_uint), ("glBlendFunc", c_uint, c_uint),
            ("glDepthMask", c_ubyte), ("glLineWidth", c_float), ("glDrawArrays", c_uint, c_int, c_int),
        ):
            call = getattr(library, name)
            call.argtypes, call.restype = types, None
            setattr(self, name, call)


def _vertices(points, color, normals=None):
    out = np.zeros((len(points), 10), np.float32)
    out[:, :3] = points
    if normals is not None:
        out[:, 3:6] = normals
    out[:, 6:] = color
    return out


def _faces(triangles, color):
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    return _vertices(triangles.reshape(-1, 3), color, np.repeat(normal, 3, 0))


def _cube():
    faces = []
    for axis in range(3):
        for sign in (-1, 1):
            a, b = np.eye(3)[(axis + 1) % 3], np.eye(3)[(axis + 2) % 3]
            corners = [sign * np.eye(3)[axis] + u * a + v * b for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            faces += [corners[i] for i in (0, 1, 2, 0, 2, 3)]
    return np.array(faces).reshape(-1, 3, 3)


def _tube(n=48):
    turn = np.linspace(0, 2 * np.pi, n + 1)
    low, high = (np.column_stack((np.cos(turn), np.sin(turn), np.full(n + 1, z))) for z in (-1, 1))
    faces = []
    for i in range(n):
        faces += [(low[i], low[i + 1], high[i + 1]), (low[i], high[i + 1], high[i])]
        faces += [((0, 0, 1), high[i], high[i + 1]), ((0, 0, -1), low[i + 1], low[i])]
    rims = [edge for ring in (low, high) for edge in pairwise(ring)]
    return np.array(faces, float), np.array(rims).reshape(-1, 3)


CUBE = _cube()
CUBE_EDGES = np.array([p for a in range(8) for bit in (1, 2, 4) if not a & bit for p in
                       ([(k >> i & 1) * 2 - 1 for i in range(3)] for k in (a, a | bit))], float)
TUBE, RIMS = _tube()


def _sphere():
    angle = np.linspace(0, 2*np.pi, 33)
    equator = np.c_[np.cos(angle), np.sin(angle), np.zeros_like(angle)]
    rings = [equator * np.cos(lat) + [0, 0, np.sin(lat)] for lat in np.linspace(-np.pi/2, np.pi/2, 17)]
    faces = [(a[i], b[i], b[i+1]) for a, b in pairwise(rings) for i in range(len(angle)-1)]
    faces += [(a[i], b[i+1], a[i+1]) for a, b in pairwise(rings) for i in range(len(angle)-1)]
    return np.asarray(faces), np.array(list(pairwise(equator))).reshape(-1, 3)


SPHERE, EQUATOR = _sphere()


def object_shapes(item, box):
    """The same primitive transforms used when exporting the MoveIt collision object."""
    if model := item.get("model"):
        for part in model.geometry.parts:
            yield part.shape, replace(box, center=(model.center + model.rotation @ part.center)[None],
                                      axes=(model.rotation @ part.rotation)[None], half=np.asarray(part.size) / 2)
    else:
        yield "cylinder" if box.cylinder else "box", box


def _placed(points, box):
    return (points * box.half) @ box.axes[0].T + box.center[0]


class Camera:
    """An orbit round a focal point. The drags move the scene under the cursor as in RViz."""

    def __init__(self):
        self.look(*START)

    def look(self, azimuth, elevation, distance, focus):
        self.azimuth, self.elevation, self.distance = azimuth, elevation, distance
        self.focus = np.array(focus, float)

    @property
    def basis(self):
        """Right, up and backward directions of the view."""
        a, e = radians(self.azimuth), radians(self.elevation)
        back = np.array([cos(e) * cos(a), cos(e) * sin(a), sin(e)])
        right = np.array([-sin(a), cos(a), 0])
        return right, np.cross(back, right), back

    @property
    def eye(self):
        return self.focus + self.basis[2] * self.distance

    def orbit(self, dx, dy):
        self.azimuth -= dx * 0.4
        self.elevation = float(np.clip(self.elevation + dy * 0.4, -89.9, 89.9))

    def shift(self, dx, dy, height):
        right, up, _ = self.basis
        self.focus += (up * dy - right * dx) * self.distance * 0.83 / height

    def zoom(self, steps):
        self.distance = float(np.clip(self.distance * 0.87**steps, 0.12, 6))

    def matrices(self, width, height):
        view, lens = G.QMatrix4x4(), G.QMatrix4x4()
        view.lookAt(*(G.QVector3D(*v) for v in (self.eye, self.focus, self.basis[1])))
        lens.perspective(45, width / height, 0.02, 12)
        return view, lens * view


class Annotations(W.QWidget):
    """Use Qt's raster text layer. GL glyph caches can outlive the Qt 5 offscreen context."""

    def paintEvent(self, event):
        scene = self.parentWidget()
        scene.write_annotations(G.QPainter(self), *scene.camera.matrices(self.width(), self.height()))


class SceneGL(W.QOpenGLWidget):
    def __init__(self, kin):
        super().__init__()
        shape = G.QSurfaceFormat()
        shape.setVersion(2, 1)
        shape.setDepthBufferSize(24)
        shape.setSamples(4)
        self.setFormat(shape)
        self.setMinimumSize(200, 130)
        self.setToolTip("左键旋转，滚轮或右键拖动缩放，中键或 Shift+左键平移，双击以该处为中心，双击空白处复位")
        self.kin = kin
        self.camera = Camera()
        self.parts = {}  # name: vertices still to be uploaded, or None once they are
        self.buffers = {}
        self.routes = {}
        self.labels = []
        self.hands = {}
        self.cloud = np.empty((0, 3))
        self.centers = np.empty((0, 3))
        self.only_obstacles = False
        self.message = "等待机器人画面"
        self.lines = []  # text and colour, written at the top
        self.status = ""
        self.annotations = Annotations(self)
        self.annotations.setAttribute(Qt.WA_TransparentForMouseEvents)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.annotations)

    def redraw(self):
        self.update()
        self.annotations.update()

    # What is shown

    def clear(self, message):
        self.message, self.lines, self.status = message, [], ""
        self.labels, self.hands, self.cloud = [], {}, np.empty((0, 3))
        self.centers = np.empty((0, 3))
        self.parts = {name: np.empty((0, 10), np.float32) for name in self.parts}
        self.routes.clear()
        self.redraw()

    def show_robot(self, row):
        """The arms at measured joints while the observation is unavailable."""
        self.clear("")
        self._robot(row, robot_boxes(self.kin, row, {}))
        self._table(None)

    def set_only_obstacles(self, checked):
        self.only_obstacles = checked
        self.redraw()

    def show_scene(self, packet):
        frame = packet.scene
        world = frame.world
        self.message = ""
        self.labels = []
        boxes = robot_boxes(self.kin, frame.row, world.held, stroke=world.stroke)
        self._robot(frame.row, boxes)
        self._table(world.table)
        self._points(*(packet.cloud if packet.cloud is not None else (frame.xyz, frame.colors)))
        self._obstacles(world.fixtures, packet.voxels)
        round_ = {key for arm, (key, *_) in world.held.items() if world.held_shapes.get(arm, "cylinder") == "cylinder"}
        held = [replace(b, cylinder=b.name in round_) for b in boxes if b.link == 8]
        self._objects(frame.items, {b.name: b for b in (*world.objects, *held)})
        self.parts["轨迹"] = self._route(packet.path)
        self._collision(packet.collision)
        self.redraw()

    def _points(self, points, colors):
        self.cloud = points
        self.parts["点云"] = _vertices(points, np.c_[colors / 255.0, np.ones(len(points))])

    def _robot(self, row, boxes):
        solid = [_faces(mesh("lift_link").reshape(-1, 3, 3), TORSO)]
        solid += [_faces(b.triangles(), ARM_COLORS[b.name.split(".")[0]])
                  for b in boxes if b.surface is not None and b.link != 8]
        self.parts["手臂"] = np.vstack(solid)
        lines = []
        for i, arm in enumerate(ARMS):
            tcp = self.kin.fk_and_jacobian(arm, row[i * 7 : i * 7 + 6])[0]
            self.hands[arm] = tcp[:3, 3]
            for axis, color in zip(tcp[:3, :3].T, AXES):
                lines.append(_vertices([tcp[:3, 3], tcp[:3, 3] + axis * 0.05], (*color, 1)))
        self.parts["坐标"] = np.vstack(lines)

    def _table(self, box):
        """The measured table top, or the ground of lift_link while no table is known. 0.1 m between lines."""
        if box is None:
            low, high, z = np.array([-0.2, -0.8]), np.array([1.2, 0.8]), 0.0
        else:
            span = abs(box.axes[0]) @ box.half
            low, high = np.maximum((box.center[0] - span)[:2], -1.2), np.minimum((box.center[0] + span)[:2], 1.6)
            z = box.center[0, 2] + box.half[2] - 0.006  # under the points seen on it
        corners = np.array([(low[0], low[1], z), (high[0], low[1], z), (high[0], high[1], z), (low[0], high[1], z)])
        self.parts["桌面"] = (_vertices(corners[[0, 1, 2, 0, 2, 3]], TABLE) if box is not None
                            else np.empty((0, 10), np.float32))
        lines = []
        for axis in range(2):
            for v in np.arange(np.ceil(low[axis] * 10), np.floor(high[axis] * 10) + 1) / 10:
                ends = np.full((2, 3), z + 0.001)
                ends[:, axis] = v
                ends[:, 1 - axis] = low[1 - axis], high[1 - axis]
                lines.append(ends)
        self.parts["网格"] = _vertices(np.vstack(lines), GRID)

    def _obstacles(self, fixtures, voxels=None):
        if voxels is None:
            self.centers = np.array([b.center[0] for b in fixtures]).reshape(-1, 3)
            half = np.array([b.half for b in fixtures])
        else:
            groups = [g for g in voxels if not g.owner and len(g.centers)]
            counts = np.array([len(g.centers) // 3 for g in groups], dtype=int)
            centers = np.concatenate([g.centers for g in groups]) if groups else np.empty(0)
            self.centers = centers.reshape(-1, 3)
            half = np.repeat([g.size / 2 for g in groups], counts)[:, None]
        if not len(self.centers):
            self.parts["障碍"] = np.empty((0, 10), np.float32)
            return
        cubes = CUBE[None] * half[:, None, None] + self.centers[:, None, None]
        self.parts["障碍"] = _faces(cubes.reshape(-1, 3, 3), OBSTACLE)

    def _objects(self, items, shapes):
        faces, edges = [np.empty((0, 10), np.float32)], [np.empty((0, 10), np.float32)]
        names = list(items)
        for name in (*names, *(key for key in shapes if key not in items)):
            box, item = shapes.get(name), items.get(name, {})
            if box is None:
                continue
            color = np.array(PALETTE[names.index(name) % len(PALETTE) if name in items else -1]) / 255
            faint = 0.18 if item.get("remembered") else 0.36
            for kind, part in object_shapes(item, box):
                solid, rims = {"sphere": (SPHERE, EQUATOR), "cylinder": (TUBE, RIMS), "box": (CUBE, CUBE_EDGES)}[kind]
                faces.append(_faces(_placed(solid.reshape(-1, 3), part).reshape(-1, 3, 3), (*color, faint)))
                edges.append(_vertices(_placed(rims, part), (*color, 1)))
            top = box.center[0] + [0, 0, (abs(box.axes[0]) @ box.half)[2] + 0.02]
            text = item.get("label") or name
            if "model" in item and item["model"].geometry.missing:
                text += " · 局部"
            self.labels.append((top, text + (" · 记忆位置" if item.get("remembered") else ""), color))
        self.parts["物体"], self.parts["物体边"] = np.vstack(faces), np.vstack(edges)

    @staticmethod
    def _route(path, gradient=ROUTE, progress=0):
        if path is None or len(path) < 2:
            return np.empty((0, 10), np.float32)
        along = np.linspace(0, 1, len(path))[:, None]
        color = np.c_[gradient[0] * (1 - along) + gradient[1] * along, np.ones(len(path))]
        lines = np.repeat(_vertices(path, color), 2, 0)[1:-1]
        if progress:
            lines[:2 * progress, 9] = np.linspace(0.18, 0.52, 2 * progress)
        return lines

    def show_routes(self, routes):
        """Each arm has its own immutable TCP path and the index reached on it."""
        for arm in ARMS:
            points, progress = routes.get(arm, (None, 0))
            previous, reached = self.routes.get(arm, (None, 0))
            if points is previous and progress == reached:
                continue
            gradient = RIGHT_ROUTE if arm == "right" else ROUTE
            self.parts[arm + "轨迹"] = self._route(points, gradient, progress)
            self.update()
        self.routes = routes.copy()

    def _collision(self, hit):
        if hit is None or hit.point is None:
            self.parts["碰撞"] = np.empty((0, 10), np.float32)
            return
        point = np.asarray(hit.point, float)
        cross = np.vstack([point + s * 0.035 * axis for axis in np.eye(3) for s in (-1, 1)])
        self.parts["碰撞"] = _vertices(cross, (1, 0.16, 0.24, 1))
        self.labels.append((point + [0, 0, 0.045], "碰撞", np.array([1, 0.42, 0.45])))

    # Drawing

    def initializeGL(self):
        self.gl = GL()
        self.program = G.QOpenGLShaderProgram(self)
        self.program.addShaderFromSourceCode(G.QOpenGLShader.Vertex, VERTEX)
        self.program.addShaderFromSourceCode(G.QOpenGLShader.Fragment, FRAGMENT)
        if not self.program.link():
            raise RuntimeError("三维视图着色器无法编译 " + self.program.log())
        self.context().aboutToBeDestroyed.connect(self._release)

    def _release(self):
        self.makeCurrent()
        for buffer, _ in self.buffers.values():
            buffer.destroy()
        self.buffers.clear()
        self.doneCurrent()

    def _upload(self):
        for name, data in self.parts.items():
            if data is None:
                continue
            if name not in self.buffers:
                buffer = G.QOpenGLBuffer(G.QOpenGLBuffer.VertexBuffer)
                buffer.create()
                self.buffers[name] = buffer, 0
            buffer = self.buffers[name][0]
            buffer.bind()
            raw = np.ascontiguousarray(data, np.float32).tobytes()
            buffer.allocate(raw, len(raw))
            buffer.release()
            self.buffers[name] = buffer, len(data)
            self.parts[name] = None

    def _draw(self, name, mode, *, lit=False, dots=False):
        buffer, count = self.buffers.get(name, (None, 0))
        if not count:
            return
        self.program.setUniformValue("lit", int(lit))
        self.program.setUniformValue("dots", int(dots))
        buffer.bind()
        for key, offset, size in (("position", 0, 3), ("normal", 12, 3), ("color", 24, 4)):
            self.program.enableAttributeArray(key)
            self.program.setAttributeBuffer(key, self.gl.GL_FLOAT, offset, size, 40)
        self.gl.glDrawArrays(mode, 0, count)
        buffer.release()

    def paintGL(self):
        gl = self.gl
        self._upload()
        view, mvp = self.camera.matrices(self.width(), max(1, self.height()))
        base = G.QColor(BACKGROUND)
        gl.glClearColor(base.redF(), base.greenF(), base.blueF(), 1)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        for flag in (gl.GL_DEPTH_TEST, gl.GL_BLEND, gl.GL_MULTISAMPLE, gl.GL_POINT_SPRITE, gl.GL_VERTEX_PROGRAM_POINT_SIZE):
            gl.glEnable(flag)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        self.program.bind()
        self.program.setUniformValue("mvp", mvp)
        self.program.setUniformValue("view", view)
        self.program.setUniformValue("size", float(POINT * self.height() * self.devicePixelRatioF() * 1.207))
        gl.glLineWidth(1)
        self._draw("桌面", gl.GL_TRIANGLES)
        self._draw("网格", gl.GL_LINES)
        if not self.only_obstacles:
            self._draw("点云", gl.GL_POINTS, dots=True)
        self._draw("手臂", gl.GL_TRIANGLES, lit=True)
        self._draw("障碍", gl.GL_TRIANGLES, lit=True)
        gl.glDepthMask(False)  # transparent bodies hide nothing behind them
        self._draw("物体", gl.GL_TRIANGLES, lit=True)
        gl.glDepthMask(True)
        gl.glLineWidth(2)
        self._draw("物体边", gl.GL_LINES)
        gl.glDisable(gl.GL_DEPTH_TEST)  # marks stay visible through the hand
        self._draw("坐标", gl.GL_LINES)
        gl.glLineWidth(3)
        self._draw("轨迹", gl.GL_LINES)
        for arm in ARMS:
            self._draw(arm + "轨迹", gl.GL_LINES)
        self._draw("碰撞", gl.GL_LINES)
        self.program.release()
        for flag in (gl.GL_BLEND, gl.GL_POINT_SPRITE, gl.GL_VERTEX_PROGRAM_POINT_SIZE):
            gl.glDisable(flag)

    def _place(self, mvp, point):
        """Pixel of a point in the scene, or None behind the eye."""
        spot = mvp.map(G.QVector4D(*point, 1))
        if spot.w() <= 0.02:
            return None
        return C.QPointF((spot.x() / spot.w() + 1) * self.width() / 2, (1 - spot.y() / spot.w()) * self.height() / 2)

    def write_annotations(self, p, view, mvp):
        p.setRenderHint(G.QPainter.Antialiasing)
        font = p.font()
        font.setPixelSize(12)
        p.setFont(font)
        for point, text, color in self.labels:
            if (spot := self._place(mvp, point)) is None:
                continue
            width = p.fontMetrics().horizontalAdvance(text) + 12
            chip = C.QRectF(spot.x() - width / 2, spot.y() - 20, width, 20)
            p.setPen(Qt.NoPen)
            p.setBrush(G.QColor(255, 255, 255, 238))
            p.drawRoundedRect(chip, 3, 3)
            p.setPen(G.QColor.fromRgbF(*np.clip(color, 0, 1)).darker(195))
            p.drawText(chip, Qt.AlignCenter, text)
        origin = C.QPointF(34, self.height() - 34)
        for axis, color, name in zip(np.eye(3), AXES, "XYZ"):
            turned = view.mapVector(G.QVector3D(*axis))
            end = origin + C.QPointF(turned.x(), -turned.y()) * 22
            p.setPen(G.QPen(G.QColor.fromRgbF(*color), 2))
            p.drawLine(origin, end)
            p.drawText(end + C.QPointF(turned.x() * 7 - 4, 4 - turned.y() * 7), name)
        room = self.width() - 24
        for i, (text, color) in enumerate(self.lines):
            text = p.fontMetrics().elidedText(text, Qt.ElideRight, room)
            line = C.QRectF(8, 8 + i * 21, p.fontMetrics().horizontalAdvance(text) + 8, 21)
            p.fillRect(line, G.QColor(255, 255, 255, 235))
            p.setPen(G.QColor(*color).darker(195))
            p.drawText(line.adjusted(4, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, text)
        p.setPen(G.QColor("#5e707c"))
        if self.message:
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
        else:
            text = " · ".join(filter(None, (self.status, "每格 100 mm")))
            p.drawText(self.rect().adjusted(0, 0, -10, -8), Qt.AlignRight | Qt.AlignBottom, text)
        p.end()

    # The mouse

    def mousePressEvent(self, event):
        self.last = event.pos()

    def mouseMoveEvent(self, event):
        step = event.pos() - self.last
        self.last = event.pos()
        if event.buttons() & Qt.MiddleButton or (
            event.buttons() & Qt.LeftButton and event.modifiers() & Qt.ShiftModifier
        ):
            self.camera.shift(step.x(), step.y(), self.height())
        elif event.buttons() & Qt.LeftButton:
            self.camera.orbit(step.x(), step.y())
        elif event.buttons() & Qt.RightButton:
            self.camera.zoom(-step.y() / 25)
        self.redraw()

    def wheelEvent(self, event):
        self.camera.zoom(event.angleDelta().y() / 120)
        event.accept()
        self.redraw()

    def mouseDoubleClickEvent(self, event):
        """Turn round the measured point nearest to the eye under the cursor, or start over where there is none."""
        _, mvp = self.camera.matrices(self.width(), self.height())
        lens = np.array(mvp.data()).reshape(4, 4).T
        points = self.centers if self.only_obstacles else np.vstack((self.cloud, self.centers))
        spots = np.c_[points, np.ones(len(points))] @ lens.T
        front = spots[:, 3] > 0.02
        pixels = (spots[front, :2] / spots[front, 3:] * [1, -1] + 1) / 2 * [self.width(), self.height()]
        near = np.flatnonzero(np.hypot(*(pixels - [event.x(), event.y()]).T) < 10)
        if len(near):
            hit = near[spots[front, 3][near].argmin()]
            self.camera.focus = points[front][hit].copy()
        else:
            self.camera.look(*START)
        self.redraw()
