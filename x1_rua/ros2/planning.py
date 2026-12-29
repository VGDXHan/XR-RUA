"""Plan-only client of the MoveIt node for the X1 station. No controller or SDK access."""

from dataclasses import replace
from functools import cache
from itertools import product
from threading import Event
from time import monotonic

import numpy as np
from geometry_msgs.msg import Point, Pose, Quaternion
from moveit_msgs.msg import (
    AllowedCollisionEntry,
    AttachedCollisionObject,
    CollisionObject,
    Constraints,
    GenericTrajectory,
    JointConstraint,
    OrientationConstraint,
    PlanningScene,
)
from rclpy.action import ActionClient
from rclpy.duration import Duration
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from x1_rua_interfaces.action import PlanPath
from x1_rua_interfaces.msg import Grasp, Voxels
from x1_rua_interfaces.srv import CheckPath

from ..config import ARMS, GRIPPER_FULL_OPEN, HZ
from ..l0 import aperture, motion
from ..l0.device import Paused
from ..l0.geometry import Check, _finger_parts, contact_links
from ..l0.joint_planner import _rate_ratio
from ..l0.planner import RouteBlocked
from ..l1.object_geometry import Primitive, held_geometry
from ..l1.plan_view import show_request

HELD_EASE = 0.002  # taken off a held body on every side, the table is measured to about this much
SEARCH_S = 20.0  # limit for choosing a grasp with the paths to it, and for moving both arms at once
CANCEL_S = 2.0  # a stopped search ends within 1.5 s. Until then the node takes no other goal for that arm
ROUTE_S = 0.2  # spacing of the poses that stand for the route of the other arm
NAMES = {a: [f"{a}_arm_joint{i}" for i in range(1, 7)] for a in ARMS}


def pose(xyz, rot):
    x, y, z = map(float, xyz)
    a, b, c, w = Rotation.from_matrix(rot).as_quat().tolist()
    return Pose(position=Point(x=x, y=y, z=z), orientation=Quaternion(x=a, y=b, z=c, w=w))


def collision(key, center, rotation, parts, frame="lift_link", *, ease=0.):
    """One MoveIt ID. Local shapes stay fixed when the body changes its parent frame."""
    msg = CollisionObject(id=key, operation=CollisionObject.ADD)
    msg.header.frame_id = frame
    msg.pose = pose(center, rotation)
    for part in parts:
        # Keep compound sections joined. The existing table allowance applies
        # to single envelopes, never to the full bodies used between hands.
        size = np.asarray(part.size) - (2 * ease if len(parts) == 1 else 0)
        dx, dy, dz = np.maximum(size, 1.0e-5).tolist()
        if part.shape == "cylinder":
            kind, dimensions = SolidPrimitive.CYLINDER, [dz, max(dx, dy) / 2]
        elif part.shape == "sphere":
            kind, dimensions = SolidPrimitive.SPHERE, [dx / 2]
        else:
            kind, dimensions = SolidPrimitive.BOX, [dx, dy, dz]
        msg.primitives.append(SolidPrimitive(type=kind, dimensions=dimensions))
        msg.primitive_poses.append(pose(part.center, part.rotation))
    return msg


@cache
def _pad_offset(jaw):
    mid, half, *_ = _finger_parts(jaw)["pad"]
    return float(mid[1]), float(half[1])


def fingers(arm, ratio, stroke):
    gap = ratio * stroke if stroke is not None else aperture.width(float(ratio))
    for jaw, sign in (("left", 1), ("right", -1)):
        mid, half = _pad_offset(jaw)
        offset = sign * gap / 2 if stroke is not None else sign * (gap / 2 + half) - mid
        yield f"{arm}_arm_gripper_{jaw}_joint", float(offset)


def model_joints(row, body, stroke=None):
    """Joint values shared by robot_state_publisher and MoveIt's planning scene."""
    joints = dict(body)
    for i, arm in enumerate(ARMS):
        joints.update(zip(NAMES[arm], row[i * 7 : i * 7 + 6].tolist()))
        ratio = float(row[i * 7 + 6])
        joints[arm + "_arm_gripper"] = ratio * GRIPPER_FULL_OPEN
        joints.update(fingers(arm, ratio, stroke))
    return joints


def scene_message(row, world, targets=None, *, label="", arms_only=False, full_held=False):
    """One shared observation, including the other arm and objects in either grasp."""
    scene = PlanningScene(name=label)
    joints = model_joints(row, world.body_joints, world.stroke)
    contacts = {}
    attached = {key for key, _, _ in world.held.values()}
    for arm in ARMS:
        pads = contact_links(arm)
        if targets and targets.get(arm) and any(b.name == targets[arm] for b in world.objects):
            contacts[targets[arm]] = pads
        if arm in world.held:
            key, local, _ = world.held[arm]
            link = arm + "_arm_link6"
            parts = held_geometry(world, arm).parts
            body = collision(
                key, local[:3, 3], local[:3, :3], parts, link, ease=0. if arms_only or full_held else HELD_EASE,
            )
            scene.robot_state.attached_collision_objects.append(
                AttachedCollisionObject(link_name=link, object=body, touch_links=pads)
            )
    scene.robot_state.joint_state = JointState(name=list(joints), position=list(joints.values()))
    if arms_only:
        return scene
    for box in (world.table, *world.objects):
        if box is None or box.name in attached:
            continue
        model = world.models.get(box.name)
        parts = model.geometry.parts if model else (Primitive("cylinder" if box.cylinder else "box", (0, 0, 0), 2 * box.half),)
        scene.world.collision_objects.append(collision(box.name, box.center[0], box.axes[0], parts))
    for owner, edge in world.edge_returns.items():
        if owner in contacts and len(edge) and owner not in attached:
            contacts[f"edge_{owner}"] = contacts[owner]
    if contacts:
        matrix = scene.allowed_collision_matrix
        names = sorted(set(contacts).union(*contacts.values()))
        matrix.entry_names = names
        matrix.entry_values = [
            AllowedCollisionEntry(
                enabled=[a in contacts.get(b, ()) or b in contacts.get(a, ()) for b in names]
            )
            for a in names
        ]
    return scene


def voxels(world):
    """Obstacles and the edge returns of each target, which the planner stores as octrees."""
    from ..l1.occupancy import VOXEL

    def cubes(owner, centers):
        return Voxels(owner=owner, size=VOXEL, centers=np.asarray(centers, np.float32).ravel().tolist())

    held = {body[0] for body in world.held.values()}
    out = [cubes("", [b.center[0] for b in world.fixtures])] if world.fixtures else []
    # Older recorded observations store a reduced cloud instead of the station's voxels.
    for owner, points in [("", world.obstacles.data), *world.edge_returns.items()]:
        if owner not in held and len(points):
            out.append(cubes(owner, (np.unique(np.floor(points / VOXEL), axis=0) + 0.5) * VOXEL))
    return out


def _names(arms):
    return [name for arm in arms for name in NAMES[arm]]


def _start(row, arms):
    return np.concatenate([row[7 * ARMS.index(a) : 7 * ARMS.index(a) + 6] for a in arms])


def _joint_constraints(names, destination):
    return Constraints(
        joint_constraints=[
            JointConstraint(
                joint_name=k,
                position=float(q),
                tolerance_above=1e-6,
                tolerance_below=1e-6,
                weight=1.0,
            )
            for k, q in zip(names, destination, strict=True)
        ]
    )


def sample(trajectory, arm, start):
    """Time-preserving conversion of the named MoveIt trajectory to X1 ticks."""
    names = trajectory.joint_names
    expected = NAMES[arm] if isinstance(arm, str) else _names(arm)
    if sorted(names) != sorted(expected) or not trajectory.points:
        raise ValueError("MoveIt 轨迹关节或采样点不完整")
    cols = [names.index(n) for n in expected]
    t = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1.0e-9 for p in trajectory.points])
    if any(len(p.positions) != len(cols) for p in trajectory.points):
        raise ValueError("MoveIt 轨迹采样点缺少关节")
    q = np.array([p.positions for p in trajectory.points])[:, cols]
    if t[0] != 0 or (np.diff(t) <= 0).any() or not np.isfinite(q).all() or np.max(abs(q[0] - start)) > 0.01:
        raise ValueError("MoveIt 时间序列或轨迹起点无效")
    # Stretch the time axis uniformly. Never execute a short final interval as a full-speed step.
    ticks = max(1, int(np.ceil(t[-1] * HZ - 1.0e-8)))
    # Sampling must not increase the discrete joint rates at a segment boundary.
    while ticks <= 60 * HZ:
        ts = np.linspace(0.0, t[-1], ticks + 1)
        rows = np.column_stack([np.interp(ts, t, col) for col in q.T])
        ratio = _rate_ratio(np.vstack((rows[0], rows, rows[-1])))
        if ratio <= 1.0:
            return rows
        ticks = int(np.ceil(ticks * ratio * 1.01))
    raise ValueError("轨迹无法满足速度和加速度限制")


def reference(names, rows):
    path = JointTrajectory(joint_names=names)
    path.points = [
        JointTrajectoryPoint(positions=q.tolist(), time_from_start=Duration(seconds=i / HZ).to_msg())
        for i, q in enumerate(rows)
    ]
    return [GenericTrajectory(joint_trajectory=[path])]


class MoveIt:
    def __init__(self, node, group):
        self.client = ActionClient(node, PlanPath, "plan_path", callback_group=group)
        self.checker = node.create_client(CheckPath, "check_path", callback_group=group)

    def send(self, goal, cancelled):
        client = self.client
        if cancelled():
            raise Paused()

        def wait(future, timeout, handle=None):
            done = Event()
            future.add_done_callback(lambda _: done.set())
            deadline = monotonic() + timeout
            while not done.wait(0.01):
                if cancelled() or monotonic() > deadline:
                    if handle:
                        handle.cancel_goal_async()
                        done.wait(CANCEL_S)
                    else:
                        future.add_done_callback(
                            lambda f: f.result().cancel_goal_async() if f.result().accepted else None
                        )
                    if cancelled():
                        raise Paused()
                    raise ValueError("MoveIt 规划超时")
            return future.result()

        handle = wait(client.send_goal_async(goal), 2.0)
        if not handle.accepted:
            raise ValueError("MoveIt 拒绝规划请求")
        slow = goal.grasp.target or goal.request.group_name == "both_arms" and not goal.coordinate
        limit = SEARCH_S if slow else goal.request.allowed_planning_time + 2.0
        result = wait(handle.get_result_async(), limit, handle).result
        if cancelled():
            raise Paused()
        error = result.error_code
        if error.val != error.SUCCESS:
            if error.val == error.GOAL_IN_COLLISION:
                raise motion.GraspCollision(error.message, None)
            if goal.coordinate and error.val == error.INVALID_MOTION_PLAN:
                raise motion.ArmConflict(error.message, None)
            raise RouteBlocked(error.message or "MoveIt 规划失败，调整目标或姿态", None)
        return result

    @staticmethod
    def request(scene, group, cubes=()):
        goal = PlanPath.Goal(scene=scene, voxels=list(cubes))
        goal.request.start_state = scene.robot_state
        goal.request.group_name = group
        return goal

    def check_path(
        self,
        world,
        row,
        paths,
        grips=None,
        *,
        target=None,
        measure_between=False,
        cancelled=lambda: False,
        scene=None,
        measure_clearance=True,
    ):
        """Check the supplied samples on x1_planner, with exactly the planning scene's ACM."""
        grips = grips or {}
        arms = [arm for arm in ARMS if arm in paths or arm in grips]
        targets = target if isinstance(target, dict) else dict.fromkeys(arms, target)
        req = CheckPath.Request()
        req.group = "both_arms" if len(arms) == 2 else arms[0] + "_arm"
        req.scene = scene if scene is not None else scene_message(row, world, targets, full_held=measure_between)
        req.voxels = voxels(world)
        req.measure_clearance = measure_clearance
        req.measure_between = measure_between
        names, columns = [], []
        count = max((len(q) for q in paths.values()), default=1)
        for arm in arms:
            if arm in paths:
                q = np.asarray(paths[arm])
                names.extend(NAMES[arm])
                columns.append(np.pad(q, ((0, count - len(q)), (0, 0)), mode="edge"))
        sweep = 1
        if grips:
            # Include the full range of jaw positions at each arm sample. The station
            # samples each direction at the configured closing rate.
            from ..config import SYSTEM_CONSTRAINTS
            from ..constraints.system.gripper_speed import GripperCloseSpeed

            speed = next(c.max_ratio_per_sec for c in SYSTEM_CONSTRAINTS if isinstance(c, GripperCloseSpeed))
            starts = {a: float(row[7 * ARMS.index(a) + 6]) for a in grips}
            sweep = 1 + int(np.ceil(max(abs(starts[a] - g) for a, g in grips.items()) * HZ / speed))
            columns = [np.repeat(q, sweep, axis=0) for q in columns]
            for arm, goal in grips.items():
                names.extend(n for n, _ in fingers(arm, starts[arm], world.stroke))
                start = starts[arm]
                values = np.linspace(start, goal, sweep)
                positions = [[q for _, q in fingers(arm, v, world.stroke)] for v in values]
                columns.append(np.tile(positions, (count, 1)))
        req.trajectory = reference(names, np.column_stack(columns))[0].joint_trajectory[0]
        show_request(row, world, arms, req, paths)
        return self._check(req, arms, sweep, cancelled)

    def between_pair(self, world, row, paths, cancelled):
        """Identify the two sides of a rejected turn if a closer obstacle masked their names."""
        arm, = paths
        req = CheckPath.Request(group=arm + "_arm", measure_clearance=True, measure_between=True)
        req.scene = scene_message(row, world, arms_only=True)
        req.trajectory = reference(NAMES[arm], paths[arm])[0].joint_trajectory[0]
        return " / ".join(self._check(req, [arm], 1, cancelled).pair)

    def _check(self, req, arms, sweep, cancelled):
        if cancelled():
            raise Paused()
        future = self.checker.call_async(req)
        done = Event()
        future.add_done_callback(lambda _: done.set())
        deadline = monotonic() + 8.0
        while not done.wait(0.01):
            if cancelled() or monotonic() > deadline:
                future.cancel()
                if cancelled():
                    raise Paused()
                raise ValueError("MoveIt 轨迹复核超时")
        result = future.result()
        if result.reason and result.sample < 0:
            raise ValueError(result.reason)
        sample = result.sample if result.sample >= 0 else None
        if sample is not None:
            sample //= sweep
        arm = next((a for a in arms if any(n.startswith(a + "_arm_") for n in result.pair)), arms[0])
        return Check(
            result.clearance,
            result.reason,
            arm if result.reason else None,
            sample,
            tuple(result.pair) or None,
            tuple(result.point) if result.reason else None,
            result.between,
        )

    def review(
        self,
        row,
        world,
        paths,
        *,
        targets=None,
        measure_between=False,
        direct=False,
        cancelled=lambda: False,
        scene=None,
    ):
        check = self.check_path(
            world,
            row,
            paths,
            target=targets,
            measure_between=measure_between,
            cancelled=cancelled,
            scene=scene,
        )
        if not check.ok:
            raise RouteBlocked(check.reason, check)
        return motion.Motion(
            paths,
            clearance=check.clearance,
            nearest=" / ".join(check.pair or ()),
            between=check.between,
            direct=direct,
        )

    @staticmethod
    def paired_trajectory(world, paired):
        names = _names(ARMS)
        parts = [paired[:, :6], paired[:, 7:13]]
        for i, arm in enumerate(ARMS):
            names.extend(name for name, _ in fingers(arm, 0.0, world.stroke))
            parts.append(
                np.array([[q for _, q in fingers(arm, x, world.stroke)] for x in paired[:, i * 7 + 6]])
            )
        return reference(names, np.column_stack(parts))[0].joint_trajectory[0]

    def check_paired(self, row, world, paired, targets, cancelled):
        """Review both measured-to-planned sequences together, including the jaw samples."""
        req = CheckPath.Request()
        req.group = "both_arms"
        req.scene = scene_message(row, world, targets)
        req.voxels = voxels(world)
        req.trajectory = self.paired_trajectory(world, paired)
        return self._check(req, ARMS, 1, cancelled)

    def coordinate(self, row, world, paired, cancelled):
        """Check only time-aligned inter-arm contacts, independent of the environment query."""
        scene = scene_message(row, world, arms_only=True)
        goal = self.request(scene, "both_arms")
        goal.coordinate = True
        trajectory = self.paired_trajectory(world, paired)
        goal.request.reference_trajectories = [GenericTrajectory(joint_trajectory=[trajectory])]
        self.send(goal, cancelled)

    def other_route(self, row, world, arm, rows):
        """What the other arm still has to travel, thinned out."""
        paired = np.tile(row, (len(rows), 1))
        j = 7 * ARMS.index(arm)
        paired[:, j : j + 6] = rows
        step = max(1, round(ROUTE_S * HZ))
        keep = np.unique(np.r_[np.arange(0, len(rows), step), len(rows) - 1])
        path = self.paired_trajectory(world, paired[keep])
        mine = [i for i, name in enumerate(path.joint_names) if name.startswith(arm + "_arm")]
        path.joint_names = [path.joint_names[i] for i in mine]
        for pt in path.points:
            pt.positions = [pt.positions[i] for i in mine]
        return path

    def plan(self, row, world, goals, *, cancelled, gentle=False, label="", others=None, measure_between=False):
        """OMPL to a joint goal, or a grasp chosen by the node and the path to it. `others` are rows of the busy arm."""
        arms = [a for a in ARMS if a in goals]
        targets = {a: goals[a].target for a in arms if goals[a].target}
        scene = scene_message(row, world, targets, label=label, full_held=measure_between)
        group = "both_arms" if len(arms) == 2 else arms[0] + "_arm"
        goal = self.request(scene, group, voxels(world))
        req = goal.request
        req.planner_id = "RRTConnect"
        req.allowed_planning_time = 1.5
        req.num_planning_attempts = 1
        req.max_velocity_scaling_factor = 0.45 if gentle else 0.85
        req.max_acceleration_scaling_factor = req.max_velocity_scaling_factor**2
        req.workspace_parameters.header.frame_id = "lift_link"
        req.workspace_parameters.min_corner.x = req.workspace_parameters.min_corner.y = -1.5
        req.workspace_parameters.min_corner.z = -1.0
        req.workspace_parameters.max_corner.x = req.workspace_parameters.max_corner.y = 1.5
        req.workspace_parameters.max_corner.z = 1.5
        names = _names(arms)
        if len(arms) == 1:
            for arm, rows in (others or {}).items():
                if arm not in arms and len(rows) > 1:
                    goal.other = self.other_route(row, world, arm, rows)
        if targets:
            (arm,) = arms  # one hand per request
            t = goals[arm].grasp
            goal.grasp = Grasp(
                target=t.name, shape=t.shape, center=t.center, size=t.size, wall_height=t.wall, opening=t.opening,
                grasp_bands=[float(value) for band in t.grasp_bands for value in band],
                yaw=[] if t.yaw is None else [float(t.yaw)], pitch=[] if t.pitch is None else [float(t.pitch)],
                stroke=float(world.stroke or 0), tries=goals[arm].tries,
            )
        else:
            req.goal_constraints = [
                _joint_constraints(names, np.concatenate(q))
                for q in product(*(goals[a].joints for a in arms))
            ]
        for arm in arms:
            if goals[arm].level:
                # The local Z of the held body must stay vertical. Freedom about world Z
                # lets the wrist change yaw. Use the same 5 degree upright band as goto.
                local = world.held[arm][1][:3, :3]
                c = OrientationConstraint(link_name=arm + "_arm_link6", weight=1.0)
                c.header.frame_id = "lift_link"
                c.orientation = pose([0, 0, 0], local.T).orientation
                c.parameterization = c.ROTATION_VECTOR
                c.absolute_x_axis_tolerance = c.absolute_y_axis_tolerance = float(np.radians(5))
                c.absolute_z_axis_tolerance = float(np.pi)
                req.path_constraints.orientation_constraints.append(c)
        show_request(row, world, arms, goal)
        result = self.send(goal, cancelled)
        q = sample(result.trajectory, arms, _start(row, arms))
        paths = {arm: q[:, i * 6 : i * 6 + 6] for i, arm in enumerate(arms)}
        found = self.review(row, world, paths, targets=targets, cancelled=cancelled, scene=scene,
                            measure_between=measure_between)
        ranked = [dict(yaw=g.yaw, pitch=g.pitch, height=g.height, width=g.width, line=g.line, total=g.total, seconds=g.seconds,
                       **dict(zip(g.terms, g.values, strict=True))) for g in result.grasps]
        if ranked:
            ranked.insert(0, ranked.pop(result.chosen))
        return replace(found, grasps={arms[0]: ranked} if ranked else {}, avoids_other=result.avoids_other,
                       direct=result.direct)
