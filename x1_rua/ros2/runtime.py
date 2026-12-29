"""Task-scoped ROS endpoints. Only the in-process owner can register a device trajectory."""

import json
import os
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

import numpy as np
import rclpy
import rclpy.signals
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rua_harness.kernel.host import CallFailed
from sensor_msgs.msg import CameraInfo, Image
from x1_rua_interfaces.action import ExecutePlan, Tool
from x1_rua_interfaces.srv import Observe

from ..action import origin_turn
from ..config import ARMS
from ..l0.camera import BODY_JOINTS, OPTICAL, exposure_row
from ..l0.device import Paused
from ..l0.motion import use_planner
from .planning import NAMES, MoveIt, model_joints


def encode(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return vars(obj)


def wait(future, cancel):
    ready = Event()
    future.add_done_callback(lambda _: ready.set())
    while not ready.wait(0.025):
        if cancel.is_set():
            raise Paused()
    return future.result()


class SessionGraph:
    """A node per ownership boundary; use the same executor without copying image buffers internally."""

    def __init__(self, namespace):
        self.client = rclpy.create_node("rua_client", namespace=namespace)
        # A synchronous tool can wait on two execute_plan callbacks. Leave workers
        # for action results, the MoveIt client and ongoing sensor updates.
        self.executor = MultiThreadedExecutor(num_threads=6)
        self.executor.add_node(self.client)
        self.thread = Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        self.nodes = []
        for name in ("camera", "robot_state", "rua_observation", "rua_tools", "executor"):
            node = rclpy.create_node(name, namespace=namespace)
            self.nodes.append(node)
            self.executor.add_node(node)
        self.camera, self.state, self.sensors, self.tools, self.execution = self.nodes
        from sensor_msgs.msg import JointState

        self.joints = self.state.create_publisher(JointState, "joint_states", qos_profile_sensor_data)
        self.snapshot_service = None
        self.group = ReentrantCallbackGroup()
        self.planner = MoveIt(self.client, self.group)
        self.actions = []
        self.clients = []
        self.images = {
            k: self.camera.create_publisher(Image, "camera/" + k, qos_profile_sensor_data)
            for k in ("head", "depth", "left_wrist", "right_wrist")
        }
        self.info = self.camera.create_publisher(
            CameraInfo, "camera/head/camera_info", qos_profile_sensor_data
        )

    def publish_camera(self, images):
        stamp = Time(nanoseconds=round(images["head"].stamp * 1.0e9)).to_msg()
        for name, pub in self.images.items():
            f = images.get("head" if name == "depth" else name)
            if f is None or not pub.get_subscription_count():
                continue
            d = name == "depth"
            arr = np.ascontiguousarray(f.depth, dtype=np.float32) if d else f.rgb
            m = Image(
                height=arr.shape[0],
                width=arr.shape[1],
                encoding="32FC1" if d else "rgb8",
                step=arr.strides[0],
                data=arr.tobytes(),
            )
            m.header.frame_id = OPTICAL["head" if d else name]
            m.header.stamp = Time(nanoseconds=round(f.stamp * 1.0e9)).to_msg()
            pub.publish(m)
        if self.info.get_subscription_count():
            h = images["head"]
            ci = CameraInfo(width=h.rgb.shape[1], height=h.rgb.shape[0], k=h.k.ravel().tolist())
            ci.header.frame_id = OPTICAL["head"]
            ci.header.stamp = stamp
            self.info.publish(ci)

    def bind(self, robot):
        self.robot = robot
        self.snapshot_service = self.sensors.create_service(
            Observe, "snapshot", self.snapshot, callback_group=self.group
        )
        self.execute = self.endpoint(self.execution, "execute_plan", ExecutePlan)
        for key in (
            "goto",
            "gripper",
            "grasp",
            "find",
            "pour",
            "shake",
        ):
            handler = robot.api[key]
            endpoint = self.endpoint(self.tools, key.replace(".", "/"), Tool)

            def proxy(*args, _handler=handler, _endpoint=endpoint, **kwargs):
                return _endpoint(_handler, args, kwargs)

            robot.api.bind(key, proxy)

    def snapshot(self, req, res):
        try:
            if req.query == "state":
                state = self.robot.device.state().tolist()
            elif req.query == "world":
                state = self.robot.live_scene.snapshot(req.target or None)
            else:
                raise ValueError("expected state or world")
            res.observation = json.dumps(state, default=encode)
            res.success = True
        except ValueError as e:
            res.observation = str(e)
        return res

    def endpoint(self, node, name, action):
        is_plan = action == ExecutePlan
        pending = {}

        def token(request):
            return request.plan_id if is_plan else request.call_id

        def accept(request):
            task = pending.get(token(request))
            if not task or task["accepted"] or (not is_plan and task["wire"] != request.arguments):
                return GoalResponse.REJECT
            task["accepted"] = True
            return GoalResponse.ACCEPT

        def cancel(handle):
            self.robot.cancel.set()
            return CancelResponse.ACCEPT

        def execute(handle):
            task = pending.pop(token(handle.request), None)
            result = action.Result()
            if not task:
                handle.abort()
                return result
            try:
                handle.publish_feedback(action.Feedback(phase="executing" if is_plan else name))
                fn, args, kwargs = task["request"]
                if self.robot.cancel.is_set():
                    raise Paused()
                if not is_plan:
                    args, kwargs = json.loads(handle.request.arguments)
                task["result"] = task["context"].run(fn, *args, **kwargs)
                if is_plan:
                    result.reached = True
                else:
                    result.success = True
                    result.payload = json.dumps(task["result"], default=encode)
            except Exception as exc:  # noqa: BLE001 - re-raised on the submitting thread
                # Forward the original exception to the existing ledger, preserving Paused/Blocked.
                task["error"] = exc
                result.reason = str(exc)
            if handle.is_cancel_requested:
                handle.canceled()
            elif "error" in task:
                handle.abort()
            else:
                handle.succeed()
            return result

        self.actions.append(
            ActionServer(
                node,
                action,
                name,
                execute,
                goal_callback=accept,
                cancel_callback=cancel,
                callback_group=self.group,
            )
        )
        client = ActionClient(self.client, action, name, callback_group=self.group)
        self.clients.append(client)

        def submit(fn, args, kwargs):
            if not client.wait_for_server(timeout_sec=3.0):
                raise CallFailed("NotExecuted", f"ROS 2 {name} 未就绪")
            key = uuid4().hex
            wire = "" if is_plan else json.dumps((args, kwargs), default=encode, allow_nan=False)
            task = pending[key] = {
                "request": (fn, args, kwargs),
                "context": copy_context(),
                "wire": wire,
                "accepted": False,
            }
            if is_plan:
                self.robot.emit(
                    "execute_plan",
                    plan_id=key,
                    turn=origin_turn(self.robot),
                    rpc=self.robot.call_id,
                    arms=sorted(set(args[0]) | set(args[1] or {})),
                )
            goal = action.Goal(plan_id=key) if is_plan else action.Goal(call_id=key, arguments=wire)
            try:
                handle = wait(client.send_goal_async(goal), self.robot.cancel)
                if not handle.accepted:
                    raise CallFailed("NotExecuted", f"ROS 2 {name} 请求失效")
                try:
                    result = wait(handle.get_result_async(), self.robot.cancel)
                except Paused:
                    handle.cancel_goal_async()
                    raise
                if "error" in task:
                    raise task["error"]
                if "result" not in task:
                    raise CallFailed("Blocked", result.result.reason)
                return task["result"]
            finally:
                pending.pop(key, None)

        return submit

    def unbind(self):
        if self.snapshot_service is not None:
            self.sensors.destroy_service(self.snapshot_service)
            self.snapshot_service = None
        for client in self.clients:
            client.destroy()
        for server in self.actions:
            server.destroy()
        self.clients.clear()
        self.actions.clear()
        self.robot = None

    def close(self):
        self.unbind()
        self.executor.shutdown()
        self.thread.join()
        self.planner.client.destroy()
        for node in (self.client, *self.nodes):
            node.destroy_node()


@contextmanager
def planning_process(directory, namespace):
    """The connection owns the pipe, even after the GUI's startup thread returns."""
    # Popen closes stdin before waiting. On a crash the kernel closes it for us.
    with subprocess.Popen(
        [sys.executable, "-B", "-m", "x1_rua.ros2.planning_nodes", directory, namespace],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True,
        env={k: v for k, v in os.environ.items() if "API_KEY" not in k},
    ) as owner:
        if not owner.stdout.readline():
            raise RuntimeError("无法启动 MoveIt 和机器人状态发布节点")
        yield


@contextmanager
def session(directory):
    """Local ROS nodes for one connection."""
    namespace = "/rua_" + uuid4().hex[:12]
    rclpy.init(args=[], signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    try:
        with planning_process(directory, namespace):
            graph = SessionGraph(namespace)
            graph.directory = Path(directory)
            try:
                if not graph.planner.client.wait_for_server(timeout_sec=8.0):
                    raise RuntimeError("MoveIt 2 未就绪，请检查 moveit.log")
                if not graph.planner.checker.wait_for_service(timeout_sec=3.0):
                    raise RuntimeError("MoveIt 碰撞复核未就绪，请检查 moveit.log")
                with use_planner(graph.planner):
                    yield graph
            finally:
                graph.close()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


@contextmanager
def station_graph(device, directory, cancelled, log=print):
    """Keep models resident for a connection. Motion endpoints exist only during a task."""
    from sensor_msgs.msg import JointState

    from .pipeline import Nodes, Stream

    with session(directory) as graph, ExitStack() as stack:
        workers = Nodes(graph, Path(directory), cancelled)
        stack.callback(workers.close)
        original = device.cameras
        last_stamp = None

        def feedback():
            nonlocal last_stamp
            if graph.joints.get_subscription_count():
                try:
                    if hasattr(original, "joint_sample"):
                        sample = original.joint_sample
                        if sample is None or sample[0] == last_stamp:
                            return
                        last_stamp, positions = sample
                        body = {k: positions[k] for k in BODY_JOINTS}
                        joints = model_joints(exposure_row(positions), body)
                        msg = JointState(name=list(joints), position=list(joints.values()))
                        msg.header.stamp = Time(nanoseconds=round(last_stamp * 1e9)).to_msg()
                        graph.joints.publish(msg)
                        return
                    row = device.state()
                    msg = JointState(
                        name=[n for a in ARMS for n in NAMES[a]],
                        position=row.reshape(2, 7)[:, :6].flatten().tolist(),
                    )
                    msg.header.stamp = graph.state.get_clock().now().to_msg()
                    graph.joints.publish(msg)
                except (ValueError, RuntimeError) as exc:
                    log(f"关节反馈暂不可用 · {exc}")

        timer = graph.state.create_timer(0.02, feedback)
        stack.callback(graph.state.destroy_timer, timer)
        stream = Stream(device, graph)
        stack.callback(stream.close)
        try:
            device.graph = graph
            device.cameras = stream
            yield graph
        finally:
            device.cameras = original
            device.graph = None
