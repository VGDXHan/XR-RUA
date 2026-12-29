"""Subscribe locally and verify the ROS side of a running simulator bridge."""

from time import monotonic

import rclpy
from sensor_msgs.msg import JointState, PointCloud2
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import MarkerArray

rclpy.init()
try:
    node = rclpy.create_node("x1_map_test")
    packets = {}
    for name, kind in (("points", PointCloud2), ("joint_states", JointState), ("scene", MarkerArray)):
        node.create_subscription(
            kind, "/x1/" + name, lambda value, k=name: packets.update({k: value}), 1
        )
    node.create_subscription(TFMessage, "/tf", lambda value: packets.update(tf=value), 1)
    deadline = monotonic() + 10
    while len(packets) < 4 and monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.25)
    assert len(packets) == 4, list(packets)
    assert {t.child_frame_id for t in packets["tf"].transforms} == {"x1_left_tcp", "x1_right_tcp"}
    points = packets["points"]
    assert points.width and len(points.data) == 16 * points.width
    assert points.header.frame_id == "lift_link"
    assert len(packets["joint_states"].position) == 12
    markers = packets["scene"].markers
    assert len(markers) >= 3
    print("lift_link", points.width, "points,", len(markers), "markers, 12 arm joints")
    node.destroy_node()
finally:
    rclpy.shutdown()
