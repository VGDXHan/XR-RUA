// This process only publishes measured frames. No command subscriptions or SDK.
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <Eigen/Geometry>
#include <iostream>

using Cloud = sensor_msgs::msg::PointCloud2;
using Joints = sensor_msgs::msg::JointState;
using Markers = visualization_msgs::msg::MarkerArray;
using Marker = visualization_msgs::msg::Marker;
using Point = geometry_msgs::msg::Point;
extern "C" void x1_fk(const double*, const double*, const double*, int, double*, double*);

template<typename T>
void read_values(T* out, size_t n) {
    if (!std::cin.read(reinterpret_cast<char*>(out), n*sizeof(T)))
        throw std::runtime_error("truncated frame");
}

static Marker marker(const std_msgs::msg::Header& header, int id, int type) {
    Marker m;
    m.header = header;
    m.id = id;
    m.type = type;
    m.pose.orientation.w = 1;
    m.color.a = 1;
    return m;
}

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = rclcpp::Node::make_shared("x1_sim_map");
    auto cloud_pub = node->create_publisher<Cloud>("/x1/points", 1);
    auto state_pub = node->create_publisher<Joints>("/x1/joint_states", 1);
    auto tf_pub = node->create_publisher<tf2_msgs::msg::TFMessage>("/tf", 2);
    auto map_pub = node->create_publisher<Markers>("/x1/scene", 1);
    double chain[2][130], tcp[3];
    read_values(chain, 2);
    read_values(tcp, 3);
    uint32_t header[4];
    while (rclcpp::ok() && std::cin.read(reinterpret_cast<char*>(header), sizeof(header))) {
        if (header[0] > 1000000 || header[1] > 50000 || header[2] > 50000) return 2;
        Cloud cloud;
        cloud.header.frame_id = "lift_link";
        cloud.header.stamp = node->now();
        cloud.width = header[0];
        cloud.height = 1;
        cloud.point_step = 16;
        cloud.row_step = cloud.width * cloud.point_step;
        for (const char* name: {"x", "y", "z", "rgb"}) {
            sensor_msgs::msg::PointField field;
            field.name = name;
            field.offset = cloud.fields.size()*4;
            field.datatype = field.FLOAT32;
            field.count = 1;
            cloud.fields.push_back(field);
        }
        cloud.data.resize(cloud.row_step);
        read_values(cloud.data.data(), cloud.data.size());
        Joints joints;
        joints.header = cloud.header;
        double state[14];
        read_values(state, 14);
        Markers markers;
        auto clear = marker(cloud.header, 0, Marker::CUBE);
        clear.action = Marker::DELETEALL;
        markers.markers.push_back(clear);
        for (int k=0; k<3; ++k) {
            double v[6];
            read_values(v, 6);
            if (v[3] <= 0 || v[4] <= 0 || v[5] <= 0) continue;
            auto box = marker(cloud.header, k+1, Marker::CUBE);
            box.pose.position.x=v[0]; box.pose.position.y=v[1]; box.pose.position.z=v[2];
            box.scale.x=v[3]; box.scale.y=v[4]; box.scale.z=v[5];
            box.color.a = k ? .45f : .15f;
            box.color.b = k==2 ? .94f : .4f;
            box.color.g = .75f;
            markers.markers.push_back(box);
        }
        tf2_msgs::msg::TFMessage transforms;
        for (int side=0; side<2; ++side) {
            for (int i=0; i<6; ++i) {
                joints.name.push_back(std::string(side ? "right" : "left") + "_arm_joint" + std::to_string(i+1));
                joints.position.push_back(state[side*7+i]);
            }
            auto path = marker(cloud.header, side+4, Marker::LINE_STRIP);
            path.ns = header[3] ? "recorded" : "planned";
            path.scale.x=.006;
            path.color.r=side ? .96f : .05f; path.color.g=.33f; path.color.b=side ? .05f : .95f;
            for (uint32_t i=0; i<=header[side+1]; ++i) {
                double q[6], pose[16], jac[36];
                if (i) read_values(q, 6);
                x1_fk(chain[side], i ? q : state+side*7, tcp, 1, pose, jac);
                Point p;
                p.x=pose[3]; p.y=pose[7]; p.z=pose[11];
                if (i) path.points.push_back(p);
                else {
                    geometry_msgs::msg::TransformStamped link;
                    link.header = cloud.header;
                    link.child_frame_id = side ? "x1_right_tcp" : "x1_left_tcp";
                    auto& tr = link.transform;
                    tr.translation.x=p.x; tr.translation.y=p.y; tr.translation.z=p.z;
                    using Matrix = Eigen::Matrix<double,4,4,Eigen::RowMajor>;
                    Eigen::Quaterniond rot(Eigen::Map<const Matrix>(pose).topLeftCorner<3,3>());
                    tr.rotation.x=rot.x(); tr.rotation.y=rot.y();
                    tr.rotation.z=rot.z(); tr.rotation.w=rot.w();
                    transforms.transforms.push_back(link);
                    auto tip = path;
                    tip.id += 2;
                    tip.type = Marker::SPHERE;
                    tip.scale.x=tip.scale.y=tip.scale.z=.03;
                    tip.pose.position=p;
                    markers.markers.push_back(tip);
                }
            }
            if (path.points.size() >= 2) markers.markers.push_back(path);
        }
        tf_pub->publish(transforms);
        cloud_pub->publish(cloud);
        state_pub->publish(joints);
        map_pub->publish(markers);
        rclcpp::spin_some(node);
    }
    rclcpp::shutdown();
}
